#include "format/materials/material_pack_repository.h"
#include <string>
#include <utility>
#include <vector>

#include "format/pack/installed/byte_buffer.h"
#include "format/materials/material_archive_decoder.h"
#include "format/materials/material_render_archive_decoder.h"
#include "format/pack/installed/plug_file_pack.h"
#include "format/pack/installed/scene_descriptor_folder_paths.h"
#include "format/materials/skin_material_remap_catalog.h"
#include <new>
namespace {

struct StoredMaterialAsset {
    std::string path;
    MaterialSurfaceDefinition surface;
    MaterialRenderDefinition render;
};

std::optional<MaterialAssetDefinition> CopyMaterialAssetDefinition(
        u32 index,
        const StoredMaterialAsset &stored) noexcept {
    try {
        return MaterialAssetDefinition{
                MaterialAssetHandle::FromRepositoryIndex(index),
                stored.surface,
                stored.render};
    } catch (const std::bad_alloc &) {
        return std::nullopt;
    }
}

bool ExtractMaterialBytes(const CPlugFilePack &pack,
                          const std::string &path,
                          ByteBuffer &bytes) {
    if (pack.ExtractPath(path.c_str(), &bytes)) {
        return true;
    }
    const std::size_t slash = path.find_last_of('\\');
    if (slash == std::string::npos) {
        return false;
    }
    const std::string base = path.substr(0u, slash + 1u);
    char hashedPath[512]{};
    return SceneDescriptorFolderPaths::HashFileNameDescriptorPathWithBase(
                   path.c_str(),
                   base.c_str(),
                   hashedPath,
                   sizeof(hashedPath)) &&
           pack.ExtractPath(hashedPath, &bytes);
}

}  // namespace

struct MaterialPackRepository::Impl {
    explicit Impl(CPlugFilePack &sourcePack) : pack(sourcePack) {}

    CPlugFilePack &pack;
    std::vector<StoredMaterialAsset> assets;
    SkinMaterialRemapCatalog remaps;
    bool remapsLoaded = false;

    std::optional<MaterialAssetDefinition> Load(
            const std::string &path) noexcept;
};

std::optional<MaterialAssetDefinition> MaterialPackRepository::Impl::Load(
        const std::string &path) noexcept {
    try {
        for (u32 index = 0u; index < assets.size(); ++index) {
            if (assets[index].path == path) {
                return CopyMaterialAssetDefinition(index, assets[index]);
            }
        }
        if (assets.size() >= UINT32_MAX) {
            return std::nullopt;
        }
        ByteBuffer bytes;
        if (!ExtractMaterialBytes(pack, path, bytes) ||
            bytes.Empty() || bytes.Size() > UINT32_MAX) {
            return std::nullopt;
        }
        std::optional<MaterialSurfaceDefinition> surface =
                DecodeMaterialArchive(
                        bytes.Data(), static_cast<u32>(bytes.Size()));
        if (!surface) {
            return std::nullopt;
        }
        MaterialRenderDefinition render;
        std::optional<MaterialRenderDefinition> decodedRender =
                DecodeMaterialRenderArchive(pack, path.c_str());
        if (decodedRender) {
            render = std::move(*decodedRender);
        }
        assets.push_back({path, *surface, std::move(render)});
        return CopyMaterialAssetDefinition(
                static_cast<u32>(assets.size() - 1u), assets.back());
    } catch (const std::bad_alloc &) {
        return std::nullopt;
    }
}

MaterialPackRepository::MaterialPackRepository(CPlugFilePack &pack)
        : impl_(std::make_unique<Impl>(pack)) {}

MaterialPackRepository::~MaterialPackRepository() = default;

std::optional<ResolvedMaterialDefinition> MaterialPackRepository::Resolve(
        std::string_view identifier) {
    if (identifier.empty()) {
        return std::nullopt;
    }
    std::string sourcePath;
    try {
        sourcePath = impl_->pack.PackName();
        sourcePath.append("\\Media\\Material\\");
        sourcePath.append(identifier.data(), identifier.size());
    } catch (const std::bad_alloc &) {
        return std::nullopt;
    }
    return ResolvePath(sourcePath);
}

std::optional<ResolvedMaterialDefinition> MaterialPackRepository::ResolvePath(
        std::string_view plainPath) {
    if (plainPath.empty()) {
        return std::nullopt;
    }
    std::string sourcePath;
    try {
        sourcePath.assign(plainPath.data(), plainPath.size());
    } catch (const std::bad_alloc &) {
        return std::nullopt;
    }
    if (sourcePath.find(".Material.Gbx") == std::string::npos) {
        return std::nullopt;
    }
    std::optional<MaterialAssetDefinition> source = impl_->Load(sourcePath);
    if (!source) {
        return std::nullopt;
    }

    if (!impl_->remapsLoaded) {
        if (!impl_->remaps.Load(impl_->pack)) {
            return std::nullopt;
        }
        impl_->remapsLoaded = true;
    }

    try {
        ResolvedMaterialDefinition resolved;
        resolved.material = *source;
        if (const auto dirt =
                    impl_->remaps.FindDecorationTerrainModifier(sourcePath)) {
            resolved.remaps.terrainModifierDirt = impl_->Load(dirt->target);
        }
        // A material its folder does not replace stays as it is.
        if (const auto covered =
                    impl_->remaps.FindCoveredTerrainModifier(sourcePath)) {
            resolved.remaps.terrainModifierCovered =
                    impl_->Load(covered->target);
        }
        return resolved;
    } catch (const std::bad_alloc &) {
        return std::nullopt;
    }
}
