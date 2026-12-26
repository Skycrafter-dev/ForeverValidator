#include "format/custom_blocks/custom_block_file.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace {

constexpr std::uint32_t CustomBlockClass = 0x3f004000u;
constexpr std::uint32_t SolidClass = 0x09005000u;
constexpr std::uint32_t SolidTreeChunk = 0x09005011u;
constexpr std::uint32_t TreeClass = 0x0904f000u;
constexpr std::uint32_t TreeChildrenChunk = 0x0904f006u;
constexpr std::uint32_t TreeNameChunk = 0x0904f00du;
constexpr std::uint32_t TreeVisualChunk = 0x0904f016u;
constexpr std::uint32_t TrianglesClass = 0x0901e000u;
constexpr std::uint32_t VisualChunk = 0x0900600eu;
constexpr std::uint32_t VerticesChunk = 0x0902c004u;
constexpr std::uint32_t IndexedChunk = 0x0906a001u;
constexpr std::uint32_t IndicesChunk = 0x09057000u;
constexpr std::uint32_t NodeEnd = 0xfacade01u;
constexpr std::uint32_t NoReference = 0xffffffffu;

constexpr std::uint32_t MaximumNameLength = 1024u;
constexpr std::uint32_t MaximumCount = 0x10000u;

// Flags of a material.
constexpr std::uint8_t GameTexture = 1u;
constexpr std::uint8_t OwnTexture = 2u;
constexpr std::uint8_t Touchable = 4u;

class Reader {
public:
    Reader(const std::uint8_t *data, std::size_t size)
        : data_(data), left_(size) {}

    bool Good() const { return good_; }
    void Fail() { good_ = false; }

    std::uint32_t Number(std::size_t bytes) {
        const std::uint8_t *from = Take(bytes, 1u);
        std::uint32_t value = 0u;
        for (std::size_t i = 0u; from != nullptr && i < bytes; ++i) {
            value |= static_cast<std::uint32_t>(from[i]) << (8u * i);
        }
        return value;
    }
    std::uint32_t U32() { return Number(4u); }
    float Float() {
        const std::uint32_t bits = U32();
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value)) Fail();
        return value;
    }
    GmVec3 Vector() {
        const float x = Float();
        const float y = Float();
        return {x, y, Float()};
    }
    std::string Text() {
        const std::uint32_t length = U32();
        if (length > MaximumNameLength) Fail();
        const std::uint8_t *from = Take(length, 1u);
        return from == nullptr ? std::string()
                               : std::string(from, from + length);
    }
    void Expect(std::uint32_t value) {
        if (U32() != value) Fail();
    }
    void Skip(std::size_t count, std::size_t size) { Take(count, size); }
    // At least this many bytes are left for each of so many entries.
    std::uint32_t Count(std::size_t size) {
        const std::uint32_t count = U32();
        if (count > left_ / size) Fail();
        return good_ ? count : 0u;
    }

private:
    const std::uint8_t *Take(std::size_t count, std::size_t size) {
        if (!good_ || count > left_ / size) {
            Fail();
            return nullptr;
        }
        const std::uint8_t *from = data_;
        data_ += count * size;
        left_ -= count * size;
        return from;
    }

    const std::uint8_t *data_;
    std::size_t left_;
    bool good_ = true;
};

struct Material {
    std::string name;
    std::optional<EPlugSurfaceMaterialId> surface;
};

std::vector<Material> ReadMaterials(Reader &in,
                                    std::vector<std::string> &textures) {
    std::vector<Material> materials(in.Count(5u));
    for (Material &material : materials) {
        const auto flags = static_cast<std::uint8_t>(in.Number(1u));
        material.name = in.Text();
        if ((flags & (GameTexture | OwnTexture)) != 0u) {
            std::string texture = in.Text();
            if ((flags & GameTexture) == 0u) {
                textures.push_back(std::move(texture));
            }
        }
        if ((flags & Touchable) != 0u) {
            const std::uint32_t surface = in.Number(1u);
            if (surface >= EPlugSurfaceMaterialId_Count) in.Fail();
            material.surface = static_cast<EPlugSurfaceMaterialId>(surface);
        }
        if (!in.Good()) break;
    }
    return materials;
}

// The name of a tree: the first one in the file has a version before it.
std::string ReadTreeName(Reader &in, bool &versionRead) {
    constexpr std::uint32_t version = 3u;
    constexpr std::uint32_t newName = 0x40000000u;
    if (!versionRead) in.Expect(version);
    versionRead = true;
    in.Expect(newName);
    std::string name = in.Text();
    in.Expect(NoReference);
    return name;
}

void ReadTriangles(Reader &in, CustomBlockSurface &out) {
    in.Expect(TrianglesClass);
    in.Expect(VisualChunk);
    in.U32();  // flags
    const std::uint32_t textureLayers = in.U32();
    const std::uint32_t vertexCount = in.U32();
    in.Expect(0u);
    if (textureLayers > 8u || vertexCount > MaximumCount) in.Fail();
    for (std::uint32_t i = 0u; in.Good() && i < textureLayers; ++i) {
        in.Expect(0u);
        in.Skip(vertexCount, 8u);
    }
    // The box it was exported with; the game works out its own.
    in.Skip(6u, 4u);
    in.Expect(0u);

    in.Expect(VerticesChunk);
    out.vertices.reserve(in.Good() ? vertexCount : 0u);
    for (std::uint32_t i = 0u; in.Good() && i < vertexCount; ++i) {
        out.vertices.push_back(in.Vector());
        in.Skip(7u, 4u);  // normal, colour
    }
    in.Expect(0u);
    in.Expect(0u);

    in.Expect(IndexedChunk);
    in.Expect(1u);
    in.Expect(IndicesChunk);
    in.U32();  // flags
    const std::uint32_t indexCount = in.Count(2u);
    out.triangles.resize(indexCount / 3u);
    for (std::array<std::uint16_t, 3> &triangle : out.triangles) {
        for (std::uint16_t &index : triangle) {
            index = static_cast<std::uint16_t>(in.Number(2u));
            if (index >= vertexCount) in.Fail();
        }
    }
    in.Skip(indexCount % 3u, 2u);
    in.Expect(NodeEnd);
    in.Expect(NodeEnd);
    for (int i = 0; i < 3; ++i) in.Expect(NoReference);
}

void Grow(CustomBlockModel &model, const GmVec3 &point) {
    model.boundsMinimum = {std::min(model.boundsMinimum.x, point.x),
                           std::min(model.boundsMinimum.y, point.y),
                           std::min(model.boundsMinimum.z, point.z)};
    model.boundsMaximum = {std::max(model.boundsMaximum.x, point.x),
                           std::max(model.boundsMaximum.y, point.y),
                           std::max(model.boundsMaximum.z, point.z)};
}

void ReadPieces(Reader &in, const std::vector<Material> &materials,
                CustomBlockModel &model) {
    in.Expect(SolidClass);
    in.Expect(1u);
    in.Expect(SolidTreeChunk);
    in.Expect(0u);
    in.Expect(0u);
    in.U32();  // node number
    in.Expect(TreeClass);
    in.Expect(TreeChildrenChunk);
    in.U32();
    const std::uint32_t count = in.Count(4u);
    bool nameVersionRead = false;
    bool empty = true;
    for (std::uint32_t i = 0u; in.Good() && i < count; ++i) {
        in.U32();  // node number
        in.Expect(TreeClass);
        std::uint32_t chunk = in.U32();
        std::string name;
        if (chunk == TreeNameChunk) {
            name = ReadTreeName(in, nameVersionRead);
            chunk = in.U32();
        }
        if (chunk != TreeVisualChunk) in.Fail();
        in.U32();  // node number
        CustomBlockSurface surface;
        ReadTriangles(in, surface);
        in.Expect(NodeEnd);
        if (!in.Good()) return;
        for (const GmVec3 &vertex : surface.vertices) {
            if (empty) model.boundsMinimum = model.boundsMaximum = vertex;
            empty = false;
            Grow(model, vertex);
        }
        const auto material = std::find_if(
                materials.begin(), materials.end(),
                [&](const Material &one) { return one.name == name; });
        if (material == materials.end() || !material->surface.has_value() ||
            surface.triangles.empty()) {
            continue;
        }
        surface.material = *material->surface;
        model.surfaces.push_back(std::move(surface));
    }
}

}  // namespace

std::optional<CustomBlockModel> ReadCustomBlockFile(const std::uint8_t *data,
                                                    std::size_t size) {
    // Version 6, binary, nothing compressed.
    constexpr char header[] = {'G', 'B', 'X', 6, 0, 'B', 'U', 'U', 'R'};
    if (size < sizeof(header) ||
        std::memcmp(data, header, sizeof(header)) != 0) {
        return std::nullopt;
    }
    Reader in(data + sizeof(header), size - sizeof(header));
    in.Expect(CustomBlockClass);
    in.Expect(0u);  // header data
    in.U32();       // nodes
    in.Expect(0u);  // other files
    in.Expect(CustomBlockClass);

    CustomBlockModel model;
    model.spawnPosition = in.Vector();
    model.identifier = in.Text();
    model.author = in.Text();
    const std::vector<Material> materials = ReadMaterials(in, model.textures);
    ReadPieces(in, materials, model);
    if (!in.Good() || model.identifier.empty()) return std::nullopt;
    return model;
}
