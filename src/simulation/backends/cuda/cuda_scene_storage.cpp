#include "simulation/backends/cuda/cuda_scene_storage.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>

// Whether a scene is packed with each mesh once.
#ifndef FOREVERVALIDATOR_SHARE_MESHES
#define FOREVERVALIDATOR_SHARE_MESHES 1
#endif

namespace forevervalidator::simulation {

#if FOREVERVALIDATOR_HAS_CUDA
bool UploadCudaSceneBytes(const std::byte *source,
                          std::size_t size,
                          void **destination,
                          double *milliseconds,
                          std::string *diagnostic) noexcept;
void ReleaseCudaSceneBytes(void *allocation) noexcept;
#endif

namespace {

constexpr std::size_t SceneAlignment = 16u;

std::size_t Align(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

template<typename T>
bool AppendSection(const std::vector<T> &source,
                   std::vector<std::byte> &destination,
                   CudaSceneSection &section,
                   std::size_t alignment = SceneAlignment) {
    if (source.size() > std::numeric_limits<std::uint32_t>::max() ||
        source.size() >
                std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return false;
    }
    const std::size_t offset = Align(destination.size(), alignment);
    const std::size_t bytes = source.size() * sizeof(T);
    if (offset > std::numeric_limits<std::size_t>::max() - bytes) {
        return false;
    }
    destination.resize(offset + bytes);
    if (bytes != 0u) {
        std::memcpy(destination.data() + offset,
                    source.data(), bytes);
    }
    section.offset = offset;
    section.count = static_cast<std::uint32_t>(source.size());
    section.stride = sizeof(T);
    return true;
}

// The same scene with each mesh once: a map puts the same block in many places,
// and every place comes with a copy. Candidates in several of them then read the
// same memory, and the cards' caches are small.
struct SharedMeshes {
    std::vector<CudaSceneSurface> surfaces;
    std::vector<GmVec3> vertices;
    std::vector<CudaSceneTriangle> triangles;
    std::vector<CudaSceneOctreeCell> octreeCells;
};

std::uint64_t HashBytes(std::uint64_t hash, const void *data, std::size_t size) {
    const auto *bytes = static_cast<const unsigned char *>(data);
    for (; size >= sizeof(std::uint64_t); size -= sizeof(std::uint64_t),
                                          bytes += sizeof(std::uint64_t)) {
        std::uint64_t word;
        std::memcpy(&word, bytes, sizeof(word));
        hash = (hash ^ word) * 0x9e3779b97f4a7c15ull;
        hash ^= hash >> 32u;
    }
    for (; size != 0u; --size, ++bytes) {
        hash = (hash ^ *bytes) * 0x100000001b3ull;
    }
    return hash;
}

SharedMeshes ShareMeshes(const CudaHostScene &source) {
    SharedMeshes shared;
    shared.surfaces = source.surfaces;
    const auto same = [](const auto &whole, std::uint32_t first,
                         const auto &part, std::uint32_t begin,
                         std::uint32_t count) {
        return count == 0u ||
                std::memcmp(whole.data() + first, part.data() + begin,
                            count * sizeof(whole[0])) == 0;
    };
    const auto append = [](auto &whole, const auto &part, std::uint32_t &first,
                           std::uint32_t count) {
        const std::uint32_t begin = first;
        first = static_cast<std::uint32_t>(whole.size());
        whole.insert(whole.end(), part.begin() + begin,
                     part.begin() + begin + count);
    };
    std::unordered_multimap<std::uint64_t, std::size_t> meshes;
    for (std::size_t index = 0u; index < shared.surfaces.size(); ++index) {
        CudaSceneSurface &surface = shared.surfaces[index];
        std::uint64_t hash = HashBytes(
                surface.vertexCount,
                source.vertices.data() + surface.firstVertex,
                surface.vertexCount * sizeof(GmVec3));
        hash = HashBytes(hash,
                         source.triangles.data() + surface.firstTriangle,
                         surface.triangleCount * sizeof(CudaSceneTriangle));
        hash = HashBytes(
                hash, source.octreeCells.data() + surface.firstOctreeCell,
                surface.octreeCellCount * sizeof(CudaSceneOctreeCell));
        const auto found = meshes.equal_range(hash);
        const auto known = std::find_if(
                found.first, found.second, [&](const auto &entry) {
                    const CudaSceneSurface &other =
                            shared.surfaces[entry.second];
                    return other.vertexCount == surface.vertexCount &&
                            other.triangleCount == surface.triangleCount &&
                            other.octreeCellCount == surface.octreeCellCount &&
                            same(shared.vertices, other.firstVertex,
                                 source.vertices, surface.firstVertex,
                                 surface.vertexCount) &&
                            same(shared.triangles, other.firstTriangle,
                                 source.triangles, surface.firstTriangle,
                                 surface.triangleCount) &&
                            same(shared.octreeCells, other.firstOctreeCell,
                                 source.octreeCells, surface.firstOctreeCell,
                                 surface.octreeCellCount);
                });
        if (FOREVERVALIDATOR_SHARE_MESHES && known != found.second) {
            const CudaSceneSurface &other = shared.surfaces[known->second];
            surface.firstVertex = other.firstVertex;
            surface.firstTriangle = other.firstTriangle;
            surface.firstOctreeCell = other.firstOctreeCell;
            continue;
        }
        append(shared.vertices, source.vertices, surface.firstVertex,
               surface.vertexCount);
        append(shared.triangles, source.triangles, surface.firstTriangle,
               surface.triangleCount);
        append(shared.octreeCells, source.octreeCells,
               surface.firstOctreeCell, surface.octreeCellCount);
        meshes.emplace(hash, index);
    }
    return shared;
}

// By cell, for the near list (cuda_collision.cuh).
void MakeLeaves(const SharedMeshes &meshes,
                std::vector<CudaSceneMeshLeaf> *leaves,
                std::vector<CudaSceneMeshLeafNormal> *normals,
                std::vector<CudaSceneMeshCell> *cells) {
    cells->resize(meshes.octreeCells.size());
    leaves->resize(meshes.octreeCells.size());
    normals->resize(meshes.octreeCells.size());
    for (const CudaSceneSurface &surface : meshes.surfaces) {
        const std::size_t first = surface.firstOctreeCell;
        for (std::size_t cell = first;
             cell < first + surface.octreeCellCount; ++cell) {
            const CudaSceneOctreeCell &entry = meshes.octreeCells[cell];
            (*cells)[cell].bounds = entry.bounds;
            (*cells)[cell].subtreeEntryCount = entry.subtreeEntryCount;
            if (entry.containsTriangle == 0u ||
                entry.triangleIndex >= surface.triangleCount) {
                continue;
            }
            (*cells)[cell].hasTriangle = 1u;
            const CudaSceneTriangle &triangle =
                    meshes.triangles[surface.firstTriangle +
                                     entry.triangleIndex];
            CudaSceneMeshLeaf &leaf = (*leaves)[cell];
            for (std::size_t vertex = 0u; vertex < 3u; ++vertex) {
                const std::uint32_t index = triangle.vertexIndices[vertex];
                if (index < surface.vertexCount) {
                    leaf.vertices[vertex] =
                            meshes.vertices[surface.firstVertex + index];
                }
            }
            leaf.material = triangle.material.Index();
            leaf.bounds = entry.bounds;
            (*normals)[cell].normal = triangle.normal;
        }
    }
}

std::vector<CudaSceneSurfacePlace> MakePlaces(
        const std::vector<CudaSceneSurface> &surfaces,
        const std::vector<CudaSceneActor> &actors) {
    std::vector<CudaSceneSurfacePlace> places(surfaces.size());
    for (std::size_t index = 0u; index < surfaces.size(); ++index) {
        const CudaSceneSurface &surface = surfaces[index];
        CudaSceneSurfacePlace &place = places[index];
        place.worldToLocal = surface.worldToLocal;
        place.localToWorld = surface.localToWorld;
        place.worldBounds = surface.worldBounds;
        place.actorIndex = surface.actorIndex;
        if (surface.actorIndex < actors.size()) {
            const auto &item = actors[surface.actorIndex].itemProperties;
            place.contactRank = CudaContactRank(
                    static_cast<std::uint32_t>(item.collisionGroup),
                    item.collisionStatic, surface.actorIndex);
        }
    }
    return places;
}

}  // namespace

bool PackCudaScene(
        const CudaHostScene &source,
        std::vector<std::byte> *destination,
        CudaPackedSceneHeader *header) noexcept {
    if (destination == nullptr || !source.Valid()) {
        return false;
    }
    try {
        CudaPackedSceneHeader packed;
        packed.deterministicHash = source.deterministicHash;
        std::copy(source.accelerationGroups.begin(),
                  source.accelerationGroups.end(),
                  packed.accelerationGroups);
        const SharedMeshes meshes = ShareMeshes(source);
        std::vector<CudaSceneMeshLeaf> leaves;
        std::vector<CudaSceneMeshLeafNormal> leafNormals;
        std::vector<CudaSceneMeshCell> meshCells;
        MakeLeaves(meshes, &leaves, &leafNormals, &meshCells);
        const std::vector<CudaSceneSurfacePlace> places =
                MakePlaces(meshes.surfaces, source.actors);
        std::vector<std::byte> bytes(sizeof(packed));
        if (!AppendSection(source.actors, bytes, packed.actors) ||
            !AppendSection(meshes.surfaces, bytes, packed.surfaces) ||
            !AppendSection(source.materials, bytes, packed.materials) ||
            !AppendSection(meshes.vertices, bytes, packed.vertices) ||
            !AppendSection(meshes.triangles, bytes, packed.triangles) ||
            !AppendSection(meshes.octreeCells, bytes,
                           packed.octreeCells) ||
            !AppendSection(source.accelerationCells, bytes,
                           packed.accelerationCells) ||
            !AppendSection(source.movers, bytes, packed.movers) ||
            !AppendSection(source.motionKeys, bytes, packed.motionKeys) ||
            !AppendSection(source.surfaceMotions, bytes,
                           packed.surfaceMotions) ||
            !AppendSection(source.motionLinks, bytes,
                           packed.motionLinks) ||
            !AppendSection(source.actorBlocks, bytes,
                           packed.actorBlocks) ||
            !AppendSection(source.surfaceNames, bytes,
                           packed.surfaceNames) ||
            !AppendSection(source.names, bytes, packed.names) ||
            !AppendSection(leaves, bytes, packed.meshLeaves, 64u) ||
            !AppendSection(leafNormals, bytes, packed.meshLeafNormals) ||
            !AppendSection(meshCells, bytes, packed.meshCells, 32u) ||
            !AppendSection(places, bytes, packed.surfacePlaces, 64u)) {
            return false;
        }
        packed.totalSize = bytes.size();
        std::memcpy(bytes.data(), &packed, sizeof(packed));
        *destination = std::move(bytes);
        if (header != nullptr) {
            *header = packed;
        }
        return true;
    } catch (...) {
        return false;
    }
}

CudaDeviceScene::~CudaDeviceScene() {
    Reset();
}

CudaDeviceScene::CudaDeviceScene(CudaDeviceScene &&other) noexcept
    : deviceData_(std::exchange(other.deviceData_, nullptr)),
      deviceBytes_(std::exchange(other.deviceBytes_, 0u)),
      sceneHash_(std::exchange(other.sceneHash_, 0u)) {}

CudaDeviceScene &CudaDeviceScene::operator=(
        CudaDeviceScene &&other) noexcept {
    if (this != &other) {
        Reset();
        deviceData_ = std::exchange(other.deviceData_, nullptr);
        deviceBytes_ = std::exchange(other.deviceBytes_, 0u);
        sceneHash_ = std::exchange(other.sceneHash_, 0u);
    }
    return *this;
}

CudaSceneTransferMetrics CudaDeviceScene::Upload(
        const CudaHostScene &source) noexcept {
    Reset();
    CudaSceneTransferMetrics result;
    const auto packStart = std::chrono::steady_clock::now();
    std::vector<std::byte> bytes;
    if (!PackCudaScene(source, &bytes)) {
        result.diagnostic =
                "CUDA scene packing failed or exceeded layout bounds";
        return result;
    }
    const auto packEnd = std::chrono::steady_clock::now();
    result.packMilliseconds =
            std::chrono::duration<double, std::milli>(
                    packEnd - packStart).count();
    result.hostPackedBytes = bytes.size();
#if FOREVERVALIDATOR_HAS_CUDA
    if (!UploadCudaSceneBytes(
                bytes.data(), bytes.size(), &deviceData_,
                &result.uploadMilliseconds, &result.diagnostic)) {
        Reset();
        return result;
    }
    deviceBytes_ = bytes.size();
    sceneHash_ = source.deterministicHash;
    result.deviceBytes = deviceBytes_;
    result.success = true;
    result.diagnostic = "CUDA immutable scene uploaded";
#else
    result.diagnostic =
            "CUDA scene upload unavailable in a CPU-only build";
#endif
    return result;
}

void CudaDeviceScene::Reset() noexcept {
#if FOREVERVALIDATOR_HAS_CUDA
    ReleaseCudaSceneBytes(deviceData_);
#endif
    deviceData_ = nullptr;
    deviceBytes_ = 0u;
    sceneHash_ = 0u;
}

}  // namespace forevervalidator::simulation
