#include "compile_moving_blocks.h"

#include <algorithm>
#include <cmath>

#include "engine/scene/tmunlimiter_motion.h"
#include "response.h"
#include "simulation/backends/cuda/cuda_scene_layout.h"
#include "simulation/backends/cuda/cuda_static_configuration.h"

namespace tw::fv {
namespace {

using namespace forevervalidator::simulation;
namespace w = tw::world;
using tw::model::BlockClock;
using tw::model::BlockMover;
using tw::model::MovingBlocks;
using tw::model::MovingCell;
using tw::model::MovingSurface;
using tw::model::MovingTri;

constexpr std::uint32_t kCellTriangles = 16u;

GmIso4 Locate(const MovingBlocks &blocks, std::uint32_t mover, std::uint32_t clockMs) {
    const BlockMover &m = blocks.movers[mover];
    return TMUnlimiterMovedLocation({blocks.keys + m.firstKey, m.keyCount, m.wave}, m.blockLocation, clockMs);
}

void PutBox(const GmBoxAligned &box, float center[3], float half[3]) {
    center[0] = box.center.x;
    center[1] = box.center.y;
    center[2] = box.center.z;
    half[0] = box.halfExtents.x;
    half[1] = box.halfExtents.y;
    half[2] = box.halfExtents.z;
}

MovingCell CellOf(const std::vector<MovingTri> &tris, std::uint32_t first, std::uint32_t count) {
    MovingCell cell{};
    cell.firstTri = first;
    cell.triCount = count;
    for (int a = 0; a < 3; ++a) {
        float lo = tris[first].v[a], hi = lo;
        for (std::uint32_t t = first; t < first + count; ++t)
            for (int c = 0; c < 3; ++c) {
                lo = std::min(lo, tris[t].v[3 * c + a]);
                hi = std::max(hi, tris[t].v[3 * c + a]);
            }
        cell.center[a] = 0.5f * (lo + hi);
        cell.half[a] = std::max(hi - cell.center[a], cell.center[a] - lo) * 1.00001f + 1e-6f;
    }
    return cell;
}

}  // namespace

bool CompileMovingBlocks(const CudaHostScene &scene, const CudaHostStaticConfiguration &config, const w::WorldPackView &view,
                         MovingBlockTables *out, std::string *diag) {
    const auto refuse = [&](const char *why) {
        if (diag) *diag = std::string("moving blocks: ") + why;
        return false;
    };
    for (const CudaSceneMover &m : scene.movers) out->movers.push_back({m.blockLocation, m.forwardLength, m.wave, m.firstKey, m.keyCount});
    out->keys = scene.motionKeys;
    out->links = scene.motionLinks;
    // FV's order: its groups, in each its bodies that are not static in the order they were installed
    std::vector<std::uint32_t> order;
    for (std::uint32_t i = 0; i < scene.surfaceMotions.size(); ++i)
        if (scene.surfaceMotions[i].mover != CudaSceneSurfaceMotion::Still && scene.surfaces[i].allowsStaticCollisionRecordAppend)
            order.push_back(i);   // (the car never meets the others)
    const auto actorOf = [&](std::uint32_t surface) { return scene.surfaces[surface].actorIndex; };
    const auto groupOf = [&](std::uint32_t surface) {
        return static_cast<std::uint32_t>(scene.actors[actorOf(surface)].itemProperties.collisionGroup);
    };
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return groupOf(a) != groupOf(b) ? groupOf(a) < groupOf(b) : actorOf(a) < actorOf(b);
    });
    for (const std::uint32_t index : order) {
        const CudaSceneSurface &s = scene.surfaces[index];
        const std::uint32_t group = groupOf(index);
        if (group != 1u && group != 4u) {
            if (group == 3u) return refuse("a surface in the car's group");
            continue;   // (the car never meets it)
        }
        if (s.type != static_cast<std::uint32_t>(GmSurf::EGmSurfType::Mesh)) return refuse("a surface that is not a mesh");
        const w::Actor &actor = view.actors[s.actorIndex];
        const bool trigger = group == 1u;
        if (trigger && actor.trigger == w::kNoTrigger) return refuse("a trigger without a checkpoint");
        const CudaSceneSurfaceMotion &motion = scene.surfaceMotions[index];
        MovingSurface surface{};
        const GmBoxAligned &swept = s.worldBounds;
        const float center[3] = {swept.center.x, swept.center.y, swept.center.z};
        const float half[3] = {swept.halfExtents.x, swept.halfExtents.y, swept.halfExtents.z};
        for (int a = 0; a < 3; ++a) {
            surface.lo[a] = center[a] - half[a];
            surface.hi[a] = center[a] + half[a];
        }
        PutBox(s.localBounds, surface.center, surface.half);
        surface.mover = motion.mover;
        surface.firstLink = motion.firstLink;
        surface.linkCount = motion.linkCount;
        surface.peerId = trigger ? actor.trigger : actor.peerId;
        surface.flags = tw::model::RespPeerFlags(trigger, false);
        surface.firstCell = static_cast<std::uint32_t>(out->cells.size());
        const std::uint32_t firstTri = static_cast<std::uint32_t>(out->tris.size());
        for (std::uint32_t c = 0; c < s.octreeCellCount; ++c) {
            const CudaSceneOctreeCell &cell = scene.octreeCells[s.firstOctreeCell + c];
            if (cell.containsTriangle == 0u) continue;
            const CudaSceneTriangle &source = scene.triangles[s.firstTriangle + cell.triangleIndex];
            MovingTri tri{};
            for (int corner = 0; corner < 3; ++corner) {
                const GmVec3 &v = scene.vertices[s.firstVertex + source.vertexIndices[corner]];
                tri.v[3 * corner] = v.x;
                tri.v[3 * corner + 1] = v.y;
                tri.v[3 * corner + 2] = v.z;
            }
            tri.n[0] = source.normal.x;
            tri.n[1] = source.normal.y;
            tri.n[2] = source.normal.z;
            const std::uint16_t local = source.material.Index();
            tri.material = local < s.materialCount ? scene.materials[s.firstMaterial + local] : 0u;
            if (tri.material > w::kModelTriMaterialMask) return refuse("an unknown material");
            out->tris.push_back(tri);
        }
        const std::uint32_t endTri = static_cast<std::uint32_t>(out->tris.size());
        for (std::uint32_t t = firstTri; t < endTri; t += kCellTriangles)
            out->cells.push_back(CellOf(out->tris, t, std::min(kCellTriangles, endTri - t)));
        surface.cellCount = static_cast<std::uint32_t>(out->cells.size()) - surface.firstCell;
        // before it: every group before its own, and in its own the bodies that are not static and were installed earlier
        if (!trigger) {
            for (const w::Instance &instance : view.instances)
                if (instance.group != 4u || ((instance.flags & w::kInstMovingPair) != 0u && instance.actor < s.actorIndex))
                    surface.beforeRank += instance.triCount;
        }
        out->surfaces.push_back(surface);
        if (trigger) ++out->blocks.triggerSurfaceCount;
    }
    out->ticksWithoutFrame = config.ticksWithoutFrame;

    MovingBlocks &b = out->blocks;
    b.surfaces = out->surfaces.data();
    b.movers = out->movers.data();
    b.keys = out->keys.data();
    b.links = out->links.data();
    b.cells = out->cells.data();
    b.tris = out->tris.data();
    b.ticksWithoutFrame = out->ticksWithoutFrame.data();
    b.surfaceCount = static_cast<std::uint32_t>(out->surfaces.size());
    b.moverCount = static_cast<std::uint32_t>(out->movers.size());
    b.keyCount = static_cast<std::uint32_t>(out->keys.size());
    b.linkCount = static_cast<std::uint32_t>(out->links.size());
    b.cellCount = static_cast<std::uint32_t>(out->cells.size());
    b.triCount = static_cast<std::uint32_t>(out->tris.size());
    b.tickWithoutFrameCount = static_cast<std::uint32_t>(out->ticksWithoutFrame.size());
    b.clock = config.blockClock == CudaBlockClock::RaceTime    ? BlockClock::RaceTime
              : config.blockClock == CudaBlockClock::RaceClock ? BlockClock::RaceClock
                                                               : BlockClock::Still;
    b.raceClockMs = config.raceClockMs;
    b.locate = &Locate;
    return true;
}

}  // namespace tw::fv
