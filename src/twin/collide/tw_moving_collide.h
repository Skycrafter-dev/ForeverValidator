// Twin: the car against the blocks that move (model/moving_blocks.h), for the processor and graphics cards. FV-free.
//
// FV tests a body that is not static on its own, ahead of its group's static records: the contacts of one of the car's
// shapes come group by group, moving blocks first, and are merged together (collide/tw_collide.h). So a shape near a
// moving block takes its contacts from both here, in that order, with C's narrow phase (cc_lanes.h: FV's bits); a car away
// from all of them takes the stage's.
#ifndef TW_MOVING_COLLIDE_H
#define TW_MOVING_COLLIDE_H

#include <cstdint>

#include "cc_lanes.h"
#include "moving_blocks.h"
#include "response.h"
#include "tw_state.h"

namespace tw::collide::moving {

namespace L = tw::exact::lanes;
namespace N = tw::collide_c::noise;
using V3 = L::V3<float>;
using I3 = L::I3<float>;

constexpr float kDirEpsSq = 1.0e-5f * 1.0e-5f;    // exact::kDirEpsSq
constexpr float kCollisionDistance = 1.0e-5f;     // exact::kCollisionDistance
constexpr float kNormalAlignment = 0.8660254f;    // PhysicsTolerance::SphereContactNormalAlignment

struct Box {
    float lo[3], hi[3];
};
TW_HD inline bool Meet(const Box &a, const Box &b) {
    return a.lo[0] <= b.hi[0] && b.lo[0] <= a.hi[0] && a.lo[1] <= b.hi[1] && b.lo[1] <= a.hi[1] && a.lo[2] <= b.hi[2] && b.lo[2] <= a.hi[2];
}

struct Shape {   // one of the car's ellipsoids and spheres
    I3 world;
    V3 rad, irad;
    float sphere;   // CarShapes::sphere
    Box box;     // around it, inflated for rounding
};

struct Record {   // RespContact's fields of the touched triangle
    float peerZ[3];
    std::uint32_t peerId;
    std::uint8_t material, flags;
};

struct Corners {   // a triangle in its surface's coordinates
    float v[9], n[3];   // n: the stored normal
};

struct Frame {   // from a surface to the unit sphere of a shape, and back (of a sphere: cc_lanes.h MakeMeshToUnitInv)
    I3 mesh, toUnit, back;
    V3 centre;     // the shape's, and how far from it triangles can touch it (CarShapes::Touch), as toUnit gives places
    float reach;
};
TW_HD inline Frame FrameOf(const Shape &shape, const I3 &mesh) {
    Frame f;
    f.mesh = mesh;
    f.toUnit = N::MakeMeshToUnitInv<true>(shape.world, shape.irad, mesh, &f.back, &shape.sphere);
    const bool round = shape.sphere > 0.0f;
    f.centre = round ? f.back.t : V3{0.0f, 0.0f, 0.0f};
    f.reach = (round ? shape.sphere : 1.0f) * N::Max(1.0f, shape.sphere);
    return f;
}

TW_HD inline Corners CornersOf(const model::MovingTri &tri) {
    Corners corners;
    for (int i = 0; i < 9; ++i) corners.v[i] = tri.v[i];
    for (int i = 0; i < 3; ++i) corners.n[i] = tri.n[i];
    return corners;
}

struct Touch {
    bool face, feature;
    V3 P, N, Sep, K;   // in the unit sphere's coordinates, of a sphere in the surface's
};
TW_HD inline Touch TouchOf(const Frame &f, float sphere, const Corners &corners) {
    Touch t{};
    const float *v = corners.v;
    V3 vu[3];
    for (int c = 0; c < 3; ++c) vu[c] = L::TPoint(f.toUnit, V3{v[3 * c], v[3 * c + 1], v[3 * c + 2]});
    // the sphere is beyond one side of the triangle's box
    const V3 centre = f.centre;
    const float reach = 1.001f * f.reach;
    const auto beyond = [reach](float at, float a, float b, float c) {
        return (a - at > reach && b - at > reach && c - at > reach) || (a - at < -reach && b - at < -reach && c - at < -reach);
    };
    if (beyond(centre.x, vu[0].x, vu[1].x, vu[2].x) || beyond(centre.y, vu[0].y, vu[1].y, vu[2].y) || beyond(centre.z, vu[0].z, vu[1].z, vu[2].z)) return t;
    const N::SphereTriangle<float> triangle = N::SphereTriangleOf<float>(f.back, sphere, V3{corners.n[0], corners.n[1], corners.n[2]});
    N::UnitContact<float, bool, true>(vu, kDirEpsSq, kCollisionDistance, &t.face, &t.feature, &t.P, &t.N, &t.Sep, &t.K, &triangle);
    return t;
}

TW_HD inline bool NearlyEqual(float value, float reference) {
    const float tol = L::Abs(reference) * 1.0e-5f;
    return reference - tol <= value && value <= reference + tol;
}

// One shape's contacts as they come, merged as FV does it: the faces first, then what no face of them absorbs.
// Triangles: I3 Mesh(source), void Get(source, tri, Corners &), Record RecordOf(source, tri).
template <int kPending, class Contacts, class Triangles>
class Merge {
public:
    TW_HD Merge(Contacts *out, int k, const Shape &shape, const Triangles &triangles)
        : out_(out), triangles_(triangles), shape_(shape), k_(k), first_(out->n) {}

    TW_HD const Frame &Take(std::uint32_t source) {
        if (source != source_) {
            source_ = source;
            frame_ = FrameOf(shape_, triangles_.Mesh(source));
        }
        return frame_;
    }
    TW_HD void Add(std::uint32_t source, std::uint32_t tri) {
        const Touch t = Again(source, tri);
        if (t.face) {
            if (Put(World(t), source, tri, true)) faceK_[faces_++] = t.K;
        } else if (t.feature) {
            if (pending_ < kPending) features_[pending_++] = {source, tri};
            else ++lost;
        }
    }
    TW_HD void Finish() {
        for (int i = 0; i < pending_; ++i) {
            const Pending &c = features_[i];
            const Touch t = Again(c.source, c.tri);
            const Touch w = World(t);
            bool absorbed = false;
            for (int j = 0; j < faces_ && !absorbed; ++j) {
                const model::RespContact &face = out_->c[first_ + j];
                const V3 &K = faceK_[j];
                absorbed = (NearlyEqual(t.K.x, K.x) && NearlyEqual(t.K.y, K.y) && NearlyEqual(t.K.z, K.z)) ||
                           kNormalAlignment < L::Dot(w.N, V3{face.N[0], face.N[1], face.N[2]});
            }
            if (!absorbed && !Put(w, c.source, c.tri, false)) return;
        }
    }
    std::uint32_t lost = 0u;

private:
    struct Pending {
        std::uint32_t source, tri;
    };
    TW_HD Touch Again(std::uint32_t source, std::uint32_t tri) {
        Corners corners;
        triangles_.Get(source, tri, corners);
        return TouchOf(Take(source), shape_.sphere, corners);
    }
    TW_HD Touch World(const Touch &t) const {
        Touch w = t;
        N::WorldPayload<float, bool, true>(frame_.mesh, frame_.back, shape_.rad, shape_.irad, t.P, t.N, t.Sep, kDirEpsSq, &w.P, &w.N, &w.Sep,
                                           &shape_.sphere);
        return w;
    }
    TW_HD bool Put(const Touch &w, std::uint32_t source, std::uint32_t tri, bool primary) {
        if (out_->n >= model::kRespMaxContacts) {
            out_->overflow = true;
            return false;
        }
        const Record record = triangles_.RecordOf(source, tri);
        model::RespContact &o = out_->c[out_->n++];
        o.P[0] = w.P.x; o.P[1] = w.P.y; o.P[2] = w.P.z;
        o.N[0] = w.N.x; o.N[1] = w.N.y; o.N[2] = w.N.z;
        o.Sep[0] = w.Sep.x; o.Sep[1] = w.Sep.y; o.Sep[2] = w.Sep.z;
        for (int a = 0; a < 3; ++a) o.peerZ[a] = record.peerZ[a];
        o.peerId = record.peerId;
        o.shape = static_cast<std::uint8_t>(k_);
        o.material = record.material;
        o.flags = static_cast<std::uint8_t>((primary ? unsigned(model::kRespPrimary) : 0u) | record.flags);
        o.pad = 0u;
        return true;
    }

    Contacts *out_;
    const Triangles &triangles_;
    const Shape &shape_;
    Frame frame_{};
    std::uint32_t source_ = 0x7FFFFFFFu;   // none
    int k_, first_, faces_ = 0, pending_ = 0;
    V3 faceK_[model::kRespMaxContacts];
    Pending features_[kPending];
};

struct Near {   // a surface that the car may touch, where it is now
    std::uint32_t surface;
    I3 mesh;
    float peerZ[3];
};
constexpr std::uint32_t kStillSource = 0x80000000u;   // a triangle's source: an index of Near[], or with this bit one of the package

TW_HD inline I3 IsoOf(const GmIso4 &m) {
    const GmMat3 &r = m.rotation;
    return I3{L::M3<float>{{V3{r.basisX.x, r.basisX.y, r.basisX.z}, V3{r.basisY.x, r.basisY.y, r.basisY.z}, V3{r.basisZ.x, r.basisZ.y, r.basisZ.z}}},
              V3{m.translation.x, m.translation.y, m.translation.z}};
}

// A surface's box where it is now, inflated for rounding.
TW_HD inline Box BoxNow(const model::MovingSurface &f, const I3 &mesh) {
    const V3 c = L::TPoint(mesh, V3{f.center[0], f.center[1], f.center[2]});
    const float center[3] = {c.x, c.y, c.z};
    Box box;
    for (int a = 0; a < 3; ++a) {
        const V3 row = L::Row(mesh.r, a);
        const float reach = (L::Abs(row.x) * f.half[0] + L::Abs(row.y) * f.half[1]) + L::Abs(row.z) * f.half[2];
        const float h = reach + (1e-3f + 1e-5f * (L::Abs(center[a]) + reach));
        box.lo[a] = center[a] - h;
        box.hi[a] = center[a] + h;
    }
    return box;
}

// Where the map's scripts have a block now (version 2.0; fv/twin_script_physics.h).
enum class BlockNow : std::uint32_t { AsMade, Placed, Gone };
// Nothing changes the blocks: FindNear's Places for every other map.
struct AsMade {
    static constexpr bool kChanges = false;
};

// The surfaces whose box meets `car` now, in FV's order; onlyTriggers: those that are race triggers, else the triggers only
// when the car looks for them in this tick. locate(blocks, mover, clockMs): a mover's place. More than `room`: *lost counts.
// places(surface, &location): BlockNow of the surface's block, with its place when scripts gave it one.
template <class Locate, class Places = AsMade>
TW_HD inline int FindNear(const model::MovingBlocks &blocks, const model::RaceClipState &state, bool onlyTriggers, const Box &car,
                          const Locate &locate, Near *near, int room, std::uint32_t *lost, const Places &places = Places{}) {
    int count = 0;
    std::uint32_t located = 0xFFFFFFFFu;
    GmIso4 location;
    const std::uint32_t begin = !onlyTriggers && state.meetsMovingTriggers == 0u ? blocks.triggerSurfaceCount : 0u;
    const std::uint32_t end = onlyTriggers ? blocks.triggerSurfaceCount : blocks.surfaceCount;
    for (std::uint32_t i = begin; i < end; ++i) {
        const model::MovingSurface &f = blocks.surfaces[i];
        if (!(f.lo[0] <= car.hi[0] && car.lo[0] <= f.hi[0] && f.lo[1] <= car.hi[1] && car.lo[1] <= f.hi[1] && f.lo[2] <= car.hi[2] &&
              car.lo[2] <= f.hi[2]))
            continue;
        const model::BlockMover &mover = blocks.movers[f.mover];
        if constexpr (Places::kChanges) {
            const BlockNow now = places(f, &location);
            if (now == BlockNow::Gone) continue;
            if (now == BlockNow::Placed) located = f.mover;
            else located = 0xFFFFFFFFu;
        }
        if (located != f.mover) {
            located = f.mover;
            location = locate(blocks, f.mover, model::BlockClockOf(blocks, state.blockTicks));
        }
        GmIso4 place = location;
        for (std::uint32_t link = 0u; link < f.linkCount; ++link) place = tmunlimiter_motion::Compose(blocks.links[f.firstLink + link], place);
        Near n;
        n.surface = i;
        n.mesh = IsoOf(place);
        if (!Meet(BoxNow(f, n.mesh), car)) continue;
        if (count == room) {
            ++*lost;
            break;
        }
        const GmVec3 &z = location.rotation.basisZ;
        n.peerZ[0] = z.x * mover.forwardLength;
        n.peerZ[1] = z.y * mover.forwardLength;
        n.peerZ[2] = z.z * mover.forwardLength;
        near[count++] = n;
    }
    return count;
}

// The triangles of a moving surface that a shape may touch, in FV's order: visit(tri). frame(): the surface's to the shape.
template <class FrameNow, class Visit>
TW_HD inline void SurfaceTriangles(const model::MovingBlocks &blocks, const Near &near, const Shape &shape, const FrameNow &frame, const Visit &visit) {
    const model::MovingSurface &f = blocks.surfaces[near.surface];
    if (!Meet(BoxNow(f, near.mesh), shape.box)) return;
    const Frame &now = frame();
    const I3 toUnit = now.toUnit;
    const V3 centre = now.centre;
    const float reach = now.reach;
    for (std::uint32_t c = f.firstCell; c < f.firstCell + f.cellCount; ++c) {
        const model::MovingCell &cell = blocks.cells[c];
        const V3 center = L::Sub(L::TPoint(toUnit, V3{cell.center[0], cell.center[1], cell.center[2]}), centre);
        const float at[3] = {center.x, center.y, center.z};
        bool beyond = false;
        for (int a = 0; a < 3; ++a) {
            const V3 row = L::Row(toUnit.r, a);
            const float h = (L::Abs(row.x) * cell.half[0] + L::Abs(row.y) * cell.half[1]) + L::Abs(row.z) * cell.half[2];
            beyond = beyond || L::Abs(at[a]) > 1.001f * (reach + h);
        }
        if (beyond) continue;
        for (std::uint32_t t = cell.firstTri; t < cell.firstTri + cell.triCount; ++t) visit(t);
    }
}

// Merge's Triangles over what moves and what stands still (Still: Mesh, Get and RecordOf of the package's, by the source
// without kStillSource).
template <class Still>
struct AllTriangles {
    const model::MovingBlocks &blocks;
    const Near *near;
    const Still &still;

    TW_HD I3 Mesh(std::uint32_t source) const { return (source & kStillSource) != 0u ? still.Mesh(source & ~kStillSource) : near[source].mesh; }
    TW_HD void Get(std::uint32_t source, std::uint32_t tri, Corners &corners) const {
        if ((source & kStillSource) != 0u) return still.Get(source & ~kStillSource, tri, corners);
        corners = CornersOf(blocks.tris[tri]);
    }
    TW_HD Record RecordOf(std::uint32_t source, std::uint32_t tri) const {
        if ((source & kStillSource) != 0u) return still.RecordOf(source & ~kStillSource, tri);
        const Near &n = near[source];
        const model::MovingSurface &f = blocks.surfaces[n.surface];
        return {{n.peerZ[0], n.peerZ[1], n.peerZ[2]}, f.peerId, static_cast<std::uint8_t>(blocks.tris[tri].material), f.flags};
    }
};

// The car's contacts with what is near and with the package. still.Of(shape): a walk over the shape's triangles of the
// package in FV's order, whose Next(rank, &source, &tri) gives the next one that comes before `rank`, or false.
template <int kPending, class Contacts, class Still>
TW_HD inline void Detect(const model::MovingBlocks &blocks, const Near *near, int count, const Shape shapes[8], const Still &still, Contacts *out,
                         std::uint32_t *lost) {
    out->n = 0;
    out->overflow = false;
    const AllTriangles<Still> triangles{blocks, near, still};
    for (int k = 0; k < 8 && !out->overflow; ++k) {
        const Shape &shape = shapes[k];
        Merge<kPending, Contacts, AllTriangles<Still>> merge(out, k, shape, triangles);
        auto walk = still.Of(shape);
        for (int i = 0; i <= count; ++i) {
            const std::uint32_t before = i < count ? blocks.surfaces[near[i].surface].beforeRank : 0xFFFFFFFFu;
            std::uint32_t source, tri;
            while (walk.Next(before, &source, &tri)) merge.Add(source | kStillSource, tri);
            if (i == count) break;
            const std::uint32_t moving = static_cast<std::uint32_t>(i);
            SurfaceTriangles(blocks, near[i], shape, [&]() -> const Frame & { return merge.Take(moving); },
                             [&](std::uint32_t t) { merge.Add(moving, t); });
        }
        merge.Finish();
        *lost += merge.lost;
    }
}

// CHmsZoneDynamic::PhysicsStep2 before the car's own step: each moving trigger looks for the car where the last tick left
// it. hit(trigger) for each contact, in order.
template <class Hit>
TW_HD inline void MeetTriggers(const model::MovingBlocks &blocks, const Near *near, int count, const Shape shapes[8], const Hit &hit) {
    for (int i = 0; i < count; ++i) {
        for (int k = 0; k < 8; ++k) {
            Frame frame{};
            SurfaceTriangles(blocks, near[i], shapes[k], [&]() -> const Frame & { return frame = FrameOf(shapes[k], near[i].mesh); },
                             [&](std::uint32_t t) {
                                 const Touch touch = TouchOf(frame, shapes[k].sphere, CornersOf(blocks.tris[t]));
                                 if (touch.face || touch.feature) hit(blocks.surfaces[near[i].surface].peerId);
                             });
        }
    }
}

}  // namespace tw::collide::moving

#endif
