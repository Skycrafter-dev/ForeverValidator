// Twin collision on a map with blocks that move: the world's stage while the car is away from all of them, and else the
// contacts with both (tw_moving_collide.h). Header-only as the other stages an ISA variant builds for itself
// (isa/tw_collision_choice.h).
#ifndef TW_MOVING_STAGE_H
#define TW_MOVING_STAGE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "race_clip_cars.h"
#include "stages.h"
#include "tw_collide.h"
#include "tw_moving_collide.h"

namespace tw::collide {

class MovingCollision final : public step::CollisionStage {
public:
    // still: the stage of what stands still, for a car of any size (TwinRaceClips::shapes); world: B's over the same
    // package. All must outlive this one.
    void Init(const step::CollisionStage &still, const ExactCollision &world, const model::TwinRaceClips &clips) {
        still_ = &still;
        world_ = &world;
        clips_ = &clips;
        for (std::uint32_t setup = 0; setup < (clips.shapes != nullptr ? clips.carCount : 1u); ++setup) {
            const CarShapes &car = clips.shapes != nullptr ? clips.shapes[setup] : world.Car();
            for (int k = 0; k < 8; ++k) {
                const CarShape &shape = car.shape[k];
                const Iso &pose = shape.wheel >= 0 ? car.wheelRest[shape.wheel] : shape.bodyPose;
                reach_ = std::max(reach_, Length(pose.t) + std::max({shape.radii[0], shape.radii[1], shape.radii[2]}) * car.Touch(k));
            }
        }
        reach_ = (reach_ + 0.01f) * 1.01f;
    }

    void Detect(const model::TwinState &s, step::SubstepContacts &out) const override { DetectCached(s, nullptr, out); }
    std::unique_ptr<step::CollisionCache> NewCache() const override { return still_->NewCache(); }
    void DetectCached(const model::TwinState &s, step::CollisionCache *cache, step::SubstepContacts &out) const override {
        if (NearSwept(s) && DetectNear(s, model::rot_from_quat(s.quat), out)) return;
        still_->DetectCached(s, cache, out);
    }
    void DetectRotated(const model::TwinState &s, const model::M3 &R, step::CollisionCache *cache, step::SubstepContacts &out) const override {
        if (NearSwept(s) && DetectNear(s, R, out)) return;
        still_->DetectRotated(s, R, cache, out);
    }
    void MeetMovingTriggers(const model::TwinState &s, const model::M3 &R, std::vector<std::uint32_t> *triggers) const override {
        triggers->clear();
        if (clips_->blocks->triggerSurfaceCount == 0u || !NearSwept(s)) return;
        moving::Shape shapes[8];
        const int count = FindNear(s, R, true, shapes);
        moving::MeetTriggers(*clips_->blocks, Found().data(), count, shapes, [&](std::uint32_t trigger) { triggers->push_back(trigger); });
    }

private:
    static float Length(const float t[3]) { return std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]); }

    static std::vector<moving::Near> &Found() {
        static thread_local std::vector<moving::Near> near;
        return near;
    }

    // whether the car may come near any place that a block goes through
    bool NearSwept(const model::TwinState &s) const {
        const model::MovingBlocks &blocks = *clips_->blocks;
        const float r = reach_ + std::max({std::fabs(s.absorb[0]), std::fabs(s.absorb[1]), std::fabs(s.absorb[2]), std::fabs(s.absorb[3])});
        for (std::uint32_t i = 0; i < blocks.surfaceCount; ++i) {
            const model::MovingSurface &f = blocks.surfaces[i];
            bool meets = true;
            for (int a = 0; a < 3; ++a) meets = meets && f.lo[a] <= s.pos[a] + r && s.pos[a] - r <= f.hi[a];
            if (meets) return true;
        }
        return false;
    }

    int FindNear(const model::TwinState &s, const model::M3 &R, bool onlyTriggers, moving::Shape shapes[8]) const {
        const CarShapes &car = clips_->shapes != nullptr ? clips_->shapes[s.raceClips.setup] : world_->Car();
        ShapePose poses[8];
        ShapePoses(car, s.pos, R, s.absorb, poses);
        Box3 boxes[8], all;
        ShapeBoxes(poses, boxes, &all);
        for (int k = 0; k < 8; ++k) {
            const float *r = poses[k].world.r, *t = poses[k].world.t, *rad = poses[k].radii;
            shapes[k].world = {{{{r[0], r[1], r[2]}, {r[3], r[4], r[5]}, {r[6], r[7], r[8]}}}, {t[0], t[1], t[2]}};
            shapes[k].rad = {rad[0], rad[1], rad[2]};
            shapes[k].irad = {1.0f / rad[0], 1.0f / rad[1], 1.0f / rad[2]};
            shapes[k].sphere = car.sphere[k];
            shapes[k].box = BoxOf(boxes[k]);
        }
        std::vector<moving::Near> &near = Found();
        near.resize(clips_->blocks->surfaceCount);
        std::uint32_t lost = 0u;
        return moving::FindNear(*clips_->blocks, s.raceClips, onlyTriggers, BoxOf(all), clips_->blocks->locate, near.data(),
                                static_cast<int>(near.size()), &lost);
    }
    static moving::Box BoxOf(const Box3 &b) { return {{b.lo[0], b.lo[1], b.lo[2]}, {b.hi[0], b.hi[1], b.hi[2]}}; }

    // The package's triangles, for moving::Detect. A source is an instance.
    struct Still {
        const ExactCollision &world;
        const world::WorldPackView &view;

        moving::I3 Mesh(std::uint32_t instance) const {
            const float *m = view.instances[instance].iso;
            return {{{{m[0], m[1], m[2]}, {m[3], m[4], m[5]}, {m[6], m[7], m[8]}}}, {m[9], m[10], m[11]}};
        }
        void Get(std::uint32_t instance, std::uint32_t t, moving::Corners &out) const {
            const world::Model &model = view.models[view.instances[instance].model];
            const world::ModelTri &corners = view.modelTris[model.firstTri + view.triInfo[t].modelTri];
            for (int c = 0; c < 3; ++c) {
                const world::Vec3f &p = view.modelVerts[model.firstVert + corners.v[c]];
                out.v[3 * c] = p.x;
                out.v[3 * c + 1] = p.y;
                out.v[3 * c + 2] = p.z;
                out.n[c] = corners.n[c];
            }
        }
        moving::Record RecordOf(std::uint32_t, std::uint32_t t) const {
            const Tri &tri = view.tris[t];
            const world::Actor &actor = view.ActorOf(tri);
            const std::uint16_t trigger = view.triInfo[t].trigger;
            return {{actor.peerZ[0], actor.peerZ[1], actor.peerZ[2]},
                    trigger != world::kNoTrigger ? static_cast<std::uint32_t>(trigger) : actor.peerId,
                    static_cast<std::uint8_t>(tri.meta & kMetaMaterialMask),
                    model::RespPeerFlags(trigger != world::kNoTrigger, (actor.flags & world::kActorCollisionStatic) != 0u)};
        }

        class Walk {
        public:
            Walk(const Still &still, const moving::Shape &shape) : view_(still.view), order_(Order()) {
                order_.clear();
                Box3 q;
                for (int a = 0; a < 3; ++a) {
                    q.lo[a] = shape.box.lo[a];
                    q.hi[a] = shape.box.hi[a];
                }
                still.world.Bvh().Query(q, [&](std::uint32_t t) { order_.push_back({view_.triInfo[t].fvOrder, t}); });
                std::sort(order_.begin(), order_.end());
            }
            bool Next(std::uint32_t rank, std::uint32_t *source, std::uint32_t *tri) {
                if (next_ == order_.size() || order_[next_].first >= rank) return false;
                *tri = order_[next_++].second;
                *source = view_.triInfo[*tri].instance;
                return true;
            }

        private:
            static std::vector<std::pair<std::uint32_t, std::uint32_t>> &Order() {
                static thread_local std::vector<std::pair<std::uint32_t, std::uint32_t>> order;
                return order;
            }
            const world::WorldPackView &view_;
            std::vector<std::pair<std::uint32_t, std::uint32_t>> &order_;
            std::size_t next_ = 0u;
        };
        Walk Of(const moving::Shape &shape) const { return Walk(*this, shape); }
    };

    // false: no block is there now
    bool DetectNear(const model::TwinState &s, const model::M3 &R, step::SubstepContacts &out) const {
        moving::Shape shapes[8];
        const int count = FindNear(s, R, false, shapes);
        if (count == 0) return false;
        std::uint32_t lost = 0u;
        moving::Detect<kPending>(*clips_->blocks, Found().data(), count, shapes, Still{*world_, world_->View()}, &out, &lost);
        if (lost != 0u) out.overflow = true;
        return true;
    }
    static constexpr int kPending = 512;

    const step::CollisionStage *still_ = nullptr;
    const ExactCollision *world_ = nullptr;
    const model::TwinRaceClips *clips_ = nullptr;
    float reach_ = 0.0f;   // from the car's position to the farthest point of its shapes, without the wheels' absorb
};

}  // namespace tw::collide

#endif
