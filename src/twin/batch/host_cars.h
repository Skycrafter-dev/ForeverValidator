// Up to 16 cars with an owner each (step/host_car.h) through one tick, side by side: what step::RunTick does with each alone, bit
// for bit, with the wide kernels for all steps in which the owner has no part. The kernels are the batch runner's
// (batch_runner.h); a policy of FV's own steps only (PolicyConfig::Fv: no speculation, no longer steps).
#ifndef TW_BATCH_HOST_CARS_H
#define TW_BATCH_HOST_CARS_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include "batch_runner.h"
#include "host_car.h"

namespace tw {
namespace batch {

class HostCars {
public:
    static constexpr int L = 16;
    // stage: of what stands still, for a car of the usual shapes. detect: its lanes, 16 at a time.
    HostCars(const step::CollisionStage &stage, const LaneDetect &detect) : detect_(&detect) {
        std::memset(static_cast<void *>(&s_), 0, sizeof s_);
        std::memset(static_cast<void *>(&start_), 0, sizeof start_);
        std::memset(static_cast<void *>(&in_), 0, sizeof in_);
        std::memset(static_cast<void *>(&h_), 0, sizeof h_);
        for (int l = 0; l < L; ++l) {
            kept_[l] = stage.NewCache();
            caches_[l] = kept_[l].get();
            points_[l] = contacts_[l].c;
        }
    }

    // cars[l]: null for none; the same one from tick to tick keeps its cache.
    void Tick(int count, step::HostCar *const *cars) {
        std::uint32_t all = 0u;
        for (int l = 0; l < count; ++l) if (cars[l] != nullptr) all |= 1u << l;
        ForEach(all, [&](int l) {
            step::HostCar &c = *cars[l];
            c.Begin();
            Run &r = run_[l];
            r = Run{};
            r.n = c.tick->plan.n;
            r.remaining = c.tick->dt;
            if (r.n > 1u) r.split = r.remaining / math::from_u32(r.n);
            TakeInputs(l, c);
            model::TwinLoadLane(&s_, l, *c.state);
            tick_.wheelContacts[l] = tick_.bodyContacts[l] = 0u;
            for (int a = 0; a < 3; ++a) tick_.bodyNormalSum[a][l] = 0.0f;
        });
        FindGroups(all, cars);
        for (std::uint32_t going = all; going != 0u;) going = Step(going, cars);
        ForEach(all, [&](int l) {
            Store(s_, l, cars[l]->state);
            cars[l]->End(Counts(l), run_[l].finished);
        });
    }

private:
    struct Run {   // of a car through its tick (step::ForEachSubstepDt)
        std::uint32_t n = 1u, sub = 0u;
        float remaining = 0.0f, split = 0.0f;
        double elapsed = 0.0;
        bool finished = false;
    };
    template <class Each>
    TW_INLINE static void ForEach(std::uint32_t lanes, Each &&each) {
        for (; lanes != 0u; lanes &= lanes - 1u) each(__builtin_ctz(lanes));
    }

    // One step of every car in `going`; returns those with another one in this tick.
    std::uint32_t Step(std::uint32_t going, step::HostCar *const *cars) {
        std::uint32_t remade = 0u, placed = 0u;
        ForEach(going, [&](int l) {
            const Run &r = run_[l];
            h_[l] = r.sub + 1u < r.n ? r.split : r.remaining;
            if (s_.placedRot[0][l] != 0u) placed |= 1u << l;
            if (*cars[l]->changed == 0u) return;
            cars[l]->Change();
            TakeInputs(l, *cars[l]);
            remade |= 1u << l;
        });
        if (remade != 0u) FindGroups(going, cars);
        std::memcpy(static_cast<void *>(&start_), &s_, sizeof s_);

        // forces and integration
        ByCar(going & ~placed, cars, [&](const model::CarForceConsts &k, std::uint32_t lanes, bool only) {
            model::CarForceOutL<L> &out = only ? force_ : someForce_;
            float(&post)[9][L] = only ? post_ : somePost_;
            model::CarForcesL<L>(k, cars[__builtin_ctz(going)]->water, s_, in_, h_, out, lanes);
            model::CarIntegrateL<L>(k, s_, out, h_, lanes, post);
            if (only) return;
            Take(lanes, out.poseRot, force_.poseRot);
            Take(lanes, out.posePos, force_.posePos);
            Take(lanes, post, post_);
        });
        ForEach(placed, [&](int l) {
            Store(s_, l, cars[l]->state);
            model::CarForceOut f;
            model::M3 post;
            cars[l]->Move(h_[l], f, post);
            for (int i = 0; i < 9; ++i) force_.poseRot[i][l] = f.poseRot[i];
            for (int i = 0; i < 3; ++i) force_.posePos[i][l] = f.posePos[i];
            const float p[9] = {post.c0.x, post.c0.y, post.c0.z, post.c1.x, post.c1.y, post.c1.z, post.c2.x, post.c2.y, post.c2.z};
            for (int i = 0; i < 9; ++i) post_[i][l] = p[i];
            model::TwinLoadLane(&s_, l, *cars[l]->state);
        });
        ForEach(going, [&](int l) {   // (scripts::Shift)
            step::HostCar &c = *cars[l];
            for (int a = 0; a < 3; ++a) {
                c.pushed[a] = c.push[a];
                c.push[a] = 0.0f;
                s_.pos[a][l] = s_.pos[a][l] + c.pushed[a] * h_[l];
            }
        });

        // contacts
        std::uint32_t alone = 0u, touching = 0u, theirs = 0u;
        ForEach(going, [&](int l) {
            if (s_.placedRot[0][l] == 0u && !cars[l]->ownDetect) return;
            model::TwinState &s = *cars[l]->state;
            for (int a = 0; a < 3; ++a) s.pos[a] = s_.pos[a][l];
            for (int a = 0; a < 4; ++a) s.quat[a] = s_.quat[a][l];
            for (int w = 0; w < 4; ++w) s.absorb[w] = s_.absorb[w][l];
            s.placedRot = static_cast<decltype(s.placedRot)>(s_.placedRot[0][l]);
            if (s.placedRot != 0u || cars[l]->DetectsAlone()) alone |= 1u << l;
        });
        const std::uint32_t rows = going & ~alone;
        if (rows != 0u) {
            detect_->DetectRows16(s_.pos, s_.quat, s_.absorb, rows, caches_, contacts_);
            ForEach(rows, [&](int l) { if (cars[l]->ownDetect && !cars[l]->Accepts(contacts_[l])) alone |= 1u << l; });
        }
        ForEach(alone, [&](int l) { cars[l]->Detect(contacts_[l]); });
        ForEach(going, [&](int l) {
            const step::SubstepContacts &c = contacts_[l];
            counts_[l] = c.n;
            if (c.n <= 0) return;
            bool his = cars[l]->respondsAlone;
            for (int i = 0; i < c.n && !his; ++i) his = (c.c[i].flags & model::kRespTrigger) != 0u;
            (his ? theirs : touching) |= 1u << l;
        });

        // the response
        ByCar(touching, cars, [&](const model::CarForceConsts &k, std::uint32_t lanes, bool) {
            model::RespondLanes<L>(k, s_, post_, force_.poseRot, lanes, points_, counts_, tick_, out_);
        });
        ForEach(theirs, [&](int l) {
            step::HostCar &c = *cars[l];
            Store(s_, l, c.state);
            const bool over = c.state->raceCompleted != 0u;
            if (!over) {
                before_ = *c.state;   // (raceClips; it changes between ticks only)
                Store(start_, l, &before_);
            }
            model::CarForceOut f;
            for (int i = 0; i < 9; ++i) f.poseRot[i] = force_.poseRot[i][l];
            for (int i = 0; i < 3; ++i) f.posePos[i] = force_.posePos[i][l];
            float p[9];
            for (int i = 0; i < 9; ++i) p[i] = post_[i][l];
            model::RespTick counts = Counts(l);
            c.Respond(f, RotOfColumns(p), contacts_[l], before_, run_[l].elapsed, h_[l], counts);
            tick_.wheelContacts[l] = counts.wheelContacts;
            tick_.bodyContacts[l] = counts.bodyContacts;
            for (int a = 0; a < 3; ++a) tick_.bodyNormalSum[a][l] = counts.bodyNormalSum[a];
            if (!over && c.state->raceCompleted != 0u) run_[l].finished = true;
            model::TwinLoadLane(&s_, l, *c.state);
        });

        std::uint32_t more = 0u;
        ForEach(going, [&](int l) {
            Run &r = run_[l];
            ++cars[l]->tick->substepsRun;
            r.elapsed += static_cast<double>(h_[l]);
            if (r.sub + 1u >= r.n) return;
            r.remaining = r.remaining - r.split;
            ++r.sub;
            more |= 1u << l;
        });
        return more;
    }

    void TakeInputs(int l, const step::HostCar &c) {
        const model::CarTickIn &in = c.tick->in;
        in_.gas[l] = in.gas;
        in_.brake[l] = in.brake;
        in_.steer[l] = in.steer;
        in_.tickMs[l] = in.tickMs;
        in_.oldScale[l] = in.oldScale;
        in_.oldDamping[l] = in.oldDamping;
        for (int a = 0; a < 3; ++a) in_.gravity[a][l] = in.gravity[a];
    }
    model::RespTick Counts(int l) const {
        return {tick_.wheelContacts[l], tick_.bodyContacts[l], {tick_.bodyNormalSum[0][l], tick_.bodyNormalSum[1][l], tick_.bodyNormalSum[2][l]}};
    }
    // Lane l into a TwinState whose raceClips stay (no lane field).
    static void Store(const model::TwinLanes<L> &from, int l, model::TwinState *to) {
        const model::RaceClipState clips = to->raceClips;
        model::TwinStoreLane(from, l, to);
        to->raceClips = clips;
    }
    // The lanes whose cars have the same numbers: like_[l] is the first of them. (All but the fake texture, which is the map's.)
    void FindGroups(std::uint32_t lanes, step::HostCar *const *cars) {
        for (std::uint32_t left = lanes; left != 0u;) {
            const int first = __builtin_ctz(left);
            ForEach(left, [&](int l) {
                if (l != first && std::memcmp(cars[l]->car, cars[first]->car, offsetof(model::CarForceConsts, fakeTextureRed)) != 0) return;
                like_[l] = first;
                left &= ~(1u << l);
            });
        }
    }
    // One call for each kind of car in `lanes`: each(numbers, its lanes, whether it is the only one).
    template <class Each>
    void ByCar(std::uint32_t lanes, step::HostCar *const *cars, Each &&each) {
        for (std::uint32_t left = lanes; left != 0u;) {
            const int first = like_[__builtin_ctz(left)];
            std::uint32_t same = 0u;
            ForEach(left, [&](int l) { if (like_[l] == first) same |= 1u << l; });
            each(*cars[__builtin_ctz(same)]->car, same, same == lanes);
            left &= ~same;
        }
    }
    template <int N>
    static void Take(std::uint32_t lanes, const float (&from)[N][L], float (&to)[N][L]) {
        using F = math::vf<L>;
        const auto mask = model::MaskOf<F>(lanes);
        for (int i = 0; i < N; ++i) select(mask, F::load(from[i]), F::load(to[i])).store(to[i]);
    }

    const LaneDetect *detect_;
    std::unique_ptr<step::CollisionCache> kept_[L];
    step::CollisionCache *caches_[L] = {};
    Run run_[L];
    int like_[L] = {}, counts_[L] = {};
    const model::RespContact *points_[L] = {};
    alignas(64) model::TwinLanes<L> s_, start_;   // start_: as the present step found the cars
    alignas(64) model::CarTickInL<L> in_;
    alignas(64) float h_[L];
    alignas(64) model::CarForceOutL<L> force_, someForce_;
    alignas(64) float post_[9][L], somePost_[9][L];
    alignas(64) model::RespTickLanes<L> tick_;
    model::RespOut out_[L];
    model::TwinState before_{};
    step::SubstepContacts contacts_[L];
};

}  // namespace batch
}  // namespace tw

#endif
