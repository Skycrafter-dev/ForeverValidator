// Twin collision for a car whose size changes during the race (a clip or a trigger of a TMUnlimiter map): a stage
// for each size over the same world, picked by the car's setup. A cache that another size's stage filled counts as
// empty (the stages' owner keys), and a map whose car keeps its size has none of this.
// Header-only for the same reason as tw_collision_choice.h.
#ifndef TW_ISA_SIZED_COLLISION_H
#define TW_ISA_SIZED_COLLISION_H

#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "atlas_stage.h"
#include "race_clip_cars.h"
#include "tw_collision_choice.h"

namespace tw::collision_choice {

class SizedCollision final : public step::CollisionStage {
public:
    // b, c: the built stages for the car's usual size, whose tables of the world the others share.
    bool Init(const world::WorldPackView &view, const model::TwinRaceClips &clips, const Choice &choice,
              const collide::ExactCollision &b, const collide_c::CcCollision &c, std::string *error) {
        std::vector<const collide::CarShapes *> sizes;
        for (std::uint32_t setup = 0; setup < clips.carCount; ++setup) {
            const collide::CarShapes &car = clips.shapes[setup];
            std::size_t i = 0;
            while (i < sizes.size() && std::memcmp(sizes[i], &car, sizeof car) != 0) ++i;
            if (i == sizes.size()) {
                std::unique_ptr<step::CollisionStage> stage = Make(view, car, choice, b, c, error);
                if (!stage) return false;
                sizes.push_back(&car);
                stages_.push_back(std::move(stage));
            }
            ofSetup_.push_back(stages_[i].get());
        }
        return true;
    }

    void Detect(const model::TwinState &s, step::SubstepContacts &out) const override { Of(s).Detect(s, out); }
    std::unique_ptr<step::CollisionCache> NewCache() const override { return stages_.front()->NewCache(); }
    void DetectCached(const model::TwinState &s, step::CollisionCache *cache, step::SubstepContacts &out) const override {
        Of(s).DetectCached(s, cache, out);
    }
    void DetectRotated(const model::TwinState &s, const model::M3 &R, step::CollisionCache *cache,
                       step::SubstepContacts &out) const override {
        Of(s).DetectRotated(s, R, cache, out);
    }

private:
    static std::unique_ptr<step::CollisionStage> Make(const world::WorldPackView &view, const collide::CarShapes &car, const Choice &choice,
                                                      const collide::ExactCollision &b, const collide_c::CcCollision &c, std::string *error) {
        if (choice.useAtlas) {
            auto stage = std::make_unique<atlas::AtlasCollision>();
            if (!stage->Init(view, car, error)) return nullptr;
            return stage;
        }
        if (choice.useC) {
            auto stage = std::make_unique<collide_c::CcCollision>();
            if (!stage->Init(view, car, error, choice.c, &c)) return nullptr;
            return stage;
        }
        auto stage = std::make_unique<collide::ExactCollision>();
        if (!stage->Init(view, car, error, choice.b, &b)) return nullptr;
        return stage;
    }
    const step::CollisionStage &Of(const model::TwinState &s) const { return *ofSetup_[s.raceClips.setup]; }

    std::vector<std::unique_ptr<step::CollisionStage>> stages_;   // one a size
    std::vector<const step::CollisionStage *> ofSetup_;
};

}  // namespace tw::collision_choice

#endif
