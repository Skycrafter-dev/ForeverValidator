// One car that takes its ticks beside others (batch/host_cars.h) while its owner has a part in each tick: on a map with scripts
// they run before a tick, may change the car's numbers between two of its steps, and hear of the race triggers it touches.
// The owner is the code around the ISA variants, so these calls lead from a variant back to it. FV-free.
#ifndef TW_STEP_HOST_CAR_H
#define TW_STEP_HOST_CAR_H

#include <cstdint>

#include "car_force_consts.h"
#include "response.h"
#include "stages.h"
#include "tick.h"

namespace tw {
namespace step {

class HostCar {
public:
    virtual ~HostCar() = default;
    // The tick's begin and its plan (TickBegin, Plan) on `state`; the inputs are in tick().in then.
    virtual void Begin() = 0;
    // Before a step of h seconds, only if *changed: the numbers are made again, and tick().in may be another.
    virtual void Change() = 0;
    // A step's forces and its integration on `state`, for a car that has the matrix of its place (TwinState::placedRot). post:
    // the body's rotation after it.
    virtual void Move(float h, model::CarForceOut &out, model::M3 &post) = 0;
    // The collision at `state` (its place, its wheels and raceClips), if the lanes can't have it.
    virtual void Detect(SubstepContacts &out) = 0;
    // With ownDetect: whether they can, for a car at `state`; and whether what they found is what Detect finds.
    virtual bool DetectsAlone() = 0;
    virtual bool Accepts(const SubstepContacts &found) = 0;
    // The response, race triggers and all, on `state`. post: the body's rotation after the integration. start: as
    // this step found the car (only if the race was not over then), `elapsed` seconds after the tick began.
    virtual void Respond(const model::CarForceOut &f, const model::M3 &post, const SubstepContacts &contacts, const model::TwinState &start,
                         double elapsed, float h, model::RespTick &counts) = 0;
    // The tick's end on `state`. finished: the race ended in one of its steps.
    virtual void End(const model::RespTick &counts, bool finished) = 0;

    model::TwinState *state = nullptr;
    const model::CarForceConsts *car = nullptr;
    const model::WaterZone *water = nullptr;     // the same one for all
    const std::uint32_t *changed = nullptr;
    float *push = nullptr;                       // [3]: moves the car in its next step, on top of its speed, which takes it
    float pushed[3] = {};                        // ... the one of the present step
    TickContext *tick = nullptr;
    bool ownDetect = false;                      // the map has more to collide with, or the car other shapes, than the lanes know
    bool respondsAlone = false;                  // every contact is for the owner
};

}  // namespace step
}  // namespace tw

#endif
