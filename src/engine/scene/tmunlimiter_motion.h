#ifndef TMNF_TMUNLIMITER_MOTION_H
#define TMNF_TMUNLIMITER_MOTION_H

#include <cstdint>
#include <memory>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/game/tmunlimiter_map.h"
#include "engine/scene/tmunlimiter_motion_steps.h"

// Where a moving block is when its clock shows this time, given the location it
// was placed at.
GmIso4 TMUnlimiterMovedLocation(const TMUnlimiterMotion &motion,
                                const GmIso4 &placed,
                                std::uint32_t clockMs);

// The same from keys that are worked out once.
std::vector<tmunlimiter_motion::Key> TMUnlimiterMotionKeys(
        const TMUnlimiterMotion &motion);
GmIso4 TMUnlimiterMovedLocation(const tmunlimiter_motion::Keys &motion,
                                const GmIso4 &placed,
                                std::uint32_t clockMs);
GmIso4 TMUnlimiterMovedLocation(
        const std::vector<tmunlimiter_motion::Key> &keys,
        TMUnlimiterMotion::Wave wave,
        const GmIso4 &placed,
        std::uint32_t clockMs);

// What moves a part of a block. Every part moves from the place of its block,
// the trigger too, wherever it hangs on the block at rest.
struct TMUnlimiterMover {
    std::shared_ptr<const TMUnlimiterMotion> motion;
    GmIso4 blockLocation{};
};

#endif
