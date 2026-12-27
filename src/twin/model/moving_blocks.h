// Twin: the blocks of a TMUnlimiter map that move (engine/scene/tmunlimiter_motion_steps.h). They are not in the world
// package, whose tables are for what stands still: the collision tests them one by one where they are right now
// (collide/tw_moving_collide.h). A map without them has none of this (TwinRaceClips::blocks is null).
#ifndef TW_MOVING_BLOCKS_H
#define TW_MOVING_BLOCKS_H

#include <cstdint>

#include "engine/scene/tmunlimiter_motion_steps.h"
#include "tw_math_config.h"

namespace tw::model {

struct BlockMover {
    GmIso4 blockLocation;
    float forwardLength;               // of the axis that its boosters push along
    std::uint32_t wave, firstKey, keyCount;
};
struct MovingSurface {
    float lo[3], hi[3];                // a box around every place it goes through
    float center[3], half[3];          // its own box
    std::uint32_t mover;
    std::uint32_t firstLink, linkCount;   // its place is each of the links in turn, applied to the mover's
    std::uint32_t firstCell, cellCount;
    std::uint32_t beforeRank;          // it comes before this triangle of the package (TriInfo::fvOrder)
    std::uint32_t peerId;              // RespContact's
    std::uint8_t flags, pad[3];
};
struct MovingCell {                    // up to 16 of a surface's triangles, in FV's order
    float center[3], half[3];
    std::uint32_t firstTri, triCount;
};
struct MovingTri {
    float v[9], n[3];                  // the surface's own coordinates; its stored normal
    std::uint32_t material;
};

enum class BlockClock : std::uint32_t { Still, RaceClock, RaceTime };   // CudaBlockClock

struct MovingBlocks {
    const MovingSurface *surfaces = nullptr;   // in FV's order, race triggers first
    const BlockMover *movers = nullptr;
    const tmunlimiter_motion::Key *keys = nullptr;
    const GmIso4 *links = nullptr;
    const MovingCell *cells = nullptr;
    const MovingTri *tris = nullptr;
    const std::uint32_t *ticksWithoutFrame = nullptr;   // sorted
    std::uint32_t surfaceCount = 0u, triggerSurfaceCount = 0u, moverCount = 0u, keyCount = 0u, linkCount = 0u, cellCount = 0u, triCount = 0u,
                  tickWithoutFrameCount = 0u;
    BlockClock clock = BlockClock::Still;
    std::uint32_t raceClockMs = 0u;
    // Where a mover is, FV's bits. (The host's; a device has its own.)
    GmIso4 (*locate)(const MovingBlocks &blocks, std::uint32_t mover, std::uint32_t clockMs) = nullptr;
};

// Their clock as RaceClipState::blockTicks holds it, in ticks, and back. The race's clock counts from a tick before the race's
// first (ReplaySimulationRuntime::Start).
TW_HD inline std::uint32_t BlockTicksOf(const MovingBlocks &blocks, std::uint32_t clockMs) {
    if (blocks.clock != BlockClock::RaceClock) return clockMs / 10u;
    return (clockMs - blocks.raceClockMs + 10u) / 10u;
}
TW_HD inline std::uint32_t BlockClockOf(const MovingBlocks &blocks, std::uint32_t ticks) {
    if (blocks.clock != BlockClock::RaceClock) return ticks * 10u;
    return blocks.raceClockMs + ticks * 10u - 10u;
}

// The blocks' clock after a tick (ReplaySimulationRuntime::State::MoveBlocks).
TW_HD inline std::uint32_t BlockClockAfterTick(const MovingBlocks &blocks, std::uint32_t clockMs, std::uint32_t tickMs, bool raceStarted,
                                               std::uint32_t raceStartMs) {
    if (blocks.clock == BlockClock::Still) return clockMs;
    std::uint32_t begin = 0u, end = blocks.tickWithoutFrameCount;
    while (begin < end) {
        const std::uint32_t middle = begin + (end - begin) / 2u;
        if (blocks.ticksWithoutFrame[middle] == tickMs) return clockMs;
        if (blocks.ticksWithoutFrame[middle] < tickMs) begin = middle + 1u;
        else end = middle;
    }
    if (blocks.clock == BlockClock::RaceClock) return blocks.raceClockMs + tickMs;
    return raceStarted && tickMs + 10u > raceStartMs ? tickMs + 10u - raceStartMs : 0u;   // the next tick's race time
}

// Whether the car looks for moving triggers in its step: it does not stand as the tick begins (PrepareCollisions).
TW_HD inline bool MeetsTriggers(const float vel[3]) {
    return vel[1] * vel[1] + vel[0] * vel[0] + vel[2] * vel[2] > 1.0e-5f;
}


}  // namespace tw::model

#endif
