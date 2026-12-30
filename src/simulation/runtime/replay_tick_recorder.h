#ifndef TMNF_VALIDATOR_REPLAY_TICK_RECORDER_H
#define TMNF_VALIDATOR_REPLAY_TICK_RECORDER_H

#include "engine/game/trackmania_race.h"
#include "engine/scene/scene_vehicle_car.h"
#include "simulation/control/replay_control_timeline.h"
#include "simulation/runtime/replay_dyna_frame_state.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <forevervalidator/validation.h>

// What ticks that run back to back leave behind for somebody who looks at
// them afterwards: the car's body, its controls and the race's progress, but
// not what costs more to work out than to calculate on.
struct ReplayTickRecorder {
    struct Tick {
        ReplayDynaFrameState frame{};
        ReplayVehicleControlState controls{};
        ReplayRaceProgress race{};
        GmVec3 carScale{1.0f, 1.0f, 1.0f};
        std::uint32_t carNumber = 0u;
        std::uint32_t respawnCount = 0u;
    };
    struct Event {
        std::size_t tick = 0u;
        ReplayAcceptedCheckpointEvent event{};
    };

    void Begin(std::size_t count) {
        if (ticks.size() < count) {
            ticks.resize(count);
        }
        if (keepsConditions && conditions.size() < count) {
            conditions.resize(count);
        }
        if (keepsShapes && shapes.size() < count) {
            shapes.resize(count);
        }
        size = 0u;
        events.clear();
        overAt = std::numeric_limits<std::size_t>::max();
        finishTimeMs.reset();
        finishTime.reset();
    }

    // At least as long as the ticks to come; the first size of them are done.
    std::vector<Tick> ticks;
    std::size_t size = 0u;
    std::vector<Event> events;
    // The first tick that has the race over, completed or given up.
    std::size_t overAt = std::numeric_limits<std::size_t>::max();
    // What the ticks leave of the car but its drive, one for each, if wanted.
    struct Condition {
        CSceneVehicleCar::SConditionState car{};
        std::optional<std::uint32_t> stuntsScore;
    };
    bool keepsConditions = false;
    std::vector<Condition> conditions;
    // The wheels where the tick left them, with radii of 0 where one has no
    // shape, and the clock of moving blocks.
    struct Shapes {
        struct Wheel {
            GmIso4 pose{};
            GmVec3 radii{0.0f, 0.0f, 0.0f};
            bool hasShape = false;
        };
        std::array<Wheel, 4u> wheels{};
        std::uint32_t blockClockMs = 0u;
    };
    bool keepsShapes = false;
    std::vector<Shapes> shapes;
    // Until now, for the ticks to come.
    std::uint32_t respawnCount = 0u;
    // Of the first tick that has the race completed.
    std::optional<std::uint32_t> finishTimeMs;
    std::optional<forevervalidator::FinishTimeEstimate> finishTime;
};

#endif
