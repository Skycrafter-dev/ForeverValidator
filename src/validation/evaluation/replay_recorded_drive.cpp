#include "validation/evaluation/replay_recorded_drive.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "engine/game/game_random_sequence.h"
#include "format/replay/replay_file.h"
#include "simulation/control/replay_control_plan.h"
#include "simulation/runtime/replay_deterministic_execution.h"
#include "simulation/runtime/replay_simulation_definition.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "validation/evaluation/replay_recorded_run.h"
#include "validation/evaluation/replay_validation_result.h"
namespace {

// A frame at 10 fps. Below that the game itself slows the race down.
constexpr std::uint8_t MostTicksToFrame = 10u;
// A clip can start without the car's path showing it before the next ones do.
constexpr std::size_t CrossingsBack = 3u;
// The race's clock changes a flight after a respawn, for as long as the clock
// is below the car's air control time. It shows this many positions later at
// most.
constexpr std::size_t ClockSamples = 20u;
// The race's clock when it has been running for longer than any air control
// time.
constexpr std::uint32_t LongRunningClockMs = 0x40000000u;
constexpr std::uint32_t TickMs = 10u;
constexpr std::uint32_t SampleMs = 100u;

// How far back a block's motion can have changed the car without its recorded
// positions showing it.
constexpr std::size_t MotionSamplesBack = 2u;
// What a moving block's clock, or the frames, have to give to be the right
// ones: so many recorded positions more.
constexpr std::size_t MotionSamplesGained = 5u;
// The clocks that come closest are tried with every way the game can have
// drawn its frames, and at most so many drives are followed at a time.
constexpr std::size_t MotionClocksTried = 12u;
constexpr std::size_t MotionDrives = 24u;
// Where scripts look at every frame. The game draws nearly the same number of
// frames in every tick, and at most so many: 1000 fps.
constexpr std::uint32_t MostFramesInTick = 10u;
constexpr std::size_t MostScriptDrives = 4096u;
// The blocks of a map have few periods; their clocks together can have more
// values than can be told apart.
constexpr std::uint64_t MostBlockClocks = 100000u;

using Snapshot = std::shared_ptr<const ReplaySimulationInstanceClone>;

// The car at the last recorded position before it reached a clip. Without a
// snapshot: it did so before the first position, during the countdown.
struct CrossingStart {
    std::size_t sample = 0u;
    Snapshot snapshot;
};

// The samples reproduced from the start on, and where each clip was reached.
struct DriveRun {
    std::size_t exactSamples = 0u;
    std::vector<CrossingStart> crossings;
    // One past the last sample of a flight that the race's clock changes.
    std::size_t clockedSamples = 0u;
    // The last positions, when blocks move.
    std::vector<CrossingStart> recent;
    // How far the car is from the first recorded position it does not give.
    float missedBy = std::numeric_limits<float>::infinity();
};

std::uint32_t AirControlMs(const ReplaySimulationDefinition &definition) {
    std::uint32_t longest = definition.vehicle.tuning.bodyAirResponse
                                    .airControlMemoryTickWindow;
    for (const RaceCarSetup &setup : definition.raceClips.setups) {
        longest = std::max(longest, setup.tuning.bodyAirResponse
                                            .airControlMemoryTickWindow);
    }
    return longest;
}

class DriveSearch {
public:
    DriveSearch(const ReplayFile &replayFile,
                    ReplaySimulationSession &session,
                    const ReplaySimulationDefinition &definition,
                    ReplayControlPlan plan,
                    bool wholeRace)
        : session_(session),
          definition_(definition),
          plan_(std::move(plan)),
          seed_(RecordedValidationSeed(replayFile)) {
        // After the finish the game drives the car on its own.
        const std::optional<std::int32_t> raceTimeMs =
                replayFile.InputTimeline().Metadata().raceTimeMs;
        const std::size_t racedSamples =
                raceTimeMs.value_or(-1) < 0
                        ? std::numeric_limits<std::size_t>::max()
                        : replayFile.GhostTrajectory().CountThrough(
                                  *raceTimeMs);
        // The game records the position a tick starts from.
        for (std::size_t tick = 1u; tick < plan_.ticks.size(); ++tick) {
            if (!plan_.ticks[tick].comparisonTarget.has_value()) continue;
            if (samples_.size() == racedSamples) break;
            samples_.push_back(tick);
            // Without clips only the clock is left to find.
            if (!wholeRace && !definition_.raceClips.Active() &&
                definition_.blockPeriodsMs.empty() &&
                plan_.ticks[tick].timeMs >= AirControlMs(definition_)) {
                ++samplesAfterClock_;
                if (samplesAfterClock_ == ClockSamples) break;
            }
        }
    }

    RecordedDrive Run() {
        RecordedDrive drive{definition_.raceClockMs, {}, {}, {}, false};
        SetDelays({});
        if (samples_.empty() || !Start()) return drive;
        DriveRun best = Follow(0u, 0u, {});
        std::vector<std::uint8_t> &delays = drive.clipStartDelays;
        while (best.exactSamples < samples_.size()) {
            const std::size_t reached = best.crossings.size();
            Improvement better;
            for (std::size_t back = 1u;
                 back <= std::min(reached, CrossingsBack); ++back) {
                TryDelays(best, delays, reached - back, 1u, better);
            }
            // Two clips can start between the same two recorded positions.
            if (!better.found && reached >= 2u) {
                TryDelays(best, delays, reached - 2u, 2u, better);
            }
            if (!better.found &&
                best.exactSamples < best.clockedSamples + ClockSamples) {
                TryClocks(best, delays, better);
            }
            if (!better.found && !best.recent.empty()) {
                TryMotion(best, delays, better);
            }
            if (!better.found) break;
            delays = std::move(better.delays);
            best = std::move(better.run);
        }
        drive.raceClockMs = definition_.raceClockMs;
        drive.ticksWithoutFrame = definition_.ticksWithoutFrame;
        drive.ticksWithMoreFrames = definition_.ticksWithMoreFrames;
        while (!delays.empty() && delays.back() == 0u) delays.pop_back();
        drive.repeats = best.exactSamples == samples_.size();
        return drive;
    }

private:
    // Ticks after which the game did not draw one frame.
    struct Frames {
        std::vector<std::uint32_t> without;
        std::vector<std::uint32_t> more;
        std::size_t Size() const { return without.size() + more.size(); }
    };
    struct Improvement {
        bool found = false;
        std::vector<std::uint8_t> delays;
        DriveRun run;
        Frames frames;
    };

    // Every delay of the crossings from first on, count of them.
    void TryDelays(const DriveRun &best, const std::vector<std::uint8_t> &delays,
                   std::size_t first, std::size_t count,
                   Improvement &better) {
        std::vector<std::uint8_t> tried = delays;
        tried.resize(first + count, 0u);
        const std::vector<std::uint8_t> current = tried;
        std::fill(tried.begin() + static_cast<std::ptrdiff_t>(first),
                  tried.end(), std::uint8_t{0u});
        for (;;) {
            if (tried != current) {
                DriveRun run = Continue(best, first, tried);
                if (run.exactSamples >
                    std::max(best.exactSamples, better.run.exactSamples)) {
                    better = {true, tried, std::move(run), {}};
                }
            }
            std::size_t crossing = first;
            while (crossing < tried.size() &&
                   tried[crossing] == MostTicksToFrame) {
                tried[crossing++] = 0u;
            }
            if (crossing == tried.size()) break;
            ++tried[crossing];
        }
    }

    // Leaves the best clock in the definition.
    void TryClocks(const DriveRun &best,
                   const std::vector<std::uint8_t> &delays,
                   Improvement &better) {
        const std::uint32_t current = definition_.raceClockMs;
        std::uint32_t found = current;
        SetDelays(delays);
        const auto tryClock = [&](std::uint32_t clockMs) {
            // The blocks that moved right have to do it again.
            if (clockMs % blockClockStepMs_ != current % blockClockStepMs_) {
                return;
            }
            if (clockMs == current) return;
            definition_.raceClockMs = clockMs;
            if (!Start()) return;
            DriveRun run = Follow(0u, 0u, {});
            if (run.exactSamples >
                std::max(best.exactSamples, better.run.exactSamples)) {
                better = {true, delays, std::move(run), {}};
                found = clockMs;
            }
        };
        tryClock(current % blockClockStepMs_);
        tryClock(LongRunningClockMs -
                 LongRunningClockMs % blockClockStepMs_ +
                 current % blockClockStepMs_);
        if (!better.found) {
            // The time ran out during the flights before the first position
            // that is not given.
            const std::uint32_t airControlMs = AirControlMs(definition_);
            const std::uint32_t lastMs =
                    plan_.ticks[samples_[best.exactSamples]].timeMs;
            const std::uint32_t firstMs =
                    plan_.ticks[samples_[best.exactSamples -
                                         std::min(best.exactSamples,
                                                  ClockSamples)]]
                            .timeMs;
            for (std::uint32_t endMs = lastMs;
                 endMs > firstMs && endMs < airControlMs && !better.found;
                 endMs -= TickMs) {
                tryClock(airControlMs - endMs);
            }
        }
        definition_.raceClockMs = found;
    }

    // Where the car can be after a tick near a moving block.
    struct MotionDrive {
        Snapshot state;
        Frames frames;
        // Ticks with another number of frames than usual.
        std::uint32_t exceptions = 0u;
    };

    // How many frames the game may have drawn in a tick.
    struct FrameChoice {
        std::uint32_t frames = 1u;
        std::uint32_t exceptions = 0u;
    };

    // Moving blocks go by the race's clock, and the game puts them in place
    // when it draws a frame.
    void TryMotion(const DriveRun &best, const std::vector<std::uint8_t> &delays,
                   Improvement &better) {
        SetDelays(delays);
        const std::uint32_t clockMs = definition_.raceClockMs;
        const Frames frames = KnownFrames();
        if (definition_.raceClips.scripts != nullptr) {
            TryScriptFrames(best, better);
        } else {
            TryFrames(best, better);
        }
        if (!better.found && !definition_.blocksMoveFromRaceStart) {
            TryBlockClocks(best, better);
        }
        if (better.found) {
            better.delays = delays;
        } else {
            definition_.raceClockMs = clockMs;
            SetFrames(frames);
        }
    }

    Frames KnownFrames() const {
        return {definition_.ticksWithoutFrame, definition_.ticksWithMoreFrames};
    }
    void SetFrames(const Frames &frames) {
        definition_.ticksWithoutFrame = frames.without;
        definition_.ticksWithMoreFrames = frames.more;
    }

    // First as if only what the engine keeps of a script's race mattered, then
    // with all of the scripts' variables; each with one rate after the other,
    // the last one that was right first.
    void TryScriptFrames(const DriveRun &best, Improvement &better) {
        const std::uint32_t before = framesInTick_;
        for (const bool variables : {false, true}) {
            keyHasVariables_ = variables;
            for (std::uint32_t index = 0u; index < MostFramesInTick; ++index) {
                framesInTick_ = index == 0u        ? before
                                : index <= before ? index - 1u
                                                  : index;
                // The usual single frame first, which then stands for all
                // others that come to the same.
                const std::uint32_t usual = std::max(framesInTick_, 1u);
                frameChoices_ = {{usual, 0u},
                                 {framesInTick_ == 0u ? 0u : usual + 1u, 0u}};
                TryFrames(best, better);
                if (better.found) return;
                // One that came late is missing in a tick and too many in the
                // next one.
                if (framesInTick_ == 0u) continue;
                frameChoices_ = {{usual, 0u},
                                 {usual - 1u, 1u},
                                 {usual + 1u, 1u}};
                TryFrames(best, better);
                if (better.found) return;
            }
        }
        framesInTick_ = before;
    }

    struct ClockRun {
        std::uint32_t clockMs = 0u;
        DriveRun run;
    };

    // Every clock that can be the one, for the blocks of one period after the
    // other.
    void TryBlockClocks(const DriveRun &best, Improvement &better) {
        std::vector<std::uint32_t> steps;
        for (const std::uint32_t periodMs : definition_.blockPeriodsMs) {
            const std::uint64_t stepMs = std::lcm(
                    std::uint64_t{blockClockStepMs_},
                    std::lcm(std::uint64_t{periodMs}, std::uint64_t{TickMs}));
            if (stepMs <= LongRunningClockMs &&
                stepMs / blockClockStepMs_ * blockClocks_.size() <=
                        MostBlockClocks) {
                steps.push_back(static_cast<std::uint32_t>(stepMs));
            }
        }
        std::sort(steps.begin(), steps.end());
        steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
        std::vector<ClockRun> closest;
        std::uint32_t closestStepMs = 0u;
        for (const std::uint32_t stepMs : steps) {
            std::vector<ClockRun> tried = RunWithClocks(best, stepMs);
            for (std::size_t index = 0u; index < tried.size(); ++index) {
                if (!GainsEnough(best, tried[index].run)) break;
                // The blocks that the car passed before have moved as well.
                if (!HasPeriod(best, tried[index].clockMs, stepMs) ||
                    !RepeatsFromStart(tried[index])) {
                    continue;
                }
                blockClocks_.clear();
                for (const ClockRun &one : tried) {
                    if (!GainsEnough(best, one.run)) break;
                    blockClocks_.push_back(one.clockMs % stepMs);
                }
                blockClockStepMs_ = stepMs;
                definition_.raceClockMs = tried[index].clockMs;
                better = {true, {}, std::move(tried[index].run), {}};
                return;
            }
            closest = std::move(tried);
            closestStepMs = stepMs;
        }
        // Clocks with which the car goes the same way are one.
        closest.erase(std::unique(closest.begin(), closest.end(),
                                  [](const ClockRun &left,
                                     const ClockRun &right) {
                                      return left.run.exactSamples ==
                                                     right.run.exactSamples &&
                                             left.run.missedBy ==
                                                     right.run.missedBy;
                                  }),
                      closest.end());
        // Only whether there was a frame matters to the blocks.
        frameChoices_ = {{1u, 0u}, {0u, 0u}};
        const std::uint32_t fromMs = definition_.raceClockMs;
        for (std::size_t index = 0u;
             index < std::min(closest.size(), MotionClocksTried); ++index) {
            const std::uint32_t clockMs = closest[index].clockMs;
            definition_.raceClockMs = fromMs;
            DriveRun from = best;
            from.recent = {MotionStart(best, clockMs)};
            definition_.raceClockMs = clockMs;
            TryFrames(from, better);
            if (better.found) {
                blockClocks_ = {clockMs % closestStepMs};
                blockClockStepMs_ = closestStepMs;
                return;
            }
        }
    }

    // Those that come closest first.
    std::vector<ClockRun> RunWithClocks(const DriveRun &best,
                                        std::uint32_t stepMs) {
        const std::uint32_t nowMs = definition_.raceClockMs;
        std::vector<ClockRun> tried;
        tried.reserve(stepMs / blockClockStepMs_ * blockClocks_.size());
        for (std::uint32_t addedMs = 0u; addedMs < stepMs;
             addedMs += blockClockStepMs_) {
            for (const std::uint32_t knownMs : blockClocks_) {
                const std::uint32_t clockMs =
                        nowMs - nowMs % blockClockStepMs_ + knownMs + addedMs;
                tried.push_back({clockMs, RunWithClock(best, clockMs)});
            }
        }
        std::stable_sort(tried.begin(), tried.end(),
                         [](const ClockRun &left, const ClockRun &right) {
                             return left.run.exactSamples !=
                                                    right.run.exactSamples
                                     ? left.run.exactSamples >
                                               right.run.exactSamples
                                     : left.run.missedBy < right.run.missedBy;
                         });
        return tried;
    }

    // From a little before the first position that is not given. Leaves the
    // clock as it was.
    DriveRun RunWithClock(const DriveRun &best, std::uint32_t clockMs) {
        const CrossingStart start = MotionStart(best, clockMs);
        const std::uint32_t nowMs =
                std::exchange(definition_.raceClockMs, clockMs);
        DriveRun run = ContinueFrom(start, best.crossings);
        definition_.raceClockMs = nowMs;
        return run;
    }

    bool RepeatsFromStart(const ClockRun &tried) {
        const std::uint32_t nowMs =
                std::exchange(definition_.raceClockMs, tried.clockMs);
        const bool repeats = Start() && Follow(0u, 0u, {}).exactSamples >=
                                                tried.run.exactSamples;
        definition_.raceClockMs = nowMs;
        return repeats;
    }

    // A clock can put a block of another period in the right place by chance.
    bool HasPeriod(const DriveRun &best, std::uint32_t clockMs,
                   std::uint32_t stepMs) {
        constexpr std::uint32_t PeriodsTried = 4u;
        for (std::uint32_t number = 1u; number <= PeriodsTried; ++number) {
            if (!GainsEnough(best,
                             RunWithClock(best, clockMs + number * stepMs))) {
                return false;
            }
        }
        return true;
    }

    bool GainsEnough(const DriveRun &best, const DriveRun &run) const {
        return run.exactSamples >= std::min(samples_.size(),
                                            best.exactSamples +
                                                    MotionSamplesGained);
    }

    // The car a little before the first position that is not given, with the
    // race's clock at another time.
    CrossingStart MotionStart(const DriveRun &best, std::uint32_t clockMs) {
        CrossingStart start = best.recent.front();
        const std::uint32_t fromMs = definition_.raceClockMs;
        if (start.snapshot == nullptr || clockMs == fromMs) return start;
        auto moved = std::make_shared<ReplaySimulationInstanceClone>(
                *start.snapshot);
        moved->runtime.world.blockClockMs += clockMs - fromMs;
        std::uint32_t &lastContact =
                moved->runtime.vehicle.car.airControl.memoryTick;
        if (lastContact == 0u - fromMs) lastContact = 0u - clockMs;
        start.snapshot = std::move(moved);
        return start;
    }

    // Every way the game can have drawn its frames from a little before the
    // first position that is not given.
    void TryFrames(const DriveRun &best, Improvement &better) {
        const CrossingStart start = best.recent.front();
        if (start.snapshot == nullptr) return;
        const bool scripts = definition_.raceClips.scripts != nullptr;
        const Frames known = KnownFrames();
        std::vector<MotionDrive> drives{{start.snapshot, {}, 0u}};
        std::size_t sample = start.sample;
        std::size_t tick = samples_[sample];
        while (!drives.empty() && sample + 1u < samples_.size()) {
            ++sample;
            SetFrames({});
            for (; tick < samples_[sample]; ++tick) {
                drives = scripts ? AfterScriptTick(drives, tick)
                                 : AfterTick(drives, tick);
            }
            DropInexact(drives, sample);
            for (const MotionDrive &drive : drives) {
                const ReplayControlTick &from =
                        plan_.ticks[samples_[start.sample]];
                const std::uint32_t firstMs =
                        scripts ? from.timeMs - from.periodMs : from.timeMs;
                SetFrames(Joined(known, drive.frames, firstMs));
                DriveRun run = ContinueFrom({sample, drive.state},
                                            best.crossings);
                if (run.exactSamples > better.run.exactSamples &&
                    GainsEnough(best, run)) {
                    better = {true, {}, std::move(run), {}};
                    better.frames = KnownFrames();
                }
            }
            if (better.found) {
                SetFrames(better.frames);
                return;
            }
        }
        SetFrames(known);
    }

    // What was known before a time and what was tried from there.
    static Frames Joined(const Frames &known, const Frames &tried,
                         std::uint32_t fromMs) {
        const auto join = [fromMs](std::vector<std::uint32_t> all,
                                   const std::vector<std::uint32_t> &added) {
            all.erase(std::lower_bound(all.begin(), all.end(), fromMs),
                      all.end());
            all.insert(all.end(), added.begin(), added.end());
            return all;
        };
        return {join(known.without, tried.without),
                join(known.more, tried.more)};
    }

    // Each drive one tick on, with every number of frames before it that
    // frameChoices_ has. Drives that came to the same are one. When there are
    // too many, those with the fewest exceptions stay.
    std::vector<MotionDrive> AfterScriptTick(
            const std::vector<MotionDrive> &drives, std::size_t tick) {
        // The frames come before the tick's physics.
        const std::uint32_t timeMs =
                plan_.ticks[tick].timeMs - plan_.ticks[tick].periodMs;
        struct Next {
            const MotionDrive *drive = nullptr;
            FrameChoice choice;
            std::uint32_t Exceptions() const {
                return drive->exceptions + choice.exceptions;
            }
        };
        std::vector<Next> all;
        all.reserve(drives.size() * frameChoices_.size());
        for (const FrameChoice &choice : frameChoices_) {
            for (const MotionDrive &drive : drives) {
                all.push_back({&drive, choice});
            }
        }
        std::stable_sort(all.begin(), all.end(),
                         [](const Next &left, const Next &right) {
                             return left.Exceptions() < right.Exceptions();
                         });
        std::map<std::string, MotionDrive> after;
        for (const Next &one : all) {
            if (after.size() == MostScriptDrives) break;
            const std::uint32_t frames = one.choice.frames;
            Frames now;
            if (frames == 0u) now.without = {timeMs};
            if (frames > 1u) now.more.assign(frames - 1u, timeMs);
            SetFrames(now);
            if (!session_.PrepareRuntimeCloneRestore(*one.drive->state)) {
                continue;
            }
            session_.RestoreRuntimeClone(*one.drive->state);
            if (session_.AdvanceIncremental(plan_.ticks, tick, 1u).result !=
                ReplaySimulationRunResult::Success) {
                continue;
            }
            Snapshot state = session_.CaptureRuntimeClone();
            if (state == nullptr) continue;
            MotionDrive next{state, one.drive->frames, one.Exceptions()};
            next.frames.without.insert(next.frames.without.end(),
                                       now.without.begin(),
                                       now.without.end());
            next.frames.more.insert(next.frames.more.end(), now.more.begin(),
                                    now.more.end());
            const auto [place, added] =
                    after.try_emplace(StateKey(*state), next);
            if (!added && next.exceptions == place->second.exceptions &&
                next.frames.Size() < place->second.frames.Size()) {
                place->second = std::move(next);
            }
        }
        std::vector<MotionDrive> result;
        result.reserve(after.size());
        for (auto &[key, drive] : after) result.push_back(std::move(drive));
        std::stable_sort(result.begin(), result.end(),
                         [](const MotionDrive &left, const MotionDrive &right) {
                             return left.exceptions < right.exceptions;
                         });
        return result;
    }

    // Each drive one tick on, with a frame after it and without one. Drives
    // that came to the same are one.
    std::vector<MotionDrive> AfterTick(const std::vector<MotionDrive> &drives,
                                       std::size_t tick) {
        std::map<std::string, MotionDrive> after;
        for (const MotionDrive &drive : drives) {
            if (!session_.PrepareRuntimeCloneRestore(*drive.state)) continue;
            session_.RestoreRuntimeClone(*drive.state);
            if (session_.AdvanceIncremental(plan_.ticks, tick, 1u).result !=
                ReplaySimulationRunResult::Success) {
                continue;
            }
            Snapshot drawn = session_.CaptureRuntimeClone();
            if (drawn == nullptr) continue;
            after.try_emplace(StateKey(*drawn),
                              MotionDrive{drawn, drive.frames, 0u});
            const std::uint32_t shownMs =
                    drive.state->runtime.world.blockClockMs;
            if (drawn->runtime.world.blockClockMs - shownMs >
                MostTicksToFrame * TickMs) {
                continue;
            }
            auto waits = std::make_shared<ReplaySimulationInstanceClone>(
                    *drawn);
            waits->runtime.world.blockClockMs = shownMs;
            MotionDrive without{waits, drive.frames, 0u};
            without.frames.without.push_back(plan_.ticks[tick].timeMs);
            after.try_emplace(StateKey(*waits), std::move(without));
        }
        std::vector<MotionDrive> result;
        result.reserve(after.size());
        for (auto &[key, drive] : after) result.push_back(std::move(drive));
        return result;
    }

    // What decides how the car goes on.
    std::string StateKey(const ReplaySimulationInstanceClone &state) const {
        const CHmsDyna::CHmsStateDyna &body =
                state.runtime.body.currentState;
        std::string key;
        const auto add = [&key](const auto &value) {
            char bytes[sizeof(value)];
            std::memcpy(bytes, &value, sizeof(value));
            key.append(bytes, sizeof(value));
        };
        add(body.position);
        add(body.rotationQuat);
        add(body.linearSpeed);
        add(body.angularSpeed);
        add(state.runtime.world.blockClockMs);
        if (definition_.raceClips.scripts != nullptr) {
            add(state.runtime.vehicle.raceClips.setup);
            AddScripts(state.runtime.vehicle.scripts.memory, key);
        }
        return key;
    }

    // Without the time and the speed, which every event is given anew.
    void AddScripts(const std::vector<std::uint32_t> &memory,
                    std::string &key) const {
        namespace scripts = forevervalidator::scripts;
        const RaceScriptPlan &plan = *definition_.raceClips.scripts;
        const auto word = [&](std::uint32_t offset) {
            return (plan.facts.hostMemory + offset - scripts::MemoryBase) / 4u;
        };
        const std::size_t begin = keyHasVariables_ ? 0u : word(0u);
        const std::size_t end = std::min<std::size_t>(
                memory.size(),
                keyHasVariables_ ? memory.size()
                                 : scripts::ScriptMemory::HeaderWords +
                                           plan.image.globalWords);
        for (std::size_t index = begin; index < end; ++index) {
            if (index == word(scripts::host_memory::RaceTime) ||
                index == word(scripts::host_memory::DisplaySpeed)) {
                continue;
            }
            char bytes[sizeof(std::uint32_t)];
            std::memcpy(bytes, &memory[index], sizeof(bytes));
            key.append(bytes, sizeof(bytes));
        }
    }

    void DropInexact(std::vector<MotionDrive> &drives, std::size_t sample) {
        const GmVec3 &recorded = *plan_.ticks[samples_[sample]].comparisonTarget;
        drives.erase(
                std::remove_if(
                        drives.begin(), drives.end(),
                        [&](const MotionDrive &drive) {
                            const GmVec3 &position =
                                    drive.state->runtime.body.currentState
                                            .position;
                            return position.x != recorded.x ||
                                   position.y != recorded.y ||
                                   position.z != recorded.z;
                        }),
                drives.end());
        // First those with the fewest ticks that shared a frame.
        std::stable_sort(drives.begin(), drives.end(),
                         [](const MotionDrive &left, const MotionDrive &right) {
                             return left.frames.Size() < right.frames.Size();
                         });
        if (drives.size() > MotionDrives) drives.resize(MotionDrives);
    }

    bool Start() {
        return session_.StartIncremental(definition_, plan_.ticks.front(),
                                         seed_) ==
               ReplaySimulationRunResult::Success;
    }

    void SetDelays(const std::vector<std::uint8_t> &delays) {
        // Every crossing has an entry, so that the car counts them all.
        std::vector<std::uint8_t> &all = definition_.raceClips.startDelays;
        all.assign(std::numeric_limits<std::uint16_t>::max(), 0u);
        std::copy_n(delays.begin(), std::min(delays.size(), all.size()),
                    all.begin());
    }

    DriveRun Continue(const DriveRun &from, std::size_t crossing,
                     const std::vector<std::uint8_t> &delays) {
        SetDelays(delays);
        return ContinueFrom(
                from.crossings[crossing],
                {from.crossings.begin(),
                 from.crossings.begin() +
                         static_cast<std::ptrdiff_t>(crossing)});
    }

    DriveRun ContinueFrom(const CrossingStart &start,
                          std::vector<CrossingStart> crossings) {
        std::size_t tick = 0u;
        if (start.snapshot == nullptr) {
            if (!Start()) return {};
        } else {
            if (!session_.PrepareRuntimeCloneRestore(*start.snapshot)) {
                return {};
            }
            session_.RestoreRuntimeClone(*start.snapshot);
            tick = samples_[start.sample];
        }
        return Follow(start.sample, tick, std::move(crossings));
    }

    // Drives on from a recorded position to the first one it does not give.
    DriveRun Follow(std::size_t sample, std::size_t tick,
                   std::vector<CrossingStart> crossings) {
        DriveRun run;
        run.exactSamples = sample;
        run.crossings = std::move(crossings);
        CrossingStart before;
        for (; run.exactSamples < samples_.size(); ++run.exactSamples) {
            const std::size_t end = samples_[run.exactSamples];
            if (end > tick &&
                session_.AdvanceIncremental(plan_.ticks, tick, end - tick)
                                .result !=
                        ReplaySimulationRunResult::Success) {
                break;
            }
            tick = end;
            const Snapshot now = session_.CaptureRuntimeClone();
            if (now == nullptr) break;
            const RaceClipProgress &clips = now->runtime.vehicle.raceClips;
            // Without a contact since the car was reset.
            if (now->runtime.vehicle.car.airControl.memoryTick ==
                0u - definition_.raceClockMs) {
                run.clockedSamples = run.exactSamples + 1u;
            }
            while (run.crossings.size() <
                   clips.crossing + (clips.waited != 0u ? 1u : 0u)) {
                run.crossings.push_back(before);
            }
            // A respawn comes before the recorded position.
            const GmVec3 position =
                    plan_.ticks[end].actions.respawnAtCheckpointCount != 0u &&
                                    now->race.playerSpawnLocation.has_value()
                            ? now->race.player.Info()
                                      .CurrentSpawnLocation()
                                      .translation
                            : session_.CurrentState()->frame.position;
            const GmVec3 &recorded = *plan_.ticks[end].comparisonTarget;
            if (position.x != recorded.x || position.y != recorded.y ||
                position.z != recorded.z) {
                run.missedBy = Distance(position, recorded);
                break;
            }
            if (!definition_.blockPeriodsMs.empty() ||
                definition_.raceClips.scripts != nullptr) {
                run.recent.push_back({run.exactSamples, now});
                if (run.recent.size() > MotionSamplesBack) {
                    run.recent.erase(run.recent.begin());
                }
            }
            if (clips.waited == 0u) before = {run.exactSamples, now};
        }
        return run;
    }

    static float Distance(const GmVec3 &left, const GmVec3 &right) {
        const float x = left.x - right.x;
        const float y = left.y - right.y;
        const float z = left.z - right.z;
        return x * x + y * y + z * z;
    }

    ReplaySimulationSession &session_;
    ReplaySimulationDefinition definition_;
    ReplayControlPlan plan_;
    std::uint32_t seed_ = 0u;
    std::size_t samplesAfterClock_ = 0u;
    // The race's clock is known but for a multiple of this, and which ones it
    // can be: several, as long as only blocks that stood still or that the car
    // had to miss showed it.
    std::uint32_t blockClockStepMs_ = TickMs;
    std::vector<std::uint32_t> blockClocks_{0u};
    // What TryScriptFrames tries now.
    std::uint32_t framesInTick_ = 0u;
    std::vector<FrameChoice> frameChoices_;
    bool keyHasVariables_ = false;
    // The ticks that start from a recorded position.
    std::vector<std::size_t> samples_;
};

}  // namespace

RecordedDrive FindRecordedDrive(
        const ReplayFile &replayFile,
        ReplayValidationMode validationMode,
        const ReplaySimulationSession &prepared,
        const ReplaySimulationDefinition &simulationDefinition,
        const ReplayValidationConfiguration &configuration,
        bool wholeRace) {
    const RecordedDrive unknown{simulationDefinition.raceClockMs, {}, {}, {},
                                false};
    if (!configuration.IsValid() || !replayFile.HasValidationInput() ||
        !replayFile.CompatibilityMetadata().IsCompatible() ||
        replayFile.GhostTrajectory().Empty()) {
        return unknown;
    }
    ReplayControlPlan plan;
    if (!BuildRecordedControlPlan(replayFile, validationMode, configuration,
                                  &plan)) {
        return unknown;
    }
    const std::unique_ptr<ReplaySimulationSession> session =
            prepared.ClonePrepared(
                    forevervalidator::SimulationBackend::OptimizedCpu);
    if (!session) return unknown;
    ConfigureRecordedRace(replayFile, *session);
    // A validation runs in its own scope already, and scopes do not nest.
    std::optional<tmnf::simulation::DeterministicExecutionScope>
            deterministicScope;
    if (!tmnf::simulation::DeterministicExecutionScope::IsActive()) {
        deterministicScope.emplace();
        if (!deterministicScope->Established()) return unknown;
    }
    const std::uint32_t randomState =
            tmnf::simulation::CaptureGameRandomState();
    RecordedDrive drive =
            DriveSearch(replayFile, *session, simulationDefinition,
                            std::move(plan), wholeRace)
                    .Run();
    tmnf::simulation::RestoreGameRandomState(randomState);
    return drive;
}

bool CouldBeAnotherDrive(
        const ReplayValidationResult &validation,
        const ReplaySimulationDefinition &simulationDefinition) {
    if (!validation.firstExactDeviation.has_value()) return false;
    return simulationDefinition.raceClips.Active() ||
           !simulationDefinition.blockPeriodsMs.empty() ||
           validation.firstExactDeviation->comparisonOrdinal <
                   AirControlMs(simulationDefinition) / SampleMs +
                           ClockSamples;
}
