#include "validation/evaluation/replay_recorded_drive.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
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
#include "validation/evaluation/replay_result_comparator.h"
#include "validation/evaluation/replay_validation_result.h"
namespace {

// A frame at 10 fps. Below that the game itself slows the race down.
constexpr std::uint8_t MostTicksToFrame = 10u;
// Where more than two things happen to a car between two recorded positions,
// as when another car that a trigger puts in stands higher and leaves the
// trigger again, only the waits of 30 fps and more are tried.
constexpr std::uint8_t UsualTicksToFrame = 3u;
constexpr std::size_t MostCrossingsTogether = 4u;
// A clip can start without the car's path showing it before the next ones do.
constexpr std::size_t CrossingsBack = 3u;
// The race's clock changes a flight after a respawn, for as long as the clock
// is below the car's air control time. It shows this many positions later at
// most.
constexpr std::size_t ClockSamples = 20u;
constexpr std::uint32_t TickMs = 10u;
constexpr std::uint32_t SampleMs = 100u;

// How far back a block's motion can have changed the car without its recorded
// positions showing it.
constexpr std::size_t MotionSamplesBack = 2u;
// What a moving block's clock, or the frames, have to give to be the right
// ones: so many recorded positions more.
constexpr std::size_t MotionSamplesGained = 5u;
// The clocks are compared on so many positions more at first.
constexpr std::size_t MotionSamplesFollowed = 20u;
// The clocks that come closest are tried with every way the game can have
// drawn its frames, and at most so many drives are followed at a time.
constexpr std::size_t MotionClocksTried = 12u;
constexpr std::size_t MotionDrives = 24u;
// Where scripts look at every frame. The game draws nearly the same number of
// frames in every tick, and at most so many: 1000 fps.
constexpr std::uint32_t MostFramesInTick = 10u;
// The steady frame rates that are looked for: what screens and players set.
constexpr std::uint32_t FrameRates[] = {60u,  120u, 144u, 240u, 75u,
                                        165u, 180u, 200u, 90u,  300u,
                                        360u, 500u, 50u,  30u,  1000u};
// So many random numbers of a recording's scripts are looked for, so many
// values are tried for one at first, evenly spread, and so many drives are
// followed at a time.
constexpr std::size_t MostDraws = 65536u;
constexpr std::size_t DrawsBack = 48u;
constexpr std::uint32_t DrawValues = 32u;
constexpr std::uint32_t RandomNumbers = 32768u;
constexpr std::size_t MostDrawnDrives = 256u;
// Two numbers drawn together are tried on so fine a grid, and so many of the
// closest pairs are followed.
constexpr std::uint32_t PairValues = 24u;
// When the car is driven another way with nearly every one of them.
constexpr std::uint32_t MorePairValues = 80u;
constexpr std::size_t PairsApart = 200u;
constexpr std::size_t PairsFollowed = 6u;
constexpr std::size_t OtherPairsFollowed = 48u;
constexpr std::size_t MorePairsFollowed = 256u;
// See TryHiddenPair.
constexpr std::uint32_t MostTicksLate = 2u;
// See Approach.
constexpr std::uint32_t ApproachSteps = 48u;
constexpr std::int32_t ApproachApart = 64;
constexpr std::int32_t NearestAround = 16;
constexpr float NearestMissedBy = 2e-7f;  // squared metres
// So many pairs with which the car is right and then at once so far off
// (squared metres) leave another reason for that.
constexpr std::uint32_t PairsAlike = 3u;
constexpr float PairMissedBy = 1e-6f;
// Pairs that are right for as long, until the scripts draw again: so many are
// looked at, and so many of them can be the one the next pair comes after.
constexpr std::uint32_t PairsLookedAt = 2048u;
constexpr std::size_t OtherPairs = 64u;
// See TrySequence: the pair is one of the last so many, it can come so many
// numbers after the one before (the game draws up to 10000 in a second), and
// it can lie so far beside the line of the pairs that are nearly right.
constexpr std::size_t SequencePairsBack = 4u;
constexpr std::uint32_t SequenceSteps[] = {0x8000u, 0x40000u, 0x400000u};
constexpr double LineBeside = 2.0;
// Pairs for a direction, see TryDirections.
constexpr double Middle = (RandomNumbers - 1u) / 2.0;
constexpr double DirectionsPast = 2.0;
constexpr std::int32_t DirectionsTried = 60;
constexpr double DirectionsAround = 2e-4;
constexpr double DirectionsBeside = 3e-6;
constexpr float HardlyMissedDigits = 8.0f;
// A race that ends a little too early is tried so many times with some frames
// less, at most so many.
constexpr std::uint32_t FewerFramesTried = 8u;
constexpr std::int32_t MostFewerFrames = 100;
// How many states of the scripts are tried as those an earlier try left.
constexpr std::size_t StartsTried = 32u;
// So many times the length of the race is driven for the next thing the scripts
// did, and for all they did. (The most that a found one took is 87 and 223
// times, and 1.6 million ticks.)
constexpr std::uint64_t ScriptRacesDriven = 120u;
constexpr std::uint64_t AllScriptRacesDriven = 300u;
constexpr std::uint64_t AllScriptTicksDriven = 2500000u;
// For so long the car is left where it was at the end, to see how much too
// late a script ends the race.
constexpr std::int32_t LateFinishMs = 60000;
// Each holds all of the scripts' memory. (No found way took so many.)
constexpr std::size_t MostScriptDrives = 1024u;
// So many ticks are driven at once to find how the frames were drawn. (The most
// that a found way took is 2204.) When a script does something else in every
// frame, all ways differ, and this would go on for minutes.
constexpr std::uint64_t MostFrameTicks = 20000u;
// For all rates of a script's frames together. (The most that was needed is
// about 60000.)
constexpr std::uint64_t MostScriptFrameTicks = 120000u;
// The game's top speed, in metres a second. The faster a car, the more steps a
// tick has: one above this speed counts as several.
constexpr float TopSpeed = 1000.0f / 3.6f;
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
    GmVec3 missed{0.0f, 0.0f, 0.0f};
    // The largest part of that in last digits of the stored position.
    float missedDigits = std::numeric_limits<float>::infinity();
    // Scripts only, when all positions are right: how much later than recorded
    // the race ends.
    std::optional<std::int32_t> finishLateMs;
    // Then also the samples up to which the car has passed as many checkpoints
    // as recorded.
    std::size_t passedSamples = 0u;
    // RecordedDrive::scriptsStopped.
    bool scriptsStopped = false;

    std::uint32_t FinishMissedByMs() const {
        return finishLateMs.has_value()
                       ? static_cast<std::uint32_t>(std::abs(*finishLateMs))
                       : std::numeric_limits<std::uint32_t>::max();
    }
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
        scripts_ = definition_.raceClips.scripts != nullptr;
        racedTicks_ = plan_.ticks.size();
        // After the finish the game drives the car on its own.
        const std::optional<std::int32_t> raceTimeMs =
                replayFile.InputTimeline().Metadata().raceTimeMs;
        const std::size_t racedSamples =
                raceTimeMs.value_or(-1) < 0
                        ? std::numeric_limits<std::size_t>::max()
                        : replayFile.GhostTrajectory().CountThrough(
                                  *raceTimeMs);
        if (scripts_ && raceTimeMs.value_or(-1) >= 0) {
            finishMs_ = static_cast<std::uint32_t>(*raceTimeMs);
            passesMs_ = replayFile.InputTimeline().Metadata()
                                .checkpointTimesMs;
            AddWaiting();
        }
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
        RecordedDrive drive;
        drive.raceClockMs = definition_.raceClockMs;
        SetDelays({});
        SetDraws({});
        if (samples_.empty() || !Start()) return drive;
        DriveRun best = Follow(0u, 0u, {});
        std::vector<std::uint8_t> &delays = drive.clipStartDelays;
        while (!Repeats(best)) {
            Improvement better;
            if (best.exactSamples < samples_.size()) {
                TryWay(best, delays, better);
            }
            if (!better.found && scripts_) TryScripts(best, delays, better);
            if (!better.found) break;
            delays = std::move(better.delays);
            best = std::move(better.run);
        }
        drive.raceClockMs = definition_.raceClockMs;
        drive.ticksWithoutFrame = definition_.ticksWithoutFrame;
        drive.ticksWithMoreFrames = definition_.ticksWithMoreFrames;
        while (!delays.empty() && delays.back() == 0u) delays.pop_back();
        drive.bodyAsOnGround = definition_.raceClips.bodyAsOnGround;
        drive.scriptDraws = draws_;
        drive.scriptStart = definition_.raceClips.scriptStart;
        drive.scriptsStopped = best.scriptsStopped;
        drive.repeats = Repeats(best);
        return drive;
    }

private:
    // What a try leaves to the scripts of the next one.
    using ScriptState = std::shared_ptr<const std::vector<std::uint32_t>>;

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
    // The drive that comes closest to the position none of them gives.
    struct NearestDrive {
        std::size_t exactSamples = 0u;
        std::size_t clockedSamples = 0u;
        float missedBy = std::numeric_limits<float>::infinity();
        std::vector<std::uint8_t> delays;
        bool bodyAsOnGround = false;
    };

    // What else can have led the car another way.
    void TryWay(const DriveRun &best, const std::vector<std::uint8_t> &delays,
                Improvement &better) {
        if (scripts_ && !ratesTried_) {
            ratesTried_ = true;
            SetDelays(delays);
            TryRates(best, true, better);
            if (better.found) {
                better.delays = delays;
                return;
            }
        }
        nearest_ = {best.exactSamples, best.clockedSamples, best.missedBy,
                    delays, definition_.raceClips.bodyAsOnGround};
        TryLastDelays(best, delays, better);
        if (!better.found) TryOtherVersion(best, delays, better);
        if (!better.found) TryDriveClocks(best, best.clockedSamples, delays,
                                          better);
        bool &body = definition_.raceClips.bodyAsOnGround;
        if (!better.found && (nearest_.delays != delays ||
                              nearest_.bodyAsOnGround != body)) {
            // The clock can change a car that such a clip has just put in.
            const bool current = std::exchange(body, nearest_.bodyAsOnGround);
            TryDriveClocks(best, nearest_.clockedSamples, nearest_.delays,
                           better);
            if (!better.found) body = current;
        }
        if (!better.found && !best.recent.empty()) {
            TryMotion(best, delays, better);
        }
    }

    void NoteNearest(const DriveRun &run,
                     const std::vector<std::uint8_t> &delays) {
        if (run.exactSamples == nearest_.exactSamples &&
            run.missedBy < nearest_.missedBy) {
            nearest_ = {run.exactSamples, run.clockedSamples, run.missedBy,
                        delays, definition_.raceClips.bodyAsOnGround};
        }
    }

    void TryLastDelays(const DriveRun &best,
                       const std::vector<std::uint8_t> &delays,
                       Improvement &better) {
        const std::size_t reached = best.crossings.size();
        for (std::size_t back = 1u;
             back <= std::min(reached, CrossingsBack); ++back) {
            TryDelays(best, delays, reached - back, 1u, MostTicksToFrame,
                      better);
        }
        // Two clips can start between the same two recorded positions.
        if (!better.found && reached >= 2u) {
            TryDelays(best, delays, reached - 2u, 2u, MostTicksToFrame,
                      better);
        }
        for (std::size_t count = 3u;
             !better.found && count <= std::min(reached, MostCrossingsTogether) &&
             best.crossings[reached - count].sample ==
                     best.crossings[reached - 1u].sample;
             ++count) {
            TryDelays(best, delays, reached - count, count, UsualTicksToFrame,
                      better);
        }
    }

    // The same race with another version of TMUnlimiter 2.0. Leaves the better
    // one in the definition.
    void TryOtherVersion(const DriveRun &best,
                         const std::vector<std::uint8_t> &delays,
                         Improvement &better) {
        RaceClipPlan &clips = definition_.raceClips;
        // Only version 2.0 does that.
        if (!clips.resetsBeforeRespawn || best.crossings.empty()) return;
        clips.bodyAsOnGround = !clips.bodyAsOnGround;
        SetDelays(delays);
        DriveRun other = Start() ? Follow(0u, 0u, {}) : DriveRun{};
        if (other.exactSamples > best.exactSamples) {
            better = {true, delays, std::move(other), {}};
            return;
        }
        NoteNearest(other, delays);
        if (!other.crossings.empty()) {
            // Only what comes further than the drive so far counts.
            better.run.exactSamples = best.exactSamples;
            TryLastDelays(other, delays, better);
        }
        if (!better.found) {
            better.run = {};
            clips.bodyAsOnGround = !clips.bodyAsOnGround;
        }
    }

    // Every delay up to `most` of the crossings from first on, count of them.
    void TryDelays(const DriveRun &best, const std::vector<std::uint8_t> &delays,
                   std::size_t first, std::size_t count, std::uint8_t most,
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
                } else {
                    NoteNearest(run, tried);
                }
            }
            std::size_t crossing = first;
            while (crossing < tried.size() &&
                   tried[crossing] == most) {
                tried[crossing++] = 0u;
            }
            if (crossing == tried.size()) break;
            ++tried[crossing];
        }
    }

    bool Repeats(const DriveRun &run) const {
        return run.exactSamples == samples_.size() &&
               std::abs(run.finishLateMs.value_or(0)) <=
                       ReplayValidationRaceTimeToleranceMs;
    }

    void TryDriveClocks(const DriveRun &best, std::size_t clockedSamples,
                        const std::vector<std::uint8_t> &delays,
                        Improvement &better) {
        if (best.exactSamples < clockedSamples + ClockSamples) {
            TryClocks(best, delays, better);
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
        const bool scripts = definition_.raceClips.scripts != nullptr;
        if (!scripts) TryFrames(best, better);
        if (!better.found && !definition_.blocksMoveFromRaceStart) {
            TryBlockClocks(best, better);
        }
        // Far more to try than the clocks.
        if (!better.found && scripts) TryScriptFrames(best, better);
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
        allFramesLimit_ = framesDriven_ + MostScriptFrameTicks;
        TryFrameRates(best, before, better);
        allFramesLimit_ = std::numeric_limits<std::uint64_t>::max();
        if (!better.found) framesInTick_ = before;
    }

    void TryFrameRates(const DriveRun &best, std::uint32_t before,
                       Improvement &better) {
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
                if (better.found || framesDriven_ > allFramesLimit_) return;
                // One that came late is missing in a tick and too many in the
                // next one.
                if (framesInTick_ == 0u) continue;
                frameChoices_ = {{usual, 0u},
                                 {usual - 1u, 1u},
                                 {usual + 1u, 1u}};
                TryFrames(best, better);
                if (better.found || framesDriven_ > allFramesLimit_) return;
            }
        }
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
                if (!HasPeriod(best, tried[index].clockMs, stepMs)) continue;
                DriveRun whole = RunFromStart(tried[index].clockMs);
                if (whole.exactSamples < tried[index].run.exactSamples) {
                    continue;
                }
                blockClocks_.clear();
                for (const ClockRun &one : tried) {
                    if (!GainsEnough(best, one.run)) break;
                    blockClocks_.push_back(one.clockMs % stepMs);
                }
                blockClockStepMs_ = stepMs;
                definition_.raceClockMs = tried[index].clockMs;
                better = {true, {}, std::move(whole), {}};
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
        std::stable_sort(tried.begin(), tried.end(), IsCloser);
        // Those that repeat all of that go on until one repeats the race.
        const std::size_t last = best.exactSamples + MotionSamplesFollowed;
        auto one = tried.begin();
        for (; last < samples_.size() && one != tried.end() &&
               one->run.exactSamples == last;
             ++one) {
            one->run = RunWithClock(best, one->clockMs, samples_.size());
            if (one->run.exactSamples == samples_.size()) {
                std::rotate(tried.begin(), one, one + 1);
                return tried;
            }
        }
        std::stable_sort(tried.begin(), one, IsCloser);
        return tried;
    }

    static bool IsCloser(const ClockRun &left, const ClockRun &right) {
        return left.run.exactSamples != right.run.exactSamples
                       ? left.run.exactSamples > right.run.exactSamples
                       : left.run.missedBy < right.run.missedBy;
    }

    // From a little before the first position that is not given. Leaves the
    // clock as it was.
    DriveRun RunWithClock(const DriveRun &best, std::uint32_t clockMs,
                          std::size_t samplesMore = MotionSamplesFollowed) {
        const CrossingStart start = MotionStart(best, clockMs);
        const std::uint32_t nowMs =
                std::exchange(definition_.raceClockMs, clockMs);
        const std::size_t followed = std::exchange(
                followedSamples_, best.exactSamples + samplesMore);
        DriveRun run = ContinueFrom(start, best.crossings);
        followedSamples_ = followed;
        definition_.raceClockMs = nowMs;
        return run;
    }

    DriveRun RunFromStart(std::uint32_t clockMs) {
        const std::uint32_t nowMs =
                std::exchange(definition_.raceClockMs, clockMs);
        DriveRun run;
        if (Start()) run = Follow(0u, 0u, {});
        definition_.raceClockMs = nowMs;
        return run;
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

    // Of so many ticks that have just been driven.
    std::uint64_t WorkOf(std::uint64_t ticks) const {
        const auto state = session_.CurrentState();
        if (!state.has_value()) return ticks;
        const auto length = [](const GmVec3 &of) {
            return std::hypot(of.x, of.y, of.z);
        };
        const float times = (length(state->frame.linearSpeed) +
                             length(state->frame.angularSpeed)) /
                            TopSpeed;
        if (!(times > 1.0f)) return ticks;
        return ticks * static_cast<std::uint64_t>(std::min(times, 1000.0f));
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
        framesLimit_ = std::min(framesDriven_ + MostFrameTicks,
                                allFramesLimit_);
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
            if (framesDriven_ > framesLimit_) return {};
            const std::uint32_t frames = one.choice.frames;
            Frames now;
            if (frames == 0u) now.without = {timeMs};
            if (frames > 1u) now.more.assign(frames - 1u, timeMs);
            SetFrames(now);
            if (!session_.PrepareRuntimeCloneRestore(*one.drive->state)) {
                continue;
            }
            session_.RestoreRuntimeClone(*one.drive->state);
            const bool drove =
                    session_.AdvanceIncremental(plan_.ticks, tick, 1u)
                            .result == ReplaySimulationRunResult::Success;
            framesDriven_ += WorkOf(1u);
            if (!drove) continue;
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
            if (framesDriven_ > framesLimit_) return {};
            if (!session_.PrepareRuntimeCloneRestore(*drive.state)) continue;
            session_.RestoreRuntimeClone(*drive.state);
            const bool drove =
                    session_.AdvanceIncremental(plan_.ticks, tick, 1u)
                            .result == ReplaySimulationRunResult::Success;
            framesDriven_ += WorkOf(1u);
            if (!drove) continue;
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

    // Thousands of keys with all of the scripts' memory would take gigabytes.
    using Digest = std::array<std::uint64_t, 2>;
    using SeenStates = std::set<Digest>;

    static Digest DigestOf(const std::string &key) {
        Digest digest{0xcbf29ce484222325u, 0x9e3779b97f4a7c15u};
        for (std::size_t at = 0u; at < key.size(); at += sizeof(std::uint64_t)) {
            std::uint64_t word = 0u;
            std::memcpy(&word, key.data() + at,
                        std::min(sizeof(word), key.size() - at));
            digest[0] = (digest[0] ^ word) * 0x00000100000001b3u;
            digest[0] ^= digest[0] >> 32u;
            digest[1] = (digest[1] + word) * 0xff51afd7ed558ccdu;
            digest[1] ^= digest[1] >> 29u;
        }
        return digest;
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
        const std::size_t time = word(scripts::host_memory::RaceTime);
        const std::size_t speed = word(scripts::host_memory::DisplaySpeed);
        const auto add = [&](std::size_t from, std::size_t to) {
            from = std::max(from, begin);
            to = std::min(to, end);
            if (from >= to) return;
            const std::size_t size = key.size();
            const std::size_t bytes = (to - from) * sizeof(std::uint32_t);
            key.resize(size + bytes);
            std::memcpy(key.data() + size, memory.data() + from, bytes);
        };
        add(begin, std::min(time, speed));
        add(std::min(time, speed) + 1u, std::max(time, speed));
        add(std::max(time, speed) + 1u, end);
    }

    // Whether the car is where the recording has it when a tick starts.
    bool IsAsRecorded(const ReplaySimulationInstanceClone &state,
                      std::size_t tick) {
        const GmVec3 &recorded = *plan_.ticks[tick].comparisonTarget;
        const auto same = [&](const GmVec3 &position) {
            return position.x == recorded.x && position.y == recorded.y &&
                   position.z == recorded.z;
        };
        if (same(state.runtime.body.currentState.position)) return true;
        // Scripts can move the car in the frame before the tick.
        if (definition_.raceClips.scripts == nullptr ||
            !session_.PrepareRuntimeCloneRestore(state)) {
            return false;
        }
        session_.RestoreRuntimeClone(state);
        return session_.AdvanceIncremental(plan_.ticks, tick, 1u).result ==
                       ReplaySimulationRunResult::Success &&
               same(session_.RecordedPosition());
    }

    void DropInexact(std::vector<MotionDrive> &drives, std::size_t sample) {
        drives.erase(
                std::remove_if(
                        drives.begin(), drives.end(),
                        [&](const MotionDrive &drive) {
                            return !IsAsRecorded(*drive.state,
                                                 samples_[sample]);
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
        const std::size_t first = tick;
        std::optional<std::size_t> wrongPass;
        DriveRun run;
        run.exactSamples = sample;
        run.crossings = std::move(crossings);
        CrossingStart before;
        const std::size_t last = std::min(samples_.size(), followedSamples_);
        for (; run.exactSamples < last; ++run.exactSamples) {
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
            const bool scripted = definition_.raceClips.scripts != nullptr;
            // Scripts can move the car in the frame before the tick starts.
            if (scripted) {
                if (session_.AdvanceIncremental(plan_.ticks, end, 1u).result !=
                    ReplaySimulationRunResult::Success) {
                    break;
                }
                ++tick;
            }
            const GmVec3 position =
                    scripted ? session_.RecordedPosition()
                    : plan_.ticks[end].actions.respawnAtCheckpointCount != 0u &&
                                    now->race.playerSpawnLocation.has_value()
                            ? now->race.player.Info()
                                      .CurrentSpawnLocation()
                                      .translation
                            : session_.CurrentState()->frame.position;
            const GmVec3 &recorded = *plan_.ticks[end].comparisonTarget;
            if (position.x != recorded.x || position.y != recorded.y ||
                position.z != recorded.z) {
                run.missedBy = Distance(position, recorded);
                run.missed = {position.x - recorded.x, position.y - recorded.y,
                              position.z - recorded.z};
                run.missedDigits = std::max(
                        {LastDigits(position.x, recorded.x),
                         LastDigits(position.y, recorded.y),
                         LastDigits(position.z, recorded.z)});
                break;
            }
            if (!wrongPass.has_value() && !PassedAsRecorded(*now, end)) {
                wrongPass = run.exactSamples;
                // The car's way is known not to change with the scripts then.
                if (onlyFinish_) break;
            }
            if (!definition_.blockPeriodsMs.empty() || scripted) {
                run.recent.push_back({run.exactSamples, now});
                if (run.recent.size() > MotionSamplesBack) {
                    run.recent.erase(run.recent.begin());
                }
            }
            if (clips.waited == 0u) before = {run.exactSamples, now};
        }
        if (onlyFinish_ && wrongPass.has_value()) {
            const Snapshot now = session_.CaptureRuntimeClone();
            run.exactSamples = samples_.size();
            run.finishLateMs =
                    now != nullptr && now->race.progress.raceCompleted
                            ? FinishLateMs(tick)
                            : LateFinishMs;
        } else if (run.exactSamples == samples_.size() &&
                   finishMs_.has_value()) {
            run.finishLateMs = FinishLateMs(tick);
        }
        run.passedSamples = wrongPass.value_or(run.exactSamples);
        if (scripts_) {
            const Snapshot now = session_.CaptureRuntimeClone();
            run.scriptsStopped =
                    now != nullptr && now->runtime.vehicle.scripts.stopped;
        }
        driven_ += WorkOf(tick - first);
        return run;
    }

    bool PassedAsRecorded(const ReplaySimulationInstanceClone &now,
                          std::size_t tick) const {
        if (!finishMs_.has_value() || passesMs_.empty()) return true;
        const auto passedAt = [this](std::int32_t timeMs) {
            return static_cast<std::uint32_t>(
                    std::upper_bound(passesMs_.begin(), passesMs_.end(),
                                     timeMs) -
                    passesMs_.begin());
        };
        const std::uint32_t passed =
                now.race.progress.totalCheckpointEventCount;
        const std::int32_t timeMs = RaceMs(tick);
        const std::int32_t around = static_cast<std::int32_t>(TickMs);
        return passed >= passedAt(timeMs - around) &&
               passed <= passedAt(timeMs + around);
    }

    static float LastDigits(float value, float recorded) {
        const float size = std::abs(recorded);
        return std::abs(value - recorded) /
               (std::nextafter(size, std::numeric_limits<float>::infinity()) -
                size);
    }

    static float Distance(const GmVec3 &left, const GmVec3 &right) {
        const float x = left.x - right.x;
        const float y = left.y - right.y;
        const float z = left.z - right.z;
        return x * x + y * y + z * z;
    }

    // From the last position on. A race that ended before it ends too early.
    std::int32_t FinishLateMs(std::size_t tick) {
        const auto ended = [this] {
            const Snapshot now = session_.CaptureRuntimeClone();
            return now != nullptr && now->race.progress.raceCompleted;
        };
        const std::int32_t finishMs = static_cast<std::int32_t>(*finishMs_);
        if (ended()) {
            // The finish was the last thing that happened in the race.
            const Snapshot now = session_.CaptureRuntimeClone();
            return std::min(static_cast<std::int32_t>(
                                    now->race.preparedEventTimeMs -
                                    plan_.ticks[samples_.front()].timeMs) -
                                    finishMs,
                            -1);
        }
        for (; tick < plan_.ticks.size(); ++tick) {
            const std::int32_t lateMs = RaceMs(tick) - finishMs;
            if (lateMs > LateFinishMs) break;
            if (session_.AdvanceIncremental(plan_.ticks, tick, 1u).result !=
                ReplaySimulationRunResult::Success) {
                break;
            }
            if (ended()) return lateMs;
        }
        return LateFinishMs;
    }

    void AddWaiting() {
        if (plan_.ticks.empty()) return;
        ReplayControlTick tick = plan_.ticks.back();
        tick.actions = {};
        tick.scriptInputs = {};
        tick.comparisonTarget.reset();
        tick.observe = false;
        for (std::int32_t added = 0; added < LateFinishMs;
             added += static_cast<std::int32_t>(TickMs)) {
            tick.timeMs += tick.periodMs;
            plan_.ticks.push_back(tick);
        }
    }
    // The first recorded position is the one of the race's start.
    std::int32_t RaceMs(std::size_t tick) const {
        return static_cast<std::int32_t>(
                plan_.ticks[tick].timeMs -
                plan_.ticks[samples_.front()].timeMs);
    }

    // The random numbers and the variables from an earlier try are left when
    // nothing else explains the recording.
    void TryScripts(const DriveRun &best,
                    const std::vector<std::uint8_t> &delays,
                    Improvement &better) {
        SetDelays(delays);
        drivenLimit_ = std::min(
                {driven_ + ScriptRacesDriven * racedTicks_,
                 AllScriptRacesDriven * racedTicks_, AllScriptTicksDriven});
        if (best.exactSamples == samples_.size()) {
            TryToFinish(best, better);
        } else {
            const std::vector<Drawn> drawn = DrawnBy(best);
            TrySequence(best, better);
            if (!better.found && !drawn.empty()) {
                TryDraws(best, drawn, better);
            }
            if (!better.found) {
                TryPairs(best, DrawnAfter(drawn, pairsChosen_), better);
            }
            if (!better.found) TryHiddenPairs(best, drawn, better);
            if (!better.found) TryPairs(best, drawn, better);
            if (!better.found) TryRates(best, false, better);
            if (!better.found) TryStarts(best, StartStates(best), better);
        }
        if (better.found) better.delays = delays;
        drivenLimit_ = std::numeric_limits<std::uint64_t>::max();
    }
    // For a race that only ends at the wrong time: after no other try, a short
    // one and one that went as this one; what takes the least time first.
    void TryToFinish(const DriveRun &best, Improvement &better) {
        struct From {
            ScriptState start;
            DriveRun run;
        };
        onlyFinish_ = true;
        if (best.passedSamples < samples_.size()) {
            TryDraws(best, DrawnBy(best), better);
            if (better.found) return;
        }
        TryLastPush(best, better);
        if (better.found) return;
        std::vector<From> starts{{definition_.raceClips.scriptStart, best}};
        const std::vector<ScriptState> states = StartStates(best);
        const auto from = [&](const ScriptState &start) {
            definition_.raceClips.scriptStart = start;
            DriveRun run = Start() ? Follow(0u, 0u, {}) : DriveRun{};
            if (Repeats(run)) {
                better = {true, {}, std::move(run), {}};
            } else if (run.exactSamples == best.exactSamples) {
                starts.push_back({start, std::move(run)});
            }
        };
        if (states.size() > 1u) {
            const auto clip = std::find_if(
                    states.begin(), states.end(), [&](const auto &state) {
                        return (*state)[ClipWord()] != 0u;
                    });
            if (clip != states.begin() && clip != states.end()) from(*clip);
            if (!better.found) from(states.back());
        }
        const auto each = [&](const auto &look) {
            for (const From &one : starts) {
                if (better.found || DrivenEnough()) return;
                definition_.raceClips.scriptStart = one.start;
                look(one.run);
            }
        };
        each([&](const DriveRun &run) { TryDrawsAlike(run, better); });
        if (!better.found) {
            definition_.raceClips.scriptStart = starts.front().start;
            TryStarts(best, states, better);
        }
        each([&](const DriveRun &run) {
            const std::vector<Drawn> drawn = DrawnBy(run);
            if (drawn.empty()) return;
            TryDrawsTogether(better);
            if (!better.found) TryDraws(run, drawn, better);
        });
        each([&](const DriveRun &run) { TryRatesToFinish(run, better); });
        if (!better.found) {
            definition_.raceClips.scriptStart = starts.front().start;
        }
    }

    bool DrivenEnough() const { return driven_ > drivenLimit_; }

    // The scripts can add up something with every frame that shows much later.
    void TryRates(const DriveRun &best, bool whole, Improvement &better) {
        const Frames known = KnownFrames();
        for (const std::uint32_t rate : FrameRates) {
            if (DrivenEnough()) break;
            DriveRun run = WithRate(rate);
            if ((whole ? Repeats(run) : Explains(best, run)) &&
                (!better.found || IsBetter(run, better.run))) {
                better = {true, {}, std::move(run), KnownFrames()};
                if (whole) break;
            }
        }
        SetFrames(better.found ? better.frames : known);
    }

    void TryRatesToFinish(const DriveRun &best, Improvement &better) {
        const Frames known = KnownFrames();
        for (const std::uint32_t rate : FrameRates) {
            if (DrivenEnough()) break;
            DriveRun run = WithRate(rate);
            if (run.exactSamples != best.exactSamples) continue;
            if (Repeats(run)) {
                better = {true, {}, std::move(run), {}};
            } else {
                TryDrawsAlike(run, better);
            }
            if (better.found) {
                better.frames = KnownFrames();
                return;
            }
        }
        SetFrames(known);
    }

    // Every frame less near the end gives the scripts one less to act in.
    template <class TryValue>
    void TryFewerFrames(const TryValue &tryValue, std::uint32_t value,
                        Improvement &better) {
        const Frames known = KnownFrames();
        const std::uint32_t endMs = plan_.ticks[samples_.back()].timeMs;
        std::int32_t fewer = 0;
        for (std::uint32_t tried = 0u; tried < FewerFramesTried; ++tried) {
            const std::int32_t lateMs = tryValue(value);
            if (better.found) {
                better.frames = KnownFrames();
                return;
            }
            fewer -= lateMs / static_cast<std::int32_t>(TickMs);
            if (fewer <= 0 || fewer > MostFewerFrames) break;
            Frames frames = known;
            for (std::int32_t index = 0; index < fewer; ++index) {
                const std::uint32_t timeMs =
                        endMs - 2u * TickMs * static_cast<std::uint32_t>(index);
                std::vector<std::uint32_t> &more = frames.more;
                const auto one =
                        std::lower_bound(more.begin(), more.end(), timeMs);
                if (one != more.end() && *one == timeMs) {
                    more.erase(one);
                    continue;
                }
                std::vector<std::uint32_t> &without = frames.without;
                const auto place = std::lower_bound(without.begin(),
                                                    without.end(), timeMs);
                if (place == without.end() || *place != timeMs) {
                    without.insert(place, timeMs);
                }
            }
            SetFrames(frames);
        }
        SetFrames(known);
    }

    // With the same for every number that is not known the race can end too
    // early and too late, and in time with one between them.
    void TryDrawsAlike(const DriveRun &best, Improvement &better) {
        const std::vector<Drawn> drawn = DrawnBy(best);
        if (drawn.empty()) return;
        const std::vector<std::uint16_t> known = draws_;
        const auto tryDraws = [&](const std::vector<std::uint16_t> &draws) {
            SetDraws(draws);
            DriveRun run = ContinueFrom(drawn.front().start, best.crossings);
            const std::int32_t lateMs =
                    run.exactSamples == best.exactSamples
                            ? run.finishLateMs.value_or(LateFinishMs)
                            : LateFinishMs;
            if (Repeats(run)) {
                better = {true, {}, std::move(run), {}};
            }
            return lateMs;
        };
        const auto alike = [&](std::uint32_t value) {
            std::vector<std::uint16_t> draws = known;
            draws.resize(MostDraws, ScriptDraws::Unknown);
            std::replace(draws.begin(), draws.end(), ScriptDraws::Unknown,
                         static_cast<std::uint16_t>(value));
            return draws;
        };
        const auto tryValue = [&](std::uint32_t value) {
            return tryDraws(alike(value));
        };
        std::uint32_t low = 0u;
        std::uint32_t high = RandomNumbers - 1u;
        const std::int32_t lowMs = tryValue(low);
        const std::int32_t highMs = better.found ? 0 : tryValue(high);
        if ((lowMs < 0) != (highMs < 0)) {
            while (!better.found && high - low > 1u && !DrivenEnough()) {
                const std::uint32_t middle = (low + high) / 2u;
                ((tryValue(middle) < 0) == (lowMs < 0) ? low : high) = middle;
            }
            // Two such values can be the next ones to each other for a script
            // that rounds. With the one that is a little too early the game
            // did not draw some frames.
            if (!better.found) {
                TryFewerFrames(tryValue, lowMs < 0 ? low : high, better);
            }
        }
        if (!better.found) SetDraws(known);
    }

    DriveRun WithRate(std::uint32_t rate) {
        SetFrames(SteadyFrames(rate));
        return Start() ? Follow(0u, 0u, {}) : DriveRun{};
    }

    Frames SteadyFrames(std::uint32_t perSecond) const {
        Frames frames;
        for (const ReplayControlTick &tick : plan_.ticks) {
            const auto until = [perSecond](std::uint32_t timeMs) {
                return std::uint64_t{timeMs} * perSecond / 1000u;
            };
            const std::uint64_t count =
                    until(tick.timeMs + tick.periodMs) - until(tick.timeMs);
            if (count == 0u) frames.without.push_back(tick.timeMs);
            for (std::uint64_t more = 1u; more < count; ++more) {
                frames.more.push_back(tick.timeMs);
            }
        }
        return frames;
    }

    using ScriptDraws = forevervalidator::scripts::ScriptMemory::Draws;

    // A random number that a drive's scripts drew after a recorded position.
    struct Drawn {
        std::uint32_t number = 0u;
        CrossingStart start;
        std::size_t until = 0u;  // the sample after it
    };

    static std::uint32_t DrawCount(const ReplaySimulationInstanceClone &now) {
        const std::vector<std::uint32_t> &memory =
                now.runtime.vehicle.scripts.memory;
        constexpr std::uint32_t At =
                forevervalidator::scripts::ScriptMemory::DrawCount;
        return At < memory.size() ? memory[At] : 0u;
    }

    void SetDraws(const std::vector<std::uint16_t> &draws) {
        draws_ = draws;
        // Where the scripts read them they stay in the same place.
        std::vector<std::uint16_t> &all = definition_.raceClips.scriptDraws;
        if (all.size() != MostDraws) {
            all.assign(MostDraws, ScriptDraws::Unknown);
            drawsSet_ = 0u;
        }
        const std::size_t count = std::min(draws.size(), all.size());
        std::copy_n(draws.begin(), count, all.begin());
        if (count < drawsSet_) {
            std::fill(all.begin() + static_cast<std::ptrdiff_t>(count),
                      all.begin() + static_cast<std::ptrdiff_t>(drawsSet_),
                      ScriptDraws::Unknown);
        }
        drawsSet_ = count;
    }
    std::vector<std::uint16_t> WithDraw(std::uint32_t number,
                                        std::uint32_t value) const {
        std::vector<std::uint16_t> draws = draws_;
        if (draws.size() <= number) {
            draws.resize(number + 1u, ScriptDraws::Unknown);
        }
        draws[number] = static_cast<std::uint16_t>(value);
        return draws;
    }

    // All that a drive drew up to its first wrong position, with the position
    // before each.
    std::vector<Drawn> DrawnBy(const DriveRun &best) {
        std::vector<Drawn> drawn;
        if (!Start()) return drawn;
        CrossingStart before{0u, session_.CaptureRuntimeClone()};
        std::size_t tick = 0u;
        const std::size_t last =
                std::min(best.exactSamples, samples_.size() - 1u);
        for (std::size_t sample = 0u;
             sample <= last && before.snapshot != nullptr; ++sample) {
            const std::size_t end = samples_[sample];
            if (end > tick &&
                session_.AdvanceIncremental(plan_.ticks, tick, end - tick)
                                .result !=
                        ReplaySimulationRunResult::Success) {
                break;
            }
            tick = end;
            const Snapshot now = session_.CaptureRuntimeClone();
            if (now == nullptr) break;
            // The run from the start has no position before it.
            const CrossingStart start =
                    sample == 0u ? CrossingStart{} : before;
            for (std::uint32_t number = DrawCount(*before.snapshot);
                 number < DrawCount(*now) && number < MostDraws; ++number) {
                drawn.push_back({number, start, sample});
            }
            before = {sample, now};
        }
        return drawn;
    }

    // How right a drive is.
    static bool IsBetter(const DriveRun &left, const DriveRun &right) {
        if (left.exactSamples != right.exactSamples) {
            return left.exactSamples > right.exactSamples;
        }
        if (left.passedSamples != right.passedSamples &&
            left.finishLateMs.has_value() && right.finishLateMs.has_value()) {
            return left.passedSamples > right.passedSamples;
        }
        if (left.FinishMissedByMs() != right.FinishMissedByMs()) {
            return left.FinishMissedByMs() < right.FinishMissedByMs();
        }
        return left.missedBy < right.missedBy;
    }

    bool Explains(const DriveRun &best, const DriveRun &run) const {
        return Repeats(run) ||
               (run.exactSamples > best.exactSamples &&
                GainsEnough(best, run)) ||
               (onlyFinish_ && run.passedSamples > best.passedSamples);
    }

    // Back to a recorded position, null for the start.
    bool GoTo(const CrossingStart &start, std::size_t &tick) {
        tick = 0u;
        if (start.snapshot == nullptr) return Start();
        if (!session_.PrepareRuntimeCloneRestore(*start.snapshot)) return false;
        session_.RestoreRuntimeClone(*start.snapshot);
        tick = samples_[start.sample];
        return true;
    }

    // Drives to the sample after a number was drawn, from the one before.
    bool DrivePast(const Drawn &draw) {
        std::size_t tick = 0u;
        if (!GoTo(draw.start, tick)) return false;
        const std::size_t end = samples_[draw.until];
        const bool drove =
                end == tick ||
                session_.AdvanceIncremental(plan_.ticks, tick, end - tick)
                                .result == ReplaySimulationRunResult::Success;
        driven_ += WorkOf(end - tick);
        return drove;
    }
    // How many numbers the scripts have drawn by then.
    std::uint32_t DrawsUntil(const Drawn &draw) {
        if (!DrivePast(draw)) return 0u;
        const Snapshot after = session_.CaptureRuntimeClone();
        return after == nullptr ? 0u : DrawCount(*after);
    }

    // A drive from where a number was drawn, null when the scripts came to the
    // same as with a number before.
    std::optional<DriveRun> WithNumber(const Drawn &draw, const DriveRun &best,
                                       SeenStates &seen) {
        if (!DrivePast(draw)) return std::nullopt;
        const Snapshot after = session_.CaptureRuntimeClone();
        if (after == nullptr) return std::nullopt;
        keyHasVariables_ = true;
        if (!seen.insert(DigestOf(StateKey(*after))).second) {
            return std::nullopt;
        }
        return ContinueFrom({draw.until, after}, best.crossings);
    }

    // One number after the other, the last ones first: values all over what
    // it can be, and then those around the closest one.
    void TryDraws(const DriveRun &best, const std::vector<Drawn> &drawn,
                  Improvement &better) {
        const std::vector<std::uint16_t> known = draws_;
        std::vector<Choice> choices;
        std::size_t left = DrawsBack;
        for (auto draw = drawn.rbegin();
             draw != drawn.rend() && left != 0u && !DrivenEnough(); ++draw) {
            // What the car passed does not depend on what comes later.
            if (onlyFinish_ && best.passedSamples < samples_.size() &&
                draw->start.sample > best.passedSamples) {
                continue;
            }
            --left;
            struct Value {
                std::uint32_t value = 0u;
                DriveRun run;
            };
            std::optional<Value> closest;
            SeenStates seen;
            Choice choice{&*draw, {}};
            bool matters = false;
            // With which the race ends too early and too late.
            std::optional<std::uint32_t> early;
            std::optional<std::uint32_t> late;
            const auto tryValue = [&](std::uint32_t value) {
                SetDraws(WithDraw(draw->number, value));
                std::optional<DriveRun> run = WithNumber(*draw, best, seen);
                SetDraws(known);
                if (!run.has_value()) return 0;
                choice.values.push_back(value);
                Value tried{value, std::move(*run)};
                const std::int32_t lateMs = tried.run.finishLateMs.value_or(0);
                if (lateMs != 0 && (!early.has_value() || !late.has_value())) {
                    (lateMs < 0 ? early : late) = value;
                }
                if (closest.has_value() &&
                    (IsBetter(tried.run, closest->run) ||
                     IsBetter(closest->run, tried.run))) {
                    matters = true;
                }
                if (!closest.has_value() ||
                    IsBetter(tried.run, closest->run)) {
                    closest = std::move(tried);
                }
                return lateMs;
            };
            std::uint32_t apart = RandomNumbers / DrawValues;
            for (std::uint32_t value = 0u; value < DrawValues; ++value) {
                tryValue(value * apart + apart / 2u);
            }
            if (!closest.has_value()) continue;
            choices.push_back(choice);
            // Where the end of the race goes with a number, it is between them.
            while (early.has_value() && late.has_value() &&
                   !Explains(best, closest->run)) {
                const std::uint32_t middle = (*early + *late) / 2u;
                if (middle == *early || middle == *late) break;
                const std::int32_t lateMs = tryValue(middle);
                if (lateMs == 0) break;
                (lateMs < 0 ? early : late) = middle;
            }
            while (matters && apart > 1u && !Explains(best, closest->run) &&
                   !DrivenEnough()) {
                const std::uint32_t around = closest->value;
                const std::uint32_t from = around - std::min(around, apart);
                const std::uint32_t to =
                        std::min(around + apart, RandomNumbers - 1u);
                apart = std::max(apart / 8u, 1u);
                for (std::uint32_t value = from; value <= to;
                     value += apart) {
                    if (value != around) tryValue(value);
                }
            }
            if (Explains(best, closest->run)) {
                SetDraws(WithDraw(draw->number, closest->value));
                better = {true, {}, std::move(closest->run), {}};
                return;
            }
        }
        if (onlyFinish_ && best.passedSamples < samples_.size()) {
            TryTwoDraws(best, choices, better);
        }
    }

    // Two numbers one after the other, such as a random direction: only both
    // together lead the car right.
    void TryPairs(const DriveRun &best, const std::vector<Drawn> &drawn,
                  Improvement &better) {
        std::size_t left = sequence_.on ? SequencePairsBack : DrawsBack;
        for (std::size_t later = drawn.size();
             later-- > 1u && left != 0u && !DrivenEnough() && !better.found;
             --left) {
            const Drawn &first = drawn[later - 1u];
            if (first.start.sample == drawn[later].start.sample &&
                first.until == drawn[later].until) {
                TryPair(best, first, better, nullptr);
            }
        }
    }

    // Two numbers that a script only draws when an earlier one has it do so,
    // such as a push that comes by chance.
    void TryHiddenPairs(const DriveRun &best, const std::vector<Drawn> &drawn,
                        Improvement &better) {
        const std::vector<std::uint16_t> known = draws_;
        std::size_t left = DrawsBack;
        for (auto draw = drawn.rbegin(); draw != drawn.rend() && left != 0u &&
                                         !DrivenEnough() && !better.found;
             ++draw, --left) {
            std::uint32_t usual = draw->number + 1u;
            for (const Drawn &one : drawn) {
                if (one.until == draw->until) {
                    usual = std::max(usual, one.number + 1u);
                }
            }
            for (const std::uint32_t value : {0u, RandomNumbers - 1u}) {
                SetDraws(WithDraw(draw->number, value));
                if (DrawsUntil(*draw) >= usual + 2u) {
                    TryHiddenPair(best, *draw, better);
                }
                if (better.found) break;
                SetDraws(known);
            }
        }
    }
    // Also as if the game had drawn no frame for a tick or two then.
    void TryHiddenPair(const DriveRun &best, const Drawn &draw,
                       Improvement &better) {
        Drawn first = draw;
        ++first.number;
        const Frames known = KnownFrames();
        for (std::uint32_t late = 0u; late <= MostTicksLate; ++late) {
            TryPair(best, first, better, nullptr);
            if (better.found) {
                better.frames = KnownFrames();
                return;
            }
            const std::optional<std::uint32_t> timeMs =
                    DrawnAtMs(draw, first.number + 2u);
            if (!timeMs.has_value()) break;
            Frames frames = KnownFrames();
            std::vector<std::uint32_t> &more = frames.more;
            more.erase(std::remove(more.begin(), more.end(), *timeMs),
                       more.end());
            std::vector<std::uint32_t> &without = frames.without;
            without.insert(std::lower_bound(without.begin(), without.end(),
                                            *timeMs),
                           *timeMs);
            SetFrames(frames);
        }
        SetFrames(known);
    }
    // The tick after which the scripts have drawn so many numbers.
    std::optional<std::uint32_t> DrawnAtMs(const Drawn &draw,
                                           std::uint32_t count) {
        std::size_t tick = 0u;
        if (!GoTo(draw.start, tick)) return std::nullopt;
        for (; tick < samples_[draw.until]; ++tick) {
            const bool drove =
                    session_.AdvanceIncremental(plan_.ticks, tick, 1u)
                            .result == ReplaySimulationRunResult::Success;
            driven_ += WorkOf(1u);
            if (!drove) break;
            const Snapshot now = session_.CaptureRuntimeClone();
            if (now == nullptr) break;
            // The frame comes after the tick before.
            if (DrawCount(*now) >= count && tick != 0u) {
                return plan_.ticks[tick - 1u].timeMs;
            }
        }
        return std::nullopt;
    }

    // What is not known when a pair is looked for, and the pair's place.
    struct Pair {
        std::int32_t one = 0;
        std::int32_t other = 0;
        DriveRun run;
    };
    struct PairChosen {
        DriveRun before;
        Drawn first;
        std::vector<std::uint16_t> known;
        // Whether it follows from the pair before it, so that no other one
        // can be the right one.
        bool inSequence = false;
    };
    // Where the pairs are that nearly give the recorded drive.
    struct PairLine {
        std::int32_t Pair::*along = &Pair::one;
        std::int32_t Pair::*across = &Pair::other;
        // Pairs for a direction, see TryDirections.
        bool directions = false;
        bool up = false;
        double right = 0.0;
        // Of any other line.
        std::int32_t from = 0;
        std::int32_t at = 0;
        double rise = 0.0;

        bool IsNear(const Pair &pair) const {
            if (directions) {
                const double length = pair.*along - Middle;
                return (length > 0.0) == up &&
                       std::abs((pair.*across - Middle) / length - right) <=
                               DirectionsAround;
            }
            return std::abs(at + rise * (pair.*along - from) -
                            pair.*across) <= LineBeside;
        }
    };
    // A drive with the numbers that lead to it.
    struct NumberedDrive {
        std::vector<std::uint16_t> draws;
        DriveRun run;
    };

    static std::vector<Drawn> DrawnAfter(
            std::vector<Drawn> drawn, const std::vector<PairChosen> &chosen) {
        if (!chosen.empty()) {
            const std::uint32_t last = chosen.back().first.number + 1u;
            drawn.erase(std::remove_if(drawn.begin(), drawn.end(),
                                       [last](const Drawn &draw) {
                                           return draw.number <= last;
                                       }),
                        drawn.end());
        }
        return drawn;
    }

    // The scripts' random numbers are the C library's, one sequence with those
    // the game itself uses. So a pair says which ones can come after it, and
    // only a few of those are near a line of pairs.
    static std::uint32_t NextRandom(std::uint32_t state) {
        return state * 214013u + 2531011u;
    }
    static std::uint32_t RandomNumber(std::uint32_t state) {
        return (state >> 16u) & (RandomNumbers - 1u);
    }

    // The pair that comes after the one chosen last. False if none explains
    // the recorded drive.
    template <class TryPairOf, class Explained, class Found>
    bool TryNextInSequence(const PairLine &line, std::uint32_t number,
                           const std::vector<std::uint16_t> &known,
                           const TryPairOf &tryPair, const Explained &explains,
                           const Found &found) {
        const std::uint32_t before = pairsChosen_.back().first.number;
        if (before + 1u >= number || number > known.size()) return false;
        for (std::uint32_t low = 0u; low < 0x10000u; ++low) {
            std::uint32_t state =
                    NextRandom(std::uint32_t{known[before]} << 16u | low);
            if (RandomNumber(state) != known[before + 1u]) continue;
            for (std::uint32_t after = 0u; after < sequence_.end; ++after) {
                state = NextRandom(state);
                if (after < sequence_.begin) continue;
                Pair pair;
                pair.one = static_cast<std::int32_t>(RandomNumber(state));
                pair.other = static_cast<std::int32_t>(
                        RandomNumber(NextRandom(state)));
                if (!line.IsNear(pair)) continue;
                if (DrivenEnough()) return false;
                const std::optional<Pair> tried =
                        tryPair(pair.one, pair.other);
                if (tried.has_value() && explains(*tried)) {
                    found(*tried);
                    return true;
                }
            }
        }
        return false;
    }

    // The next pair by the sequence of the one before. If that one does not
    // follow from another one, any that gives the same drive can be right.
    void TrySequence(const DriveRun &best, Improvement &better) {
        if (pairsChosen_.empty()) return;
        const std::vector<std::uint16_t> draws = draws_;
        const std::vector<PairChosen> chosen = pairsChosen_;
        const PairChosen &last = chosen.back();
        std::vector<NumberedDrive> ways{{draws, best}};
        std::vector<Drawn> drawn = DrawnAfter(DrawnBy(best), chosen);
        if (drawn.size() < 2u) return;
        if (!last.inSequence) {
            std::vector<NumberedDrive> others;
            Improvement none;
            SetDraws(last.known);
            TryPair(last.before, last.first, none, &others);
            for (NumberedDrive &other : others) {
                ways.push_back(std::move(other));
            }
        }
        sequence_ = {};
        sequence_.on = true;
        pairsBeat_ = &best;
        for (const std::uint32_t end : SequenceSteps) {
            sequence_.end = end;
            for (const NumberedDrive &way : ways) {
                if (DrivenEnough() || better.found) break;
                SetDraws(way.draws);
                pairsChosen_ = chosen;
                TryPairs(way.run, DrawnAfter(DrawnBy(way.run), chosen),
                         better);
            }
            sequence_.begin = end;
        }
        pairsBeat_ = nullptr;
        sequence_ = {};
        if (better.found) return;
        SetDraws(draws);
        pairsChosen_ = chosen;
    }

    // A push after the last recorded position, which only shows in the time of
    // the finish. The first numbers of the sequence that give that time are
    // taken: up to three, one by which the script pushes and a pair.
    void TryLastPush(const DriveRun &best, Improvement &better) {
        std::size_t from = 0u;
        if (pairsChosen_.empty() || !finishMs_.has_value() ||
            !GoTo(best.crossings.empty() ? CrossingStart{}
                                         : best.crossings.back(),
                  from)) {
            return;
        }
        const std::size_t last = samples_.back();
        if (from < last &&
            session_.AdvanceIncremental(plan_.ticks, from, last - from)
                            .result != ReplaySimulationRunResult::Success) {
            return;
        }
        const Snapshot atLast = session_.CaptureRuntimeClone();
        if (atLast == nullptr) return;
        const std::vector<std::uint16_t> known = draws_;
        const CrossingStart start{samples_.size() - 1u, atLast};
        const auto finish = [&](std::uint32_t number,
                                const std::array<std::uint32_t, 3> &values) {
            SetDraws(known);
            for (std::uint32_t index = 0u; index < values.size(); ++index) {
                SetDraws(WithDraw(number + index, values[index]));
            }
            return DriveToFinish(start);
        };
        const Snapshot plain = DriveToFinish(start);
        if (plain == nullptr) return;
        const std::vector<std::uint32_t> states = StatesAfterLastPair(known);
        const std::uint32_t firstNumber = DrawCount(*atLast);
        const std::uint32_t endNumber = DrawCount(*plain);
        for (std::uint32_t number = firstNumber;
             number < endNumber && number < MostDraws - 3u; ++number) {
            const Snapshot low = finish(number, {0u, 0u, 0u});
            const Snapshot high =
                    finish(number, {RandomNumbers - 1u, 0u, 0u});
            if (low == nullptr || high == nullptr ||
                (SamePlace(*low, *plain) && SamePlace(*high, *plain))) {
                continue;
            }
            std::vector<std::uint32_t> now = states;
            for (std::uint32_t after = 0u;
                 after < SequenceSteps[0] && !DrivenEnough(); ++after) {
                for (std::uint32_t &state : now) {
                    const std::uint32_t one = state;
                    const std::uint32_t two = NextRandom(one);
                    const std::uint32_t three = NextRandom(two);
                    state = two;
                    const Snapshot end = finish(
                            number, {RandomNumber(one), RandomNumber(two),
                                     RandomNumber(three)});
                    if (end == nullptr || !FinishedInTime(*end)) continue;
                    DriveRun run =
                            Start() ? Follow(0u, 0u, {}) : DriveRun{};
                    if (!Repeats(run)) continue;
                    better = {true, {}, std::move(run), {}};
                    return;
                }
            }
        }
        SetDraws(known);
    }
    // What the sequence can be at after the pair chosen last.
    std::vector<std::uint32_t> StatesAfterLastPair(
            const std::vector<std::uint16_t> &known) const {
        std::vector<std::uint32_t> states;
        const std::uint32_t one = pairsChosen_.back().first.number;
        if (known.size() < one + 2u) return states;
        for (std::uint32_t low = 0u; low < 0x10000u; ++low) {
            const std::uint32_t state =
                    NextRandom(std::uint32_t{known[one]} << 16u | low);
            if (RandomNumber(state) == known[one + 1u]) {
                states.push_back(NextRandom(state));
            }
        }
        return states;
    }
    // Drives on to the time of the recorded finish.
    Snapshot DriveToFinish(const CrossingStart &start) {
        std::size_t tick = 0u;
        if (!GoTo(start, tick)) return nullptr;
        std::size_t end = tick;
        while (end < plan_.ticks.size() &&
               RaceMs(end) <= static_cast<std::int32_t>(*finishMs_)) {
            ++end;
        }
        const bool drove =
                session_.AdvanceIncremental(plan_.ticks, tick, end - tick)
                        .result == ReplaySimulationRunResult::Success;
        driven_ += WorkOf(end - tick);
        if (!drove) return nullptr;
        return session_.CaptureRuntimeClone();
    }
    bool FinishedInTime(const ReplaySimulationInstanceClone &end) const {
        return end.race.progress.raceCompleted &&
               static_cast<std::int32_t>(
                       end.race.preparedEventTimeMs -
                       plan_.ticks[samples_.front()].timeMs) ==
                       static_cast<std::int32_t>(*finishMs_);
    }
    static bool SamePlace(const ReplaySimulationInstanceClone &left,
                          const ReplaySimulationInstanceClone &right) {
        const GmVec3 &one = left.runtime.body.currentState.position;
        const GmVec3 &other = right.runtime.body.currentState.position;
        return one.x == other.x && one.y == other.y && one.z == other.z;
    }

    // Goes on from a pair as if the car's place grew evenly with both numbers,
    // for as long as that leads closer to the recorded one.
    template <class TryPairOf, class Done>
    void Approach(Pair &pair, const TryPairOf &tryPair, const Done &done) {
        std::int32_t apart = ApproachApart;
        for (std::uint32_t step = 0u;
             step < ApproachSteps && !done(pair) && !DrivenEnough(); ++step) {
            const auto beside = [&](std::int32_t one, std::int32_t other)
                    -> std::optional<Pair> {
                for (const std::int32_t way : {apart, -apart}) {
                    std::optional<Pair> next =
                            tryPair(pair.one + way * one,
                                    pair.other + way * other);
                    if (next.has_value() &&
                        next->run.exactSamples == pair.run.exactSamples) {
                        return next;
                    }
                }
                return std::nullopt;
            };
            const std::optional<Pair> byOne = beside(1, 0);
            const std::optional<Pair> byOther = beside(0, 1);
            std::optional<Pair> closest;
            const auto keep = [&](std::optional<Pair> next) {
                if (next.has_value() &&
                    IsBetter(next->run, closest ? closest->run : pair.run)) {
                    closest = std::move(next);
                }
            };
            if (byOne.has_value() && byOther.has_value()) {
                const GmVec3 &now = pair.run.missed;
                const auto change = [&](const Pair &next, double by) {
                    const GmVec3 &then = next.run.missed;
                    return std::array<double, 3>{(double{then.x} - now.x) / by,
                                                 (double{then.y} - now.y) / by,
                                                 (double{then.z} - now.z) / by};
                };
                const auto times = [](const std::array<double, 3> &left,
                                      const std::array<double, 3> &right) {
                    return left[0] * right[0] + left[1] * right[1] +
                           left[2] * right[2];
                };
                const std::array<double, 3> one =
                        change(*byOne, byOne->one - pair.one);
                const std::array<double, 3> other =
                        change(*byOther, byOther->other - pair.other);
                const std::array<double, 3> missed{now.x, now.y, now.z};
                const double a = times(one, one);
                const double b = times(one, other);
                const double c = times(other, other);
                const double divisor = a * c - b * b;
                if (divisor > 0.0) {
                    const double u = times(one, missed);
                    const double v = times(other, missed);
                    const double toOne = (b * v - c * u) / divisor;
                    const double toOther = (b * u - a * v) / divisor;
                    for (const double part : {1.0, 0.5, 0.25}) {
                        const double nextOne = pair.one + part * toOne;
                        const double nextOther = pair.other + part * toOther;
                        if (std::abs(nextOne) >= RandomNumbers ||
                            std::abs(nextOther) >= RandomNumbers) {
                            continue;
                        }
                        keep(tryPair(static_cast<std::int32_t>(
                                             std::lround(nextOne)),
                                     static_cast<std::int32_t>(
                                             std::lround(nextOther))));
                    }
                }
            }
            keep(byOne);
            keep(byOther);
            if (closest.has_value()) {
                pair = std::move(*closest);
            } else if (apart == 1) {
                break;
            } else {
                apart = std::max(apart / 4, 1);
            }
        }
        // As close as places are stored: what the car does then goes up and
        // down from one number to the next.
        for (std::int32_t away = 1;
             away <= NearestAround && pair.run.missedBy < NearestMissedBy &&
             !done(pair) && !DrivenEnough();
             ++away) {
            std::optional<Pair> closest;
            for (std::int32_t one = -away; one <= away; ++one) {
                const std::int32_t step = std::abs(one) == away ? 1 : 2 * away;
                for (std::int32_t other = -away; other <= away; other += step) {
                    std::optional<Pair> next =
                            tryPair(pair.one + one, pair.other + other);
                    if (next.has_value() &&
                        IsBetter(next->run,
                                 closest ? closest->run : pair.run)) {
                        closest = std::move(next);
                    }
                }
            }
            if (closest.has_value()) {
                pair = std::move(*closest);
                away = 0;
            }
        }
    }

    // With `all`, every pair that is right for the longest time goes there.
    void TryPair(const DriveRun &best, const Drawn &first,
                 Improvement &better, std::vector<NumberedDrive> *all,
                 std::uint32_t values = PairValues) {
        const std::vector<std::uint16_t> known = draws_;
        SeenStates seen;
        const auto tryPair = [&](std::int32_t one, std::int32_t other)
                -> std::optional<Pair> {
            constexpr auto Last = static_cast<std::int32_t>(RandomNumbers) - 1;
            if (one < 0 || other < 0 || one > Last || other > Last) {
                return std::nullopt;
            }
            SetDraws(known);
            SetDraws(WithDraw(first.number, static_cast<std::uint32_t>(one)));
            SetDraws(WithDraw(first.number + 1u,
                              static_cast<std::uint32_t>(other)));
            std::optional<DriveRun> run = WithNumber(first, best, seen);
            if (!run.has_value()) return std::nullopt;
            return Pair{one, other, std::move(*run)};
        };
        const auto closer = [](const Pair &left, const Pair &right) {
            return IsBetter(left.run, right.run);
        };
        const auto choose = [&](const Pair &pair) {
            SetDraws(known);
            SetDraws(WithDraw(first.number,
                              static_cast<std::uint32_t>(pair.one)));
            SetDraws(WithDraw(first.number + 1u,
                              static_cast<std::uint32_t>(pair.other)));
        };
        const auto found = [&](const Pair &pair) {
            choose(pair);
            better = {true, {}, pair.run, {}};
            while (!pairsChosen_.empty() &&
                   pairsChosen_.back().first.number >= first.number) {
                pairsChosen_.pop_back();
            }
            pairsChosen_.push_back({best, first, known, sequence_.on});
        };
        const auto explains = [&](const Pair &pair) {
            return all == nullptr &&
                   Explains(pairsBeat_ != nullptr ? *pairsBeat_ : best,
                            pair.run);
        };
        const auto lineKnown = sequence_.lines.find(first.number);
        if (sequence_.on && lineKnown != sequence_.lines.end()) {
            if (!lineKnown->second.has_value() ||
                !TryNextInSequence(*lineKnown->second, first.number, known,
                                   tryPair, explains, found)) {
                SetDraws(known);
            }
            return;
        }
        if (sequence_.on) sequence_.lines[first.number] = std::nullopt;
        const auto apartAtFirst =
                static_cast<std::int32_t>(RandomNumbers / values);
        std::vector<Pair> pairs;
        for (std::uint32_t index = 0u; index < values * values;
             ++index) {
            const auto at = [apartAtFirst](std::uint32_t place) {
                return static_cast<std::int32_t>(place) * apartAtFirst +
                       apartAtFirst / 2;
            };
            std::optional<Pair> pair =
                    tryPair(at(index / values), at(index % values));
            if (pair.has_value()) pairs.push_back(std::move(*pair));
        }
        std::stable_sort(pairs.begin(), pairs.end(), closer);
        const bool goesOn = pairs.size() >= PairsApart && all == nullptr &&
                            values < MorePairValues;
        // The others can lead to another way of touching the ground.
        std::vector<Pair> others;
        for (std::size_t index = PairsFollowed;
             index < std::min(pairs.size(), values < MorePairValues
                                                        ? OtherPairsFollowed
                                                        : MorePairsFollowed);
             ++index) {
            others.push_back(std::move(pairs[index]));
        }
        pairs.resize(std::min(pairs.size(), PairsFollowed));
        const auto follow = [&](Pair &pair) {
            for (std::int32_t apart = apartAtFirst / 2;
                 apart != 0 && !explains(pair) && !DrivenEnough();) {
                std::optional<Pair> closest;
                for (std::int32_t side = 0; side < 9; ++side) {
                    if (side == 4) continue;
                    std::optional<Pair> next =
                            tryPair(pair.one + (side / 3 - 1) * apart,
                                    pair.other + (side % 3 - 1) * apart);
                    if (next.has_value() &&
                        closer(*next, closest ? *closest : pair)) {
                        closest = std::move(next);
                    }
                }
                if (closest.has_value()) {
                    pair = std::move(*closest);
                } else {
                    apart /= 2;
                }
            }
            Approach(pair, tryPair, explains);
            return explains(pair);
        };
        for (Pair &pair : pairs) {
            if (follow(pair) && !sequence_.on) return found(pair);
        }
        // Many pairs come to nearly the same, those of one direction for
        // example. They lie on a line, and one of them is the right one.
        pairs.erase(std::remove_if(pairs.begin(), pairs.end(),
                                   [&](const Pair &pair) {
                                       return pair.run.exactSamples <=
                                              first.until;
                                   }),
                    pairs.end());
        if (pairs.empty() && all == nullptr && !sequence_.on) {
            std::optional<Pair> closest;
            for (Pair &pair : others) {
                if (DrivenEnough()) break;
                if (follow(pair)) return found(pair);
                if (pair.run.exactSamples > first.until &&
                    pair.run.exactSamples > best.exactSamples &&
                    (!closest.has_value() || closer(pair, *closest))) {
                    closest = std::move(pair);
                }
            }
            if (closest.has_value()) return found(*closest);
            if (goesOn && !DrivenEnough()) {
                SetDraws(known);
                return TryPair(best, first, better, all, MorePairValues);
            }
        }
        if (pairs.size() < 2u) return SetDraws(known);
        const auto ends = [&](std::int32_t Pair::*along) {
            const auto found = std::minmax_element(
                    pairs.begin(), pairs.end(),
                    [along](const Pair &left, const Pair &right) {
                        return left.*along < right.*along;
                    });
            return std::make_pair(*found.first, *found.second);
        };
        const auto byOne = ends(&Pair::one);
        const auto byOther = ends(&Pair::other);
        const bool one = byOne.second.one - byOne.first.one >=
                         byOther.second.other - byOther.first.other;
        const auto &[from, to] = one ? byOne : byOther;
        const auto along = one ? &Pair::one : &Pair::other;
        const auto across = one ? &Pair::other : &Pair::one;
        const std::int64_t length = to.*along - from.*along;
        const std::int64_t rise = to.*across - from.*across;
        if (length == 0) return SetDraws(known);
        // Without one that explains enough the best one is kept: what the car
        // does next can have another reason.
        std::optional<Pair> closest;
        std::uint32_t alike = 0u;
        std::uint32_t asLong = 0u;
        // Whether nothing else needs a try.
        const auto consider = [&](const Pair &pair) {
            if (explains(pair)) {
                found(pair);
                return true;
            }
            if (pair.run.exactSamples <= best.exactSamples) return false;
            if (!closest.has_value() || closer(pair, *closest)) {
                if (!closest.has_value() ||
                    pair.run.exactSamples > closest->run.exactSamples) {
                    alike = 0u;
                    asLong = 0u;
                    if (all != nullptr) all->clear();
                }
                closest = pair;
            }
            if (pair.run.exactSamples != closest->run.exactSamples) {
                return false;
            }
            if (all != nullptr) {
                if (all->size() < OtherPairs) {
                    choose(pair);
                    all->push_back({draws_, pair.run});
                    SetDraws(known);
                }
                return ++asLong == PairsLookedAt;
            }
            // Exact, and then far off at once.
            if (closest->run.missedBy > PairMissedBy && ++alike == PairsAlike) {
                found(*closest);
                return true;
            }
            return false;
        };
        const auto pairOf = [&](std::int32_t at, std::int32_t next) {
            return one ? tryPair(at, next) : tryPair(next, at);
        };
        const Pair &right =
                *std::min_element(pairs.begin(), pairs.end(), closer);
        PairLine line;
        line.along = along;
        line.across = across;
        line.directions =
                (from.*along - Middle) * (to.*along - Middle) > 0.0 &&
                std::abs((from.*along - Middle) * rise -
                         (from.*across - Middle) * length) <
                        DirectionsPast * static_cast<double>(length);
        line.up = right.*along > Middle;
        line.right = (right.*across - Middle) / (right.*along - Middle);
        line.from = from.*along;
        line.at = from.*across;
        line.rise = static_cast<double>(rise) / static_cast<double>(length);
        if (sequence_.on) {
            sequence_.lines[first.number] = line;
            if (!TryNextInSequence(line, first.number, known, tryPair,
                                   explains, found)) {
                SetDraws(known);
            }
            return;
        }
        if (line.directions) {
            if (TryDirections(line.up, line.right, pairOf, consider)) {
                return;
            }
        } else if (TryLine(from, to, along, across, first.until, pairOf,
                           consider)) {
            return;
        }
        if (closest.has_value() && all == nullptr) return found(*closest);
        SetDraws(known);
    }

    // The pairs on the line through two of them.
    template <class PairOf, class Consider>
    bool TryLine(const Pair &from, const Pair &to, std::int32_t Pair::*along,
                 std::int32_t Pair::*across, std::size_t until,
                 const PairOf &pairOf, const Consider &consider) {
        const std::int64_t length = to.*along - from.*along;
        const std::int64_t rise = to.*across - from.*across;
        for (const std::int32_t step : {1, -1}) {
            const Pair &start = step > 0 ? from : to;
            // The line is known better with every pair on it.
            std::int64_t aside = 0;
            for (std::int32_t at = start.*along;
                 at >= 0 && at < static_cast<std::int32_t>(RandomNumbers) &&
                 !DrivenEnough();
                 at += step) {
                const std::int64_t line =
                        start.*across +
                        rise * (at - start.*along) / length + aside;
                for (std::int64_t beside = -1; beside <= 1; ++beside) {
                    const std::optional<Pair> pair = pairOf(
                            at, static_cast<std::int32_t>(line + beside));
                    if (!pair.has_value()) continue;
                    if (consider(*pair)) return true;
                    if (pair->run.exactSamples > until + 1u) {
                        aside += beside;
                        break;
                    }
                }
            }
        }
        return false;
    }

    // Two numbers for a direction: the line goes through the middle of all
    // numbers. First the directions around the one that is nearly right, then
    // every pair of those with which the car is hardly off. `right` is how
    // much the number across changes with the one along the line.
    template <class PairOf, class Consider>
    bool TryDirections(bool up, double right, const PairOf &pairOf,
                       const Consider &consider) {
        constexpr auto Last = static_cast<std::int32_t>(RandomNumbers) - 1;
        const auto tryBetween = [&](std::int32_t at, double lowest,
                                    double highest, const auto &tried) {
            double low = Middle + lowest * (at - Middle);
            double high = Middle + highest * (at - Middle);
            if (low > high) std::swap(low, high);
            const auto end = static_cast<std::int32_t>(std::floor(high));
            for (auto next = static_cast<std::int32_t>(std::ceil(low));
                 next <= end && !DrivenEnough(); ++next) {
                const std::optional<Pair> pair = pairOf(at, next);
                if (!pair.has_value()) continue;
                tried((next - Middle) / (at - Middle), pair->run);
                if (consider(*pair)) return true;
            }
            return false;
        };
        struct Tried {
            double direction = 0.0;
            std::size_t exactSamples = 0u;
            float missedDigits = 0.0f;
        };
        std::vector<Tried> around;
        const auto note = [&](double direction, const DriveRun &run) {
            around.push_back({direction, run.exactSamples, run.missedDigits});
        };
        for (std::int32_t back = 0; back < DirectionsTried; ++back) {
            if (tryBetween(up ? Last - back : back, right - DirectionsAround,
                           right + DirectionsAround, note)) {
                return true;
            }
        }
        std::size_t most = 0u;
        for (const Tried &one : around) {
            most = std::max(most, one.exactSamples);
        }
        around.erase(std::remove_if(around.begin(), around.end(),
                                    [most](const Tried &one) {
                                        return one.exactSamples != most &&
                                               one.missedDigits >
                                                       HardlyMissedDigits;
                                    }),
                     around.end());
        std::sort(around.begin(), around.end(),
                  [](const Tried &left, const Tried &right) {
                      return left.direction < right.direction;
                  });
        std::vector<std::pair<double, double>> ranges;
        for (const Tried &one : around) {
            const double from = one.direction - DirectionsBeside;
            const double to = one.direction + DirectionsBeside;
            if (!ranges.empty() && ranges.back().second >= from) {
                ranges.back().second = to;
            } else {
                ranges.push_back({from, to});
            }
        }
        const auto nothing = [](double, const DriveRun &) {};
        for (std::int32_t back = 0;
             back < static_cast<std::int32_t>(RandomNumbers) / 2; ++back) {
            for (const auto &[lowest, highest] : ranges) {
                if (tryBetween(up ? Last - back : back, lowest, highest,
                               nothing)) {
                    return true;
                }
            }
        }
        return false;
    }

    // A number and the values of it that make a difference.
    struct Choice {
        const Drawn *draw = nullptr;
        std::vector<std::uint32_t> values;
    };

    // For numbers that only together lead to a checkpoint.
    void TryTwoDraws(const DriveRun &best, const std::vector<Choice> &choices,
                     Improvement &better) {
        const std::vector<std::uint16_t> known = draws_;
        for (std::size_t later = 0u; later < choices.size(); ++later) {
            for (std::size_t first = later + 1u; first < choices.size();
                 ++first) {
                for (const std::uint32_t one : choices[first].values) {
                    for (const std::uint32_t other : choices[later].values) {
                        if (DrivenEnough()) {
                            SetDraws(known);
                            return;
                        }
                        SetDraws(known);
                        SetDraws(WithDraw(choices[first].draw->number, one));
                        SetDraws(WithDraw(choices[later].draw->number, other));
                        DriveRun run = ContinueFrom(
                                choices[first].draw->start, best.crossings);
                        if (Explains(best, run)) {
                            better = {true, {}, std::move(run), {}};
                            return;
                        }
                    }
                }
            }
        }
        SetDraws(known);
    }

    // Where scripts can be with what they drew so far.
    struct DrawnDrive {
        Snapshot state;
        std::vector<std::uint16_t> draws;
    };

    // Every number that makes a difference to the scripts, for a race whose
    // positions are right whatever they draw.
    void TryDrawsTogether(Improvement &better) {
        const std::vector<std::uint16_t> known = draws_;
        SetDraws({});
        keyHasVariables_ = true;
        std::vector<DrawnDrive> drives;
        if (Start()) drives.push_back({session_.CaptureRuntimeClone(), {}});
        std::size_t tick = 0u;
        for (std::size_t sample = 0u;
             sample < samples_.size() && !drives.empty(); ++sample) {
            if (DrivenEnough()) {
                drives.clear();
                break;
            }
            std::map<std::string, DrawnDrive> after;
            for (const DrawnDrive &drive : drives) {
                AddDrawn(drive, tick, samples_[sample], after);
                if (after.size() > MostDrawnDrives) break;
            }
            tick = samples_[sample];
            drives.clear();
            if (after.size() > MostDrawnDrives) break;
            for (auto &[key, drive] : after) {
                if (IsAsRecorded(*drive.state, tick) &&
                    (!drive.state->race.progress.raceCompleted ||
                     sample + 1u == samples_.size())) {
                    drives.push_back(std::move(drive));
                }
            }
        }
        for (const DrawnDrive &drive : drives) {
            SetDraws(drive.draws);
            DriveRun run = ContinueFrom({samples_.size() - 1u, drive.state},
                                        {});
            if (!Repeats(run)) continue;
            // The last numbers, after the last position, are any.
            better = {true, {}, std::move(run), {}};
            return;
        }
        SetDraws(known);
    }

    // The drive up to a tick, once for every number that it draws until there
    // and that leads somewhere else.
    void AddDrawn(const DrawnDrive &drive, std::size_t from, std::size_t to,
                  std::map<std::string, DrawnDrive> &after) {
        const auto drawnTo = [&](const std::vector<std::uint16_t> &draws) {
            SetDraws(draws);
            if (!session_.PrepareRuntimeCloneRestore(*drive.state)) {
                return Snapshot{};
            }
            session_.RestoreRuntimeClone(*drive.state);
            driven_ += to - from;
            if (to > from &&
                session_.AdvanceIncremental(plan_.ticks, from, to - from)
                                .result !=
                        ReplaySimulationRunResult::Success) {
                return Snapshot{};
            }
            return session_.CaptureRuntimeClone();
        };
        std::map<std::string, DrawnDrive> now;
        const Snapshot first = drawnTo(drive.draws);
        if (first == nullptr) return;
        const std::size_t number =
                std::max<std::size_t>(drive.draws.size(),
                                      DrawCount(*drive.state));
        if (DrawCount(*first) <= number || number >= MostDraws) {
            after.try_emplace(StateKey(*first), DrawnDrive{first, drive.draws});
            return;
        }
        for (std::uint32_t value = 0u; value < DrawValues; ++value) {
            constexpr std::uint32_t Apart = RandomNumbers / DrawValues;
            std::vector<std::uint16_t> draws = drive.draws;
            draws.resize(number + 1u, ScriptDraws::Unknown);
            draws[number] = static_cast<std::uint16_t>(value * Apart +
                                                       Apart / 2u);
            const Snapshot state = drawnTo(draws);
            if (state == nullptr) continue;
            now.try_emplace(StateKey(*state),
                            DrawnDrive{drive.state, std::move(draws)});
        }
        for (const auto &[key, one] : now) {
            AddDrawn(one, from, to, after);
            if (after.size() > MostDrawnDrives || DrivenEnough()) return;
        }
    }

    // The try before can have ended anywhere in a drive like this one. The
    // first is the state from the map's loading.
    std::vector<ScriptState> StartStates(const DriveRun &best) {
        std::vector<ScriptState> states;
        if (definition_.raceClips.scriptStart != nullptr || !Start()) {
            return states;
        }
        std::set<std::string> known;
        std::size_t tick = 0u;
        // A car that starts at another place says nothing about the earlier
        // try, which can have been of any length.
        const std::size_t last =
                best.exactSamples == 0u
                        ? samples_.size() - 1u
                        : std::min(best.exactSamples, samples_.size() - 1u);
        for (std::size_t sample = 0u; sample <= last; ++sample) {
            const std::size_t end = samples_[sample];
            if (end > tick &&
                session_.AdvanceIncremental(plan_.ticks, tick, end - tick)
                                .result !=
                        ReplaySimulationRunResult::Success) {
                break;
            }
            tick = end;
            const Snapshot now = session_.CaptureRuntimeClone();
            if (now == nullptr) break;
            const std::vector<std::uint32_t> &memory =
                    now->runtime.vehicle.scripts.memory;
            if (known.insert(ScriptStateKey(memory)).second) {
                states.push_back(
                        std::make_shared<const std::vector<std::uint32_t>>(
                                memory));
            }
        }
        return states;
    }

    void TryStarts(const DriveRun &best, const std::vector<ScriptState> &states,
                   Improvement &better) {
        if (definition_.raceClips.scriptStart != nullptr) return;
        struct {
            ScriptState memory;
            DriveRun run;
        } closest;
        // The best of those that explain more.
        std::optional<DriveRun> found;
        ScriptState foundStart;
        const std::size_t count = states.size();
        const std::size_t tried = std::min(count, StartsTried + 1u);
        for (std::size_t index = 1u; index < tried && !DrivenEnough();
             ++index) {
            // Most tries end soon.
            const std::size_t at =
                    tried == count
                            ? index
                            : std::max(index, index * index * (count - 1u) /
                                                      (StartsTried *
                                                       StartsTried));
            definition_.raceClips.scriptStart = states[at];
            if (!Start()) break;
            DriveRun run = Follow(0u, 0u, {});
            if (Explains(best, run)) {
                if (!found.has_value() || IsBetter(run, *found)) {
                    foundStart = states[at];
                    found = std::move(run);
                    if (Repeats(*found)) break;
                }
                continue;
            }
            // One with which the race ends at all can need more to be right.
            if (run.exactSamples == best.exactSamples &&
                run.FinishMissedByMs() < best.FinishMissedByMs() &&
                (closest.run.exactSamples == 0u ||
                 IsBetter(run, closest.run))) {
                closest = {definition_.raceClips.scriptStart, std::move(run)};
            }
        }
        if (found.has_value()) {
            definition_.raceClips.scriptStart = std::move(foundStart);
            better = {true, {}, std::move(*found), {}};
            return;
        }
        definition_.raceClips.scriptStart = std::move(closest.memory);
        if (closest.run.exactSamples != 0u) {
            better = {true, {}, std::move(closest.run), {}};
        }
    }

    // A place of the race's memory (scripts::host_memory) in that of a state.
    std::size_t RaceWord(std::uint32_t offset) const {
        namespace scripts = forevervalidator::scripts;
        return (definition_.raceClips.scripts->facts.hostMemory + offset -
                scripts::MemoryBase) /
               4u;
    }
    // Where it has the last clip.
    std::size_t ClipWord() const {
        namespace scripts = forevervalidator::scripts;
        return RaceWord(scripts::host_memory::InGameClipPlayer +
                        scripts::clip_player::Clip);
    }

    // What ReplayVehicleScripts takes from a scriptStart.
    std::string ScriptStateKey(
            const std::vector<std::uint32_t> &memory) const {
        namespace scripts = forevervalidator::scripts;
        const RaceScriptPlan &plan = *definition_.raceClips.scripts;
        const std::size_t race =
                (plan.facts.hostMemory - scripts::MemoryBase) / 4u;
        const std::size_t made =
                scripts::ScriptMemory::HeaderWords + plan.image.globalWords;
        const std::size_t clip = ClipWord();
        const std::size_t spawn =
                RaceWord(scripts::host_memory::SpawnSet);
        const auto taken = [&](std::size_t index) {
            return index < race || index >= made || index == clip ||
                   (index >= spawn &&
                    index <= spawn + scripts::host_memory::SpawnWords);
        };
        std::string key;
        for (std::size_t index = scripts::ScriptMemory::HeaderWords;
             index < memory.size(); ++index) {
            if (!taken(index)) continue;
            char bytes[sizeof(std::uint32_t)];
            std::memcpy(bytes, &memory[index], sizeof(bytes));
            key.append(bytes, sizeof(bytes));
        }
        return key;
    }


    ReplaySimulationSession &session_;
    ReplaySimulationDefinition definition_;
    NearestDrive nearest_;
    bool scripts_ = false;
    bool ratesTried_ = false;
    // The ticks driven, and how many may be.
    std::uint64_t racedTicks_ = 0u;  // without the waiting at the end
    std::uint64_t driven_ = 0u;
    std::uint64_t framesDriven_ = 0u;  // to try how frames were drawn
    std::uint64_t framesLimit_ = 0u;
    std::uint64_t allFramesLimit_ = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t drivenLimit_ = std::numeric_limits<std::uint64_t>::max();
    // Looks for a drive that ends at the right time only.
    bool onlyFinish_ = false;
    std::vector<std::int32_t> passesMs_;
    // When the recorded race ended, on a map with scripts.
    std::optional<std::uint32_t> finishMs_;
    std::vector<std::uint16_t> draws_;
    std::size_t drawsSet_ = 0u;  // so many in definition_
    // The pairs in them that were looked for, in the order they were drawn.
    std::vector<PairChosen> pairsChosen_;
    // For TrySequence: how many numbers after the last pair, and the lines of
    // the pairs by their first number.
    struct {
        bool on = false;
        std::uint32_t begin = 0u;
        std::uint32_t end = 0u;
        std::map<std::uint32_t, std::optional<PairLine>> lines;
    } sequence_;
    // The drive that pairs have to be better than, null for the one they
    // start from.
    const DriveRun *pairsBeat_ = nullptr;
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
    // Follow leaves the car there.
    std::size_t followedSamples_ = std::numeric_limits<std::size_t>::max();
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
    RecordedDrive unknown;
    unknown.raceClockMs = simulationDefinition.raceClockMs;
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
    // The scripts can end a race that the car drives right.
    if (!validation.firstExactDeviation.has_value()) {
        return simulationDefinition.raceClips.scripts != nullptr &&
               validation.outcome != ReplayValidationOutcome::Valid;
    }
    return simulationDefinition.raceClips.Active() ||
           !simulationDefinition.blockPeriodsMs.empty() ||
           validation.firstExactDeviation->comparisonOrdinal <
                   AirControlMs(simulationDefinition) / SampleMs +
                           ClockSamples;
}
