// Twin GPU engine: the search session's engine (tw_gpu_session.cu). FV-free; no CUDA headers.
//
#ifndef TW_GPU_SESSION_H
#define TW_GPU_SESSION_H

#include <vector>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include <forevervalidator/experimental/velocity_hold.h>
#include <forevervalidator/experimental/temporal_history.h>

#include "tw_state.h"

namespace forevervalidator::simulation::stunts { struct CandidateSidecar; }
namespace tw::stunts { struct TickInputs; }

namespace tw::model {
struct CarForceConsts;
struct TwinRaceClips;
struct WaterZone;
}  // namespace tw::model
namespace tw::race {
struct TwRaceMap;
}
namespace tw::world {
struct WorldPackView;
}
namespace tw::collide {
struct CarShapes;
}

namespace tw::gpu {

struct HostWorld;
struct HostScripts;   // tw_gpu.h
struct ScriptsG;

struct ScriptInput {   // what a map's scripts hear of a key: ReplayScriptInput
    std::uint32_t kind = 0u;
    std::int32_t value = 0;
};
// A launch on a map with scripts, on the device.
struct ScriptRun {
    const ScriptsG *map = nullptr;                 // null: no scripts
    unsigned char *lanes = nullptr;                // laneBytes for each lane
    std::size_t laneBytes = 0u;
    const std::uint32_t *inputsAt = nullptr;       // beside the controls: the first of the tick's inputs * 16 + their count
    const ScriptInput *inputs = nullptr;
    void *mine = nullptr;                          // on the device: the thread's own kScriptLaneRoom bytes (tw_gpu_scripts.cuh), if it has any
};

// Stunts maps whose jobs were made on the device (DeviceGeneration::Stunts): what of the ticks' inputs every job shares, and each
// slot's changes of a key, from which its jobs' tw::stunts::TickInputs come tick by tick.
struct StuntChange {
    std::uint32_t at;       // the tick * 8 + the place in TickInputs::inputLastChangeTimeMs; ~0: the slot's last
    std::uint32_t timeMs;
};
struct StuntPlace {
    std::uint32_t lastMs[6];
    std::uint32_t next;     // the first change its job has not come to
};
struct StuntRun {
    const ::tw::stunts::TickInputs *ticks = nullptr;   // tickCount
    const StuntChange *changes = nullptr;              // a slot's from slot * stride; null: the jobs' inputs are stuntControls
    StuntPlace *places = nullptr;                      // set by SubmitJobs: one per job
    std::uint32_t tickCount = 0u, stride = 0u;
    std::uint32_t startMs[6] = {};
};

// The twin search session (src/twin/fv/twin_search_executor.cpp) on the device: a batch's candidates one per thread,
// each from its start state (the branch or a baseline snapshot) over its controls from its first changed tick, the
// session's per-tick judge after every tick (TickJudge::OnTick: FV's CUDA EvaluateState and the finish refinement)
// with its early stop. The judge's arithmetic is the host's (IEEE double, no FMA) except Pose's acos (device acos is
// not the host's libm): the device keeps the ticks whose Pose score is within a margin of its best, and the host
// re-judges those (exact). FV-free: the evaluator kind is CudaSearchEvaluatorKind's value.
enum class JudgeKind : std::uint32_t { Velocity = 0u, Point = 1u, Pose = 2u, VolumeEntry = 3u, StuntPoints = 4u, FinishTime = 5u };
struct ScoringReading {
    std::uint32_t source = UINT32_MAX;
    double x = 0.0, y = 0.0, z = 0.0;
    bool vector = false;
};

// What the targets' judge reads of a tick's state beyond the body's position, speeds and rotation, the previous tick's
// position and speed, the inputs and whether the race is over (tw_gpu_judge.cuh ReadState).
enum JudgeReads : std::uint32_t {
    kReadsAxes = 1u,       // the rotation as axes, the speed along them
    kReadsBefore = 2u,     // the previous tick's rotation, axes and angular speed
    kReadsWheels = 4u,     // each wheel's contact
    kReadsShapes = 8u,     // where the wheels' shapes are, the car and its size, the blocks' clock
    kReadsCar = 16u,       // engine, turbo, burnout, free wheeling, lateral contact
    kReadsRace = 32u,      // checkpoints and laps
    kReadsAll = ~0u,
};
struct JudgeConfig {                 // per batch
    std::uint32_t kind = 0u;         // JudgeKind
    std::uint32_t optionFlags = 0u;
    double values[16] = {};   // CudaSearchEvaluatorConfiguration::values
    std::int64_t branchTimeMs = 0, tickDurationMs = 10, evaluationStartTimeMs = 0, prestartDurationMs = 0;
    std::int64_t evaluationEndTimeMs = 0;   // (past it, only the conditions' windowed rules)
    std::uint32_t maximize = 0u;
    std::uint32_t incumbentPrecise = 0u;    // the batch's incumbent (FinishTime pruning)
    double incumbentTimeMs = 0.0;
    std::uint64_t incumbentUpperNs = ~0ull;
    std::uint32_t incumbentValid = 0u;      // its score (earliest time targets, Distance: a candidate that cannot be as good is
    double incumbentScore = 0.0;            // not followed further, tw_gpu_judge.cuh TooLate)
    const void *distanceFast = nullptr;     // set by Submit: Distance's bounds (tw_gpu_distance.cuh), null without
    // The targets tw_gpu_judge.cuh evaluates with FV's own code (kind then = FV's CudaSearchEvaluatorKind, any of them):
    // set `targets` and the engine judges every tick there with FV's evaluator configuration and condition program
    // (SetTargets' device copies), the search loop's clock, the race's constants and, scripted, the jobs' objectives
    // (Scripted).
    std::uint32_t targets = 0u;
    std::uint32_t reads = kReadsAll;   // JudgeReads
    std::uint32_t conditionCount = 0u;
    std::uint32_t requiredCheckpoints = 0u, requiredLaps = 0u, playMode = 0u;
    double clock[3] = {};   // last improvement, last restart, now (s)
    const void *evaluator = nullptr;   // set by Submit
    const void *condition = nullptr;   // set by Submit
    double *scripted = nullptr;        // set by Submit
    const double *scriptedSeeds = nullptr;   // set by SubmitJobs: the objectives after each tick of the shared prefix, which a job
                                       // that starts at tick k > 0 goes on from (k - 1's); null: each job was given its own
    const ::tw::model::TwinRaceClips *clips = nullptr;   // set by Submit: the map's on the device, null without
    ScriptRun scripts;                 // set by Submit
    // Native Stunts: seed and metadata for this submission, one mutable
    // sidecar per job (not per physical lane).
    const ::forevervalidator::simulation::stunts::CandidateSidecar *stuntSeed = nullptr;
    ::forevervalidator::simulation::stunts::CandidateSidecar *stuntJobs = nullptr;
    const ::tw::stunts::TickInputs *stuntControls = nullptr;
    StuntRun stunts;
    // Programs that read the latest ticks: every job's experimental::TemporalHistory in temporalWords words, and the
    // baseline's after each tick of the shared prefix, which a job that starts at tick k > 0 goes on from (k - 1's), or
    // (temporalOwnSeeds) one per job.
    std::uint64_t *temporalJobs = nullptr;         // set by Submit
    const std::uint64_t *temporalSeeds = nullptr;  // set by Submit
    std::uint32_t temporalWords = 0u;              // set by Submit
    bool temporalOwnSeeds = false;                 // set by Submit
    // Capture-only probe of a known winner, never part of ordinary judging.
    std::uint32_t scoringTick = UINT32_MAX;
    std::uint32_t scoringCount = 0u;
    const std::uint32_t *scoringFields = nullptr;
    ScoringReading *scoringReadings = nullptr;
};
// The tick before the judged one: its body and race counters (the targets' previous position, velocity, body.temporary
// and CheckpointProgressBefore).
struct PreviousTick {
    float position[3], velocity[3], angular[3], quat[4];
    std::uint32_t counters[4];   // lap checkpoints, checkpoint events, laps, finishes
    double values[32];   // the values the programs read as the previous tick's (CudaSearchMaximumPreviousValues)
};
constexpr std::size_t kScriptedDoubles = 32u;   // a job's objective scores then metric values (16 each)
// A candidate's judge without its identity (TickJudge: best sample, reported, evaluation index) and the previous
// tick's position.
struct JudgeState {
    double score = 0.0, timeMs = 0.0, detail0 = 0.0, detail1 = 0.0;
    std::uint32_t evaluationTick = 0u, evaluationIndex = 0u;
    std::uint8_t valid = 0u, preciseFinish = 0u, reported = 0u, targetDone = 0u;
    float previous[3] = {};
    std::uint32_t windowsMet = 0u;   // the conditions' `once` rules met
    ::forevervalidator::experimental::VelocityHold velocityHold;
};
enum JudgeVerdict : std::uint8_t { kJudgeContinue = 0u, kJudgeDone = 1u, kJudgeInvalid = 2u, kJudgeUnsupported = 3u };
struct SearchJob {
    std::uint32_t start = 0u;      // index into the engine's start states
    std::uint32_t controls = 0u;   // first control in the batch's control array
    std::uint32_t ticks = 0u;      // at most this many ticks
    std::uint32_t firstTick = 0u;  // the job's first tick in the session's timeline (TickJudge's t)
    std::uint32_t before = 0u;     // the control of the tick before firstTick
    std::uint64_t iteration = 0u;  // 0 for the baseline, candidate ID + 1 otherwise (ProgramIteration)
    JudgeState judge;              // after the shared prefix
};
constexpr int kPoseNear = 6;
struct PoseNear {                  // a tick whose device Pose score is near the device best: the host re-judges it
    std::uint32_t t, evaluationIndex;
    float pos[3], quat[4];
};
struct SearchResult {
    JudgeState judge;
    std::uint32_t ticks = 0u;      // ticks simulated
    std::uint8_t verdict = 0u;     // JudgeVerdict of the last tick
    std::uint8_t lost = 0u;        // raw contacts lost (device buffer): rerun on the CPU
    std::uint8_t poseCount = 0u;
    std::uint8_t poseOverflow = 0u;   // more near-best Pose ticks than kPoseNear: rerun on the CPU
    PoseNear pose[kPoseNear];
};
struct SearchStats {
    double kernelMs = 0.0, wallMs = 0.0;   // the lanes' launches; Submit to Collect's return
    double longestLaunchMs = 0.0;          // the longest of them
    std::uint32_t launches = 0u;           // those that ran jobs
    bool open = false;                     // Wait: jobs are left (Continue)
    bool cancelled = false;                // Collect: given up between two groups of launches
    std::uint64_t ticks = 0u, substeps = 0u;
    unsigned long long clk[8] = {};   // FOREVERVALIDATOR_TWIN_GPU_CLOCKS: SM cycles summed over threads: forces +
                                      // integration, collision, response, tick start, finish snapshots, substeps, the
                                      // judge, the whole thread
};
// One session's device engine: its world's packs, its start states; jobs run in batches.
// SetTargets: a table that the evaluator configuration has a pointer to, at `field` bytes into it.
struct TargetTable {
    std::size_t field;
    const void *data;
    std::size_t bytes;
};

class SearchEngine {
public:
    SearchEngine();
    ~SearchEngine();
    SearchEngine(const SearchEngine &) = delete;
    SearchEngine &operator=(const SearchEngine &) = delete;
    // world: BuildHostWorld's result for view and shapes, made earlier (null: built here); clips: null on a map without
    // clips that change the car
    bool Init(const model::CarForceConsts &car, const model::WaterZone *water, const race::TwRaceMap &race,
              const world::WorldPackView &view, const collide::CarShapes &shapes, const model::TwinState *starts,
              std::size_t startCount, std::string *error, const HostWorld *world = nullptr,
              const model::TwinRaceClips *clips = nullptr, const HostScripts *scripts = nullptr);
    // Other start states (a promoted baseline's branch and snapshots) for the later submissions; the sets in flight keep
    // the ones they were submitted with if those are the last ones (two at a time: none in flight reads older ones).
    bool SetStarts(const model::TwinState *starts, std::size_t startCount, std::string *error);
    // On a map with scripts every job starts where these do (SearchJob::start 0): with SetStarts.
    bool SetScriptStart(const HostScripts &scripts, std::string *error);
    // ... and hears `inputs`, which `at` finds beside each of the next Submit's controls (ScriptRun::inputsAt).
    bool SetScriptInputs(int set, const std::vector<std::uint32_t> &at, const std::vector<ScriptInput> &inputs, std::string *error);
    // Asynchronous job sets (Sets() in flight, each on its own stream, so a set's kernel overlaps the host's work on
    // the next and the previous set's tail): fill Jobs(set, n) and Controls(set, count) (pinned host memory, valid
    // until the set's next Jobs/Controls call), Submit, later Collect (waits; the results stay valid until the set's
    // next Submit).
    static constexpr int kMaxSets = 8;
    int Sets() const;
    // The sets in use (2..kMaxSets; 2 by default): Reserve and ReserveJobs size those. Before the first Reserve.
    bool SetSets(int sets, std::string *error);
    // Every set's buffers for up to `jobs` jobs and `controls` control words. Allocation synchronizes the device: call it
    // before the batch's first Submit, so no later Submit waits for a running set.
    bool Reserve(std::size_t jobs, std::size_t controls, std::string *error);
    SearchJob *Jobs(int set, std::size_t n, std::string *error);
    std::uint32_t *Controls(int set, std::size_t count, std::string *error);
    // after >= 0: the kernel starts once set `after`'s kernel has ended (a batch run ahead does not share the device
    // with the batch before it, only follows it without a gap)
    bool Submit(int set, const JudgeConfig &config, std::size_t n, std::size_t controlCount, std::string *error, int after = -1);
    // cancel: asked before the batch gets more launches; once it says so: SearchStats::cancelled, null without an error, and
    // the batch's results are lost.
    const SearchResult *Collect(int set, SearchStats *stats, std::string *error, const std::function<bool()> *cancel = nullptr);
    // Every set's launches queued so far are over (a quarter of a second a set at most), whatever is left of their batches:
    // the sets are free for others.
    bool Rest(std::string *error);
    // JudgeConfig::targets: FV's evaluator configuration (its bytes, pointing at the host's tables; the device's copy at
    // copies of `triggers` and, the pointer at `tablesField`, of `tables`, those around walls) and condition program, for
    // every later Submit.
    std::size_t TargetBytes() const;   // sizeof the evaluator configuration the device reads
    bool SetTargets(const void *evaluator, std::size_t evaluatorBytes, const std::vector<TargetTable> &triggers,
                    std::size_t tablesField, const unsigned char *tables, std::size_t tableBytes, const void *condition, std::size_t conditionBytes, std::string *error);
    bool SetStuntSeed(const ::forevervalidator::simulation::stunts::CandidateSidecar &seed,
                      std::string *error);
    std::size_t MaximumStuntJobs(std::size_t ticksPerJob) const;
    ::tw::stunts::TickInputs *StuntControls(int set, std::size_t count, std::string *error);
    // After draining the batch, replay one winning GPU job to its scored
    // tick and read its native condition fields, without rejudging it.
    bool CaptureScoringReadings(const JudgeConfig &config, const SearchJob &job,
                                const std::uint32_t *controls, std::size_t controlCount,
                                const std::vector<std::uint32_t> &fields,
                                std::vector<ScoringReading> *readings, std::string *error);
    // Update an existing condition table after completing all jobs.
    bool UpdateConditionConstants(const void *condition, std::size_t bytes, std::string *error);
    // The device copy of the tables: read (the bits queries marked missed) and written back (corners filled on the host).
    bool ReadTables(unsigned char *host, std::size_t offset, std::size_t bytes, std::string *error);
    bool WriteTables(const unsigned char *host, std::size_t offset, std::size_t bytes, std::string *error);
    // Scripted targets: the jobs' objectives (kScriptedDoubles each) before the set's next Submit, after its Collect.
    double *Scripted(int set, std::size_t n, std::string *error);
    // ... and for jobs built on the device (once, before ReserveJobs: SetScripted): the host memory of the next SubmitJobs'
    // objectives after each of the shared prefix's `rows` ticks, and where that batch's jobs leave theirs.
    void SetScripted();
    double *ScriptedSeeds(int set, std::size_t rows, std::string *error, std::size_t more = 0u);   // (more: room for so many behind them, each)
    const double *DeviceScripted(int set) const;
    // Targets with more lines than kScriptedDoubles holds have the rest at the end of the jobs' histories (scripted_lines.h):
    // where a batch's jobs leave theirs on the device, and (KeepHistories) every Submit's on the host after Collect.
    const std::uint64_t *DeviceHistories(int set) const;
    void KeepHistories();
    const std::uint64_t *Histories(int set) const;
    // Programs that read the latest ticks (once, before Reserve): the words of a job's history.
    void SetTemporal(std::uint32_t words);
    // The host memory of the next Submit's seeds: `rows` histories (JudgeConfig::temporalSeeds), one per tick of the
    // shared prefix or (`own`) per job. Every Submit of such a search needs them (`rows` 0: no shared prefix).
    std::uint64_t *TemporalSeeds(int set, std::size_t rows, bool own, std::string *error);
    std::size_t WorldBytes() const;

    // Jobs built on the device (the search's generation on the device, twin_search_device.cu): the caller's kernels write
    // the jobs, their controls and their count on the set's stream (Stream), then SubmitJobs runs them; the results stay
    // on the device (DeviceResults) until Wait. ReserveJobs: every set's lanes and results for up to `jobs` jobs (as
    // Reserve, before the batch's first launch).
    bool ReserveJobs(std::size_t jobs, std::string *error);
    void *Stream(int set) const;
    // The stream for the work after a set's lanes (its outcomes' kernel, the copies to the host): with
    // FOREVERVALIDATOR_TWIN_SEARCH_GPU_POST=1 (measurement) a stream of the greatest priority that waits for the set's lane
    // kernel, so that work does not queue behind the blocks of batches run ahead; else Stream(set). Wait waits for both.
    void *PostStream(int set) const;
    // After the work queued on PostStream(set) for the set's batch (its outcomes): a later SubmitJobs(..., after = set) waits for
    // it instead of the set's lane kernel's end.
    void MarkPost(int set);
    std::size_t SetBytes() const;   // one set's lane rows and results (after ReserveJobs)
    // How many jobs a set may have at once on a Stunts map (their points take 4 KB each), with this many sets.
    std::size_t MaximumStuntSlots(int sets) const;
    // heard: on a map with scripts, inputsAt (beside the controls) and inputs, on the device. stunts: on a Stunts map.
    bool SubmitJobs(int set, const JudgeConfig &config, const SearchJob *jobs, const std::uint32_t *controls, const std::uint32_t *count,
                    std::size_t maxJobs, std::string *error, int after = -1, const ScriptRun &heard = {}, const StuntRun &stunts = {});
    const SearchResult *DeviceResults(int set) const;
    bool Wait(int set, SearchStats *stats, std::string *error);   // the set's stream done; its lanes' stats
    // A launch of the lanes ends after about 200 ms (AMD on Windows: 100), whatever the jobs' ticks: a batch takes as many
    // as it needs, one after the other. SubmitJobs queues as many as the last batches took, and no more than a quarter of a second of
    // them (the caller may give the batch up in between). After Wait with SearchStats::open, more were needed: Continue
    // queues more, the work after the lanes is queued again (PostStream, MarkPost), and Wait again. That work must do
    // nothing while *LanesOpen(set) (device memory) is not 0. (Collect does all of it itself.) Until then the batch reads
    // its start states, targets and condition constants: one SetStarts and one SetTargets may come before that (each has two
    // buffers), UpdateConditionConstants and targets with tables only after it.
    bool Continue(int set, std::string *error);
    const unsigned long long *LanesOpen(int set) const;
    bool Ready(int set) const;                                     // the set's work is done (Wait would not wait)
    bool LanesDone(int set) const;                                 // the set's lane kernel has ended

    struct Dev;

private:
    std::unique_ptr<Dev> dev_;
};

}  // namespace tw::gpu

#endif
