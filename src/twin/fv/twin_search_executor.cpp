// Twin search executor (M13, docs/twin/m13-search.md).
//
// Implements FV's GPU search contract on CPU threads, behind
// PhysicsSandboxCudaSearchSession (validation_api.cpp):
//   - candidates: FV's CUDA mutation code on the host (twin_search_candidates);
//   - per tick: the CUDA kernel's control state machine (DeviceControlState
//     over the candidate's events, baseline control ticks), the step, then
//     FV's CUDA EvaluateState (extracted) on the stepped state;
//   - FinishTime: the precise finish estimate replaces the tick-level score,
//     with the CUDA refinement's incumbent pruning;
//   - winner: StrictlyBetter / BetterSample from cuda_search_winner_selection
//     in logical order (incumbent 0, then slots, then ticks), as the GPU's
//     candidate-best reduction and FinalizeSearchBatchKernel;
//   - every new best re-simulated from tick 0 on FV reference (exact), which
//     also provides the winner's captured state.
// The step is the twin (tw::step via TwinBatchRunner) or, with
// debugDelegateToOptimizedCpu, FV optimized_cpu through the same loop.
//
// Twin path, branchAtFirstChange (the default): the baseline is simulated once
// at creation without stopping, keeping its state and events after every tick.
// A candidate's ticks before its first changed control are the baseline's, so
// the judge reads them from those snapshots, and the twin starts from the
// snapshot before the first changed tick. The results are the same bits as
// running every candidate from the branch (the step depends only on the state
// and the control; the collision cache never changes results).
//
// Twin path, batches (docs/twin/search-throughput.md): a batch runs in phases on a persistent pool
// (the session's threads): (A) every slot is generated, its controls built and its shared prefix
// judged; (B) the slots that need physics are deduplicated (same first changed tick and same
// controls from there: the same trajectory) and ordered longest first; (C) each worker's 16-lane
// batch runner (the world's ISA variant, tw_isa.h runBatch) simulates them, the judge running
// after every tick of every lane; (D) each duplicate's own judge replays its original's per-tick
// views. Every slot's result is the one the serial path gives (the runner is bit-identical to
// the single step, the judge sees the same values), so batches do not change. Measurement
// switches: FOREVERVALIDATOR_TWIN_SEARCH_LANES=16 (default) | 8 | 1 (1: the serial path, one
// candidate at a time), FOREVERVALIDATOR_TWIN_SEARCH_DEDUPE=0, FOREVERVALIDATOR_TWIN_SEARCH_ORDER=slot
// (slot order instead of longest first). The recorder and FOREVERVALIDATOR_TWIN_SEARCH_CHECK use
// the serial path.
//
// Recorder (opt-in, off unless FOREVERVALIDATOR_TWIN_SEARCH_RECORD is set):
// FOREVERVALIDATOR_TWIN_SEARCH_RECORD=PATH[,n=16][,ticks=200] writes the
// first n candidates the twin runner simulates on worker 0 (the baseline's
// snapshot pass first), each up to `ticks` ticks or until the judge stops it.
// Only the first twin search session of the process records.
// File (little endian): "TWSRCH01", u32 version = 1, u32 candidates,
// u32 bytes per state (448); u16 length + the replay name; u32 the branch
// state's tick time (ms); then per candidate: u64 id, the start TwinState
// (model layout), u32 ticks, and per tick: u32 TwinControl, u32 respawn
// count (exact), the TwinState after the tick.
//
// Compiled into forevervalidator_core when -DFOREVERVALIDATOR_BUILD_TWIN=ON.
#include "simulation/backends/twin/twin_backend.h"
#include <forevervalidator/experimental/pose_secondary.h>
#include <forevervalidator/experimental/gate_entry.h>
#include <forevervalidator/experimental/velocity_hold.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <optional>
#include <unordered_set>
#include <unordered_map>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <new>
#include <string>
#include <stdexcept>
#include <thread>
#include <type_traits>
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

#include <forevervalidator/experimental/around_walls_fill.h>
#include <forevervalidator/experimental/around_walls_table.h>
#include <forevervalidator/experimental/twin.h>

#include "simulation/backends/cuda/cuda_search_branch_state.cuh"
#include "simulation/backends/cuda/cuda_search_winner_selection.cuh"
#include "simulation/backends/ordered_search_admission.h"
#include "simulation/backends/cuda/cuda_state_layout.h"
#include "engine/core/binary32_math.h"
#include "simulation/runtime/replay_deterministic_execution.h"
#include "simulation/runtime/replay_stunt_sidecar.h"
#include "twin/common/twin_stunt_tick.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "import.h"
#include "twin_api_internal.h"
#include "twin_search_candidates.h"
#include "simulation/backends/cuda/cuda_timeline_executor.h"
#include "twin_script_physics.h"
#include "twin_world_build.h"
#if FOREVERVALIDATOR_TWIN_GPU
#include "tw_gpu.h"
#include "tw_gpu_session.h"
#include "tw_race.h"
#include "tw_gpu_world.h"
#include "twin_search_device.h"
#include "twin_world_packs.h"
#endif

namespace forevervalidator::simulation {

namespace {

using cuda_search_detail::ApplyControlEvent;
using cuda_search_detail::BetterSample;
using cuda_search_detail::ControlsFromState;
using cuda_search_detail::DeviceControlState;
// A sample with a Custom target's lines beyond its own (scripted_lines.h).
struct DeviceSample : cuda_search_detail::DeviceSample {
    std::vector<std::uint64_t> more;
    DeviceSample() = default;
    DeviceSample(const cuda_search_detail::DeviceSample &sample) : cuda_search_detail::DeviceSample(sample) {}
};
bool SameMoreLines(const DeviceSample &a, const DeviceSample &b) {
    if (a.more.size() != b.more.size()) return false;
    for (std::size_t i = 0u; i < a.more.size(); ++i) {   // (the row's last word is no result)
        if (i % scripted_lines::RowWords != 2u && a.more[i] != b.more[i]) return false;
    }
    return true;
}
using cuda_search_detail::InvalidCandidateSlot;
using cuda_search_detail::StrictlyBetter;
bool StrictlyDominates(const DeviceSample &candidate, const DeviceSample &incumbent) {
    return cuda_search_detail::StrictlyDominates(candidate, incumbent, candidate.more.data(), incumbent.more.data());
}
using cuda_search_detail::StuntsFromState;
using Clock = std::chrono::steady_clock;

double Ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Stage accounting inside the tick loop uses the time-stamp counter (a few
// ns per read, against ~20 ns for steady_clock), converted with a rate
// measured at session creation.
std::uint64_t Tsc() {
#if defined(__x86_64__) || defined(__i386__)
    return __rdtsc();
#else
    return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
#endif
}


// FOREVERVALIDATOR_TWIN_WORLD_CACHE=0: every twin session compiles its world again (to compare).
bool KeepsTwinWorlds() {
    static const bool keeps = [] {
        const char *value = std::getenv("FOREVERVALIDATOR_TWIN_WORLD_CACHE");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return keeps;
}

#if FOREVERVALIDATOR_TWIN_GPU
// The GPU's flat world (tw::gpu::BuildHostWorld) for a twin world, built once while that world lives: a search
// starts its session again for every promoted best, on the same (kept) twin world.
std::shared_ptr<const tw::gpu::HostWorld> GpuHostWorld(const std::shared_ptr<const experimental::twin::TwinWorld> &world,
                                                       const tw::fv::TwinWorldPacks &packs, std::string *error) {
    static std::mutex mutex;
    static std::weak_ptr<const experimental::twin::TwinWorld> owner;
    static std::shared_ptr<const tw::gpu::HostWorld> kept;
    std::lock_guard<std::mutex> lock(mutex);
    if (kept && owner.lock() == world && KeepsTwinWorlds()) return kept;
    auto built = std::make_shared<tw::gpu::HostWorld>();
    if (!tw::gpu::BuildHostWorld(packs.view, packs.shapes, built.get(), error)) return nullptr;
    owner = world;
    kept = built;
    return built;
}
#endif

double TscPerMillisecond() {
    const auto c0 = Clock::now();
    const std::uint64_t t0 = Tsc();
    while (Ms(c0, Clock::now()) < 5.0) {
    }
    const std::uint64_t t1 = Tsc();
    return static_cast<double>(t1 - t0) / Ms(c0, Clock::now());
}

enum class SlotStatus : std::uint8_t { Success, Cancelled, CapacityExceeded, Unsupported };

// What one candidate produced.
struct SlotResult {
    SlotStatus status = SlotStatus::Success;
    bool active = false;
    std::uint32_t mutationCount = 0u;
    std::vector<CudaSearchInputEvent> events;
    DeviceSample best{};
    std::optional<std::uint32_t> gpuScoringStart;
};

struct StageTimes {  // time-stamp counter ticks
    std::uint64_t generation = 0u, physics = 0u, evaluation = 0u;
    std::uint64_t ticks = 0u;
};

// Persistent worker threads of one session: threads - 1 helpers plus the calling thread, kept
// across batches (no thread creation per batch). Each task runs in an FV deterministic scope.
class WorkerPool {
public:
    explicit WorkerPool(std::uint32_t threads) {
        try {
            for (std::uint32_t t = 1u; t < threads; ++t) threads_.emplace_back([this, t] { Loop(t); });
        } catch (...) {   // a thread the system did not start: the others end before the vector goes
            Stop();
            throw;
        }
    }
    ~WorkerPool() { Stop(); }
    WorkerPool(const WorkerPool &) = delete;
    WorkerPool &operator=(const WorkerPool &) = delete;

    // fn(worker) on every worker (0 = the calling thread); returns when all have returned.
    // A task that threw: the first exception is thrown again here (with its message).
    bool Run(const std::function<void(std::uint32_t)> &fn) {
        if (threads_.empty()) {
            fn(0u);
            return true;
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            task_ = &fn;
            pending_ = static_cast<std::uint32_t>(threads_.size());
            failed_ = false;
            error_ = nullptr;
            ++generation_;
        }
        wake_.notify_all();
        std::exception_ptr error;
        try {
            fn(0u);
        } catch (...) {
            error = std::current_exception();
        }
        std::unique_lock<std::mutex> lock(m_);
        done_.wait(lock, [&] { return pending_ == 0u; });
        task_ = nullptr;
        if (!error) error = error_;
        error_ = nullptr;
        if (error) std::rethrow_exception(error);
        return !failed_;
    }

private:
    void Stop() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto &thread : threads_) thread.join();
    }
    void Loop(std::uint32_t t) {
        std::uint64_t seen = 0u;
        for (;;) {
            const std::function<void(std::uint32_t)> *task = nullptr;
            {
                std::unique_lock<std::mutex> lock(m_);
                wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                task = task_;
            }
            std::exception_ptr error;
            try {
                tmnf::simulation::DeterministicExecutionScope scope;
                (*task)(t);
            } catch (...) {
                error = std::current_exception();
            }
            std::lock_guard<std::mutex> lock(m_);
            if (error) {
                failed_ = true;
                if (!error_) error_ = error;
            }
            if (--pending_ == 0u) done_.notify_one();
        }
    }
    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable wake_, done_;
    const std::function<void(std::uint32_t)> *task_ = nullptr;
    std::uint64_t generation_ = 0u;
    std::uint32_t pending_ = 0u;
    bool failed_ = false;
    std::exception_ptr error_;   // a helper's first exception this run
    bool stop_ = false;
};

// The fields of the CUDA state that EvaluateSearchState reads, refreshed
// from the stepped engine state each tick.
struct EvaluationView {
    std::unique_ptr<CudaCandidatePhysicsState> state = std::make_unique<CudaCandidatePhysicsState>();
    // the wheels' rest poses on the body (CudaSearchEvaluatorConfiguration's): the twin places them from its
    // suspension
    const float (*wheelRestPoses)[12] = nullptr;
    const CudaSearchOtherCar *otherCars = nullptr;   // CudaSearchEvaluatorConfiguration::otherCars
    const tw::model::TwinRaceClips *clips = nullptr;   // of a map with clips or blocks that move
    bool moreSlots = false;                            // race::TwRaceMap::moreSlots
    std::optional<FinishTimeEstimate> finish;  // absolute (incl. prestart)
    std::optional<std::uint32_t> stuntsScore;
};

// The engine a candidate runs on.
class CandidatePhysics {
public:
    virtual ~CandidatePhysics() = default;
    virtual bool Begin(std::string *diagnostic) = 0;           // back to the branch state
    virtual bool Step(const ReplayControlTick &tick) = 0;       // one 10 ms tick
    virtual void Read(EvaluationView *view) = 0;                // the stepped state
    // Everything the next ticks depend on, and back to it; null: this engine cannot.
    struct Place {
        virtual ~Place() = default;
    };
    virtual std::unique_ptr<Place> Save() const { return nullptr; }
    virtual void Resume(const Place &) {}
};

// FV optimized_cpu (the debug delegate) or reference (the verifier).
class FvPhysics final : public CandidatePhysics {
public:
    bool Init(const TwinSearchExecutorSource &source, SimulationBackend backend,
              const std::shared_ptr<const ReplaySimulationInstanceClone> &branch, std::string *diagnostic) {
        session_ = source.session->ClonePrepared(backend);
        if (!session_ || !source.startSession || !source.startSession(*session_)) {
            if (diagnostic) *diagnostic = "twin search: FV session could not be started";
            return false;
        }
        branch_ = branch;
        return true;
    }
    bool Begin(std::string *diagnostic) override {
        if (!branch_) return true;  // the verifier replays from tick 0
        ReplaySimulationInstanceClone clone = *branch_;
        if (!session_->PrepareRuntimeCloneRestore(clone)) {
            if (diagnostic) *diagnostic = "twin search: FV branch state could not be restored";
            return false;
        }
        session_->RestoreRuntimeClone(std::move(clone));
        return true;
    }
    bool Step(const ReplayControlTick &tick) override {
        tick_[0] = tick;
        return session_->AdvanceIncremental(tick_, 0u, 1u).result == ReplaySimulationRunResult::Success;
    }
    void Read(EvaluationView *view) override {
        const std::optional<ReplaySimulationStateView> state = session_->CurrentState();
        if (!state) return;
        CHmsDyna::CHmsStateDyna &frame = view->state->body.current;
        frame.position = state->frame.position;
        frame.linearSpeed = state->frame.linearSpeed;
        frame.rotationQuat = state->frame.rotationQuaternion;
        view->state->race.progress = state->race;
        view->state->vehicle.controls.lowSpeedGateA = state->controls.lowSpeedGateA;
        view->state->vehicle.controls.lowSpeedGateB = state->controls.lowSpeedGateB;
        view->state->vehicle.controls.steeringControl = state->controls.steering;
        frame.rotation = state->frame.rotation;
        view->state->vehicle.wheels.count = 4u;
        for (std::size_t w = 0u; w < 4u; ++w) view->state->vehicle.wheels.values[w].currentPose = state->wheelShapes[w].pose;
        view->finish = state->finishTime;
        view->stuntsScore = state->stuntsScore;
    }
    ReplaySimulationSession &Session() { return *session_; }

private:
    std::unique_ptr<ReplaySimulationSession> session_;
    std::shared_ptr<const ReplaySimulationInstanceClone> branch_;
    std::vector<ReplayControlTick> tick_ = std::vector<ReplayControlTick>(1u);
};

// The twin (stub until TwinStep and the FV-to-twin state import exist).
class TwinPhysics final : public CandidatePhysics {
public:
    TwinPhysics(std::shared_ptr<const experimental::twin::TwinWorld> world, experimental::twin::TwinState start)
        : world_(std::move(world)), start_(start) {}
    bool Begin(std::string *) override {
        state_ = start_;
        return true;
    }
    bool Step(const ReplayControlTick &tick) override {
        experimental::twin::TwinEvents events;
        control_ = ToTwinControl(tick);
        return experimental::twin::TwinStep(*world_, state_, control_, &events) ==
               experimental::twin::TwinStatus::Ok;
    }
    void Read(EvaluationView *view) override {
        ReadState(state_, nullptr, view);
        ReadControl(control_, view);
    }
    // The tick's inputs as the car took them: the control word's, not twin state.
    static void ReadControl(std::uint32_t control, EvaluationView *view) {
        const tw::race::TwTickInputs inputs = tw::race::TwCtlPhysicsInputs(control);
        view->state->vehicle.controls.lowSpeedGateA = inputs.gas;
        view->state->vehicle.controls.lowSpeedGateB = inputs.brake;
        view->state->vehicle.controls.steeringControl = inputs.steer;
    }
    static void ReadState(const experimental::twin::TwinState &state, const experimental::twin::TwinEvents *events,
                          EvaluationView *view) {
        view->stuntsScore.reset();
        // Direct field reads (offsets from the generated state layout); the
        // golden-name lookup of TwinReadField costs ~300 ns per tick here.
        using Fields = tw::model::detail::TwinStateFields;
        auto read = [&](std::size_t offset, void *out, std::size_t bytes) {
            std::memcpy(out, state.bytes + offset, bytes);
        };
        CHmsDyna::CHmsStateDyna &frame = view->state->body.current;
        float v[4];
        read(offsetof(Fields, pos), v, 12);
        frame.position = {v[0], v[1], v[2]};
        read(offsetof(Fields, vel), v, 12);
        frame.linearSpeed = {v[0], v[1], v[2]};
        read(offsetof(Fields, quat), v, 16);
        frame.rotationQuat.x = v[0];
        frame.rotationQuat.y = v[1];
        frame.rotationQuat.z = v[2];
        frame.rotationQuat.w = v[3];
        std::uint8_t completed = 0u;
        read(offsetof(Fields, raceCompleted), &completed, 1);
        view->state->race.progress.raceCompleted = completed != 0u;
        std::uint32_t tickMs = 0u;
        read(offsetof(Fields, tickMs), &tickMs, 4);
        view->state->race.progress.lastPrepareTimeMs = tickMs;  // the tick of a finish (EvaluateState's coarse time)
        view->finish.reset();
        if (events != nullptr && events->finished) {
            // FV's finish estimate is {lower, lower + 1}; the twin keeps the lower bound.
            FinishTimeEstimate finish;
            finish.lowerBoundNs = events->finishLowerNs;
            finish.upperBoundNs = events->finishLowerNs + 1u;
            finish.estimatedNs = finish.upperBoundNs;
            view->finish = finish;
        }
        ReadFull(experimental::twin::internal::ToModel(state), events != nullptr ? events->cpLastSlot : 0xFFFFFFFFu, view);
    }
    // The rest of what condition programs and the checkpoint, distance and scripted targets read: the
    // twin's fields under their FV names (tools/twin/twin_fv_state.cpp). The local velocity is the body
    // frame's (FV's goes through the corpus iso: the same for the cars the twin runs).
    static void ReadFull(const tw::model::TwinState &s, std::uint32_t cpLastSlot, EvaluationView *view) {
        CudaCandidatePhysicsState &state = *view->state;
        CHmsDyna::CHmsStateDyna &frame = state.body.current;
        frame.angularSpeed = {s.angVel[0], s.angVel[1], s.angVel[2]};
        frame.rotation.Set(frame.rotationQuat);
        state.vehicle.frameHistory.physicsCurrent.localLinearSpeed = LocalSpeed(frame);
        CudaVehicleState &vehicle = state.vehicle;
        vehicle.controls.forcedLowSpeedFriction = s.freewheel != 0u;
        vehicle.contacts.lateralSlowDownContactActive = s.latContact != 0u;
        vehicle.wheels.count = 4u;
        const tw::model::TwinRaceClips *const clips = view->clips;
        const float scale = clips != nullptr && clips->scales != nullptr ? clips->scales[s.raceClips.setup] : 1.0f;
        state.raceClips.carScale = {scale, scale, scale};
        const std::uint32_t car = clips != nullptr && clips->models != nullptr ? clips->models[s.raceClips.setup] : 0u;
        state.raceClips.car = static_cast<std::uint16_t>(car);
        if (clips != nullptr && clips->blocks != nullptr) {
            state.raceClips.blockClockMs = tw::model::BlockClockOf(*clips->blocks, s.raceClips.blockTicks);
        }
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            auto &wheel = vehicle.wheels.values[i].realTime;
            wheel.contactPresent = s.contact[i] != 0u;
            wheel.slipping = s.slipping[i] != 0u;
            wheel.contactMaterial = static_cast<decltype(wheel.contactMaterial)>(s.surface[i]);
            // the collision shape: at rest, lowered by the damper's absorb (FV's wheel update)
            if (view->wheelRestPoses != nullptr) {
                const float *rest = car == 0u ? view->wheelRestPoses[i] : view->otherCars[car - 1u].wheelShapeRestPoses[i];
                GmIso4 &pose = vehicle.wheels.values[i].currentPose;
                pose.rotation.basisX = {rest[0], rest[1], rest[2]};
                pose.rotation.basisY = {rest[3], rest[4], rest[5]};
                pose.rotation.basisZ = {rest[6], rest[7], rest[8]};
                pose.translation = {rest[9] * scale, rest[10] * scale + -s.absorb[i], rest[11] * scale};
            }
        }
        vehicle.engine.useLowSpeedGateB = s.reverse != 0u;
        vehicle.engine.gearIndex = s.gear;
        vehicle.engine.engineInputMemory = s.rpm;
        vehicle.turbo.type = static_cast<decltype(vehicle.turbo.type)>(s.trbType);
        vehicle.turbo.type2Phase = static_cast<decltype(vehicle.turbo.type2Phase)>(s.trbPhase);
        vehicle.turbo.impulseScale = s.trbScale;
        vehicle.gearedDrive.burnoutPhase = static_cast<decltype(vehicle.gearedDrive.burnoutPhase)>(s.brnPhase);
        ReplayRaceProgress &race = state.race.progress;
        race.checkpointCount = s.cpCount;
        race.currentLapCheckpointCount = s.lapCpCount;
        race.totalCheckpointEventCount = s.cpEvents;
        race.completedLapCount = s.laps;
        race.finishCount = s.finishCount;
        race.lastAcceptedBlockId = cpLastSlot;   // a slot (twin_search::SearchCheckpointEventAccepted)
        state.race.checkpointSlotsPassed.words[0] = s.cpSlots[0];
        state.race.checkpointSlotsPassed.words[1] = s.cpSlots[1];
        for (std::uint32_t w = 0u; view->moreSlots && w < tw::race::kMoreSlotWords; ++w)
            state.race.checkpointSlotsPassed.words[2u + w] = tw::race::detail::MoreSlotWord(s, w);
    }
    static GmVec3 LocalSpeed(const CHmsDyna::CHmsStateDyna &frame) {
        const auto dot = [](const GmVec3 &a, const GmVec3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
        return {dot(frame.linearSpeed, frame.rotation.basisX), dot(frame.linearSpeed, frame.rotation.basisY),
                dot(frame.linearSpeed, frame.rotation.basisZ)};
    }
    // The same fields from the batch runner's per-tick view (tw_isa.h BatchTick): the same bits.
    static void ReadTick(const tw::isa::BatchTick &t, EvaluationView *view) {
        view->stuntsScore.reset();
        CHmsDyna::CHmsStateDyna &frame = view->state->body.current;
        frame.position = {t.pos[0], t.pos[1], t.pos[2]};
        frame.linearSpeed = {t.vel[0], t.vel[1], t.vel[2]};
        frame.rotationQuat.x = t.quat[0];
        frame.rotationQuat.y = t.quat[1];
        frame.rotationQuat.z = t.quat[2];
        frame.rotationQuat.w = t.quat[3];
        view->state->race.progress.raceCompleted = t.raceCompleted;
        view->state->race.progress.lastPrepareTimeMs = t.tickMs;
        view->finish.reset();
        if (t.finished) {
            FinishTimeEstimate finish;
            finish.lowerBoundNs = t.finishLowerNs;
            finish.upperBoundNs = t.finishLowerNs + 1u;
            finish.estimatedNs = finish.upperBoundNs;
            view->finish = finish;
        }
        if (t.state != nullptr) ReadFull(*t.state, t.cpLastSlot, view);   // BatchPolicy::fullState
    }
    static experimental::twin::TwinControl ToTwinControl(const ReplayControlTick &tick) {
        return ToTwinControl(tick.controls, tick.actions);
    }
    static experimental::twin::TwinControl ToTwinControl(const ReplayVehicleControlState &controls,
                                                         const ReplayRaceTransitionActions &actions) {
        std::uint32_t c = static_cast<std::uint32_t>(static_cast<std::int32_t>(controls.steering * 65536.0f)) & 0x3FFFFu;
        if (controls.lowSpeedGateA > 0.0f) c |= 1u << 18;
        if (controls.lowSpeedGateB > 0.0f) c |= 1u << 19;
        const std::uint32_t respawns = std::min<std::uint32_t>(actions.respawnAtCheckpointCount, 255u);
        c |= respawns << 20;
        if (actions.respawnAtCheckpointCount >= 255u) c |= 1u << 28;
        if (actions.resetAtRaceStart) c |= 1u << 29;
        if (actions.enableRaceSimulation) c |= 1u << 30;
        if (actions.establishRaceSpawn) c |= 1u << 31;
        return c;
    }

private:
    std::shared_ptr<const experimental::twin::TwinWorld> world_;
    experimental::twin::TwinState start_;
    experimental::twin::TwinState state_{};
    std::uint32_t control_ = 0u;   // the last tick's control word
};

static tw::stunts::TickInputs ToStuntInputs(const ReplayControlTick &tick,
        const ReplayStuntInputState &controls) {
    tw::stunts::TickInputs inputs;
    inputs.tickTimeMs = tick.timeMs;
    inputs.periodMs = tick.periodMs;
    inputs.raceStart = tick.actions.resetAtRaceStart;
    inputs.recordedFinish = tick.actions.finishRace;
    for (std::uint32_t i = 0u; i < 6u; ++i)
        inputs.inputLastChangeTimeMs[i] = controls.lastChangeTimeMs[i];
    return inputs;
}

struct CpuStuntMath {
    static float Divide(float a,float b) { return a/b; }
    static float Sqrt(float a) { return CIsqrt(a); }
    static float Atan2(float y,float x) { return CIatan2(y,x); }
};

// Stunts pairs native physics with the optional chronological judge. Use
// one independent native candidate per worker: the ordinary lane batch's
// physics-only snapshots and duplicate test don't preserve Stunts controls
// or score history. Ordinary Race candidates still use that fast batch.
class TwinStuntPhysics final : public CandidatePhysics {
public:
    TwinStuntPhysics(std::shared_ptr<const experimental::twin::TwinWorld> world,
            const tw::model::TwinState &start, const stunts::CandidateSidecar &seed, bool endsAtRecordedFinish)
        : world_(std::move(world)), start_(start), seed_(seed), endsAtRecordedFinish_(endsAtRecordedFinish),
          cache_(experimental::twin::internal::NewCollisionCache(world_->Internal())) {}
    bool Begin(std::string *) override {
        state_ = start_;
        score_ = seed_;
        events_ = {};
        recordedFinish_ = false;
        control_ = 0u;
        return true;
    }
    bool Step(const ReplayControlTick &tick) override {
        control_ = TwinPhysics::ToTwinControl(tick);
        const std::uint32_t requested = tick.actions.respawnAtCheckpointCount;
        events_ = {};
        const auto count = experimental::twin::internal::StepTicks(world_->Internal(), state_,
                &control_, 1u, tw::step::StopRule{false}, &events_, &requested, cache_.get());
        if (count != 1u || events_.status != tw::step::Status::Ok || state_.tickMs != tick.timeMs)
            return false;
        const auto inputs = ToStuntInputs(tick, tick.stuntsInput);
        recordedFinish_ = endsAtRecordedFinish_ && inputs.recordedFinish;
        const tw::stunts::TickContacts contacts{events_.wheelContacts, events_.bodyContacts,
                {events_.bodyNormalSum[0], events_.bodyNormalSum[1], events_.bodyNormalSum[2]}, events_.respawns};
        return stunts::Advance<CpuStuntMath>(score_,
                tw::stunts::MakeSample<CpuStuntMath>(state_, contacts, inputs), contacts.executedRespawns)
                == stunts::Status::Success;
    }
    void Read(EvaluationView *view) override {
        experimental::twin::TwinEvents tick{};
        tick.cpLastSlot = events_.cpLastSlot;
        tick.finished = events_.finished;
        tick.finishLowerNs = events_.finishLowerNs;
        TwinPhysics::ReadState(experimental::twin::internal::FromModel(state_), &tick, view);
        TwinPhysics::ReadControl(control_, view);
        if (recordedFinish_) view->state->race.progress.raceCompleted = true;
        view->stuntsScore = score_.score.stuntsScore;
    }
    std::unique_ptr<Place> Save() const override {
        auto place = std::make_unique<Kept>();
        place->state = state_;
        place->score = score_;
        return place;
    }
    void Resume(const Place &place) override {
        state_ = static_cast<const Kept &>(place).state;
        score_ = static_cast<const Kept &>(place).score;
        events_ = {};
        recordedFinish_ = false;
        control_ = 0u;
    }
private:
    struct Kept final : Place {
        tw::model::TwinState state{};
        stunts::CandidateSidecar score{};
    };
    std::shared_ptr<const experimental::twin::TwinWorld> world_;
    tw::model::TwinState start_;
    tw::model::TwinState state_{};
    stunts::CandidateSidecar seed_;
    stunts::CandidateSidecar score_{};
    tw::step::Events events_{};
    experimental::twin::internal::CollisionCachePtr cache_;
    std::uint32_t control_ = 0u;
    bool endsAtRecordedFinish_ = true;   // RecordedFinishEnds
    bool recordedFinish_ = false;
};

// A map with scripts: its car is more than a TwinState (tw::fv::ScriptPhysics), so its candidates run one by one too.
class TwinScriptPhysics final : public CandidatePhysics {
public:
    // stunts: where the stunt points start, null without them.
    TwinScriptPhysics(std::shared_ptr<const experimental::twin::TwinWorld> world, std::shared_ptr<const tw::fv::ScriptStart> start,
                      const stunts::CandidateSidecar *stunts, bool endsAtRecordedFinish)
        : world_(std::move(world)), start_(std::move(start)), physics_(*world_->Internal().packs),
          endsAtRecordedFinish_(endsAtRecordedFinish) {
        if (stunts != nullptr) seed_ = *stunts;
    }
    bool Begin(std::string *diagnostic) override {
        control_ = 0u;
        recordedFinish_ = false;
        if (seed_) score_ = *seed_;
        if (physics_.Begin(*start_)) return true;
        if (diagnostic) *diagnostic = "twin search: the state of the map's scripts could not be restored";
        return false;
    }
    bool Step(const ReplayControlTick &tick) override { return AfterPhysics(tick, physics_.Step(tick)); }
    // One tick of up to 16 cars side by side, the same as Step of each (null: none).
    static void StepTogether(const tw::isa::TickTable &table, void *lanes, TwinScriptPhysics *const *cars, const ReplayControlTick *const *ticks,
                             int count, bool *works) {
        tw::fv::ScriptPhysics *list[16];
        for (int l = 0; l < count; ++l) list[l] = cars[l] != nullptr ? &cars[l]->physics_ : nullptr;
        tw::fv::ScriptPhysics::StepTogether(table, lanes, list, ticks, count, works);
        for (int l = 0; l < count; ++l)
            if (cars[l] != nullptr) works[l] = cars[l]->AfterPhysics(*ticks[l], works[l]);
    }
    bool AfterPhysics(const ReplayControlTick &tick, bool worked) {
        control_ = TwinPhysics::ToTwinControl(tick);
        if (!worked || physics_.State().tickMs != tick.timeMs) return false;
        recordedFinish_ = endsAtRecordedFinish_ && seed_ && tick.actions.finishRace;
        if (!seed_) return true;
        const tw::step::Events &events = physics_.Events();
        const tw::stunts::TickContacts contacts{events.wheelContacts, events.bodyContacts,
                {events.bodyNormalSum[0], events.bodyNormalSum[1], events.bodyNormalSum[2]}, physics_.RespawnsBeforeStep()};
        const auto sample = tw::stunts::MakeSample<CpuStuntMath>(physics_.AfterStep(), contacts, ToStuntInputs(tick, tick.stuntsInput));
        if (stunts::Advance<CpuStuntMath>(score_, sample, contacts.executedRespawns) != stunts::Status::Success) return false;
        stunts::ApplyRespawnPenalty(score_.score, physics_.RespawnsAfterStep());
        return true;
    }
    void Read(EvaluationView *view) override {
        const tw::step::Events &events = physics_.Events();
        experimental::twin::TwinEvents tick{};
        tick.cpLastSlot = events.cpLastSlot;
        tick.finished = events.finished;
        tick.finishLowerNs = events.finishLowerNs;
        const tw::model::TwinState &s = physics_.State();
        TwinPhysics::ReadState(experimental::twin::internal::FromModel(s), &tick, view);
        TwinPhysics::ReadControl(control_, view);
        // what scripts have made of the car
        const CudaCandidatePhysicsState &car = physics_.Car();
        CudaCandidatePhysicsState &state = *view->state;
        state.raceClips.carScale = physics_.CarScale();
        state.raceClips.car = static_cast<std::uint16_t>(physics_.CarModel());
        state.body.current.rotation = car.body.current.rotation;
        state.vehicle.frameHistory.physicsCurrent.localLinearSpeed = TwinPhysics::LocalSpeed(state.body.current);
        for (std::uint32_t w = 0u; w < 4u; ++w) {
            GmIso4 &pose = state.vehicle.wheels.values[w].currentPose;
            pose = car.vehicle.wheels.values[w].restPose;
            pose.translation.y -= s.absorb[w];
        }
        state.race.progress.raceGivenUp = car.race.progress.raceGivenUp;
        if (recordedFinish_) state.race.progress.raceCompleted = true;
        if (seed_) view->stuntsScore = score_.score.stuntsScore;
    }
    std::unique_ptr<Place> Save() const override {
        auto place = std::make_unique<Kept>();
        place->car = physics_.Save();
        place->score = score_;
        return place;
    }
    void Resume(const Place &place) override {
        physics_.Resume(*static_cast<const Kept &>(place).car);
        score_ = static_cast<const Kept &>(place).score;
        control_ = 0u;
        recordedFinish_ = false;
    }

private:
    struct Kept final : Place {
        std::shared_ptr<const tw::fv::ScriptPhysics::Place> car;
        stunts::CandidateSidecar score{};
    };
    std::shared_ptr<const experimental::twin::TwinWorld> world_;
    std::shared_ptr<const tw::fv::ScriptStart> start_;
    tw::fv::ScriptPhysics physics_;
    std::optional<stunts::CandidateSidecar> seed_;
    stunts::CandidateSidecar score_{};
    std::uint32_t control_ = 0u;
    bool endsAtRecordedFinish_ = true;   // RecordedFinishEnds
    bool recordedFinish_ = false;
};

// FOREVERVALIDATOR_TWIN_SEARCH_RECORD (format at the top of this file).
class SearchRecorder {
public:
    static std::unique_ptr<SearchRecorder> FromEnvironment(const std::string &replayName, std::uint32_t branchTickMs,
                                                           std::string *diagnostic) {
        const char *value = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_RECORD");
        if (value == nullptr || *value == '\0') return nullptr;
        static std::atomic<bool> claimed{false};   // the first twin search session of the process records
        if (claimed.exchange(true)) return nullptr;
        auto r = std::unique_ptr<SearchRecorder>(new SearchRecorder());
        std::string spec(value);
        std::size_t comma = spec.find(',');
        r->path_ = spec.substr(0, comma);
        while (comma != std::string::npos) {
            const std::size_t next = spec.find(',', comma + 1u);
            const std::string item = spec.substr(comma + 1u, next == std::string::npos ? std::string::npos : next - comma - 1u);
            if (item.rfind("n=", 0) == 0) r->maxCandidates_ = static_cast<std::uint32_t>(std::strtoul(item.c_str() + 2, nullptr, 10));
            else if (item.rfind("ticks=", 0) == 0) r->maxTicks_ = static_cast<std::uint32_t>(std::strtoul(item.c_str() + 6, nullptr, 10));
            else if (!item.empty() && diagnostic) *diagnostic = "search recorder: unknown item '" + item + "' ignored";
            comma = next;
        }
        r->replay_ = replayName.substr(0, 0xFFFFu);
        r->branchTickMs_ = branchTickMs;
        return r;
    }
    ~SearchRecorder() { Write(); }

    bool Active() const { return !written_ && recorded_ < maxCandidates_; }
    void Begin(std::uint64_t id, const experimental::twin::TwinState &start) {
        open_ = Active();
        if (!open_) return;
        candidateAt_ = bytes_.size();
        Put(id);
        PutState(start);
        countAt_ = bytes_.size();
        Put(std::uint32_t{0u});
        ticks_ = 0u;
    }
    void Tick(experimental::twin::TwinControl control, std::uint32_t respawns, const experimental::twin::TwinState &after) {
        if (!open_ || ticks_ >= maxTicks_) return;
        Put(control);
        Put(respawns);
        PutState(after);
        ++ticks_;
        std::memcpy(bytes_.data() + countAt_, &ticks_, 4u);
    }
    void End() {
        if (!open_) return;
        open_ = false;
        if (++recorded_ >= maxCandidates_) Write();
    }

private:
    SearchRecorder() = default;
    template <typename T> void Put(T v) {
        const auto *p = reinterpret_cast<const std::uint8_t *>(&v);
        bytes_.insert(bytes_.end(), p, p + sizeof v);
    }
    void PutState(const experimental::twin::TwinState &s) {
        const tw::model::TwinState m = experimental::twin::internal::ToModel(s);
        const auto *p = reinterpret_cast<const std::uint8_t *>(&m);
        bytes_.insert(bytes_.end(), p, p + sizeof m);
    }
    void Write() {
        if (written_) return;
        written_ = true;
        if (open_) bytes_.resize(candidateAt_);   // drop an unfinished candidate
        open_ = false;
        if (recorded_ == 0u) return;
        std::FILE *f = std::fopen(path_.c_str(), "wb");
        if (f == nullptr) return;
        std::vector<std::uint8_t> head;
        std::swap(head, bytes_);
        Put(std::uint32_t{1u});
        Put(recorded_);
        Put(static_cast<std::uint32_t>(sizeof(tw::model::TwinState)));
        Put(static_cast<std::uint16_t>(replay_.size()));
        bytes_.insert(bytes_.end(), replay_.begin(), replay_.end());
        Put(branchTickMs_);
        std::fwrite("TWSRCH01", 1u, 8u, f);
        std::fwrite(bytes_.data(), 1u, bytes_.size(), f);
        std::fwrite(head.data(), 1u, head.size(), f);
        std::fclose(f);
    }
    std::string path_;
    std::string replay_;
    std::uint32_t branchTickMs_ = 0u;
    std::uint32_t maxCandidates_ = 16u;
    std::uint32_t maxTicks_ = 200u;
    std::uint32_t recorded_ = 0u;
    std::uint32_t ticks_ = 0u;
    std::size_t candidateAt_ = 0u, countAt_ = 0u;
    bool open_ = false;
    bool written_ = false;
    std::vector<std::uint8_t> bytes_;
};

class TwinSearchExecutorImpl final : public TwinSearchExecutor {
public:
    ~TwinSearchExecutorImpl() override {
        PassAroundWallsOn(true);
        if (checkBranching_) {
            std::fprintf(stderr, "twin search check: %llu candidates run again from the branch, %llu different\n",
                         static_cast<unsigned long long>(checked_.load()),
                         static_cast<unsigned long long>(checkDifferent_.load()));
        }
        pool_.reset();
        workers_.clear();   // their lane runners before the world they point into
    }
    bool Create(CudaSearchExecutorConfiguration &&configuration, TwinSearchExecutorSource source,
                std::string *diagnostic) {
        auto fail = [&](std::string message) {
            if (diagnostic) *diagnostic = "twin search: " + message;
            return false;
        };
        config_ = std::move(configuration);
        config_.triggerTables.PointAtThem(&config_.evaluator);
        source_ = std::move(source);
        setupTimes_.clear();
        setupMark_ = Clock::now();
        if (source_.session == nullptr || !source_.startSession) return fail("no FV session");
        const CudaSearchEvaluatorKind kind = config_.evaluator.kind;
        // the judge's reads beyond the body and the finish (TwinPhysics::ReadFull)
        fullState_ = kind == CudaSearchEvaluatorKind::Scripted || kind == CudaSearchEvaluatorKind::CheckpointEvent ||
                     kind == CudaSearchEvaluatorKind::Distance || config_.condition.has_value() ||
                     (kind == CudaSearchEvaluatorKind::GateEntry && GatesReadWheels(config_.evaluator));
        if (fullState_ && source_.options.debugDelegateToOptimizedCpu) {
            return fail("the FV delegate judges velocity, point, pose, volume, stunt and finish targets only");
        }
        const auto programsRead = [&](CudaSearchConditionValue value) {
            const auto reads = [value](const CudaSearchConditionInstruction *instructions, std::size_t count) {
                for (std::size_t i = 0; i < count; ++i) {
                    if ((instructions[i].opcode == CudaSearchConditionOpcode::Scalar ||
                         instructions[i].opcode == CudaSearchConditionOpcode::Vector) &&
                        instructions[i].value == value) {
                        return true;
                    }
                }
                return false;
            };
            return (config_.condition &&
                    reads(config_.condition->instructions.data(), config_.condition->instructions.size())) ||
                   (kind == CudaSearchEvaluatorKind::Scripted &&
                    reads(config_.evaluator.scriptedInstructions, CudaSearchMaximumScriptedInstructions));
        };
        // programs that read the candidate's iteration judge every candidate's shared prefix again
        perCandidatePrefix_ = programsRead(CudaSearchConditionValue::Iterations);
        readsRunTimes_ = programsRead(CudaSearchConditionValue::LastImprovementTime) ||
                programsRead(CudaSearchConditionValue::LastRestartTime);
        readsClock_ = programsRead(CudaSearchConditionValue::CurrentTime);
        if (kind == CudaSearchEvaluatorKind::Distance && !config_.aroundWallsTables.empty()) {
            // around walls on the host copy of the tables (EvaluateTick fills their corners)
            aroundWalls_ = config_.aroundWallsTables.data();
            aroundWallsToPass_.assign(config_.evaluator.distanceTriggerCount, 0u);
            aroundWallsPassed_ = Clock::now();
            config_.evaluator.aroundWalls = aroundWalls_;
        }
        if (const std::optional<ReplaySimulationStateView> state = source_.session->CurrentState()) race_ = state->race;
        if (config_.evaluationEndTimeMs < config_.evaluationStartTimeMs ||
            config_.evaluationStartTimeMs < config_.branchTimeMs + config_.tickDurationMs ||
            config_.baselineTicks.empty()) {
            return fail("invalid evaluation window");
        }
        evaluationTickCount_ = static_cast<std::uint32_t>(
                (config_.evaluationEndTimeMs - config_.evaluationStartTimeMs) / config_.tickDurationMs + 1);
        timelineTickCount_ = static_cast<std::uint32_t>(config_.baselineTicks.size());
        if (source_.branchCursor + timelineTickCount_ > source_.timeline.size()) {
            return fail("control timeline is shorter than the search window");
        }
        if (config_.incumbent && config_.incumbent->evaluationTick >= evaluationTickCount_) {
            return fail("invalid incumbent seed");
        }
        std::string programDiagnostic;
        if (!twin_search::PrepareMutationProgram(config_, &program_, &programDiagnostic)) {
            return fail(programDiagnostic);
        }
        maximize_ = twin_search::MaximizesSearchScore(kind, config_.evaluator.optionFlags);
        static const double tscPerMs = TscPerMillisecond();   // a 5 ms measurement: once
        tscPerMs_ = tscPerMs;
        delegate_ = source_.options.debugDelegateToOptimizedCpu;
        // The branch: the sandbox session's current state.
        branch_ = source_.session->CaptureRuntimeClone();
        if (!branch_) return fail("branch state capture failed");
        if (!delegate_) {
            // (QueryTwinEngine().stepImplemented describes tw_step's own Step, not the batch runner the search
            // runs on: the search does not wait for it)
            // The session's TwinWorld and the branch state in twin form
            // (fv/twin_world_build, fv/import).
            if (!source_.definition) return fail("no simulation definition");
            std::string build;
            tw::fv::TwinWorldSource world;
            if (!tw::fv::TwinWorldSourceFromSession(*source_.session, *source_.definition, *branch_, &world, &build)) {
                return fail("world source: " + build);
            }
            world.collision = source_.options.collision;
            replayPlayMode_ = static_cast<std::uint32_t>(world.shortcutMode ? EChallengePlayMode::Shortcut
                                                                            : EChallengePlayMode::Race);
            world.prestartMs = config_.prestartDurationMs;
            SetupStage("branch");
            twinWorld_ = tw::fv::TwinWorldOfSession(*source_.session, world, source_.options.policy, tw::fv::TwinWorldLabel{}, &build);
            if (!twinWorld_) return fail("world build: " + build);
            SetupStage("world");
            tw::model::TwinState start;
            if (twinWorld_->Internal().packs->scripts != nullptr) {
                auto scripts = std::make_shared<tw::fv::ScriptStart>();
                if (!tw::fv::ImportScriptStart(*branch_, scripts.get(), &build)) return fail("branch state import: " + build);
                start = tw::model::TwinState{};
                start.tickMs = scripts->car.world.tickTimeMs;
                scriptStart_ = std::move(scripts);
            } else if (!tw::fv::ImportFvClone(*twinWorld_, *branch_, &start, &build)) {
                return fail("branch state import: " + build);
            }
            twinBranch_ = experimental::twin::internal::FromModel(start);
            std::uint32_t branchTickMs = 0u;
            std::memcpy(&branchTickMs, twinBranch_.bytes + offsetof(tw::model::detail::TwinStateFields, tickMs), 4u);
            if (branch_->race.replayStuntsEnabled) {
                if (branch_->race.replayPlayMode != EChallengePlayMode::Stunts ||
                    branchTickMs > UINT32_MAX - config_.tickDurationMs)
                    return fail("invalid Stunts branch clock or mode");
                replayPlayMode_ = static_cast<std::uint32_t>(EChallengePlayMode::Stunts);
                if (CountsStunts()) {
                    const auto held = std::make_unique<CudaRaceState>();
                    const CudaRaceState &encoded = *held;
                    if (EncodeCudaRaceState(branch_->race, held.get()) != CudaStateConversionResult::Success)
                        return fail("Stunts branch score could not be encoded");
                    stuntsBranch_ = std::make_unique<stunts::CandidateSidecar>();
                    if (!stunts::Resume(*stuntsBranch_, encoded.stunts, encoded.stuntEvents.count,
                                        branchTickMs + config_.tickDurationMs, config_.tickDurationMs))
                        return fail("Stunts branch has incompatible score chronology");
                }
            } else if (!scriptStart_) {
                recorder_ = SearchRecorder::FromEnvironment(source_.replayName, branchTickMs, nullptr);
            }
            const char *check = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_CHECK");
            checkBranching_ = check != nullptr && std::strcmp(check, "1") == 0;
            threads_ = source_.options.threads != 0u
                               ? source_.options.threads
                               : std::max(1u, std::thread::hardware_concurrency());
        } else {
            threads_ = 1u;  // FV's game random sequence is process-global: one FV thread
        }
        // Workers (delegate: FV optimized_cpu sessions at the branch).
        tmnf::simulation::DeterministicExecutionScope scope;
        if (!scope.Established() && !tmnf::simulation::DeterministicExecutionScope::IsActive()) {
            return fail("deterministic execution mode is unavailable");
        }
        for (std::uint32_t t = 0; t < threads_; ++t) {
            auto worker = std::make_unique<Worker>(program_);
            worker->view.wheelRestPoses = config_.evaluator.wheelShapeRestPoses;
            worker->view.otherCars = config_.evaluator.otherCars;
            worker->view.clips = Clips();
            worker->view.moreSlots = MoreSlots();
            if (delegate_) {
                auto physics = std::make_unique<FvPhysics>();
                if (!physics->Init(source_, SimulationBackend::OptimizedCpu, branch_, diagnostic)) return false;
                worker->physics = std::move(physics);
            } else if (scriptStart_) {
                worker->physics = std::make_unique<TwinScriptPhysics>(twinWorld_, scriptStart_, stuntsBranch_.get(), RecordedFinishEnds());
            } else if (stuntsBranch_) {
                worker->physics = std::make_unique<TwinStuntPhysics>(twinWorld_,
                        experimental::twin::internal::ToModel(twinBranch_), *stuntsBranch_, RecordedFinishEnds());
            } else if (!InitTwinRunner(*worker, diagnostic)) {
                return false;
            }
            workers_.push_back(std::move(worker));
        }
        if (!delegate_) workers_[0]->recorder = recorder_.get();
        pool_ = std::make_unique<WorkerPool>(threads_);
        SetupStage("workers");
        if (!delegate_) {
            // the lane runner needs the world's ISA variant (a baseline-only CPU keeps the serial path)
            const char *lanes = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_LANES");
            lanes_ = lanes != nullptr && *lanes != '\0' ? std::atoi(lanes) : 16;
            if (lanes_ != 16 && lanes_ != 8) lanes_ = 1;
            batchPath_ = !OneByOne() && lanes_ > 1 && twinWorld_->Internal().isa != nullptr;
            const char *dedupe = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_DEDUPE");
            // (a duplicate replays its original's ticks, which carry no full state)
            dedupe_ = !OneByOne() && !fullState_ && (dedupe == nullptr || std::strcmp(dedupe, "0") != 0);
            const char *order = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_ORDER");
            longestFirst_ = order == nullptr || std::strcmp(order, "slot") != 0;
            const char *laneMin = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_LANE_MIN");
            if (laneMin != nullptr && *laneMin != '\0') laneMin_ = std::max(1, std::atoi(laneMin));
        }
        if (!delegate_ && !OneByOne() && source_.options.branchAtFirstChange && !BuildSnapshots(diagnostic))
            return false;
        if (!delegate_ && OneByOne() && source_.options.branchAtFirstChange) BuildTrail();
        if (!delegate_) ReportFirstChanges("first");
        SetupStage("snapshots");
        if (!delegate_ && !InitGpu(diagnostic)) return false;
        if (source_.options.verifyWinners) {
            verifier_ = std::make_unique<FvPhysics>();
            if (!verifier_->Init(source_, SimulationBackend::Reference, nullptr, diagnostic)) return false;
            // Self-check: FV reference from tick 0 must reach the branch state.
            if (!VerifierToBranch(diagnostic)) return false;
            const std::shared_ptr<const ReplaySimulationInstanceClone> referenceBranch =
                    verifier_->Session().CaptureRuntimeClone();
            if (!referenceBranch || ReplaySimulationInstanceSemanticHash(*referenceBranch) !=
                                            ReplaySimulationInstanceSemanticHash(*branch_)) {
                // The sandbox's state did not come from its own timeline;
                // re-check on optimized_cpu from the captured branch instead.
                verifier_ = std::make_unique<FvPhysics>();
                if (!verifier_->Init(source_, SimulationBackend::OptimizedCpu, branch_, diagnostic)) return false;
                verifierBackend_ = "optimized_cpu";
            }
        }
        if (verifier_) SetupStage("verifier");
        SeedIncumbent();
        metrics_.verificationBackend = verifierBackend_;
        return true;
    }

    std::string SetupTimes() const override { return setupTimes_; }

    // Setup's stages and their times, for the log ("world 812 ms, gpu engine 40 ms, ...").
    void SetupStage(const char *name) {
        const Clock::time_point now = Clock::now();
        char text[96];
        std::snprintf(text, sizeof text, "%s%s %.0f ms", setupTimes_.empty() ? "" : ", ", name, Ms(setupMark_, now));
        setupTimes_ += text;
        setupMark_ = now;
    }

    // The incumbent seed, as CudaSearchExecutor::Create.
    void SeedIncumbent() {
        globalBest_ = DeviceSample{};
        globalBest_.logicalOrder = 0u;
        if (config_.incumbent) {
            const CudaSearchIncumbent &incumbent = *config_.incumbent;
            globalBest_.score = incumbent.score;
            globalBest_.timeMs = incumbent.timeMs;
            globalBest_.detail0 = incumbent.detail0;
            globalBest_.detail1 = incumbent.detail1;
            globalBest_.candidateId = incumbent.candidateId;
            globalBest_.candidateSlot = InvalidCandidateSlot;
            globalBest_.evaluationTick = incumbent.evaluationTick;
            globalBest_.valid = true;
            globalBest_.mutation = incumbent.mutation;
            globalBest_.preciseFinish = incumbent.preciseFinish;
            globalBest_.scriptedObjectiveCount = incumbent.scriptedObjectiveCount;
            for (std::uint32_t i = 0u; i < scripted_lines::InSample(incumbent.scriptedObjectiveCount); ++i) {
                globalBest_.objectiveScores[i] = incumbent.objectiveScores[i];
                globalBest_.metricValues[i] = incumbent.metricValues[i];
            }
            globalBest_.more = config_.incumbentRows;
            globalBest_.eventCount = static_cast<std::uint32_t>(program_.baselineInputs.size());
            globalBestEvents_ = program_.baselineInputs;
            globalBestMutationCount_ = incumbent.mutationCount;
            baselineEvaluated_ = true;
        } else {
            globalBest_ = DeviceSample{};
            globalBest_.logicalOrder = 0u;
            globalBest_.candidateSlot = 0u;
            globalBest_.eventCount = 0u;
            baselineEvaluated_ = false;
        }
        globalBestStateValid_ = false;
    }

    // The search's baseline promoted (PromotePhysicsSandboxCudaSearchSession): what follows from the baseline is made
    // again (the mutation program, the baseline's snapshots, the device's starts and generation, the incumbent); the
    // compiled world, the threads, their runners and the device's world and buffers stay.
    bool Rebaseline(const CudaSearchExecutorConfiguration &configuration, const TwinSearchExecutorSource &source,
                    std::string *diagnostic) noexcept override {
        try {
            auto fail = [&](std::string message) {
                if (diagnostic) *diagnostic = "twin search (promotion): " + message;
                return false;
            };
            // what the session was made for: otherwise it is made anew (as with FOREVERVALIDATOR_TWIN_REBASELINE=0, to compare)
            static const bool rebaselines = [] {
                const char *value = std::getenv("FOREVERVALIDATOR_TWIN_REBASELINE");
                return value == nullptr || std::strcmp(value, "0") != 0;
            }();
            if (!rebaselines || delegate_ || source.session != source_.session || source.branchCursor != source_.branchCursor ||
                configuration.branchTimeMs != config_.branchTimeMs ||
                configuration.evaluator.kind != config_.evaluator.kind ||
                configuration.maximumBatchSize > config_.maximumBatchSize || configuration.condition.has_value() != config_.condition.has_value() ||
                source.options.gpu != source_.options.gpu || source.options.branchAtFirstChange != source_.options.branchAtFirstChange ||
                source.options.verifyWinners || recorder_ != nullptr || checkBranching_) {
                return fail("not the same search");
            }
            const std::uint32_t evaluationTicks = static_cast<std::uint32_t>(
                    (configuration.evaluationEndTimeMs - configuration.evaluationStartTimeMs) / configuration.tickDurationMs + 1);
            if (configuration.evaluationEndTimeMs < configuration.evaluationStartTimeMs || configuration.baselineTicks.empty() ||
                source.branchCursor + configuration.baselineTicks.size() > source.timeline.size() ||
                (configuration.incumbent && configuration.incumbent->evaluationTick >= evaluationTicks)) {
                return fail("invalid promoted search window");
            }
            // the batches run ahead mutate the old baseline
            const auto t0 = Clock::now();
            std::string error;
#if FOREVERVALIDATOR_TWIN_GPU
            // overlap (OverlapsPromotion): the kept batch stays in flight, finished once the next one is submitted
            const bool overlap = gpu_ && OverlapsPromotion(configuration);
            DevBatch keptBatch;
            std::uint32_t keptPart = 0u;
            DeviceSample keptIncumbent = globalBest_;
            keptIncumbent.logicalOrder = 0u;
            keptIncumbent.candidateSlot = InvalidCandidateSlot;
            if (gpu_) {
                if (overlap) {
                    kept_.reset();
                    keptBatch = std::move(devAhead_.front());
                    devAhead_.pop_front();
                    keptPart = keptBatch.taken;
                } else {
                    KeepNextBatch(configuration);
                }
                DropAhead();
                DropHostAhead();
            }
#else
            constexpr bool overlap = false;
#endif
            const auto t1 = Clock::now();
            twin_search::MutationProgram program;
            std::string programDiagnostic;
            if (!twin_search::PrepareMutationProgram(configuration, &program, &programDiagnostic)) return fail(programDiagnostic);
#if FOREVERVALIDATOR_TWIN_GPU
            std::unique_ptr<BaselineContext> old;
            if (overlap) old = TakeBaseline();
#endif
            config_ = configuration;
            config_.triggerTables.PointAtThem(&config_.evaluator);
            source_ = source;
            program_ = std::move(program);
            for (auto &worker : workers_) worker->generator.Fit();
            if (config_.evaluator.kind == CudaSearchEvaluatorKind::Distance && !config_.aroundWallsTables.empty()) {
                aroundWalls_ = config_.aroundWallsTables.data();
                aroundWallsToPass_.assign(config_.evaluator.distanceTriggerCount, 0u);
                aroundWallsPassed_ = Clock::now();
                config_.evaluator.aroundWalls = aroundWalls_;
            }
            if (const std::optional<ReplaySimulationStateView> state = source_.session->CurrentState()) race_ = state->race;
            evaluationTickCount_ = evaluationTicks;
            timelineTickCount_ = static_cast<std::uint32_t>(config_.baselineTicks.size());
            snapControls_.clear();
            snapStates_.clear();
            snapEvents_.clear();
            const auto t2 = Clock::now();
            if (!OneByOne() && source_.options.branchAtFirstChange && !BuildSnapshots(diagnostic))
                return false;
            if (OneByOne() && source_.options.branchAtFirstChange) BuildTrail();
            ReportFirstChanges("promoted");
            const auto t3 = Clock::now();
            auto tGen = t3;
#if FOREVERVALIDATOR_TWIN_GPU
            if (gpu_) {
                // overlap: the kept batch's generation stays as it is; the other one (made at the first overlap) takes this
                // baseline
                if (overlap) {
                    old->generation = std::move(gpuGen_);
                    gpuGen_ = std::move(gpuGenSpare_);
                }
                if ((gpuGen_ || overlap) && !InitDeviceGeneration(false, &error)) return fail(error);
                tGen = Clock::now();
                std::vector<tw::model::TwinState> starts;
                starts.reserve(1u + snapStates_.size());
                starts.push_back(experimental::twin::internal::ToModel(twinBranch_));
                for (const experimental::twin::TwinState &state : snapStates_) {
                    starts.push_back(experimental::twin::internal::ToModel(state));
                }
                // (after the generation's uploads: SetStarts' wait for its own covers them)
                if (!gpu_->SetStarts(starts.data(), starts.size(), &error)) return fail(error);
                if (scriptStart_) {
                    std::vector<CudaControlTick> ticks;
                    tw::gpu::HostScripts scripts;
                    ShareScripts(&ticks, &scripts);
                    if (!gpu_->SetScriptStart(scripts, &error)) return fail(error);
                }
                if (gpuTargets_) {
                    const std::vector<CudaSearchConditionInstruction> none;
                    const std::vector<CudaSearchConditionInstruction> &condition =
                            config_.condition ? config_.condition->instructions : none;
                    if (!gpu_->SetTargets(&config_.evaluator, sizeof config_.evaluator, TriggerTables(),
                                          offsetof(CudaSearchEvaluatorConfiguration, aroundWalls), aroundWalls_,
                                          aroundWalls_ != nullptr ? config_.aroundWallsTables.size() : 0u, condition.data(),
                                          sizeof(CudaSearchConditionInstruction) * condition.size(), &error)) {
                        return fail(error);
                    }
                }
            }
#endif
            SeedIncumbent();
            ++programVersion_;
            lastBatchChanged_ = true;
            batchesSincePromotion_ = 0u;
            const auto t4 = Clock::now();
#if FOREVERVALIDATOR_TWIN_GPU
            if (overlap) {
                // the batch Execute submits when it takes the kept one, submitted now on a set the kept batch does not use
                // (alone: the batch after it is the first a promotion would drop)
                const std::uint32_t count = keptBatch.count;
                const std::uint64_t keptFirst = keptBatch.first + static_cast<std::uint64_t>(keptPart) * count;
                DeviceSample incumbent = globalBest_;
                incumbent.logicalOrder = 0u;
                incumbent.candidateSlot = InvalidCandidateSlot;
                nextSet_ = (keptBatch.sets[0] + 1) % gpu_->Sets();
                DevTake(keptFirst + count, count, incumbent, std::function<bool()>(), nullptr, promoteAlone_);
                // the kept batch with its own baseline
                SwapBaseline(*old);
                FinishKept(keptBatch, keptPart, keptIncumbent);
                SwapBaseline(*old);
                gpuGenSpare_ = std::move(old->generation);
            }
#endif
            if (trace_) {
                std::fprintf(stderr, "twin rebaseline: ahead dropped %.3f ms, program %.3f ms, snapshots %.3f ms, device %.3f ms "
                             "(generation %.3f ms), kept batch%s %.3f ms\n", Ms(t0, t1), Ms(t1, t2), Ms(t2, t3), Ms(t3, t4), Ms(t3, tGen),
                             overlap ? " (overlapped)" : "", Ms(t4, Clock::now()));
            }
            return true;
        } catch (const std::exception &e) {
            if (diagnostic) *diagnostic = std::string("twin search (promotion): ") + e.what();
            return false;
        }
    }

    CudaSearchBatchExecution EvaluateBaseline(const std::function<bool()> &cancel) noexcept override {
        if (baselineEvaluated_) {
            CudaSearchBatchExecution result;
            result.status = CudaSearchStatus::InvalidArgument;
            result.diagnostic = "twin search baseline was already evaluated";
            return result;
        }
        return Execute(0u, 1u, true, cancel);
    }

    CudaSearchBatchExecution RunBatch(std::uint64_t first, std::uint32_t count,
                                      const std::function<bool()> &cancel) noexcept override {
        if (count != 0u && first > std::numeric_limits<std::uint64_t>::max() - (count - 1u)) {
            CudaSearchBatchExecution result;
            result.status = CudaSearchStatus::InvalidArgument;
            result.firstCandidateId = first;
            result.candidateCount = count;
            result.diagnostic = "twin candidate ID range overflow";
            return result;
        }
        if (batchesSincePromotion_ != ~0u) ++batchesSincePromotion_;
        return Execute(first, count, false, cancel);
    }

    bool ReserveBatchCapacity(std::uint32_t count, std::string *diagnostic) noexcept override {
        if (count == 0u) {
            if (diagnostic) *diagnostic = "twin batch capacity must be positive";
            return false;
        }
        config_.maximumBatchSize = std::max(config_.maximumBatchSize, count);
        return true;
    }
    std::uint32_t BatchCapacity() const noexcept override { return config_.maximumBatchSize; }
    bool UpdateChangedSegmentCount(std::uint32_t count) noexcept override {
        if (count == 0u || count > program_.segments.size()) return false;
        program_.changedSegmentCount = count;
        config_.changedSegmentCount = count;
        ++programVersion_;
        return true;
    }
    bool UpdateConditionConstants(const std::vector<SearchConditionConstantUpdate> &updates) noexcept override {
        if (!config_.orderedAdmission || !config_.condition || !conditionHealthy_) return false;
        if (updates.empty()) return true;
        try {
            auto &program = *config_.condition;
            std::vector<CudaSearchConditionInstruction> staged;
            if (!StageSearchConditionConstants(program.instructions,
                                              program.plainInstructionCount, updates,
                                              CudaSearchConditionOpcode::Constant,
                                              CudaSearchConditionOpcode::ConstantVector, &staged))
                return false;
#if FOREVERVALIDATOR_TWIN_GPU
            if (gpu_) {
                DropAhead();
                DropHostAhead();   // it reads the device's constants, and its attempts are the old reference's
                std::string error;
                if (!gpu_->UpdateConditionConstants(staged.data(), staged.size() * sizeof(staged[0]), &error)) {
                    conditionHealthy_ = false;
                    return false;
                }
            }
#endif
            program.instructions.swap(staged);
            return true;
        } catch (...) {
            return false;
        }
    }
    bool UpdateConditionTimes(double lastImprovementTimeSeconds, double lastRestartTimeSeconds) noexcept override {
        if (!config_.condition || !std::isfinite(lastImprovementTimeSeconds) || !std::isfinite(lastRestartTimeSeconds)) {
            return false;
        }
#if FOREVERVALIDATOR_TWIN_GPU
        if (gpu_ && readsRunTimes_ &&
            (config_.condition->lastImprovementTimeSeconds != lastImprovementTimeSeconds ||
             config_.condition->lastRestartTimeSeconds != lastRestartTimeSeconds)) {
            DropAhead();
            DropHostAhead();   // judged with the old times
        }
#endif
        config_.condition->lastImprovementTimeSeconds = lastImprovementTimeSeconds;
        config_.condition->lastRestartTimeSeconds = lastRestartTimeSeconds;
        return true;
    }
    const TwinSearchHostMetrics &LastMetrics() const noexcept override { return metrics_; }

private:
    class TickJudge;
    struct ScriptLane;

    struct Worker {
        explicit Worker(const twin_search::MutationProgram &program) : generator(program) {}
        twin_search::CandidateGenerator generator;
        twin_search::GeneratedCandidate candidate;
        std::unique_ptr<CandidatePhysics> physics;
        EvaluationView view;
        std::vector<ReplayControlTick> ticks;
        // One candidate at a time (Simulate): the baseline's ticks this worker has already run, what the judge saw
        // after each and every kTrailStride-th place to go on from. A candidate starts at its first change.
        std::uint64_t trailOf = 0u;                                   // trailRevision_ that they belong to
        std::vector<EvaluationView> trailViews;
        std::vector<std::unique_ptr<CandidatePhysics::Place>> trailPlaces;
        StageTimes times;
        // Twin mode: one batch runner per worker; its evaluator feeds `judge`.
        std::unique_ptr<experimental::twin::TwinBatchRunner> runner;
        TickJudge *judge = nullptr;
        bool unsupported = false;
        std::vector<experimental::twin::TwinControl> controls;  // every tick's control (BuildTicks)
        std::uint32_t tickOffset = 0u;                           // the runner's first tick in the timeline
        std::uint64_t sharedPrefixTicks = 0u;
        SearchRecorder *recorder = nullptr;                      // worker 0 when recording
        std::vector<experimental::twin::TwinCandidate> queue = std::vector<experimental::twin::TwinCandidate>(1u);
        std::vector<experimental::twin::TwinCandidateResult> results;
        // the batch path: this worker's lane runner (the world's ISA variant), made at first use
        const tw::isa::TickTable *batchTable = nullptr;
        void *batch = nullptr;
        std::optional<experimental::twin::internal::CollisionCachePtr> cache;   // the batch path's serial jobs
        // a map with scripts: the candidates that this worker takes through their ticks side by side (RunScriptLanes)
        std::vector<std::unique_ptr<ScriptLane>> scriptLanes;
        void *hostCars = nullptr;
        bool trailWhole = false;                                 // FillTrail
        ~Worker() {
            if (batch != nullptr) batchTable->destroyBatch(batch);
            if (hostCars != nullptr) batchTable->destroyHostCars(hostCars);
        }
    };


    static void AddScriptInput(const CudaSearchInputEvent &event, ReplayScriptInputs *inputs) {
        tw::fv::AddScriptInput(event.action, event.valueKind == 1u && event.value != 0, event.value, inputs);
    }

    // The CUDA kernel's control construction: baseline tick t with the
    // controls of the candidate's events applied from the mutable boundary.
    void BuildTicks(const std::vector<CudaSearchInputEvent> &events, std::vector<ReplayControlTick> *ticks) const {
        ticks->resize(timelineTickCount_);
        DeviceControlState control = program_.mutableBoundaryControls;
        std::size_t next = 0u;
        const bool scripts = source_.definition != nullptr && source_.definition->raceClips.scripts != nullptr;
        for (std::uint32_t t = 0u; t < timelineTickCount_; ++t) {
            const std::int64_t publicTime =
                    config_.branchTimeMs + static_cast<std::int64_t>(t + 1u) * config_.tickDurationMs;
            const std::int64_t suffixTime = publicTime - program_.mutableFromTimeMs;
            ReplayControlTick tick = source_.timeline[source_.branchCursor + t];
            if (scripts) tick.scriptInputs = {};
            while (next < events.size() && events[next].timeMs <= suffixTime) {
                ApplyControlEvent(control, events[next], program_.mutableFromTimeMs);
                if (scripts) AddScriptInput(events[next], &tick.scriptInputs);
                ++next;
            }
            tick.controls = ControlsFromState(control);
            tick.stuntsInput = StuntsFromState(control, config_.prestartDurationMs);
            (*ticks)[t] = tick;
        }
    }

    // BuildTicks' controls straight to TwinControl (the batch path: no ReplayControlTick copies; the
    // same control state machine, ControlsFromState and the timeline's actions, so the same words).
    void BuildTwinControls(const std::vector<CudaSearchInputEvent> &events,
                           std::vector<experimental::twin::TwinControl> *out,
                           std::vector<tw::stunts::TickInputs> *stuntInputs = nullptr,
                           std::vector<ReplayScriptInputs> *scriptInputs = nullptr) const {
        out->resize(timelineTickCount_);
        if (scriptInputs != nullptr) scriptInputs->assign(timelineTickCount_, ReplayScriptInputs{});
        if (stuntInputs != nullptr) stuntInputs->resize(timelineTickCount_);
        DeviceControlState control = program_.mutableBoundaryControls;
        std::size_t next = 0u;
        for (std::uint32_t t = 0u; t < timelineTickCount_; ++t) {
            const std::int64_t publicTime =
                    config_.branchTimeMs + static_cast<std::int64_t>(t + 1u) * config_.tickDurationMs;
            const std::int64_t suffixTime = publicTime - program_.mutableFromTimeMs;
            while (next < events.size() && events[next].timeMs <= suffixTime) {
                ApplyControlEvent(control, events[next], program_.mutableFromTimeMs);
                if (scriptInputs != nullptr) AddScriptInput(events[next], &(*scriptInputs)[t]);
                ++next;
            }
            const auto &tick = source_.timeline[source_.branchCursor + t];
            (*out)[t] = TwinPhysics::ToTwinControl(ControlsFromState(control), tick.actions);
            if (stuntInputs != nullptr) {
                (*stuntInputs)[t] = ToStuntInputs(tick, StuntsFromState(control, config_.prestartDurationMs));
                if (!RecordedFinishEnds()) (*stuntInputs)[t].recordedFinish = false;
            }
        }
    }

    // On a Stunts map the recording's own finish (an input event) ends the count of the points, so also the attempt. The
    // finish time is of the car that crosses the line, as in the exact engines: sooner or later than the recording's.
    bool RecordedFinishEnds() const { return config_.evaluator.kind != CudaSearchEvaluatorKind::FinishTime; }

    // On a Stunts map: whether this search needs the points counted. Counting takes longer than the rest of a tick.
    bool CountsStunts() const {
        const auto ticks = source_.timeline.begin() + static_cast<std::ptrdiff_t>(source_.branchCursor);
        return scriptStart_ != nullptr || ReadsStuntPoints(config_.evaluator, config_.condition) ||
               (RecordedFinishEnds() && std::any_of(ticks, ticks + static_cast<std::ptrdiff_t>(timelineTickCount_),
                                                    [](const ReplayControlTick &tick) { return tick.actions.finishRace; }));
    }

    static bool GatesReadWheels(const CudaSearchEvaluatorConfiguration &evaluator) {
        const auto *gates = reinterpret_cast<const experimental::gate_entry::Gate *>(evaluator.customVolumeVertices);
        return std::any_of(gates, gates + evaluator.customVolumeVertexCount,
                           [](const experimental::gate_entry::Gate &gate) { return gate.minimumWheels > 0.0; });
    }
    static std::uint32_t WheelsOnGround(const CudaCandidatePhysicsState &state) {
        std::uint32_t count = 0u;
        for (std::uint32_t wheel = 0u; wheel < 4u; ++wheel) {
            const CudaSearchConditionValue contact = static_cast<CudaSearchConditionValue>(
                    static_cast<std::uint32_t>(CudaSearchConditionValue::WheelGroundContact0) + wheel);
            if (twin_search::ReadScoringField(contact, state).x != 0.0) ++count;
        }
        return count;
    }

    // The tick before the one judged, as the kernel keeps it: previousPosition, previousVelocity,
    // checkpointBefore, the body condition programs read as body.temporary, and the other values they read as the
    // previous tick's (the kernel's previousValues).
    struct PreviousTick {
        float position[3] = {}, velocity[3] = {}, angular[3] = {}, quat[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        twin_search::CheckpointCounters counters;
        double values[CudaSearchMaximumPreviousValues] = {};
    };
    static PreviousTick Previous(const CudaSearchEvaluatorConfiguration &evaluator,
                                 const CudaCandidatePhysicsState &state) {
        const CHmsDyna::CHmsStateDyna &b = state.body.current;
        const ReplayRaceProgress &r = state.race.progress;
        PreviousTick p;
        p.position[0] = b.position.x, p.position[1] = b.position.y, p.position[2] = b.position.z;
        p.velocity[0] = b.linearSpeed.x, p.velocity[1] = b.linearSpeed.y, p.velocity[2] = b.linearSpeed.z;
        p.angular[0] = b.angularSpeed.x, p.angular[1] = b.angularSpeed.y, p.angular[2] = b.angularSpeed.z;
        p.quat[0] = b.rotationQuat.x, p.quat[1] = b.rotationQuat.y, p.quat[2] = b.rotationQuat.z, p.quat[3] = b.rotationQuat.w;
        p.counters = {r.currentLapCheckpointCount, r.totalCheckpointEventCount, r.completedLapCount, r.finishCount};
        twin_search::ReadSearchPreviousValues(evaluator, state, p.values);
        return p;
    }

    // A judge's state without its identity (TickJudge::Export / Import).
    struct PrefixJudge {
        double score = 0.0, timeMs = 0.0, detail0 = 0.0, detail1 = 0.0;
        std::uint32_t evaluationTick = 0u, evaluationIndex = 0u;
        std::uint8_t valid = 0u, preciseFinish = 0u, reported = 0u, targetDone = 0u;
        float previous[3] = {};
        std::uint32_t windowsMet = 0u;   // the conditions' `once` rules met
        PreviousTick before;   // previous[] with the rest of the previous tick
        experimental::VelocityHold velocityHold;
        experimental::gate_entry::State gates;
        std::uint32_t objectiveCount = 0u;   // Scripted: each objective's best so far
        double objectiveScores[CudaSearchMaximumScriptedObjectives] = {};
        double metricValues[CudaSearchMaximumScriptedObjectives] = {};
        std::vector<std::uint64_t> more;   // (DeviceSample's)
    };

    // The shared prefix's histories (experimental::TemporalHistory, TemporalWords() words each), one per tick judged, for
    // programs that read the latest ticks. Judges that start from the prefix hold on to it: their own copy is made
    // when they judge a tick (a job judged on the device never does), also after the next batch built its prefix.
    struct PrefixHistory {
        std::uint32_t words = 0u;
        std::vector<std::uint64_t> ticks;
        const std::uint64_t *At(std::uint32_t tick) const { return ticks.data() + static_cast<std::size_t>(tick) * words; }
        std::size_t Count() const { return words == 0u ? 0u : ticks.size() / words; }
    };
    // The words of one attempt's history (0: no program reads the latest ticks).
    // The map's clips and blocks that move, null when it has none.
    bool MoreSlots() const { return twinWorld_ && twinWorld_->Internal().packs->race.moreSlots; }
    const tw::model::TwinRaceClips *Clips() const { return twinWorld_ ? twinWorld_->Internal().model.clips : nullptr; }
    std::uint32_t TemporalWords() const {
        return scripted_lines::Words(config_.evaluator);
    }
    // ... and of them the last ones, a Custom target's lines beyond those in a sample.
    std::uint32_t MoreWords() const { return scripted_lines::RowWords * scripted_lines::More(config_.evaluator.scriptedObjectiveCount); }

    // The per-tick body of SimulateSearchCandidatesKernel (and the
    // finish refinement) for one candidate, independent of the engine.
    class TickJudge {
    public:
        enum class Verdict { Continue, Done, Invalid, Unsupported };

        TickJudge(const TwinSearchExecutorImpl &e, std::uint64_t candidateId, std::uint32_t slot, bool baseline,
                  std::uint32_t eventCount, const DeviceSample &incumbent,
                  std::vector<CudaSearchScoringReading> *scoringReadings = nullptr)
            : e_(e), id_(candidateId), slot_(slot), baseline_(baseline), eventCount_(eventCount),
              incumbent_(incumbent), scoringReadings_(scoringReadings) {
            const std::uint64_t prestartNs = static_cast<std::uint64_t>(e.config_.prestartDurationMs) * 1000000u;
            incumbentUpperNs_ =
                    incumbent.preciseFinish ? prestartNs + static_cast<std::uint64_t>(incumbent.score) : ~0ull;
            windowsMet_ = e.config_.evaluator.conditionWindowsMetBefore;
        }

        // The state before the first tick this judge sees (the branch's, or a prefix's last).
        void Start(const CudaCandidatePhysicsState &state) { before_ = Previous(e_.config_.evaluator, state); }

        // Tick index t (0 = the first tick after the branch) has been stepped; the view's state is the
        // judge's to complete (race constants, body.temporary).
        Verdict OnTick(std::uint32_t t, const EvaluationView &view) {
            const PreviousTick before = before_;
            CudaCandidatePhysicsState &state = *view.state;
            ReplayRaceProgress &progress = state.race.progress;
            progress.requiredCheckpointCount = e_.race_.requiredCheckpointCount;
            progress.requiredLapCount = e_.race_.requiredLapCount;
            state.race.replayPlayMode = e_.replayPlayMode_;
            before_ = Previous(e_.config_.evaluator, state);
            if (progress.raceGivenUp) return Settle();   // a script ended the run: this tick and later ones count for nothing
            const CudaSearchExecutorConfiguration &c = e_.config_;
            const CudaSearchEvaluatorKind kind = c.evaluator.kind;
            const bool finishTime = kind == CudaSearchEvaluatorKind::FinishTime;
            const std::int64_t publicTime = c.branchTimeMs + static_cast<std::int64_t>(t + 1u) * c.tickDurationMs;
            const std::uint64_t iteration = twin_search::ProgramIteration(id_, baseline_);
            const std::int64_t stuntPoints = view.stuntsScore
                    ? static_cast<std::int64_t>(*view.stuntsScore) : -1;
            const auto setPrevious = [&] {
                CHmsDyna::CHmsStateDyna &previous = state.body.temporary;
                previous.position = {before.position[0], before.position[1], before.position[2]};
                previous.linearSpeed = {before.velocity[0], before.velocity[1], before.velocity[2]};
                previous.angularSpeed = {before.angular[0], before.angular[1], before.angular[2]};
                previous.rotationQuat.x = before.quat[0];
                previous.rotationQuat.y = before.quat[1];
                previous.rotationQuat.z = before.quat[2];
                previous.rotationQuat.w = before.quat[3];
                previous.rotation.Set(previous.rotationQuat);
            };
            experimental::TemporalHistory *history = History();
            if (history != nullptr) {
                setPrevious();
                twin_search::AdvanceSearchTemporalHistory(c.evaluator,
                        c.condition ? c.condition->instructions.data() : nullptr, state, publicTime, c.tickDurationMs,
                        !targetDone_ && publicTime >= c.evaluationStartTimeMs && publicTime <= c.evaluationEndTimeMs,
                        before.values, stuntPoints, *history);
            }
            // the conditions' windowed rules (the kernel's): on every tick,
            // and once the target has its result only them, to their end
            if (c.evaluator.conditionWindowCount != 0u) {
                setPrevious();
                if (!twin_search::SearchConditionWindowsTick(c.evaluator, c.condition->instructions.data(), state,
                                                             iteration, e_.clock_, publicTime, &windowsMet_,
                                                             before.values, stuntPoints, history)) {
                    return Invalidate();
                }
                if (targetDone_ || publicTime > c.evaluationEndTimeMs) {
                    return publicTime >= c.evaluator.conditionWindowsEndMs || progress.raceCompleted ? Settle()
                                                                                                    : Verdict::Continue;
                }
            }
            if (publicTime < c.evaluationStartTimeMs) return Verdict::Continue;
            if (c.condition) {
                setPrevious();
                if (!twin_search::EvaluateSearchCondition(c.evaluator, c.condition->instructions.data(),
                                                          c.condition->plainInstructionCount,
                                                          state, iteration, e_.clock_,
                                                          static_cast<double>(publicTime), before.values, stuntPoints, history)) {
                    ++evaluationIndex_;
                    return progress.raceCompleted ? Settle() : Verdict::Continue;
                }
            }
            if (kind == CudaSearchEvaluatorKind::Scripted) {
                setPrevious();   // (its programs read the tick before too)
                const bool hadWinner = best_.valid;
                const double previousBestTimeMs = best_.timeMs;
                if (twin_search::UpdateScriptedSearchSample(c.evaluator, state, iteration, e_.clock_,
                                                            static_cast<double>(publicTime), &best_, before.values,
                                                            stuntPoints, history)) {
                    if (e_.MoreWords() != 0u) best_.more.assign(temporal_.end() - e_.MoreWords(), temporal_.end());
                    const bool primaryImproved = !hadWinner || best_.timeMs != previousBestTimeMs;
                    Identify(&best_, primaryImproved ? evaluationIndex_ : best_.evaluationTick);
                    if (primaryImproved) RememberScoringReadings(state);
                }
                ++evaluationIndex_;
                return progress.raceCompleted ? Settle() : Verdict::Continue;
            }
            if (kind == CudaSearchEvaluatorKind::Distance &&
                twin_search::SearchDistanceTargetReached(c.evaluator, state, before.counters)) {
                DeviceSample sample{};
                sample.score = static_cast<double>(publicTime);
                sample.timeMs = static_cast<double>(publicTime);
                sample.valid = true;
                Identify(&sample, evaluationIndex_);
                if (StrictlyBetter(sample, best_, e_.maximize_)) {
                    best_ = sample;
                    RememberScoringReadings(state);
                }
                return TargetDone(publicTime);
            }
            if (kind == CudaSearchEvaluatorKind::CheckpointEvent) {
                if (twin_search::SearchCheckpointEventAccepted(c.evaluator, state, before.counters)) {
                    DeviceSample sample{};
                    sample.score = static_cast<double>(publicTime);
                    sample.timeMs = static_cast<double>(publicTime);
                    sample.valid = true;
                    Identify(&sample, evaluationIndex_);
                    best_ = sample;
                    RememberScoringReadings(state);
                    return TargetDone(publicTime);
                }
                ++evaluationIndex_;
                return progress.raceCompleted ? Settle() : Verdict::Continue;
            }
            if (kind == CudaSearchEvaluatorKind::GateEntry) {
                namespace gate_entry = experimental::gate_entry;
                // a crossing scores its own time: none on a later tick beats the incumbent's
                if (incumbent_.valid && incumbent_.score < gate_entry::kMissScoreBase &&
                    static_cast<double>(publicTime - c.tickDurationMs) >= incumbent_.timeMs) {
                    return TargetDone(publicTime);
                }
                const CHmsDyna::CHmsStateDyna &now = state.body.current;
                const gate_entry::Car last{static_cast<double>(publicTime - c.tickDurationMs),
                                           before.position[0], before.position[1], before.position[2],
                                           {before.velocity[0], before.velocity[1], before.velocity[2]},
                                           {before.quat[0], before.quat[1], before.quat[2], before.quat[3]}};
                gate_entry::Car here{static_cast<double>(publicTime), now.position.x, now.position.y, now.position.z,
                                     {now.linearSpeed.x, now.linearSpeed.y, now.linearSpeed.z},
                                     {now.rotationQuat.x, now.rotationQuat.y, now.rotationQuat.z, now.rotationQuat.w}};
                if (e_.fullState_) here.wheels = WheelsOnGround(state);
                gate_entry::Settings settings;
                settings.gates = reinterpret_cast<const gate_entry::Gate *>(c.evaluator.customVolumeVertices);
                settings.count = c.evaluator.customVolumeVertexCount;
                settings.soft = (c.evaluator.optionFlags & 1u) != 0u;
                settings.yawWeight = c.evaluator.values[0];
                settings.speedWeight = c.evaluator.values[1];
                DeviceSample sample{};
                sample.valid = gate_entry::Observe(settings, last, here, progress.raceCompleted, gates_, sample.score,
                                                   sample.timeMs);
                Identify(&sample, evaluationIndex_);
                if (StrictlyBetter(sample, best_, false)) {
                    best_ = sample;
                    RememberScoringReadings(state);
                }
                ++evaluationIndex_;
                return gates_.complete != 0u ? TargetDone(publicTime) : Verdict::Continue;
            }
            if (finishTime && !reported_ && !progress.raceCompleted) {
                // EvaluateState returns an invalid sample here: skip its
                // 330-byte DeviceSample (exact; the index still advances).
                ++evaluationIndex_;
                if (incumbent_.preciseFinish && static_cast<double>(publicTime) >= incumbent_.timeMs) {
                    return Invalidate();
                }
                return Verdict::Continue;
            }
            DeviceSample sample = e_.EvaluateTick(
                    state, {before.position[0], before.position[1], before.position[2]},
                    {before.velocity[0], before.velocity[1], before.velocity[2]},
                    static_cast<double>(publicTime - c.tickDurationMs), static_cast<double>(publicTime),
                    view.stuntsScore.value_or(0u), &reported_);
            if (kind == CudaSearchEvaluatorKind::Velocity && sample.valid &&
                (c.evaluator.optionFlags & experimental::kVelocityHoldOptionFlag) != 0u) {
                sample.valid = velocityHold_.Observe(t, static_cast<std::uint32_t>(c.evaluator.values[7]),
                                                     c.evaluator.values[8], sample.score);
            }
            Identify(&sample, evaluationIndex_);
            if (finishTime && reported_ && sample.valid) {
                // RefineSearchFinishTimesKernel: the precise finish (the
                // engine's finish estimate), with the incumbent pruning.
                const std::uint64_t prestartNs = static_cast<std::uint64_t>(c.prestartDurationMs) * 1000000u;
                const double coarseLowerMs = sample.timeMs - static_cast<double>(c.prestartDurationMs) -
                                             static_cast<double>(c.tickDurationMs);
                if (incumbent_.preciseFinish && coarseLowerMs >= incumbent_.timeMs) return Invalidate();
                if (!view.finish || view.finish->lowerBoundNs < prestartNs || view.finish->upperBoundNs < prestartNs) {
                    return Verdict::Unsupported;
                }
                if (view.finish->upperBoundNs >= incumbentUpperNs_) return Invalidate();
                sample.score = static_cast<double>(view.finish->upperBoundNs - prestartNs);
                sample.timeMs = sample.score / 1000000.0;
                sample.preciseFinish = true;
            }
            if (StrictlyBetter(sample, best_, e_.maximize_)) {
                best_ = sample;
                RememberScoringReadings(state);
            }
            ++evaluationIndex_;
            if (reported_ && (kind == CudaSearchEvaluatorKind::VolumeEntry ||
                              kind == CudaSearchEvaluatorKind::CustomVolumeEntry ||
                              kind == CudaSearchEvaluatorKind::ConditionTimeEarliest ||
                              kind == CudaSearchEvaluatorKind::ConditionTimeLatest)) {
                return TargetDone(publicTime);
            }
            if (finishTime) {
                if (reported_) return TargetDone(publicTime);
                if (incumbent_.preciseFinish && static_cast<double>(publicTime) >= incumbent_.timeMs) {
                    return Invalidate();
                }
            }
            return Verdict::Continue;
        }

        // (a run that ended with the conditions' `once` rules unmet has none)
        const DeviceSample &Best() const {
            static const DeviceSample none{};
            const auto &evaluator = e_.config_.evaluator;
            return evaluator.conditionWindowCount != 0u && !twin_search::SearchConditionWindowsMet(evaluator, windowsMet_)
                    ? none : best_;
        }
        // Scripted on the device: the objectives (tw::gpu::kScriptedDoubles: scores, then metric values) out and back.
        void ExportObjectives(double *o) const {
            for (std::uint32_t i = 0u; i < CudaSearchMaximumScriptedObjectives; ++i) {
                o[i] = best_.objectiveScores[i];
                o[CudaSearchMaximumScriptedObjectives + i] = best_.metricValues[i];
            }
        }
        void ImportObjectives(const double *o, const std::uint64_t *more) {
            if (!best_.valid) return;
            if (more != nullptr) best_.more.assign(more, more + e_.MoreWords());
            best_.scriptedObjectiveCount = e_.config_.evaluator.scriptedObjectiveCount;
            for (std::uint32_t i = 0u; i < CudaSearchMaximumScriptedObjectives; ++i) {
                best_.objectiveScores[i] = o[i];
                best_.metricValues[i] = o[CudaSearchMaximumScriptedObjectives + i];
            }
        }
        // This judge goes on from the shared prefix after its tick `tick`: with the prefix's history.
        void ContinueHistory(const std::shared_ptr<const PrefixHistory> &prefix, std::uint32_t tick) {
            if (prefix == nullptr || prefix->words == 0u) return;
            prefixHistory_ = prefix;
            prefixTick_ = tick;
            temporal_.clear();
        }
        // The history after the last tick judged, appended to `out`.
        void AppendHistory(std::vector<std::uint64_t> *out) {
            if (History() != nullptr) out->insert(out->end(), temporal_.begin(), temporal_.end());
        }
        void CopyHistory(std::uint64_t *out) {
            if (History() != nullptr) std::memcpy(out, temporal_.data(), sizeof(std::uint64_t) * temporal_.size());
        }
        // Pose re-judging (the GPU engine's near-best ticks): the next OnTick's evaluation index and previous tick.
        void SetEvaluationIndex(std::uint32_t index) { evaluationIndex_ = index; }
        void SetPreviousPosition(const GmVec3 &position) {
            before_.position[0] = position.x, before_.position[1] = position.y, before_.position[2] = position.z;
        }
        // The judge without its identity (PrefixJudge, the device's tw_gpu_session.h JudgeState), and back: a valid best
        // gets this judge's identity exactly as OnTick gives it (an invalid one is DeviceSample{}, as Invalidate
        // leaves it).
        template <class J> void Export(J *j) const {
            j->score = best_.score;
            j->timeMs = best_.timeMs;
            j->detail0 = best_.detail0;
            j->detail1 = best_.detail1;
            j->evaluationTick = best_.evaluationTick;
            j->evaluationIndex = evaluationIndex_;
            j->valid = best_.valid ? 1u : 0u;
            j->preciseFinish = best_.preciseFinish ? 1u : 0u;
            j->reported = reported_ ? 1u : 0u;
            j->targetDone = targetDone_ ? 1u : 0u;
            j->windowsMet = windowsMet_;
            if ((e_.config_.evaluator.optionFlags & experimental::kVelocityHoldOptionFlag) != 0u) {
                j->velocityHold = velocityHold_;
            }
            if constexpr (!std::is_same<J, PrefixJudge>::value) {   // (OnTickGates)
                if (e_.config_.evaluator.kind == CudaSearchEvaluatorKind::GateEntry) std::memcpy(j->velocityHold.scores, &gates_, sizeof gates_);
            }
            for (int a = 0; a < 3; ++a) j->previous[a] = before_.position[a];
            if constexpr (std::is_same<J, PrefixJudge>::value) {
                j->before = before_;
                j->gates = gates_;
                j->objectiveCount = best_.scriptedObjectiveCount;
                for (std::uint32_t i = 0u; i < scripted_lines::InSample(best_.scriptedObjectiveCount); ++i) {
                    j->objectiveScores[i] = best_.objectiveScores[i];
                    j->metricValues[i] = best_.metricValues[i];
                }
                j->more = best_.more;
            }
        }
        template <class J> void Import(const J &j) {
            reported_ = j.reported != 0u;
            evaluationIndex_ = j.evaluationIndex;
            targetDone_ = j.targetDone != 0u;
            windowsMet_ = j.windowsMet;
            if ((e_.config_.evaluator.optionFlags & experimental::kVelocityHoldOptionFlag) != 0u) {
                velocityHold_ = j.velocityHold;
            }
            if constexpr (std::is_same<J, PrefixJudge>::value) {
                before_ = j.before;
                gates_ = j.gates;
            } else {
                before_ = PreviousTick{};
                for (int a = 0; a < 3; ++a) before_.position[a] = j.previous[a];
            }
            if (j.valid == 0u) {
                best_ = DeviceSample{};
                return;
            }
            DeviceSample sample;
            sample.score = j.score;
            sample.timeMs = j.timeMs;
            sample.detail0 = j.detail0;
            sample.detail1 = j.detail1;
            sample.valid = true;
            sample.preciseFinish = j.preciseFinish != 0u;
            if constexpr (std::is_same<J, PrefixJudge>::value) {
                sample.scriptedObjectiveCount = j.objectiveCount;
                for (std::uint32_t i = 0u; i < scripted_lines::InSample(j.objectiveCount); ++i) {
                    sample.objectiveScores[i] = j.objectiveScores[i];
                    sample.metricValues[i] = j.metricValues[i];
                }
                sample.more = j.more;
            }
            Identify(&sample, j.evaluationTick);
            best_ = sample;
        }

    private:
        // What the programs remember of the latest ticks (null: they read none).
        experimental::TemporalHistory *History() {
            const std::uint32_t words = e_.TemporalWords();
            if (words == 0u) return nullptr;
            if (temporal_.empty()) {
                if (prefixHistory_ != nullptr) {
                    const std::uint64_t *from = prefixHistory_->At(prefixTick_);
                    temporal_.assign(from, from + words);
                    prefixHistory_.reset();
                } else {
                    temporal_.resize(words);   // (all zero: an empty history, as Clear leaves it)
                }
            }
            return reinterpret_cast<experimental::TemporalHistory *>(temporal_.data());
        }
        void RememberScoringReadings(const CudaCandidatePhysicsState &state) {
            if (!scoringReadings_) return;
            scoringReadings_->clear();
            scoringReadings_->reserve(e_.config_.scoringReadFields.size());
            for (const auto field : e_.config_.scoringReadFields)
                scoringReadings_->push_back(twin_search::ReadScoringField(field, state));
        }
        void Identify(DeviceSample *sample, std::uint32_t evaluationTick) const {
            sample->candidateId = id_;
            sample->candidateSlot = slot_;
            sample->evaluationTick = evaluationTick;
            sample->eventCount = eventCount_;
            sample->logicalOrder = 1u + static_cast<std::uint64_t>(slot_) * e_.evaluationTickCount_ + evaluationTick;
            sample->mutation = !baseline_;
        }
        Verdict Invalidate() {
            best_ = DeviceSample{};
            return Verdict::Invalid;
        }
        // The run is over: its best stands if it met the conditions' windowed rules.
        Verdict Settle() {
            const auto &evaluator = e_.config_.evaluator;
            if (evaluator.conditionWindowCount != 0u && !twin_search::SearchConditionWindowsMet(evaluator, windowsMet_)) {
                best_ = DeviceSample{};
            }
            return Verdict::Done;
        }
        // The target has its result: with windowed rules still open, the run goes on to judge them.
        Verdict TargetDone(std::int64_t publicTime) {
            const auto &evaluator = e_.config_.evaluator;
            if (evaluator.conditionWindowCount != 0u && publicTime < evaluator.conditionWindowsEndMs) {
                targetDone_ = true;
                return Verdict::Continue;
            }
            return Settle();
        }
        const TwinSearchExecutorImpl &e_;
        std::uint64_t id_;
        std::uint32_t slot_;
        bool baseline_;
        std::uint32_t eventCount_;
        DeviceSample incumbent_;
        std::vector<CudaSearchScoringReading> *scoringReadings_;
        std::uint64_t incumbentUpperNs_ = ~0ull;
        DeviceSample best_{};
        bool reported_ = false;
        std::uint32_t evaluationIndex_ = 0u;
        PreviousTick before_;
        std::uint32_t windowsMet_ = 0u;
        std::vector<std::uint64_t> temporal_;   // History()'s own (empty: not needed yet)
        std::shared_ptr<const PrefixHistory> prefixHistory_;   // ContinueHistory
        std::uint32_t prefixTick_ = 0u;
        experimental::VelocityHold velocityHold_;
        experimental::gate_entry::State gates_;
        bool targetDone_ = false;
    };

    // One slot of the batch path (phases in the header comment).
    struct SlotWork {
        std::vector<experimental::twin::TwinControl> controls;   // every tick's control
        std::vector<tw::stunts::TickInputs> stuntInputs;          // Stunts-only; freed after device staging
        std::vector<ReplayScriptInputs> scriptInputs;             // a map with scripts; likewise
        std::optional<TickJudge> judge;
        std::uint32_t first = 0u;        // first changed tick: the runner starts there
        bool physics = false;            // the runner simulates it (or its original)
        bool unsupported = false;
        std::int64_t original = -1;      // a duplicate of that slot: its judge replays the original's views
        bool keepViews = false;          // has duplicates: keep the views its judge saw
        std::vector<tw::isa::BatchTick> views;
    };

    // One candidate on a tick-by-tick engine (the FV delegate, the verifier).
    struct VerifierCapture {
        std::uint32_t tick;
        std::shared_ptr<const ReplaySimulationInstanceClone> clone;
    };

    SlotStatus Simulate(Worker &w, std::uint64_t candidateId, std::uint32_t slot, bool baseline,
                        std::uint32_t eventCount, const DeviceSample &incumbent,
                        const std::function<bool()> &cancel, DeviceSample *out,
                        VerifierCapture *capture = nullptr,
                        std::vector<CudaSearchScoringReading> *scoringReadings = nullptr) {
        TickJudge judge(*this, candidateId, slot, baseline, eventCount, incumbent, scoringReadings);
        std::string diagnostic;
        const std::uint64_t t0 = Tsc();
        if (!w.physics->Begin(&diagnostic)) return SlotStatus::Unsupported;
        w.physics->Read(&w.view);
        judge.Start(*w.view.state);
        std::uint64_t mark = Tsc();
        w.times.physics += mark - t0;
        SlotStatus status = SlotStatus::Success;
        std::uint32_t begin = 0u, same = 0u;
        if (capture == nullptr && !trailTicks_.empty()) {
            RenewTrail(w);
            const std::uint32_t most = std::min(timelineTickCount_, static_cast<std::uint32_t>(trailTicks_.size()));
            while (same < most && SameTick(w.ticks[same], trailTicks_[same])) ++same;
            const std::size_t places = std::min<std::size_t>(same / kTrailStride, w.trailPlaces.size());
            for (; begin < places * kTrailStride; ++begin) {
                const TickJudge::Verdict verdict = judge.OnTick(begin, w.trailViews[begin]);
                if (verdict == TickJudge::Verdict::Continue) continue;
                w.sharedPrefixTicks += begin + 1u;
                w.times.evaluation += Tsc() - mark;
                *out = judge.Best();
                return verdict == TickJudge::Verdict::Unsupported ? SlotStatus::Unsupported : SlotStatus::Success;
            }
            w.sharedPrefixTicks += begin;
            if (places != 0u) w.physics->Resume(*w.trailPlaces[places - 1u]);
        }
        for (std::uint32_t t = begin; t < timelineTickCount_; ++t) {
            if ((t & 63u) == 0u && cancel && cancel()) {
                status = SlotStatus::Cancelled;
                break;
            }
            const std::uint64_t s0 = Tsc();
            w.times.evaluation += s0 - mark;
            const bool stepped = w.physics->Step(w.ticks[t]);
            if (stepped) w.physics->Read(&w.view);
            mark = Tsc();
            w.times.physics += mark - s0;
            ++w.times.ticks;
            if (!stepped) {
                status = SlotStatus::Unsupported;
                break;
            }
            if (capture && t == capture->tick)
                capture->clone = static_cast<FvPhysics &>(*w.physics).Session().CaptureRuntimeClone();
            if (t < same && t == w.trailViews.size()) AddToTrail(w);
            const TickJudge::Verdict verdict = judge.OnTick(t, w.view);
            if (verdict == TickJudge::Verdict::Continue) continue;
            if (verdict == TickJudge::Verdict::Unsupported) status = SlotStatus::Unsupported;
            break;
        }
        w.times.evaluation += Tsc() - mark;
        *out = judge.Best();
        return status;
    }

    void RenewTrail(Worker &w) const {
        if (w.trailOf == trailRevision_) return;
        w.trailViews.clear();
        w.trailPlaces.clear();
        w.trailWhole = false;
        w.trailOf = trailRevision_;
    }
    // The next tick of the baseline, which the worker's physics has just made.
    static void AddToTrail(Worker &w) {
        EvaluationView seen;
        *seen.state = *w.view.state;
        seen.wheelRestPoses = w.view.wheelRestPoses;
        seen.otherCars = w.view.otherCars;
        seen.clips = w.view.clips;
        seen.finish = w.view.finish;
        seen.stuntsScore = w.view.stuntsScore;
        w.trailViews.push_back(std::move(seen));
        if (w.trailViews.size() % kTrailStride == 0u) w.trailPlaces.push_back(w.physics->Save());
    }
    // All of the baseline's ticks that candidates may begin after (up to one that fails, where they fail too).
    void FillTrail(Worker &w) {
        RenewTrail(w);
        if (w.trailWhole) return;
        w.trailWhole = true;
        const std::uint32_t most = std::min(timelineTickCount_, static_cast<std::uint32_t>(trailTicks_.size()));
        std::uint32_t t = static_cast<std::uint32_t>(w.trailPlaces.size()) * kTrailStride;
        if (t >= most || !w.physics->Begin(nullptr)) return;
        if (t != 0u) w.physics->Resume(*w.trailPlaces.back());
        for (; t < most; ++t) {
            if (!w.physics->Step(trailTicks_[t])) return;
            ++w.times.ticks;
            if (t != w.trailViews.size()) continue;
            w.physics->Read(&w.view);
            AddToTrail(w);
        }
    }

    // ---- a map with scripts: candidates side by side -------------------------------------------
    // What Simulate does with one, for 16 of them a tick at a time: the scripts and the judge see each candidate alone, the
    // physics between runs wide (batch/host_cars.h). The same results.
    static constexpr int kScriptLanes = 16;
    struct ScriptLane {
        std::unique_ptr<TwinScriptPhysics> physics;
        EvaluationView view;
        std::vector<ReplayControlTick> ticks;
        std::optional<TickJudge> judge;
        SlotResult *result = nullptr;   // null: free
        std::uint32_t tick = 0u;
    };
    bool ScriptLanesRun(std::uint32_t count, bool baseline) const {
        return scriptStart_ != nullptr && !baseline && count >= 4u && lanes_ > 1 && twinWorld_->Internal().isa != nullptr;
    }
    // Up to the first tick that is the candidate's own; false: it has its result already.
    bool BeginScriptLane(Worker &w, ScriptLane &lane, std::uint64_t id, std::uint32_t slot, const DeviceSample &incumbent) {
        lane.judge.emplace(*this, id, slot, false, static_cast<std::uint32_t>(lane.result->events.size()), incumbent);
        lane.tick = 0u;
        if (!lane.physics->Begin(nullptr)) {
            lane.result->status = SlotStatus::Unsupported;
            return false;
        }
        lane.physics->Read(&lane.view);
        lane.judge->Start(*lane.view.state);
        std::uint32_t same = 0u;
        const std::uint32_t most = std::min<std::uint32_t>(timelineTickCount_, static_cast<std::uint32_t>(w.trailPlaces.size()) * kTrailStride);
        while (same < most && SameTick(lane.ticks[same], trailTicks_[same])) ++same;
        const std::uint32_t places = same / kTrailStride;
        for (; lane.tick < places * kTrailStride; ++lane.tick) {
            const typename TickJudge::Verdict verdict = lane.judge->OnTick(lane.tick, w.trailViews[lane.tick]);
            if (verdict == TickJudge::Verdict::Continue) continue;
            w.sharedPrefixTicks += lane.tick + 1u;
            lane.result->status = verdict == TickJudge::Verdict::Unsupported ? SlotStatus::Unsupported : SlotStatus::Success;
            return false;
        }
        w.sharedPrefixTicks += lane.tick;
        if (places != 0u) lane.physics->Resume(*w.trailPlaces[places - 1u]);
        lane.result->status = SlotStatus::Success;
        return lane.tick < timelineTickCount_;
    }
    void RunScriptLanes(Worker &w, std::uint64_t first, std::uint32_t count, std::atomic<std::uint32_t> &next, const DeviceSample &incumbent,
                        const std::function<bool()> &cancel, std::vector<SlotResult> &slots) {
        if (w.hostCars == nullptr) {
            const auto &world = twinWorld_->Internal();
            w.batchTable = world.isa;
            w.hostCars = world.isa->newHostCars(world.isaInstance.get());
        }
        if (w.hostCars == nullptr) {   // (another collision stage: one by one)
            for (std::uint32_t slot = next++; slot < count; slot = next++) RunSlot(w, first, slot, false, incumbent, cancel, &slots[slot]);
            return;
        }
        while (w.scriptLanes.size() < static_cast<std::size_t>(kScriptLanes)) {
            auto lane = std::make_unique<ScriptLane>();
            lane->physics = std::make_unique<TwinScriptPhysics>(twinWorld_, scriptStart_, stuntsBranch_.get(), RecordedFinishEnds());
            lane->view.wheelRestPoses = w.view.wheelRestPoses;
            lane->view.otherCars = w.view.otherCars;
            lane->view.clips = w.view.clips;
            w.scriptLanes.push_back(std::move(lane));
        }
        std::uint64_t mark = Tsc();
        const auto took = [&](std::uint64_t &time) {
            const std::uint64_t now = Tsc();
            time += now - mark;
            mark = now;
        };
        if (!trailTicks_.empty()) FillTrail(w);
        took(w.times.physics);
        TwinScriptPhysics *cars[kScriptLanes];
        const ReplayControlTick *ticks[kScriptLanes] = {};
        bool works[kScriptLanes];
        const auto ends = [&](ScriptLane &lane) {
            lane.result->best = lane.judge->Best();
            lane.result = nullptr;
        };
        for (std::uint32_t round = 0u;; ++round) {
            std::uint32_t busy = 0u;
            const bool cancelled = (round & 63u) == 0u && cancel && cancel();
            for (int l = 0; l < kScriptLanes; ++l) {
                ScriptLane &lane = *w.scriptLanes[l];
                if (cancelled && lane.result != nullptr) {
                    lane.result->status = SlotStatus::Cancelled;
                    ends(lane);
                }
                while (lane.result == nullptr) {
                    const std::uint32_t slot = next < count ? next++ : count;
                    if (slot >= count) break;
                    SlotResult &result = slots[slot];
                    const bool drawn = DrawSlot(w, first + slot, false, cancel, &result);
                    mark = Tsc();
                    if (!drawn) continue;
                    BuildTicks(result.events, &lane.ticks);
                    lane.result = &result;
                    if (!BeginScriptLane(w, lane, first + slot, slot, incumbent)) ends(lane);
                    took(w.times.evaluation);
                }
                cars[l] = lane.result != nullptr ? lane.physics.get() : nullptr;
                if (cars[l] == nullptr) continue;
                ticks[l] = &lane.ticks[lane.tick];
                ++busy;
            }
            if (busy == 0u) return;
            TwinScriptPhysics::StepTogether(*w.batchTable, w.hostCars, cars, ticks, kScriptLanes, works);
            w.times.ticks += busy;
            took(w.times.physics);
            for (int l = 0; l < kScriptLanes; ++l) {
                if (cars[l] == nullptr) continue;
                ScriptLane &lane = *w.scriptLanes[l];
                if (!works[l]) {
                    lane.result->status = SlotStatus::Unsupported;
                    ends(lane);
                    continue;
                }
                lane.physics->Read(&lane.view);
                const typename TickJudge::Verdict verdict = lane.judge->OnTick(lane.tick, lane.view);
                if (verdict == TickJudge::Verdict::Unsupported) lane.result->status = SlotStatus::Unsupported;
                if (verdict != TickJudge::Verdict::Continue || ++lane.tick == timelineTickCount_) ends(lane);
            }
            took(w.times.evaluation);
        }
    }

    // The timeline that Simulate's candidates share up to their first change.
    static constexpr std::uint32_t kTrailStride = 8u;
    void BuildTrail() {
        ++trailRevision_;
        trailTicks_.clear();
        twin_search::CandidateGenerator generator(program_);
        twin_search::GeneratedCandidate baseline;
        generator.Generate(0u, true, &baseline);
        if (!baseline.active || baseline.status == twin_search::CandidateStatus::CapacityExceeded) return;
        BuildTicks(baseline.events, &trailTicks_);
        // (what all threads keep stays within half a gigabyte)
        const std::size_t perTick = sizeof(EvaluationView) + 2u * sizeof(CudaCandidatePhysicsState) + 65536u / kTrailStride;
        const std::size_t most = (std::size_t{512} << 20) / std::max(1u, threads_) / perTick;
        if (trailTicks_.size() > most) trailTicks_.resize(most);
    }
    static bool SameTick(const ReplayControlTick &a, const ReplayControlTick &b) {
        if (std::memcmp(&a.controls, &b.controls, sizeof a.controls) != 0 ||
            a.stuntsInput.lastChangeTimeMs != b.stuntsInput.lastChangeTimeMs ||
            a.scriptInputs.count != b.scriptInputs.count) return false;
        for (std::uint32_t i = 0u; i < a.scriptInputs.count; ++i) {
            if (a.scriptInputs.inputs[i].kind != b.scriptInputs.inputs[i].kind ||
                a.scriptInputs.inputs[i].value != b.scriptInputs.inputs[i].value) return false;
        }
        return true;   // (the rest is the timeline's)
    }

    // Twin mode: the worker's batch runner, its evaluator wired to the
    // worker's current judge (L = 1 today; M10's Runner<16> later).
    bool InitTwinRunner(Worker &w, std::string *diagnostic) {
        experimental::twin::TwinBatchOptions options;
        options.stop.atFinish = false;  // the judge decides when a candidate is done
        Worker *worker = &w;
        options.evaluator = [worker](const experimental::twin::TwinLaneView &lane) {
            const std::uint64_t e0 = Tsc();
            const std::uint32_t t = worker->tickOffset + lane.tick - 1u;
            if (worker->recorder != nullptr) {
                worker->recorder->Tick(worker->controls[t], worker->ticks[t].actions.respawnAtCheckpointCount,
                                       *lane.state);
            }
            TwinPhysics::ReadState(*lane.state, lane.events, &worker->view);
            TwinPhysics::ReadControl(worker->controls[t], &worker->view);
            const TickJudge::Verdict verdict = worker->judge->OnTick(t, worker->view);
            worker->unsupported = verdict == TickJudge::Verdict::Unsupported;
            worker->times.evaluation += Tsc() - e0;
            return verdict == TickJudge::Verdict::Continue;
        };
        auto runner = experimental::twin::CreateTwinBatchRunner(twinWorld_, options);
        if (!runner) {
            if (diagnostic) *diagnostic = "twin search: batch runner: " + runner.Error().diagnostic;
            return false;
        }
        w.runner = std::move(runner).Value();
        return true;
    }

    // The baseline once, without stopping: its controls and its state and
    // events after every tick (branchAtFirstChange). A failing tick ends the
    // snapshots there; a candidate that reaches it fails the same way.
    // FOREVERVALIDATOR_TWIN_FIRST_CHANGE=1: for each baseline (the first and every promoted one), where candidates
    // first change (the tick the twin starts from; it simulates from there to the evaluation end): sampled from the
    // generator, for the whole program and for each pass alone.
    void ReportFirstChanges(const char *when) {
        static const bool on = std::getenv("FOREVERVALIDATOR_TWIN_FIRST_CHANGE") != nullptr;
        if (!on || snapControls_.empty()) return;
        const std::uint32_t ticks = timelineTickCount_;
        auto sample = [&](const twin_search::MutationProgram &program, const char *name) {
            twin_search::CandidateGenerator generator(program);
            twin_search::GeneratedCandidate candidate;
            std::vector<experimental::twin::TwinControl> controls;
            constexpr std::uint32_t kSamples = 4096u;
            std::uint32_t inactive = 0u, histogram[10] = {};
            double firstSum = 0.0, mutationSum = 0.0;
            for (std::uint32_t k = 0; k < kSamples; ++k) {
                generator.Generate(1u + k * 7919u, false, &candidate);
                if (!candidate.active) {
                    ++inactive;
                    continue;
                }
                BuildTwinControls(candidate.events, &controls);
                const std::uint32_t same = static_cast<std::uint32_t>(std::min(controls.size(), snapControls_.size()));
                std::uint32_t first = 0u;
                while (first < same && controls[first] == snapControls_[first]) ++first;
                firstSum += first;
                mutationSum += candidate.mutationCount;
                ++histogram[std::min<std::uint32_t>(9u, first * 10u / std::max(1u, ticks))];
            }
            const std::uint32_t active = kSamples - inactive;
            std::string bins;
            for (std::uint32_t b = 0; b < 10; ++b) bins += " " + std::to_string(histogram[b] * 100u / std::max(1u, active));
            std::fprintf(stderr, "twin first change (%s) %s: mean tick %.1f of %u (%.1f simulated), %.1f changes, "
                         "%.1f%% no change; %% per tenth:%s\n", when, name, active ? firstSum / active : 0.0, ticks,
                         active ? ticks - firstSum / active : 0.0, active ? mutationSum / active : 0.0,
                         100.0 * inactive / kSamples, bins.c_str());
        };
        std::uint32_t inWindow = 0u;
        for (const CudaSearchInputEvent &event : program_.baselineInputs)
            for (const CudaSearchModifierConfiguration &modifier : program_.modifiers)
                if (event.timeMs >= modifier.window.minimumTimeMs && event.timeMs <= modifier.window.maximumTimeMs) {
                    ++inWindow;
                    break;
                }
        std::fprintf(stderr, "twin first change (%s): baseline %zu events, %u in the passes' windows\n", when,
                     program_.baselineInputs.size(), inWindow);
        sample(program_, "all passes");
        // Shared beginnings: two candidates can share the simulation of tick t only when their controls match on every tick
        // up to t, so one batch's least work is its number of distinct control prefixes (from each candidate's first
        // change; before it, the baseline's snapshots). Exact duplicates fall out of the same count.
        {
            twin_search::CandidateGenerator generator(program_);
            twin_search::GeneratedCandidate candidate;
            std::vector<experimental::twin::TwinControl> controls;
            const std::uint32_t batch = std::max(1u, config_.maximumBatchSize);
            std::uint64_t simulated = 0u;
            std::unordered_set<std::uint64_t> prefixes, finals;
            prefixes.reserve(static_cast<std::size_t>(batch) * 32u);
            std::vector<std::uint64_t> baseHash(snapControls_.size() + 1u, 0x9e3779b97f4a7c15ull);
            auto mix = [](std::uint64_t h, std::uint64_t v) {
                h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                h *= 0xff51afd7ed558ccdull;
                return h ^ (h >> 33);
            };
            for (std::size_t t = 0; t < snapControls_.size(); ++t) baseHash[t + 1] = mix(baseHash[t], snapControls_[t]);
            std::uint32_t active = 0u;
            for (std::uint32_t k = 0; k < batch; ++k) {
                generator.Generate(1000000u + k, false, &candidate);
                if (!candidate.active) continue;
                ++active;
                BuildTwinControls(candidate.events, &controls);
                const std::uint32_t same = static_cast<std::uint32_t>(std::min(controls.size(), snapControls_.size()));
                std::uint32_t first = 0u;
                while (first < same && controls[first] == snapControls_[first]) ++first;
                std::uint64_t h = baseHash[first];
                for (std::uint32_t t = first; t < controls.size(); ++t) {
                    h = mix(h, controls[t]);
                    prefixes.insert(mix(h, t));
                }
                simulated += controls.size() - first;
                finals.insert(h);
            }
            std::fprintf(stderr, "twin first change (%s) shared beginnings: a batch of %u (%u changed): %llu ticks simulated, "
                         "%zu distinct prefixes (%.2fx less work); %.1f%% exact duplicates\n", when, batch, active,
                         static_cast<unsigned long long>(simulated), prefixes.size(),
                         prefixes.empty() ? 0.0 : double(simulated) / double(prefixes.size()),
                         active ? 100.0 * (active - finals.size()) / active : 0.0);
        }
        for (std::size_t pass = 0; pass < program_.modifiers.size(); ++pass) {
            twin_search::MutationProgram one = program_;
            one.modifiers = {program_.modifiers[pass]};
            const std::string name = "pass " + std::to_string(pass) + " (kind " +
                                     std::to_string(static_cast<int>(program_.modifiers[pass].kind)) + ")";
            sample(one, name.c_str());
        }
    }

    bool BuildSnapshots(std::string *diagnostic) {
        twin_search::CandidateGenerator generator(program_);
        twin_search::GeneratedCandidate baseline;
        generator.Generate(0u, true, &baseline);
        if (!baseline.active || baseline.status == twin_search::CandidateStatus::CapacityExceeded) return true;
        std::vector<ReplayControlTick> ticks;
        BuildTicks(baseline.events, &ticks);
        experimental::twin::TwinCandidate c;
        c.id = 0u;
        c.start = twinBranch_;
        c.controls.resize(ticks.size());
        for (std::size_t t = 0; t < ticks.size(); ++t) c.controls[t] = TwinPhysics::ToTwinControl(ticks[t]);
        snapStates_.clear();
        snapEvents_.clear();
        snapStates_.reserve(ticks.size());
        snapEvents_.reserve(ticks.size());
        SearchRecorder *recorder = recorder_.get();
        if (recorder) recorder->Begin(c.id, c.start);
        experimental::twin::TwinBatchOptions options;
        options.stop.atFinish = false;
        options.evaluator = [&](const experimental::twin::TwinLaneView &lane) {
            const std::uint32_t t = lane.tick - 1u;
            if (recorder) recorder->Tick(c.controls[t], ticks[t].actions.respawnAtCheckpointCount, *lane.state);
            snapStates_.push_back(*lane.state);
            snapEvents_.push_back(*lane.events);
            return true;
        };
        auto runner = experimental::twin::CreateTwinBatchRunner(twinWorld_, options);
        if (!runner) {
            if (diagnostic) *diagnostic = "twin search: snapshot runner: " + runner.Error().diagnostic;
            return false;
        }
        std::vector<experimental::twin::TwinCandidateResult> results;
        runner.Value()->Run({c}, &results);
        if (recorder) recorder->End();
        snapControls_ = std::move(c.controls);
        return true;
    }

    // One candidate on the twin. FOREVERVALIDATOR_TWIN_SEARCH_CHECK=1 (debug):
    // every candidate that started past the branch is run again from the
    // branch, and a different sample or status is counted (printed at the end).
    SlotStatus SimulateTwin(Worker &w, std::uint64_t candidateId, std::uint32_t slot, bool baseline,
                            std::uint32_t eventCount, const DeviceSample &incumbent, DeviceSample *out) {
        std::uint32_t first = 0u;
        const SlotStatus status = SimulateTwinOnce(w, candidateId, slot, baseline, eventCount, incumbent, true, out, &first);
        if (checkBranching_ && first > 0u) {
            SearchRecorder *recorder = w.recorder;
            w.recorder = nullptr;
            const std::uint64_t ticks = w.times.ticks;
            DeviceSample again{};
            std::uint32_t none = 0u;
            const SlotStatus st = SimulateTwinOnce(w, candidateId, slot, baseline, eventCount, incumbent, false, &again, &none);
            w.times.ticks = ticks;
            w.recorder = recorder;
            const bool same = st == status && again.valid == out->valid && again.score == out->score &&
                              again.timeMs == out->timeMs && again.detail0 == out->detail0 &&
                              again.detail1 == out->detail1 && again.evaluationTick == out->evaluationTick &&
                              again.preciseFinish == out->preciseFinish && again.logicalOrder == out->logicalOrder;
            ++checked_;
            if (!same) {
                ++checkDifferent_;
                std::fprintf(stderr, "twin search check: candidate %llu (first change at tick %u) differs from the "
                             "branch run (score %.9g vs %.9g, tick %u vs %u)\n",
                             static_cast<unsigned long long>(candidateId), first, out->score, again.score,
                             out->evaluationTick, again.evaluationTick);
            }
        }
        return status;
    }

    SlotStatus SimulateTwinOnce(Worker &w, std::uint64_t candidateId, std::uint32_t slot, bool baseline,
                                std::uint32_t eventCount, const DeviceSample &incumbent, bool shared, DeviceSample *out,
                                std::uint32_t *firstOut,
                                std::vector<CudaSearchScoringReading> *scoringReadings = nullptr) {
        TickJudge judge(*this, candidateId, slot, baseline, eventCount, incumbent, scoringReadings);
        const std::uint32_t tickCount = static_cast<std::uint32_t>(w.ticks.size());
        w.controls.resize(tickCount);
        for (std::uint32_t t = 0; t < tickCount; ++t) w.controls[t] = TwinPhysics::ToTwinControl(w.ticks[t]);
        TwinPhysics::ReadState(twinBranch_, nullptr, &w.view);
        judge.Start(*w.view.state);
        // The shared prefix: ticks before the first changed control, judged on the baseline's snapshots.
        std::uint32_t first = 0u;
        if (shared && !snapControls_.empty()) {
            const std::uint32_t same = static_cast<std::uint32_t>(
                    std::min<std::size_t>({w.controls.size(), snapControls_.size(), snapStates_.size()}));
            while (first < same && w.controls[first] == snapControls_[first]) ++first;
        }
        *firstOut = first;
        const std::uint64_t p0 = Tsc();
        for (std::uint32_t t = 0; t < first; ++t) {
            TwinPhysics::ReadState(snapStates_[t], &snapEvents_[t], &w.view);
            TwinPhysics::ReadControl(snapControls_[t], &w.view);
            const TickJudge::Verdict verdict = judge.OnTick(t, w.view);
            if (verdict != TickJudge::Verdict::Continue) {
                w.sharedPrefixTicks += t + 1u;
                w.times.evaluation += Tsc() - p0;
                *out = judge.Best();
                return verdict == TickJudge::Verdict::Unsupported ? SlotStatus::Unsupported : SlotStatus::Success;
            }
        }
        w.sharedPrefixTicks += first;
        w.times.evaluation += Tsc() - p0;
        if (first == tickCount) {
            *out = judge.Best();
            return SlotStatus::Success;
        }
        experimental::twin::TwinCandidate &candidate = w.queue[0];
        candidate.id = candidateId;
        candidate.start = first == 0u ? twinBranch_ : snapStates_[first - 1u];
        candidate.controls.assign(w.controls.begin() + first, w.controls.end());
        w.tickOffset = first;
        w.judge = &judge;
        w.unsupported = false;
        if (w.recorder) w.recorder->Begin(candidateId, candidate.start);
        const std::uint64_t evaluationBefore = w.times.evaluation;
        const std::uint64_t t0 = Tsc();
        const experimental::twin::TwinStatus status = w.runner->Run(w.queue, &w.results);
        // The runner's time minus the evaluator's share (timed inside it).
        w.times.physics += (Tsc() - t0) - (w.times.evaluation - evaluationBefore);
        w.times.ticks += w.results.empty() ? 0u : w.results[0].ticks;
        if (w.recorder) w.recorder->End();
        w.judge = nullptr;
        w.tickOffset = 0u;
        *out = judge.Best();
        if (w.unsupported || (status != experimental::twin::TwinStatus::Ok &&
                              status != experimental::twin::TwinStatus::Stopped)) {
            return SlotStatus::Unsupported;
        }
        return SlotStatus::Success;
    }

    // The candidate itself; false: there is nothing to simulate.
    bool DrawSlot(Worker &w, std::uint64_t id, bool baseline, const std::function<bool()> &cancel, SlotResult *r) {
        const std::uint64_t g0 = Tsc();
        if (cancel && cancel()) {
            r->status = SlotStatus::Cancelled;
            r->active = false;
            return false;
        }
        w.generator.Generate(id, baseline, &w.candidate);
        r->mutationCount = w.candidate.mutationCount;
        r->active = w.candidate.active;
        r->events = w.candidate.events;
        if (w.candidate.status == twin_search::CandidateStatus::CapacityExceeded) {
            r->status = SlotStatus::CapacityExceeded;
            r->active = false;
        }
        w.times.generation += Tsc() - g0;
        return r->active;
    }

    void RunSlot(Worker &w, std::uint64_t first, std::uint32_t slot, bool baseline, const DeviceSample &incumbent,
                 const std::function<bool()> &cancel, SlotResult *r) {
        const std::uint64_t id = first + slot;
        if (!DrawSlot(w, id, baseline, cancel, r)) return;
        const std::uint64_t g1 = Tsc();
        BuildTicks(r->events, &w.ticks);
        w.times.evaluation += Tsc() - g1;
        const std::uint32_t eventCount = static_cast<std::uint32_t>(r->events.size());
        r->status = twinWorld_ && !OneByOne()
                ? SimulateTwin(w, id, slot, baseline, eventCount, incumbent, &r->best)
                : Simulate(w, id, slot, baseline, eventCount, incumbent, cancel, &r->best);
    }

    // ---- the batch path ------------------------------------------------------------------------
    // The shared prefix judged once per batch: one judge over the baseline's snapshots (the batch's incumbent), its
    // state (without identity) after every tick until its first verdict other than Continue. A candidate's judge
    // after its first t ticks is that state with the candidate's identity (the samples depend on the trajectory
    // only; within a candidate the event count never decides), so PrepareSlot takes it instead of judging again.
    void BuildPrefix(bool baseline, const DeviceSample &incumbent) {
        prefix_.clear();
        prefixHistory_.reset();
        prefixStop_ = std::numeric_limits<std::uint32_t>::max();
        prefixStopVerdict_ = TickJudge::Verdict::Continue;
        if (snapControls_.empty() || perCandidatePrefix_) return;
        const std::size_t n = std::min(snapControls_.size(), snapStates_.size());
        prefix_.reserve(n);
        TickJudge judge(*this, 0u, 0u, baseline, 0u, incumbent);
        auto histories = std::make_shared<PrefixHistory>();
        histories->words = TemporalWords();
        histories->ticks.reserve(n * histories->words);
        EvaluationView view;
        view.wheelRestPoses = config_.evaluator.wheelShapeRestPoses;
        view.otherCars = config_.evaluator.otherCars;
        view.clips = Clips();
        view.moreSlots = MoreSlots();
        TwinPhysics::ReadState(twinBranch_, nullptr, &view);
        judge.Start(*view.state);
        for (std::uint32_t t = 0; t < n; ++t) {
            TwinPhysics::ReadState(snapStates_[t], &snapEvents_[t], &view);
            TwinPhysics::ReadControl(snapControls_[t], &view);
            const TickJudge::Verdict verdict = judge.OnTick(t, view);
            prefix_.emplace_back();
            judge.Export(&prefix_.back());
            judge.AppendHistory(&histories->ticks);
            if (verdict != TickJudge::Verdict::Continue) {
                prefixStop_ = t;
                prefixStopVerdict_ = verdict;
                break;
            }
        }
        if (histories->words != 0u) prefixHistory_ = std::move(histories);
    }

    // (A) one slot: generation, controls, the shared prefix judged on the baseline's snapshots
    // (as RunSlot + SimulateTwinOnce up to the runner).
    void PrepareSlot(Worker &w, std::uint64_t first, std::uint32_t slot, bool baseline, const DeviceSample &incumbent,
                     const std::function<bool()> &cancel, SlotResult *r, SlotWork *sw) {
        const std::uint64_t id = first + slot;
        const std::uint64_t g0 = Tsc();
        if (cancel && cancel()) {
            r->status = SlotStatus::Cancelled;
            r->active = false;
            return;
        }
        w.generator.Generate(id, baseline, &w.candidate);
        r->mutationCount = w.candidate.mutationCount;
        r->active = w.candidate.active;
        r->events = w.candidate.events;
        if (w.candidate.status == twin_search::CandidateStatus::CapacityExceeded) {
            r->status = SlotStatus::CapacityExceeded;
            r->active = false;
        }
        const std::uint64_t g1 = Tsc();
        w.times.generation += g1 - g0;
        if (!r->active) return;
        BuildTwinControls(r->events, &sw->controls, stuntsBranch_ ? &sw->stuntInputs : nullptr,
                          scriptStart_ ? &sw->scriptInputs : nullptr);
        const std::uint32_t eventCount = static_cast<std::uint32_t>(r->events.size());
        sw->judge.emplace(*this, id, slot, baseline, eventCount, incumbent);
        TickJudge &judge = *sw->judge;
        const std::uint32_t tickCount = static_cast<std::uint32_t>(sw->controls.size());
        if (scriptStart_) {   // (twinBranch_ has the clock alone)
            std::string diagnostic;
            if (!w.physics->Begin(&diagnostic)) {
                r->status = SlotStatus::Unsupported;
                return;
            }
            w.physics->Read(&w.view);
        } else {
            TwinPhysics::ReadState(twinBranch_, nullptr, &w.view);
        }
        judge.Start(*w.view.state);
        std::uint32_t firstChange = 0u;
        if (!snapControls_.empty()) {
            const std::uint32_t same = static_cast<std::uint32_t>(
                    std::min({sw->controls.size(), snapControls_.size(), snapStates_.size()}));
            while (firstChange < same && sw->controls[firstChange] == snapControls_[firstChange]) ++firstChange;
        }
        // the shared prefix's judge: the batch's baseline judge after tick firstChange - 1 (BuildPrefix), or where
        // it stopped
        if (firstChange > 0u && perCandidatePrefix_) {
            // the candidate's own judge over the prefix (its programs read the iteration)
            for (std::uint32_t t = 0; t < firstChange; ++t) {
                TwinPhysics::ReadState(snapStates_[t], &snapEvents_[t], &w.view);
                TwinPhysics::ReadControl(snapControls_[t], &w.view);
                const TickJudge::Verdict verdict = judge.OnTick(t, w.view);
                if (verdict != TickJudge::Verdict::Continue) {
                    w.sharedPrefixTicks += t + 1u;
                    w.times.evaluation += Tsc() - g1;
                    r->best = judge.Best();
                    r->status = verdict == TickJudge::Verdict::Unsupported ? SlotStatus::Unsupported : SlotStatus::Success;
                    return;
                }
            }
        } else if (firstChange > 0u) {
            if (prefixStop_ < firstChange) {
                judge.Import(prefix_[prefixStop_]);
                w.sharedPrefixTicks += prefixStop_ + 1u;
                w.times.evaluation += Tsc() - g1;
                r->best = judge.Best();
                r->status = prefixStopVerdict_ == TickJudge::Verdict::Unsupported ? SlotStatus::Unsupported : SlotStatus::Success;
                return;
            }
            judge.Import(prefix_[firstChange - 1u]);
            judge.ContinueHistory(prefixHistory_, firstChange - 1u);
        }
        w.sharedPrefixTicks += firstChange;
        w.times.evaluation += Tsc() - g1;
        if (firstChange == tickCount) {
            r->best = judge.Best();
            r->status = SlotStatus::Success;
            return;
        }
        sw->first = firstChange;
        sw->physics = true;
    }

    // (B) the slots that need the runner: duplicates folded onto their first occurrence, the rest
    // longest first (ties in slot order). Order and folding change no result.
    // [lo, hi): a range of `work` (the GPU path's chunks); indices stay those of `work`.
    std::vector<std::uint32_t> PhysicsJobs(std::vector<SlotWork> &work, std::uint32_t lo = 0u,
                                           std::uint32_t hi = std::numeric_limits<std::uint32_t>::max()) const {
        std::vector<std::uint32_t> jobs;
        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> seen;
        hi = std::min<std::uint32_t>(hi, static_cast<std::uint32_t>(work.size()));
        for (std::uint32_t slot = lo; slot < hi; ++slot) {
            SlotWork &sw = work[slot];
            if (!sw.physics) continue;
            if (dedupe_ && config_.scoringReadFields.empty()) {
                std::uint64_t h = 1469598103934665603ull ^ sw.first;
                for (std::size_t t = sw.first; t < sw.controls.size(); ++t) {
                    h ^= sw.controls[t];
                    h *= 1099511628211ull;
                }
                std::vector<std::uint32_t> &bucket = seen[h];
                bool folded = false;
                for (const std::uint32_t o : bucket) {
                    const SlotWork &ow = work[o];
                    if (ow.first == sw.first && ow.controls.size() == sw.controls.size() &&
                        std::equal(sw.controls.begin() + sw.first, sw.controls.end(), ow.controls.begin() + ow.first)) {
                        sw.original = o;
                        work[o].keepViews = true;
                        folded = true;
                        break;
                    }
                }
                if (folded) continue;
                bucket.push_back(slot);
            }
            jobs.push_back(slot);
        }
        if (longestFirst_) {
            std::stable_sort(jobs.begin(), jobs.end(), [&](std::uint32_t a, std::uint32_t b) {
                return work[a].controls.size() - work[a].first > work[b].controls.size() - work[b].first;
            });
        }
        return jobs;
    }

    // (C) the jobs, dealt round robin over the workers in longest-first order; a worker whose own
    // share is done takes the next job of another's (so small batches spread over every worker).
    struct JobDeal {
        std::vector<std::vector<std::uint32_t>> lists;
        std::unique_ptr<std::atomic<std::size_t>[]> heads;
        JobDeal(const std::vector<std::uint32_t> &jobs, std::uint32_t workers)
            : lists(workers), heads(new std::atomic<std::size_t>[workers]) {
            for (std::size_t i = 0; i < jobs.size(); ++i) lists[i % workers].push_back(jobs[i]);
            for (std::uint32_t t = 0; t < workers; ++t) heads[t] = 0u;
        }
        bool Take(std::uint32_t worker, std::uint32_t *slot) {
            const std::uint32_t n = static_cast<std::uint32_t>(lists.size());
            for (std::uint32_t v = 0; v < n; ++v) {
                const std::uint32_t t = (worker + v) % n;
                if (heads[t].load(std::memory_order_relaxed) >= lists[t].size()) continue;
                const std::size_t i = heads[t]++;
                if (i < lists[t].size()) {
                    *slot = lists[t][i];
                    return true;
                }
            }
            return false;
        }
    };

    // The judge after one simulated tick of slot `sw` (the runner's evaluator, and the serial path's).
    static bool JudgeTick(SlotWork &sw, Worker &w, const tw::isa::BatchTick &tick) {
        TwinPhysics::ReadTick(tick, &w.view);
        TwinPhysics::ReadControl(sw.controls[sw.first + tick.tick], &w.view);
        const TickJudge::Verdict verdict = sw.judge->OnTick(sw.first + tick.tick, w.view);
        if (sw.keepViews) sw.views.push_back(tick);
        sw.unsupported = verdict == TickJudge::Verdict::Unsupported;
        return verdict == TickJudge::Verdict::Continue;
    }

    struct RunnerContext {   // work index i is slot base + i
        TwinSearchExecutorImpl *e;
        Worker *w;
        std::uint32_t worker;
        std::uint32_t base;
        std::vector<SlotResult> *slots;
        std::vector<SlotWork> *work;
        JobDeal *deal;
        const std::function<bool()> *cancel;
        std::uint64_t evaluationTsc = 0u;

        // The next job of this worker, or false; a cancelled job is marked and skipped.
        bool Take(std::uint32_t *slot) {
            while (deal->Take(worker, slot)) {
                if (*cancel && (*cancel)()) {
                    SlotResult &r = (*slots)[base + *slot];
                    r.status = SlotStatus::Cancelled;
                    r.active = false;
                    continue;
                }
                return true;
            }
            return false;
        }
        const tw::model::TwinState *Start(const SlotWork &sw) const {
            const experimental::twin::TwinState &start = sw.first == 0u ? e->twinBranch_ : e->snapStates_[sw.first - 1u];
            return reinterpret_cast<const tw::model::TwinState *>(start.bytes);
        }
        static bool Next(void *u, tw::isa::BatchJob *job) {
            RunnerContext &c = *static_cast<RunnerContext *>(u);
            std::uint32_t slot = 0u;
            if (!c.Take(&slot)) return false;
            const SlotWork &sw = (*c.work)[slot];
            job->id = slot;
            job->start = c.Start(sw);
            job->controls = sw.controls.data() + sw.first;
            job->ticks = static_cast<std::uint32_t>(sw.controls.size()) - sw.first;
            return true;
        }
        static bool Evaluate(void *u, const tw::isa::BatchTick &tick) {
            RunnerContext &c = *static_cast<RunnerContext *>(u);
            const std::uint64_t e0 = Tsc();
            const bool go = JudgeTick((*c.work)[static_cast<std::size_t>(tick.id)], *c.w, tick);
            c.evaluationTsc += Tsc() - e0;
            return go;
        }
        static void Done(void *u, std::uint64_t id, std::uint32_t ticks) {
            RunnerContext &c = *static_cast<RunnerContext *>(u);
            SlotWork &sw = (*c.work)[static_cast<std::size_t>(id)];
            SlotResult &r = (*c.slots)[c.base + static_cast<std::size_t>(id)];
            r.best = sw.judge->Best();
            r.status = sw.unsupported ? SlotStatus::Unsupported : SlotStatus::Success;
            c.w->times.ticks += ticks;
        }
    };

    // One worker's jobs: through its lane runner with at most `laneCap` in flight, or (laneCap below
    // laneMin_: the runner's per-pass bookkeeping costs more than its lanes save until most lanes
    // are busy) one at a time through the world's step with the worker's collision cache.
    void RunJobs(Worker &w, std::uint32_t worker, std::uint32_t base, std::vector<SlotResult> &slots,
                 std::vector<SlotWork> &work, JobDeal &deal, int laneCap, const std::function<bool()> &cancel) {
        const experimental::twin::TwinWorld::Impl &world = twinWorld_->Internal();
        RunnerContext c{this, &w, worker, base, &slots, &work, &deal, &cancel};
        const std::uint64_t t0 = Tsc();
        if (laneCap >= laneMin_) {
            if (w.batch == nullptr) {
                tw::isa::BatchPolicy policy;
                policy.lanes = lanes_;
                // wide forces only when most lanes take part: below ~9 of 16 the per-lane kernels
                // cost less (searchq --lane-limit, docs/twin/search-throughput.md)
                policy.forcesMinLanes = std::max(3, lanes_ / 2 + 1);
                policy.respondMinLanes = 4;
                policy.fullState = fullState_;
                w.batchTable = world.isa;
                w.batch = world.isa->newBatch(world.isaInstance.get(), policy);
                if (w.batch == nullptr) throw std::bad_alloc();
            }
            tw::isa::BatchCallbacks cb;
            cb.user = &c;
            cb.next = &RunnerContext::Next;
            cb.evaluate = &RunnerContext::Evaluate;
            cb.done = &RunnerContext::Done;
            cb.laneLimit = laneCap;
            w.batchTable->runBatch(w.batch, cb, nullptr);
        } else {
            if (!w.cache) w.cache.emplace(experimental::twin::internal::NewCollisionCache(world));
            std::uint32_t slot = 0u;
            while (c.Take(&slot)) {
                SlotWork &sw = work[slot];
                tw::model::TwinState s;
                std::memcpy(&s, c.Start(sw), sizeof s);
                tw::step::Events ev;
                tw::isa::BatchTick tick;
                tick.id = slot;
                const std::uint32_t n = static_cast<std::uint32_t>(sw.controls.size()) - sw.first;
                std::uint32_t ran = 0u;
                bool failed = false;
                for (std::uint32_t k = 0; k < n; ++k) {
                    if (experimental::twin::internal::Step(world, s, sw.controls[sw.first + k], &ev, w.cache->get()) !=
                        tw::step::Status::Ok) {
                        failed = true;
                        break;
                    }
                    ++ran;
                    tick.tick = k;
                    for (int a = 0; a < 3; ++a) tick.pos[a] = s.pos[a];
                    for (int a = 0; a < 3; ++a) tick.vel[a] = s.vel[a];
                    for (int a = 0; a < 4; ++a) tick.quat[a] = s.quat[a];
                    tick.tickMs = s.tickMs;
                    tick.raceCompleted = s.raceCompleted != 0u;
                    tick.finished = ev.finished;
                    tick.finishLowerNs = ev.finishLowerNs;
                    // A small batch uses the single-lane stepper, but its
                    // judge still needs the full post-step state when asked.
                    // As with the wide runner, only the immediate callback
                    // reads this pointer; full-state jobs are not deduped.
                    tick.cpLastSlot = ev.cpLastSlot;
                    tick.state = fullState_ ? &s : nullptr;
                    const std::uint64_t e0 = Tsc();
                    const bool go = JudgeTick(sw, w, tick);
                    c.evaluationTsc += Tsc() - e0;
                    if (!go) break;
                }
                SlotResult &r = slots[base + slot];
                r.best = sw.judge->Best();
                r.status = failed || sw.unsupported ? SlotStatus::Unsupported : SlotStatus::Success;
                w.times.ticks += ran;
            }
        }
        w.times.physics += (Tsc() - t0) - c.evaluationTsc;
        w.times.evaluation += c.evaluationTsc;
    }

    // (D) a duplicate: its own judge over its original's views (the same values, so the same
    // verdicts; its samples carry its own id, slot and event count).
    void JudgeDuplicate(Worker &w, std::uint32_t base, std::vector<SlotResult> &slots, std::vector<SlotWork> &work,
                        std::uint32_t slot) {
        SlotWork &sw = work[slot];
        SlotResult &r = slots[base + slot];
        const SlotWork &ow = work[static_cast<std::size_t>(sw.original)];
        const SlotResult &orig = slots[base + static_cast<std::size_t>(sw.original)];
        if (orig.status == SlotStatus::Cancelled) {
            r.status = SlotStatus::Cancelled;
            r.active = false;
            return;
        }
        const std::uint64_t e0 = Tsc();
        TickJudge::Verdict verdict = TickJudge::Verdict::Continue;
        for (const tw::isa::BatchTick &tick : ow.views) {
            TwinPhysics::ReadTick(tick, &w.view);
            TwinPhysics::ReadControl(ow.controls[ow.first + tick.tick], &w.view);
            verdict = sw.judge->OnTick(sw.first + tick.tick, w.view);
            if (verdict != TickJudge::Verdict::Continue) break;
        }
        r.best = sw.judge->Best();
        r.status = verdict == TickJudge::Verdict::Unsupported ? SlotStatus::Unsupported : SlotStatus::Success;
        w.times.evaluation += Tsc() - e0;
    }

    // The batch in chunks of kChunk slots (bounded memory for any batch size; duplicates are folded
    // inside a chunk).
    static constexpr std::uint32_t kChunk = 4096u;
    void RunTwinBatch(std::uint64_t first, std::uint32_t count, bool baseline, const DeviceSample &incumbent,
                      const std::function<bool()> &cancel, std::vector<SlotResult> &slots) {
        BuildPrefix(baseline, incumbent);
        std::vector<SlotWork> work;
        for (std::uint32_t base = 0u; base < count; base += kChunk) {
            const std::uint32_t n = std::min(kChunk, count - base);
            work.clear();
            work.resize(n);
            RunTwinChunk(first, base, n, baseline, incumbent, cancel, slots, work);
        }
    }

    void RunTwinChunk(std::uint64_t first, std::uint32_t base, std::uint32_t n, bool baseline, const DeviceSample &incumbent,
                      const std::function<bool()> &cancel, std::vector<SlotResult> &slots, std::vector<SlotWork> &work) {
        std::atomic<std::uint32_t> nextSlot{0u};
        const std::uint64_t a0 = Tsc();
        const bool ok = pool_->Run([&](std::uint32_t t) {
            Worker &w = *workers_[t];
            for (std::uint32_t i = nextSlot++; i < n; i = nextSlot++) {
                PrepareSlot(w, first, base + i, baseline, incumbent, cancel, &slots[base + i], &work[i]);
            }
        });
        if (!ok) throw std::bad_alloc();
        const std::uint64_t a1 = Tsc();
        const std::vector<std::uint32_t> jobs = PhysicsJobs(work);
        std::vector<std::uint64_t> workerTsc(threads_, 0u);
        if (!jobs.empty()) {
            const std::uint32_t workers = std::min<std::uint32_t>(threads_, static_cast<std::uint32_t>(jobs.size()));
            JobDeal deal(jobs, workers);
            const int perWorker = static_cast<int>((jobs.size() + workers - 1u) / workers);
            const int laneCap = std::min(lanes_, perWorker);
            if (!pool_->Run([&](std::uint32_t t) {
                    const std::uint64_t w0 = Tsc();
                    if (t < workers) RunJobs(*workers_[t], t, base, slots, work, deal, laneCap, cancel);
                    workerTsc[t] = Tsc() - w0;
                })) {
                throw std::bad_alloc();
            }
        }
        const std::uint64_t a2 = Tsc();
        if (trace_) {
            std::fprintf(stderr, "twin batch: %u slots, %zu jobs, prepare %.3f ms, physics %.3f ms (workers:", n, jobs.size(),
                         double(a1 - a0) / tscPerMs_, double(a2 - a1) / tscPerMs_);
            for (std::uint64_t v : workerTsc) std::fprintf(stderr, " %.3f", double(v) / tscPerMs_);
            std::fprintf(stderr, ")\n");
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            if (work[i].original >= 0) JudgeDuplicate(*workers_[0], base, slots, work, i);
        }
    }

    // ---- the GPU engine (FOREVERVALIDATOR_TWIN_SEARCH_ENGINE=gpu, tw_gpu_session.h SearchEngine) ----------------------
    // The batch path's phases with (C) on the device: every job one thread, from its start state (the branch or
    // the baseline snapshot before its first change), the judge after every tick with its early stop. Pose's
    // near-best ticks are re-judged here (exact); a job whose device run is not the CPU's (raw contacts past the
    // device buffer, more near-best Pose ticks than the device keeps) runs again on the CPU. Duplicates take their
    // original's result with their own identity (the same trajectory and prefix give the same samples).
#if FOREVERVALIDATOR_TWIN_GPU
    // Pose's near-best ticks judged again on the host (the device's own judge; FV's evaluator there needs none)
    bool RejudgesPose() const { return config_.evaluator.kind == CudaSearchEvaluatorKind::Pose && !gpuTargets_; }
    // Whether the candidates of a search with FV's evaluator code on the device are made there too.
    // TW_GPU_GEN_TARGETS=0 (at compile time) or FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN_TARGETS=0: on the host.
#ifndef TW_GPU_GEN_TARGETS
#define TW_GPU_GEN_TARGETS 1
#endif
    // ... and on a map with scripts, whose inputs are then made there too (their places have 28 bits).
#ifndef TW_GPU_GEN_SCRIPTS
#define TW_GPU_GEN_SCRIPTS 1
#endif
    bool GeneratesForScripts() const {
        return TW_GPU_GEN_SCRIPTS != 0 && config_.scoringReadFields.empty() &&
               static_cast<std::uint64_t>(config_.maximumBatchSize) * gpuGroup_ * program_.eventCapacity < (std::uint64_t{1u} << 26u);
    }
    bool GeneratesTargets() const {
        static const bool on = [] {
            const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN_TARGETS");
            return TW_GPU_GEN_TARGETS != 0 && (v == nullptr || std::strcmp(v, "0") != 0);
        }();
        return on && (!scriptStart_ || GeneratesForScripts());
    }
    // The per-candidate work on the device for the current program, baseline and snapshots; engine: the GPU engine's job
    // sets and buffers too (at InitGpu; a promoted baseline keeps them).
    bool InitDeviceGeneration(bool engine, std::string *error) {
        const CudaSearchEvaluatorKind kind = config_.evaluator.kind;
        std::vector<std::uint32_t> actionBits(timelineTickCount_);
        for (std::uint32_t t = 0; t < timelineTickCount_; ++t) {
            actionBits[t] = TwinPhysics::ToTwinControl(ReplayVehicleControlState{}, source_.timeline[source_.branchCursor + t].actions);
        }
        // (programs that read the iteration: every candidate runs from the branch, no prefix is judged once for all)
        const std::uint32_t snapCount = snapControls_.empty() || perCandidatePrefix_ || stuntsBranch_ ? 0u
                                                              : static_cast<std::uint32_t>(std::min(snapControls_.size(), snapStates_.size()));
        DeviceSample none{};
        TickJudge fresh(*this, 0u, 0u, false, 0u, none);
        EvaluationView view;
        view.wheelRestPoses = config_.evaluator.wheelShapeRestPoses;
        view.otherCars = config_.evaluator.otherCars;
        view.clips = Clips();
        view.moreSlots = MoreSlots();
        if (scriptStart_) {
            TwinScriptPhysics physics(twinWorld_, scriptStart_, nullptr, RecordedFinishEnds());
            if (!physics.Begin(error)) return false;
            physics.Read(&view);
        } else {
            TwinPhysics::ReadState(twinBranch_, nullptr, &view);
        }
        tw::gpu::JudgeState initial;
        fresh.Start(*view.state);
        fresh.Export(&initial);
        // a job set per batch in flight: this one and those run ahead (2 at least: a batch's chunks alternate)
        const int sets = std::max(2, static_cast<int>(gpuAhead_ ? gpuDepth_ : 0u) + 1);
        // a Stunts map: what the ticks of every attempt share, and the keys' times at the branch
        const auto setStunts = [&](twin_search::DeviceGeneration &g) {
            if (!stuntsBranch_) return true;
            std::vector<tw::stunts::TickInputs> shared(timelineTickCount_);
            for (std::uint32_t t = 0u; t < timelineTickCount_; ++t) {
                shared[t] = ToStuntInputs(source_.timeline[source_.branchCursor + t], ReplayStuntInputState{});
                if (!RecordedFinishEnds()) shared[t].recordedFinish = false;
            }
            const ReplayStuntInputState keys = StuntsFromState(program_.mutableBoundaryControls, config_.prestartDurationMs);
            return g.SetStunts(shared.data(), ToStuntInputs(ReplayControlTick{}, keys).inputLastChangeTimeMs, config_.prestartDurationMs, error);
        };
        if (!engine && gpuGen_) {   // a promoted baseline: the generator's buffers stay
            if (!gpuGen_->Rebase(program_, config_.branchTimeMs, actionBits.data(), timelineTickCount_, snapControls_.data(), snapCount,
                                 initial, error) ||
                !setStunts(*gpuGen_)) {
                return false;
            }
        } else {
            auto g = std::make_unique<twin_search::DeviceGeneration>();
            if (!g->Init(program_, config_.branchTimeMs, actionBits.data(), timelineTickCount_, snapControls_.data(), snapCount, initial,
                         RejudgesPose(), error) ||
                !setStunts(*g)) {
                return false;
            }
            gpuGen_ = std::move(g);
            if (scriptStart_) gpuGen_->SetScripts();
            if (perCandidatePrefix_) gpuGen_->SetAllRun();
            if (gpuTargets_ && kind == CudaSearchEvaluatorKind::Scripted) {
                gpuGen_->SetObjectives(config_.evaluator.scriptedObjectiveCount, MoreWords(), TemporalWords());
                gpu_->SetScripted();
            }
            if (engine && !gpu_->SetSets(sets, error)) return false;
            gpuGen_->SetSets(sets);
        }
        // every set's buffers now (allocation synchronizes the device and is slow: not in the first batch), for a group of
        // batches in one chunk
        const std::uint32_t group = gpuAhead_ && kind != CudaSearchEvaluatorKind::FinishTime ? gpuGroup_ : 1u;
        const std::uint64_t groupSlots = static_cast<std::uint64_t>(config_.maximumBatchSize) * group;
        if (stuntsBranch_ && engine) {   // an attempt's points take 4 KB: batches past the memory for them in parts
            const std::size_t slots = gpu_->MaximumStuntSlots(sets);
            if (slots < groupSlots) gpuChunk_ = static_cast<std::uint32_t>(gpuChunk_ == 0u ? slots : std::min<std::size_t>(slots, gpuChunk_));
        }
        const std::uint32_t most = static_cast<std::uint32_t>(std::max<std::uint64_t>(
                1u, std::min<std::uint64_t>(gpuChunk_ == 0u ? groupSlots : std::min<std::uint64_t>(gpuChunk_, groupSlots), groupSlots)));
        if (!gpuGen_->Reserve(most, error) || (engine && !gpu_->ReserveJobs(most, error))) return false;
        if (trace_) {
            std::fprintf(stderr, "twin gpu device generation: %u slots, capacity %u events (%zu baseline), %u ticks, %u generator threads, "
                         "%d job sets of %.1f MB (generation) + %.1f MB (lanes, results), %u groups of %u batches run ahead\n", most,
                         program_.eventCapacity, program_.baselineInputs.size(), timelineTickCount_, gpuGen_->GeneratorThreads(), sets,
                         double(gpuGen_->SetBytes()) / 1048576.0, double(gpu_->SetBytes()) / 1048576.0, gpuAhead_ ? gpuDepth_ : 0u, group);
        }
        return true;
    }
#endif

    bool InitGpu(std::string *diagnostic) {
        const char *engine = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_ENGINE");
        if (engine != nullptr && std::strcmp(engine, "cpu") == 0) {
            if (stuntsBranch_ && source_.options.gpu) {
                if (diagnostic) *diagnostic = "twin search: the selected native device route was overridden to CPU";
                return false;
            }
            return true; // other evaluators retain their deliberate CPU override
        }
        if (!source_.options.gpu && (engine == nullptr || std::strcmp(engine, "gpu") != 0)) return true;
#if FOREVERVALIDATOR_TWIN_GPU
        auto fail = [&](std::string message) {
            if (diagnostic) *diagnostic = "twin search (gpu): " + message;
            return false;
        };
        const CudaSearchEvaluatorKind kind = config_.evaluator.kind;
        // the device's hand-written judge: velocity, point, pose, volume entry, stunt points, finish time; the rest with FV's
        // evaluator code (tw_gpu_judge.cuh), on the host-built jobs
        // The old fast Pose judge only returns near-best pose snapshots.
        // The qualified secondary needs the complete per-tick device judge
        // (including velocity) and exactly the same ordering as CUDA/HIP.
        const bool poseSecondary = kind == CudaSearchEvaluatorKind::Pose &&
                (config_.evaluator.optionFlags & experimental::pose_secondary::kModeMask) != 0u;
        gpuTargets_ = stuntsBranch_ || scriptStart_ || fullState_ || poseSecondary || !config_.scoringReadFields.empty() ||
                      (config_.evaluator.optionFlags & CudaSearchEntrySpeed) != 0u ||
                      (kind != CudaSearchEvaluatorKind::Velocity && kind != CudaSearchEvaluatorKind::Point &&
                       kind != CudaSearchEvaluatorKind::Pose && kind != CudaSearchEvaluatorKind::VolumeEntry &&
                       kind != CudaSearchEvaluatorKind::StuntPoints && kind != CudaSearchEvaluatorKind::FinishTime);
        const char *schedule = std::getenv("FOREVERVALIDATOR_TWIN_GPU_SCHEDULE");
        if (gpuTargets_ && !stuntsBranch_ && schedule != nullptr && std::strcmp(schedule, "tick") == 0) {
            // (the tick schedule has no tick events; never another engine than the one asked for)
            return fail("this target needs the grouped lane schedule");
        }
        const experimental::twin::TwinWorld::Impl &world = twinWorld_->Internal();
        if (!world.packs || !world.packs->useC || world.packs->collisionName != "c" || world.packs->collisionAtlas ||
            world.model.policy != tw::step::Policy::FvSubsteps || world.model.policyConfig != nullptr) {
            return fail("the GPU runs collision stage c on policy fv only");
        }
        std::vector<tw::model::TwinState> starts;
        starts.reserve(1u + snapStates_.size());
        starts.push_back(experimental::twin::internal::ToModel(twinBranch_));
        for (const experimental::twin::TwinState &s : snapStates_) starts.push_back(experimental::twin::internal::ToModel(s));
        std::string error;
        auto engine_ = std::make_unique<tw::gpu::SearchEngine>();
        const tw::fv::TwinWorldPacks &p = *world.packs;
        const std::shared_ptr<const tw::gpu::HostWorld> hostWorld = GpuHostWorld(twinWorld_, p, &error);
        if (!hostWorld) return fail(error);
        SetupStage("gpu world");
        std::vector<CudaControlTick> scriptTicks;
        tw::gpu::HostScripts scripts;
        if (scriptStart_) ShareScripts(&scriptTicks, &scripts);
        if (!engine_->Init(*world.model.car, world.model.water, *world.model.race, p.view, p.shapes, starts.data(), starts.size(),
                           &error, hostWorld.get(), world.model.clips, scriptStart_ ? &scripts : nullptr)) {
            return fail(error);
        }
        SetupStage("gpu engine");
        gpu_ = std::move(engine_);
        if (gpuTargets_) {
            if (gpu_->TargetBytes() != sizeof(CudaSearchEvaluatorConfiguration)) {
                gpu_.reset();
                return fail("the device's evaluator configuration is not the host's");
            }
            const std::vector<CudaSearchConditionInstruction> none;
            const std::vector<CudaSearchConditionInstruction> &condition = config_.condition ? config_.condition->instructions : none;
            if (!gpu_->SetTargets(&config_.evaluator, sizeof config_.evaluator, TriggerTables(),
                                  offsetof(CudaSearchEvaluatorConfiguration, aroundWalls), aroundWalls_,
                                  aroundWalls_ != nullptr ? config_.aroundWallsTables.size() : 0u, condition.data(),
                                  sizeof(CudaSearchConditionInstruction) * condition.size(), &error)) {
                gpu_.reset();
                return fail(error);
            }
        }
        if (gpuTargets_) gpu_->SetTemporal(TemporalWords());
        if (gpuTargets_ && MoreWords() != 0u) gpu_->KeepHistories();
        if (stuntsBranch_ && !gpu_->SetStuntSeed(*stuntsBranch_, &error)) {
            gpu_.reset();
            return fail(error);
        }
        if (const char *order = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_ORDER"); order != nullptr && std::strcmp(order, "length") == 0) {
            gpuLexOrder_ = false;
        }
        if (const char *ahead = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_AHEAD"); ahead != nullptr && *ahead != '\0') {
            const unsigned long n = std::strtoul(ahead, nullptr, 10);
            gpuAhead_ = n != 0u;
            gpuDepth_ = static_cast<std::uint32_t>(std::min<unsigned long>(
                    std::max<unsigned long>(n, 1u), static_cast<unsigned long>(tw::gpu::SearchEngine::kMaxSets - 1)));
        }
        if (const char *follow = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_FOLLOW"); follow != nullptr && std::strcmp(follow, "1") == 0) {
            gpuFollow_ = true;
        } else if (follow != nullptr && std::strcmp(follow, "taken") == 0) {
            gpuFollowTaken_ = true;
        }
        if (const char *group = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_GROUP"); group != nullptr && *group != '\0') {
            gpuGroup_ = std::max(1u, std::min(16u, static_cast<std::uint32_t>(std::strtoul(group, nullptr, 10))));
        }
        if (const char *rerun = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_RERUN"); rerun != nullptr && std::strcmp(rerun, "1") == 0) {
            gpuRerunAll_ = true;
        }
        if (const char *chunk = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_CHUNK"); chunk != nullptr && *chunk != '\0') {
            gpuChunk_ = static_cast<std::uint32_t>(std::strtoul(chunk, nullptr, 10));
        }
        // (around walls a batch may have to run again with more of the tables' corners: none ahead of it)
        if (aroundWalls_ != nullptr) gpuAhead_ = false;
        // the per-candidate host work on the device (twin_search_device.cu; FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN=host: on the
        // session's threads, as round 1)
        const char *gen = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN");
        if ((!gpuTargets_ || GeneratesTargets()) && (gen == nullptr || std::strcmp(gen, "host") != 0) &&
            (schedule == nullptr || std::strcmp(schedule, "tick") != 0)) {
            if (!InitDeviceGeneration(true, &error)) return fail(error);
            SetupStage("gpu generation");
        }
        return true;
#else
        return diagnostic ? (*diagnostic = "twin search: built without the GPU engine", false) : false;
#endif
    }

#if FOREVERVALIDATOR_TWIN_GPU
    void ShareScripts(std::vector<CudaControlTick> *ticks, tw::gpu::HostScripts *out) const {
        tw::fv::ShareScripts(*twinWorld_->Internal().packs, *scriptStart_, source_.timeline.data() + source_.branchCursor, timelineTickCount_, ticks,
                             out);
    }

    // What the target and the programs read of a tick (tw::gpu::JudgeReads).
    static std::uint32_t GpuReadsOf(CudaSearchConditionValue value) {
        using V = CudaSearchConditionValue;
        const auto in = [value](V first, V last) { return value >= first && value <= last; };
        if (value <= V::Velocity || value == V::PreviousVelocity || value == V::AngularVelocity || in(V::Yaw, V::Roll) ||
            in(V::Speed, V::PreviousSpeed) || in(V::Iterations, V::CurrentTime) || in(V::InputSteer, V::RaceTime)) return 0u;
        if (value == V::LocalVelocity || value == V::LocalSpeed || value == V::BodyAngularVelocity) return tw::gpu::kReadsAxes;
        if (value == V::PreviousLocalVelocity || value == V::PreviousAngularVelocity || in(V::PreviousYaw, V::PreviousRoll) ||
            value == V::PreviousLocalSpeed || value == V::PreviousBodyAngularVelocity) return tw::gpu::kReadsBefore;
        if (value == V::Sliding || in(V::WheelGroundContact0, V::WheelSurface3)) return tw::gpu::kReadsWheels;
        if (in(V::FreeWheeling, V::TurboBoostFactor) || in(V::Burnout, V::BurnoutPhase)) return tw::gpu::kReadsCar;
        if (in(V::CheckpointCount, V::CompletedLaps) || in(V::MapCheckpoints, V::MapLaps)) return tw::gpu::kReadsRace;
        return tw::gpu::kReadsAll;
    }
    static std::uint32_t GpuReadsOf(const CudaSearchConditionInstruction *instructions, std::size_t count) {
        using Op = CudaSearchConditionOpcode;
        std::uint32_t reads = 0u;
        for (std::size_t i = 0u; i < count; ++i) {
            const Op opcode = instructions[i].opcode;
            if (opcode == Op::Scalar || opcode == Op::Vector) reads |= GpuReadsOf(instructions[i].value);
            else if (opcode == Op::WheelShapeDistance) reads |= tw::gpu::kReadsShapes | tw::gpu::kReadsAxes;
            else if (opcode == Op::CarTriggerDistance || opcode > Op::TriggerDistance) reads = tw::gpu::kReadsAll;
        }
        return reads;
    }
    std::uint32_t GpuJudgeReads() const {
        const CudaSearchEvaluatorConfiguration &e = config_.evaluator;
        std::uint32_t reads = 0u;
        switch (e.kind) {
        case CudaSearchEvaluatorKind::Distance: reads = tw::gpu::kReadsRace | tw::gpu::kReadsShapes; break;
        case CudaSearchEvaluatorKind::CheckpointEvent:
        case CudaSearchEvaluatorKind::FinishTime: reads = tw::gpu::kReadsRace; break;
        case CudaSearchEvaluatorKind::GateEntry: reads = tw::gpu::kReadsWheels; break;
        default: break;
        }
        if (config_.condition) reads |= GpuReadsOf(config_.condition->instructions.data(), config_.condition->instructions.size());
        for (std::uint32_t o = 0u; o < e.scriptedObjectiveCount; ++o) {
            const auto line = scripted_lines::Line<CudaSearchScriptedObjective>(e, o);
            reads |= GpuReadsOf(e.scriptedInstructions + line.firstInstruction, line.instructionCount);
        }
        for (std::uint32_t p = 0u; p < e.previousValueCount; ++p) reads |= GpuReadsOf(e.previousValues[p]);
        return reads;
    }

    tw::gpu::JudgeConfig GpuJudgeConfig(const DeviceSample &incumbent) const {
        tw::gpu::JudgeConfig jc;
        jc.kind = static_cast<std::uint32_t>(config_.evaluator.kind);
        jc.optionFlags = config_.evaluator.optionFlags;
        for (int v = 0; v < 16; ++v) jc.values[v] = config_.evaluator.values[v];
        jc.branchTimeMs = config_.branchTimeMs;
        jc.tickDurationMs = config_.tickDurationMs;
        jc.evaluationStartTimeMs = config_.evaluationStartTimeMs;
        jc.evaluationEndTimeMs = config_.evaluationEndTimeMs;
        jc.prestartDurationMs = config_.prestartDurationMs;
        jc.maximize = maximize_ ? 1u : 0u;
        jc.incumbentPrecise = incumbent.preciseFinish ? 1u : 0u;
        jc.incumbentTimeMs = incumbent.timeMs;
        jc.incumbentUpperNs = incumbent.preciseFinish ? static_cast<std::uint64_t>(config_.prestartDurationMs) * 1000000u +
                                                                static_cast<std::uint64_t>(incumbent.score)
                                                      : ~0ull;
        jc.incumbentValid = incumbent.valid ? 1u : 0u;
        jc.incumbentScore = incumbent.valid ? incumbent.score : 0.0;
        if (gpuTargets_) {
            jc.targets = 1u;
            // (the plain rules; the windowed rules' programs follow them)
            jc.conditionCount = config_.condition ? config_.condition->plainInstructionCount : 0u;
            jc.reads = GpuJudgeReads();
            jc.requiredCheckpoints = race_.requiredCheckpointCount;
            jc.requiredLaps = race_.requiredLapCount;
            jc.playMode = replayPlayMode_;
            jc.clock[0] = clock_.lastImprovementSeconds;
            jc.clock[1] = clock_.lastRestartSeconds;
            jc.clock[2] = clock_.currentSeconds;
        }
        return jc;
    }

    // One batch's device work: its slots' work and results, its chunks' jobs and the job sets they run on.
    struct GpuBatch {
        std::uint64_t first = 0u;
        std::uint32_t count = 0u;
        std::uint64_t version = 0u;   // programVersion_ when prepared
        double currentSeconds = 0.0;  // the clock its programs read (ProgramClock)
        bool valid = false;
        std::vector<SlotWork> work;
        std::vector<SlotResult> slots;   // a batch run ahead (the caller's own otherwise)
        std::vector<std::vector<std::uint32_t>> jobs;
        std::vector<int> sets;
    };
    struct GpuTimes {
        std::uint64_t prepare = 0u, fill = 0u, wait = 0u, results = 0u;
        double kernelMs = 0.0, longestKernelMs = 0.0;
        std::uint32_t launches = 0u;
        std::uint64_t ticks = 0u, substeps = 0u;
        std::uint64_t laneTicks = 0u;   // trace: warps x 32 lanes x their longest job's ticks
        unsigned long long clk[8] = {};
    };

    // (A) + (B) + (C) of slots [lo, hi) as chunk k of `b` on job set `set`: prepared on the session's threads, ordered,
    // the set filled and submitted.
    void GpuPrepareChunk(GpuBatch &b, std::vector<SlotResult> &slots, std::uint32_t k, std::uint32_t lo, std::uint32_t hi,
                         int set, bool baseline, const DeviceSample &incumbent, const std::function<bool()> &cancel,
                         const tw::gpu::JudgeConfig &jc, GpuTimes &t, int after = -1) {
        std::string error;
        const std::uint64_t p0 = Tsc();
        std::atomic<std::uint32_t> nextSlot{lo};
        if (!pool_->Run([&](std::uint32_t th) {
                Worker &w = *workers_[th];
                for (std::uint32_t i = nextSlot++; i < hi; i = nextSlot++) {
                    PrepareSlot(w, b.first, i, baseline, incumbent, cancel, &slots[i], &b.work[i]);
                }
            })) {
            throw std::bad_alloc();
        }
        std::vector<SlotWork> &work = b.work;
        std::vector<std::uint32_t> &jobs = b.jobs[k];
        jobs = PhysicsJobs(work, lo, hi);
        if (gpuLexOrder_) {
            // neighbours share their controls as long as possible (warp-mates on the same trajectory run the
            // same code on the same data): first changed tick, then the controls from there, lexicographic
            std::sort(jobs.begin(), jobs.end(), [&](std::uint32_t a, std::uint32_t c) {
                const SlotWork &x = work[a], &y = work[c];
                if (x.first != y.first) return x.first < y.first;
                const int d = std::memcmp(x.controls.data() + x.first, y.controls.data() + y.first,
                                          sizeof(std::uint32_t) * (x.controls.size() - x.first));
                return d != 0 ? d < 0 : a < c;
            });
        }
        const std::uint64_t p1 = Tsc();
        std::vector<std::uint32_t> offset(jobs.size() + 1u, 0u);
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const SlotWork &sw = work[jobs[i]];
            offset[i + 1u] = offset[i] + static_cast<std::uint32_t>(sw.controls.size()) - sw.first;
        }
        tw::gpu::SearchJob *dj = gpu_->Jobs(set, jobs.size(), &error);
        std::uint32_t *dc = gpu_->Controls(set, offset.back(), &error);
        if (dj == nullptr || dc == nullptr) throw std::runtime_error(error);
        tw::stunts::TickInputs *dp = nullptr;
        if (stuntsBranch_ && (dp = gpu_->StuntControls(set, offset.back(), &error)) == nullptr)
            throw std::runtime_error(error);
        double *objectives = nullptr;   // scripted: each job's objectives after its prefix
        if (gpuTargets_ && config_.evaluator.kind == CudaSearchEvaluatorKind::Scripted &&
            (objectives = gpu_->Scripted(set, jobs.size(), &error)) == nullptr) {
            throw std::runtime_error(error);
        }
        // the histories the jobs go on from (JudgeConfig::temporalSeeds): the shared prefix's, or each job's own when every
        // candidate judged the prefix itself
        std::uint64_t *seeds = nullptr;
        const std::uint32_t historyWords = gpuTargets_ ? TemporalWords() : 0u;
        if (historyWords != 0u) {
            const std::size_t rows = perCandidatePrefix_ ? jobs.size() : prefixHistory_ != nullptr ? prefixHistory_->Count() : 0u;
            seeds = gpu_->TemporalSeeds(set, rows, perCandidatePrefix_, &error);
            if (seeds == nullptr) throw std::runtime_error(error);
            if (!perCandidatePrefix_ && rows != 0u)
                std::memcpy(seeds, prefixHistory_->ticks.data(), sizeof(std::uint64_t) * prefixHistory_->ticks.size());
        }
        std::atomic<std::size_t> nextJob{0u};
        if (!pool_->Run([&](std::uint32_t) {
                for (std::size_t i = nextJob++; i < jobs.size(); i = nextJob++) {
                    SlotWork &sw = work[jobs[i]];
                    tw::gpu::SearchJob &j = dj[i];
                    j.start = sw.first;   // 0: the branch, k: the snapshot after tick k - 1
                    j.controls = offset[i];
                    j.ticks = static_cast<std::uint32_t>(sw.controls.size()) - sw.first;
                    j.firstTick = sw.first;
                    j.before = sw.first != 0u ? sw.controls[sw.first - 1u] : 0u;
                    j.iteration = twin_search::ProgramIteration(b.first + jobs[i], baseline);
                    sw.judge->Export(&j.judge);
                    if (objectives != nullptr) sw.judge->ExportObjectives(objectives + tw::gpu::kScriptedDoubles * i);
                    if (seeds != nullptr && perCandidatePrefix_) sw.judge->CopyHistory(seeds + historyWords * i);
                    std::memcpy(dc + offset[i], sw.controls.data() + sw.first, sizeof(std::uint32_t) * j.ticks);
                    if (dp != nullptr) {
                        if (j.firstTick != 0u || sw.stuntInputs.size() != sw.controls.size())
                            throw std::runtime_error("Twin GPU Stunts job lacks its chronological prefix");
                        std::memcpy(dp + offset[i], sw.stuntInputs.data(),
                                    sizeof(tw::stunts::TickInputs) * j.ticks);
                        std::vector<tw::stunts::TickInputs>().swap(sw.stuntInputs);
                    }
                }
            })) {
            throw std::bad_alloc();
        }
        if (scriptStart_) {
            std::vector<std::uint32_t> at;
            std::vector<tw::gpu::ScriptInput> inputs;
            at.reserve(offset.back());
            for (const std::uint32_t slot : jobs) {
                for (const ReplayScriptInputs &heard : work[slot].scriptInputs) tw::fv::ShareScriptInputs(heard, &at, &inputs);
                std::vector<ReplayScriptInputs>().swap(work[slot].scriptInputs);
            }
            if (!gpu_->SetScriptInputs(set, at, inputs, &error)) throw std::runtime_error(error);
        }
        if (!gpu_->Submit(set, jc, jobs.size(), offset.back(), &error, after)) throw std::runtime_error(error);
        b.sets[k] = set;
        t.prepare += p1 - p0;
        t.fill += Tsc() - p1;
    }

    // Chunk k's results into its slots (the Pose re-judging, the CPU reruns noted per thread).
    void GpuFinishChunk(GpuBatch &b, std::vector<SlotResult> &slots, std::uint32_t k,
                        std::vector<std::vector<std::uint32_t>> &reruns, GpuTimes &t) {
        std::string error;
        const std::vector<std::uint32_t> &jobs = b.jobs[k];
        const std::uint64_t f0 = Tsc();
        tw::gpu::SearchStats st;
        const tw::gpu::SearchResult *results = gpu_->Collect(b.sets[k], &st, &error, waitCancel_);
        if (st.cancelled) throw GivenUp{};
        if (results == nullptr && !jobs.empty()) throw std::runtime_error(error);
        const std::uint64_t f1 = Tsc();
        t.kernelMs += st.kernelMs;
        t.longestKernelMs = std::max(t.longestKernelMs, st.longestLaunchMs);
        t.launches += st.launches;
        for (int c = 0; c < 8; ++c) t.clk[c] += st.clk[c];
        if (trace_ && results != nullptr) {   // lane use: ticks run / warps x 32 x their longest job
            for (std::size_t w = 0; w < jobs.size(); w += 32u) {
                std::uint32_t longest = 0u;
                for (std::size_t i = w; i < std::min(jobs.size(), w + 32u); ++i) longest = std::max(longest, results[i].ticks);
                t.laneTicks += 32u * static_cast<std::uint64_t>(longest);
            }
        }
        t.ticks += st.ticks;
        t.substeps += st.substeps;
        const bool pose = config_.evaluator.kind == CudaSearchEvaluatorKind::Pose && !gpuTargets_;
        const double *objectives = gpuTargets_ && config_.evaluator.kind == CudaSearchEvaluatorKind::Scripted
                                           ? gpu_->Scripted(b.sets[k], 0u, &error)   // the set's results (Collect)
                                           : nullptr;
        const std::uint32_t historyWords = TemporalWords(), moreWords = MoreWords();
        const std::uint64_t *histories = objectives != nullptr && moreWords != 0u ? gpu_->Histories(b.sets[k]) : nullptr;
        std::atomic<std::size_t> nextJob{0u};
        if (!pool_->Run([&](std::uint32_t th) {
                Worker &w = *workers_[th];
                std::uint64_t ticks = 0u;
                for (std::size_t i = nextJob++; i < jobs.size(); i = nextJob++) {
                    const tw::gpu::SearchResult &r = results[i];
                    SlotWork &sw = b.work[jobs[i]];
                    SlotResult &out = slots[jobs[i]];
                    if (r.lost != 0u || r.poseOverflow != 0u || gpuRerunAll_) {   // not the CPU's run: again on the CPU
                        reruns[th].push_back(jobs[i]);
                        continue;
                    }
                    ticks += r.ticks;
                    if (pose) {
                        // the device's near-best ticks through the host judge, in tick order, from the prefix's best
                        for (std::uint32_t q = 0; q < r.poseCount; ++q) {
                            const tw::gpu::PoseNear &p = r.pose[q];
                            CHmsDyna::CHmsStateDyna &frame = w.view.state->body.current;
                            frame.position = {p.pos[0], p.pos[1], p.pos[2]};
                            frame.rotationQuat.x = p.quat[0];
                            frame.rotationQuat.y = p.quat[1];
                            frame.rotationQuat.z = p.quat[2];
                            frame.rotationQuat.w = p.quat[3];
                            w.view.finish.reset();
                            sw.judge->SetEvaluationIndex(p.evaluationIndex);
                            sw.judge->SetPreviousPosition(frame.position);
                            sw.judge->OnTick(p.t, w.view);
                        }
                    } else {
                        sw.judge->Import(r.judge);
                        if (objectives != nullptr) {
                            sw.judge->ImportObjectives(objectives + tw::gpu::kScriptedDoubles * i,
                                                       histories != nullptr ? histories + (i + 1u) * historyWords - moreWords : nullptr);
                        }
                    }
                    out.best = sw.judge->Best();
                    out.status = r.verdict == tw::gpu::kJudgeUnsupported ? SlotStatus::Unsupported : SlotStatus::Success;
                    const auto firstEvaluationTick = static_cast<std::uint64_t>(
                            (config_.evaluationStartTimeMs - config_.branchTimeMs) / config_.tickDurationMs - 1);
                    if (!config_.scoringReadFields.empty() && !pose && out.best.valid &&
                        out.status == SlotStatus::Success &&
                        firstEvaluationTick + out.best.evaluationTick >= sw.first) {
                        out.gpuScoringStart = sw.first;
                    }
                }
                w.times.ticks += ticks;
            })) {
            throw std::bad_alloc();
        }
        t.wait += f1 - f0;
        t.results += Tsc() - f1;
    }

    // The batch in chunks (FOREVERVALIDATOR_TWIN_SEARCH_GPU_CHUNK slots, default 65536), pipelined: while the device
    // runs chunk k (and the tail of k - 1), the session's threads prepare chunk k + 1 and take chunk k - 1's results.
    // Run ahead (default; FOREVERVALIDATOR_TWIN_SEARCH_GPU_AHEAD=0: not; one-chunk batches, evaluators whose judge does not read the
    // incumbent, i.e. not finish time): the next batch (the next ids, the same size) is prepared and submitted before
    // this one's results are taken, so the device never waits for the caller; the next RunBatch takes it if it asks
    // for exactly that batch with the same mutation program (else it is dropped). Its results are those of running
    // it then: what this batch's outcome changes for it (the conditions' constants and times, a promoted baseline)
    // drops it first (DropHostAhead).
    void RunGpuBatch(std::uint64_t first, std::uint32_t count, bool baseline, const DeviceSample &incumbent,
                     const std::function<bool()> &cancel, std::vector<SlotResult> &slots) {
        RunGpuBatchOnce(first, count, baseline, incumbent, cancel, slots);
        // around walls: the corners the device's queries needed before they were filled, filled here, and the batch again
        // (CudaSearchExecutor's ExecuteFilled)
        while (aroundWalls_ != nullptr && FillDeviceMissedCorners()) {
            std::fill(slots.begin(), slots.end(), SlotResult{});
            RunGpuBatchOnce(first, count, baseline, incumbent, cancel, slots);
        }
    }

    // What the evaluator's distance pointers point to, for SetTargets.
    std::vector<tw::gpu::TargetTable> TriggerTables() const {
        std::vector<tw::gpu::TargetTable> tables;
        const auto *const evaluator = reinterpret_cast<const unsigned char *>(&config_.evaluator);
        config_.triggerTables.Visit(config_.evaluator, [&](const auto &pointer, const void *data, std::size_t bytes) {
            tables.push_back({static_cast<std::size_t>(reinterpret_cast<const unsigned char *>(&pointer) - evaluator), data, bytes});
        });
        return tables;
    }

    // The tables' corners the device marked missed: filled on the host copy (the session's threads), the device's copy
    // updated, its marks cleared; whether there were any.
    bool FillDeviceMissedCorners() {
        namespace around_walls = forevervalidator::experimental::around_walls;
        std::string error;
        bool any = false;
        std::unique_lock<std::shared_mutex> lock(aroundWallsMutex_);
        for (std::uint32_t trigger = 0u; trigger < config_.evaluator.distanceTriggerCount; ++trigger) {
            if (config_.evaluator.distanceTriggerMotions[trigger] != 0u) continue;   // (has no table)
            const std::uint64_t offset = config_.evaluator.aroundWallsOffsets[trigger];
            unsigned char *bytes = aroundWalls_ + offset;
            around_walls::Header header;
            std::memcpy(&header, bytes, sizeof header);
            std::uint32_t flag = 0u;
            if (!gpu_->ReadTables(reinterpret_cast<unsigned char *>(&flag), offset + header.missed, sizeof flag, &error)) {
                throw std::runtime_error(error);
            }
            if (flag == 0u) continue;
            any = true;
            const std::size_t missedBytes = around_walls::MissedBytes(header.cornerCount);
            std::vector<std::uint32_t> words(missedBytes / 4u);
            if (!gpu_->ReadTables(reinterpret_cast<unsigned char *>(words.data()), offset + header.missed, missedBytes, &error)) {
                throw std::runtime_error(error);
            }
            const auto *corners = reinterpret_cast<const around_walls::Corner *>(bytes + header.corners);
            std::vector<std::uint64_t> missed;
            for (std::size_t word = 1u; word < words.size(); ++word) {
                for (std::uint32_t bit = 0u; words[word] != 0u && bit < 32u; ++bit) {
                    const std::uint64_t corner = (word - 1u) * 32u + bit;
                    if ((words[word] >> bit & 1u) != 0u && corners[corner].direct == around_walls::kCornerUnfilled) {
                        missed.push_back(corner);
                    }
                }
            }
            if (!missed.empty()) missed = around_walls::MissedAndNear(bytes, std::move(missed));
            std::atomic<std::size_t> next{0u};
            if (!pool_->Run([&](std::uint32_t) {
                    for (std::size_t i; (i = next.fetch_add(1u)) < missed.size();) around_walls::FillCorner(bytes, missed[i]);
                })) {
                throw std::bad_alloc();
            }
            std::fill(words.begin(), words.end(), 0u);
            if (!gpu_->WriteTables(reinterpret_cast<const unsigned char *>(words.data()), offset + header.missed, missedBytes, &error) ||
                !gpu_->WriteTables(bytes + header.corners, offset + header.corners, header.cornerCount * sizeof(around_walls::Corner),
                                   &error)) {
                throw std::runtime_error(error);
            }
            if (!missed.empty() && config_.aroundWallsFilled) config_.aroundWallsFilled(trigger, bytes);
        }
        return any;
    }

    void RunGpuBatchOnce(std::uint64_t first, std::uint32_t count, bool baseline, const DeviceSample &incumbent,
                         const std::function<bool()> &cancel, std::vector<SlotResult> &slots) {
        if (gpuGen_ && !baseline) {
            RunGpuBatchDevice(first, count, incumbent, cancel, slots);
            return;
        }
        std::string error;
        BuildPrefix(baseline, incumbent);
        const tw::gpu::JudgeConfig jc = GpuJudgeConfig(incumbent);
        const double now = clock_.currentSeconds;
        std::uint32_t chunk = gpuChunk_ == 0u ? std::max(1u, count) : gpuChunk_;
        if (stuntsBranch_) {
            const auto upper = gpu_->MaximumStuntJobs(timelineTickCount_);
            if (upper == 0u) throw std::runtime_error("Twin GPU Stunts workspace cannot admit one candidate");
            chunk = static_cast<std::uint32_t>(std::min<std::size_t>(chunk, upper));
        }
        const std::uint32_t chunks = (count + chunk - 1u) / chunk;
        std::vector<std::vector<std::uint32_t>> reruns(threads_);
        GpuTimes times;
        const std::uint64_t a0 = Tsc();
        GpuBatch b;
        bool tookAhead = false;
        if (ahead_.valid) {
            if (ahead_.first == first && ahead_.count == count && ahead_.version == programVersion_ && !baseline) {
                b = std::move(ahead_);
                slots.swap(b.slots);
                tookAhead = true;
                ahead_ = GpuBatch{};
                clock_.currentSeconds = b.currentSeconds;   // judged with it: what the batch reports, and its CPU reruns
            } else {
                DropHostAhead();
            }
        }
        if (!tookAhead) {
            if (!gpu_->Reserve(std::min(chunk, count), static_cast<std::size_t>(std::min(chunk, count)) * timelineTickCount_, &error)) {
                throw std::runtime_error(error);
            }
            b.first = first;
            b.count = count;
            b.version = programVersion_;
            b.currentSeconds = clock_.currentSeconds;
            b.work.resize(count);
            b.jobs.resize(chunks);
            b.sets.resize(chunks);
        }
        const bool runAhead = gpuAhead_ && !baseline && chunks == 1u && config_.evaluator.kind != CudaSearchEvaluatorKind::FinishTime &&
                              aroundWalls_ == nullptr &&
                              first <= std::numeric_limits<std::uint64_t>::max() - 2ull * count &&
                              SameBaseline(first, first + count, count);
        if (!tookAhead) {
            for (std::uint32_t k = 0; k < chunks; ++k) {
                GpuPrepareChunk(b, slots, k, k * chunk, std::min(count, k * chunk + chunk), nextSet_, baseline, incumbent, cancel, jc,
                                times);
                nextSet_ = (nextSet_ + 1) % gpu_->Sets();
                if (k > 0u) GpuFinishChunk(b, slots, k - 1u, reruns, times);
            }
        }
        if (runAhead) {
            GpuBatch &n = ahead_;
            n.first = first + count;
            n.count = count;
            n.version = programVersion_;
            n.work.resize(count);
            n.slots.resize(count);
            n.jobs.resize(1u);
            n.sets.resize(1u);
            n.currentSeconds = clock_.currentSeconds = now;   // (as jc: its shared ticks are judged here, the rest there)
            // its kernel follows this batch's (no sharing of the device with it: a batch's own latency stays its own)
            GpuPrepareChunk(n, n.slots, 0u, 0u, count, nextSet_, false, incumbent, std::function<bool()>(), jc, times, b.sets[0]);
            nextSet_ = (nextSet_ + 1) % gpu_->Sets();
            n.valid = true;
            clock_.currentSeconds = b.currentSeconds;
        }
        if (chunks > 0u) GpuFinishChunk(b, slots, chunks - 1u, reruns, times);
        const std::uint64_t a1 = Tsc();
        std::vector<std::uint32_t> rerun;
        for (const auto &r : reruns) rerun.insert(rerun.end(), r.begin(), r.end());
        Worker &w0 = *workers_[0];
        if (!rerun.empty() && OneByOne()) {
            // whole attempts on the session's threads: RunJobs' ticks carry no stunt points and run no scripts
            std::atomic<std::size_t> next{0u};
            if (!pool_->Run([&](std::uint32_t t) {
                    for (std::size_t i = next++; i < rerun.size(); i = next++) {
                        SlotResult &r = slots[rerun[i]];
                        r = SlotResult{};
                        RunSlot(*workers_[t], first, rerun[i], baseline, incumbent, cancel, &r);
                    }
                })) {
                throw std::bad_alloc();
            }
        } else if (!rerun.empty()) {
            JobDeal deal(rerun, 1u);
            RunJobs(w0, 0u, 0u, slots, b.work, deal, 1, cancel);
        }
        // (D) duplicates: the original's result, their own identity
        for (std::uint32_t i = 0; i < count; ++i) {
            SlotWork &sw = b.work[i];
            if (sw.original < 0) continue;
            SlotResult &r = slots[i];
            const SlotResult &orig = slots[static_cast<std::size_t>(sw.original)];
            if (orig.status == SlotStatus::Cancelled) {
                r.status = SlotStatus::Cancelled;
                r.active = false;
                continue;
            }
            r.status = orig.status;
            if (!orig.best.valid) {
                r.best = DeviceSample{};
                continue;
            }
            tw::gpu::JudgeState j;
            sw.judge->Export(&j);   // reported / index are not read below
            j.score = orig.best.score;
            j.timeMs = orig.best.timeMs;
            j.detail0 = orig.best.detail0;
            j.detail1 = orig.best.detail1;
            j.evaluationTick = orig.best.evaluationTick;
            j.valid = 1u;
            j.preciseFinish = orig.best.preciseFinish ? 1u : 0u;
            j.windowsMet = ~0u;   // (orig's best stands: it met the conditions' windowed rules)
            sw.judge->Import(j);
            r.best = sw.judge->Best();
        }
        const std::uint64_t a2 = Tsc();
        w0.times.physics += static_cast<std::uint64_t>(times.kernelMs * tscPerMs_);
        longestLaunchMs_ = std::max(longestLaunchMs_, times.longestKernelMs);
        launches_ += times.launches;
        if (trace_) {
            std::size_t jobs = 0u;
            for (const auto &l : b.jobs) jobs += l.size();
            std::fprintf(stderr,
                         "twin gpu batch: %u slots in %u chunks%s%s, %zu jobs (%zu again on the CPU), %.3f ms: prepare %.3f, fill %.3f, "
                         "wait %.3f, results %.3f, after %.3f; kernels %.3f ms, %llu ticks, %.2f substeps/tick, lanes %.1f%% used\n",
                         count, chunks, tookAhead ? " (run ahead)" : "", runAhead ? " (next run ahead)" : "", jobs, rerun.size(),
                         double(a2 - a0) / tscPerMs_, double(times.prepare) / tscPerMs_, double(times.fill) / tscPerMs_,
                         double(times.wait) / tscPerMs_, double(times.results) / tscPerMs_, double(a2 - a1) / tscPerMs_,
                         times.kernelMs, static_cast<unsigned long long>(times.ticks),
                         times.ticks ? double(times.substeps) / double(times.ticks) : 0.0,
                         times.laneTicks ? 100.0 * double(times.ticks) / double(times.laneTicks) : 0.0);
            const unsigned long long *clk = times.clk;
            if (clk[7] != 0u) {
                const double t = double(clk[7]);
                std::fprintf(stderr, "twin gpu clocks (thread time): forces %.1f%%, collision %.1f%%, response %.1f%%, tick start %.1f%%, "
                             "finish snapshots %.1f%%, judge %.1f%%, outside the stages %.1f%%; %.0f cycles per substep\n",
                             100.0 * clk[0] / t, 100.0 * clk[1] / t, 100.0 * clk[2] / t, 100.0 * clk[3] / t, 100.0 * clk[4] / t,
                             100.0 * clk[6] / t, 100.0 * (t - clk[0] - clk[1] - clk[2] - clk[3] - clk[4] - clk[6]) / t,
                             times.substeps ? t / double(times.substeps) : 0.0);
            }
        }
    }

    // ---- the batch's per-candidate work on the device (twin_search_device.cu) ----------------------------------------
    // Each chunk on its job set's stream: generation, controls, the first change and the shared prefix's judge per slot,
    // the physics slots ordered and folded, the lane runner, every slot's outcome; the host takes the outcomes (Pose:
    // re-judges the near-best ticks; lost contacts / Pose overflow: the slot again on the CPU), and the winner's events
    // are generated again on the host (Execute). Run ahead as the host path, also for finish time: the batch run ahead
    // is taken only if its judge's incumbent is the caller's.
    // A batch's chunks, or a group of `batches` batches of `count` slots in one chunk (ids first.., one kernel: the
    // batches after the first run ahead in it; RunBatch takes them in order).
    struct DevBatch {
        std::uint64_t first = 0u;
        std::uint32_t count = 0u;      // slots a batch
        std::uint32_t batches = 1u;    // batches in the chunk (a group; 1 when the batch has several chunks)
        std::uint32_t taken = 0u;      // the group's batches returned so far
        bool waited = false;           // the group's chunk is done (Wait)
        bool overlapped = false;       // submitted while the batch before it still ran (it could fill that one's tail)
        bool firstGroup = false;       // a batch not run ahead, in a group with the next (DevTake)
        std::uint64_t version = 0u;
        tw::gpu::JudgeConfig jc{};
        bool valid = false;
        std::vector<int> sets;
        std::vector<std::uint32_t> lo, hi;   // chunk k's slots in the chunk array [lo, hi) (a group: [0, batches x count))
    };
    static bool SameIncumbent(const tw::gpu::JudgeConfig &a, const tw::gpu::JudgeConfig &b) {
        return a.incumbentPrecise == b.incumbentPrecise && a.incumbentTimeMs == b.incumbentTimeMs &&
               a.incumbentUpperNs == b.incumbentUpperNs;
    }
    struct DevTimes {
        std::uint64_t submit = 0u, wait = 0u, results = 0u;
        double kernelMs = 0.0, longestKernelMs = 0.0, genMs = 0.0, outMs = 0.0;
        std::uint32_t launches = 0u;
        std::uint64_t ticks = 0u, substeps = 0u, physics = 0u, jobs = 0u;
        unsigned long long clk[8] = {};
    };

    void DevSubmit(DevBatch &b, std::uint32_t k, int set, const tw::gpu::JudgeConfig &jc, DevTimes &t, int after = -1) {
        std::string error;
        const std::uint64_t s0 = Tsc();
        const std::uint32_t lo = b.lo[k], n = b.hi[k] - b.lo[k];
        devPrefix_.resize(prefix_.size());
        for (std::size_t i = 0; i < prefix_.size(); ++i) {
            const PrefixJudge &p = prefix_[i];
            tw::gpu::JudgeState &j = devPrefix_[i];
            j.score = p.score;
            j.timeMs = p.timeMs;
            j.detail0 = p.detail0;
            j.detail1 = p.detail1;
            j.evaluationTick = p.evaluationTick;
            j.evaluationIndex = p.evaluationIndex;
            j.valid = p.valid;
            j.preciseFinish = p.preciseFinish;
            j.reported = p.reported;
            j.targetDone = p.targetDone;
            j.windowsMet = p.windowsMet;
            if (config_.evaluator.kind == CudaSearchEvaluatorKind::GateEntry) {
                std::memcpy(j.velocityHold.scores, &p.gates, sizeof p.gates);   // (OnTickGates)
            } else if ((jc.optionFlags & experimental::kVelocityHoldOptionFlag) != 0u) {
                j.velocityHold = p.velocityHold;
            }
            for (int a = 0; a < 3; ++a) j.previous[a] = p.previous[a];
        }
        const std::uint8_t stopStatus = prefixStopVerdict_ == TickJudge::Verdict::Unsupported ? 3u : 0u;
        void *stream = gpu_->Stream(set);
        const std::uint32_t historyWords = gpuTargets_ ? TemporalWords() : 0u;
        if (historyWords != 0u) {   // the histories the jobs go on from
            const std::size_t rows = prefixHistory_ != nullptr ? prefixHistory_->Count() : 0u;
            std::uint64_t *seeds = gpu_->TemporalSeeds(set, rows, false, &error);
            if (seeds == nullptr) throw std::runtime_error(error);
            if (rows != 0u) std::memcpy(seeds, prefixHistory_->ticks.data(), sizeof(std::uint64_t) * prefixHistory_->ticks.size());
        }
        double *objectives = nullptr;   // scripted: their objectives after each tick of the prefix
        if (gpuTargets_ && config_.evaluator.kind == CudaSearchEvaluatorKind::Scripted) {
            // (behind all ticks' kScriptedDoubles each one's lines beyond them)
            const std::uint32_t moreWords = MoreWords();
            objectives = gpu_->ScriptedSeeds(set, prefix_.size(), &error, moreWords);
            if (objectives == nullptr) throw std::runtime_error(error);
            static_assert(tw::gpu::kScriptedDoubles == 2u * CudaSearchMaximumScriptedObjectives);
            for (std::size_t i = 0; i < prefix_.size(); ++i) {
                double *to = objectives + tw::gpu::kScriptedDoubles * i;
                std::copy_n(prefix_[i].objectiveScores, CudaSearchMaximumScriptedObjectives, to);
                std::copy_n(prefix_[i].metricValues, CudaSearchMaximumScriptedObjectives, to + CudaSearchMaximumScriptedObjectives);
                if (prefix_[i].more.size() == moreWords && moreWords != 0u) {
                    std::memcpy(objectives + tw::gpu::kScriptedDoubles * prefix_.size() + moreWords * i, prefix_[i].more.data(),
                                sizeof(std::uint64_t) * moreWords);
                }
            }
        }
        if (!gpuGen_->Generate(set, stream, b.first + lo, n, false, program_.changedSegmentCount, devPrefix_.data(),
                               static_cast<std::uint32_t>(devPrefix_.size()), prefixStop_, stopStatus, objectives, &error) ||
            !gpu_->SubmitJobs(set, jc, gpuGen_->Jobs(set), gpuGen_->Controls(set), gpuGen_->JobCount(set), n, &error, after,
                                 gpuGen_->Heard(set), gpuGen_->Stunts(set)) ||
            !DevOutcomes(set, &error)) {
            throw std::runtime_error(error);
        }
        b.sets[k] = set;
        t.submit += Tsc() - s0;
    }

    // The work after a set's lanes: its slots' outcomes to the host.
    bool DevOutcomes(int set, std::string *error) {
        if (!gpuGen_->Finish(set, gpu_->PostStream(set), gpu_->DeviceResults(set), gpu_->LanesOpen(set),
                             RejudgesPose(), gpu_->DeviceScripted(set), gpu_->DeviceHistories(set), error)) return false;
        gpu_->MarkPost(set);
        return true;
    }

    // A set's batch and its outcomes waited for (again: at once), with more launches where the batch needs more than the last
    // ones took. The generation is the one the batch was made with.
    bool DevWait(int set, tw::gpu::SearchStats *st, std::string *error) {
        if (!gpu_->Wait(set, st, error)) return false;
        while (st->open) {
            if (waitCancel_ != nullptr && *waitCancel_ && (*waitCancel_)()) throw GivenUp{};
            if (!gpu_->Continue(set, error) || !DevOutcomes(set, error) || !gpu_->Wait(set, st, error)) return false;
        }
        return true;
    }

    // Chunk k's outcomes into the batch's slots: a batch's chunk k (slots lo.. of the batch), or the group's batch `part`
    // (the chunk's slots part x count.., the batch's slots 0..). The chunk is waited for once.
    void DevFinish(DevBatch &b, std::uint32_t k, const DeviceSample &incumbent, std::vector<SlotResult> &slots,
                   std::vector<std::vector<std::uint32_t>> &reruns, DevTimes &t, std::uint32_t part = 0u) {
        std::string error;
        const std::uint64_t f0 = Tsc();
        tw::gpu::SearchStats st;
        const int set = b.sets[k];
        const bool group = b.batches > 1u;
        if (!group || !b.waited) {
            if (!DevWait(set, &st, &error)) throw std::runtime_error(error);
            b.waited = true;
            t.kernelMs += st.kernelMs;
            t.longestKernelMs = std::max(t.longestKernelMs, st.longestLaunchMs);
            t.launches += st.launches;
            t.ticks += st.ticks;
            t.substeps += st.substeps;
            t.physics += gpuGen_->PhysicsSlots(set);
            t.genMs += gpuGen_->GenerationMs(set);
            t.outMs += gpuGen_->OutcomesMs(set);
            t.jobs += gpuGen_->JobsRun(set);
            for (int c = 0; c < 8; ++c) t.clk[c] += st.clk[c];
            workers_[0]->times.ticks += st.ticks;
        }
        const std::uint64_t f1 = Tsc();
        const std::uint32_t at = group ? part * b.count : 0u;   // the batch's first slot in the chunk's arrays
        const twin_search::DeviceSlot *d = gpuGen_->Slots(set) + at;
        const tw::gpu::SearchResult *results = gpuGen_->Results(set);
        const std::uint32_t objectives = config_.evaluator.kind == CudaSearchEvaluatorKind::Scripted ? config_.evaluator.scriptedObjectiveCount : 0u;
        const std::uint32_t inSample = scripted_lines::InSample(objectives), moreWords = MoreWords();
        const std::size_t row = 2u * inSample + moreWords;
        const double *found = objectives != 0u ? gpuGen_->Objectives(set) + static_cast<std::size_t>(at) * row : nullptr;
        const std::uint32_t lo = group ? 0u : b.lo[k], n = group ? b.count : b.hi[k] - b.lo[k];
        const std::uint64_t first = b.first + static_cast<std::uint64_t>(at);
        const bool windows = config_.evaluator.conditionWindowCount != 0u;   // (TickJudge::Best)
        const bool reads = !config_.scoringReadFields.empty();
        const auto firstEvaluationTick = static_cast<std::uint64_t>(
                (config_.evaluationStartTimeMs - config_.branchTimeMs) / config_.tickDurationMs - 1);
        std::atomic<std::uint32_t> next{0u};
        constexpr std::uint32_t kStep = 256u;
        if (!pool_->Run([&](std::uint32_t th) {
                Worker &w = *workers_[th];
                for (std::uint32_t i0 = next.fetch_add(kStep); i0 < n; i0 = next.fetch_add(kStep)) {
                    for (std::uint32_t i = i0; i < std::min(n, i0 + kStep); ++i) {
                        const twin_search::DeviceSlot &x = d[i];
                        const std::uint32_t slot = lo + i;
                        SlotResult &r = slots[slot];
                        r.mutationCount = x.mutationCount;
                        r.active = (x.flags & twin_search::kSlotActive) != 0u;
                        r.status = static_cast<SlotStatus>(x.status);
                        if ((x.flags & twin_search::kSlotHost) != 0u ||
                            (gpuTestRerun_ != 0u && (x.flags & twin_search::kSlotPhysics) != 0u && slot % gpuTestRerun_ == 0u)) {
                            reruns[th].push_back(slot);
                            continue;
                        }
                        if ((x.flags & twin_search::kSlotPose) != 0u) {
                            // the device's near-best ticks through the host judge, in tick order, from the prefix's judge
                            TickJudge judge(*this, first + slot, slot, false, x.eventCount, incumbent);
                            if (x.first > 0u) judge.Import(prefix_[x.first - 1u]);
                            const tw::gpu::SearchResult &res = results[x.job];
                            for (std::uint32_t q = 0; q < res.poseCount; ++q) {
                                const tw::gpu::PoseNear &p = res.pose[q];
                                CHmsDyna::CHmsStateDyna &frame = w.view.state->body.current;
                                frame.position = {p.pos[0], p.pos[1], p.pos[2]};
                                frame.rotationQuat.x = p.quat[0];
                                frame.rotationQuat.y = p.quat[1];
                                frame.rotationQuat.z = p.quat[2];
                                frame.rotationQuat.w = p.quat[3];
                                w.view.finish.reset();
                                judge.SetEvaluationIndex(p.evaluationIndex);
                                judge.SetPreviousPosition(frame.position);
                                judge.OnTick(p.t, w.view);
                            }
                            r.best = judge.Best();
                        } else if ((x.flags & twin_search::kSlotJudge) != 0u && x.valid != 0u &&
                                   (!windows || twin_search::SearchConditionWindowsMet(config_.evaluator, x.windowsMet))) {
                            // TickJudge::Import: the judge's best with this slot's identity
                            // (the batch's slots are new: r.best is DeviceSample{} already, so only its set fields are written)
                            DeviceSample &sample = r.best;
                            sample.score = x.score;
                            sample.timeMs = x.timeMs;
                            sample.detail0 = x.detail0;
                            sample.detail1 = x.detail1;
                            sample.valid = true;
                            sample.candidateId = first + slot;
                            sample.candidateSlot = slot;
                            sample.evaluationTick = x.evaluationTick;
                            sample.eventCount = x.eventCount;
                            sample.logicalOrder = 1u + static_cast<std::uint64_t>(slot) * evaluationTickCount_ + x.evaluationTick;
                            sample.mutation = true;
                            sample.preciseFinish = x.preciseFinish != 0u;
                            if (objectives != 0u) {
                                const double *its = found + static_cast<std::size_t>(i) * row;
                                sample.scriptedObjectiveCount = objectives;
                                std::copy_n(its, inSample, sample.objectiveScores);
                                std::copy_n(its + inSample, inSample, sample.metricValues);
                                if (moreWords != 0u) {
                                    sample.more.resize(moreWords);
                                    std::memcpy(sample.more.data(), its + 2u * inSample, sizeof(std::uint64_t) * moreWords);
                                }
                            }
                            if (reads && (x.flags & twin_search::kSlotPhysics) != 0u && r.status == SlotStatus::Success &&
                                firstEvaluationTick + x.evaluationTick >= x.first) {
                                r.gpuScoringStart = x.first;
                            }
                        }
                    }
                }
            })) {
            throw std::bad_alloc();
        }
        t.wait += f1 - f0;
        t.results += Tsc() - f1;
    }

    // Whether the `count` candidates from `next` on surely start from the baseline of the candidate `current`
    // (candidatesPerBaseline): only those are run ahead.
    bool SameBaseline(std::uint64_t current, std::uint64_t next, std::uint64_t count) const {
        const std::uint64_t each = config_.candidatesPerBaseline;
        return each == 0u || (next / each == current / each && count <= each - next % each);
    }

    // The batches run ahead, dropped (their sets' work waited for: the sets are free again).
    // A promotion (Rebaseline) keeps the batch run ahead for the next ids: the device computed it from the old baseline, a
    // complete and valid set of candidates. It is finished with the old program (the host's reruns, the candidates' best's
    // events) and handed to Execute when it asks for those ids. Only the next batch is kept, which is always run ahead
    // (except for the finish time and scripted targets: nothing kept), so what a search tries does not depend on timing.
    // FOREVERVALIDATOR_TWIN_KEEP_AHEAD=0: dropped.
    struct KeptBatch {
        std::uint64_t first = 0u;
        std::vector<SlotResult> slots;
    };
    std::optional<KeptBatch> kept_;
    // Whether a promotion to `next` keeps the batch run ahead (devAhead_'s front).
    bool KeepsNextBatch(const CudaSearchExecutorConfiguration &next) const {
        static const bool keeps = [] {
            const char *value = std::getenv("FOREVERVALIDATOR_TWIN_KEEP_AHEAD");
            return value == nullptr || std::strcmp(value, "0") != 0;
        }();
        if (!keeps || gpuTargets_ || next.orderedAdmission || config_.orderedAdmission || config_.candidatesPerBaseline != 0u ||
            !gpuGen_ || devAhead_.empty() || config_.evaluator.kind == CudaSearchEvaluatorKind::FinishTime ||
            config_.evaluator.kind == CudaSearchEvaluatorKind::Scripted ||
            next.evaluationStartTimeMs != config_.evaluationStartTimeMs || next.evaluationEndTimeMs != config_.evaluationEndTimeMs) {
            return false;
        }
        // (candidates later than the incumbent have no result: only for an incumbent no worse)
        if (config_.evaluator.kind == CudaSearchEvaluatorKind::VolumeEntry && globalBest_.valid &&
            !(next.incumbent && next.incumbent->score <= globalBest_.score)) {
            return false;
        }
        const DevBatch &b = devAhead_.front();
        return b.valid && b.version == programVersion_ && b.sets.size() == 1u && b.taken < b.batches;
    }
    void KeepNextBatch(const CudaSearchExecutorConfiguration &next) {
        kept_.reset();
        if (!KeepsNextBatch(next)) return;
        DeviceSample incumbent = globalBest_;
        incumbent.logicalOrder = 0u;
        incumbent.candidateSlot = InvalidCandidateSlot;
        FinishKept(devAhead_.front(), devAhead_.front().taken, incumbent);
    }
    // Batch `part` of the device batch `b` (waited for) into kept_, with the current baseline (the one it was made from) and
    // that baseline's incumbent.
    void FinishKept(DevBatch &b, std::uint32_t part, const DeviceSample &incumbent) {
        BuildPrefix(false, incumbent);
        KeptBatch kept;
        kept.first = b.first + static_cast<std::uint64_t>(part) * b.count;
        kept.slots.resize(b.count);
        std::vector<std::vector<std::uint32_t>> reruns(threads_);
        DevTimes times;
        DevFinish(b, 0u, incumbent, kept.slots, reruns, times, b.batches > 1u ? part : 0u);
        const std::function<bool()> never;
        Worker &w0 = *workers_[0];
        for (const auto &list : reruns) {
            for (const std::uint32_t slot : list) {   // the CPU's run, as DevEnd
                std::vector<SlotWork> work(1u);
                PrepareSlot(w0, kept.first, slot, false, incumbent, never, &kept.slots[slot], &work[0]);
                if (work[0].physics) {
                    JobDeal deal(std::vector<std::uint32_t>{0u}, 1u);
                    RunJobs(w0, 0u, slot, kept.slots, work, deal, 1, never);
                }
            }
        }
        // the batch's best (Execute's pick over these slots can only be it or the incumbent): its events, from this program
        DeviceSample none{};
        const DeviceSample *pick = &none;
        for (const SlotResult &r : kept.slots)
            if (BetterPicksRight(*pick, r.best, maximize_)) pick = &r.best;
        if (pick != &none && pick->valid && pick->candidateSlot != InvalidCandidateSlot) {
            SlotResult &r = kept.slots[pick->candidateSlot];
            if (r.events.empty()) {
                twin_search::GeneratedCandidate again;
                w0.generator.Generate(kept.first + pick->candidateSlot, false, &again);
                r.events = std::move(again.events);
            }
        }
        if (trace_) std::fprintf(stderr, "twin rebaseline: kept the batch run ahead (ids %llu.., %zu slots)\n",
                                 static_cast<unsigned long long>(kept.first), kept.slots.size());
        kept_ = std::move(kept);
    }

    // Promotion with overlap (default; FOREVERVALIDATOR_TWIN_PROMOTE_OVERLAP=0: not): the batch kept stays on the device
    // while the new baseline's first batch (the ids after it, the batch Execute would submit when it takes the kept one)
    // is submitted, from a second generation and the engine's other start states; then the kept batch is waited for and
    // finished with the old baseline's context (BaselineContext, swapped in for that). The device goes from one baseline's
    // batch to the next without waiting for the host. Same candidates, same results.
    bool OverlapsPromotion(const CudaSearchExecutorConfiguration &next) const {
        static const bool overlaps = [] {
            const char *value = std::getenv("FOREVERVALIDATOR_TWIN_PROMOTE_OVERLAP");
            return value == nullptr || std::strcmp(value, "0") != 0;
        }();
        if (!overlaps || !next.incumbent || aroundWalls_ != nullptr || !KeepsNextBatch(next)) return false;
        const DevBatch &b = devAhead_.front();
        const std::uint64_t keptFirst = b.first + static_cast<std::uint64_t>(b.taken) * b.count;
        return DevEarly(b.count) && keptFirst <= std::numeric_limits<std::uint64_t>::max() - 2ull * b.count;
    }
    // What follows from a baseline on the host (the judge's and the generation's inputs), for the kept batch's old baseline.
    struct BaselineContext {
        CudaSearchExecutorConfiguration config;
        TwinSearchExecutorSource source;
        twin_search::MutationProgram program;
        ReplayRaceProgress race{};
        std::uint32_t evaluationTickCount = 0u, timelineTickCount = 0u;
        std::vector<experimental::twin::TwinControl> snapControls;
        std::vector<experimental::twin::TwinState> snapStates;
        std::vector<experimental::twin::TwinEvents> snapEvents;
        std::unique_ptr<twin_search::DeviceGeneration> generation;
    };
    // The current baseline's context moved out (Rebaseline makes the next one in its place).
    std::unique_ptr<BaselineContext> TakeBaseline() {
        auto context = std::make_unique<BaselineContext>();
        BaselineContext &c = *context;
        c.config = std::move(config_);
        c.source = std::move(source_);
        c.program = std::move(program_);
        c.race = race_;
        c.evaluationTickCount = evaluationTickCount_;
        c.timelineTickCount = timelineTickCount_;
        c.snapControls = std::move(snapControls_);
        c.snapStates = std::move(snapStates_);
        c.snapEvents = std::move(snapEvents_);
        return context;
    }
    void SwapBaseline(BaselineContext &c) {
        // (on the heap: a configuration has hundreds of KB, and a thread may have a stack of 1 MB)
        const auto config = std::make_unique<CudaSearchExecutorConfiguration>(std::move(config_));
        config_ = std::move(c.config);
        c.config = std::move(*config);
        std::swap(source_, c.source);
        std::swap(program_, c.program);
        std::swap(race_, c.race);
        std::swap(evaluationTickCount_, c.evaluationTickCount);
        std::swap(timelineTickCount_, c.timelineTickCount);
        snapControls_.swap(c.snapControls);
        snapStates_.swap(c.snapStates);
        snapEvents_.swap(c.snapEvents);
        gpuGen_.swap(c.generation);
        for (auto &worker : workers_) worker->generator.Fit();
    }

    // A batch given up while the device was on it (Execute's cancel, asked between groups of launches): thrown from the wait to
    // Execute, whose batch is then cancelled as a whole and whose sets are free again (GiveUp).
    struct GivenUp {};
    const std::function<bool()> *waitCancel_ = nullptr;
    void GiveUp() {
        std::string error;
        gpu_->Rest(&error);
        devAhead_.clear();
        ahead_ = GpuBatch{};
        kept_.reset();
        PassAroundWallsOn(false);
    }

    // The host path's batch run ahead (RunGpuBatchOnce), waited for and forgotten: before anything it was judged with, or
    // the job set it runs on, changes.
    void DropHostAhead() {
        std::string error;
        if (ahead_.valid) gpu_->Rest(&error);
        ahead_ = GpuBatch{};
    }

    void DropAhead() {
        std::string error;
        for (const DevBatch &d : devAhead_) {
            if (d.waited) continue;
            for (int set : d.sets) {
                tw::gpu::SearchStats st;
                gpu_->Wait(set, &st, &error);
            }
        }
        devAhead_.clear();
    }

    void RunGpuBatchDevice(std::uint64_t first, std::uint32_t count, const DeviceSample &incumbent,
                           const std::function<bool()> &cancel, std::vector<SlotResult> &slots) {
        DevTake(first, count, incumbent, cancel, &slots);
        DevAhead(count, incumbent);
        DevEnd(first, incumbent, cancel, slots);
    }

    // A batch on the device path in three parts: DevTake submits it (or takes it from the batches run ahead), DevAhead
    // submits the next ones (after a taken group's readiness wait), DevEnd waits and takes the outcomes into the slots.
    // Execute makes the batch's slots between DevTake and DevAhead (DevEarly: one chunk, so DevTake needs no slots): the
    // host's first touch of them overlaps the device's work (the batch's generation, or a taken batch's lanes during the
    // readiness wait) instead of following it.
    struct DevRun {
        bool cancelled = false, tookAhead = false, ranAhead = false;
        std::uint32_t chunks = 0u, part = 0u;
        DevTimes times;
        std::uint64_t e0 = 0u, a0 = 0u;   // Execute's start (trace), DevTake's start
        Clock::time_point taken{};        // DevTake's start (DevAhead's readiness wait counts from it)
        double now = 0.0;                 // the clock at DevTake: what the batches run ahead are judged with
        std::vector<std::vector<std::uint32_t>> reruns;
    };
    bool DevEarly(std::uint32_t count) const {
        const std::uint32_t chunk = gpuChunk_ == 0u ? std::max(1u, count) : gpuChunk_;
        return count <= chunk;
    }
    void DevTake(std::uint64_t first, std::uint32_t count, const DeviceSample &incumbent, const std::function<bool()> &cancel,
                 std::vector<SlotResult> *slotsOrNull, bool alone = false) {
        std::string error;
        eventsOmitted_ = true;
        const std::uint64_t a0 = Tsc();
        devRun_.taken = Clock::now();
        devRun_.now = clock_.currentSeconds;
        const tw::gpu::JudgeConfig jc = GpuJudgeConfig(incumbent);
        const bool finishTime = config_.evaluator.kind == CudaSearchEvaluatorKind::FinishTime;
        const std::uint32_t chunk = gpuChunk_ == 0u ? std::max(1u, count) : gpuChunk_;
        const std::uint32_t chunks = (count + chunk - 1u) / chunk;
        DevRun &run = devRun_;
        run.cancelled = false;
        run.ranAhead = false;
        run.chunks = chunks;
        run.times = DevTimes{};
        run.a0 = a0;
        run.reruns.assign(threads_, {});
        std::vector<std::vector<std::uint32_t>> &reruns = run.reruns;
        DevTimes &times = run.times;
        bool tookAhead = false;
        if (!devAhead_.empty()) {
            const DevBatch &f = devAhead_.front();
            if (f.count == count && f.taken < f.batches && first == f.first + static_cast<std::uint64_t>(f.taken) * count &&
                f.version == programVersion_ && (!finishTime || SameIncumbent(f.jc, jc))) {
                tookAhead = true;
                if (gpuTargets_) clock_.currentSeconds = f.jc.clock[2];   // judged with it: what the batch reports, and its CPU reruns
            } else {
                DropAhead();
            }
        }
        BuildPrefix(false, incumbent);
        const int sets = gpu_->Sets();
        // Run ahead (one-chunk batches): groups of gpuGroup_ batches in one kernel, and up to gpuDepth_ groups after the
        // current one, each on a set of its own, so the device has the next batches' blocks queued behind this one's
        // while the caller takes this batch (DevAhead). Finish time: one batch a group, one at most ahead, only after a
        // batch that kept the incumbent (a batch run ahead under an incumbent that then changes is dropped, a whole kernel
        // lost).
        const bool oneChunk = count <= chunk;
        const std::uint32_t most = !gpuAhead_ || !oneChunk || finishTime ? 1u : std::max(1u, std::min(gpuGroup_, chunk / count));
        if (!tookAhead) {
            if (cancel && cancel()) {
                run.cancelled = true;
                run.tookAhead = false;
                return;
            }
            const std::uint32_t slotsMost = std::min(chunk, count * most);
            if (!gpuGen_->Reserve(slotsMost, &error) || !gpu_->ReserveJobs(slotsMost, &error)) throw std::runtime_error(error);
            devAhead_.emplace_front();
            DevBatch &b = devAhead_.front();
            b.first = first;
            b.count = count;
            b.batches = 1u;
            b.version = programVersion_;
            b.jc = jc;
            // A batch not run ahead (the session's first, or after a batch run ahead was dropped) in one group with the batches after
            // it (`most`, FOREVERVALIDATOR_TWIN_SEARCH_GPU_GROUP_FIRST=n: n, 0 or 1: alone): one kernel, the longest jobs of both
            // first (alone, the first batch's short jobs ran before the next batch's long ones: speedtech 16,384 x 2 178k against
            // 244k); the batches after the group run ahead once its last batch is taken (DevAhead)
            const std::uint32_t firstGroup = !alone && gpuGroupFirst_ > 1u && oneChunk && most > 1u &&
                                                             first <= std::numeric_limits<std::uint64_t>::max() - (most + 1ull) * count &&
                                                             SameBaseline(first, first, std::uint64_t{std::min(gpuGroupFirst_, most)} * count)
                                                     ? std::min(gpuGroupFirst_, most)
                                                     : 1u;
            if (firstGroup > 1u) {
                b.firstGroup = true;
                b.batches = firstGroup;
                b.sets.assign(1u, 0);
                b.lo.assign(1u, 0u);
                b.hi.assign(1u, count * firstGroup);
                DevSubmit(b, 0u, nextSet_, jc, times);
                nextSet_ = (nextSet_ + 1) % sets;
            } else {
                b.sets.assign(chunks, 0);
                for (std::uint32_t k = 0; k < chunks; ++k) {
                    b.lo.push_back(k * chunk);
                    b.hi.push_back(std::min(count, k * chunk + chunk));
                }
                for (std::uint32_t k = 0; k < chunks; ++k) {
                    if (k >= static_cast<std::uint32_t>(sets)) DevFinish(b, k - sets, incumbent, *slotsOrNull, reruns, times);
                    DevSubmit(b, k, nextSet_, jc, times);
                    nextSet_ = (nextSet_ + 1) % sets;
                }
            }
            b.valid = true;
        }
        run.tookAhead = tookAhead;
    }

    // The readiness of a group taken (the next groups' size) and the groups run ahead after the current one.
    void DevAhead(std::uint32_t count, const DeviceSample &incumbent) {
        DevRun &run = devRun_;
        if (run.cancelled) return;
        // the batches run ahead are judged with this batch's time, not with that of a batch taken (GpuBatch::currentSeconds)
        const double judged = clock_.currentSeconds;
        const bool clocks = gpuTargets_ && judged != run.now;
        if (clocks) {
            clock_.currentSeconds = run.now;
            if (readsClock_) BuildPrefix(false, incumbent);
        }
        const tw::gpu::JudgeConfig jc = GpuJudgeConfig(incumbent);
        const bool finishTime = config_.evaluator.kind == CudaSearchEvaluatorKind::FinishTime;
        const std::uint32_t chunk = gpuChunk_ == 0u ? std::max(1u, count) : gpuChunk_;
        const bool tookAhead = run.tookAhead;
        DevTimes &times = run.times;
        const int sets = gpu_->Sets();
        const bool oneChunk = count <= chunk;
        const std::uint32_t depth = !gpuAhead_ || !oneChunk ? 0u : finishTime ? (lastBatchChanged_ ? 0u : 1u) : gpuDepth_;
        const std::uint32_t most = !gpuAhead_ || !oneChunk || finishTime ? 1u : std::max(1u, std::min(gpuGroup_, chunk / count));
        auto room = [&](std::uint64_t at, std::uint32_t batches) {   // ids at.. of `batches` batches, and the next batch after them
            return at <= std::numeric_limits<std::uint64_t>::max() - static_cast<std::uint64_t>(batches + 1u) * count &&
                   SameBaseline(devAhead_.front().first, at, static_cast<std::uint64_t>(batches) * count);
        };
        // A batch not run ahead runs alone (its latency is the caller's), and so does the batch run ahead after it. Later
        // groups: a group's first batch already done when taken (the batch run ahead filled the tail of the one before:
        // light sessions) keeps the next groups at one batch; one still running doubles them, up to `most` (the longest
        // jobs set a kernel's span: more jobs a lane, longest first, under one span).
        if (!tookAhead) {
            devGroupNext_ = 1u;
        } else if (devAhead_.front().taken == 0u) {
            const DevBatch &f = devAhead_.front();
            // done, or done within a millisecond (a batch run ahead that ends with the one before it: light sessions)
            auto done = [&] { return f.waited || (gpuReadyLanes_ ? gpu_->LanesDone(f.sets[0]) : gpu_->Ready(f.sets[0])); };
            bool ready = done();
            // (within gpuReadyUs_ of DevTake: Execute makes the batch's slots in between)
            for (const auto until = run.taken + std::chrono::microseconds(gpuReadyUs_); !ready && Clock::now() < until;) {
                std::this_thread::yield();
                ready = done();
            }
            // a group that started on an idle device (the one before it was done when it was submitted) says nothing
            if (gpuGroupAlways_ || (!ready && f.overlapped)) devGroupNext_ = std::min(2u * devGroupNext_, most);
            else if (ready) devGroupNext_ = 1u;
        }
        DevBatch &b = devAhead_.front();
        const std::uint32_t part = b.taken;
        // groups after the current one, up to `depth` (the current one keeps its set until its last batch is taken: a
        // set per group in flight, Sets() = depth + 1)
        bool ranAhead = false;
        // a first group (DevTake): its batches after the first are the ones run ahead; the batches after the group run ahead once its
        // last batch is taken (FOREVERVALIDATOR_TWIN_SEARCH_GPU_FIRST_AHEAD, measurement: =1, at once, their lanes in the group's tail:
        // offroad 16,384 x 2 2.19M against 2.62M, pressforward 16,384 x 8 1.42M against 1.56M; =follow, at once, their lanes after the
        // group's outcomes (SearchEngine::MarkPost): pressforward 16,384 x 2 1.42M against 1.53M, x 8 1.59M against 1.58M)
        const bool firstHead = b.firstGroup && part + 1u < b.batches;
        if (!(firstHead && gpuFirstAhead_ == 0)) {
            while (devAhead_.size() < 1u + depth) {
                const DevBatch &back = devAhead_.back();
                const std::uint64_t at = back.first + static_cast<std::uint64_t>(back.batches) * count;
                // (one batch while promotions are recent: a promotion drops the batches after the one it keeps, a group's
                // with them)
                std::uint32_t g = batchesSincePromotion_ < promoteCalm_ ? 1u : std::min(devGroupNext_, most);
                while (g > 1u && !room(at, g)) --g;
                if (!room(at, g)) break;
                DevBatch n;
                n.overlapped = !(back.waited || gpu_->LanesDone(back.sets.back()));
                n.first = at;
                n.count = count;
                n.batches = g;
                n.version = programVersion_;
                n.jc = jc;
                n.sets.assign(1u, 0);
                n.lo.assign(1u, 0u);
                n.hi.assign(1u, count * g);
                // its lanes start as the batches before it leave the device's slots (FOLLOW=1: once this batch's kernel has ended)
                const bool follow = gpuFollow_ || (gpuFollowTaken_ && tookAhead) || (firstHead && gpuFirstAhead_ == 2);
                DevSubmit(n, 0u, nextSet_, jc, times, follow && devAhead_.size() == 1u ? b.sets[0] : -1);
                nextSet_ = (nextSet_ + 1) % sets;
                n.valid = true;
                devAhead_.push_back(std::move(n));
                ranAhead = true;
            }
        }
        if (clocks) {
            clock_.currentSeconds = judged;
            if (readsClock_) BuildPrefix(false, incumbent);
        }
        run.tookAhead = tookAhead;
        run.ranAhead = ranAhead;
        run.part = part;
    }

    void DevEnd(std::uint64_t first, const DeviceSample &incumbent, const std::function<bool()> &cancel,
                std::vector<SlotResult> &slots) {
        DevRun &run = devRun_;
        if (run.cancelled) {
            for (SlotResult &r : slots) {
                r.status = SlotStatus::Cancelled;
                r.active = false;
            }
            return;
        }
        const std::uint32_t count = static_cast<std::uint32_t>(slots.size());
        const std::uint32_t chunks = run.chunks, part = run.part;
        const bool tookAhead = run.tookAhead, ranAhead = run.ranAhead;
        const std::uint64_t a0 = run.a0;
        const int sets = gpu_->Sets();
        std::vector<std::vector<std::uint32_t>> &reruns = run.reruns;
        DevTimes &times = run.times;
        DevBatch &b = devAhead_.front();
        if (b.batches > 1u) {
            DevFinish(b, 0u, incumbent, slots, reruns, times, part);
        } else {
            const std::uint32_t pending = std::min<std::uint32_t>(chunks, static_cast<std::uint32_t>(sets));
            for (std::uint32_t k = chunks - pending; k < chunks; ++k) DevFinish(b, k, incumbent, slots, reruns, times);
        }
        if (++b.taken == b.batches) devAhead_.pop_front();
        const bool runAhead = ranAhead || !devAhead_.empty();
        const std::uint64_t a1 = Tsc();
        std::size_t rerunCount = 0u;
        Worker &w0 = *workers_[0];
        for (const auto &list : reruns) {
            for (const std::uint32_t slot : list) {   // the CPU's run: generated again, the serial path
                ++rerunCount;
                if (OneByOne()) {
                    slots[slot] = SlotResult{};
                    RunSlot(w0, first, slot, false, incumbent, cancel, &slots[slot]);
                    continue;
                }
                std::vector<SlotWork> work(1u);
                PrepareSlot(w0, first, slot, false, incumbent, cancel, &slots[slot], &work[0]);
                if (work[0].physics) {
                    JobDeal deal(std::vector<std::uint32_t>{0u}, 1u);
                    RunJobs(w0, 0u, slot, slots, work, deal, 1, cancel);
                }
            }
        }
        const std::uint64_t a2 = Tsc();
        w0.times.physics += static_cast<std::uint64_t>(times.kernelMs * tscPerMs_);
        longestLaunchMs_ = std::max(longestLaunchMs_, times.longestKernelMs);
        launches_ += times.launches;
        if (trace_) {
            std::fprintf(stderr,
                         "twin gpu batch (device): %u slots in %u chunks%s%s (groups of %u next), %llu physics, %llu jobs (%zu again on the CPU), %.3f ms "
                         "(%.3f before it): submit %.3f, wait %.3f, results %.3f, after %.3f; generation %.3f ms, lanes %.3f ms (%u launches, longest %.3f), jobs to outcomes %.3f ms, "
                         "%llu ticks, %.2f substeps/tick\n",
                         count, chunks, tookAhead ? " (run ahead)" : "", runAhead ? " (next run ahead)" : "", devGroupNext_,
                         static_cast<unsigned long long>(times.physics), static_cast<unsigned long long>(times.jobs), rerunCount,
                         double(a2 - a0) / tscPerMs_, run.e0 != 0u && run.e0 <= a0 ? double(a0 - run.e0) / tscPerMs_ : 0.0,
                         double(times.submit) / tscPerMs_, double(times.wait) / tscPerMs_,
                         double(times.results) / tscPerMs_, double(a2 - a1) / tscPerMs_, times.genMs, times.kernelMs, times.launches,
                         times.longestKernelMs, times.outMs,
                         static_cast<unsigned long long>(times.ticks), times.ticks ? double(times.substeps) / double(times.ticks) : 0.0);
        }
    }
#else
    void RunGpuBatch(std::uint64_t, std::uint32_t, bool, const DeviceSample &, const std::function<bool()> &,
                     std::vector<SlotResult> &) {}
#endif

    // Re-simulates the winner on the verifier (FV reference from tick 0, or
    // optimized_cpu from the branch), including the full Custom window.
    bool Verify(const SlotResult &winner, const DeviceSample &incumbent) {
        const auto v0 = Clock::now();
        Worker w(program_);
        w.physics.reset(verifier_.release());
        BuildTicks(winner.events, &w.ticks);
        bool ok = verifierBackend_ == "reference" ? VerifierToBranchOn(*static_cast<FvPhysics *>(w.physics.get()))
                                                 : true;
        DeviceSample sample{};
        const bool scripted = config_.evaluator.kind == CudaSearchEvaluatorKind::Scripted;
        std::shared_ptr<const ReplaySimulationInstanceClone> scoringClone;
        if (ok) {
            // Evaluate exactly as a candidate, then compare scores.
            ok = SimulateVerifier(w, winner, incumbent, &sample,
                                  scripted && config_.captureBestState ? &scoringClone : nullptr);
        }
        verifier_.reset(static_cast<FvPhysics *>(w.physics.release()));
        metrics_.winnerVerified = ok;
        metrics_.winnerVerifiedScore = sample.score;
        metrics_.winnerVerificationMatched = ok && sample.valid == winner.best.valid &&
                                             sample.score == winner.best.score &&
                                             sample.evaluationTick == winner.best.evaluationTick;
        if (scripted && metrics_.winnerVerificationMatched) {
            const auto count = scripted_lines::InSample(sample.scriptedObjectiveCount);
            metrics_.winnerVerificationMatched = sample.timeMs == winner.best.timeMs &&
                    sample.scriptedObjectiveCount == winner.best.scriptedObjectiveCount && SameMoreLines(sample, winner.best) &&
                    std::equal(sample.objectiveScores, sample.objectiveScores + count, winner.best.objectiveScores) &&
                    std::equal(sample.metricValues, sample.metricValues + count, winner.best.metricValues);
        }
        // The winner's captured state: FV at the winning tick, not the
        // end of the observation that folded in later Custom objectives.
        if (ok && config_.captureBestState) {
            const std::shared_ptr<const ReplaySimulationInstanceClone> clone = scripted
                    ? std::move(scoringClone) : verifier_->Session().CaptureRuntimeClone();
            globalBestStateValid_ =
                    clone && EncodeCudaCandidateState(*clone, source_.validationSeed, bestControlCursor_, 0u,
                                                      clone->randomState, &globalBestState_) ==
                                     CudaStateConversionResult::Success;
        }
        metrics_.verificationMilliseconds += Ms(v0, Clock::now());
        return ok;
    }

    bool SimulateVerifier(Worker &w, const SlotResult &winner, const DeviceSample &incumbent, DeviceSample *out,
                          std::shared_ptr<const ReplaySimulationInstanceClone> *scoringClone) {
        // Most targets need only the winning tick. Custom has an independent
        // best per objective, so verify all of them and capture that tick
        // separately if requested.
        const std::uint32_t stop = winner.best.evaluationTick;
        const std::uint32_t firstEvaluationTick =
                static_cast<std::uint32_t>((config_.evaluationStartTimeMs - config_.branchTimeMs) /
                                                   config_.tickDurationMs -
                                           1);
        const bool scripted = config_.evaluator.kind == CudaSearchEvaluatorKind::Scripted;
        const std::uint32_t scoringTick = firstEvaluationTick + stop;
        const std::uint32_t lastTick = scripted ? timelineTickCount_
                : std::min(timelineTickCount_, scoringTick + 1u);
        const std::uint32_t saved = timelineTickCount_;
        timelineTickCount_ = lastTick;
        VerifierCapture capture{scoringTick, {}};
        const SlotStatus status = Simulate(w, winner.best.candidateId, winner.best.candidateSlot, !winner.best.mutation,
                                           winner.best.eventCount, incumbent, nullptr, out,
                                           scoringClone ? &capture : nullptr);
        timelineTickCount_ = saved;
        if (scoringClone) *scoringClone = std::move(capture.clone);
        bestControlCursor_ = source_.branchCursor + (scripted ? scoringTick + 1u : lastTick);
        return status == SlotStatus::Success;
    }

    bool VerifierToBranch(std::string *diagnostic) { return VerifierToBranchOn(*verifier_, diagnostic); }

    // FV reference: tick 0 up to the branch on the sandbox's own timeline.
    bool VerifierToBranchOn(FvPhysics &physics, std::string *diagnostic = nullptr) {
        if (!source_.startSession(physics.Session())) {
            if (diagnostic) *diagnostic = "twin search: FV reference session could not be restarted";
            return false;
        }
        if (source_.branchCursor != 0u &&
            physics.Session().AdvanceIncremental(source_.timeline, 0u, source_.branchCursor).result !=
                    ReplaySimulationRunResult::Success) {
            if (diagnostic) *diagnostic = "twin search: FV reference could not replay to the branch";
            return false;
        }
        return true;
    }

    // BetterSample (cuda_search_winner_selection.cuh) as a choice: true when it returns `right`.
    static bool BetterPicksRight(const DeviceSample &left, const DeviceSample &right, bool maximize) {
        if (left.valid != right.valid) return !left.valid;
        if (!left.valid) return false;
        if (left.score != right.score) return maximize ? !(left.score > right.score) : !(left.score < right.score);
        if (left.eventCount != right.eventCount) return !(left.eventCount < right.eventCount);
        return !(left.logicalOrder <= right.logicalOrder);
    }

    CudaSearchBatchExecution Execute(std::uint64_t first, std::uint32_t count, bool baseline,
                                     const std::function<bool()> &cancel) noexcept {
        CudaSearchBatchExecution result;
        result.firstCandidateId = first;
        result.candidateCount = count;
        result.admittedCandidateCount = count;
        if (!conditionHealthy_) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic = "Twin condition table is unavailable after a failed upload";
            return result;
        }
        try {
            if ((!baseline && !baselineEvaluated_) || count == 0u || count > config_.maximumBatchSize) {
                result.status = CudaSearchStatus::InvalidArgument;
                result.diagnostic = !baselineEvaluated_ && !baseline
                                            ? "twin baseline must be evaluated before mutation batches"
                                            : "invalid twin search batch size";
                return result;
            }
            const auto w0 = Clock::now();
#if FOREVERVALIDATOR_TWIN_GPU
            devRun_.e0 = Tsc();   // trace: Execute's start
#endif
            metrics_ = TwinSearchHostMetrics{};
            longestLaunchMs_ = 0.0;
            launches_ = 0u;
            metrics_.threads = threads_;
            metrics_.verificationBackend = verifierBackend_;
            result.evaluationCurrentTimeSeconds =
                    std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
            clock_.currentSeconds = result.evaluationCurrentTimeSeconds;
            clock_.lastImprovementSeconds = config_.condition ? config_.condition->lastImprovementTimeSeconds : 0.0;
            clock_.lastRestartSeconds = config_.condition ? config_.condition->lastRestartTimeSeconds : 0.0;
            DeviceSample incumbent = globalBest_;
            incumbent.logicalOrder = 0u;
            incumbent.candidateSlot = InvalidCandidateSlot;
            tmnf::simulation::DeterministicExecutionScope scope;
            if (!scope.Established() && !tmnf::simulation::DeterministicExecutionScope::IsActive()) {
                result.status = CudaSearchStatus::DeviceFailure;
                result.diagnostic = "deterministic execution mode is unavailable";
                return result;
            }
            for (auto &w : workers_) w->times = StageTimes{};
            const bool recording = workers_[0]->recorder != nullptr && workers_[0]->recorder->Active();
            eventsOmitted_ = false;
#if FOREVERVALIDATOR_TWIN_GPU
            // the device path's batch submitted before its slots are made (16,384 slots are 6 MB: the host's first touch of
            // them overlaps the device's generation instead of preceding it)
            std::optional<KeptBatch> kept;
            if (kept_) {   // a batch kept across a promotion: for these ids only
                if (!config_.orderedAdmission && !baseline &&
                    kept_->first == first && kept_->slots.size() == count) kept = std::move(kept_);
                kept_.reset();
            }
            const bool devEarly =
                    twinWorld_ && gpu_ && gpuGen_ && !config_.orderedAdmission && aroundWalls_ == nullptr &&
                    !baseline && !recording && !checkBranching_ && DevEarly(count);
            if (devEarly && !kept) DevTake(first, count, incumbent, cancel, nullptr);
#else
            constexpr bool devEarly = false;
            constexpr bool kept = false;
#endif
            std::vector<SlotResult> slots(count);
#if FOREVERVALIDATOR_TWIN_GPU
            waitCancel_ = &cancel;
            struct Forget { const std::function<bool()> **asked; ~Forget() { *asked = nullptr; } } forget{&waitCancel_};
#endif
            if (kept) {
#if FOREVERVALIDATOR_TWIN_GPU
                slots = std::move(kept->slots);
                eventsOmitted_ = true;
                // the device on the batch after it meanwhile (the next Execute takes it as run ahead), unless the promotion
                // submitted it (OverlapsPromotion)
                if (devEarly && devAhead_.empty() && first <= std::numeric_limits<std::uint64_t>::max() - 2ull * count) {
                    DevTake(first + count, count, incumbent, cancel, nullptr);
                }
#endif
            } else if (devEarly) {
#if FOREVERVALIDATOR_TWIN_GPU
                DevAhead(count, incumbent);
                DevEnd(first, incumbent, cancel, slots);
                result.evaluationCurrentTimeSeconds = clock_.currentSeconds;   // (a batch run ahead: when it was judged)
#endif
            } else if (twinWorld_ && gpu_ && !recording && !checkBranching_) {
                RunGpuBatch(first, count, baseline, incumbent, cancel, slots);
                result.evaluationCurrentTimeSeconds = clock_.currentSeconds;   // (a batch run ahead: when it was judged)
            } else if (twinWorld_ && batchPath_ && !recording && !checkBranching_) {
                RunTwinBatch(first, count, baseline, incumbent, cancel, slots);
            } else if (ScriptLanesRun(count, baseline)) {
                std::atomic<std::uint32_t> next{0u};
                if (threads_ == 1u) RunScriptLanes(*workers_[0], first, count, next, incumbent, cancel, slots);
                else if (!pool_->Run([&](std::uint32_t t) { RunScriptLanes(*workers_[t], first, count, next, incumbent, cancel, slots); }))
                    throw std::bad_alloc();
            } else if (threads_ == 1u) {
                for (std::uint32_t slot = 0; slot < count; ++slot) {
                    RunSlot(*workers_[0], first, slot, baseline, incumbent, cancel, &slots[slot]);
                }
            } else {
                std::atomic<std::uint32_t> next{0u};
                if (!pool_->Run([&](std::uint32_t t) {
                        for (std::uint32_t slot = next++; slot < count; slot = next++) {
                            RunSlot(*workers_[t], first, slot, baseline, incumbent, cancel, &slots[slot]);
                        }
                    })) {
                    throw std::bad_alloc();
                }
            }
            for (auto &w : workers_) {
                metrics_.generationMilliseconds += static_cast<double>(w->times.generation) / tscPerMs_;
                metrics_.physicsMilliseconds += static_cast<double>(w->times.physics) / tscPerMs_;
                metrics_.evaluationMilliseconds += static_cast<double>(w->times.evaluation) / tscPerMs_;
                metrics_.simulatedTicks += w->times.ticks;
                metrics_.sharedPrefixTicks += w->sharedPrefixTicks;
                w->sharedPrefixTicks = 0u;
            }
            const auto f0 = Clock::now();
            // FinalizeSearchBatchKernel: status, counts, improvement count.
            result.status = CudaSearchStatus::Success;
            // One pass over the slots (16,384 slots are 6 MB): the counts, the improvement walk (mutation batches) and the
            // candidate-best reduction (BetterSample over incumbent + slots; its pick and the walk by reference: no 330-byte
            // copy per slot), each in slot order as three passes would be.
            const bool scripted = config_.evaluator.kind == CudaSearchEvaluatorKind::Scripted;
            const DeviceSample *walk = &incumbent;
            const DeviceSample *pick = &incumbent;
            const bool ordered = config_.orderedAdmission && !baseline;
            for (std::uint32_t slot = 0u; slot < count; ++slot) {
                const SlotResult &s = slots[slot];
                if (s.status == SlotStatus::Cancelled) result.status = CudaSearchStatus::Cancelled;
                else if (s.status == SlotStatus::CapacityExceeded) result.status = CudaSearchStatus::CapacityExceeded;
                else if (s.status == SlotStatus::Unsupported)
                    result.status = CudaSearchStatus::UnsupportedPhysicsTransition;
                if (s.active) {
                    ++result.evaluatedCandidateCount;
                    result.evaluatorCalls += evaluationTickCount_;
                }
                result.totalMutationCount += s.mutationCount;
                if (ordered) {
                    if (pick == &incumbent &&
                        ordered_search_admission::Improves(s.best, incumbent, maximize_, scripted, s.best.more.data(), incumbent.more.data())) {
                        pick = &s.best;
                        result.admittedCandidateCount = slot + 1u;
                        result.mutationImprovementCount = 1u;
                    }
                    continue;
                }
                if (scripted) {   // SelectScriptedWinnerKernel: the first to dominate the incumbent so far
                    if (StrictlyDominates(s.best, *walk)) {
                        if (!baseline) ++result.mutationImprovementCount;
                        walk = &s.best;
                    }
                    pick = walk;
                    continue;
                }
                if (!baseline && StrictlyBetter(s.best, *walk, maximize_)) {
                    ++result.mutationImprovementCount;
                    walk = &s.best;
                }
                if (BetterPicksRight(*pick, s.best, maximize_)) pick = &s.best;
            }
            const DeviceSample winner = *pick;
            std::vector<CudaSearchScoringReading> scoringReadings;
            if (winner.valid && winner.candidateSlot < count && slots[winner.candidateSlot].best.valid) {
                SlotResult &s = slots[winner.candidateSlot];
                if (eventsOmitted_ && s.events.empty()) {   // the device path keeps no events: the winner's again
                    twin_search::GeneratedCandidate again;
                    workers_[0]->generator.Generate(first + winner.candidateSlot, baseline, &again);
                    s.events = std::move(again.events);
                }
                if (!config_.scoringReadFields.empty() && result.status == CudaSearchStatus::Success) {
                    if (!twinWorld_) throw std::runtime_error("native Twin scoring reads require Twin physics");
                    const auto r0 = Clock::now();
                    Worker &worker = *workers_[0];
                    BuildTicks(s.events, &worker.ticks);
#if FOREVERVALIDATOR_TWIN_GPU
                    if (s.gpuScoringStart) {
                        // This slot was scored on the device, not on the
                        // host prefix or a requested CPU fallback. Reuse
                        // the identical start state and controls there.
                        const auto firstEvaluationTick = static_cast<std::uint64_t>(
                                (config_.evaluationStartTimeMs - config_.branchTimeMs) / config_.tickDurationMs - 1);
                        const std::uint64_t scoredTick = firstEvaluationTick + winner.evaluationTick;
                        const std::uint32_t from = *s.gpuScoringStart;
                        if (!gpu_ || scoredTick < from || scoredTick >= worker.ticks.size())
                            throw std::runtime_error("invalid Twin GPU scoring tick");
                        const auto ticks = static_cast<std::uint32_t>(scoredTick - from + 1u);
                        std::vector<std::uint32_t> controls;
                        controls.reserve(ticks);
                        for (std::uint64_t t = from; t <= scoredTick; ++t)
                            controls.push_back(TwinPhysics::ToTwinControl(worker.ticks[t]));
                        std::vector<std::uint32_t> fields;
                        fields.reserve(config_.scoringReadFields.size());
                        for (const auto field : config_.scoringReadFields)
                            fields.push_back(static_cast<std::uint32_t>(field));
                        std::vector<tw::gpu::ScoringReading> captured;
                        tw::gpu::SearchJob job;
                        job.start = from;
                        job.firstTick = from;
                        job.before = from != 0u ? TwinPhysics::ToTwinControl(worker.ticks[from - 1u]) : 0u;
                        job.ticks = ticks;
                        std::string error;
                        DropAhead();       // the probe takes one of the job sets
                        DropHostAhead();
                        if (!gpu_->CaptureScoringReadings(GpuJudgeConfig(incumbent), job,
                                                          controls.data(), controls.size(),
                                                          fields, &captured, &error))
                            throw std::runtime_error(error);
                        scoringReadings.reserve(captured.size());
                        for (const auto &read : captured) {
                            scoringReadings.push_back({static_cast<CudaSearchConditionValue>(read.source),
                                                       read.x, read.y, read.z, read.vector});
                        }
                        if (trace_) std::fprintf(stderr, "twin gpu native scoring snapshot: candidate %llu at tick %llu\n",
                                static_cast<unsigned long long>(winner.candidateId),
                                static_cast<unsigned long long>(scoredTick));
                    } else
#endif
                    {
                        // Host-prefix and CPU-fallback samples were judged
                        // on CPU Twin. Replay on that judge, not FV exact.
                        DeviceSample repeated{};
                        std::uint32_t replayFirst = 0u;
                        const auto eventCount = static_cast<std::uint32_t>(s.events.size());
                        // (OneByOne: the worker's own physics; it has no batch runner)
                        const SlotStatus replay = OneByOne()
                                ? Simulate(worker, winner.candidateId, winner.candidateSlot, baseline, eventCount,
                                           incumbent, std::function<bool()>(), &repeated, nullptr, &scoringReadings)
                                : SimulateTwinOnce(worker, winner.candidateId, winner.candidateSlot, baseline,
                                                   eventCount, incumbent, false, &repeated, &replayFirst,
                                                   &scoringReadings);
                        if (replay != SlotStatus::Success || !repeated.valid ||
                            repeated.score != winner.score || repeated.timeMs != winner.timeMs ||
                            repeated.evaluationTick != winner.evaluationTick ||
                            repeated.scriptedObjectiveCount != winner.scriptedObjectiveCount ||
                            !std::equal(repeated.objectiveScores,
                                        repeated.objectiveScores + scripted_lines::InSample(repeated.scriptedObjectiveCount),
                                        winner.objectiveScores) ||
                            !std::equal(repeated.metricValues,
                                        repeated.metricValues + scripted_lines::InSample(repeated.scriptedObjectiveCount),
                                        winner.metricValues) ||
                            !SameMoreLines(repeated, winner) ||
                            scoringReadings.size() != config_.scoringReadFields.size()) {
                            throw std::runtime_error("the native Twin scoring state did not reproduce");
                        }
                    }
                    metrics_.verificationMilliseconds += Ms(r0, Clock::now());
                }
                globalBest_ = s.best;
                globalBestEvents_ = s.events;
                globalBestMutationCount_ = s.mutationCount;
                globalBestStateValid_ = false;
                result.bestChanged = true;
                metrics_.selectionMilliseconds += Ms(f0, Clock::now());
                if (verifier_) Verify(s, incumbent);
            } else {
                metrics_.selectionMilliseconds += Ms(f0, Clock::now());
            }
            const auto a0 = Clock::now();
            if (globalBest_.valid) {
                CudaSearchBest &best = result.best;
                best.scoringReadings = std::move(scoringReadings);
                best.valid = true;
                best.mutation = globalBest_.mutation;
                best.stateCaptured = config_.captureBestState && globalBestStateValid_;
                best.candidateId = globalBest_.candidateId;
                best.mutationCount = globalBestMutationCount_;
                best.evaluationTick = globalBest_.evaluationTick;
                best.score = globalBest_.score;
                best.timeMs = globalBest_.timeMs;
                best.detail0 = globalBest_.detail0;
                best.detail1 = globalBest_.detail1;
                best.scriptedObjectiveCount = globalBest_.scriptedObjectiveCount;
                for (std::uint32_t i = 0u; i < scripted_lines::InSample(globalBest_.scriptedObjectiveCount); ++i) {
                    best.objectiveScores[i] = globalBest_.objectiveScores[i];
                    best.metricValues[i] = globalBest_.metricValues[i];
                }
                best.moreRows = globalBest_.more;
                if (best.stateCaptured) best.state = std::make_shared<CudaCandidateState>(globalBestState_);
                best.inputs = program_.immutablePrefix;
                for (CudaSearchInputEvent e : globalBestEvents_) {
                    best.inputs.push_back(cuda_search_detail::AbsoluteSuffixEvent(e, program_.mutableFromTimeMs));
                }
                for (CudaSearchInputEvent e : program_.immutableTail) {
                    best.inputs.push_back(cuda_search_detail::AbsoluteSuffixEvent(e, program_.mutableFromTimeMs));
                }
            }
            lastBatchChanged_ = result.bestChanged;
            if (baseline && result.status == CudaSearchStatus::Success) baselineEvaluated_ = true;
            if (result.status != CudaSearchStatus::Success && result.diagnostic.empty()) {
                result.diagnostic = std::string("twin search batch status: ") + CudaSearchStatusName(result.status);
            }
            PassAroundWallsOn(false);
            metrics_.selectionMilliseconds += Ms(a0, Clock::now());
            metrics_.wallMilliseconds = Ms(w0, Clock::now());
            result.kernelMilliseconds = metrics_.wallMilliseconds;
            // (GPU: its launches and the longest; CPU: none)
            result.simulationLaunches = launches_;
            result.longestLaunchMilliseconds = longestLaunchMs_;
            result.simulationKernelMilliseconds = metrics_.physicsMilliseconds;
            result.mutationKernelMilliseconds = metrics_.generationMilliseconds;
            result.winnerKernelMilliseconds = metrics_.selectionMilliseconds;
            result.winnerStateCaptureKernelMilliseconds = metrics_.verificationMilliseconds;
            return result;
#if FOREVERVALIDATOR_TWIN_GPU
        } catch (const GivenUp &) {
            GiveUp();
            result.status = CudaSearchStatus::Cancelled;
            result.diagnostic = std::string("twin search batch status: ") + CudaSearchStatusName(result.status);
            return result;
#endif
        } catch (const std::bad_alloc &) {
            result.status = CudaSearchStatus::CapacityExceeded;
            result.diagnostic = "twin search host allocation failed";
            return result;
        } catch (const std::exception &e) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic = std::string("twin search failed: ") + e.what();
            return result;
        } catch (...) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic = "twin search failed: unknown exception";
            return result;
        }
    }

    // EvaluateSearchState; around walls, the corners its queries need filled first (FillMissedCorners) and
    // the tick evaluated again. Queries hold the tables shared, a fill holds them alone.
    DeviceSample EvaluateTick(const CudaCandidatePhysicsState &state, const GmVec3 &previousPosition,
                              const GmVec3 &previousVelocity, double previousTimeMs, double currentTimeMs,
                              std::uint32_t stuntsScore, bool *reported) const {
        if (aroundWalls_ == nullptr) {
            return twin_search::EvaluateSearchState(config_.evaluator, state, previousPosition, previousVelocity,
                                                    previousTimeMs, currentTimeMs, stuntsScore, reported);
        }
        std::uint32_t &misses = forevervalidator::experimental::around_walls::detail::HostMisses();
        for (;;) {
            bool again = *reported;
            {
                std::shared_lock<std::shared_mutex> lock(aroundWallsMutex_);
                misses = 0u;
                const DeviceSample sample = twin_search::EvaluateSearchState(
                        config_.evaluator, state, previousPosition, previousVelocity, previousTimeMs, currentTimeMs,
                        stuntsScore, &again);
                if (misses == 0u) {
                    *reported = again;
                    return sample;
                }
            }
            FillMissedCorners();
        }
    }
    // The corners the tables' missed bits name, as CudaSearchExecutor's FillMissedAroundWallsCorners
    // (aroundWallsFilled passes each table on).
    void FillMissedCorners() const {
        namespace around_walls = forevervalidator::experimental::around_walls;
        std::unique_lock<std::shared_mutex> lock(aroundWallsMutex_);
        for (std::uint32_t trigger = 0u; trigger < config_.evaluator.distanceTriggerCount; ++trigger) {
            if (config_.evaluator.distanceTriggerMotions[trigger] != 0u) continue;   // (has no table)
            unsigned char *bytes = aroundWalls_ + config_.evaluator.aroundWallsOffsets[trigger];
            around_walls::Header header;
            std::memcpy(&header, bytes, sizeof header);
            auto *words = reinterpret_cast<std::uint32_t *>(bytes + header.missed);
            if (words[0] == 0u) continue;
            const auto *corners = reinterpret_cast<const around_walls::Corner *>(bytes + header.corners);
            const std::size_t wordCount = around_walls::MissedBytes(header.cornerCount) / 4u;
            bool filled = false;
            for (std::size_t word = 1u; word < wordCount; ++word) {
                for (std::uint32_t bit = 0u; words[word] != 0u && bit < 32u; ++bit) {
                    const std::uint64_t corner = (word - 1u) * 32u + bit;
                    if ((words[word] >> bit & 1u) != 0u && corners[corner].direct == around_walls::kCornerUnfilled) {
                        around_walls::FillCorner(bytes, corner);
                        filled = true;
                    }
                }
            }
            std::memset(words, 0, wordCount * 4u);
            if (filled) aroundWallsToPass_[trigger] = 1u;
        }
    }
    // Hands the tables with newly filled corners back to the caller (aroundWallsFilled copies a whole
    // table: megabytes, so not after each corner): at a batch's end once a second, and at the end.
    void PassAroundWallsOn(bool last) noexcept {
        if (aroundWallsToPass_.empty() || !config_.aroundWallsFilled) return;
        const auto now = Clock::now();
        if (!last && now - aroundWallsPassed_ < std::chrono::seconds(1)) return;
        try {
            for (std::size_t trigger = 0u; trigger < aroundWallsToPass_.size(); ++trigger) {
                if (aroundWallsToPass_[trigger] == 0u) continue;
                aroundWallsToPass_[trigger] = 0u;
                config_.aroundWallsFilled(static_cast<std::uint32_t>(trigger),
                                          aroundWalls_ + config_.evaluator.aroundWallsOffsets[trigger]);
            }
        } catch (...) {   // (the caller's tables stay less filled: its next search fills them again)
        }
        aroundWallsPassed_ = Clock::now();
    }

    CudaSearchExecutorConfiguration config_;
    TwinSearchExecutorSource source_;
    twin_search::MutationProgram program_;
    std::shared_ptr<const ReplaySimulationInstanceClone> branch_;
    // the judge's: the race's constants, the search loop's clock (Execute), the table bytes around walls
    ReplayRaceProgress race_{};
    std::uint32_t replayPlayMode_ = 0u;
    twin_search::ProgramClock clock_;
    bool fullState_ = false;            // the judge reads more than the body (TwinPhysics::ReadFull)
    bool readsRunTimes_ = false;        // its programs read the last improvement's or restart's time
    bool readsClock_ = false;           // its programs read the current time
    bool perCandidatePrefix_ = false;   // its programs read the iteration: no prefix judged once for all
    bool gpuTargets_ = false;           // the GPU judges with FV's evaluator code (tw_gpu_judge.cuh)
    unsigned char *aroundWalls_ = nullptr;
    mutable std::shared_mutex aroundWallsMutex_;
    mutable std::vector<std::uint8_t> aroundWallsToPass_;   // per trigger: corners filled since handed on
    Clock::time_point aroundWallsPassed_{};
    std::vector<ReplayControlTick> trailTicks_;   // BuildTrail
    std::uint64_t trailRevision_ = 0u;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::unique_ptr<FvPhysics> verifier_;
    // Twin mode (not delegate): the world and the imported branch state.
    std::shared_ptr<const experimental::twin::TwinWorld> twinWorld_;
    experimental::twin::TwinState twinBranch_{};
    std::unique_ptr<stunts::CandidateSidecar> stuntsBranch_;
    std::shared_ptr<const tw::fv::ScriptStart> scriptStart_;   // a map with scripts
    // On the processor each worker follows its candidates with its own CandidatePhysics from the branch on.
    bool OneByOne() const { return stuntsBranch_ != nullptr || scriptStart_ != nullptr; }
    // branchAtFirstChange: the baseline's controls, and its state and events after every tick.
    std::vector<experimental::twin::TwinControl> snapControls_;
    std::vector<experimental::twin::TwinState> snapStates_;
    std::vector<experimental::twin::TwinEvents> snapEvents_;
    std::unique_ptr<SearchRecorder> recorder_;
    bool checkBranching_ = false;                      // FOREVERVALIDATOR_TWIN_SEARCH_CHECK=1
    std::unique_ptr<WorkerPool> pool_;                 // the session's threads, across batches
    bool batchPath_ = false;                           // twin: the lane runner (header comment)
    int lanes_ = 16;
    bool dedupe_ = true;
    bool longestFirst_ = true;
    int laneMin_ = 16;   // jobs per worker below which a batch runs serially (FOREVERVALIDATOR_TWIN_SEARCH_LANE_MIN)
    bool trace_ = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_TRACE") != nullptr;   // per-batch phase times (stderr)
    std::atomic<std::uint64_t> checked_{0u}, checkDifferent_{0u};
    std::vector<PrefixJudge> prefix_;                  // BuildPrefix: the baseline's judge after every tick
    std::shared_ptr<const PrefixHistory> prefixHistory_;   // and its history of the latest ticks (null: none kept)
    std::uint32_t prefixStop_ = std::numeric_limits<std::uint32_t>::max();
    TickJudge::Verdict prefixStopVerdict_ = TickJudge::Verdict::Continue;
    bool conditionHealthy_ = true;
    std::uint32_t gpuChunk_ = 131072u;  // FOREVERVALIDATOR_TWIN_SEARCH_GPU_CHUNK (0: the whole batch at once)
    bool gpuLexOrder_ = true;           // FOREVERVALIDATOR_TWIN_SEARCH_GPU_ORDER=length: longest first only
    bool gpuRerunAll_ = false;          // check (FOREVERVALIDATOR_TWIN_SEARCH_GPU_RERUN=1): host-built jobs' device results are all
                                        // taken as lost, so every attempt goes through the CPU rerun
    bool gpuAhead_ = true;              // run the next batch ahead (FOREVERVALIDATOR_TWIN_SEARCH_GPU_AHEAD=0: not)
    std::uint32_t gpuDepth_ = 1u;       // device path: groups run ahead (FOREVERVALIDATOR_TWIN_SEARCH_GPU_AHEAD=n; finish time: 1)
    std::uint32_t gpuGroup_ = 2u;       // device path: batches a kernel (FOREVERVALIDATOR_TWIN_SEARCH_GPU_GROUP; finish time: 1)
    std::uint32_t devGroupNext_ = 1u;   // the next group's batches (doubles from 1 after a batch not run ahead)
    std::uint32_t batchesSincePromotion_ = ~0u;   // mutation batches since the last promotion (Rebaseline)
    std::uint32_t promoteCalm_ = [] {   // FOREVERVALIDATOR_TWIN_PROMOTE_CALM=n: batches after a promotion that run ahead alone
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_PROMOTE_CALM");
        return v != nullptr && *v != '\0' ? static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10)) : 8u;
    }();
    bool gpuReadyLanes_ = [] {          // FOREVERVALIDATOR_TWIN_SEARCH_GPU_READY=stream (measurement): the whole set done, not its lanes
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_READY");
        return v == nullptr || std::strcmp(v, "stream") != 0;
    }();
    std::uint32_t gpuReadyUs_ = [] {    // FOREVERVALIDATOR_TWIN_SEARCH_GPU_READY_US (measurement): how long a group's first batch may take to be done
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_READY_US");
        return v != nullptr ? static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10)) : 1000u;
    }();
    bool gpuGroupAlways_ = [] {         // FOREVERVALIDATOR_TWIN_SEARCH_GPU_GROUP_ALWAYS=1 (check): groups grow whatever the readiness
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_GROUP_ALWAYS");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    std::uint32_t gpuGroupFirst_ = [] { // FOREVERVALIDATOR_TWIN_SEARCH_GPU_GROUP_FIRST=n: a batch not run ahead in a group of n (default: the
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_GROUP_FIRST");   // groups' cap; 0 or 1: alone)
        return v != nullptr && *v != '\0' ? static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10)) : 16u;
    }();
    int gpuFirstAhead_ = [] {           // FOREVERVALIDATOR_TWIN_SEARCH_GPU_FIRST_AHEAD (measurement): run ahead past a first group at once
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_FIRST_AHEAD");   // (1), its lanes after the group's (follow)
        return v == nullptr ? 0 : std::strcmp(v, "1") == 0 ? 1 : std::strcmp(v, "follow") == 0 ? 2 : 0;
    }();
    bool gpuFollow_ = false;            // its lanes wait for this batch's kernel's end (FOREVERVALIDATOR_TWIN_SEARCH_GPU_FOLLOW=1)
    bool gpuFollowTaken_ = false;       // measurement (FOLLOW=taken): only the batches run ahead of a taken batch wait for its lanes' end
    int nextSet_ = 0;                   // the GPU engine's next job set
    std::uint64_t programVersion_ = 0u; // bumped when the mutation program changes (UpdateChangedSegmentCount)
    std::uint32_t gpuTestRerun_ = [] {   // FOREVERVALIDATOR_TWIN_SEARCH_GPU_TEST_RERUN=k (check): every k-th physics slot again on the CPU
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_TEST_RERUN");
        return v != nullptr ? static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10)) : 0u;
    }();
    bool lastBatchChanged_ = true;      // the last batch changed the best (finish time: no run ahead after it)
    bool eventsOmitted_ = false;        // this batch's slots carry no events (the device path): Execute generates the winner's
#if FOREVERVALIDATOR_TWIN_GPU
    std::unique_ptr<tw::gpu::SearchEngine> gpu_;   // FOREVERVALIDATOR_TWIN_SEARCH_ENGINE=gpu
    GpuBatch ahead_;                                // the next batch, run ahead
    std::unique_ptr<twin_search::DeviceGeneration> gpuGen_;   // the per-candidate work on the device (default)
    std::unique_ptr<twin_search::DeviceGeneration> gpuGenSpare_;   // the other baseline's (OverlapsPromotion)
    bool promoteAlone_ = [] {   // FOREVERVALIDATOR_TWIN_PROMOTE_GROUP=1 (measurement): a promotion's first batch grouped as DevTake's
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_PROMOTE_GROUP");
        return v == nullptr || std::strcmp(v, "1") != 0;
    }();
    std::deque<DevBatch> devAhead_;                 // its next batches, run ahead (in order)
    DevRun devRun_;                                 // the batch between DevTake and DevEnd
    std::vector<tw::gpu::JudgeState> devPrefix_;
#else
    std::unique_ptr<int> gpu_;
#endif
    std::string verifierBackend_ = "reference";
    std::uint32_t threads_ = 1u;
    std::uint32_t evaluationTickCount_ = 0u;
    std::uint32_t timelineTickCount_ = 0u;
    bool maximize_ = false;
    bool delegate_ = false;
    double tscPerMs_ = 1.0;
    bool baselineEvaluated_ = false;
    DeviceSample globalBest_{};
    std::vector<CudaSearchInputEvent> globalBestEvents_;
    std::uint32_t globalBestMutationCount_ = 0u;
    CudaCandidateState globalBestState_{};
    bool globalBestStateValid_ = false;
    std::uint64_t bestControlCursor_ = 0u;
    TwinSearchHostMetrics metrics_;
    double longestLaunchMs_ = 0.0;   // the batch's GPU launches and the longest one
    std::uint32_t launches_ = 0u;
    std::string setupTimes_;            // Create's stages and their times (SetupTimes)
    Clock::time_point setupMark_{};
};

}  // namespace

std::unique_ptr<TwinSearchExecutor> CreateTwinSearchExecutor(CudaSearchExecutorConfiguration &&configuration,
                                                             TwinSearchExecutorSource source,
                                                             std::string *diagnostic) {
    try {
        auto executor = std::make_unique<TwinSearchExecutorImpl>();
        if (!executor->Create(std::move(configuration), std::move(source), diagnostic)) return nullptr;
        return executor;
    } catch (const std::bad_alloc &) {
        if (diagnostic) *diagnostic = "twin search: allocation failed";
        return nullptr;
    } catch (const std::exception &e) {
        if (diagnostic) *diagnostic = std::string("twin search: ") + e.what();
        return nullptr;
    }
}

}  // namespace forevervalidator::simulation
