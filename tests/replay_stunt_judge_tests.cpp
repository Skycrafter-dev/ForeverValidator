#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include "engine/core/binary32_math.h"
#include "simulation/backends/cuda/cuda_state_layout.h"
#include "simulation/runtime/replay_stunt_judge.h"
#include "simulation/runtime/replay_stunt_sidecar.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "validation/api/physics_sandbox_twin_test_access.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
namespace judge = forevervalidator::simulation::stunts;
using forevervalidator::simulation::CudaStuntState;

struct GameMath {
    static float Divide(float a, float b) { return a / b; }
    static float Sqrt(float a) { return CIsqrt(a); }
    static float Atan2(float y, float x) { return CIatan2(y, x); }
};

struct BoundedEvents {
    std::array<ReplayStuntEvent, 2048> events{};
    std::size_t count = 0u;

    void Reset() { count = 0u; }
    bool Append(const ReplayStuntEvent &event) {
        if (count == events.size()) return false;
        events[count++] = event;
        return true;
    }
};

struct Totals {
    std::uint32_t observations = 0u;
    std::uint32_t newEvents = 0u;
    std::uint32_t scoreLatches = 0u;
    std::uint32_t respawns = 0u;
    std::uint32_t overtimeCalls = 0u;
    std::uint32_t branches = 0u;
    std::uint32_t badLandings = 0u;
    std::uint32_t masterJumps = 0u;
    std::uint32_t combos = 0u;
    std::uint32_t repeatSave = 0u;
    std::uint32_t inputWraps = 0u;
    std::uint32_t poseWraps = 0u;
};

bool Equal(float left, float right) {
    std::uint32_t a{}, b{};
    std::memcpy(&a, &left, sizeof(a));
    std::memcpy(&b, &right, sizeof(b));
    return a == b;
}
bool Equal(const GmVec3 &a, const GmVec3 &b) {
    return Equal(a.x,b.x) && Equal(a.y,b.y) && Equal(a.z,b.z);
}
bool Equal(const GmIso4 &a, const GmIso4 &b) {
    return Equal(a.rotation.basisX,b.rotation.basisX) &&
           Equal(a.rotation.basisY,b.rotation.basisY) &&
           Equal(a.rotation.basisZ,b.rotation.basisZ) &&
           Equal(a.translation,b.translation);
}
bool Equal(const ReplayStuntEvent &a, const ReplayStuntEvent &b) {
    return a.figure == b.figure && a.degree == b.degree &&
           a.score == b.score && Equal(a.bonus,b.bonus) &&
           a.straightLanding == b.straightLanding &&
           a.reverseLanding == b.reverseLanding &&
           a.masterJump == b.masterJump && a.chain == b.chain;
}

class Trial {
public:
    Trial(std::uint32_t id, std::uint32_t limit, Totals &totals)
        : totals_(totals), id_(id) {
        oracle_.ConfigureReplayStuntsSimulation(true, limit);
        judge::Configure(state_, events_, true, limit);
        Compare();
    }
    Trial(std::uint32_t id, const CTrackManiaRace::RuntimeClone &seed, Totals &totals)
        : totals_(totals), id_(id) {
        namespace fv = forevervalidator::simulation;
        fv::CudaRaceState encoded{};
        Check(fv::EncodeCudaRaceState(seed, &encoded) == fv::CudaStateConversionResult::Success,
              "can encode real prefix");
        state_ = encoded.stunts;
        for (const auto &event : seed.stuntEvents) {
            Check(events_.Append(event), "seed event capacity");
        }
        counted_ = events_.count;
        Compare(seed);
    }
    void Observe(const CTrackManiaRace::RuntimeClone &observed, std::uint32_t respawns) {
        Check(observed.replayStuntStateAvailable, "real tick packet missing");
        tick_ = observed.replayStuntState.tickTimeMs;
        if (!sidecar_.ready) {
            Check(judge::Resume(sidecar_,state_,static_cast<std::uint32_t>(events_.count),
                                tick_,observed.replayStuntState.inputQueryTimeOffsetMs),
                  "real sidecar seed");
        }
        Check(judge::Advance<GameMath>(sidecar_,observed.replayStuntState,respawns) ==
              judge::Status::Success, "chronological real sidecar");
        for (std::uint32_t i = 0u; i < respawns; ++i) {
            judge::ApplyRespawnPenalty(state_);
            ++totals_.respawns;
        }
        Check(judge::UpdateState<GameMath>(state_, events_, observed.replayStuntState) ==
              judge::Status::Success, "real tick update status");
        Compare(observed);
        Check(sidecar_.score.stuntsScore == observed.stuntsScore &&
              sidecar_.events.count == observed.stuntEvents.size() &&
              sidecar_.score.stuntChain == observed.replayStuntChain &&
              sidecar_.score.stuntTakeoffTick == observed.replayStuntTakeoffTick &&
              Equal(sidecar_.score.stuntRotation,observed.replayStuntRotation) &&
              sidecar_.score.stuntScoreAtTimeLimit.present ==
                      observed.replayStuntScoreAtTimeLimit.has_value(),
              "real sidecar state");
        if (observed.replayStuntScoreAtTimeLimit)
            Check(sidecar_.score.stuntScoreAtTimeLimit.value ==
                  *observed.replayStuntScoreAtTimeLimit, "real sidecar score latch");
    }
    void Tick(const ReplayStuntSimulationState &state) {
        tick_ = state.tickTimeMs;
        oracle_.SetReplayStuntSimulationState(state);
        oracle_.UpdateStunts();
        const auto result = judge::UpdateState<GameMath>(state_, events_, state);
        Check(result == judge::Status::Success, "update status");
        if (branchEnabled_) {
            const auto extra = judge::UpdateState<GameMath>(branchState_, branchEvents_, state);
            Check(extra == result, "branch update status");
            Check(branchEvents_.count == events_.count &&
                  branchState_.stuntsScore == state_.stuntsScore &&
                  Equal(branchState_.stuntRotation,state_.stuntRotation),
                  "restored branch divergence");
        }
        Compare();
    }
    void Respawn() {
        oracle_.ApplyReplayStuntRespawnPenalty(tick_);
        judge::ApplyRespawnPenalty(state_);
        if (branchEnabled_) judge::ApplyRespawnPenalty(branchState_);
        ++totals_.respawns;
        Compare();
    }
    void Overtime(std::uint32_t ms) {
        oracle_.ApplyReplayStuntTimePenalty(ms);
        Check(judge::ApplyTimePenalty(state_, events_, ms) == judge::Status::Success,
              "penalty status");
        if (branchEnabled_) {
            Check(judge::ApplyTimePenalty(branchState_, branchEvents_, ms) ==
                  judge::Status::Success, "branch penalty status");
        }
        ++totals_.overtimeCalls;
        Compare();
    }
    void CopyBranch() {
        branchState_ = state_;
        branchEvents_ = events_;
        branchEnabled_ = true;
        ++totals_.branches;
    }
private:
    void Check(bool yes, const char *name) const {
        if (!yes) throw std::runtime_error(std::string(name) + " at trial " +
                std::to_string(id_) + " tick " + std::to_string(tick_));
    }
    void Compare() { Compare(oracle_.CaptureRuntimeClone()); }
    void Compare(const CTrackManiaRace::RuntimeClone &ref) {
        const auto &s = state_;
        Check(s.replayStuntsEnabled == ref.replayStuntsEnabled, "enabled");
        Check(s.replayStuntStateAvailable == ref.replayStuntStateAvailable, "availability");
        Check(s.replayStuntsTimeLimitMs == ref.replayStuntsTimeLimitMs, "time limit");
        Check(s.replayStuntsRaceStartTimeMs == ref.replayStuntsRaceStartTimeMs, "start");
        Check(s.stuntTakeoffTick == ref.replayStuntTakeoffTick, "takeoff tick");
        Check(s.stuntLandingTick == ref.replayStuntLandingTick, "landing tick");
        Check(s.stuntPreviousLandingTick == ref.replayStuntPreviousLandingTick,
              "previous landing tick");
        Check(s.stuntInProgress == ref.replayStuntInProgress, "in progress");
        Check(s.stuntMasterJump == ref.replayStuntMasterJump, "master jump");
        Check(s.stuntBadLanding == ref.replayStuntBadLanding, "bad landing");
        Check(s.stuntChain == ref.replayStuntChain, "chain");
        Check(s.stuntComboWindowMs == ref.replayStuntComboWindowMs, "combo window");
        Check(s.stuntsScore == ref.stuntsScore, "score");
        Check(Equal(s.stuntLandingDirection,ref.replayStuntLandingDirection),
              "landing direction");
        Check(Equal(s.stuntRotation,ref.replayStuntRotation), "rotation");
        Check(Equal(s.stuntPreviousLocation,ref.replayStuntPreviousLocation),
              "previous pose");
        Check(Equal(s.stuntTakeoffLocation,ref.replayStuntTakeoffLocation),
              "takeoff pose");
        Check(s.stuntScoreAtTimeLimit.present == ref.replayStuntScoreAtTimeLimit.has_value(),
              "latch presence");
        if (ref.replayStuntScoreAtTimeLimit) {
            Check(s.stuntScoreAtTimeLimit.value == *ref.replayStuntScoreAtTimeLimit,
                  "latch value");
        }
        if (s.stuntScoreAtTimeLimit.present && !wasLatched_) ++totals_.scoreLatches;
        wasLatched_ = s.stuntScoreAtTimeLimit.present;
        Check(s.stuntInputHistorySize == ref.replayStuntInputHistorySize, "input count");
        Check(s.stuntLocationHistorySize == ref.replayStuntLocationHistorySize, "pose count");
        for (std::size_t i = 0; i < s.stuntInputHistorySize; ++i) {
            Check(s.stuntInputHistory[i].tickTimeMs == ref.replayStuntInputHistory[i].tickTimeMs &&
                  s.stuntInputHistory[i].lastChangeTimeMs ==
                  ref.replayStuntInputHistory[i].lastChangeTimeMs, "input history");
        }
        for (std::size_t i = 0; i < s.stuntLocationHistorySize; ++i) {
            Check(Equal(s.stuntLocationHistory[i],ref.replayStuntLocationHistory[i]),
                  "pose history");
        }
        if (s.stuntInputHistorySize == 32u) ++totals_.inputWraps;
        if (s.stuntLocationHistorySize == 20u) ++totals_.poseWraps;
        for (std::size_t i = 0; i < ref.replayStuntFigureScores.size(); ++i) {
            Check(s.stuntFigureScores[i] == ref.replayStuntFigureScores[i],
                  "repeat figure score");
        }
        Check(events_.count == ref.stuntEvents.size(), "event count");
        for (std::size_t i = 0; i < events_.count; ++i) {
            Check(Equal(events_.events[i],ref.stuntEvents[i]), "event fields");
        }
        for (std::size_t i = counted_; i < events_.count; ++i) {
            const auto &event = events_.events[i];
            ++totals_.newEvents;
            if (event.masterJump) ++totals_.masterJumps;
            if (static_cast<std::uint32_t>(event.figure) >= 18u &&
                static_cast<std::uint32_t>(event.figure) <= 33u) ++totals_.badLandings;
            if (event.chain) ++totals_.combos;
            for (std::size_t j = 0; j < i; ++j) {
                if (events_.events[j].figure == event.figure) {
                    ++totals_.repeatSave;
                    break;
                }
            }
        }
        counted_ = events_.count;
        ++totals_.observations;
    }
    CTrackManiaRace oracle_;
    CudaStuntState state_{}, branchState_{};
    BoundedEvents events_{}, branchEvents_{};
    judge::CandidateSidecar sidecar_{};
    Totals &totals_;
    std::uint32_t id_, tick_ = 0u;
    std::size_t counted_ = 0u;
    bool wasLatched_ = false, branchEnabled_ = false;
};

ReplayStuntSimulationState Frame(std::uint32_t at, std::uint32_t period,
        float pitch, float yaw, float roll, float height, bool wheelContact,
        bool shellContact) {
    ReplayStuntSimulationState out{};
    out.tickTimeMs = at;
    out.inputQueryTimeOffsetMs = period;
    GmMat3 r;
    r.SetIdentity(); r.RotateX(pitch); r.RotateY(yaw); r.RotateZ(roll);
    out.vehicleLocation = {r, {0.003f * static_cast<float>(at),height,0.0f}};
    out.forwardSpeed = 20.0f;
    out.hasWheelContact = wheelContact;
    out.hasBodyContact = shellContact;
    return out;
}

void Exercise(std::uint32_t trace, Totals &totals) {
    const std::uint32_t period = trace & 1u ? 10u : 20u;
    const auto cutoff = trace % 3u == 0u ? 5000u : 26000u;
    Trial t(trace, cutoff, totals);
    std::uint32_t now = 2600u;
    auto first = Frame(now, period,0.0f,0.0f,0.0f,0.0f,true,false);
    first.raceStart = true;
    t.Tick(first);
    std::array<std::uint32_t, 6> input{};
    for (std::uint32_t jump = 0u; jump < 14u; ++jump) {
        // Several complete landings and all three relative rotation axes
        // per trace; vary the landing quadrant, branch point and length.
        const std::uint32_t frames = (410u + (jump * 173u + trace * 107u) % 740u) / period;
        const float totalTurn = 1.48f + 0.19f * static_cast<float>((trace + jump) % 28u);
        for (std::uint32_t step = 0u; step <= frames; ++step) {
            now += period;
            const bool landed = step == frames;
            const float arc = totalTurn * static_cast<float>(step) / static_cast<float>(frames);
            const bool body = landed && ((jump + trace) % 3u == 0u);
            const auto axis = (trace + jump) % 5u;
            auto packet = Frame(now, period, axis == 1u ? 0.0f : arc,
                    axis == 2u ? arc : axis == 3u ? arc * 0.4f : 0.0f,
                    axis == 1u ? arc : axis == 4u ? arc * 0.7f : 0.0f,
                    landed ? 0.0f : 1.5f,landed && !body,body);
            packet.noGroundFrictionGuard = (trace % 19u == 3u && jump == 1u && step == 5u);
            packet.bodyContactVerticalAngle = body ?
                    std::nextafter(0.5f, trace % 2u ? 1.0f : 0.0f) : 0.0f;
            packet.bodyContactHorizontalAngle = body && jump % 4u == 0u ? 0.68f : 0.0f;
            if (jump % 4u != 0u && step == frames / 2u)
                input[(trace + jump) % input.size()] = now;
            packet.inputLastChangeTimeMs = input;
            packet.forwardSpeed = jump % 4u == 1u ? -20.0f : jump % 4u == 2u ? -0.0f : 20.0f;
            packet.sideSpeed = jump % 3u == 1u ? 14.0f : 0.0f;
            t.Tick(packet);
            if (jump == 2u && step == frames / 2u) t.CopyBranch();
        }
        if (jump % 6u == 4u) t.Respawn();
        for (std::uint32_t idle = 0; idle < 4u; ++idle) {
            now += period;
            t.Tick(Frame(now, period,0.0f,0.0f,0.0f,0.0f,true,false));
        }
    }
    auto finish = Frame(now + 6000u, period,0.0f,0.0f,0.0f,0.0f,true,false);
    finish.finishRace = true;
    t.Tick(finish);
    if (finish.tickTimeMs > 2600u + cutoff)
        t.Overtime(finish.tickTimeMs - 2600u - cutoff);
}

template <class T>
T Require(forevervalidator::experimental::PhysicsSandboxResult<T> result, const char *what) {
    if (!result) throw std::runtime_error(std::string(what) + ": " + result.Error().diagnostic);
    return std::move(result).Value();
}

void RealTrace(const char *packs, const char *replay, std::uint32_t id) {
    using namespace forevervalidator;
    using namespace forevervalidator::experimental;
    using Access = forevervalidator::experimental::twin_test::PhysicsSandboxTwinTestAccess;
    const auto size = std::filesystem::file_size(replay);
    if (!size || size > 2000000u) throw std::runtime_error("invalid fixture size");
    AssetBytes bytes(static_cast<std::size_t>(size));
    std::ifstream input(replay,std::ios::binary);
    if (!input.read(reinterpret_cast<char *>(bytes.data()),static_cast<std::streamsize>(size)))
        throw std::runtime_error("cannot open real Stunts replay");
    auto pack = OpenInstalledPackDirectory(packs);
    if (!pack) throw std::runtime_error("cannot open game Packs");
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    auto sandbox = Require(CreatePhysicsSandbox(std::move(pack).Value(),options),"create");
    auto view = Require(sandbox.LoadReplay({bytes.data(),bytes.size()},{replay}),"open");
    if (view.mapEnvironment != MapEnvironment::Stadium ||
        view.vehicleModel != VehicleModel::StadiumCar || view.playMode != PlayMode::Stunts ||
        !view.stuntsScore || *view.stuntsScore != 0u)
        throw std::runtime_error("expected a real, initially zero Stadium Stunts replay");
    const auto *session = Access::Session(sandbox);
    if (!session) throw std::runtime_error("no exact CPU session");
    auto snapshot = session->CaptureRuntimeClone();
    if (!snapshot) throw std::runtime_error("cannot capture recorded start");
    Totals totals;
    Trial test(id,snapshot->race,totals);
    // Bound the long fixture; keep the entire shorter fixture. No driver
    // calls. A replay's final validated overtime score is not the live one.
    const std::uint64_t end = std::min<std::uint64_t>(view.durationMs,45000u);
    std::uint32_t firstAwardMs = 0u, firstAward = 0u;
    while (view.timeMs < end && !view.raceCompleted) {
        const auto previous = view;
        view = Require(sandbox.AdvanceTicks(1),"advance real tick");
        snapshot = session->CaptureRuntimeClone();
        if (!snapshot || !view.stuntsScore || snapshot->race.stuntsScore != *view.stuntsScore ||
            view.respawnCount < previous.respawnCount || view.timeMs <= previous.timeMs)
            throw std::runtime_error("incomplete exact live Stunts history");
        test.Observe(snapshot->race,view.respawnCount - previous.respawnCount);
        if (!firstAwardMs && *view.stuntsScore > 0u) {
            firstAwardMs = static_cast<std::uint32_t>(view.timeMs);
            firstAward = *view.stuntsScore;
        }
    }
    if (!firstAward || !totals.newEvents)
        throw std::runtime_error("real trace never earned a point");
    std::cout << std::filesystem::path(replay).filename().string() << ": "
              << totals.observations << " exact tick comparisons, "
              << totals.newEvents << " ordered events; first " << firstAward
              << " at " << firstAwardMs << " ms; live " << *view.stuntsScore
              << " at " << view.timeMs << " ms\n";
}

void Sidecars() {
    using judge::Status;
    auto require = [](bool ok,const char *label) {
        if (!ok) throw std::runtime_error(std::string("sidecar: ") + label);
    };
    judge::CandidateSidecar source{};
    require(judge::Advance<GameMath>(source,Frame(0u,10u,0,0,0,0,true,false),0u) ==
            Status::NotReady, "uninitialized");
    require(!judge::Begin(source,25000u,UINT32_MAX - 5u,10u), "clock overflow");
    require(judge::Begin(source,25000u,0u,10u), "initialize");
    auto start = Frame(0u,10u,0,0,0,0,true,false);
    start.raceStart = true;
    require(judge::Advance<GameMath>(source,start,0u) == Status::Success,"first packet");
    require(judge::Advance<GameMath>(source,start,1u) == Status::DiscontinuousTick,
            "reject duplicate before applying respawn or score");
    require(judge::Advance<GameMath>(source,Frame(20u,10u,0,0,0,0,true,false),1u) ==
            Status::DiscontinuousTick, "reject gap before applying respawn or score");
    require(judge::Advance<GameMath>(source,Frame(10u,20u,0,0,0,0,true,false),1u) ==
            Status::DiscontinuousTick, "reject changed tick period");
    require(source.nextTickMs == 10u && source.score.stuntInputHistorySize == 1u,
            "refused advancement left a usable next tick");
    for (std::uint32_t at = 10u; at <= 350u; at += 10u) {
        auto packet = Frame(at,10u,static_cast<float>(at)*0.004f,0,0,1.5f,false,false);
        require(judge::Advance<GameMath>(source,packet,0u) == Status::Success,"air");
    }
    judge::CandidateSidecar parked = source; // physical lane may be discarded here
    require(!judge::Resume(parked,source.score,source.events.count,370u,10u) &&
            parked.nextTickMs == 360u, "resume rejected an incompatible prefix");
    judge::CandidateSidecar resumed;
    require(judge::Resume(resumed,parked.score,parked.events.count,360u,10u),
            "resume occupied histories at original tick");
    judge::CandidateSidecar full = parked;
    full.events.count = judge::kEventCapacity;
    for (std::uint32_t at = 360u; at <= 700u; at += 10u) {
        const bool land = at == 700u;
        auto packet = Frame(at,10u,static_cast<float>(at)*0.004f,0,0,land?0.0f:1.5f,land,false);
        require(judge::Advance<GameMath>(resumed,packet,0u) == Status::Success &&
                judge::Advance<GameMath>(source,packet,0u) == Status::Success,"branch continuation");
        const auto capResult = judge::Advance<GameMath>(full,packet,0u);
        require(capResult == (land ? Status::EventCapacityExceeded : Status::Success),
                "at capacity does not fail until a real would-append");
    }
    require(resumed.events.count == 1u && resumed.events.count == source.events.count &&
            resumed.score.stuntsScore > 0u && resumed.score.stuntsScore == source.score.stuntsScore &&
            Equal(resumed.score.stuntRotation,source.score.stuntRotation), "restored winner");
    require(!full.ready && judge::Advance<GameMath>(full,Frame(710u,10u,0,0,0,0,true,false),0u) ==
                           Status::NotReady, "overflow invalidated candidate");
    const auto settle = Frame(710u,10u,0,0,0,0,true,false);
    require(judge::Advance<GameMath>(resumed,settle,UINT32_MAX) == Status::Success &&
            resumed.score.stuntsScore == 0u && resumed.events.count == 1u, "batched respawn saturation");
    std::cout << "Stunts candidate sidecar: " << sizeof(judge::CandidateSidecar)
              << " bytes; nonzero branched score " << source.score.stuntsScore
              << "; chronology, overflow and resumed history passed\n";
}

void Capacity() {
    CudaStuntState state{};
    BoundedEvents sink{};
    judge::Configure(state, sink, true, 5000u);
    sink.count = sink.events.size();
    if (judge::ApplyTimePenalty(state, sink, 100u) != judge::Status::EventCapacityExceeded ||
        sink.count != sink.events.size()) throw std::runtime_error("append exceeded event bound");
    judge::Configure(state, sink, false, 5000u);
    if (judge::UpdateState<GameMath>(state,sink,Frame(10u,10u,0,0,0,0,false,false)) !=
        judge::Status::Success || state.stuntInputHistorySize != 0u || sink.count != 0u)
        throw std::runtime_error("disabled judge accumulated Stunts");
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 1 && argc < 3) return 2;
    try {
        Totals totals;
        for (std::uint32_t i = 0u; i < 144u; ++i) Exercise(i, totals);
        Capacity();
        Sidecars();
        std::cout << totals.observations << " exact CPU Stunts comparisons, "
                  << totals.newEvents << " new events, " << totals.badLandings << " bad landings, "
                  << totals.masterJumps << " master jumps, " << totals.combos << " combo events, "
                  << totals.repeatSave << " repeated figures, " << totals.scoreLatches << " latches, "
                  << totals.branches << " restored branches, " << totals.respawns << " respawns, "
                  << totals.overtimeCalls << " overtime cases, " << totals.inputWraps
                  << " full input histories, " << totals.poseWraps << " full pose histories\n";
        if (!totals.newEvents || !totals.badLandings || !totals.masterJumps ||
            !totals.combos || !totals.repeatSave || !totals.scoreLatches ||
            !totals.branches || !totals.respawns || !totals.overtimeCalls ||
            !totals.inputWraps || !totals.poseWraps) return 1;
        for (int i = 2; i < argc; ++i)
            RealTrace(argv[1], argv[i], 1000u + static_cast<std::uint32_t>(i));
    } catch (const std::exception &e) {
        std::cerr << "Stunts oracle mismatch: " << e.what() << '\n';
        return 1;
    }
}
