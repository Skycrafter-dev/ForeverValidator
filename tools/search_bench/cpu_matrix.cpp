// forevervalidator-cpu-matrix: is the Optimized CPU still the Reference, and what does a tick cost, on maps of every kind.
//
//   forevervalidator-cpu-matrix PACKS record DIR REPLAY...   Reference results, once: DIR/NAME.ref
//   forevervalidator-cpu-matrix PACKS check  DIR REPLAY...   the Optimized CPU against them, every tick, on each way to run ticks
//   forevervalidator-cpu-matrix PACKS speed  SECONDS REPLAY...   what the map has and ns per tick, tab separated
//
// Drives per replay: the recorded inputs (kDrive ticks at most), then kBranches changed ones from states on the way
// (steering, and at times brake or gas), kBranch ticks each. A tick's hashes: every member of its state; what
// PhysicsSandboxTicks::Read gives; the contact checks.
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace forevervalidator;
using namespace forevervalidator::experimental;

namespace {
// This thread's time on a processor, where there is such a clock: others may use the machine, too.
struct Clock {
    using duration = std::chrono::nanoseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<Clock>;
    static constexpr bool is_steady = true;
    static time_point now() noexcept {
#if defined(CLOCK_THREAD_CPUTIME_ID)
        timespec t{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
        return time_point(std::chrono::seconds(t.tv_sec) + duration(t.tv_nsec));
#else
        return time_point(std::chrono::duration_cast<duration>(std::chrono::steady_clock::now().time_since_epoch()));
#endif
    }
};
constexpr std::uint32_t kDrive = 6000u, kBranches = 8u, kBranch = 300u;

struct Hash {
    std::uint64_t h = 1469598103934665603ull;
    void U(std::uint64_t v) { h = (h ^ v) * 0xff51afd7ed558ccdull; h ^= h >> 32; }
    void F(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); U(u); }
    void V(const Vector3 &v) { F(v.x); F(v.y); F(v.z); }
    void T(const PhysicsSandboxTransform &t) { V(t.basisX); V(t.basisY); V(t.basisZ); V(t.translation); }
    void E(const FinishTimeEstimate &e) { U(e.estimatedNs); U(e.lowerBoundNs); U(e.upperBoundNs); }
};
struct Row { std::uint64_t full = 0u, ticks = 0u, checks = 0u; };

// What PhysicsSandboxTicks::Read puts into a state with KeepCarCondition.
void Common(Hash &h, const PhysicsSandboxStateView &s) {
    const auto &c = s.car;
    h.U(s.tick); h.U(s.timeMs);
    h.F(c.rotationX); h.F(c.rotationY); h.F(c.rotationZ); h.F(c.rotationW);
    h.V(c.position); h.V(c.linearSpeed); h.V(c.angularSpeed); h.V(c.force); h.V(c.torque); h.V(c.localSpeed);
    h.T(s.body);
    h.F(s.accelerate); h.F(s.brake); h.F(s.steering);
    h.U(s.checkpointsCollected); h.U(s.checkpointsTotal); h.U(s.currentLapCheckpoints); h.U(s.completedLaps); h.U(s.totalLaps);
    h.U(s.raceCompleted); h.U(s.raceGivenUp);
    h.U(s.finishTimeMs ? *s.finishTimeMs + 1ull : 0ull);
    if (s.finishTime) h.E(*s.finishTime);
    h.U(s.respawnCount); h.U(s.carNumber); h.V(s.carScale);
    for (const auto &e : s.acceptedCheckpointEvents) {
        h.U(e.checkpointSlot); h.U(e.checkpointIndex); h.U(e.lap); h.U(e.eventIndex); h.U(e.tick); h.U(e.timeMs); h.U(e.finish);
    }
    h.U(c.freeWheeling); h.U(c.lateralContact); h.U(c.sliding); h.U(std::uint32_t(c.gear)); h.F(c.rpm); h.F(c.turningRate);
    h.U(c.turboType); h.F(c.turboBoostFactor); h.U(c.burnoutPhase);
    for (int i = 0; i < 4; ++i) { h.U(c.wheelContact[i]); h.U(c.wheelSliding[i]); h.U(c.wheelSurface[i]); }
    h.U(s.stuntsScore ? *s.stuntsScore + 1ull : 0ull);
}
Row RowOf(const PhysicsSandboxStateView &s) {
    Row row;
    Hash h;
    Common(h, s);
    row.ticks = h.h;
    const auto &c = s.car;
    h.U(s.durationMs); h.U(std::uint64_t(s.mapEnvironment)); h.U(std::uint64_t(s.vehicleModel));
    h.F(c.signedSpeed); h.F(c.turbo); h.F(c.cameraFlightTransition); h.U(c.burning); h.U(c.gearChanged);
    for (bool b : c.wheelHasSurface) h.U(b);
    h.V(c.cameraSupportUp);
    for (std::uint32_t w : s.passedCheckpointSlots) h.U(w);
    for (const auto &w : s.wheelShapes) { h.T(w.onBody); h.V(w.radii); }
    h.U(s.blockClockMs);
    row.full = h.h;
    Hash k;
    for (const auto &check : s.contactChecks) {
        k.V(check.position); k.F(check.rotationX); k.F(check.rotationY); k.F(check.rotationZ); k.F(check.rotationW);
        k.V(check.carScale); k.U(check.blockClockMs); k.U(check.carNumber);
        for (const auto &t : check.shapes) k.T(t);
    }
    row.checks = k.h;
    return row;
}

struct Random {
    std::uint64_t s;
    int Between(int low, int high) {
        std::uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        return low + int(z % std::uint64_t(high - low + 1));
    }
};
PhysicsSandboxInputEvent Steer(int timeMs, int value) {
    PhysicsSandboxInputEvent e;
    e.timeMs = timeMs;
    e.action = PhysicsSandboxInputAction::Steer;
    e.value.kind = PhysicsSandboxInputValueKind::Analog;
    e.value.analog = value;
    return e;
}
PhysicsSandboxInputEvent Key(int timeMs, PhysicsSandboxInputAction action, bool down) {
    PhysicsSandboxInputEvent e;
    e.timeMs = timeMs;
    e.action = action;
    e.value.kind = PhysicsSandboxInputValueKind::Switch;
    e.value.switchState = down ? PhysicsSandboxSwitchState::Pressed : PhysicsSandboxSwitchState::Released;
    return e;
}

template<typename T> bool Good(const PhysicsSandboxResult<T> &r, const char *what) {
    if (r) return true;
    std::printf("FAILED %s: %s\n", what, r.Error().diagnostic.c_str());
    return false;
}
std::string NameOf(const std::string &path) { return path.substr(path.find_last_of("/\\") + 1u); }

struct Box {
    std::optional<PhysicsSandbox> box;
    std::uint32_t ticks = 0u, horizonMs = 0u;
    PhysicsSandboxStateView loaded;
    bool Load(const std::string &packs, const std::string &path, SimulationBackend backend, bool checks) {
        std::ifstream in(path, std::ios::binary);
        const std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
        auto source = OpenInstalledPackDirectory(packs);
        if (!source) { std::printf("FAILED packs\n"); return false; }
        PhysicsSandboxOptions options;
        options.backend = backend;
        options.recordContactChecks = checks;
        auto made = CreatePhysicsSandbox(std::move(source).Value(), options);
        if (!Good(made, "sandbox")) return false;
        box.emplace(std::move(made).Value());
        const auto state = box->LoadReplay({reinterpret_cast<const std::byte *>(raw.data()), raw.size()}, ReplayIdentity{NameOf(path)});
        if (!Good(state, "load")) return false;
        loaded = state.Value();
        horizonMs = std::uint32_t(loaded.durationMs);
        ticks = horizonMs / 10u;
        return true;
    }
    // The inputs of changed drive number i, from a state at tick from.
    bool Change(std::uint32_t from, std::uint32_t i) {
        Random random{i * 7919u + 3u};
        const int start = int(from) * 10, end = std::min<int>(int(horizonMs) - 10, start + int(kBranch) * 10);
        std::vector<PhysicsSandboxInputEvent> events;
        for (int at = start; at < end - 50; at += 10 * random.Between(8, 60)) {
            events.push_back(Steer(at, random.Between(-65536, 65536)));
            if (i % 4u == 1u) events.push_back(Key(at + 10, PhysicsSandboxInputAction::Brake, random.Between(0, 2) == 0));
            if (i % 4u == 2u) events.push_back(Key(at + 10, PhysicsSandboxInputAction::Accelerate, random.Between(0, 3) != 0));
        }
        return Good(box->ReplaceInputWindow(start, end, std::move(events)), "inputs");
    }
};

struct Plan { std::uint32_t drive = 0u, step = 0u; };
Plan PlanOf(std::uint32_t ticks) {
    Plan p;
    p.drive = std::min(kDrive, ticks);
    p.step = ticks > kBranch + 20u ? (std::min(kDrive, ticks) - std::min(kDrive, ticks) / 10u) / (kBranches + 1u) : 0u;
    return p;
}

bool Record(const std::string &packs, const std::string &path, const std::string &dir) {
    Box b;
    if (!b.Load(packs, path, SimulationBackend::Reference, true)) return false;
    const Plan plan = PlanOf(b.ticks);
    std::vector<Row> rows;
    std::vector<PhysicsSandboxState> states;
    PhysicsSandboxStateView view = b.loaded;
    const auto drive = [&](std::uint32_t n) {
        for (std::uint32_t t = 0u; t < n; ++t) {
            if (!Good(b.box->AdvanceTicks(1u, view), "tick")) return false;
            rows.push_back(RowOf(view));
            if (view.raceGivenUp) { rows.resize(rows.size() - 1u); for (; t < n; ++t) rows.push_back({}); return true; }
        }
        return true;
    };
    std::uint32_t at = 0u;
    if (plan.step != 0u) {
        for (std::uint32_t i = 1u; i <= kBranches; ++i) {
            if (!drive(plan.step)) return false;
            at += plan.step;
            auto state = b.box->CaptureState();
            if (!Good(state, "capture")) return false;
            states.push_back(std::move(state).Value());
        }
    }
    if (!drive(plan.drive - at)) return false;
    for (std::uint32_t i = 0u; i < states.size(); ++i) {
        if (!Good(b.box->RestoreState(states[i]), "restore") || !b.Change(plan.step * (i + 1u), i)) return false;
        if (!drive(std::min(kBranch, b.ticks - plan.step * (i + 1u)))) return false;
    }
    std::ofstream out(dir + "/" + NameOf(path) + ".ref", std::ios::binary);
    out.write(reinterpret_cast<const char *>(rows.data()), std::streamsize(rows.size() * sizeof(Row)));
    std::printf("%s\trecorded\t%zu ticks\n", NameOf(path).c_str(), rows.size());
    return bool(out);
}

// How ticks are run: 0 one a call, 1 the same with contact checks, 2 in batches looked at with PhysicsSandboxTicks,
// 3 that with the car's condition, 4 many a call.
bool Check(const std::string &packs, const std::string &path, const std::string &dir) {
    std::ifstream in(dir + "/" + NameOf(path) + ".ref", std::ios::binary);
    const std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    std::vector<Row> rows(raw.size() / sizeof(Row));
    std::memcpy(rows.data(), raw.data(), rows.size() * sizeof(Row));
    if (rows.empty()) { std::printf("%s\tNO REFERENCE\n", NameOf(path).c_str()); return false; }
    Box b;
    if (!b.Load(packs, path, SimulationBackend::OptimizedCpu, false)) return false;
    const Plan plan = PlanOf(b.ticks);
    auto start = b.box->CaptureState();
    if (!Good(start, "capture")) return false;
    std::uint64_t compared = 0u, different = 0u;
    std::string first;
    PhysicsSandboxTicks ticks;
    // Those of the ticks one a call, which are the same as the reference's.
    std::vector<std::uint64_t> shapes(rows.size());
    const auto shapesOf = [](const PhysicsSandboxStateView &s) {
        Hash h;
        for (const auto &w : s.wheelShapes) { h.T(w.onBody); h.V(w.radii); }
        h.U(s.blockClockMs);
        return h.h;
    };
    for (int way = 0; way < 5; ++way) {
        if (!Good(b.box->RestoreState(start.Value()), "restore")) return false;
        b.box->SetRecordContactChecks(way == 1);
        std::size_t row = 0u;
        PhysicsSandboxStateView view = b.loaded;
        const auto compare = [&](std::size_t index, bool full) {
            const Row &want = rows[index];
            if (want.full == 0u) return;
            const Row got = RowOf(view);
            ++compared;
            if (way == 0) shapes[index] = shapesOf(view);
            if (way == 3 && shapes[index] != shapesOf(view)) {
                ++different;
                if (first.empty()) first = "shapes of row " + std::to_string(index);
            } else if (full ? got.full != want.full || (way == 1 && got.checks != want.checks) : got.ticks != want.ticks) {
                ++different;
                if (first.empty()) first = "way " + std::to_string(way) + " row " + std::to_string(index) + " (drive ends at " + std::to_string(plan.drive) + ")";
            }
        };
        const auto drive = [&](std::uint32_t n) {
            if (row + n > rows.size()) { std::printf("FAILED length\n"); return false; }
            std::uint32_t size = 7u;
            for (std::uint32_t t = 0u; t < n;) {
                const std::uint32_t count = way < 2 ? 1u : std::min(n - t, size);
                size = size * 3u % 129u + 1u;
                if (way < 2) {
                    if (!Good(b.box->AdvanceTicks(1u, view), "tick")) return false;
                    compare(row + t, true);
                } else if (way == 4) {
                    if (!Good(b.box->AdvanceTicks(count, view), "ticks")) return false;
                    compare(row + t + count - 1u, true);
                } else {
                    ticks.KeepCarCondition(way == 3);
                    ticks.KeepWheelShapes(way == 3);
                    if (!Good(b.box->AdvanceTicks(count, ticks), "ticks")) return false;
                    if (way == 3) for (std::uint32_t k = 0u; k < count; ++k) { ticks.Read(k, view); compare(row + t + k, false); }
                    auto state = b.box->ReadState();
                    if (!Good(state, "read")) return false;
                    view = std::move(state).Value();
                    compare(row + t + count - 1u, true);
                }
                t += count;
            }
            row += n;
            return true;
        };
        std::vector<PhysicsSandboxState> states;
        std::uint32_t at = 0u;
        if (plan.step != 0u) {
            for (std::uint32_t i = 1u; i <= kBranches; ++i) {
                if (!drive(plan.step)) return false;
                at += plan.step;
                auto state = b.box->CaptureState();
                if (!Good(state, "capture")) return false;
                states.push_back(std::move(state).Value());
            }
        }
        if (!drive(plan.drive - at)) return false;
        for (std::uint32_t i = 0u; i < states.size(); ++i) {
            if (!Good(b.box->RestoreState(states[i]), "restore") || !b.Change(plan.step * (i + 1u), i)) return false;
            if (!drive(std::min(kBranch, b.ticks - plan.step * (i + 1u)))) return false;
        }
        if (row != rows.size()) { std::printf("FAILED length\n"); return false; }
    }
    std::printf("%s\t%s\t%llu compared\t%llu different\t%s\n", NameOf(path).c_str(), different == 0u ? "same" : "DIFFERENT",
                static_cast<unsigned long long>(compared), static_cast<unsigned long long>(different), first.c_str());
    return different == 0u;
}

bool Speed(const std::string &packs, const std::string &path, double seconds) {
    Box b;
    const auto t0 = Clock::now();
    if (!b.Load(packs, path, SimulationBackend::OptimizedCpu, false)) return false;
    const double load = std::chrono::duration<double>(Clock::now() - t0).count();
    auto start = b.box->CaptureState();
    if (!Good(start, "capture")) return false;
    const std::uint32_t total = std::min(kDrive, b.ticks);
    double best[3] = {1e300, 1e300, 1e300};   // 100 a call, one a call into a view, looked at with PhysicsSandboxTicks
    std::uint64_t restoreCount = 0u; double restore = 0.0;
    PhysicsSandboxStateView view = b.loaded;
    PhysicsSandboxTicks ticks;
    double first = 0.0;   // the first pass, 100 a call: what is found out about the map on the way counts, too
    const auto until = Clock::now() + std::chrono::duration<double>(seconds);
    int pass = 0;
    do {
        for (int way = 0; way < 3; ++way) {
            const auto r0 = Clock::now();
            if (!Good(b.box->RestoreState(start.Value()), "restore")) return false;
            const auto t1 = Clock::now();
            restore += std::chrono::duration<double>(t1 - r0).count(); ++restoreCount;
            for (std::uint32_t at = 0u; at < total;) {
                const std::uint32_t n = way == 1 ? 1u : std::min(way == 0 ? 100u : 64u, total - at);
                const auto r = way == 2 ? b.box->AdvanceTicks(n, ticks) : b.box->AdvanceTicks(n, view);
                if (!Good(r, "ticks")) return false;
                if (way == 2) for (std::uint32_t k = 0u; k < n; ++k) ticks.Read(k, view);
                at += n;
            }
            const double ns = std::chrono::duration<double>(Clock::now() - t1).count() * 1e9 / total;
            if (pass == 0 && way == 0) first = ns;
            best[way] = std::min(best[way], ns);
        }
    } while (++pass < 3 || Clock::now() < until);
    const auto end = b.box->ReadState();
    // The steps that the physics makes of a tick: a fast car's are many.
    std::uint64_t steps = 0u;
    double fastest = 0.0;
    if (!Good(b.box->RestoreState(start.Value()), "restore")) return false;
    b.box->SetRecordContactChecks(true);
    for (std::uint32_t at = 0u; at < total; ++at) {
        if (!Good(b.box->AdvanceTicks(1u, view), "tick")) return false;
        steps += view.contactChecks.size();
        const auto &v = view.car.linearSpeed;
        fastest = std::max(fastest, std::sqrt(double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z) * 3.6);
    }
    const auto scene = b.box->ReadScene();
    if (!Good(scene, "scene") || !Good(end, "end")) return false;
    const auto &s = scene.Value();
    const auto &r = s.raceRules;
    std::string missing;
    for (const auto f : r.notSimulated) missing += std::to_string(int(f)) + ",";
    std::printf("%s\t%u\t%.0f\t%.0f\t%.0f\tfirst %.0f\t%.2f steps\t%.0f ns/step\t%.0f km/h\trestore %.2f us\tload %.2f s\tenv %d/%d car %d mode %d world %d motions %zu changes %d draws %zu clips %zu tris %zu shapes %zu triggers %zu othercars %zu missing %zu not %s finished %d givenup %d\n",
                NameOf(path).c_str(), total, best[0], best[1], best[2], first, double(steps) / total, best[0] * total / double(steps ? steps : 1u), fastest, restore * 1e6 / double(restoreCount), load,
                int(r.mapEnvironment), int(r.decorationEnvironment), int(r.vehicleModel), int(r.playMode), int(r.mapWorld), s.blockMotions.size(),
                r.carChanges != 0u, s.recordedFrames.scriptDraws.size(), s.recordedFrames.clipStartDelays.size(), s.collisionTriangles.size(), s.carEllipsoids.size(),
                s.checkpointTriggers.size(), s.otherCars.size(), r.missingBlocks.size(), missing.c_str(), end.Value().raceCompleted, end.Value().raceGivenUp);
    return true;
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: forevervalidator-cpu-matrix PACKS record|check|speed DIR|SECONDS REPLAY...\n"); return 2; }
    const std::string packs = argv[1], what = argv[2];
    bool ok = true;
    for (int i = 4; i < argc; ++i) {
        const bool good = what == "record" ? Record(packs, argv[i], argv[3])
                        : what == "check" ? Check(packs, argv[i], argv[3])
                                          : Speed(packs, argv[i], std::atof(argv[3]));
        if (!good) std::printf("%s\tNOT DONE\n", NameOf(argv[i]).c_str());
        std::fflush(stdout);
        ok = ok && good;
    }
    return ok ? 0 : 1;
}
