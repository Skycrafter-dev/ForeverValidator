// forevervalidator-search-matrix: how fast every kind of search runs on one engine, and what it finds.
//
//   forevervalidator-search-matrix PACKS ENGINE [options] LABEL=REPLAY[@BRANCH_MS]...
//   forevervalidator-search-matrix PACKS describe REPLAY...
//
// ENGINE: cuda | hip | twin-gpu | twin-cpu | cpu | delegate
//   cuda, hip   the exact GPU search (PhysicsSandboxCudaSearchSession on such a sandbox)
//   twin-gpu    the Twin search with its physics on the GPU, twin-cpu on -t threads
//   cpu         ForeverTAS's exact CPU search without its evaluators: a clone per thread, back to the branch,
//               other inputs, then ticks the way the kind lets ForeverTAS run them (64 back to back, or one
//               at a time); its candidates are this tool's own, not the GPU's
//   delegate    the Twin search's loop over the Optimized CPU: the exact engine's results on the GPU's candidates
//               (velocity, point, pose, volume, stunt and finish targets without conditions)
//
// Options:
//   -k KIND,...     only these kinds (a name, or a prefix ending in *); -K KIND,...: all but these
//   -b N,...        attempts per batch (default 256,16384,max: 256 is what ForeverTAS starts with; max: the largest that fits, from 131072 down)
//   -n N            measured batches (default: 65536 attempts' worth, 3 to 12)
//   -s SECONDS      no further batch of a row once its batches took this long (default 2; more than 2: as many batches as that takes)
//   -t N            CPU threads (default: all)
//   -c N            attempts whose ticks are counted for engines that do not count them (default 256, 0: no count)
//   -e N            every attempt: attempts 1..N one by one, each in a session without an incumbent, so none is cut
//                   short or hidden by a better one; prints a hash of each (instead of the speed)
//   -S DIR          a test build with the records patch writes every attempt's result there (compare_records.py)
//   -x MS           a launch longer than this ends the program (exit 5), for a card that also drives a display
//   -l MS           launchMilliseconds (default 30, as ForeverTAS)
//   -a KIND         start after this kind (to go on after a crash)
//   -v              the card's free memory while the search is there (nvidia-smi), as "card_free_mib"
//   -L              list the kinds
//
// JSON lines on stdout. A row's "hashes" are the running hash after the baseline and after each batch of everything
// a batch returns (counts, totals, improvements, the best's score, tick, details and inputs): two versions agree on
// a row when the shorter list is the beginning of the longer one. "ticks" are ticks really simulated: the engine's
// own count (twin, cpu, and the exact GPU engines' newer kernel, which says it), or for the older exact kernel the count of a Twin CPU session with the same judge, attempts
// and incumbent, every attempt from the branch ("ticks_from": "twin-count"; the Twin's car takes nearly the same
// way). tools/search_matrix/matrix_table.py makes the table.
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/experimental/trigger_zone.h>
#include <forevervalidator/native.h>

#if FOREVERVALIDATOR_SEARCH_MATRIX_AROUND_WALLS
#include "evaluators/around_walls_distance.h"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using Clock = std::chrono::steady_clock;
using Op = PhysicsSandboxCudaConditionOpcode;
using Val = PhysicsSandboxCudaConditionValue;
using Instruction = PhysicsSandboxCudaConditionInstruction;
using Program = std::vector<Instruction>;
using Configuration = PhysicsSandboxCudaSearchConfiguration;
using Session = PhysicsSandboxCudaSearchSession;
using Batch = PhysicsSandboxCudaSearchBatch;

namespace {

// CPU time of all threads: what a busy computer does not change much.
double CpuSeconds() { return double(std::clock()) / CLOCKS_PER_SEC; }
double Seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

struct Fnv {
    std::uint64_t h = 1469598103934665603ull;
    void Bytes(const void *p, std::size_t n) {
        const auto *b = static_cast<const unsigned char *>(p);
        for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    }
    template <class T> void Put(const T &v) { Bytes(&v, sizeof v); }
};

std::string Quote(const std::string &s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 0x20) out += ' ';
        else out += c;
    }
    return out + "\"";
}

// One JSON object on one line.
class Row {
public:
    Row &Text(const char *key, const std::string &value) { return Raw(key, Quote(value)); }
    Row &Number(const char *key, double value) {
        char text[40];
        std::snprintf(text, sizeof text, std::isfinite(value) ? "%.10g" : "null", value);
        return Raw(key, text);
    }
    Row &Raw(const char *key, const std::string &value) {
        text_ += (text_.empty() ? "{" : ", ") + Quote(key) + ": " + value;
        return *this;
    }
    void Print() { std::printf("%s}\n", text_.c_str()); std::fflush(stdout); }
private:
    std::string text_;
};

std::string Hex(std::uint64_t v) {
    char text[24];
    std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(v));
    return text;
}

std::string TextOf(const PhysicsSandboxError &error) {
    std::string text = error.diagnostic.empty() ? "error " + std::to_string(int(error.code)) : error.diagnostic;
    return text;
}

// ---- a map and the drive on it --------------------------------------------------------------------------------------

struct Tick {
    Vector3 position{}, speed{};
    float rotation[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    bool completed = false;
    std::uint32_t stunts = 0u;
    std::vector<PhysicsSandboxAcceptedCheckpointEvent> events;
};

struct Map {
    std::string label, path, packs;
    std::int64_t askedBranchMs = -1;
    std::vector<std::byte> bytes;
    std::optional<PhysicsSandbox> cpu, device;
    std::optional<PhysicsSandboxState> cpuStart, deviceStart;
    PhysicsSandboxSceneView scene;
    PhysicsSandboxStateView first;
    std::vector<Tick> ticks;   // ticks[i]: after tick i + 1, race time 10 * (i + 1)
    std::int64_t endMs = 0;

    const Tick &At(std::int64_t ms) const {
        return ticks[std::size_t(std::clamp<std::int64_t>(ms / 10 - 1, 0, std::int64_t(ticks.size()) - 1))];
    }
};

std::vector<std::byte> ReadBytes(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    std::vector<std::byte> bytes(raw.size());
    if (!raw.empty()) std::memcpy(bytes.data(), raw.data(), raw.size());
    return bytes;
}

bool Open(Map &map, SimulationBackend backend, std::optional<PhysicsSandbox> *box,
          std::optional<PhysicsSandboxState> *start, std::string *error) {
    auto source = OpenInstalledPackDirectory(map.packs);
    if (!source) { *error = "the Packs folder does not open"; return false; }
    PhysicsSandboxOptions options;
    options.backend = backend;
    auto made = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!made) { *error = "sandbox: " + TextOf(made.Error()); return false; }
    box->emplace(std::move(made).Value());
    const auto loaded = (*box)->LoadReplay({map.bytes.data(), map.bytes.size()}, ReplayIdentity{map.label});
    if (!loaded) { *error = "load: " + TextOf(loaded.Error()); return false; }
    auto state = (*box)->CaptureState();
    if (!state) { *error = "state: " + TextOf(state.Error()); return false; }
    start->emplace(std::move(state).Value());
    return true;
}

bool Load(Map &map, std::string *error) {
    map.bytes = ReadBytes(map.path);
    if (map.bytes.empty()) { *error = "cannot read " + map.path; return false; }
    if (!Open(map, SimulationBackend::OptimizedCpu, &map.cpu, &map.cpuStart, error)) return false;
    auto scene = map.cpu->ReadScene();
    if (scene) map.scene = std::move(scene).Value();
    map.first = map.cpu->ReadState().Value();
    map.endMs = std::int64_t(map.first.durationMs) / 10 * 10;
    PhysicsSandboxStateView state;
    for (std::int64_t ms = 10; ms <= map.endMs; ms += 10) {
        const auto advanced = map.cpu->AdvanceTicks(1u, state);
        if (!advanced) { *error = "the drive: " + TextOf(advanced.Error()); return false; }
        Tick tick;
        tick.position = state.car.position;
        tick.speed = state.car.linearSpeed;
        tick.rotation[0] = state.car.rotationX; tick.rotation[1] = state.car.rotationY;
        tick.rotation[2] = state.car.rotationZ; tick.rotation[3] = state.car.rotationW;
        tick.completed = state.raceCompleted;
        tick.stunts = state.stuntsScore.value_or(0u);
        tick.events = state.acceptedCheckpointEvents;
        map.ticks.push_back(std::move(tick));
    }
    return !map.ticks.empty();
}

bool GoTo(PhysicsSandbox &box, const PhysicsSandboxState &start, std::int64_t ms, std::string *error) {
    const auto back = box.RestoreState(start);
    if (!back) { *error = "restore: " + TextOf(back.Error()); return false; }
    for (std::int64_t left = ms / 10; left > 0;) {
        const std::uint32_t n = std::uint32_t(std::min<std::int64_t>(left, 128));
        const auto at = box.AdvanceTicks(n);
        if (!at) { *error = "advance: " + TextOf(at.Error()); return false; }
        left -= n;
    }
    return true;
}

// ---- windows and kinds ----------------------------------------------------------------------------------------------

struct Window {
    std::string name;
    std::int64_t branch = 0, from = 0, to = 0;   // the inputs change in branch + 10 .. to, the target reads from .. to
};

struct Context {
    const Map &map;
    Window window;
    const Tick &At(double fraction) const {
        return map.At(window.branch + std::int64_t(double(window.to - window.branch) * fraction));
    }
};

// How ForeverTAS's CPU search runs a kind's ticks.
enum class Drive { Together, TogetherWithCondition, OneByOne, OneByOneWithChecks };

enum class Mode { Plain, Ordered, Promote };

struct Kind {
    std::string name, window;
    // Fills what differs from the plain search; returns why it does not apply to the map, or "".
    std::function<std::string(const Context &, Configuration &)> build;
    Drive drive = Drive::Together;
    Mode mode = Mode::Plain;
    bool onEveryMap = false;
};

Instruction I(Op op, Val value = Val::Speed, double x = 0.0, double y = 0.0, double z = 0.0) {
    Instruction i;
    i.opcode = op; i.value = value; i.x = x; i.y = y; i.z = z;
    return i;
}
Instruction Number(double x) { return I(Op::Constant, Val::Speed, x); }
Instruction Scalar(Val v) { return I(Op::Scalar, v); }
Program Join(std::initializer_list<Program> parts) {
    Program all;
    for (const Program &p : parts) all.insert(all.end(), p.begin(), p.end());
    return all;
}
// A read of the latest ticks and its own expression.
Program Latest(Op op, double x, double y, const Program &expression) {
    Program all{I(op, Val::Position, x, y, double(expression.size()))};
    all.insert(all.end(), expression.begin(), expression.end());
    return all;
}
const Program kFaster{Scalar(Val::Speed), Number(1.0), I(Op::Greater)};

PhysicsSandboxCudaConditionProgram Condition(Program instructions) {
    PhysicsSandboxCudaConditionProgram program;
    program.instructions = std::move(instructions);
    return program;
}
PhysicsSandboxCudaVector3 V(const Vector3 &v, double dx = 0.0, double dy = 0.0, double dz = 0.0) {
    return {double(v.x) + dx, double(v.y) + dy, double(v.z) + dz};
}
double Length(const Vector3 &v) { return std::sqrt(double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z); }

PhysicsSandboxCudaScriptedEvaluator Scripted(PhysicsSandboxCudaScriptedObjectiveKind kind, Program program, double target = 0.0) {
    PhysicsSandboxCudaScriptedEvaluator e;
    e.objectives.push_back({kind, target, std::move(program)});
    return e;
}

PhysicsSandboxCudaInputInsertionModifier Insertion(const Configuration &c, std::uint32_t seed = 7u) {
    PhysicsSandboxCudaInputInsertionModifier m;
    m.window = {c.earliestMutationTimeMs, c.evaluationEndTimeMs, seed};
    m.steering = {true, 1u, 3u, 200};
    return m;
}
PhysicsSandboxCudaExistingEventModifier Existing(const Configuration &c, std::uint32_t seed = 8u) {
    PhysicsSandboxCudaExistingEventModifier m;
    m.window = {c.earliestMutationTimeMs, c.evaluationEndTimeMs, seed};
    m.minimumCount = 1u; m.maximumCount = 3u; m.maximumTimeShiftMs = 50;
    m.steeringDeltaMinimum = -20000; m.steeringDeltaMaximum = 20000;
    return m;
}
PhysicsSandboxCudaSmoothSteeringModifier Smooth(const Configuration &c, std::uint32_t seed = 9u) {
    PhysicsSandboxCudaSmoothSteeringModifier m;
    m.window = {c.earliestMutationTimeMs, c.evaluationEndTimeMs, seed};
    m.deformationCount = 2u; m.radiusMs = 200; m.amplitudeMinimum = -30000; m.amplitudeMaximum = 30000;
    return m;
}
PhysicsSandboxCudaRandomSteeringModifier Random(const Configuration &c, std::uint32_t seed = 10u) {
    return {{c.earliestMutationTimeMs, c.evaluationEndTimeMs, seed}};
}
PhysicsSandboxCudaInputDeletionModifier Deletion(const Configuration &c, std::uint32_t seed = 11u) {
    PhysicsSandboxCudaInputDeletionModifier m;
    m.window = {c.earliestMutationTimeMs, c.evaluationEndTimeMs, seed};
    m.steering = {true, 2u};
    return m;
}
void Modify(Configuration &c, const char *letters) {   // i e s r d, in order
    c.modifiers.clear();
    std::uint32_t seed = 7u;
    for (const char *p = letters; *p; ++p, ++seed) {
        if (*p == 'i') c.modifiers.push_back(Insertion(c, seed));
        else if (*p == 'e') c.modifiers.push_back(Existing(c, seed));
        else if (*p == 's') c.modifiers.push_back(Smooth(c, seed));
        else if (*p == 'r') c.modifiers.push_back(Random(c, seed));
        else c.modifiers.push_back(Deletion(c, seed));
    }
}
void Segments(Configuration &c, std::uint32_t count, std::uint32_t changed) {
    const std::int64_t first = c.earliestMutationTimeMs / 10, ticks = c.evaluationEndTimeMs / 10 - first + 1;
    for (std::int64_t s = 0; s < count; ++s) {
        const std::int64_t a = first + ticks * s / count, b = first + ticks * (s + 1) / count - 1;
        if (b >= a) c.mutationSegments.push_back({a * 10, b * 10});
    }
    c.changedSegmentCount = changed;
}

// The first checkpoint or finish of the drive in the window.
const PhysicsSandboxAcceptedCheckpointEvent *EventIn(const Context &x, bool finish) {
    for (std::int64_t ms = x.window.from; ms <= x.window.to; ms += 10) {
        for (const auto &e : x.map.At(ms).events) if (e.finish == finish) return &e;
    }
    return nullptr;
}

std::string DistanceTo(const Context &x, Configuration &c, bool finish, bool walls) {
    PhysicsSandboxCudaDistanceEvaluator e;
    const auto *event = EventIn(x, finish);
    if (event == nullptr) return "the drive takes none in the window";
    e.finish = finish;
    e.checkpointIndex = finish ? 0u : event->checkpointIndex;
    e.lap = std::uint32_t(event->lap);
    if (!finish) e.checkpointSlot = event->checkpointSlot;
    if (walls) {
#if FOREVERVALIDATOR_SEARCH_MATRIX_AROUND_WALLS
        double radius = 1.0;
        for (std::size_t i = 0; i < x.map.scene.carEllipsoids.size(); ++i) {
            bool wheel = false;
            for (const auto w : x.map.scene.carWheelShapes) wheel |= w == std::int32_t(i);
            const Vector3 &r = x.map.scene.carEllipsoids[i].radii;
            if (!wheel) { radius = std::min({double(r.x), double(r.y), double(r.z)}); break; }
        }
        std::vector<PhysicsSandboxCollisionTriangle> triggers;
        for (const auto &t : x.map.scene.checkpointTriggers) triggers.insert(triggers.end(), t.triangles.begin(), t.triangles.end());
        for (const auto &t : x.map.scene.checkpointTriggers) {
            const bool isFinish = t.role != PhysicsSandboxCheckpointTriggerRole::Checkpoint;
            if (isFinish != finish || (!finish && t.checkpointSlot != event->checkpointSlot)) continue;
            if (t.blockMotion >= 0) { e.aroundWalls.push_back(nullptr); continue; }
            e.aroundWalls.push_back(forevertas::AroundWallsDistance::Shared(
                    x.map.scene.collisionTriangles, t.triangles, triggers, radius, 64.0)->GpuTable());
        }
#else
        return "built without ForeverTAS's way around walls (FOREVERVALIDATOR_SEARCH_MATRIX_FOREVERTAS)";
#endif
    }
    c.evaluator = e;
    return "";
}

// As near as possible to what no attempt has to get to: the finish from the middle of the drive, or the checkpoint
// just before the drive takes it.
std::string DistanceUnreached(const Context &x, Configuration &c, bool nearly) {
    PhysicsSandboxCudaDistanceEvaluator e;
    e.finish = !nearly;
    e.checkpointIndex = 0u;
    e.lap = 1u;
    if (nearly) {
        const auto *event = EventIn(x, false);
        if (event == nullptr) return "the drive takes none in the window";
        std::int64_t ms = x.window.from;
        while (x.map.At(ms).events.empty()) ms += 10;
        if (ms - 20 <= c.evaluationStartTimeMs) return "the drive takes it at once";
        c.evaluationEndTimeMs = ms - 20;
        e.checkpointIndex = event->checkpointIndex;
        e.lap = std::uint32_t(event->lap);
        e.checkpointSlot = event->checkpointSlot;
    }
    c.evaluator = e;
    return "";
}

std::string Checkpoint(const Context &x, Configuration &c, bool finish) {
    const auto *event = EventIn(x, finish);
    if (event == nullptr) return "the drive takes none in the window";
    PhysicsSandboxCudaCheckpointEvaluator e;
    e.finish = finish;
    e.checkpointIndex = finish ? 0u : event->checkpointIndex;
    e.lap = std::uint32_t(event->lap);
    c.evaluator = e;
    return "";
}

// Speed along the drive's last direction in the window.
PhysicsSandboxCudaVelocityEvaluator Velocity(const Context &x, bool projected) {
    PhysicsSandboxCudaVelocityEvaluator e;
    const Vector3 speed = x.At(1.0).speed;
    const double length = Length(speed);
    e.projected = projected;
    e.minimumAlignment = -2.0;
    e.direction = length > 0.0 ? PhysicsSandboxCudaVector3{speed.x / length, speed.y / length, speed.z / length}
                               : PhysicsSandboxCudaVector3{1.0, 0.0, 0.0};
    return e;
}
PhysicsSandboxCudaPoseEvaluator Pose(const Context &x) {
    PhysicsSandboxCudaPoseEvaluator e;
    const Tick &t = x.At(0.9);
    e.targetPosition = V(t.position, 3.0, 0.0, 3.0);
    e.targetRotationX = t.rotation[0]; e.targetRotationY = t.rotation[1];
    e.targetRotationZ = t.rotation[2]; e.targetRotationW = t.rotation[3];
    return e;
}
Program ToPoint(const Vector3 &p) {
    return {I(Op::Vector, Val::Position), I(Op::ConstantVector, Val::Speed, p.x, p.y, p.z), I(Op::Distance)};
}


// The world's axes turned by 20, 35 and 15 degrees about x, y and z.
std::array<PhysicsSandboxCudaVector3, 3> TurnedAxes() {
    const double toRadians = 3.14159265358979323846 / 180.0;
    const double cx = std::cos(20.0 * toRadians), sx = std::sin(20.0 * toRadians), cy = std::cos(35.0 * toRadians), sy = std::sin(35.0 * toRadians),
                 cz = std::cos(15.0 * toRadians), sz = std::sin(15.0 * toRadians);
    return {{{cz * cy, sz * cy, -sy}, {cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx}, {cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx}}};
}

std::vector<Kind> Kinds() {
    using Objective = PhysicsSandboxCudaScriptedObjectiveKind;
    std::vector<Kind> all;
    using Build = std::function<void(const Context &, Configuration &)>;
    const auto add = [&](std::string name, const char *window, Build build, Drive drive = Drive::Together,
                         Mode mode = Mode::Plain, bool everyMap = false) {
        all.push_back({std::move(name), window,
                       [build](const Context &x, Configuration &c) { build(x, c); return std::string(); }, drive, mode, everyMap});
    };
    const auto asks = [&](std::string name, const char *window, std::function<std::string(const Context &, Configuration &)> build,
                          Drive drive = Drive::Together, bool everyMap = false) {
        all.push_back({std::move(name), window, std::move(build), drive, Mode::Plain, everyMap});
    };
    const auto plain = [](const Context &, Configuration &) {};

    // The plain search: the most speed, one insertion pass. Everything is compared with it.
    add("plain", "mid", plain, Drive::Together, Mode::Plain, true);
    add("window-short", "short", plain);
    add("window-long", "long", plain, Drive::Together, Mode::Plain, true);
    add("window-race", "race", plain);

    // Targets.
    add("velocity-projected", "mid", [](const Context &x, Configuration &c) { c.evaluator = Velocity(x, true); });
    add("velocity-aligned", "mid", [](const Context &x, Configuration &c) {
        auto e = Velocity(x, false); e.alignmentEnabled = true; e.minimumAlignment = 0.9; c.evaluator = e; });
    add("velocity-towards", "mid", [](const Context &x, Configuration &c) {
        auto e = Velocity(x, true); e.towardsPoint = true; e.point = V(x.At(1.0).position, 20.0, 0.0, 20.0); c.evaluator = e; });
    add("velocity-hold", "mid", [](const Context &, Configuration &c) {
        PhysicsSandboxCudaVelocityEvaluator e; e.holdTicks = 10u; e.holdAllowedDrop = 0.05; c.evaluator = e; });
    add("point", "mid", [](const Context &x, Configuration &c) {
        c.evaluator = PhysicsSandboxCudaPointEvaluator{V(x.At(0.9).position, 3.0, 0.0, 3.0)}; });
    add("pose", "mid", [](const Context &x, Configuration &c) { c.evaluator = Pose(x); });
    add("pose-speed", "mid", [](const Context &x, Configuration &c) {
        auto e = Pose(x); e.secondaryMode = pose_secondary::Mode::Speed; e.secondaryTolerance = 2.0; c.evaluator = e; });
    const auto box = [](const Context &x, Configuration &c, bool speed) {
        PhysicsSandboxCudaVolumeEntryEvaluator e;
        e.minimum = V(x.At(0.85).position, -4.0, -4.0, -4.0);
        e.maximum = V(x.At(0.85).position, 4.0, 4.0, 4.0);
        e.entrySpeed = speed; c.evaluator = e; };
    add("volume-time", "mid", [box](const Context &x, Configuration &c) { box(x, c, false); });
    add("volume-speed", "mid", [box](const Context &x, Configuration &c) { box(x, c, true); });
    const auto shape = [](const Context &x, Configuration &c, bool speed) {
        PhysicsSandboxCudaCustomVolumeEntryEvaluator e;
        e.origin = V(x.At(0.85).position, -5.0, -4.0, -5.0);
        e.depth = 8.0;
        e.polygon = {{3.0, 0.0, 0.0}, {7.0, 0.0, 0.0}, {10.0, 5.0, 0.0}, {7.0, 10.0, 0.0}, {3.0, 10.0, 0.0}, {0.0, 5.0, 0.0}};
        e.entrySpeed = speed; c.evaluator = e; };
    add("shape-time", "mid", [shape](const Context &x, Configuration &c) { shape(x, c, false); });
    add("shape-speed", "mid", [shape](const Context &x, Configuration &c) { shape(x, c, true); });
    add("shape-turned", "mid", [shape](const Context &x, Configuration &c) {
        shape(x, c, false);
        auto &e = std::get<PhysicsSandboxCudaCustomVolumeEntryEvaluator>(c.evaluator);
        e.turned = true;
        e.axes = TurnedAxes();
        const auto &[a, b, d] = e.axes;
        const Vector3 p = x.At(0.85).position;   // (its middle where the plain one has it)
        e.origin = {p.x - (5.0 * a.x + 4.0 * b.x + 5.0 * d.x), p.y - (5.0 * a.y + 4.0 * b.y + 5.0 * d.y), p.z - (5.0 * a.z + 4.0 * b.z + 5.0 * d.z)}; });
    asks("stunt-points", "mid", [](const Context &x, Configuration &c) -> std::string {
        c.evaluator = PhysicsSandboxCudaStuntPointsEvaluator{};
        return x.map.first.stuntsScore ? "" : "not a stunts map"; }, Drive::OneByOne, true);
    // Gates: one on the drive's way with room, one with limits on speed, heading and height behind a waypoint, one that nothing
    // reaches (its closest approach), one that asks for wheels on the ground.
    const auto gateAt = [](const Context &x, double part) {
        const Tick &t = x.At(part);
        gate_entry::Gate g;
        const double along = std::hypot(t.speed.x, t.speed.z);
        g.x = t.position.x; g.y = t.position.y; g.z = t.position.z;
        g.directionX = along > 0.0 ? t.speed.x / along : 0.0; g.directionZ = along > 0.0 ? t.speed.z / along : 1.0;
        return g; };
    const auto gates = [&](std::string name, std::function<std::vector<gate_entry::Gate>(const Context &)> make, bool soft, bool everyMap = false) {
        asks(std::move(name), "mid", [make, soft](const Context &x, Configuration &c) -> std::string {
            PhysicsSandboxCudaGateEntryEvaluator e;
            e.gates = make(x); e.soft = soft; c.evaluator = e;
            return ""; }, Drive::OneByOne, everyMap); };
    gates("gates", [gateAt](const Context &x) { return std::vector<gate_entry::Gate>{gateAt(x, 0.85)}; }, true, true);
    gates("gates-hard", [gateAt](const Context &x) { return std::vector<gate_entry::Gate>{gateAt(x, 0.78), gateAt(x, 0.85)}; }, false);
    gates("gates-limits", [gateAt](const Context &x) {
        auto a = gateAt(x, 0.78), b = gateAt(x, 0.85);
        b.speedMinKmh = Length(x.At(0.85).speed) * 3.6;
        b.yawMinDeg = std::atan2(b.directionX, b.directionZ) * 180.0 / 3.14159265358979323846 - 1.0; b.yawWidthDeg = 1.5;
        b.lateralMin = -0.05; b.lateralMax = 0.4; b.heightMin = -0.01;
        return std::vector<gate_entry::Gate>{a, b}; }, true);
    gates("gates-missed", [gateAt](const Context &x) {
        auto g = gateAt(x, 0.85); g.x += 40.0; g.z += 40.0; g.lateralMin = -1.0; g.lateralMax = 1.0;
        return std::vector<gate_entry::Gate>{g}; }, true);
    gates("gates-wheels", [gateAt](const Context &x) {
        auto g = gateAt(x, 0.85); g.minimumWheels = 4;
        return std::vector<gate_entry::Gate>{gateAt(x, 0.78), g}; }, true);
    add("condition-time", "mid", [](const Context &x, Configuration &c) {
        c.evaluator = PhysicsSandboxCudaConditionTimeEvaluator{};
        c.condition = Condition({Scalar(Val::Speed), Number(Length(x.At(0.85).speed)), I(Op::Greater)}); });
    add("finish-plain", "finish", plain, Drive::Together, Mode::Plain, true);
    asks("finish-time", "finish", [](const Context &x, Configuration &c) -> std::string {
        c.evaluator = PhysicsSandboxCudaFinishTimeEvaluator{};
        return EventIn(x, true) ? "" : "the drive does not finish"; }, Drive::Together, true);
    asks("finish-event", "finish", [](const Context &x, Configuration &c) { return Checkpoint(x, c, true); });
    asks("distance-finish", "finish", [](const Context &x, Configuration &c) { return DistanceTo(x, c, true, false); },
         Drive::OneByOneWithChecks);
    asks("distance-unreached", "mid", [](const Context &x, Configuration &c) { return DistanceUnreached(x, c, false); },
         Drive::OneByOneWithChecks);
    asks("distance-nearly", "checkpoint", [](const Context &x, Configuration &c) { return DistanceUnreached(x, c, true); },
         Drive::OneByOneWithChecks);
    add("checkpoint-plain", "checkpoint", plain);
    asks("checkpoint-time", "checkpoint", [](const Context &x, Configuration &c) { return Checkpoint(x, c, false); },
         Drive::Together, true);
    asks("distance-checkpoint", "checkpoint", [](const Context &x, Configuration &c) { return DistanceTo(x, c, false, false); },
         Drive::OneByOneWithChecks);
    asks("distance-walls", "checkpoint", [](const Context &x, Configuration &c) { return DistanceTo(x, c, false, true); },
         Drive::OneByOneWithChecks);

    // Custom targets. (ForeverTAS adds the condition "1" to them.)
    const auto custom = [&](std::string name, std::function<PhysicsSandboxCudaScriptedEvaluator(const Context &)> target,
                            Drive drive = Drive::Together, bool everyMap = false) {
        add(std::move(name), "mid", [target](const Context &x, Configuration &c) {
            c.evaluator = target(x); c.condition = Condition({Number(1.0)}); }, drive, Mode::Plain, everyMap); };
    custom("custom-max", [](const Context &) { return Scripted(Objective::Max, {Scalar(Val::Speed)}); }, Drive::Together, true);
    custom("custom-min", [](const Context &x) { return Scripted(Objective::Min, ToPoint(x.At(0.9).position)); });
    custom("custom-target", [](const Context &x) { return Scripted(Objective::Target, {Scalar(Val::Speed)}, Length(x.At(0.9).speed)); });
    custom("custom-two", [](const Context &x) {
        auto e = Scripted(Objective::Max, {Scalar(Val::Speed)});
        e.objectives.push_back({Objective::Min, 0.0, ToPoint(x.At(0.9).position)});
        return e; });
    custom("custom-history", [](const Context &) {
        return Scripted(Objective::Max, Join({Latest(Op::SumTicks, 20.0, 20.0, {Scalar(Val::Speed)}),
                                              Latest(Op::MaxTicks, 32.0, 32.0, {Scalar(Val::LocalSpeed)}), {I(Op::Add)},
                                              Latest(Op::TickAgo, 5.0, 6.0, {Scalar(Val::Speed)}), {I(Op::Subtract)}})); });
    custom("custom-first", [](const Context &) {
        return Scripted(Objective::Max, Join({Latest(Op::FirstTick, 1.0, 1.0, kFaster), {Scalar(Val::Speed), I(Op::Multiply)}})); });
    custom("custom-box", [](const Context &x) {
        const Vector3 p = x.At(0.85).position;
        return Scripted(Objective::Max, {I(Op::TriggerEntrySpeed, Val::Position, trigger_zone::kBox, 0.0, 2.0),
                                         I(Op::ConstantVector, Val::Speed, p.x - 4.0, p.y - 4.0, p.z - 4.0),
                                         I(Op::ConstantVector, Val::Speed, p.x + 4.0, p.y + 4.0, p.z + 4.0)}); });
    custom("custom-turned", [](const Context &x) {
        const Vector3 p = x.At(0.85).position;
        std::vector<Instruction> program{I(Op::TriggerEntrySpeed, Val::Position, trigger_zone::kTurnedBox, 0.0, 6.0),
                                         I(Op::ConstantVector, Val::Speed, -4.0, -3.0, -5.0), I(Op::ConstantVector, Val::Speed, 4.0, 3.0, 5.0),
                                         I(Op::ConstantVector, Val::Speed, p.x, p.y, p.z)};
        for (const auto &axis : TurnedAxes()) program.push_back(I(Op::ConstantVector, Val::Speed, axis.x, axis.y, axis.z));
        return Scripted(Objective::Max, std::move(program)); });
    custom("custom-trigger", [](const Context &) {
        return Scripted(Objective::Min, {I(Op::CarTriggerDistance, Val::Speed, -1.0)}); }, Drive::OneByOneWithChecks);

    // Stunt points that only a program asks for.
    asks("custom-points", "mid", [](const Context &x, Configuration &c) -> std::string {
        c.evaluator = Scripted(Objective::Max, {I(Op::StuntPoints), Scalar(Val::Speed), I(Op::Add)});
        c.condition = Condition({Number(1.0)});
        return x.map.first.stuntsScore ? "" : "not a stunts map"; }, Drive::OneByOne);
    asks("condition-points", "mid", [](const Context &x, Configuration &c) -> std::string {
        c.condition = Condition({I(Op::StuntPoints), Number(-1.0), I(Op::Greater)});
        return x.map.first.stuntsScore ? "" : "not a stunts map"; }, Drive::OneByOne);

    // Conditions.
    const auto rule = [&](std::string name, std::function<PhysicsSandboxCudaConditionProgram(const Context &)> make, bool everyMap = false) {
        add(std::move(name), "mid", [make](const Context &x, Configuration &c) { c.condition = make(x); },
            Drive::TogetherWithCondition, Mode::Plain, everyMap); };
    rule("condition-simple", [](const Context &) { return Condition(kFaster); }, true);
    rule("condition-car", [](const Context &) {
        return Condition(Join({kFaster, {Scalar(Val::Gear), Number(0.0), I(Op::GreaterOrEqual), I(Op::LogicalAnd),
                                         Scalar(Val::WheelGroundContact0), Number(-1.0), I(Op::Greater), I(Op::LogicalAnd)}})); });
    rule("condition-long", [](const Context &) {
        Program p = kFaster;
        for (int i = 0; i < 60; ++i) { p.insert(p.end(), kFaster.begin(), kFaster.end()); p.push_back(I(Op::LogicalAnd)); }
        return Condition(p); });
    rule("condition-previous", [](const Context &) {
        return Condition({I(Op::Previous, Val::Rpm), Number(-1.0), I(Op::Greater)}); });
    rule("condition-history", [](const Context &) {
        return Condition(Join({Latest(Op::TicksAtLeast, 3.0, 10.0, kFaster), {I(Op::Constant, Val::Speed, 0.5), I(Op::Greater)}})); });
    rule("condition-trigger", [](const Context &) {
        return Condition({I(Op::CarTriggerDistance, Val::Speed, -1.0), Number(-1.0), I(Op::Greater)}); });
    rule("condition-trigger-near", [](const Context &) {
        return Condition({I(Op::CarTriggerDistance, Val::Speed, -1.0), Number(12.0), I(Op::Less)}); });
    rule("condition-trigger-far", [](const Context &) {
        return Condition({I(Op::CarTriggerDistance, Val::Speed, -1.0), Number(30.0), I(Op::GreaterOrEqual)}); });
    rule("condition-wheel", [](const Context &x) {
        const Vector3 p = x.At(0.5).position;
        return Condition({I(Op::ConstantVector, Val::Speed, p.x, p.y, p.z), I(Op::WheelShapeDistance, Val::WheelShape0),
                          Number(-10.0), I(Op::Greater)}); });
    rule("condition-windows", [](const Context &x) {
        const std::int64_t b = x.window.branch, w = x.window.to - b;
        PhysicsSandboxCudaConditionProgram p;
        p.windows.push_back({false, b + 10, b + w / 2, kFaster});
        p.windows.push_back({true, b + w / 2, b + w, kFaster});
        return p; }, true);
    rule("condition-fails", [](const Context &x) {   // most attempts end early
        const std::int64_t b = x.window.branch, w = x.window.to - b;
        PhysicsSandboxCudaConditionProgram p;
        p.windows.push_back({false, b + 10, b + w, Join({ToPoint(x.At(0.5).position),
                {Number(Length({x.At(0.0).position.x - x.At(0.5).position.x, x.At(0.0).position.y - x.At(0.5).position.y,
                                x.At(0.0).position.z - x.At(0.5).position.z}) * 0.5), I(Op::Greater)}})});
        return p; });

    // Passes (ForeverTAS applies a search's passes in order to each attempt).
    for (const auto &[name, letters] : std::vector<std::pair<const char *, const char *>>{
                 {"pass-existing", "e"}, {"pass-smooth", "s"}, {"pass-random", "r"}, {"pass-delete", "d"},
                 {"passes-2", "ie"}, {"passes-2-same", "ii"}, {"passes-5", "eisrd"}, {"passes-10", "eisrdeisrd"}}) {
        const std::string passes = letters;
        add(name, "mid", [passes](const Context &, Configuration &c) { Modify(c, passes.c_str()); }, Drive::Together, Mode::Plain,
            passes == "eisrd");
    }
    add("pass-insert-all", "mid", [](const Context &, Configuration &c) {
        auto m = Insertion(c); m.accelerate = {true, 0u, 2u, 200}; m.brake = {true, 0u, 2u, 200}; c.modifiers = {m}; });
    add("pass-insert-many", "mid", [](const Context &, Configuration &c) {
        auto m = Insertion(c); m.steering = {true, 20u, 40u, 200}; c.modifiers = {m}; });
    add("segments-1-of-8", "mid", [](const Context &, Configuration &c) { Segments(c, 8u, 1u); });
    add("segments-8-of-8", "mid", [](const Context &, Configuration &c) { Segments(c, 8u, 8u); });
    add("segments-passes", "mid", [](const Context &, Configuration &c) { Modify(c, "eis"); Segments(c, 8u, 2u); });
    // The conditions read the last improvement's car: attempts are taken in order up to each improvement.
    add("ordered", "mid", [](const Context &, Configuration &c) {
        c.orderedAdmission = true;
        c.scoringReadFields = {Val::Speed, Val::Position};
        c.condition = Condition({Scalar(Val::Speed), Number(0.0), I(Op::Greater)}); }, Drive::TogetherWithCondition, Mode::Ordered);
    // "Build on each new best": after a batch with a new best, its inputs become the base.
    add("promote", "mid", plain, Drive::Together, Mode::Promote, true);
    add("promote-passes", "mid", [](const Context &, Configuration &c) { Modify(c, "eis"); }, Drive::Together, Mode::Promote);
    add("promote-finish", "finish", [](const Context &, Configuration &c) { c.evaluator = PhysicsSandboxCudaFinishTimeEvaluator{}; },
        Drive::Together, Mode::Promote);
    return all;
}

// nullopt: the drive has no such window.
std::optional<Window> WindowOf(const Map &map, const std::string &name) {
    const std::int64_t last = map.endMs;
    std::int64_t finish = 0;
    for (std::size_t i = 0; i < map.ticks.size() && finish == 0; ++i) if (map.ticks[i].completed) finish = std::int64_t(i + 1u) * 10;
    // a place in the drive the shorter windows all have in common
    const std::int64_t usable = finish != 0 ? finish - 200 : last;
    std::int64_t place = map.askedBranchMs >= 0 ? map.askedBranchMs / 10 * 10
                                                : std::max<std::int64_t>(0, (usable - 3000) * 2 / 5) / 10 * 10;
    const auto make = [&](std::int64_t branch, std::int64_t to, double judged) {
        Window w;
        w.name = name; w.branch = branch; w.to = to;
        w.from = std::max(branch + 10, to - std::int64_t(double(to - branch) * judged) / 10 * 10);
        return w; };
    if (name == "mid" || name == "short" || name == "long") {
        const std::int64_t length = name == "mid" ? 3000 : name == "short" ? 1000 : 10000;
        if (place + length > usable) place = usable - length;
        if (place < 0) return std::nullopt;
        return make(place / 10 * 10, place / 10 * 10 + length, 1.0 / 3.0);
    }
    if (name == "race") return make(0, std::min<std::int64_t>(usable, 60000) / 10 * 10, 1.0 / 3.0);
    if (name == "finish") {
        if (finish == 0) return std::nullopt;
        return make(std::max<std::int64_t>(0, finish - 3000), last, 1.0);
    }
    for (std::int64_t ms = std::max<std::int64_t>(place, 2000); ms <= usable; ms += 10) {   // checkpoint
        for (const auto &e : map.At(ms).events) {
            if (!e.finish) return make(ms - 2000, std::min(ms + 1000, last), 1.0);
        }
    }
    return std::nullopt;
}

Configuration Plain(const Window &w) {
    Configuration c;
    c.earliestMutationTimeMs = w.branch + 10;
    c.evaluationStartTimeMs = w.from;
    c.evaluationEndTimeMs = w.to;
    c.evaluator = PhysicsSandboxCudaVelocityEvaluator{};
    c.modifiers.push_back(Insertion(c));
    c.captureBestState = false;   // as ForeverTAS: its Optimized CPU works the best run out
    return c;
}

// ---- running --------------------------------------------------------------------------------------------------------

struct Options {
    std::string packs, engine;
    std::vector<std::string> only, without;
    std::vector<std::uint32_t> batches{256u, 16384u, 0u};   // 0: the largest that fits
    std::uint32_t measured = 0u, threads = std::max(1u, std::thread::hardware_concurrency()), counted = 256u, each = 0u;
    double seconds = 2.0, launchMs = 30.0, mostMs = 0.0;   // (mostMs: a longer launch ends the program, exit 5)
    std::string after, samples;
    bool asksCard = false;
};

bool Matches(const std::vector<std::string> &names, const std::string &name) {
    return std::any_of(names.begin(), names.end(), [&](const std::string &n) {
        return n == name || (!n.empty() && n.back() == '*' && name.compare(0, n.size() - 1u, n, 0, n.size() - 1u) == 0); });
}

bool IsTwin(const std::string &engine) { return engine == "twin-gpu" || engine == "twin-cpu" || engine == "delegate"; }

PhysicsSandboxTwinSearchOptions TwinOptions(const Options &o, const std::string &engine) {
    PhysicsSandboxTwinSearchOptions t;
    t.threads = engine == "twin-gpu" ? std::max(1u, o.threads / 2u) : o.threads;   // (as ForeverTAS)
    t.gpu = engine == "twin-gpu";
    t.debugDelegateToOptimizedCpu = engine == "delegate";
    t.verifyWinners = false;
    return t;
}

void HashBatch(Fnv &f, const Batch &b) {
    f.Put(b.candidateCount); f.Put(b.admittedCandidateCount); f.Put(b.evaluatedCandidateCount);
    f.Put(b.evaluatorCalls); f.Put(b.totalMutationCount); f.Put(b.mutationImprovementCount);
    f.Put(std::uint8_t(b.bestChanged)); f.Put(std::uint8_t(b.bestValid)); f.Put(std::uint8_t(b.bestIsMutation));
    if (!b.bestValid) return;
    f.Put(b.bestCandidateId ? *b.bestCandidateId + 1u : std::uint64_t{0u});
    f.Put(std::uint64_t(b.bestMutationCount)); f.Put(b.bestEvaluationTick);
    f.Put(b.bestScore); f.Put(b.bestTimeMs); f.Put(b.bestDetail0); f.Put(b.bestDetail1);
    for (const double v : b.bestObjectiveScores) f.Put(v);
    for (const double v : b.bestMetricValues) f.Put(v);
    for (const auto &e : b.bestInputs) {
        f.Put(e.timeMs); f.Put(e.action); f.Put(e.value.kind); f.Put(e.value.switchState); f.Put(e.value.analog);
    }
}

bool IsMemory(const PhysicsSandboxError &e) { return e.code == PhysicsSandboxErrorCode::AllocationFailed; }

struct Measured {
    double seconds = 0.0, cpuSeconds = 0.0, createMs = 0.0, baselineMs = 0.0, firstMs = 0.0, setupSeconds = 0.0;
    std::uint64_t attempts = 0u, ticks = 0u, shared = 0u, launches = 0u, resident = 0u;
    std::uint32_t batches = 0u, regs = 0u, promotions = 0u, reruns = 0u;
    std::uint64_t local = 0u, improvements = 0u;
    double longestMs = 0.0, occupancy = 0.0, kernelMs = 0.0, simulationMs = 0.0, mutationMs = 0.0, refineMs = 0.0, winnerMs = 0.0;
    std::uint64_t driven = 0u;   // ticks, as the exact engine counts them (version 6)
    std::string way;             // what it said while the session was made and in the last batch
    double hostGenerationMs = 0.0, hostPhysicsMs = 0.0, hostEvaluationMs = 0.0;
    std::vector<std::string> hashes;
    double cardFreeMiB = 0.0;
};

void AddMetrics(Measured &m, const Batch &b) {
    const auto &x = b.metrics;
    m.ticks += x.hostSimulatedTicks; m.shared += x.hostSharedPrefixTicks;
    m.launches += x.simulationLaunches; m.resident = std::max(m.resident, x.residentDeviceBytes);
    m.longestMs = std::max(m.longestMs, x.longestLaunchMilliseconds);
    m.regs = x.simulationRegistersPerThread; m.local = x.simulationLocalBytesPerThread;
    m.occupancy = x.simulationTheoreticalOccupancy;
    m.kernelMs += x.kernelMilliseconds; m.simulationMs += x.simulationKernelMilliseconds;
    m.mutationMs += x.mutationKernelMilliseconds; m.refineMs += x.finishRefinementKernelMilliseconds;
    m.winnerMs += x.winnerKernelMilliseconds;
    m.hostGenerationMs += x.hostGenerationMilliseconds; m.hostPhysicsMs += x.hostPhysicsMilliseconds;
    m.hostEvaluationMs += x.hostEvaluationMilliseconds; m.reruns += x.aroundWallsReruns;
    m.improvements += b.mutationImprovementCount;
}

// What the exact GPU engine says about its way (FOREVERVALIDATOR_CORE_SAYS=1 from version 6 on): stderr of one row.
class Said {
public:
    explicit Said(bool on) {
#if !defined(_WIN32)
        if (!on) return;
        ::setenv("FOREVERVALIDATOR_CORE_SAYS", "1", 0);
        file_ = std::tmpfile();
        if (file_ == nullptr) return;
        std::fflush(stderr);
        kept_ = ::dup(2);
        ::dup2(::fileno(file_), 2);
#else
        (void)on;
#endif
    }
    ~Said() {
#if !defined(_WIN32)
        if (file_ == nullptr) return;
        std::fflush(stderr);
        ::dup2(kept_, 2);
        ::close(kept_);
        std::fclose(file_);
#endif
    }
    Said(const Said &) = delete;
    Said &operator=(const Said &) = delete;
    std::string New() {   // since the last call
        std::string text;
#if !defined(_WIN32)
        if (file_ == nullptr) return text;
        std::fflush(stderr);
        char part[4096];
        for (;;) {
            const ssize_t n = ::pread(::fileno(file_), part, sizeof part, at_);
            if (n <= 0) break;
            text.append(part, std::size_t(n));
            at_ += n;
        }
#endif
        return text;
    }
private:
    std::FILE *file_ = nullptr;
    int kept_ = -1;
    off_t at_ = 0;
};
// The sum of the numbers before `what` ("ticks driven").
std::uint64_t Sum(const std::string &text, const std::string &what) {
    std::uint64_t sum = 0u;
    for (std::size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1u)) {
        std::size_t from = at;
        while (from > 0u && text[from - 1u] == ' ') --from;
        std::size_t first = from;
        while (first > 0u && std::isdigit(static_cast<unsigned char>(text[first - 1u]))) --first;
        if (first < from) sum += std::stoull(text.substr(first, from - first));
    }
    return sum;
}

bool HigherIsBetter(const Configuration &c) {
    return std::visit([](const auto &e) {
        using E = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<E, PhysicsSandboxCudaVelocityEvaluator> || std::is_same_v<E, PhysicsSandboxCudaStuntPointsEvaluator>) return true;
        else if constexpr (std::is_same_v<E, PhysicsSandboxCudaVolumeEntryEvaluator> || std::is_same_v<E, PhysicsSandboxCudaCustomVolumeEntryEvaluator>) return e.entrySpeed;
        else if constexpr (std::is_same_v<E, PhysicsSandboxCudaConditionTimeEvaluator>) return e.maximize;
        else return false;
    }, c.evaluator);
}

struct Failure { std::string message; bool memory = false; };

// The card's free memory in MiB as its driver says it, every program's use counted (-v; 0: not known).
double CardFreeMiB() {
    double free = 0.0;
#if !defined(_WIN32)
    if (std::FILE *const f = ::popen("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null", "r")) {
        if (std::fscanf(f, "%lf", &free) != 1) free = 0.0;
        ::pclose(f);
    }
#endif
    return free;
}

// One row's search: the baseline, a warm-up batch, then the measured ones.
std::optional<Failure> RunSearch(const Options &o, const std::string &label, const Kind &kind, PhysicsSandbox &box, Configuration c, std::uint32_t batch, Measured &m) {
#if !defined(_WIN32)
    // (a test build with the speed fleet's records patch appends every attempt's result there; others ignore it)
    if (!o.samples.empty()) {
        const std::string file = o.samples + "/" + label + "-" + kind.name + "-" + std::to_string(batch) + ".bin";
        std::remove(file.c_str());
        ::setenv("FOREVERVALIDATOR_SEARCH_SAMPLES", file.c_str(), 1);
    }
#endif
    Fnv hash;
    const auto failure = [](const PhysicsSandboxError &e) { return Failure{TextOf(e), IsMemory(e)}; };
    Said said(o.engine == "cuda" || o.engine == "hip");
    c.maximumBatchSize = batch;
    if (kind.mode == Mode::Promote) c.candidatesPerBaseline = batch;
    const auto t0 = Clock::now();
    auto made = CreatePhysicsSandboxCudaSearchSession(box, c);
    if (!made) return failure(made.Error());
    std::optional<Session> session(std::move(made).Value());
    const auto t1 = Clock::now();
    m.createMs = Seconds(t0, t1) * 1e3;
    auto baseline = session->EvaluateBaseline();
    if (!baseline) return failure(baseline.Error());
    m.baselineMs = Seconds(t1, Clock::now()) * 1e3;
    HashBatch(hash, baseline.Value());
    m.hashes.push_back(Hex(hash.h));
    const std::string made_way = said.New();
    const auto bind = [&](const Batch &b) -> std::optional<Failure> {   // the ordered kind's condition: not slower than the best less 1 m/s
        if (kind.mode != Mode::Ordered || b.bestScoringReadings.empty()) return std::nullopt;
        const auto updated = session->UpdateConditionConstants({{1u, b.bestScoringReadings[0].x - 1.0, 0.0, 0.0}});
        if (!updated) return failure(updated.Error());
        return std::nullopt; };
    if (auto f = bind(baseline.Value())) return f;
    // (an ordered batch ends at its first winner: as ForeverTAS, 32 attempts at first, twice as many after a batch without one, else twice what counted)
    const bool ordered = kind.mode == Mode::Ordered;
    std::uint32_t width = ordered ? std::min(32u, batch) : batch;
    const std::uint32_t wanted = o.measured != 0u ? o.measured : (o.seconds > 2.0 ? 4096u : std::clamp(65536u / batch, 3u, 12u) * (ordered ? 32u : 1u));
    std::uint64_t next = 0u;
    for (std::uint32_t i = 0u; i <= wanted; ++i) {
        const auto from = Clock::now();
        const double cpuFrom = CpuSeconds();
        auto ran = session->RunBatch(next, width);
        const auto batchEnd = Clock::now();
        if (!ran) return failure(ran.Error());
        Batch &b = ran.Value();
        HashBatch(hash, b);
        m.hashes.push_back(Hex(hash.h));
        next += b.admittedCandidateCount;
        if (kind.mode == Mode::Promote) next = (next + batch - 1u) / batch * batch;
        if (ordered) width = std::min(std::max(2u * (b.bestChanged ? std::uint32_t(b.admittedCandidateCount) : width), 4u), batch);
        if (b.bestChanged) if (auto f = bind(b)) return f;
        if (kind.mode == Mode::Promote && b.bestChanged && b.bestIsMutation) {
            const auto replaced = box.ReplaceInputs(b.bestInputs);
            if (!replaced) return failure(replaced.Error());
            auto again = PromotePhysicsSandboxCudaSearchSession(box, std::move(*session), c);
            session.reset();
            if (!again) return failure(again.Error());
            session.emplace(std::move(again).Value());
            auto base = session->EvaluateBaseline();
            if (!base) return failure(base.Error());
            HashBatch(hash, base.Value());
            m.promotions += i != 0u;
        }
        const double took = Seconds(from, Clock::now());
        const std::string now = said.New();
        m.way = made_way + now;
        if (i == 0u) { m.firstMs = took * 1e3; if (took < o.seconds) continue; }   // (a long one is the measurement too)
        m.seconds += took;
        m.cpuSeconds += CpuSeconds() - cpuFrom;
        m.setupSeconds += Seconds(batchEnd, Clock::now());
        m.attempts += b.admittedCandidateCount;
        ++m.batches;
        AddMetrics(m, b);
        m.driven += Sum(now, " ticks driven") + Sum(now, " ticks near them left");   // (the core's, and near blocks that move the other kernel's)
        if (m.seconds >= o.seconds) break;
    }
    if (o.asksCard) m.cardFreeMiB = CardFreeMiB();   // (with the search still there)
    return std::nullopt;
}

// Ticks per attempt when each runs from the branch until its judge stops it, counted on the Twin CPU engine.
std::optional<double> CountTicks(const Options &o, PhysicsSandbox &cpu, Configuration c) {
    if (o.counted == 0u) return std::nullopt;
    c.maximumBatchSize = o.counted;
    c.orderedAdmission = false;
    c.scoringReadFields.clear();
    c.twin = TwinOptions(o, "twin-cpu");
#if !defined(_WIN32)
    ::setenv("FOREVERVALIDATOR_TWIN_SEARCH_DEDUPE", "0", 1);
#endif
    std::optional<double> ticks;
    auto made = CreatePhysicsSandboxCudaSearchSession(cpu, c);
    if (made && made.Value().EvaluateBaseline()) {
        const auto ran = made.Value().RunBatch(0u, o.counted);
        if (ran) ticks = double(ran.Value().metrics.hostSimulatedTicks + ran.Value().metrics.hostSharedPrefixTicks) / o.counted;
    }
#if !defined(_WIN32)
    ::unsetenv("FOREVERVALIDATOR_TWIN_SEARCH_DEDUPE");
#endif
    return ticks;
}

// The same numbers with every compiler.
struct Numbers {
    std::uint64_t s;
    int Between(int low, int high) {
        std::uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        return low + int(z % std::uint64_t(high - low + 1));
    }
};
PhysicsSandboxInputEvent Steer(std::int64_t timeMs, int value) {
    PhysicsSandboxInputEvent e;
    e.timeMs = std::int32_t(timeMs);
    e.action = PhysicsSandboxInputAction::Steer;
    e.value.kind = PhysicsSandboxInputValueKind::Analog;
    e.value.analog = value;
    return e;
}

// ForeverTAS's CPU search as its physics sees it: 1 to 3 steering insertions held up to 200 ms.
std::optional<Failure> RunCpu(const Options &o, const Kind &kind, PhysicsSandbox &box, const Window &w, bool stopsAtFinish, Measured &m) {
    const auto branch = box.CaptureState();
    if (!branch) return Failure{TextOf(branch.Error())};
    std::vector<PhysicsSandbox> boxes;
    const auto t0 = Clock::now();
    for (std::uint32_t t = 0; t < o.threads; ++t) {
        auto copy = ClonePhysicsSandbox(box);
        if (!copy) return Failure{TextOf(copy.Error())};
        boxes.push_back(std::move(copy).Value());
    }
    m.createMs = Seconds(t0, Clock::now()) * 1e3;
    const std::uint32_t ticks = std::uint32_t((w.to - w.branch) / 10);
    struct Part { std::uint64_t attempts = 0u, ticks = 0u, sum = 0u; std::string error; };
    std::vector<Part> parts(boxes.size());
    std::atomic<std::uint64_t> next{0u};
    const std::uint64_t count = 256u;   // (always the same attempts: the hash)
    const auto work = [&](std::size_t id, std::uint64_t limit, Clock::time_point until) {
        PhysicsSandbox &own = boxes[id];
        Part &part = parts[id];
        PhysicsSandboxTicks together;
        together.KeepCarCondition(kind.drive == Drive::TogetherWithCondition);
        own.SetRecordContactChecks(kind.drive == Drive::OneByOneWithChecks);
        PhysicsSandboxStateView state;
        for (std::uint64_t i; (i = next.fetch_add(1u)) < limit || Clock::now() < until;) {
            Numbers random{i * 1000003u + 17u};
            const auto fail = [&](const PhysicsSandboxError &e) { part.error = TextOf(e); };
            const auto back = own.RestoreState(branch.Value());
            if (!back) return fail(back.Error());
            const int first = random.Between(1, int(ticks) - 1), held = random.Between(1, 20);
            const std::int64_t from = w.branch + 10 * first, to = std::min<std::int64_t>(w.to, from + 10 * held);
            std::vector<PhysicsSandboxInputEvent> events{Steer(from, random.Between(-65536, 65536))};
            if (to > from) events.push_back(Steer(to, random.Between(-65536, 65536)));
            const auto replaced = own.ReplaceInputWindow(from, to, std::move(events));
            if (!replaced) return fail(replaced.Error());
            double best = -1e300;
            std::uint32_t done = 0u;
            bool over = false;
            const auto look = [&] { best = std::max(best, Length(state.car.linearSpeed) + double(state.stuntsScore.value_or(0u))); };
            while (done < ticks && !over) {
                if (kind.drive == Drive::Together || kind.drive == Drive::TogetherWithCondition) {
                    const std::uint32_t n = std::min(64u, ticks - done);
                    const auto ran = own.AdvanceTicks(n, together);
                    if (!ran) return fail(ran.Error());
                    for (std::uint32_t k = 0u; k < n && !over; ++k) { together.Read(k, state); look(); over = stopsAtFinish && state.raceCompleted; }
                    done += n;
                } else {
                    const auto ran = own.AdvanceTicks(1u, state);
                    if (!ran) return fail(ran.Error());
                    look(); over = stopsAtFinish && state.raceCompleted;
                    ++done;
                }
            }
            Fnv f;
            f.Put(best); f.Put(state.car.position); f.Put(state.car.linearSpeed); f.Put(state.checkpointsCollected); f.Put(i);
            if (i < count) part.sum += f.h;
            ++part.attempts; part.ticks += done;
        }
    };
    const auto run = [&](std::uint64_t limit, Clock::time_point until) {
        next = 0u;
        for (Part &p : parts) p = Part{};
        const auto from = Clock::now();
        std::vector<std::thread> threads;
        for (std::size_t id = 1u; id < boxes.size(); ++id) threads.emplace_back(work, id, limit, until);
        work(0u, limit, until);
        for (auto &t : threads) t.join();
        return Seconds(from, Clock::now()); };
    const double cpuFrom = CpuSeconds();
    m.seconds = run(count, Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(o.seconds)));
    m.cpuSeconds = CpuSeconds() - cpuFrom;
    std::uint64_t sum = 0u;
    for (const Part &p : parts) {
        if (!p.error.empty()) return Failure{p.error};
        m.attempts += p.attempts; m.ticks += p.ticks; sum += p.sum;
    }
    m.batches = 1u;
    m.hashes.push_back(Hex(sum));
    return std::nullopt;
}

// Attempts 1..N one by one, none against a better attempt; every engine needs the baseline first, so an attempt shows its
// score when it beats that.
void EveryAttempt(const Options &o, const Row &head, PhysicsSandbox &box, Configuration c) {
    c.maximumBatchSize = 1u;
    std::string list;
    std::uint64_t valid = 0u;
    const auto t0 = Clock::now();
    for (std::uint32_t id = 0u; id < o.each; ++id) {
        auto made = CreatePhysicsSandboxCudaSearchSession(box, c);
        if (!made) { Row row = head; row.Text("status", "not supported").Text("message", TextOf(made.Error())).Print(); return; }
        const auto baseline = made.Value().EvaluateBaseline();
        if (!baseline) { Row row = head; row.Text("status", "failed").Text("message", TextOf(baseline.Error())).Print(); return; }
        const auto ran = made.Value().RunBatch(id, 1u);
        if (!ran) { Row row = head; row.Text("status", "failed").Text("message", TextOf(ran.Error())).Print(); return; }
        Fnv f;
        HashBatch(f, ran.Value());
        valid += ran.Value().bestValid && ran.Value().bestIsMutation;
        list += (list.empty() ? "[" : ", ") + Quote(Hex(f.h));
    }
    Row row = head;
    row.Text("status", "ok").Number("attempts", o.each).Number("scored", double(valid)).Number("seconds", Seconds(t0, Clock::now()))
            .Raw("each", list + "]").Print();
}

void RunKind(const Options &o, Map &map, const Kind &kind) {
    Row head;
    head.Text("engine", o.engine).Text("map", map.label).Text("kind", kind.name).Text("window", kind.window);
    const auto stop = [&](const char *status, const std::string &message) {
        Row row = head; row.Text("status", status).Text("message", message).Print(); };
    { Row row = head; row.Text("status", "started").Print(); }
    const std::optional<Window> window = WindowOf(map, kind.window);
    if (!window) return stop("does not apply", "the drive has no such window");
    const Context context{map, *window};
    Configuration c = Plain(*window);
    const std::string reason = kind.build(context, c);
    if (!reason.empty()) return stop("does not apply", reason);
    c.launchMilliseconds = o.launchMs;
    const std::uint32_t timeline = std::uint32_t((window->to - window->branch) / 10);
    head.Number("branch_ms", double(window->branch)).Number("window_ticks", timeline);

    const bool twin = IsTwin(o.engine), onCpu = twin || o.engine == "cpu";
    PhysicsSandbox &box = onCpu ? *map.cpu : *map.device;
    const PhysicsSandboxState &start = onCpu ? *map.cpuStart : *map.deviceStart;
    std::string error;
    if (!GoTo(box, start, window->branch, &error)) return stop("failed", error);
    if (twin) c.twin = TwinOptions(o, o.engine);
    if (o.engine == "cpu") {
        Measured m;
        if (const auto f = RunCpu(o, kind, box, *window, kind.window == "finish" && kind.name != "finish-plain", m)) return stop("failed", f->message);
        Row row = head;
        row.Text("status", "ok").Number("batch", 1).Number("threads", o.threads).Number("attempts", double(m.attempts)).Number("seconds", m.seconds).Number("cpu_seconds", m.cpuSeconds)
                .Number("attempts_per_s", double(m.attempts) / m.seconds).Number("ticks", double(m.ticks))
                .Number("ticks_per_s", double(m.ticks) / m.seconds).Text("ticks_from", "engine")
                .Text("path", kind.drive == Drive::Together ? "64 ticks a call" : kind.drive == Drive::TogetherWithCondition ? "64 ticks a call, car condition"
                        : kind.drive == Drive::OneByOne ? "1 tick a call" : "1 tick a call, contact checks")
                .Raw("hashes", "[" + Quote(m.hashes[0]) + "]").Print();
        return;
    }
    if (o.each != 0u) return EveryAttempt(o, head, box, c);

    std::optional<double> perAttempt;
    if (!twin && kind.mode != Mode::Promote) {
        if (!GoTo(*map.cpu, *map.cpuStart, window->branch, &error)) return stop("failed", error);
        perAttempt = CountTicks(o, *map.cpu, c);
    }
    const auto branch = box.CaptureState();
    if (!branch) return stop("failed", TextOf(branch.Error()));
    for (const std::uint32_t asked : o.batches) {
        std::uint32_t batch = asked != 0u ? asked : 131072u;
        for (;;) {
            Measured m;
            const std::optional<Failure> f = RunSearch(o, map.label, kind, box, c, batch, m);
            if (kind.mode == Mode::Promote) box.RestoreState(branch.Value());
            if (f) {
                if (f->memory && asked == 0u && batch > 1024u) { batch /= 2u; continue; }
                Row row = head;
                row.Text("status", m.hashes.empty() ? (f->memory ? "no memory" : "not supported") : "failed").Number("batch", batch)
                        .Text("message", f->message).Print();
                break;
            }
            // (the Twin's shared beginnings are read from the baseline, not simulated)
            const double ticks = twin ? double(m.ticks) : m.driven != 0u ? double(m.driven)
                    : perAttempt.value_or(double(timeline)) * double(m.attempts);
            char path[200];
            if (twin) {
                std::snprintf(path, sizeof path, "%s, host generation %.2f, judge %.2f us/attempt",
                              o.engine != "twin-gpu" ? "host" : m.hostGenerationMs * 1e3 / double(m.attempts) > 0.2 ? "host jobs" : "device jobs",
                              m.hostGenerationMs * 1e3 / double(m.attempts), m.hostEvaluationMs * 1e3 / double(m.attempts));
            } else {
                std::snprintf(path, sizeof path, "kernel %u regs, %llu B local, occupancy %.2f", m.regs,
                              static_cast<unsigned long long>(m.local), m.occupancy);
            }
            std::string hashes;
            for (const std::string &h : m.hashes) hashes += (hashes.empty() ? "[" : ", ") + Quote(h);
            Row row = head;
            row.Text("status", "ok").Number("batch", batch).Text("asked", asked != 0u ? "given" : "max").Number("batches", m.batches)
                    .Number("attempts", double(m.attempts)).Number("seconds", m.seconds).Number("cpu_seconds", m.cpuSeconds)
                    .Number("attempts_per_s", double(m.attempts) / m.seconds).Number("ticks", ticks).Number("ticks_per_s", ticks / m.seconds)
                    .Text("ticks_from", twin || m.driven != 0u ? "engine" : perAttempt ? "twin-count" : "window")
                    .Number("ticks_per_attempt", ticks / double(m.attempts)).Number("shared_ticks", double(m.shared))
                    .Number("launches", double(m.launches)).Number("longest_launch_ms", m.longestMs).Number("resident_bytes", double(m.resident)).Number("card_free_mib", m.cardFreeMiB)
                    .Text("path", path).Number("create_ms", m.createMs).Number("baseline_ms", m.baselineMs).Number("first_batch_ms", m.firstMs)
                    .Number("kernel_ms", m.kernelMs).Number("simulation_ms", m.simulationMs).Number("mutation_ms", m.mutationMs)
                    .Number("refine_ms", m.refineMs).Number("winner_ms", m.winnerMs).Number("host_generation_ms", m.hostGenerationMs)
                    .Number("host_physics_ms", m.hostPhysicsMs).Number("host_evaluation_ms", m.hostEvaluationMs)
                    .Number("improvements", double(m.improvements)).Number("promotions", m.promotions).Number("promotion_seconds", m.setupSeconds)
                    .Number("around_walls_reruns", m.reruns).Number("first_batch_attempts", batch).Number("higher_is_better", HigherIsBetter(c)).Text("way", m.way).Raw("hashes", hashes + "]").Print();
            if (o.mostMs > 0.0 && m.longestMs > o.mostMs) std::_Exit(5);
            break;
        }
    }
}

int Describe(const std::string &packs, int count, char **paths) {
    for (int i = 0; i < count; ++i) {
        Map map;
        map.packs = packs; map.label = map.path = paths[i];
        std::string error;
        Row row;
        row.Text("replay", map.path);
        const auto t0 = Clock::now();
        if (!Load(map, &error)) { row.Text("error", error).Print(); continue; }
        const auto &r = map.scene.raceRules;
        std::uint32_t checkpoints = 0u;
        bool finishes = false;
        for (const Tick &t : map.ticks) for (const auto &e : t.events) { checkpoints += !e.finish; finishes |= e.finish; }
        std::string missing;
        for (const auto &b : r.missingBlocks) missing += b + ";";
        auto name = map.cpu->ReadMapName();
        row.Text("name", name ? name.Value() : "").Number("environment", int(r.mapEnvironment)).Number("decoration", int(r.decorationEnvironment))
                .Number("car", int(r.vehicleModel)).Number("play_mode", int(r.playMode)).Number("world", int(r.mapWorld))
                .Number("laps", r.requiredLaps).Number("duration_ms", double(map.endMs)).Number("triangles", double(map.scene.collisionTriangles.size()))
                .Number("moving", double(map.scene.blockMotions.size())).Number("other_cars", double(map.scene.otherCars.size()))
                .Number("car_changes", r.carChanges != 0u).Number("scripts", double(map.scene.recordedFrames.scriptDraws.size() + map.scene.recordedFrames.scriptStart.size()))
                .Number("clips", double(map.scene.recordedFrames.clipStartDelays.size())).Number("not_simulated", double(r.notSimulated.size()))
                .Text("missing", missing).Number("checkpoints", checkpoints).Number("finishes", finishes).Number("load_s", Seconds(t0, Clock::now())).Print();
    }
    return 0;
}

std::vector<std::string> Split(const std::string &text) {
    std::vector<std::string> parts;
    for (std::size_t at = 0u; at <= text.size();) {
        const std::size_t comma = std::min(text.find(',', at), text.size());
        if (comma > at) parts.push_back(text.substr(at, comma - at));
        at = comma + 1u;
    }
    return parts;
}
}  // namespace

int main(int argc, char **argv) {
    Options o;
    std::vector<std::string> maps;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-L") {
            for (const Kind &k : Kinds()) std::printf("%s\t%s\t%s\n", k.name.c_str(), k.window.c_str(), k.onEveryMap ? "every map" : "");
            return 0;
        }
        if (a == "-v") { o.asksCard = true; continue; }
        if (o.engine == "describe") return Describe(o.packs, argc - i, argv + i);
        if (a.size() == 2u && a[0] == '-' && i + 1 < argc) {
            const std::string v = argv[++i];
            if (a[1] == 'k') o.only = Split(v);
            else if (a[1] == 'K') o.without = Split(v);
            else if (a[1] == 'b') {
                o.batches.clear();
                for (const std::string &b : Split(v)) o.batches.push_back(b == "max" ? 0u : std::uint32_t(std::max(1, std::atoi(b.c_str()))));
            } else if (a[1] == 'n') o.measured = std::uint32_t(std::atoi(v.c_str()));
            else if (a[1] == 's') o.seconds = std::atof(v.c_str());
            else if (a[1] == 't') o.threads = std::uint32_t(std::max(1, std::atoi(v.c_str())));
            else if (a[1] == 'c') o.counted = std::uint32_t(std::atoi(v.c_str()));
            else if (a[1] == 'e') o.each = std::uint32_t(std::atoi(v.c_str()));
            else if (a[1] == 'l') o.launchMs = std::atof(v.c_str());
            else if (a[1] == 'a') o.after = v;
            else if (a[1] == 'S') o.samples = v;
            else if (a[1] == 'x') o.mostMs = std::atof(v.c_str());
            else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        } else if (o.packs.empty()) o.packs = a;
        else if (o.engine.empty()) o.engine = a;
        else maps.push_back(a);
    }
    const bool exact = o.engine == "cuda" || o.engine == "hip";
    if (maps.empty() || (!exact && !IsTwin(o.engine) && o.engine != "cpu")) {
        std::fprintf(stderr, "usage: forevervalidator-search-matrix PACKS cuda|hip|twin-gpu|twin-cpu|cpu|delegate|describe [options] LABEL=REPLAY[@BRANCH_MS]...\n");
        return 2;
    }
    const std::vector<Kind> kinds = Kinds();
    for (std::size_t index = 0u; index < maps.size(); ++index) {
        Map map;
        map.packs = o.packs;
        std::string spec = maps[index];
        const std::size_t equals = spec.find('=');
        map.label = equals == std::string::npos ? "map" + std::to_string(index) : spec.substr(0u, equals);
        if (equals != std::string::npos) spec.erase(0u, equals + 1u);
        const std::size_t at = spec.rfind('@');
        if (at != std::string::npos) { map.askedBranchMs = std::atoll(spec.c_str() + at + 1u); spec.erase(at); }
        map.path = spec;
        std::string error;
        bool ok = Load(map, &error);
        if (ok && exact) ok = Open(map, o.engine == "hip" ? SimulationBackend::Hip : SimulationBackend::Cuda, &map.device, &map.deviceStart, &error);
        if (!ok) {
            Row().Text("engine", o.engine).Text("map", map.label).Text("kind", "*").Text("status", "not supported").Text("message", error).Print();
            continue;
        }
        bool passed = o.after.empty();
        for (const Kind &kind : kinds) {
            if (!passed) { passed = kind.name == o.after; continue; }
            // (the first map runs every kind, the others the ones that say something about a map)
            if (o.only.empty() ? index != 0u && !kind.onEveryMap : !Matches(o.only, kind.name)) continue;
            if (Matches(o.without, kind.name)) continue;
            RunKind(o, map, kind);
        }
        o.after.clear();
    }
    return 0;
}
