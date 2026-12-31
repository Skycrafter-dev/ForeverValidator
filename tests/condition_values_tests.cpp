// Every value and every operation that a search's programs have, once each, as
// the judge on the graphics card reads it, bit for bit: in a custom target, in
// a condition, and in the readings of a new best. Approximate physics against
// the same judge on the processor, attempts one by one and a batch; exact
// physics against the values in the processor's car after the same drive.
// <replays folder> [cuda|hip|twin-gpu ...] [part=1/3]
// FOREVERVALIDATOR_TEST_PACKS=<Packs folder>; without it nothing runs (77).
#include <forevervalidator/experimental/body_angular_velocity.h>
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/experimental/search_angle.h>
#include <forevervalidator/experimental/trigger_zone.h>

#include "search_replay.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;
using namespace search_replay;
using Op = PhysicsSandboxCudaConditionOpcode;
using Value = PhysicsSandboxCudaConditionValue;
using Instruction = PhysicsSandboxCudaConditionInstruction;
using Program = std::vector<Instruction>;
using Configuration = PhysicsSandboxCudaSearchConfiguration;
using Batch = PhysicsSandboxCudaSearchBatch;
using Objective = PhysicsSandboxCudaScriptedObjectiveKind;

struct Case {
    const char *name;
    const char *replay;
    std::uint32_t fromMs;
    std::uint32_t untilMs;
    bool stunts;
};

constexpr Case Cases[] = {
        {"plain", "recorded-countdown.Replay.Gbx", 0u, 4000u, false},
        {"other car", "tmunlimiter-20-other-car.Replay.Gbx", 0u, 4000u, false},
        {"stunts", "stunts-late-finish.Replay.Gbx", 0u, 6000u, true},
};

struct Engine {
    const char *name;
    SimulationBackend backend;
    bool twin;
};
constexpr Engine Engines[] = {
        {"cuda", SimulationBackend::Cuda, false},
        {"hip", SimulationBackend::Hip, false},
        {"twin-gpu", SimulationBackend::OptimizedCpu, true},
};

struct Line {
    std::string name;
    Program program;
};

Instruction I(Op op, Value value = Value::Position, double x = 0.0, double y = 0.0, double z = 0.0) {
    return {op, value, x, y, z};
}
Instruction Number(double value) { return I(Op::Constant, Value::Position, value); }
Instruction Scalar(Value value, double part = 0.0) { return I(Op::Scalar, value, part); }

struct Named {
    Value value;
    const char *name;
};
constexpr Named Vectors[] = {
        {Value::Position, "position"}, {Value::PreviousPosition, "previous position"},
        {Value::Velocity, "velocity"}, {Value::PreviousVelocity, "previous velocity"},
        {Value::LocalVelocity, "local velocity"}, {Value::PreviousLocalVelocity, "previous local velocity"},
        {Value::AngularVelocity, "angular velocity"}, {Value::PreviousAngularVelocity, "previous angular velocity"},
        {Value::BodyAngularVelocity, "body angular velocity"},
        {Value::PreviousBodyAngularVelocity, "previous body angular velocity"},
};
// (those of the body have their Previous values, and the search's clock has
// none; the present time is another one in each search)
constexpr Named BodyScalars[] = {
        {Value::Yaw, "yaw"}, {Value::Pitch, "pitch"}, {Value::Roll, "roll"},
        {Value::PreviousYaw, "previous yaw"}, {Value::PreviousPitch, "previous pitch"},
        {Value::PreviousRoll, "previous roll"}, {Value::Speed, "speed"},
        {Value::PreviousSpeed, "previous speed"}, {Value::LocalSpeed, "local speed"},
        {Value::PreviousLocalSpeed, "previous local speed"}, {Value::Iterations, "iterations"},
        {Value::LastImprovementTime, "last improvement time"}, {Value::LastRestartTime, "last restart time"},
        {Value::RaceTime, "race time"},
        {Value::MapCheckpoints, "map checkpoints"}, {Value::MapLaps, "map laps"},
};
constexpr Named CarScalars[] = {
        {Value::FreeWheeling, "free wheeling"}, {Value::LateralContact, "lateral contact"},
        {Value::Sliding, "sliding"}, {Value::Gear, "gear"}, {Value::Rpm, "rpm"},
        {Value::TurningRate, "turning rate"}, {Value::TurboType, "turbo type"},
        {Value::TurboBoostFactor, "turbo boost"},
        {Value::WheelGroundContact0, "contact 0"}, {Value::WheelGroundContact1, "contact 1"},
        {Value::WheelGroundContact2, "contact 2"}, {Value::WheelGroundContact3, "contact 3"},
        {Value::WheelSliding0, "wheel sliding 0"}, {Value::WheelSliding1, "wheel sliding 1"},
        {Value::WheelSliding2, "wheel sliding 2"}, {Value::WheelSliding3, "wheel sliding 3"},
        {Value::WheelSurface0, "surface 0"}, {Value::WheelSurface1, "surface 1"},
        {Value::WheelSurface2, "surface 2"}, {Value::WheelSurface3, "surface 3"},
        {Value::CheckpointCount, "checkpoints"}, {Value::CompletedLaps, "laps"},
        {Value::InputSteer, "steering"}, {Value::InputAccelerate, "accelerate"},
        {Value::InputBrake, "brake"}, {Value::Burnout, "burnout"},
        {Value::BurnoutPhase, "burnout phase"},
};
constexpr Value Fields[] = {   // (all that scoringReadFields takes)
        Value::Position, Value::Velocity, Value::LocalVelocity, Value::AngularVelocity,
        Value::BodyAngularVelocity, Value::Yaw, Value::Pitch, Value::Roll, Value::Speed,
        Value::LocalSpeed, Value::FreeWheeling, Value::LateralContact, Value::Sliding, Value::Gear,
        Value::Rpm, Value::TurningRate, Value::TurboType, Value::TurboBoostFactor,
        Value::CheckpointCount, Value::CompletedLaps, Value::Burnout, Value::BurnoutPhase,
        Value::WheelGroundContact0, Value::WheelGroundContact1, Value::WheelGroundContact2,
        Value::WheelGroundContact3, Value::WheelSliding0, Value::WheelSliding1, Value::WheelSliding2,
        Value::WheelSliding3, Value::WheelSurface0, Value::WheelSurface1, Value::WheelSurface2,
        Value::WheelSurface3,
};

std::vector<Line> ValueLines() {
    std::vector<Line> lines;
    for (const Named &one : Vectors) {
        for (int part = 1; part <= 3; ++part)
            lines.push_back({std::string(one.name) + "." + "xyz"[part - 1], {Scalar(one.value, part)}});
        lines.push_back({std::string("distance to ") + one.name,
                         {I(Op::Vector, one.value), I(Op::ConstantVector, Value::Position, 1.0, 2.0, 3.0), I(Op::Distance)}});
    }
    for (const Named &one : BodyScalars) lines.push_back({one.name, {Scalar(one.value)}});
    for (const Named &one : CarScalars) lines.push_back({one.name, {Scalar(one.value)}});
    return lines;
}

// (a program's operations also where they come right after a value that is a
// number, and after one another)
std::vector<Line> OperationLines(const PhysicsSandboxStateView &car, bool stunts) {
    std::vector<Line> lines;
    for (const Named &one : CarScalars)
        lines.push_back({std::string("previous ") + one.name, {I(Op::Previous, one.value)}});
    const auto two = [&](const char *name, Op op) {
        lines.push_back({name, {Scalar(Value::Speed), Scalar(Value::Rpm), Number(0.001), I(Op::Multiply), I(op)}});
    };
    two("add", Op::Add);
    two("subtract", Op::Subtract);
    two("multiply", Op::Multiply);
    two("divide", Op::Divide);
    two("greater", Op::Greater);
    two("less", Op::Less);
    two("greater or equal", Op::GreaterOrEqual);
    two("less or equal", Op::LessOrEqual);
    two("equal", Op::Equal);
    two("not equal", Op::NotEqual);
    two("minimum", Op::Minimum);
    two("maximum", Op::Maximum);
    lines.push_back({"and", {Scalar(Value::Gear), Scalar(Value::WheelGroundContact0), I(Op::LogicalAnd)}});
    lines.push_back({"or", {Scalar(Value::Sliding), Scalar(Value::InputBrake), I(Op::LogicalOr)}});
    lines.push_back({"divide by zero", {Scalar(Value::Speed), Number(0.0), I(Op::Divide)}});
    lines.push_back({"km/h", {Scalar(Value::Speed), I(Op::KilometersPerHour)}});
    lines.push_back({"degrees", {Scalar(Value::Yaw), I(Op::Degrees)}});
    lines.push_back({"absolute", {Scalar(Value::Velocity, 1.0), I(Op::Absolute)}});
    lines.push_back({"square root", {Scalar(Value::Speed), I(Op::SquareRoot)}});
    lines.push_back({"round", {Scalar(Value::Rpm), I(Op::Round)}});
    lines.push_back({"constant", {Number(7.0)}});
    const auto &p = car.car.position;
    const Instruction near = I(Op::ConstantVector, Value::Position, p.x + 2.0, p.y + 1.0, p.z + 3.0);
    for (int wheel = 0; wheel < 4; ++wheel) {
        const auto shape = static_cast<Value>(static_cast<std::uint32_t>(Value::WheelShape0) + wheel);
        lines.push_back({"distance to wheel " + std::to_string(wheel), {near, I(Op::WheelShapeDistance, shape)}});
    }
    const auto latest = [](Op op, double x, double y, Program body) {
        body.insert(body.begin(), I(op, Value::Position, x, y, static_cast<double>(body.size())));
        return body;
    };
    lines.push_back({"ticks at least", latest(Op::TicksAtLeast, 2.0, 5.0, {Scalar(Value::Speed), Number(3.0), I(Op::Greater)})});
    lines.push_back({"tick ago", latest(Op::TickAgo, 4.0, 5.0, {Scalar(Value::Gear)})});
    lines.push_back({"sum of ticks", latest(Op::SumTicks, 9.0, 9.0, {Scalar(Value::Speed)})});
    lines.push_back({"most of ticks", latest(Op::MaxTicks, 32.0, 32.0, {Scalar(Value::Rpm)})});
    lines.push_back({"first tick", latest(Op::FirstTick, 1.0, 1.0, {Scalar(Value::Speed), Number(3.0), I(Op::Greater)})});
    const auto box = [&](Op op) {
        return Program{I(op, Value::Position, trigger_zone::kBox, 0.0, 2.0),
                       I(Op::ConstantVector, Value::Position, p.x - 3.0, p.y - 3.0, p.z - 3.0),
                       I(Op::ConstantVector, Value::Position, p.x + 3.0, p.y + 3.0, p.z + 3.0)};
    };
    lines.push_back({"entry time", box(Op::TriggerEntryTime)});
    lines.push_back({"entry speed", box(Op::TriggerEntrySpeed)});
    Program distance = box(Op::TriggerDistance);
    distance.insert(distance.begin(), I(Op::Vector, Value::Position));
    lines.push_back({"distance to a box", distance});
    lines.push_back({"distance to the finish", {I(Op::CarTriggerDistance, Value::Position, -2.0)}});
    if (stunts) lines.push_back({"stunt points", {I(Op::StuntPoints)}});
    return lines;
}

// The same on the processor, from the car after the tick and before it: what
// the values are, and what the operations make of them. (Not here: those that
// look at more than that, which the judge answers.)
struct Read {
    double x = 0.0, y = 0.0, z = 0.0;
    bool vector = false;
};
using View = PhysicsSandboxStateView;

Read OfVector(const Vector3 &v) { return {v.x, v.y, v.z, true}; }
double Length(const Vector3 &v) {
    return std::sqrt(static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y + static_cast<double>(v.z) * v.z);
}
Vector3 OnBody(const View &at) {
    const auto dot = [&](const Vector3 &axis) {
        const Vector3 &v = at.car.linearSpeed;
        return v.x * axis.x + v.y * axis.y + v.z * axis.z;
    };
    return {dot(at.body.basisX), dot(at.body.basisY), dot(at.body.basisZ)};
}
double Angle(const View &at, int which) {
    const double x = at.car.rotationX, y = at.car.rotationY, z = at.car.rotationZ, w = at.car.rotationW;
    if (which == 0) return SearchAtan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (x * x + y * y));
    if (which == 2) return SearchAtan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (x * x + z * z));
    const double sine = 2.0 * (w * x - y * z);
    return std::fabs(sine) >= 1.0 ? std::copysign(1.57079632679489661923, sine) : SearchAsin(sine);
}

std::optional<Read> ReadValue(Value value, const View &now, const View &before, std::uint64_t attempt) {
    const auto spin = [](const View &at) {
        const auto rate = ProjectBodyAngularVelocity(at.body, at.car.angularSpeed);
        return Read{rate.pitch, rate.yaw, rate.roll, true};
    };
    const auto raw = static_cast<std::uint32_t>(value);
    const auto wheel = [&](Value first) { return raw - static_cast<std::uint32_t>(first); };
    if (wheel(Value::WheelGroundContact0) < 4u) return Read{now.car.wheelContact[wheel(Value::WheelGroundContact0)] ? 1.0 : 0.0};
    if (wheel(Value::WheelSliding0) < 4u) return Read{now.car.wheelSliding[wheel(Value::WheelSliding0)] ? 1.0 : 0.0};
    if (wheel(Value::WheelSurface0) < 4u) return Read{static_cast<double>(now.car.wheelSurface[wheel(Value::WheelSurface0)])};
    switch (value) {
    case Value::Position: return OfVector(now.car.position);
    case Value::PreviousPosition: return OfVector(before.car.position);
    case Value::Velocity: return OfVector(now.car.linearSpeed);
    case Value::PreviousVelocity: return OfVector(before.car.linearSpeed);
    case Value::LocalVelocity: return OfVector(OnBody(now));
    case Value::PreviousLocalVelocity: return OfVector(OnBody(before));
    case Value::AngularVelocity: return OfVector(now.car.angularSpeed);
    case Value::PreviousAngularVelocity: return OfVector(before.car.angularSpeed);
    case Value::BodyAngularVelocity: return spin(now);
    case Value::PreviousBodyAngularVelocity: return spin(before);
    case Value::Yaw: return Read{Angle(now, 0)};
    case Value::Pitch: return Read{Angle(now, 1)};
    case Value::Roll: return Read{Angle(now, 2)};
    case Value::PreviousYaw: return Read{Angle(before, 0)};
    case Value::PreviousPitch: return Read{Angle(before, 1)};
    case Value::PreviousRoll: return Read{Angle(before, 2)};
    case Value::Speed: return Read{Length(now.car.linearSpeed)};
    case Value::PreviousSpeed: return Read{Length(before.car.linearSpeed)};
    case Value::LocalSpeed: return Read{Length(OnBody(now))};
    case Value::PreviousLocalSpeed: return Read{Length(OnBody(before))};
    case Value::FreeWheeling: return Read{now.car.freeWheeling ? 1.0 : 0.0};
    case Value::LateralContact: return Read{now.car.lateralContact ? 1.0 : 0.0};
    case Value::Sliding: return Read{now.car.sliding ? 1.0 : 0.0};
    case Value::Gear: return Read{static_cast<double>(now.car.gear)};
    case Value::Rpm: return Read{now.car.rpm};
    case Value::TurningRate: return Read{now.car.turningRate};
    case Value::TurboType: return Read{static_cast<double>(now.car.turboType)};
    case Value::TurboBoostFactor: return Read{now.car.turboBoostFactor};
    case Value::Iterations: return Read{static_cast<double>(attempt + 1u)};
    case Value::LastImprovementTime: case Value::LastRestartTime: return Read{0.0};
    case Value::CheckpointCount: return Read{static_cast<double>(now.checkpointsCollected)};
    case Value::CompletedLaps: return Read{static_cast<double>(now.completedLaps)};
    case Value::InputSteer: return Read{static_cast<double>(now.steering) * 65536.0};
    case Value::InputAccelerate: return Read{now.accelerate};
    case Value::InputBrake: return Read{now.brake};
    case Value::RaceTime: return Read{static_cast<double>(now.timeMs) / 1000.0};
    case Value::MapCheckpoints: return Read{static_cast<double>(now.checkpointsTotal)};
    case Value::MapLaps: return Read{static_cast<double>(now.totalLaps)};
    case Value::Burnout: return Read{now.car.burnoutPhase != 0u ? 1.0 : 0.0};
    case Value::BurnoutPhase: return Read{static_cast<double>(now.car.burnoutPhase)};
    default: return std::nullopt;
    }
}

std::optional<double> Evaluate(const Program &program, const View &now, const View &before, std::uint64_t attempt) {
    std::vector<Read> stack;
    for (const Instruction &one : program) {
        const auto top = [&]() -> Read & { return stack.back(); };
        switch (one.opcode) {
        case Op::Constant: stack.push_back({one.x}); continue;
        case Op::ConstantVector: stack.push_back({one.x, one.y, one.z, true}); continue;
        case Op::StuntPoints: stack.push_back({static_cast<double>(now.stuntsScore.value_or(0u))}); continue;
        case Op::Scalar: case Op::Vector: case Op::Previous: {
            auto read = one.opcode == Op::Previous ? ReadValue(one.value, before, before, attempt)
                                                   : ReadValue(one.value, now, before, attempt);
            if (!read) return std::nullopt;
            if (one.opcode == Op::Scalar && read->vector) *read = {one.x == 1.0 ? read->x : one.x == 2.0 ? read->y : read->z};
            stack.push_back(*read);
            continue;
        }
        case Op::KilometersPerHour: top().x *= 3.6; continue;
        case Op::Degrees: top().x *= 57.2957795130823208768; continue;
        case Op::Absolute: top().x = std::fabs(top().x); continue;
        case Op::SquareRoot: top().x = std::sqrt(top().x); continue;
        case Op::Round: top().x = std::round(top().x); continue;
        default: break;
        }
        if (one.opcode >= Op::WheelShapeDistance || stack.size() < 2u) return std::nullopt;
        const Read right = top();
        stack.pop_back();
        Read &left = top();
        const double a = left.x, b = right.x;
        switch (one.opcode) {
        case Op::Distance:
            left = {std::sqrt((a - b) * (a - b) + (left.y - right.y) * (left.y - right.y) + (left.z - right.z) * (left.z - right.z))};
            break;
        case Op::Add: left.x = a + b; break;
        case Op::Subtract: left.x = a - b; break;
        case Op::Multiply: left.x = a * b; break;
        case Op::Divide: left.x = b == 0.0 ? 0.0 : a / b; break;
        case Op::Greater: left.x = a > b; break;
        case Op::Less: left.x = a < b; break;
        case Op::GreaterOrEqual: left.x = a >= b; break;
        case Op::LessOrEqual: left.x = a <= b; break;
        case Op::Equal: left.x = a == b; break;
        case Op::NotEqual: left.x = a != b; break;
        case Op::LogicalAnd: left.x = a != 0.0 && b != 0.0; break;
        case Op::LogicalOr: left.x = a != 0.0 || b != 0.0; break;
        case Op::Minimum: left.x = b < a ? b : a; break;
        case Op::Maximum: left.x = b > a ? b : a; break;
        default: return std::nullopt;
        }
    }
    return stack.size() == 1u ? std::optional<double>(stack[0].x) : std::nullopt;
}

bool Same(double left, double right) { return std::memcmp(&left, &right, sizeof left) == 0; }

class Run {
public:
    Run(const std::string &packs, const std::string &bytes, const Case &one, const Engine &engine)
        : one_(one), engine_(engine), card_(Open(packs, bytes, engine.backend)),
          processor_(Open(packs, bytes, SimulationBackend::OptimizedCpu)) {
        auto drive = Open(packs, bytes, SimulationBackend::OptimizedCpu);
        static_cast<void>(Require(drive.AdvanceTicks((one.untilMs - 300u) / 10u)));
        late_ = Require(drive.ReadState());
        start_ = Require(processor_.CaptureState());
    }

    bool All() {
        const std::vector<Line> values = ValueLines(), operations = OperationLines(late_, one_.stunts);
        if (engine_.twin) {
            for (const std::size_t together : kTogether) {
                Lines(values, together);
                Lines(operations, together);
            }
        } else {
            for (const std::uint64_t id : {1u, 2u, 7u}) {
                for (const std::size_t together : kTogether) {
                    OnOneTick(values, id, together);
                    OnOneTick(operations, id, together);
                }
            }
        }
        Rules(values);
        Rules(operations);
        Readings();
        std::cout << (failed_ == 0u ? "ok     " : "FAILED ") << engine_.name << ", " << one_.name << ": "
                  << values.size() << " values and " << operations.size() << " operations, " << compared_
                  << " results compared, " << failed_ << " differ" << std::endl;
        return failed_ == 0u && compared_ != 0u;
    }

private:
    PhysicsSandbox Open(const std::string &packs, const std::string &bytes, SimulationBackend backend) const {
        auto box = Load(packs, bytes, one_.replay, one_.untilMs, backend, PhysicsSandboxTimelineMode::Canonical);
        static_cast<void>(Require(box.ReplaceInputs(Inputs(packs, bytes, one_.replay, one_.untilMs, box))));
        return box;
    }

    Configuration Plain(bool card) const {
        Configuration c;
        c.launchMilliseconds = 25.0;
        c.earliestMutationTimeMs = one_.fromMs + 10;
        c.evaluationStartTimeMs = one_.untilMs - 500;
        c.evaluationEndTimeMs = one_.untilMs - 10;
        PhysicsSandboxCudaInputInsertionModifier insertion;
        insertion.window.minimumTimeMs = one_.untilMs - 2500;
        insertion.window.maximumTimeMs = one_.untilMs - 600;
        insertion.window.seed = 77u;
        insertion.steering = {true, 0u, 3u, 600};
        insertion.brake = {true, 0u, 1u, 300};
        c.modifiers.push_back(insertion);
        c.evaluator = PhysicsSandboxCudaVelocityEvaluator{};
        if (engine_.twin) {
            PhysicsSandboxTwinSearchOptions twin;
            twin.threads = 2u;
            twin.gpu = card;
            c.twin = twin;
        }
        return c;
    }

    // Attempt id against the worst there is; id 0: a batch against the base.
    Batch Attempt(bool card, Configuration c, std::uint64_t id) {
        const std::uint32_t size = id == 0u ? 64u : 1u;
        c.maximumBatchSize = size;
        if (id != 0u) {
            PhysicsSandboxCudaSearchIncumbent worst;
            worst.score = -1e300;
            if (const auto *target = std::get_if<PhysicsSandboxCudaScriptedEvaluator>(&c.evaluator)) {
                worst.objectiveScores.assign(target->objectives.size(), -1e300);
                worst.metricValues = worst.objectiveScores;
            }
            c.incumbent = worst;
        }
        auto session = Require(CreatePhysicsSandboxCudaSearchSession(card ? card_ : processor_, c));
        if (id == 0u) static_cast<void>(Require(session.EvaluateBaseline()));
        auto ran = session.RunBatch(id == 0u ? 1u : id, size);
        // (what is said of an attempt that did not beat a best without a car)
        if (!ran && ran.Error().diagnostic.find("winning state") != std::string::npos) return {};
        return Require(std::move(ran));
    }

    void Bad(const std::string &what) {
        if (++failed_ <= 20u) std::cout << "  " << engine_.name << ", " << one_.name << ": " << what << std::endl;
    }

    // So many lines to a target: as many as an attempt's sample holds, and more.
    static constexpr std::size_t kTogether[] = {16u, 29u};
    void Lines(const std::vector<Line> &lines, std::size_t together) {
        for (std::size_t first = 0u; first < lines.size(); first += together) {
            PhysicsSandboxCudaScriptedEvaluator target;
            for (std::size_t i = first; i < std::min(first + together, lines.size()); ++i)
                target.objectives.push_back({static_cast<Objective>(i % 3u), 1.5, lines[i].program});
            for (std::uint64_t id = 0u; id <= 3u; ++id) {
                auto card = Plain(true), processor = Plain(false);
                card.evaluator = processor.evaluator = target;
                const Batch got = Attempt(true, card, id), want = Attempt(false, processor, id);
                const std::string where = "attempt " + std::to_string(id) + ", lines from " + lines[first].name;
                if (!want.bestValid || got.bestValid != want.bestValid ||
                    got.bestObjectiveScores.size() != want.bestObjectiveScores.size() ||
                    want.bestObjectiveScores.size() != target.objectives.size()) {
                    Bad(where + (want.bestValid ? ": a result on one of them only" : ": the processor has no result"));
                    continue;
                }
                if (got.bestCandidateId != want.bestCandidateId || got.mutationImprovementCount != want.mutationImprovementCount ||
                    !Same(got.bestTimeMs, want.bestTimeMs)) Bad(where + ": another best attempt");
                for (std::size_t i = 0u; i < target.objectives.size(); ++i) {
                    ++compared_;
                    if (!Same(got.bestMetricValues[i], want.bestMetricValues[i]) ||
                        !Same(got.bestObjectiveScores[i], want.bestObjectiveScores[i]))
                        Bad("attempt " + std::to_string(id) + ", " + lines[first + i].name + ": " +
                            std::to_string(got.bestMetricValues[i]) + ", the processor " +
                            std::to_string(want.bestMetricValues[i]));
                }
            }
        }
    }

    // Exact physics: each line's value on one tick, and the processor's car
    // there after the attempt's own inputs. (A target's reads of the latest
    // ticks begin with its window: they have no value on its first tick.
    // ForeverTAS's coverage test compares those.)
    void OnOneTick(const std::vector<Line> &all, std::uint64_t id, std::size_t together) {
        std::vector<Line> lines;
        for (const Line &line : all) {
            const Op first = line.program.front().opcode;
            if (first < Op::TicksAtLeast || first > Op::FirstTick) lines.push_back(line);
        }
        const std::uint32_t at = one_.untilMs - 100u;
        std::optional<std::array<View, 2>> car;
        for (std::size_t first = 0u; first < lines.size(); first += together) {
            auto card = Plain(true);
            card.evaluationStartTimeMs = card.evaluationEndTimeMs = at;
            PhysicsSandboxCudaScriptedEvaluator target;
            for (std::size_t i = first; i < std::min(first + together, lines.size()); ++i)
                target.objectives.push_back({static_cast<Objective>(i % 3u), 1.5, lines[i].program});
            card.evaluator = target;
            const Batch got = Attempt(true, card, id);
            const std::string attempt = "attempt " + std::to_string(id) + ", ";
            if (!got.bestValid || got.bestMetricValues.size() != target.objectives.size()) {
                Bad(attempt + "lines from " + lines[first].name + ": no result");
                continue;
            }
            if (!car) {
                auto &box = processor_;
                static_cast<void>(Require(box.RestoreState(*start_)));
                static_cast<void>(Require(box.ReplaceInputs(got.bestInputs)));
                static_cast<void>(Require(box.AdvanceTicks((at - 10u) / 10u)));
                const View before = Require(box.ReadState());
                car = {before, Require(box.AdvanceTicks(1u))};
            }
            for (std::size_t i = 0u; i < target.objectives.size(); ++i) {
                const auto want = Evaluate(lines[first + i].program, (*car)[1], (*car)[0], id);
                if (!want) continue;
                ++compared_;
                if (!Same(got.bestMetricValues[i], *want))
                    Bad(attempt + lines[first + i].name + ": " + std::to_string(got.bestMetricValues[i]) +
                        ", the processor " + std::to_string(*want));
            }
        }
    }

    // As conditions that every tick with a value meets, sixteen windows to a
    // search: a value read as something else ends the attempt.
    void Rules(const std::vector<Line> &lines) {
        std::vector<Line> usable;
        for (const Line &line : lines)
            if (line.program.front().opcode != Op::FirstTick && line.name != "entry time" && line.name != "entry speed" &&
                line.name != "distance to a box") usable.push_back(line);
        for (std::size_t first = 0u; first < usable.size(); first += 16u) {
            PhysicsSandboxCudaConditionProgram condition;
            for (std::size_t i = first; i < std::min(first + 16u, usable.size()); ++i) {
                Program program = usable[i].program;
                program.push_back(Number(-1e9));
                program.push_back(I(Op::Greater));
                condition.windows.push_back({false, static_cast<std::int64_t>(one_.untilMs) - 1000,
                                             static_cast<std::int64_t>(one_.untilMs) - 20, program});
            }
            for (std::uint64_t id = 0u; id <= 1u; ++id) {
                auto card = Plain(true), processor = Plain(false);
                card.condition = processor.condition = condition;
                // (exact physics: the search without the conditions)
                if (!engine_.twin) processor = Plain(true);
                const Batch got = Attempt(true, card, id), want = Attempt(!engine_.twin, processor, id);
                ++compared_;
                if (!want.bestValid || got.bestValid != want.bestValid || !Same(got.bestScore, want.bestScore) ||
                    !Same(got.bestTimeMs, want.bestTimeMs) || got.bestCandidateId != want.bestCandidateId ||
                    got.mutationImprovementCount != want.mutationImprovementCount)
                    Bad("attempt " + std::to_string(id) + ", conditions from " + usable[first].name + ": " +
                        (got.bestValid ? std::to_string(got.bestScore) : std::string("no result")) + ", expected " +
                        (want.bestValid ? std::to_string(want.bestScore) : std::string("no result")));
            }
        }
    }

    // What a new best's readings say, against a target of the same values
    // judged on that one tick.
    void Readings() {
        auto card = Plain(true);
        card.evaluationStartTimeMs = card.evaluationEndTimeMs = one_.untilMs - 100;
        auto processor = Plain(!engine_.twin);
        processor.evaluationStartTimeMs = processor.evaluationEndTimeMs = card.evaluationStartTimeMs;
        card.scoringReadFields.assign(std::begin(Fields), std::end(Fields));
        card.condition.emplace().instructions = {Number(1.0)};
        card.orderedAdmission = true;
        const Batch got = Attempt(true, card, 1u);
        if (!got.bestValid || got.bestScoringReadings.size() != std::size(Fields)) return Bad("no readings of the new best");
        std::vector<Line> lines;
        for (std::size_t i = 0u; i < std::size(Fields); ++i) {
            const bool vector = i < 5u;
            const auto &reading = got.bestScoringReadings[i];
            ++compared_;
            if (reading.source != Fields[i] || reading.vector != vector) {
                Bad("reading " + std::to_string(i) + (reading.vector ? " is a vector" : " is no vector"));
                continue;
            }
            const double read[3] = {reading.x, reading.y, reading.z};
            for (int part = 0; part < (vector ? 3 : 1); ++part) {
                PhysicsSandboxCudaScriptedEvaluator target;
                target.objectives.push_back({Objective::Max, 0.0, {Scalar(Fields[i], vector ? part + 1.0 : 0.0)}});
                processor.evaluator = target;
                // (exact physics: against the target's lines, which are compared above)
                const Batch want = Attempt(!engine_.twin, processor, 1u);
                ++compared_;
                if (!want.bestValid || !Same(want.bestMetricValues.at(0), read[part]))
                    Bad("reading " + std::to_string(i) + ": " + std::to_string(read[part]) + ", the processor " +
                        (want.bestValid ? std::to_string(want.bestMetricValues.at(0)) : std::string("no result")));
            }
        }
    }

    Case one_;
    Engine engine_;
    PhysicsSandbox card_, processor_;
    PhysicsSandboxStateView late_;
    std::optional<PhysicsSandboxState> start_;
    std::size_t compared_ = 0u, failed_ = 0u;
};

}  // namespace

int main(int argc, char **argv) {
    const char *const packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (argc < 2 || packs == nullptr || *packs == '\0') {
        std::cout << "set FOREVERVALIDATOR_TEST_PACKS to the game's Packs folder\n";
        return 77;
    }
    std::vector<const Engine *> engines;
    std::size_t part = 1u, parts = 1u;
    for (int index = 2; index < argc; ++index) {
        const std::string text = argv[index];
        if (text.rfind("part=", 0u) == 0u) {
            const std::size_t slash = text.find('/');
            part = std::stoul(text.substr(5u));
            parts = slash == std::string::npos ? 1u : std::stoul(text.substr(slash + 1u));
        }
        for (const Engine &engine : Engines) if (text == engine.name) engines.push_back(&engine);
    }
    if (engines.empty()) for (const Engine &engine : Engines) engines.push_back(&engine);
    bool okay = true, any = false;
    std::cout << std::unitbuf;
    for (const Engine *const engine : engines) {
        for (std::size_t index = 0u; index < std::size(Cases); ++index) {
            if (index % parts != (part - 1u) % parts) continue;
            const std::string bytes = ReadFile(std::string(argv[1]) + "/" + Cases[index].replay);
            if (bytes.empty()) {
                std::cerr << "no " << Cases[index].replay << '\n';
                return 1;
            }
            try {
                okay &= Run(packs, bytes, Cases[index], *engine).All();
                any = true;
            } catch (const std::exception &error) {
                const std::string what = error.what();
                const bool missing = what.find("not compiled") != std::string::npos ||
                        what.find("without") != std::string::npos || what.find("could not start") != std::string::npos || what.find("unavailable") != std::string::npos;
                std::cout << (missing ? "not in this build: " : "FAILED ") << engine->name << ", "
                          << Cases[index].name << ": " << what << std::endl;
                if (!missing) okay = false;
            }
        }
    }
    if (okay && !any) return 77;
    return okay ? 0 : 1;
}
