// A car whose size a TMUnlimiter map changed differently along its axes, as
// the graphics cards' judges measure it (the same source, run on the
// processor): a shape's position and radii grow by their own axis' factor, a
// round shape stays round and grows by the largest, a negative one mirrors.
#include "twin_search_candidates.h"

#include <cmath>
#include <iostream>
#include <memory>

namespace {

using namespace forevervalidator::simulation;

struct Case {
    const char *what;
    GmVec3 size;
    int axis;        // the finish's plane is across it
    double plane;    // how far away
    double distance;
};

// The car: an ellipsoid 1 m ahead with radii 1, 0.5 and 2 m, and a ball of
// 0.5 m that is 3 m to the side.
constexpr Case Cases[] = {
        {"its usual size", {1.0f, 1.0f, 1.0f}, 2, 5.0, 2.0},
        {"half as long", {1.0f, 1.0f, 0.5f}, 2, 5.0, 3.5},
        {"twice as wide", {2.0f, 1.0f, 1.0f}, 0, 8.0, 1.0},
        {"longer: the ball grows too", {1.0f, 1.0f, 3.0f}, 0, 6.0, 1.5},
        {"mirrored sideways", {-1.0f, 1.0f, 1.0f}, 0, 4.0, 3.0},
        {"mirrored", {-1.0f, -1.0f, -1.0f}, 2, 4.0, 3.0},
};

void PutPlane(CudaSearchTriggerTables &tables, int axis, double at) {
    const double across[3][2] = {{-100.0, -100.0}, {0.0, 100.0}, {100.0, -100.0}};
    double *const trigger = tables.triggers[0].data();
    trigger[0] = -1.0;   // a finish line
    trigger[1] = 0.0;
    trigger[2] = 1.0;
    for (int k = 0; k < 3; ++k) {
        trigger[3 + k] = -100.0;
        trigger[6 + k] = 100.0;
    }
    trigger[3 + axis] = trigger[6 + axis] = at;
    for (int corner = 0; corner < 3; ++corner) {
        double *const point = tables.triangles[0].data() + corner * 3;
        point[axis] = at;
        point[(axis + 1) % 3] = across[corner][0];
        point[(axis + 2) % 3] = across[corner][1];
    }
}

// Whether a condition's program comes to `expected`.
bool ComesTo(const CudaSearchEvaluatorConfiguration &evaluator, const CudaCandidatePhysicsState &state,
             std::initializer_list<CudaSearchConditionInstruction> value, double expected) {
    std::vector<CudaSearchConditionInstruction> program(value);
    const auto put = [&](CudaSearchConditionOpcode opcode, double x = 0.0) {
        CudaSearchConditionInstruction instruction;
        instruction.opcode = opcode;
        instruction.x = x;
        program.push_back(instruction);
    };
    put(CudaSearchConditionOpcode::Constant, expected);
    put(CudaSearchConditionOpcode::Subtract);
    put(CudaSearchConditionOpcode::Absolute);
    put(CudaSearchConditionOpcode::Constant, 1.0e-5);
    put(CudaSearchConditionOpcode::Less);
    return twin_search::EvaluateSearchCondition(evaluator, program.data(), static_cast<std::uint32_t>(program.size()),
                                                state, 0u, {}, 0.0, nullptr, 0, nullptr);
}

}  // namespace

int main() {
    const auto evaluator = std::make_unique<CudaSearchEvaluatorConfiguration>();
    evaluator->kind = CudaSearchEvaluatorKind::Distance;
    evaluator->values[0] = 1.0;
    evaluator->values[6] = 3.5;
    evaluator->distanceTriggerCount = evaluator->carTriggerExpressionCount = 1u;
    evaluator->distanceTriangleCount = 1u;
    CudaSearchTriggerTables tables;
    tables.triggers.resize(1u);
    tables.triangles.resize(1u);
    tables.roughTriggers.resize(1u);
    tables.roughTriangles.resize(1u);
    tables.triggerMotions.resize(1u);
    tables.aroundWallsOffsets.resize(1u);
    tables.PointAtThem(evaluator.get());
    evaluator->distanceShapeCount = 2u;
    const double shapes[2][10] = {{0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.5, 2.0},
                                  {3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5}};
    for (int shape = 0; shape < 2; ++shape) {
        for (int k = 0; k < 10; ++k) evaluator->distanceShapes[shape][k] = shapes[shape][k];
        evaluator->distanceShapeWheels[shape] = -1;
    }
    evaluator->distanceShapeRound[1] = 1u;
    evaluator->wheelRound[1] = 1u;

    const auto state = std::make_unique<CudaCandidatePhysicsState>();
    state->body.current.rotationQuat = {};
    state->body.current.rotationQuat.w = 1.0f;
    state->body.current.rotation.basisX = {1.0f, 0.0f, 0.0f};
    state->body.current.rotation.basisY = {0.0f, 1.0f, 0.0f};
    state->body.current.rotation.basisZ = {0.0f, 0.0f, 1.0f};
    state->vehicle.wheels.count = 4u;
    for (auto &wheel : state->vehicle.wheels.values) wheel.currentPose.rotation = state->body.current.rotation;

    bool passed = true;
    const auto check = [&](bool good, const char *what, const char *of) {
        if (good) return;
        std::cerr << of << ": " << what << '\n';
        passed = false;
    };
    for (const Case &each : Cases) {
        PutPlane(tables, each.axis, each.plane);
        state->raceClips.carScale = each.size;
        bool reported = false;
        const auto sample = twin_search::EvaluateSearchState(*evaluator, *state, {}, {}, 0.0, 10.0, 0u, &reported);
        check(sample.valid && std::fabs(sample.detail0 - each.distance) < 1.0e-5, each.what, "the Distance target");
        CudaSearchConditionInstruction toFinish;
        toFinish.opcode = CudaSearchConditionOpcode::CarTriggerDistance;
        toFinish.x = -2.0;
        check(ComesTo(*evaluator, *state, {toFinish}, each.distance), each.what, "a condition's distance");
    }
    // Two wheels of 1 m, one an ellipsoid, one round, and a point 5 m aside.
    state->raceClips.carScale = {1.0f, 1.0f, 3.0f};
    for (std::uint32_t wheel = 0u; wheel < 2u; ++wheel) {
        CudaSearchConditionInstruction point;
        point.opcode = CudaSearchConditionOpcode::ConstantVector;
        point.x = 5.0;
        CudaSearchConditionInstruction toPoint;
        toPoint.opcode = CudaSearchConditionOpcode::WheelShapeDistance;
        toPoint.value = static_cast<CudaSearchConditionValue>(
                static_cast<std::uint32_t>(CudaSearchConditionValue::WheelShape0) + wheel);
        toPoint.x = toPoint.y = toPoint.z = 1.0;
        check(ComesTo(*evaluator, *state, {point, toPoint}, wheel == 0u ? 4.0 : 2.0),
              wheel == 0u ? "an ellipsoid" : "a round one", "a wheel's distance to a point");
    }
    if (passed) std::cout << "a car of an uneven size is measured as the physics has it\n";
    return passed ? 0 : 1;
}
