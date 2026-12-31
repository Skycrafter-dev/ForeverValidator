#include "simulation/backends/cuda/cuda_state_layout.h"
#include "simulation/backends/cuda/cuda_stunt_certification.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

GmIso4 Location(float rotationX,
                float rotationY,
                float rotationZ,
                float x,
                float y,
                float z) {
    GmMat3 rotation;
    rotation.SetIdentity();
    rotation.RotateX(rotationX);
    rotation.RotateY(rotationY);
    rotation.RotateZ(rotationZ);
    return {rotation, {x, y, z}};
}

ReplayStuntSimulationState State(
        std::uint32_t tick,
        const GmIso4 &location,
        bool wheelContact,
        bool bodyContact = false) {
    ReplayStuntSimulationState result;
    result.tickTimeMs = tick;
    result.inputQueryTimeOffsetMs = 100u;
    result.vehicleLocation = location;
    result.forwardSpeed = 20.0f;
    result.sideSpeed = 0.0f;
    result.hasWheelContact = wheelContact;
    result.hasBodyContact = bodyContact;
    return result;
}

void AddUpdate(
        CTrackManiaRace &cpu,
        std::vector<forevervalidator::simulation::CudaStuntCommand> &commands,
        ReplayStuntSimulationState state) {
    cpu.SetReplayStuntSimulationState(state);
    cpu.UpdateStunts();
    forevervalidator::simulation::CudaStuntCommand command;
    command.state = state;
    commands.push_back(command);
}

}  // namespace

int main() {
    using namespace forevervalidator::simulation;

    CTrackManiaRace cpu;
    cpu.ConfigureReplayStuntsSimulation(true, 100000u);
    CudaRaceState initial;
    if (EncodeCudaRaceState(cpu.CaptureRuntimeClone(), &initial) !=
        CudaStateConversionResult::Success) {
        std::cerr << "could not encode initial stunt state\n";
        return 1;
    }

    std::vector<CudaStuntCommand> commands;
    ReplayStuntSimulationState start =
            State(0u, Location(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f), true);
    start.raceStart = true;
    AddUpdate(cpu, commands, start);

    AddUpdate(
            cpu, commands,
            State(100u, Location(0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f),
                  false));
    for (std::uint32_t tick = 200u; tick <= 600u; tick += 100u) {
        const float angle =
                static_cast<float>(tick / 100u - 1u) * 0.7f;
        AddUpdate(
                cpu, commands,
                State(tick,
                      Location(angle, 0.0f, 0.0f,
                               0.1f * static_cast<float>(tick / 100u),
                               1.0f, 0.0f),
                      false));
    }
    AddUpdate(
            cpu, commands,
            State(700u, Location(3.5f, 0.0f, 0.0f, 0.7f, 0.0f, 0.0f),
                  true));

    AddUpdate(
            cpu, commands,
            State(800u, Location(3.5f, 0.0f, 0.0f, 0.8f, 0.0f, 0.0f),
                  true));
    AddUpdate(
            cpu, commands,
            State(900u, Location(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f),
                  false));
    for (std::uint32_t tick = 1000u; tick <= 1400u; tick += 100u) {
        ReplayStuntSimulationState airborne =
                State(tick,
                      Location(0.0f,
                               0.65f *
                                       static_cast<float>(
                                               tick / 100u - 9u),
                               0.35f *
                                       static_cast<float>(
                                               tick / 100u - 9u),
                               1.0f, 1.0f, 0.2f),
                      false);
        airborne.inputLastChangeTimeMs[0] = 1300u;
        AddUpdate(cpu, commands, airborne);
    }
    ReplayStuntSimulationState badLanding =
            State(1500u,
                  Location(0.0f, 3.25f, 1.75f, 1.2f, 0.0f, 0.2f),
                  false, true);
    badLanding.bodyContactHorizontalAngle = 0.75f;
    badLanding.bodyContactVerticalAngle = 0.6f;
    AddUpdate(cpu, commands, badLanding);

    for (std::uint32_t tick = 1600u; tick < 5200u; tick += 100u) {
        AddUpdate(
                cpu, commands,
                State(tick,
                      Location(0.0f, 0.0f, 0.0f,
                               static_cast<float>(tick) * 0.001f,
                               0.0f, 0.0f),
                      true));
    }

    cpu.ApplyReplayStuntRespawnPenalty(5200u);
    CudaStuntCommand respawn;
    respawn.kind = CudaStuntCommandKind::RespawnPenalty;
    commands.push_back(respawn);

    cpu.ApplyReplayStuntTimePenalty(1200u);
    CudaStuntCommand timePenalty;
    timePenalty.kind = CudaStuntCommandKind::TimePenalty;
    timePenalty.overtimeMs = 1200u;
    commands.push_back(timePenalty);

    ReplayStuntSimulationState finish =
            State(100200u,
                  Location(0.0f, 0.0f, 0.0f, 5.2f, 0.0f, 0.0f),
                  true);
    finish.finishRace = true;
    AddUpdate(cpu, commands, finish);

    const CudaStuntExecution gpu =
            ExecuteCudaStuntCommandsForCertification(initial, commands);
    if (!gpu.success) {
        std::cerr << gpu.diagnostic
                  << " command=" << gpu.failureCommand
                  << " detail=" << gpu.failureDetail << '\n';
        return 1;
    }

    CudaRaceState expected;
    if (EncodeCudaRaceState(cpu.CaptureRuntimeClone(), &expected) !=
        CudaStateConversionResult::Success) {
        std::cerr << "could not encode expected stunt state\n";
        return 1;
    }
    const auto *cpuBytes =
            reinterpret_cast<const std::uint8_t *>(&expected);
    const auto *gpuBytes =
            reinterpret_cast<const std::uint8_t *>(&gpu.finalState);
    std::size_t mismatch = 0u;
    while (mismatch < sizeof(CudaRaceState) &&
           cpuBytes[mismatch] == gpuBytes[mismatch]) {
        ++mismatch;
    }
    if (mismatch != sizeof(CudaRaceState)) {
        std::cerr << "stunt state mismatch at byte " << mismatch
                  << " expected=" << static_cast<unsigned>(cpuBytes[mismatch])
                  << " actual=" << static_cast<unsigned>(gpuBytes[mismatch])
                  << " scores=" << expected.stunts.stuntsScore << "/"
                  << gpu.finalState.stunts.stuntsScore
                  << " events=" << expected.stuntEvents.count << "/"
                  << gpu.finalState.stuntEvents.count << '\n';
        return 1;
    }
    if (expected.stuntEvents.count < 2u ||
        !expected.stunts.stuntScoreAtTimeLimit.present ||
        expected.stunts.stuntInputHistorySize != 32u ||
        expected.stunts.stuntLocationHistorySize != 20u) {
        std::cerr << "synthetic stunt coverage did not exercise "
                     "events, latching, and bounded histories\n";
        return 1;
    }
    CudaRaceState overflowInitial = initial;
    overflowInitial.stunts.replayStuntsEnabled = true;
    overflowInitial.stuntEvents.count = 2048u;
    CudaStuntCommand overflowCommand;
    overflowCommand.kind = CudaStuntCommandKind::TimePenalty;
    overflowCommand.overtimeMs = 100u;
    const CudaStuntExecution overflow =
            ExecuteCudaStuntCommandsForCertification(
                    overflowInitial, {overflowCommand});
    if (!overflow.success || overflow.finalState.stuntEvents.count != 2049u ||
        overflow.finalState.stunts.stuntsScore !=
                overflowInitial.stunts.stuntsScore) {
        std::cerr << "a stunt event past the room for them ends the race\n";
        return 1;
    }
    return 0;
}
