// Runs what a profile build (FOREVERVALIDATOR_PROFILE=GENERATE) records:
//
//   forevervalidator-profile-trainer load|ticks PACKS LIST [DRIVES] [MAXTICKS]
//
// LIST is a text file with one replay's path per line. "load" records loading the
// replays, "ticks" records only their simulated ticks on the optimized engine:
// the recorded inputs in long calls, the same as a search does it (one tick per
// call, back to a kept state, other steering), then DRIVES random drives (default
// 1), each of at most MAXTICKS ticks (default 12000). Loading counts thousands of times more than
// ticks do, so one profile of both would hide the ticks from the compiler;
// profile_train.cmake weighs the two. Only the public API is used.

#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#if defined(FOREVERVALIDATOR_PROFILE_RUNTIME_CLANG)
extern "C" {
void __llvm_profile_reset_counters(void);
int __llvm_profile_write_file(void);
}
#elif defined(FOREVERVALIDATOR_PROFILE_RUNTIME_GCC)
extern "C" {
void __gcov_reset(void);
void __gcov_dump(void);
}
#endif

using namespace forevervalidator;
using namespace forevervalidator::experimental;

namespace {

void ForgetCounts() {
#if defined(FOREVERVALIDATOR_PROFILE_RUNTIME_CLANG)
    __llvm_profile_reset_counters();
#elif defined(FOREVERVALIDATOR_PROFILE_RUNTIME_GCC)
    __gcov_reset();
#endif
}

// Adds the counts to the profile on disk and starts again from zero.
void SaveCounts() {
#if defined(FOREVERVALIDATOR_PROFILE_RUNTIME_CLANG)
    if (__llvm_profile_write_file() != 0) {
        std::fprintf(stderr, "the profile could not be written\n");
        std::exit(4);
    }
#elif defined(FOREVERVALIDATOR_PROFILE_RUNTIME_GCC)
    __gcov_dump();
#endif
    ForgetCounts();
}

// The same numbers with every compiler and library.
class Random {
public:
    explicit Random(std::uint64_t seed) : state_(seed) {}
    int Between(int low, int high) {
        state_ += 0x9e3779b97f4a7c15ull;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        return low + static_cast<int>(
                z % static_cast<std::uint64_t>(high - low + 1));
    }

private:
    std::uint64_t state_;
};

using Action = PhysicsSandboxInputAction;

PhysicsSandboxInputEvent Switch(int timeMs, Action action, bool pressed) {
    PhysicsSandboxInputEvent event;
    event.timeMs = timeMs;
    event.action = action;
    event.value.kind = PhysicsSandboxInputValueKind::Switch;
    event.value.switchState = pressed ? PhysicsSandboxSwitchState::Pressed
                                      : PhysicsSandboxSwitchState::Released;
    return event;
}

// Steering, gas, brakes and now and then a respawn at random: walls, water, a
// car on its roof, what a good run does not show.
std::vector<PhysicsSandboxInputEvent> RandomDrive(
        const std::vector<PhysicsSandboxInputEvent> &recorded, Random random) {
    std::vector<PhysicsSandboxInputEvent> events;
    int start = 0;
    int end = 0;
    bool started = false;
    for (const PhysicsSandboxInputEvent &event : recorded) {
        end = std::max(end, static_cast<int>(event.timeMs));
        if (event.action == Action::RaceRunning && !started) {
            start = event.timeMs;
            started = true;
        }
        switch (event.action) {
        case Action::Accelerate:
        case Action::Gas:
        case Action::Brake:
        case Action::Steer:
        case Action::SteerLeft:
        case Action::SteerRight:
        case Action::Respawn:
            break;
        default:
            events.push_back(event);
        }
    }
    const bool analog = random.Between(0, 1) != 0;
    events.push_back(Switch(start + 10, Action::Accelerate, true));
    for (int time = start + 10 * random.Between(2, 60); time < end;
         time += 10 * random.Between(1, 90)) {
        const int choice = random.Between(0, 99);
        if (choice < 70 && analog) {
            PhysicsSandboxInputEvent event;
            event.timeMs = time;
            event.action = Action::Steer;
            event.value.kind = PhysicsSandboxInputValueKind::Analog;
            event.value.analog =
                    random.Between(kAnalogInputMinimum, kAnalogInputMaximum);
            events.push_back(event);
        } else if (choice < 70) {
            // (drawn one by one: compilers order a call's arguments differently)
            const bool left = random.Between(0, 1) != 0;
            const bool pressed = random.Between(0, 1) != 0;
            events.push_back(Switch(time,
                    left ? Action::SteerLeft : Action::SteerRight, pressed));
        } else if (choice < 82) {
            events.push_back(Switch(
                    time, Action::Accelerate, random.Between(0, 4) != 0));
        } else if (choice < 99) {
            events.push_back(Switch(time, Action::Brake, true));
            events.push_back(Switch(time + 10 * random.Between(1, 60),
                    Action::Brake, false));
        } else {
            events.push_back(Switch(time, Action::Respawn, true));
            events.push_back(Switch(time + 50, Action::Respawn, false));
        }
    }
    std::stable_sort(events.begin(), events.end(),
            [](const auto &a, const auto &b) { return a.timeMs < b.timeMs; });
    return events;
}

PhysicsSandboxInputEvent Steering(int timeMs, int value) {
    PhysicsSandboxInputEvent event;
    event.timeMs = timeMs;
    event.action = Action::Steer;
    event.value.kind = PhysicsSandboxInputValueKind::Analog;
    event.value.analog = value;
    return event;
}

// The recorded drive as a search tries changes of it: from a state kept every
// 100 ticks two candidates with other steering run 60 single ticks each.
std::uint32_t SearchDrive(PhysicsSandbox &sandbox, std::uint32_t maximumTicks,
                          std::uint64_t durationMs, Random random) {
    constexpr std::uint32_t Between = 100u;
    constexpr std::uint32_t Tried = 60u;
    std::uint32_t ticks = 0u;
    for (std::uint32_t at = 0u;
         at < maximumTicks && (at + Between + 1u) * 10u < durationMs;
         at += Between) {
        const auto kept = sandbox.CaptureState();
        if (!kept) {
            break;
        }
        for (int candidate = 0; candidate < 2; ++candidate) {
            const int start = static_cast<int>(at) * 10 + 10 * random.Between(0, 5);
            const int first = random.Between(kAnalogInputMinimum, kAnalogInputMaximum);
            const int length = 10 * random.Between(1, 15);
            const int second = random.Between(kAnalogInputMinimum, kAnalogInputMaximum);
            if (!sandbox.ReplaceInputWindow(start,
                        static_cast<int>(at + Tried) * 10,
                        {Steering(start, first), Steering(start + length, second)})) {
                break;
            }
            for (std::uint32_t tick = 0u; tick < Tried; ++tick) {
                const auto state = sandbox.AdvanceTicks(1u);
                if (!state) {
                    break;
                }
                ++ticks;
            }
            if (!sandbox.RestoreState(kept.Value())) {
                return ticks;
            }
        }
        const auto state = sandbox.AdvanceTicks(Between);
        if (!state || state.Value().raceCompleted || state.Value().raceGivenUp) {
            break;
        }
        ticks += Between;
    }
    return ticks;
}

std::uint32_t Drive(PhysicsSandbox &sandbox, std::uint32_t maximumTicks) {
    // Long calls as a validation makes them, single ticks as a viewer does.
    std::uint32_t ticks = 0u;
    for (std::uint32_t call = 0u; ticks < maximumTicks; ++call) {
        const std::uint32_t count = call % 10u == 0u ? 1u : 50u;
        const auto state = sandbox.AdvanceTicks(count);
        if (!state) {
            break;
        }
        ticks += count;
        if (state.Value().raceCompleted || state.Value().raceGivenUp) {
            break;
        }
    }
    return ticks;
}

}  // namespace

int main(int argc, char **argv) {
    const bool ticksOnly = argc > 1 && std::strcmp(argv[1], "ticks") == 0;
    if (argc < 4 || (!ticksOnly && std::strcmp(argv[1], "load") != 0)) {
        std::fprintf(stderr, "usage: forevervalidator-profile-trainer "
                             "load|ticks PACKS LIST [DRIVES] [MAXTICKS]\n");
        return 2;
    }
    const int drives = argc > 4 ? std::atoi(argv[4]) : 1;
    const std::uint32_t maximumTicks = argc > 5
            ? static_cast<std::uint32_t>(std::atoi(argv[5])) : 12000u;
    std::ifstream list(argv[3]);
    unsigned int trained = 0u;
    unsigned int failed = 0u;
    unsigned long long total = 0u;
    for (std::string path; std::getline(list, path);) {
        while (!path.empty() && (path.back() == '\r' || path.back() == ' ')) {
            path.pop_back();
        }
        if (path.empty()) {
            continue;
        }
        auto packs = OpenInstalledPackDirectory(argv[2]);
        if (!packs) {
            std::fprintf(stderr, "no packs in %s\n", argv[2]);
            return 3;
        }
        PhysicsSandboxOptions options;
        options.backend = SimulationBackend::OptimizedCpu;
        auto sandbox =
                CreatePhysicsSandbox(std::move(packs).Value(), options);
        const auto replay = ReadNativeReplayFile(path, {path});
        if (!sandbox || !replay ||
            !sandbox.Value().LoadReplay(
                    {replay.Value().data(), replay.Value().size()}, {path})) {
            std::fprintf(stderr, "left out, does not load: %s\n", path.c_str());
            ++failed;
            continue;
        }
        ++trained;
        if (!ticksOnly) {
            continue;
        }
        const auto start = sandbox.Value().CaptureState();
        const auto inputs = sandbox.Value().ReadInputs();
        if (!start || !inputs) {
            continue;
        }
        ForgetCounts();
        total += Drive(sandbox.Value(), maximumTicks);
        if (sandbox.Value().RestoreState(start.Value())) {
            total += SearchDrive(sandbox.Value(), maximumTicks,
                                 start.Value().View().durationMs,
                                 Random(7919ull * trained));
        }
        for (int drive = 1; drive <= drives; ++drive) {
            if (!sandbox.Value().RestoreState(start.Value()) ||
                !sandbox.Value().ReplaceInputs(RandomDrive(inputs.Value(),
                        Random(1000003ull * trained +
                               static_cast<std::uint64_t>(drive))))) {
                break;
            }
            total += Drive(sandbox.Value(), maximumTicks);
        }
        SaveCounts();
    }
    if (ticksOnly) {
        ForgetCounts();
    }
    std::printf("%u replays, %llu ticks, %u left out\n", trained, total, failed);
    return trained == 0u ? 5 : 0;
}
