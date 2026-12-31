// The car's place at each search for contacts, as the optimized CPU engine
// lists it: the Reference engine's, bit for bit, in calls of one tick and of
// several.
//
//   contact_checks_tests REPLAY...      (packs: FOREVERVALIDATOR_TEST_PACKS)
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace forevervalidator;
using namespace forevervalidator::experimental;

constexpr std::uint32_t MostTicks = 1500u;

std::optional<PhysicsSandbox> Load(const std::string &packs,
                                   const std::string &path,
                                   SimulationBackend backend) {
    const auto bytes = ReadNativeReplayFile(path, ReplayIdentity{path});
    auto source = OpenInstalledPackDirectory(packs);
    if (!bytes || !source) return std::nullopt;
    PhysicsSandboxOptions options;
    options.backend = backend;
    options.recordContactChecks = true;
    auto created = CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return std::nullopt;
    PhysicsSandbox sandbox = std::move(created).Value();
    if (!sandbox.LoadReplay({bytes.Value().data(), bytes.Value().size()},
                            ReplayIdentity{path})) {
        return std::nullopt;
    }
    return sandbox;
}

// All numbers of a tick's checks.
std::vector<float> NumbersOf(const PhysicsSandboxStateView &state) {
    std::vector<float> all{state.car.position.x, state.car.position.y,
                           state.car.position.z,
                           static_cast<float>(state.contactChecks.size())};
    const auto add = [&](const Vector3 &v) {
        all.insert(all.end(), {v.x, v.y, v.z});
    };
    for (const PhysicsSandboxContactCheck &check : state.contactChecks) {
        add(check.position);
        add(check.carScale);
        all.insert(all.end(), {check.rotationX, check.rotationY,
                               check.rotationZ, check.rotationW,
                               static_cast<float>(check.blockClockMs),
                               static_cast<float>(check.carNumber)});
        for (const PhysicsSandboxTransform &shape : check.shapes) {
            add(shape.basisX);
            add(shape.basisY);
            add(shape.basisZ);
            add(shape.translation);
        }
    }
    return all;
}

bool Check(const std::string &packs, const std::string &path) {
    auto expected = Load(packs, path, SimulationBackend::Reference);
    if (!expected) {
        std::cerr << path << " does not load\n";
        return false;
    }
    std::vector<std::vector<float>> ticks;
    std::size_t checks = 0u;
    PhysicsSandboxStateView state;
    const std::uint32_t count = std::min<std::uint32_t>(
            MostTicks, static_cast<std::uint32_t>(
                               expected->ReadState().Value().durationMs / 10u));
    while (ticks.size() < count) {
        if (!expected->AdvanceTicks(1u, state)) return false;
        checks += state.contactChecks.size();
        ticks.push_back(NumbersOf(state));
    }
    for (const std::uint32_t length : {1u, 7u}) {
        auto fast = Load(packs, path, SimulationBackend::OptimizedCpu);
        if (!fast) return false;
        for (std::uint32_t tick = length; tick <= count; tick += length) {
            if (!fast->AdvanceTicks(length, state)) return false;
            const std::vector<float> is = NumbersOf(state);
            const std::vector<float> &should = ticks[tick - 1u];
            if (is.size() != should.size() ||
                std::memcmp(is.data(), should.data(),
                            is.size() * sizeof(float)) != 0) {
                std::cerr << path << ": other contact checks in tick " << tick
                          << ", calls of " << length << '\n';
                return false;
            }
        }
    }
    std::cout << path << ": " << count << " ticks, " << checks
              << " checks the same\n";
    return checks != 0u;
}

}  // namespace

int main(int argc, char **argv) {
    const char *const packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (packs == nullptr || *packs == '\0') {
        std::cout << "FOREVERVALIDATOR_TEST_PACKS is not set\n";
        return 77;
    }
    bool ok = argc > 1;
    for (int index = 1; index < argc; ++index) {
        ok = Check(packs, argv[index]) && ok;
    }
    return ok ? 0 : 1;
}
