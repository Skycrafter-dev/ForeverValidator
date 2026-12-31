// The twin's car against the exact one on maps outside Stadium (and any other): the recorded inputs driven by both.
//
//   forevervalidator-twin-environment-tests [ticks=N] [metres=M] REPLAY...
//
// CreateTwinBridge has to take the map, and the exact car on the twin's inputs has to stay within M metres of the twin's for
// the first N ticks of the race: the seven cars handle in five ways, so one taken for another is metres away in a second.
// Needs the game's packs (FOREVERVALIDATOR_TEST_PACKS), else skipped (77).
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/experimental/twin.h>
#include <forevervalidator/native.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace fv = forevervalidator;
namespace fvx = forevervalidator::experimental;
namespace tx = forevervalidator::experimental::twin;

namespace {

bool Drive(const char *packs, const std::string &path, std::uint32_t ticks, double metres) {
    const std::string name = path.substr(path.find_last_of('/') + 1);
    const auto fail = [&](const std::string &what) {
        std::printf("%s: FAIL %s\n", name.c_str(), what.c_str());
        return false;
    };
    auto bytes = fv::ReadNativeReplayFile(path, fv::ReplayIdentity{path});
    auto source = fv::OpenInstalledPackDirectory(packs);
    if (!bytes || !source) return fail("open");
    fvx::PhysicsSandboxOptions options;
    options.backend = fv::SimulationBackend::OptimizedCpu;
    auto created = fvx::CreatePhysicsSandbox(std::move(source).Value(), options);
    if (!created) return fail(created.Error().diagnostic);
    fvx::PhysicsSandbox box = std::move(created).Value();
    auto view = box.LoadScenario({bytes.Value().data(), bytes.Value().size()}, fv::ReplayIdentity{path});
    if (!view) return fail(view.Error().diagnostic);
    auto inputs = box.ReadInputs();
    if (!inputs) return fail(inputs.Error().diagnostic);
    const std::string map = std::string(fv::MapEnvironmentName(view.Value().mapEnvironment)) + "/" +
                            fv::VehicleModelName(view.Value().vehicleModel);
    auto bridge = tx::CreateTwinBridge(box);
    if (!bridge) return fail(map + ": " + bridge.Error().diagnostic);
    tx::TwinBridgeOptions look;
    look.lookTicks = 1u;
    ticks = std::min(ticks, static_cast<std::uint32_t>(view.Value().durationMs / 10u));
    auto run = bridge.Value()->Run(inputs.Value(), ticks, look);
    if (!run) return fail(map + ": " + run.Error().diagnostic);
    const double apart = run.Value().passOneMaxDriftMeters;
    std::printf("%s: %s, %u ticks: %.6f m apart at most%s\n", name.c_str(), map.c_str(), run.Value().ticks, apart,
                apart <= metres ? "" : " FAIL");
    return apart <= metres;
}

}  // namespace

int main(int argc, char **argv) {
    const char *packs = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (packs == nullptr || *packs == '\0') return 77;
    std::uint32_t ticks = 300u;
    double metres = 0.01;
    int failed = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("ticks=", 0) == 0) ticks = static_cast<std::uint32_t>(std::atoi(arg.c_str() + 6));
        else if (arg.rfind("metres=", 0) == 0) metres = std::atof(arg.c_str() + 7);
        else failed += !Drive(packs, arg, ticks, metres);
        std::fflush(stdout);
    }
    std::printf("%s\n", failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}
