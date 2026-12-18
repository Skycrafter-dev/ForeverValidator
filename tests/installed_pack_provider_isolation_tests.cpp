#include <forevervalidator/native.h>
#include <forevervalidator/validation.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace forevervalidator;

int main() {
    const auto *dir = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    const auto *replay = std::getenv("FOREVERVALIDATOR_TEST_STADIUM_REPLAY");
    if (!dir || !*dir || !replay || !*replay) return 77;
    const ReplayIdentity id{replay};
    auto data = ReadNativeReplayFile(replay, id);
    if (!data) return 1;
    const ByteView view{data.Value().data(), data.Value().size()};
    ValidationOptions opt; opt.backend = SimulationBackend::OptimizedCpu;
    auto installed = OpenInstalledPackDirectory(dir);
    if (!installed) return 1;
    auto live = CreateValidationContext(std::move(installed).Value());
    if (!live || !ValidateReplay(live.Value(), view, id, opt)) return 1;

    // This second source owns its catalog and deliberately has no .pak.
    // The first context stays live for the duration: a global cache must not
    // cause the missing resource to appear, or prevent the provider call.
    int catalogReads = 0, missingReads = 0;
    auto unavailable = CreateAssetSource([&](const AssetRequest &req) -> Result<AssetBytes> {
        if (req.logicalIdentifier == "packlist.dat") {
            ++catalogReads;
            std::ifstream f(std::filesystem::path(dir) / "packlist.dat", std::ios::binary | std::ios::ate);
            if (f && f.tellg() > 0) {
                AssetBytes owned(static_cast<std::size_t>(f.tellg()));
                f.seekg(0);
                if (f.read(reinterpret_cast<char *>(owned.data()), static_cast<std::streamsize>(owned.size()))) {
                    return Result<AssetBytes>::Success(std::move(owned));
                }
            }
        } else if (req.logicalIdentifier == "Stadium.pak") {
            ++missingReads;
        }
        ValidationError absent;
        absent.category = ValidationErrorCategory::Asset;
        absent.code = ValidationErrorCode::AssetLoadingFailed;
        absent.reason = ValidationFailureReason::RequiredAssetMissing;
        absent.relatedAsset = req.logicalIdentifier;
        return Result<AssetBytes>::Failure(std::move(absent));
    });
    if (!unavailable) return 1;
    auto local = CreateValidationContext(std::move(unavailable).Value());
    if (!local) return 1;
    const auto result = ValidateReplay(local.Value(), view, id, opt);
    const bool ok = !result && result.Error().relatedAsset == "Stadium.pak" &&
                    missingReads == 1 && catalogReads == 1;
    std::cout << "independent catalog reads=" << catalogReads
              << ", missing pack reads=" << missingReads << ", accepted=" << result.HasValue() << '\n';
    return ok ? 0 : 1;
}
