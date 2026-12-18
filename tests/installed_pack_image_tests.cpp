#include "format/pack/block_info_catalog/installed_pack_asset_repository.h"
#include "format/pack/block_info_catalog/installed_pack_asset_repository_internal.h"
#include "format/pack/installed/installed_pack_image.h"
#include "format/pack/installed/installed_pack_key_catalog.h"
#include "format/pack/installed/plug_file_pack.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
bool Ownership() {
    static_assert(std::is_same_v<decltype(std::declval<InstalledPackImage &>().Data()),
                                 const unsigned char *>);
    std::vector<std::byte> source(8192u, std::byte{11});
    const auto *allocation = reinterpret_cast<const unsigned char *>(source.data());
    auto owner = InstalledPackImage::Take(std::move(source));
    if (owner.Data() != allocation || owner.Size() != 8192u) return false;
    auto reader = owner;
    owner = {};
    if (reader.Data() != allocation || reader.Data()[8191] != 11u) return false;
    unsigned char caller[] = {7u, 3u};
    const auto privateCopy = InstalledPackImage::Copy(caller, sizeof(caller));
    caller[0] = 9u;
    return privateCopy.Data() != caller && privateCopy.Data()[0] == 7u;
}

std::vector<std::byte> Read(const std::filesystem::path &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const auto size = f.tellg();
    if (size <= 0) return {};
    std::vector<std::byte> data(static_cast<std::size_t>(size));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size()))) return {};
    return data;
}

bool Installed(const std::filesystem::path &root) {
    auto input = Read(root / "Stadium.pak");
    const auto packlist = Read(root / "packlist.dat");
    if (input.empty() || packlist.empty()) return false;
    const auto *allocation = reinterpret_cast<const unsigned char *>(input.data());
    auto image = InstalledPackImage::Take(std::move(input));
    InstalledPackKeyCatalog keys;
    if (!keys.LoadFromMemory(packlist.data(), packlist.size())) return false;
    CPlugFilePack probe;
    InstalledPackAssetRepository repository;
    if (!probe.OpenFromImage(image, keys, "Stadium") ||
        !repository.Configure(image, keys, "Stadium")) return false;
    // The source handle and probe may both go away before the repository
    // opens. The surviving reader must reuse the exact original allocation.
    image = {};
    if (probe.bytes.Data() != allocation) return false;
    probe.FreeLoadedPack();
    const auto *pack = InstalledPackAssetRepositoryAccess::Pack(repository);
    return pack && pack->bytes.Data() == allocation && !pack->files.empty();
}
}

int main(int argc, char **) {
    bool passed = Ownership();
    if (argc > 1) {
        const auto *path = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
        if (!path || !*path) return 77;
        passed = passed && Installed(path);
    }
    std::cout << (passed ? "PASS" : "FAIL") << ": pack byte ownership\n";
    return passed ? 0 : 1;
}
