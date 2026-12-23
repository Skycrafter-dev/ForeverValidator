// The Packs folder may be named in any language. On Windows no system code
// page has the letters of all of these, so a path that went through one is
// lost; elsewhere any name is only bytes.
#include <forevervalidator/native.h>

#include "platform/native/installed_pack_asset_source_internal.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>

using namespace forevervalidator;

namespace {

bool ReadsFrom(const std::filesystem::path &parent, const std::string &name) {
    const std::filesystem::path folder = parent / std::filesystem::u8path(name) / "Packs";
    std::filesystem::create_directories(folder);
    {
        std::ofstream file(folder / "packlist.dat", std::ios::binary);
        file << "packs of " << name;
    }
    const std::string packs = folder.u8string();
    if (!OpenInstalledPackDirectory(packs)) {
        std::cerr << name << ": the folder could not be opened\n";
        return false;
    }
    const auto root = native_detail::ResolveInstalledPackRoot(packs);
    if (!root) {
        std::cerr << name << ": " << root.Error().diagnostic << '\n';
        return false;
    }
    AssetRequest request;
    request.logicalIdentifier = "packlist.dat";
    const auto bytes = native_detail::ReadInstalledPackAsset(root.Value(), request);
    if (!bytes) {
        std::cerr << name << ": " << bytes.Error().diagnostic << '\n';
        return false;
    }
    if (bytes.Value().size() != std::string("packs of ").size() + name.size()) {
        std::cerr << name << ": another file was read\n";
        return false;
    }
    return true;
}

}  // namespace

int main() {
    const std::filesystem::path parent = std::filesystem::temp_directory_path() /
            ("forevervalidator-folder-names-" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    bool okay = true;
    // Games; Lukasz and Jose as they are written; Cyrillic, Japanese
    for (const char *name : {"Games", "Jos\xc3\xa9", "\xc5\x81ukasz",
                             "\xd0\x98\xd0\xb3\xd1\x80\xd1\x8b",
                             "\xe3\x82\xb2\xe3\x83\xbc\xe3\x83\xa0"}) {
        okay = ReadsFrom(parent, name) && okay;
    }
    std::error_code ignored;
    std::filesystem::remove_all(parent, ignored);
    std::cout << (okay ? "pack folder names passed\n" : "pack folder names FAILED\n");
    return okay ? 0 : 1;
}
