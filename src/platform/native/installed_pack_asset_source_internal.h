#pragma once

#include <filesystem>
#include <string>

#include <forevervalidator/validation.h>

namespace forevervalidator::native_detail {

struct InstalledPackRoot {
    // (a path, not text: on Windows path::string() has no way to say a letter
    // the system code page lacks, and throws)
    std::filesystem::path canonicalPath;
};

Result<InstalledPackRoot> ResolveInstalledPackRoot(
        const std::string &packDirectory) noexcept;
Result<AssetBytes> ReadInstalledPackAsset(
        const InstalledPackRoot &root,
        const AssetRequest &request) noexcept;

}  // namespace forevervalidator::native_detail
