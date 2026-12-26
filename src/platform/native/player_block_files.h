#pragma once

#include <filesystem>
#include <vector>

#include <forevervalidator/validation.h>

namespace forevervalidator::native_detail {

// The `Blocks` folders in the player's TrackMania documents, where TMUnlimiter
// looks for the block types that players made: the folder that the game with
// this pack directory uses comes first. Under Linux those of the Wine and Steam
// prefixes.
std::vector<std::filesystem::path> FindBlockFolders(
        const std::filesystem::path &packDirectory);

// Gives the block files of these folders to `add`, in the mod's order.
void ReadBlockFiles(const std::vector<std::filesystem::path> &folders,
                    const std::function<void(ByteView file)> &add);

}  // namespace forevervalidator::native_detail
