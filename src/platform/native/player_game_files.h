#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <forevervalidator/validation.h>

namespace forevervalidator::native_detail {

// The folders with this name in the player's TrackMania documents: the one that
// the game with this pack directory uses comes first. Under Linux those of the
// Wine and Steam prefixes. `Blocks` is where TMUnlimiter looks for the block
// types that players made, `Tracks` where the game keeps maps.
std::vector<std::filesystem::path> FindPlayerFolders(
        const std::filesystem::path &packDirectory,
        const std::string &name);

// Gives the block files of these folders to `add`, in the mod's order.
void ReadBlockFiles(const std::vector<std::filesystem::path> &folders,
                    const std::function<void(ByteView file)> &add);

// Whether one of these folders has the texture, as the mod looks for it: in its
// folder `Textures` and with the name's upper and lower case.
bool HasBlockTexture(const std::vector<std::filesystem::path> &folders,
                     const std::string &name);

// Gives the map files of these folders that hold the map with this identifier
// to `add`, with their paths. The identifiers of the files read before are
// remembered.
void ReadMapFiles(const std::vector<std::filesystem::path> &folders,
                  const std::string &mapIdentifier,
                  const std::function<void(ByteView file,
                                           const std::string &path)> &add);

}  // namespace forevervalidator::native_detail
