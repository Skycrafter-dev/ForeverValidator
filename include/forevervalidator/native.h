#ifndef FOREVERVALIDATOR_NATIVE_H
#define FOREVERVALIDATOR_NATIVE_H

#include <string>

#include <forevervalidator/camera.h>
#include <forevervalidator/validation.h>

namespace forevervalidator {
// Block types that players made for TMUnlimiter are read from
// `blocksDirectory`, or without one from the `Blocks` folder in the player's
// TrackMania documents; map files likewise from `tracksDirectory` or `Tracks`.
Result<AssetSource> OpenInstalledPackDirectory(
        const std::string &packDirectory,
        const std::string &blocksDirectory = {},
        const std::string &tracksDirectory = {}) noexcept;
// Authenticates <packName>.pak with packlist.dat, resolves the vehicle
// collector's declared race-camera GBXs, and decodes their loaded values.
Result<camera::RaceCameraEnvironment> LoadInstalledRaceCameraEnvironment(
        const std::string &packDirectory,
        const std::string &packName) noexcept;
Result<AssetBytes> ReadNativeReplayFile(
        const std::string &path,
        const ReplayIdentity &identity = {}) noexcept;
}  // namespace forevervalidator

#endif
