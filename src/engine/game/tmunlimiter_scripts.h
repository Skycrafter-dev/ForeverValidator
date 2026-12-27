#ifndef TMNF_TMUNLIMITER_SCRIPTS_H
#define TMNF_TMUNLIMITER_SCRIPTS_H

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/game/tmunlimiter_map.h"
#include "engine/scripts/script_image.h"
#include "engine/scripts/script_interface.h"

// The scripts of a TMUnlimiter 2.0 map, linked, and what they can ask about the
// map. Texts are UTF-8.

struct TMUnlimiterScriptBlock {
    std::string name;
    std::string collection;
    std::string author;
    std::uint32_t coordinate[3] = {};
    std::uint8_t direction = 0u;
    // An invisible trigger box instead of a block with a picture.
    bool trigger = false;
    // Its number among the blocks of the map that is simulated.
    static constexpr std::uint32_t NoPlacement = 0xffffffffu;
    std::uint32_t placement = NoPlacement;
    TMUnlimiterBlockChange change;
    // Of the settings that `change` has no member for.
    bool hasOffset = false;
    bool hasRotation = false;
    bool hasScale = false;
    bool hasOrigin = false;
    bool dynamic = false;  // scripts may change it
    std::uint8_t spawnMethod = 0u;
    std::uint8_t triggerMethod = 0u;
    std::uint8_t respawnMethod = 0u;
    std::vector<std::uint32_t> groups;  // of TMUnlimiterMapScripts::blockGroups
    // What the game knows about the block's type, 3 without a waypoint.
    std::uint32_t blockType = 0u;
    std::uint32_t waypointType = 3u;
    // Where its picture is: the three lines of its rotation and a position.
    float location[12] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
                          0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
};

struct TMUnlimiterMediaBlock {
    std::uint32_t type = 0u;  // scripts::ClipBlockType
    float start = 0.0f;       // seconds
    float end = 0.0f;
    std::string text;
    // Triangles: the vertices' places and colours, all of them for every key.
    std::uint32_t vertexCount = 0u;
    std::vector<float> keyTimes;
    std::vector<GmVec3> vertices;
    std::vector<float> colors;  // four for each vertex, for all keys
};

struct TMUnlimiterMediaTrack {
    std::string name;
    // Goes on when its last block is over, and so does the whole clip.
    bool keepsPlaying = false;
    std::vector<TMUnlimiterMediaBlock> blocks;
};

struct TMUnlimiterMediaClip {
    std::string name;
    std::vector<TMUnlimiterMediaTrack> tracks;
};

struct TMUnlimiterMapScripts {
    static constexpr std::uint32_t None = 0xffffffffu;

    forevervalidator::scripts::ScriptImage image;
    // What the scripts use of the mod: its functions, and the properties of
    // its objects as "type.name".
    std::vector<forevervalidator::scripts::HostFunction> functions;
    std::vector<std::string> properties;
    // The class of the game's curves, None if the scripts use none.
    std::uint32_t curveClass = None;
    // In the order of the program's modules; the main one has no name.
    std::vector<std::string> moduleNames;

    std::vector<std::string> blockGroups;
    // Every block in the map's order, trigger boxes too.
    std::vector<TMUnlimiterScriptBlock> blocks;

    std::vector<TMUnlimiterMediaClip> clips;  // of the race
    std::vector<TMUnlimiterMediaClip> endClips;
    std::vector<TMUnlimiterMediaClip> introClip;   // one or none
    std::vector<TMUnlimiterMediaClip> globalClip;  // one or none

    bool HasProgram() const { return !image.modules.empty(); }
    bool Call(forevervalidator::scripts::HostFunction function) const {
        return std::find(functions.begin(), functions.end(), function) !=
               functions.end();
    }
    // Whether the race can do all that the scripts may ask of it. What an online
    // race has does not count: a script only gets that in one.
    bool AreSimulated() const {
        using forevervalidator::scripts::HostFunction;
        if (!HasProgram()) return false;
        for (const HostFunction function :
             {HostFunction::PlayerGiveUp, HostFunction::PlayerScaleVehicle,
              HostFunction::PickerCustomGetCamVal,
              HostFunction::PickerCustomSetCamVal,
              HostFunction::RaceGetPlayerCameraPicker,
              HostFunction::RaceGetCustomCameraPicker}) {
            if (Call(function)) return false;
        }
        return true;
    }
    // Whether what the scripts do to the race can depend on the car as it was
    // drawn: in between two ticks, as far as the time of the picture was.
    bool FollowDrawnCar() const {
        using forevervalidator::scripts::HostFunction;
        const auto reads = [this](const char *property) {
            return std::find(properties.begin(), properties.end(), property) !=
                   properties.end();
        };
        // The place of the last step's state is the one the car had been drawn
        // at before that step.
        if (!reads("VehicleCar.asyncVehicleState") &&
            !reads("VehicleCar.prevAsyncVehicleState") &&
            !reads("VehicleCarState.worldLocation")) {
            return false;
        }
        for (const HostFunction function :
             {HostFunction::VehicleCarGetHmsDyna,
              HostFunction::VehicleCarGetCarTunings,
              HostFunction::VehicleCarGetVehicleMaterial,
              HostFunction::PlayerTransform, HostFunction::PlayerRespawn,
              HostFunction::RaceExecuteParameterSet,
              HostFunction::RaceSetGravityForce,
              HostFunction::BlockStateSetPosition,
              HostFunction::BlockStateSetRotation,
              HostFunction::BlockStateSetFlags}) {
            if (Call(function)) return true;
        }
        return false;
    }
    // Whether a recording can lack something the scripts use. It holds the keys
    // as they are after the scripts, and nothing of the mouse or of the times
    // the pictures were drawn at.
    bool UseUnstoredInput() const {
        using forevervalidator::scripts::HostFunction;
        return FollowDrawnCar() ||
               Call(HostFunction::VehicleInputEventSetEnabled) ||
               Call(HostFunction::VehicleInputEventSetAnalog) ||
               Call(HostFunction::RaceGetCursorPos) ||
               Call(HostFunction::NetRaceGetCursorPos);
    }
    // What a recording lacks as well, but its positions can often show: random
    // numbers, and that no server and no other players had a say.
    bool UseRandomOrServer() const {
        using forevervalidator::scripts::HostFunction;
        return Call(HostFunction::MathRandUintUint) ||
               Call(HostFunction::MathRandFloatFloat) ||
               Call(HostFunction::RaceGetNetworkRace);
    }
    // Whether scripts can tell which clips the game itself is playing.
    bool SeesClips() const {
        return !clips.empty() &&
               std::find(properties.begin(), properties.end(),
                         "TrackManiaRace.inGameClipPlayer") !=
                       properties.end();
    }

    std::string mapName;
    // The identifier, collection and author of the map, its decoration and its
    // vehicle.
    std::string identifiers[9];
    std::uint32_t size[3] = {};
};

#endif
