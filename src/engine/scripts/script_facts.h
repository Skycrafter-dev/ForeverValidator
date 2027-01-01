#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_FACTS_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_FACTS_H

#include <cstdint>

#include "engine/scripts/script_program.h"

// What scripts read of a map and of its MediaTracker clips are records among
// the program's constants, and what they can change besides the car is in the
// race's memory. A script's pointer to such an object is the record's address.
// These are the records' members, in bytes. Texts take 8 bytes and lists 12
// (count, address of the elements, unused), as everywhere in a program.
namespace forevervalidator::scripts {

namespace race_record {
inline constexpr std::uint32_t Challenge = 0u;
inline constexpr std::uint32_t InGameClipPlayer = 4u;
inline constexpr std::uint32_t GlobalClipPlayer = 8u;
inline constexpr std::uint32_t Bytes = 12u;
}  // namespace race_record

namespace challenge_record {
inline constexpr std::uint32_t Blocks = 0u;
inline constexpr std::uint32_t Size = 12u;
inline constexpr std::uint32_t Name = 24u;
inline constexpr std::uint32_t IntroClip = 32u;
inline constexpr std::uint32_t GlobalClip = 36u;
inline constexpr std::uint32_t InGameClips = 40u;
inline constexpr std::uint32_t EndRaceClips = 44u;
// The identifier, collection and author of the map, the decoration and the
// vehicle.
inline constexpr std::uint32_t Identifiers = 48u;
inline constexpr std::uint32_t BlockGroups = 120u;
inline constexpr std::uint32_t ParameterSets = 132u;
inline constexpr std::uint32_t TriggerGroups = 144u;
inline constexpr std::uint32_t Bytes = 156u;
}  // namespace challenge_record

// A group of blocks, a parameter set or a trigger group.
namespace named_record {
inline constexpr std::uint32_t Name = 0u;
inline constexpr std::uint32_t Number = 8u;
inline constexpr std::uint32_t Bytes = 12u;
}  // namespace named_record

// A block, which is its own settings and its own state too.
namespace block_record {
inline constexpr std::uint32_t Coordinate = 0u;
inline constexpr std::uint32_t Direction = 12u;
inline constexpr std::uint32_t BlockType = 16u;
inline constexpr std::uint32_t WaypointType = 20u;
inline constexpr std::uint32_t Identifiers = 24u;  // itself, collection, author
inline constexpr std::uint32_t Applied = 48u;      // bits of BlockChanges
inline constexpr std::uint32_t Offset = 52u;
inline constexpr std::uint32_t Rotation = 64u;
inline constexpr std::uint32_t Scale = 76u;
inline constexpr std::uint32_t OriginOffset = 88u;
inline constexpr std::uint32_t Groups = 100u;  // a list of named records
inline constexpr std::uint32_t SpawnMethod = 112u;
inline constexpr std::uint32_t TriggerMethod = 116u;
inline constexpr std::uint32_t RespawnMethod = 120u;
inline constexpr std::uint32_t SpawnPosition = 124u;
inline constexpr std::uint32_t SpawnRotation = 136u;
inline constexpr std::uint32_t Location = 148u;  // an Iso4
// A block_state in the race's memory, 0 for a block that cannot change.
inline constexpr std::uint32_t State = 196u;
inline constexpr std::uint32_t Number = 200u;  // in the map's list
inline constexpr std::uint32_t Bytes = 204u;
}  // namespace block_record

enum BlockChanges : std::uint32_t {
    BlockHasOffset = 1u << 0,
    BlockHasRotation = 1u << 1,
    BlockHasScale = 1u << 2,
    BlockMoves = 1u << 3,
    BlockHasOrigin = 1u << 4,
    BlockIsDynamic = 1u << 5,
    BlockIsInvisible = 1u << 6,
    BlockHasNoCollision = 1u << 7,
    BlockHasPicture = 1u << 8,  // a mobil: trigger boxes have none
    // The map has something to say about it: any of the above, a group.
    BlockHasSettings = 1u << 9,
    BlockMovesByScript = 1u << 10,
};

namespace block_state {
// What differs from the record.
inline constexpr std::uint32_t Changed = 0u;
inline constexpr std::uint32_t Location = 4u;  // an Iso4
inline constexpr std::uint32_t Bytes = 52u;
inline constexpr std::uint32_t MovedBit = 1u;
inline constexpr std::uint32_t VisibilityBit = 2u;
inline constexpr std::uint32_t CollisionBit = 4u;
}  // namespace block_state

// What a parameter set does to a block that can change.
namespace block_switch {
inline constexpr std::uint32_t Block = 0u;  // a block record
inline constexpr std::uint32_t Bit = 4u;    // VisibilityBit or CollisionBit
inline constexpr std::uint32_t On = 8u;
inline constexpr std::uint32_t Bytes = 12u;
}  // namespace block_switch

namespace clip_group_record {
inline constexpr std::uint32_t Clips = 0u;
inline constexpr std::uint32_t Bytes = 12u;
}  // namespace clip_group_record

namespace clip_record {
inline constexpr std::uint32_t Tracks = 0u;
inline constexpr std::uint32_t Name = 12u;
inline constexpr std::uint32_t Length = 20u;  // seconds, below 0: no end
inline constexpr std::uint32_t Bytes = 24u;
}  // namespace clip_record

namespace track_record {
inline constexpr std::uint32_t Name = 0u;
inline constexpr std::uint32_t Blocks = 8u;
inline constexpr std::uint32_t Bytes = 20u;
}  // namespace track_record

// MediaTrackerBlock::getType.
enum ClipBlockType : std::uint32_t {
    ClipBlockOther = 0u,
    ClipBlockImage = 1u,
    ClipBlockText = 2u,
    ClipBlockFade = 3u,
    ClipBlockTriangles = 4u,
};

namespace clip_block_record {
inline constexpr std::uint32_t Type = 0u;
inline constexpr std::uint32_t Start = 4u;
inline constexpr std::uint32_t End = 8u;
inline constexpr std::uint32_t Text = 12u;
inline constexpr std::uint32_t VertexCount = 20u;
inline constexpr std::uint32_t Clip = 24u;  // the one it is in
// The race's memory for its picture, 0 if no script asks for it.
inline constexpr std::uint32_t State = 28u;
// Of triangles, for scripts that read them: the times of the keys, for each
// key a place of every vertex, and a color for every vertex.
inline constexpr std::uint32_t KeyCount = 32u;
inline constexpr std::uint32_t KeyTimes = 36u;
inline constexpr std::uint32_t Vertices = 40u;
inline constexpr std::uint32_t Colors = 44u;
// Which of a vertex' place, normal and color scripts read, a bit for each.
inline constexpr std::uint32_t Reads = 48u;
inline constexpr std::uint32_t Bytes = 52u;
}  // namespace clip_block_record

namespace clip_block_state {
inline constexpr std::uint32_t Text = 0u;  // one that a script has given it
// The start of the clip that this happened in.
inline constexpr std::uint32_t TextStart = 8u;
// For the vertices' places, normals and colors a list, once a script has
// changed any: for each vertex the frame of the change and the new value.
inline constexpr std::uint32_t Changed = 12u;
// Where a script has put the picture, once Placed is not 0.
inline constexpr std::uint32_t Place = 24u;
inline constexpr std::uint32_t Placed = 72u;
inline constexpr std::uint32_t Bytes = 76u;
}  // namespace clip_block_state

// What the car does on a kind of ground.
namespace vehicle_material {
inline constexpr std::uint32_t Words = 8u;
// Which word the game has at an offset, Words for none that is known.
FV_SCRIPT_HD constexpr std::uint32_t WordAt(std::uint32_t offset) {
    return offset >= 20u && offset < 36u   ? (offset - 20u) / 4u
           : offset >= 48u && offset < 64u ? (offset - 32u) / 4u
                                           : Words;
}
}  // namespace vehicle_material

// The game's curve (CFuncKeysReal), as an object of a script's class.
namespace curve_object {
inline constexpr std::uint32_t Pairs = 20u;  // the address of an array<Vec2>
inline constexpr std::uint32_t Interpolation = 40u;
inline constexpr std::uint32_t Bytes = 44u;
}  // namespace curve_object

// A curve of the car's own tuning. The mod never makes another object for it,
// only its content changes.
namespace car_curve {
inline constexpr std::uint32_t Object = 0u;
inline constexpr std::uint32_t Pairs = Object + curve_object::Bytes;
// The race's setup that the content is from, counted from 1. 0: none.
inline constexpr std::uint32_t Setup = Pairs + 12u;
inline constexpr std::uint32_t Bytes = Setup + 4u;
}  // namespace car_curve

namespace clip_player {
inline constexpr std::uint32_t Clip = 0u;
inline constexpr std::uint32_t Time = 4u;
inline constexpr std::uint32_t Speed = 8u;
// 0 while nothing plays, else counts the starts of clips.
inline constexpr std::uint32_t Playing = 12u;
inline constexpr std::uint32_t Bytes = 16u;
}  // namespace clip_player

// Of a collision: the members that the game's own object has.
namespace contact_record {
inline constexpr std::uint32_t Material = 0u;
inline constexpr std::uint32_t Normal = 4u;
inline constexpr std::uint32_t LocalDistance = 16u;
inline constexpr std::uint32_t LocalSpeed = 28u;
inline constexpr std::uint32_t Replacement = 40u;
inline constexpr std::uint32_t AppliesForces = 52u;
inline constexpr std::uint32_t OtherMaterial = 56u;
inline constexpr std::uint32_t Block = 60u;  // a record, 0 for no block
// Ground that the game itself has added to the map's blocks.
inline constexpr std::uint32_t UnlistedBlock = 1u;
inline constexpr std::uint32_t Part = 64u;  // of the car: 0 or a wheel + 1
inline constexpr std::uint32_t Bytes = 68u;
}  // namespace contact_record

namespace input_record {
inline constexpr std::uint32_t Name = 0u;  // the address of a text
inline constexpr std::uint32_t Type = 4u;
inline constexpr std::uint32_t FirstOfMod = 8u;  // a type: its action keys
inline constexpr std::uint32_t Enabled = 8u;
inline constexpr std::uint32_t Analog = 12u;
inline constexpr std::uint32_t Bytes = 16u;
}  // namespace input_record

enum RaceStates : std::uint32_t {
    RaceBeforeStart = 0u,
    RaceRunning = 1u,
    RaceFinished = 2u,
};

// The part of a race's memory behind the variables of the scripts.
namespace host_memory {
inline constexpr std::uint32_t InGameClipPlayer = 0u;
inline constexpr std::uint32_t GlobalClipPlayer = 16u;
inline constexpr std::uint32_t Contact = 32u;
inline constexpr std::uint32_t Input = 100u;
inline constexpr std::uint32_t CursorVisible = 116u;
// One bit for each number of the car's tuning that a script has changed.
inline constexpr std::uint32_t TuningChanged = 120u;
// Which of the race's setups the car has besides that.
inline constexpr std::uint32_t Setup = 124u;
// What the game's object of the player holds. Times in milliseconds, before
// the start less than 0.
inline constexpr std::uint32_t RaceTime = 128u;
inline constexpr std::uint32_t RaceState = 132u;  // RaceStates
inline constexpr std::uint32_t RespawnCount = 136u;
inline constexpr std::uint32_t DisplaySpeed = 140u;  // whole km/h
inline constexpr std::uint32_t StuntsScore = 144u;
inline constexpr std::uint32_t Lap = 148u;
inline constexpr std::uint32_t LightTrails = 152u;
// The time of the last frame, and what the race's clips have done: the last
// one that started, counted from 1, and a bit for those that a condition asks
// for.
inline constexpr std::uint32_t FrameTime = 156u;
inline constexpr std::uint32_t LastClip = 160u;
inline constexpr std::uint32_t StartedClips = 164u;
// How many clips have started, and how often pictures have been brought up to
// date: with every frame and every start.
inline constexpr std::uint32_t ClipStarts = 172u;
inline constexpr std::uint32_t Frames = 176u;
// Where the car was in the step before the last one and in the last one, each
// time before the step moved it: turn and position. Nowhere, the turn none,
// until the first step after the start or a respawn.
inline constexpr std::uint32_t CarPlaces = 180u;
inline constexpr std::uint32_t CarPlaceWords = 12u;
// The car that the race's materials are from, counted from 1. 0: none.
inline constexpr std::uint32_t MaterialsCar =
        CarPlaces + 2u * 4u * CarPlaceWords;
inline constexpr std::uint32_t MaterialsChanged = MaterialsCar + 4u;
// Where a script has put the start of the player's races, turn and position,
// once SpawnSet is not 0. The game keeps it when the player starts again.
inline constexpr std::uint32_t SpawnSet = MaterialsChanged + 4u;
inline constexpr std::uint32_t Spawn = SpawnSet + 4u;
inline constexpr std::uint32_t SpawnWords = 12u;
// The size that a script has given the car, a factor for each of its axes.
// All 0: none since the start.
inline constexpr std::uint32_t CarScale = Spawn + 4u * SpawnWords;
// Behind it: the values of those tuning numbers, the car's materials, the
// trigger groups that the car is in, the states of blocks.
inline constexpr std::uint32_t Bytes = CarScale + 12u;
// So many numbers of a tuning can the scripts of a map use.
inline constexpr std::uint32_t MaximumTunings = 28u;
// In ScriptFacts::tuningsOfSets: the set gives the car its own materials back.
inline constexpr std::uint32_t ResetsMaterials = 1u << MaximumTunings;
// And the two bits above it: the set gives the race's gravity along x, y, z a
// value.
inline constexpr std::uint32_t SetsGravityX = ResetsMaterials << 1u;
}  // namespace host_memory

// What scripts read of the car as it was at the end of a tick
// (VehicleCarState). A search works that out for nobody else.
enum CarFrameReads : std::uint32_t {
    ReadsFrameSpeeds = 1u,
    ReadsFrameInputs = 2u,
    ReadsFrameEngine = 4u,
    ReadsFrameContact = 8u,
    ReadsWholeFrame = 16u,  // the wheels' too (State)
};

// Where a linked program has the records and what the race's memory holds.
struct ScriptFacts {
    std::uint32_t race = 0u;  // addresses among the constants
    std::uint32_t challenge = 0u;
    std::uint32_t triggerGroups = 0u;  // named records, one after another
    std::uint32_t blocks = 0u;         // block records, one after another
    std::uint32_t bindNames = 0u;      // texts, one after another
    // The cars that scripts can ask for, the race's own first: texts, one after
    // another, and the parameter set that brings the first one.
    std::uint32_t carNames = 0u;
    std::uint32_t firstCarSet = 0u;
    std::uint32_t carCount = 0u;
    std::uint32_t blockCount = 0u;
    std::uint32_t triggerGroupCount = 0u;
    // Numbers of the car's tuning that scripts use: their offsets in the
    // game's tuning, and for each of the race's setups their values. For each
    // parameter set a bit for those that it gives a value itself.
    std::uint32_t tuningOffsets = 0u;
    std::uint32_t tuningValues = 0u;
    std::uint32_t tuningsOfSets = 0u;
    // For each parameter set how many blocks it switches and the address of
    // their block_switch records, one after another.
    std::uint32_t blocksOfSets = 0u;
    std::uint32_t tuningCount = 0u;
    // From this one on they are curves: objects among the constants, or 0.
    std::uint32_t firstCurve = 0u;
    std::uint32_t curveClass = 0u;
    // Addresses in the race's memory.
    std::uint32_t hostMemory = 0u;  // host_memory
    std::uint32_t tunings = 0u;
    std::uint32_t curves = 0u;  // car_curve, one after another
    // For each of the race's setups the number of its car.
    std::uint32_t carOfSetups = 0u;
    // The materials of the car, vehicle_material::Words each, if scripts ask
    // for them. Among the constants for each car the address of the count of
    // its materials with the number of each and then what they are at first.
    std::uint32_t materials = 0u;
    std::uint32_t materialsOfCars = 0u;
    // How many trigger groups the car is in, and for each in the order in which
    // it got into them the number and how many boxes it is in this frame.
    std::uint32_t groupsInside = 0u;
};

}  // namespace forevervalidator::scripts

#endif
