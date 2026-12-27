#ifndef TMNF_TMUNLIMITER_PLACEMENT_H
#define TMNF_TMUNLIMITER_PLACEMENT_H

#include <optional>

#include "engine/core/gm_types.h"
#include "engine/physics/dynamics/scaled_corpus_location.h"
#include "engine/game/tmunlimiter_map.h"
#include "engine/resources/static_solid_asset.h"

// How the TMUnlimiter mod places a block that a map moves, turns or scales.
// Every engine and the viewer read the scene models built from this.

struct TMUnlimiterBlockShape {
    float width = 0.0f;   // metres along the block's own x
    float height = 0.0f;
    bool invertsChildren = true;
    bool turboCurve = false;
};

enum class TMUnlimiterBlockPart {
    Model,    // the block's main and other models
    Trigger,  // of a checkpoint, a finish or a multilap line
    Helper,
};

// An angle in radians with the last digits the mod gets.
float TMUnlimiterRadians(float degrees);

// Whether version 1.3.0.2 turns the block to other last digits than the others.
bool TMUnlimiter1302TurnsDifferently(const TMUnlimiterBlockChange &change);

// Whether version 2.0 places the block of a 1.3 map with other last digits.
bool TMUnlimiter20PlacesDifferently(const TMUnlimiterBlockChange &change);

// Changes the location the game gives a block's model.
void ApplyTMUnlimiterChange(const TMUnlimiterBlockChange &change,
                            GmIso4 &location);

// Where the shapes of a scaled block go. The mod leaves the scale in the block's
// location, and turns the shapes again without it after the game has placed
// them. `location` is where the change puts the block.
std::optional<ScaledCorpusLocation> TMUnlimiterScaledLocation(
        const TMUnlimiterBlockChange &change,
        ECardinalDir direction,
        const GmIso4 &location);

// How long the block's own forward axis is in the race: 1.3 and 2.0 leave the
// scale in it, so a boost of a block stretched to five times its length is five
// times as strong. The older versions have no scale.
float TMUnlimiterForwardLength(const TMUnlimiterBlockChange &change);

// Where a trigger goes that hangs on a block by a link. 1.1 moves and turns the
// block a second time for a link that is not active, and puts the trigger there
// whatever the link says. 1.3 scales how far the trigger is from the block.
GmIso4 TMUnlimiterTriggerLocation(const TMUnlimiterBlockChange &change,
                                  const GmIso4 &blockLocation,
                                  GmIso4 link,
                                  bool linkIsActive);

// The same for a block's helper, which 1.1 always moves and turns twice.
GmIso4 TMUnlimiterHelperLocation(const TMUnlimiterBlockChange &change,
                                 const GmIso4 &blockLocation);

// A copy of a block's solid, upside down for an inverted block, with the
// change's scale in its collision meshes, and without collision when the
// change says so. A block without collision loses its checkpoint or finish
// trigger too. The prototype itself when the change asks for none of it.
StaticSolidPrototype ChangedTMUnlimiterSolid(
        const TMUnlimiterBlockChange &change,
        const TMUnlimiterBlockShape &shape,
        TMUnlimiterBlockPart part,
        const StaticSolidPrototype &prototype);

// Where a car starts on a block whose change moves the start. Up to version 1.3
// the mod does not use the block's changed location: it adds up what each of
// the three turns does to the start point, and drops the start point's own
// rotation.
struct TMUnlimiterSpawnBlock {
    GmIso4 localSpawn{};
    GmIso4 grid{};    // the game's own location of the block
    GmVec3 corner{};  // the block's lowest corner on the grid, in metres
    float sizeX = 0.0f;
    float sizeZ = 0.0f;
    ECardinalDir direction = ECardinalDir::North;
};
GmIso4 TMUnlimiterSpawn(const TMUnlimiterBlockChange &change,
                        const TMUnlimiterSpawnBlock &block);

// How the start point of a block type that a map brings along is turned: about
// x, y and z in this order, in degrees.
GmMat3 TMUnlimiterTypeSpawnRotation(const GmVec3 &degrees);

// A copy of a solid that stands with this rotation, its collision meshes
// scaled along the world's axes.
StaticSolidPrototype ScaledTMUnlimiterSolid(
        const GmMat3 &rotation,
        const GmVec3 &scale,
        const StaticSolidPrototype &prototype);

#endif
