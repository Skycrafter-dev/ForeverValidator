#pragma once

#include "engine/core/gm_types.h"

// Where the static surfaces of a body go whose location holds a scale. Their
// places and boxes come from `location`. Then the surfaces whose box is not the
// shape's own turn as `rotation`, the trees' own turns and `sign` say, without
// the scale; the others keep it.
struct ScaledCorpusLocation {
    GmIso4 location;
    GmMat3 rotation;
    GmVec3 sign;  // 1 or -1 along each axis
    // Every surface turns.
    bool turnsAll = false;
    // The ones that turn get their boxes again from where they are then.
    bool boxesAgain = false;
};
