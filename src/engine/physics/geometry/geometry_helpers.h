#pragma once

#include "engine/core/gm_types.h"
namespace GmMath {

// The rest of GmMath is inline, in engine/core/gm_inline.h.
GmVec3 NormalizeOr(const GmVec3 &value,
                   const GmVec3 &shortVectorResult,
                   float minimumLengthSquared);

bool NearlyEqual(float value, float reference);

}  // namespace GmMath
