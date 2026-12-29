#include "engine/core/gm_types.h"

unsigned long GmRectAligned::IsInside(const GmVec2 &point) const {
    return minX < point.x && point.x < maxX &&
           minY < point.y && point.y < maxY;
}
