#ifndef TMNF_TMUNLIMITER_DECORATION_H
#define TMNF_TMUNLIMITER_DECORATION_H

#include <string_view>

#include "engine/game/tmunlimiter_map.h"
class StaticSceneModelCollection;

// Removes, moves and scales the parts of the scenery around the map as a map
// made with TMUnlimiter asks. False when there is no memory for it.
bool ApplyTMUnlimiterDecoration(const TMUnlimiterMapSettings &settings,
                                std::string_view decorationEnvironment,
                                StaticSceneModelCollection *models);

#endif
