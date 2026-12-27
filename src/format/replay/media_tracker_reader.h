#ifndef TMNF_MEDIA_TRACKER_READER_H
#define TMNF_MEDIA_TRACKER_READER_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "engine/game/tmunlimiter_scripts.h"

// The MediaTracker clips of a map, as far as scripts can see them.

struct MediaTrackerClips {
    std::vector<TMUnlimiterMediaClip> intro;    // one or none
    std::vector<TMUnlimiterMediaClip> race;
    std::vector<TMUnlimiterMediaClip> endRace;
    std::vector<TMUnlimiterMediaClip> global;   // one or none
};

// Reads from the chunk with the map's clips on, at `offset` of its body.
// `isExternal` says which node numbers belong to other files. False if the
// clips are damaged or hold something the game cannot save.
bool ReadMediaTracker(
        const std::uint8_t *body, std::size_t size, std::size_t offset,
        const std::function<bool(std::uint32_t node)> &isExternal,
        MediaTrackerClips *out);

#endif
