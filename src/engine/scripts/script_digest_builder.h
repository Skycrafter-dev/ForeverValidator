#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_DIGEST_BUILDER_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_DIGEST_BUILDER_H

#include <cstdint>
#include <vector>

#include "engine/scripts/script_image.h"

namespace forevervalidator::scripts {

// Fills the image's digests for the functions that the game calls. race: the
// address that an event gets first. Scripts write their own variables only, the
// first ownWords of the race's variables; what else they write, and whatever
// counts references, is left to the machine.
void DigestScripts(ScriptImage &image, const std::vector<std::uint32_t> &events,
                   std::uint32_t race, std::uint32_t ownWords);

}  // namespace forevervalidator::scripts

#endif
