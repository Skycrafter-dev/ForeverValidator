#ifndef FOREVERVALIDATOR_FORMAT_SCRIPTS_SCRIPT_LINKER_H
#define FOREVERVALIDATOR_FORMAT_SCRIPTS_SCRIPT_LINKER_H

#include <string>
#include <vector>

#include "engine/scripts/script_image.h"
#include "engine/scripts/script_interface.h"
#include "format/scripts/script_module.h"

namespace forevervalidator::scripts {

struct LinkedModule {
    const ScriptModule *code = nullptr;
    // Its functions are the events of the race.
    bool main = false;
};

struct LinkedScripts {
    ScriptImage image;
    // What the scripts use of the mod's functions, and of its objects'
    // properties as "type.name".
    std::vector<HostFunction> functions;
    std::vector<std::string> properties;
    // The number of each module's first function.
    std::vector<std::uint32_t> firstFunctions;
    // The class of the game's curves, None if the scripts use none.
    std::uint32_t curveClass = ScriptClassInfo::None;
};

// Makes one program of a map's scripts, in which nothing points outside. The
// result has no memory sizes yet. False, with the reason, if the scripts need
// something that is not known here or are damaged.
bool LinkScripts(const std::vector<LinkedModule> &modules, LinkedScripts *out,
                 std::string *problem);

}  // namespace forevervalidator::scripts

#endif
