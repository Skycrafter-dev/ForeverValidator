#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_IMAGE_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_IMAGE_H

#include <cstdint>
#include <string>
#include <vector>

#include "engine/scripts/script_digest.h"
#include "engine/scripts/script_program.h"

namespace forevervalidator::scripts {

// Holds what a ScriptProgram points to.
struct ScriptImage {
    std::vector<ScriptOp> code;
    std::vector<ScriptFunction> functions;
    std::vector<ScriptObjectLife> lives;
    std::vector<ScriptGuard> guards;
    std::vector<std::int32_t> variables;
    std::vector<ScriptType> types;
    std::vector<ScriptClassInfo> classes;
    std::vector<ScriptMember> members;
    std::vector<ScriptInterface> interfaces;
    std::vector<std::uint32_t> virtualFunctions;
    std::vector<ScriptModuleInfo> modules;
    std::vector<std::uint32_t> initialisers;
    std::vector<std::uint32_t> constants;
    // DigestScripts; a start for each function, 0 where there is none.
    std::vector<ScriptDigestOp> digest;
    std::vector<std::uint32_t> digestStarts;
    std::uint32_t mainModule = ScriptModuleInfo::None;
    std::uint32_t globalWords = 0u;
    std::uint32_t memoryWords = 0u;
    std::uint32_t stackWords = 0u;

    ScriptProgram View() const {
        ScriptProgram view;
        view.code = code.data();
        view.functions = functions.data();
        view.lives = lives.data();
        view.guards = guards.data();
        view.variables = variables.data();
        view.types = types.data();
        view.classes = classes.data();
        view.members = members.data();
        view.interfaces = interfaces.data();
        view.virtualFunctions = virtualFunctions.data();
        view.modules = modules.data();
        view.initialisers = initialisers.data();
        view.constants = constants.data();
        view.constantWords = static_cast<std::uint32_t>(constants.size());
        view.codeSize = static_cast<std::uint32_t>(code.size());
        view.functionCount = static_cast<std::uint32_t>(functions.size());
        view.classCount = static_cast<std::uint32_t>(classes.size());
        view.moduleCount = static_cast<std::uint32_t>(modules.size());
        view.digest = digest.data();
        view.digestStarts = digestStarts.empty() ? nullptr : digestStarts.data();
        view.mainModule = mainModule;
        view.globalWords = globalWords;
        view.memoryWords = memoryWords;
        view.stackWords = stackWords;
        return view;
    }
};

// Adds a text, UTF-16 with the low byte first, to the constants and returns its
// address.
inline std::uint32_t AddScriptText(ScriptImage &image, const std::string &utf16) {
    std::vector<std::uint32_t> &words = image.constants;
    const std::uint32_t address =
            ConstantBase + static_cast<std::uint32_t>(words.size()) * 4u;
    const std::uint32_t length =
            static_cast<std::uint32_t>(utf16.size() / 2u);
    words.push_back(length);
    words.push_back(length == 0u ? 0u : address + 8u);
    for (std::uint32_t index = 0u; index < length; ++index) {
        const std::uint32_t letter =
                static_cast<std::uint8_t>(utf16[index * 2u]) |
                static_cast<std::uint32_t>(
                        static_cast<std::uint8_t>(utf16[index * 2u + 1u]))
                        << 8u;
        if ((index & 1u) == 0u) {
            words.push_back(letter);
        } else {
            words.back() |= letter << 16u;
        }
    }
    return address;
}

}  // namespace forevervalidator::scripts

#endif
