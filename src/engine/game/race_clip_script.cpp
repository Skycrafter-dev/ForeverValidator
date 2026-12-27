#include "engine/game/race_clip_script.h"

#include <array>

namespace {

using namespace race_clip_scripts;

// Reads a script from its start to its end, whatever its conditions say.
class Check {
public:
    explicit Check(const std::vector<std::uint8_t> &script) {
        reader_.bytes = script.data();
        reader_.size = static_cast<std::uint32_t>(script.size());
    }

    ClipScriptSupport Run() {
        while (reader_.good && reader_.at < reader_.size) {
            if (!Instructions()) return ClipScriptSupport::NotSimulated;
        }
        return !reader_.good       ? ClipScriptSupport::NotSimulated
               : dependsOnPlayer_ ? ClipScriptSupport::DependsOnPlayer
                                  : ClipScriptSupport::Simulated;
    }

private:
    bool Instructions() {
        switch (reader_.Next()) {
        case Declare: {
            if (reader_.Next() > Float) return false;
            const bool known = Operand();
            return Add(known);
        }
        case DeclareFromCall: {
            if (reader_.Next() > Float) return false;
            const std::uint32_t function = reader_.Next();
            // Often declared without being used.
            if (function == MouseX || function == MouseY) return Add(false);
            return Function(function) && Add(true);
        }
        case Call: return Function(reader_.Next());
        case IfValues:
            reader_.Next();
            Use(Operand());
            Use(Operand());
            ++depth_;
            return true;
        case Assign:
            reader_.Next();
            Use(Operand());
            Use(Operand());
            return true;
        case EndBlock: {
            const std::uint32_t going = reader_.Next();
            if (going > 1u || going > count_) return false;
            count_ -= going;
            if (depth_ != 0u) --depth_;
            return true;
        }
        case Return: return true;
        // In a block that is left out the mod does not read these two as it
        // wrote them.
        case AssignFromCall:
            if (depth_ != 0u) return false;
            reader_.Next();
            Use(Operand());
            return Function(reader_.Next());
        case IfCalls:
            if (depth_++ != 0u) return false;
            reader_.Next();
            for (int side = 0; side < 2; ++side) {
                if (reader_.Next() == 0u) {
                    Use(Operand());
                } else if (!Function(reader_.Next())) {
                    return false;
                }
            }
            return true;
        default: return false;
        }
    }

    void Use(bool known) { dependsOnPlayer_ = dependsOnPlayer_ || !known; }

    bool Add(bool known) {
        if (count_ == known_.size()) return false;
        known_[count_++] = known;
        return true;
    }

    // Whether what it stands for is known.
    bool Operand() {
        const std::uint32_t written = reader_.Next();
        if (written != Variable) {
            static_cast<void>(reader_.Constant(written));
            return true;
        }
        const std::uint32_t number = reader_.Number();
        if (number >= count_) {
            reader_.good = false;
            return true;
        }
        return known_[number];
    }

    bool Function(std::uint32_t function) {
        const std::uint32_t arguments = ArgumentCount(function);
        if (arguments == NotSimulated) return false;
        // The counter goes up with every picture the player's game draws.
        Use(function != MouseX && function != MouseY &&
            function != DisplayDistance);
        if (arguments != 0u) Use(Operand());
        return true;
    }

    Reader reader_{};
    std::array<bool, MaximumVariables> known_{};
    std::uint32_t count_ = 0u;
    std::uint32_t depth_ = 0u;
    bool dependsOnPlayer_ = false;
};

}  // namespace

ClipScriptSupport CheckClipScript(const std::vector<std::uint8_t> &script) {
    if (script.empty() || script.size() > MaximumBytes) {
        return ClipScriptSupport::NotSimulated;
    }
    return Check(script).Run();
}

bool ClipScriptAsksForDistance(const std::vector<std::uint8_t> &script) {
    // Any byte with the function's number will do: counting costs little.
    for (const std::uint8_t byte : script) {
        if (byte == DisplayDistance) return true;
    }
    return false;
}
