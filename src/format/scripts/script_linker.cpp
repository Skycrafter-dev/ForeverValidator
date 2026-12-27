#include "format/scripts/script_linker.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "engine/scripts/script_facts.h"
#include "engine/scripts/script_host_address.h"
#include "engine/scripts/script_memory.h"

namespace forevervalidator::scripts {
namespace {

constexpr int Called = 0x7fff;

struct InstructionInfo {
    std::uint8_t places = 0u;
    int stack = 0;
};

constexpr std::array<InstructionInfo, 256> InstructionTable() {
    std::array<InstructionInfo, 256> table{};
#define FV_SCRIPT_INFO(number, name, operands, places, stack) \
    table[number] = {places, stack};
    FOREVERVALIDATOR_SCRIPT_INSTRUCTIONS(FV_SCRIPT_INFO)
#undef FV_SCRIPT_INFO
    return table;
}

constexpr std::array<InstructionInfo, 256> Instructions = InstructionTable();

struct TypeInfo {
    ScriptTypeKind kind;
    std::uint32_t bytes;
    bool inside;
};

const TypeInfo *HostType(const std::string &name) {
    static const std::unordered_map<std::string_view, TypeInfo> types = {
#define FV_SCRIPT_TYPE(name, kind, bytes, inside) \
    {name, {ScriptTypeKind::kind, bytes, inside}},
            FOREVERVALIDATOR_SCRIPT_TYPES(FV_SCRIPT_TYPE)
#undef FV_SCRIPT_TYPE
    };
    const auto found = types.find(name);
    return found == types.end() ? nullptr : &found->second;
}

bool HoldsOnlyFloats(const std::string &name) {
    return name == "Vec2" || name == "Vec3" || name == "Mat3" ||
           name == "Iso4" || name == "Quat" || name == "Color";
}

const HostFunction *FindHostFunction(const std::string &declaration) {
    static const std::unordered_map<std::string_view, HostFunction> functions =
            {
#define FV_SCRIPT_FUNCTION(name, declaration) \
    {declaration, HostFunction::name},
                    FOREVERVALIDATOR_SCRIPT_FUNCTIONS(FV_SCRIPT_FUNCTION)
#undef FV_SCRIPT_FUNCTION
            };
    const auto found = functions.find(declaration);
    return found == functions.end() ? nullptr : &found->second;
}

const std::uint32_t *HostProperty(const std::string &name) {
    static const std::unordered_map<std::string, std::uint32_t> properties = {
#define FV_SCRIPT_PROPERTY(type, name, offset) {type "." name, offset},
            FOREVERVALIDATOR_SCRIPT_PROPERTIES(FV_SCRIPT_PROPERTY)
#undef FV_SCRIPT_PROPERTY
    };
    const auto found = properties.find(name);
    return found == properties.end() ? nullptr : &found->second;
}

constexpr std::pair<ScriptEvent, std::string_view> EventDeclarations[] = {
        {ScriptEvent::GetStartBlock,
         "GameBlock getStartBlock(GameChallenge)"},
        {ScriptEvent::Tick, "void onTick(TrackManiaRace)"},
        {ScriptEvent::BindInput,
         "bool onBindInputEvent(TrackManiaRace,BindInputEvent,uint)"},
        {ScriptEvent::VehicleInput,
         "void onVehicleInputEvent(TrackManiaRace,VehicleInputEvent,uint)"},
        {ScriptEvent::VehicleCollision,
         "bool onVehicleCollision(TrackManiaRace,PhysicalContact)"},
        {ScriptEvent::Chat,
         "void onChat(TrackManiaRace,TrackManiaPlayer,string)"},
        {ScriptEvent::Start, "void onStart(TrackManiaRace)"},
        {ScriptEvent::CheckPoint,
         "void onCheckPoint(TrackManiaRace,GameBlock)"},
        {ScriptEvent::Lap, "void onLap(TrackManiaRace,GameBlock)"},
        {ScriptEvent::Finish, "void onFinish(TrackManiaRace,GameBlock)"},
        {ScriptEvent::TunnelData,
         "void onTunnelDataReceived(TrackManiaRace,ReadableStream)"},
        {ScriptEvent::Frame, "void onFrame(TrackManiaRace,GameCamVal)"},
        {ScriptEvent::ParameterSet, "void onParameterSetCall(TrackManiaRace)"},
        {ScriptEvent::TriggerCondition,
         "bool onTriggerGroupCondition(TrackManiaRace,TriggerGroup,GameBlock)"},
        {ScriptEvent::TriggerEnter,
         "void onTriggerGroupEnter(TrackManiaRace,TriggerGroup,GameBlock)"},
        {ScriptEvent::TriggerInside,
         "void onTriggerGroupInside(TrackManiaRace,TriggerGroup,GameBlock)"},
        {ScriptEvent::TriggerLeave,
         "void onTriggerGroupLeave(TrackManiaRace,TriggerGroup)"},
};

bool IsWide(const DataType &type) {
    return !type.reference && !type.handle &&
           (type.token == Token::Int64 || type.token == Token::UInt64 ||
            type.token == Token::Double);
}

const char *NameOf(Token token) {
    switch (token) {
    case Token::Bool: return "bool";
    case Token::Int: return "int";
    case Token::Int8: return "int8";
    case Token::Int16: return "int16";
    case Token::Int64: return "int64";
    case Token::UInt: return "uint";
    case Token::UInt8: return "uint8";
    case Token::UInt16: return "uint16";
    case Token::UInt64: return "uint64";
    case Token::Float: return "float";
    case Token::Double: return "double";
    case Token::Void: return "void";
    default: return "?";
    }
}

// A map whose scripts are larger is refused instead of filling the memory of
// a graphics card.
constexpr std::size_t MaximumWords = std::size_t{1} << 26u;

class Linker {
public:
    Linker(const std::vector<LinkedModule> &modules, LinkedScripts &out)
        : modules_(modules), out_(out), image_(out.image) {}

    bool Run() {
        for (const LinkedModule &module : modules_) {
            out_.firstFunctions.push_back(functions_);
            Place(*module.code);
        }
        for (std::uint32_t index = 0u; index < modules_.size() && Good();
             ++index) {
            module_ = modules_[index].code;
            number_ = index;
            Module(modules_[index].main);
        }
        if (out_.curveClass != ScriptClassInfo::None) {
            image_.classes.push_back(curve_);
        }
        if (image_.code.size() > MaximumWords ||
            image_.constants.size() > MaximumWords ||
            image_.globalWords > MaximumWords) {
            Fail("scripts are too large");
        }
        return Good();
    }

    const std::string &Problem() const { return problem_; }

private:
    // Where a module's functions, classes and variables begin.
    struct Begin {
        std::uint32_t function = 0u;
        std::uint32_t scriptClass = 0u;
        std::uint32_t global = 0u;
    };

    // What a `used` function turned out to be.
    struct Target {
        bool ofHost = false;
        HostFunction host = HostFunction::Count;
        std::int32_t function = -1;
    };

    bool Good() const { return problem_.empty(); }
    void Fail(const std::string &problem) {
        if (problem_.empty()) problem_ = problem;
    }

    void Place(const ScriptModule &module) {
        begins_.push_back({functions_, classes_, image_.globalWords});
        functions_ += static_cast<std::uint32_t>(module.functions.size());
        classes_ += static_cast<std::uint32_t>(module.classes.size());
        for (const ScriptModule::Global &global : module.globals) {
            image_.globalWords += IsWide(global.type) ? 2u : 1u;
        }
    }

    // ---- Types -----------------------------------------------------------

    std::uint32_t Intern(ScriptTypeKind kind, std::uint32_t bytes,
                         std::uint32_t element = 0u,
                         ScriptNumber number = ScriptNumber::Whole,
                         const std::string &name = {}) {
        const std::uint32_t text = name.empty() ? 0u : NameText(name);
        for (std::uint32_t index = 0u; index < image_.types.size(); ++index) {
            const ScriptType &type = image_.types[index];
            if (type.kind == kind && type.bytes == bytes &&
                type.element == element && type.number == number &&
                type.name == text) {
                return index;
            }
        }
        image_.types.push_back({kind, bytes, element, number, text});
        return static_cast<std::uint32_t>(image_.types.size() - 1u);
    }

    // The game's curve is an object like those of the scripts' classes. Its
    // class comes behind all of theirs.
    std::uint32_t Curve() {
        if (out_.curveClass == ScriptClassInfo::None) {
            out_.curveClass = classes_;
            const std::uint32_t pair = Intern(ScriptTypeKind::Plain, 8u, 0u,
                                              ScriptNumber::Real);
            curve_.bytes = curve_object::Bytes;
            curve_.firstMember =
                    static_cast<std::uint32_t>(image_.members.size());
            curve_.memberCount = 1u;
            image_.members.push_back(
                    {curve_object::Pairs,
                     Intern(ScriptTypeKind::List, 12u, pair), true});
        }
        return Intern(ScriptTypeKind::Object, 4u, out_.curveClass);
    }

    std::uint32_t NameText(const std::string &name) {
        const auto found = names_.find(name);
        if (found != names_.end()) return found->second;
        std::string wide;
        for (const char letter : name) wide += {letter, '\0'};
        return names_[name] = AddScriptText(image_, wide);
    }

    static ScriptNumber NumberOf(Token token) {
        return token == Token::Float    ? ScriptNumber::Real
               : token == Token::Double ? ScriptNumber::Wide
                                        : ScriptNumber::Whole;
    }

    // As the scripts' compiler writes a type.
    std::string Written(const DataType &type) const {
        if (type.token != Token::Named) return NameOf(type.token);
        if (type.type < 0) return "?";
        return module_->types[type.type].name + (type.handle ? "@" : "");
    }

    std::int32_t ClassOf(std::int32_t type) const {
        if (type < 0) return -1;
        const TypeName &name = module_->types[type];
        if (name.kind != TypeName::Kind::Named) return -1;
        for (std::size_t index = 0u; index < module_->classes.size();
             ++index) {
            if (module_->classes[index].name == name.name &&
                module_->classes[index].nameSpace == name.nameSpace) {
                return static_cast<std::int32_t>(index);
            }
        }
        return -1;
    }

    bool IsFunctionType(const TypeName &name) const {
        if (name.kind == TypeName::Kind::FunctionObject ||
            name.kind == TypeName::Kind::FunctionOfClass) {
            return true;
        }
        for (const std::int32_t index : module_->functionTypes) {
            const Signature &signature =
                    module_->functions[index].signature;
            if (signature.name == name.name &&
                signature.nameSpace == name.nameSpace) {
                return true;
            }
        }
        return false;
    }

    // Of ScriptModule::types. An object, not a handle to it.
    std::uint32_t Named(std::int32_t type) {
        if (type < 0) {
            Fail("a type is missing");
            return 0u;
        }
        const TypeName &name = module_->types[type];
        const std::int32_t scriptClass = ClassOf(type);
        if (scriptClass >= 0) {
            return Intern(ScriptTypeKind::Object, 4u,
                          begins_[number_].scriptClass +
                                  static_cast<std::uint32_t>(scriptClass));
        }
        if (name.kind == TypeName::Kind::ScriptObject || IsFunctionType(name)) {
            return Intern(ScriptTypeKind::Host, 4u);
        }
        if (name.kind == TypeName::Kind::List) {
            const std::uint32_t list = Named(name.inner);
            if (!Good()) return 0u;
            if (image_.types[list].kind != ScriptTypeKind::List) {
                Fail("values in { } for " + name.name);
                return 0u;
            }
            return Intern(ScriptTypeKind::Values, 4u,
                          image_.types[list].element);
        }
        if (name.kind == TypeName::Kind::Template) {
            if (name.name != "array" || name.arguments.size() != 1u) {
                Fail("type " + name.name);
                return 0u;
            }
            const std::uint32_t element = TypeOf(name.arguments[0]);
            if (!Good()) return 0u;
            const ScriptTypeKind kind = image_.types[element].kind;
            if (kind == ScriptTypeKind::List ||
                kind == ScriptTypeKind::Values ||
                kind == ScriptTypeKind::Stream) {
                Fail("array of arrays");
                return 0u;
            }
            return Intern(ScriptTypeKind::List, 12u, element,
                          ScriptNumber::Whole,
                          "array<" + Written(name.arguments[0]) + ">");
        }
        if (name.kind == TypeName::Kind::TemplateSubType) {
            return Intern(ScriptTypeKind::Plain, 4u);
        }
        for (const ScriptModule::Enumeration &one : module_->enumerations) {
            if (one.name == name.name && one.nameSpace == name.nameSpace) {
                return Intern(ScriptTypeKind::Plain, 4u);
            }
        }
        for (const ScriptModule::Alias &one : module_->aliases) {
            if (one.name == name.name && one.nameSpace == name.nameSpace) {
                return Intern(ScriptTypeKind::Plain, SizeOf(one.token));
            }
        }
        const TypeInfo *host = HostType(name.name);
        if (host == nullptr) {
            Fail("type " + name.name);
            return 0u;
        }
        if (host->kind == ScriptTypeKind::Object) return Curve();
        return Intern(host->kind, host->bytes, 0u,
                      HoldsOnlyFloats(name.name) ? ScriptNumber::Real
                                                 : ScriptNumber::Whole);
    }

    static std::uint32_t SizeOf(Token token) {
        switch (token) {
        case Token::Bool:
        case Token::Int8:
        case Token::UInt8: return 1u;
        case Token::Int16:
        case Token::UInt16: return 2u;
        case Token::Int64:
        case Token::UInt64:
        case Token::Double: return 8u;
        default: return 4u;
        }
    }

    std::uint32_t TypeOf(const DataType &type) {
        if (type.token != Token::Named) {
            return Intern(ScriptTypeKind::Plain, SizeOf(type.token), 0u,
                          NumberOf(type.token));
        }
        const std::uint32_t named = Named(type.type);
        if (!Good() || !type.handle) return named;
        const ScriptType &object = image_.types[named];
        return object.kind == ScriptTypeKind::Object
                       ? Intern(ScriptTypeKind::Handle, 4u, object.element)
                       : Intern(ScriptTypeKind::Host, 4u);
    }

    // Whether a function returns it in a place that the caller gives.
    bool ReturnedInPlace(const DataType &type) {
        if (type.token != Token::Named || type.handle || type.reference) {
            return false;
        }
        const ScriptTypeKind kind = image_.types[Named(type.type)].kind;
        return kind == ScriptTypeKind::Text || kind == ScriptTypeKind::List ||
               kind == ScriptTypeKind::Stream ||
               (kind == ScriptTypeKind::Plain && !IsNumber(type));
    }

    // Of a type that an instruction takes by value: a number with a name.
    bool IsNumber(const DataType &type) const {
        if (type.token != Token::Named) return true;
        if (type.type < 0) return false;
        const TypeName &name = module_->types[type.type];
        if (name.kind != TypeName::Kind::Named) return false;
        for (const ScriptModule::Enumeration &one : module_->enumerations) {
            if (one.name == name.name && one.nameSpace == name.nameSpace) {
                return true;
            }
        }
        for (const ScriptModule::Alias &one : module_->aliases) {
            if (one.name == name.name && one.nameSpace == name.nameSpace) {
                return true;
            }
        }
        const TypeInfo *host = HostType(name.name);
        return host != nullptr && host->kind == ScriptTypeKind::Plain &&
               host->bytes == 4u;
    }

    std::uint32_t ArgumentWords(const Signature &signature) {
        std::uint32_t words = signature.object >= 0 ? 1u : 0u;
        if (ReturnedInPlace(signature.returns)) ++words;
        for (const DataType &type : signature.parameters) {
            words += IsWide(type) || type.token == Token::AnyType ? 2u : 1u;
        }
        return words;
    }

    // Words that an object of a script takes where it is not behind a pointer.
    std::uint32_t WordsOf(const DataType &type) {
        if (type.handle || type.token != Token::Named) return 1u;
        const std::uint32_t index = Named(type.type);
        if (!Good()) return 1u;
        const ScriptType &kind = image_.types[index];
        return kind.kind == ScriptTypeKind::Object ||
                               kind.kind == ScriptTypeKind::Host
                       ? 1u
                       : (kind.bytes + 3u) / 4u;
    }

    // ---- What a module calls ---------------------------------------------

    std::string TypeText(const DataType &type) const {
        if (type.token != Token::Named) return NameOf(type.token);
        if (type.type < 0) return "?";
        const TypeName &name = module_->types[type.type];
        if (name.kind == TypeName::Kind::Template) {
            std::string text = name.name + "<";
            for (const DataType &argument : name.arguments) {
                if (text.back() != '<') text += ",";
                text += TypeText(argument);
            }
            return text + ">";
        }
        return name.name;
    }

    std::string Parameters(const Signature &signature) const {
        std::string text = "(";
        for (const DataType &type : signature.parameters) {
            if (text.size() > 1u) text += ",";
            text += TypeText(type);
        }
        return text + ")";
    }

    bool Same(const DataType &left, const DataType &right) const {
        return left.token == right.token && left.handle == right.handle &&
               left.handleToConst == right.handleToConst &&
               left.reference == right.reference &&
               left.readOnly == right.readOnly &&
               (left.type == right.type || TypeText(left) == TypeText(right));
    }

    bool Same(const Signature &left, const Signature &right) const {
        if (left.name != right.name || left.nameSpace != right.nameSpace ||
            left.readOnly != right.readOnly ||
            (left.object < 0) != (right.object < 0) ||
            left.parameters.size() != right.parameters.size() ||
            left.modifiers != right.modifiers ||
            !Same(left.returns, right.returns)) {
            return false;
        }
        if (left.object >= 0 && ClassOf(left.object) != ClassOf(right.object)) {
            return false;
        }
        for (std::size_t index = 0u; index < left.parameters.size();
             ++index) {
            if (!Same(left.parameters[index], right.parameters[index])) {
                return false;
            }
        }
        return true;
    }

    Target Resolve(const ScriptModule::UsedFunction &used) {
        Target target;
        const Signature &signature = used.signature;
        if (used.origin == 'n') return target;
        if (used.origin != 'a') {
            for (std::size_t index = 0u; index < module_->functions.size();
                 ++index) {
                const Function &function = module_->functions[index];
                if (function.signature.kind == signature.kind &&
                    Same(function.signature, signature)) {
                    target.function = static_cast<std::int32_t>(index);
                    return target;
                }
            }
            Fail("function " + signature.name);
            return target;
        }
        target.ofHost = true;
        std::string owner = signature.nameSpace;
        if (signature.object >= 0) {
            owner = module_->types[signature.object].name;
        } else if (signature.name == "$beh3" && signature.returns.type >= 0) {
            // What makes an object is only known by the object.
            owner = module_->types[signature.returns.type].name;
        }
        std::string declaration = owner + "." + signature.name;
        if (signature.object >= 0 && owner == "array") {
            if (signature.name != "find") {
                declaration +=
                        "/" + std::to_string(signature.parameters.size());
            }
        } else {
            declaration += Parameters(signature);
        }
        const HostFunction *found = FindHostFunction(declaration);
        if (found == nullptr) {
            Fail("function " + declaration);
            return target;
        }
        target.host = *found;
        if (std::find(out_.functions.begin(), out_.functions.end(), *found) ==
            out_.functions.end()) {
            out_.functions.push_back(*found);
        }
        return target;
    }

    std::uint32_t GlobalAddress(const ScriptModule::UsedGlobal &used) {
        if (used.ofModule) {
            std::uint32_t word = begins_[number_].global;
            for (const ScriptModule::Global &global : module_->globals) {
                if (global.name == used.name &&
                    global.nameSpace == used.nameSpace) {
                    return ScriptMemory::Address(ScriptMemory::HeaderWords +
                                                 word);
                }
                word += IsWide(global.type) ? 2u : 1u;
            }
        }
        struct Constant {
            const char *name;
            std::uint64_t bits;
        };
        constexpr Constant constants[] = {
                {"PI", 0x400921fb54442d18u},
                {"INT32_MIN", 0x80000000u},
                {"INT32_MAX", 0x7fffffffu},
                {"INT64_MIN", 0x8000000000000000u},
                {"INT64_MAX", 0x7fffffffffffffffu},
                {"UINT32_MAX", 0xffffffffu},
                {"UINT64_MAX", 0xffffffffffffffffu},
                {"console", HostAddress(HostObject::Console)},
        };
        for (const Constant &constant : constants) {
            if (used.ofModule || used.name != constant.name) continue;
            const std::uint32_t address = ConstantAddress();
            image_.constants.push_back(
                    static_cast<std::uint32_t>(constant.bits));
            image_.constants.push_back(
                    static_cast<std::uint32_t>(constant.bits >> 32u));
            return address;
        }
        Fail("variable " + used.name);
        return 0u;
    }

    std::uint32_t ConstantAddress() const {
        return ConstantBase +
               static_cast<std::uint32_t>(image_.constants.size()) * 4u;
    }

    // ---- Classes ---------------------------------------------------------

    struct Layout {
        std::vector<std::uint32_t> offsets;  // of ScriptClass::properties
        std::vector<ScriptMember> members;
        std::uint32_t bytes = 0u;
    };

    // Whether an object holds a value by itself.
    bool Inside(const DataType &type) {
        if (type.token != Token::Named || type.handle) return true;
        const std::uint32_t index = Named(type.type);
        if (!Good()) return true;
        const ScriptTypeKind kind = image_.types[index].kind;
        if (kind == ScriptTypeKind::Host) return true;
        if (kind != ScriptTypeKind::Plain) return false;
        const TypeInfo *host =
                HostType(module_->types[type.type].name);
        return host == nullptr || host->inside;
    }

    Layout LayoutOf(const ScriptClass &scriptClass) {
        constexpr std::uint32_t header = 8u;
        Layout layout;
        layout.bytes = header;
        for (const ScriptClass::Property &property : scriptClass.properties) {
            const std::uint32_t index = TypeOf(property.type);
            if (!Good()) break;
            const ScriptType &type = image_.types[index];
            const bool inside = Inside(property.type);
            const std::uint32_t bytes = inside ? type.bytes : 4u;
            const std::uint32_t align = bytes >= 4u ? 4u : bytes;
            layout.bytes = (layout.bytes + align - 1u) / align * align;
            layout.offsets.push_back(layout.bytes);
            if (!inside || type.kind == ScriptTypeKind::Handle) {
                layout.members.push_back({layout.bytes, index, !inside});
            }
            layout.bytes += bytes;
        }
        layout.bytes = (layout.bytes + 3u) / 4u * 4u;
        return layout;
    }

    void Classes() {
        layouts_.clear();
        for (const ScriptClass &scriptClass : module_->classes) {
            ScriptClassInfo info;
            Layout layout;
            if (!scriptClass.isInterface()) {
                layout = LayoutOf(scriptClass);
                if (scriptClass.destructor >= 0) {
                    Fail("destructor of class " + scriptClass.name);
                }
            }
            if (!Good()) return;
            info.bytes = layout.bytes;
            const std::int32_t base = ClassOf(scriptClass.base);
            if (base >= 0) {
                info.base = begins_[number_].scriptClass +
                            static_cast<std::uint32_t>(base);
            }
            info.firstMember =
                    static_cast<std::uint32_t>(image_.members.size());
            info.memberCount =
                    static_cast<std::uint32_t>(layout.members.size());
            image_.members.insert(image_.members.end(),
                                  layout.members.begin(),
                                  layout.members.end());
            info.firstVirtual =
                    static_cast<std::uint32_t>(image_.virtualFunctions.size());
            info.virtualCount = static_cast<std::uint32_t>(
                    scriptClass.virtualFunctions.size());
            for (const std::int32_t function : scriptClass.virtualFunctions) {
                if (function < 0 || !module_->functions[function].hasCode) {
                    Fail("methods of class " + scriptClass.name);
                    return;
                }
                image_.virtualFunctions.push_back(FunctionNumber(function));
            }
            info.firstInterface =
                    static_cast<std::uint32_t>(image_.interfaces.size());
            info.interfaceCount = static_cast<std::uint32_t>(
                    scriptClass.interfaces.size());
            for (const ScriptClass::Interface &one : scriptClass.interfaces) {
                const std::int32_t number = ClassOf(one.type);
                if (number < 0) {
                    Fail("interfaces of class " + scriptClass.name);
                    return;
                }
                image_.interfaces.push_back(
                        {begins_[number_].scriptClass +
                                 static_cast<std::uint32_t>(number),
                         one.firstVirtual});
            }
            image_.classes.push_back(info);
            layouts_.push_back(std::move(layout));
        }
        CheckDepth();
    }

    // Objects may hold objects only as deep as the engines can create them.
    void CheckDepth() {
        const std::uint32_t first = begins_[number_].scriptClass;
        for (std::uint32_t index = 0u; index < module_->classes.size();
             ++index) {
            if (Depth(first + index, 0) > MaximumScriptDepth) {
                Fail("objects inside objects of class " +
                     module_->classes[index].name);
                return;
            }
        }
    }

    int Depth(std::uint32_t scriptClass, int above) const {
        if (above > MaximumScriptDepth || scriptClass == out_.curveClass) {
            return above;
        }
        const ScriptClassInfo &info = image_.classes[scriptClass];
        int deepest = above;
        for (std::uint32_t index = 0u; index < info.memberCount; ++index) {
            const ScriptMember &member =
                    image_.members[info.firstMember + index];
            if (!member.apart) continue;
            const ScriptType *type = &image_.types[member.type];
            int depth = above + 1;
            if (type->kind == ScriptTypeKind::List) {
                type = &image_.types[type->element];
                ++depth;
            }
            if (type->kind == ScriptTypeKind::Object) {
                depth = Depth(type->element, depth);
            }
            deepest = std::max(deepest, depth);
        }
        return deepest;
    }

    std::uint32_t FunctionNumber(std::int32_t function) const {
        return begins_[number_].function +
               static_cast<std::uint32_t>(function);
    }

    std::uint32_t PropertyOffset(std::uint32_t index) {
        if (index >= module_->usedProperties.size()) {
            Fail("a property is missing");
            return 0u;
        }
        const ScriptModule::UsedProperty &used =
                module_->usedProperties[index];
        const std::int32_t scriptClass = ClassOf(used.object);
        if (scriptClass >= 0) {
            const ScriptClass &owner = module_->classes[scriptClass];
            for (std::size_t one = 0u; one < owner.properties.size(); ++one) {
                if (owner.properties[one].name == used.name) {
                    return layouts_[scriptClass].offsets[one];
                }
            }
        } else if (used.object >= 0) {
            const std::string name =
                    module_->types[used.object].name + "." + used.name;
            const std::uint32_t *offset = HostProperty(name);
            if (offset != nullptr) {
                if (std::find(out_.properties.begin(), out_.properties.end(),
                              name) == out_.properties.end()) {
                    out_.properties.push_back(name);
                }
                return *offset;
            }
        }
        Fail("property " + used.name);
        return 0u;
    }

    // Of a pointer the mod goes through to reach a property of an object of
    // the game. A handle as the property would look the same.
    bool Behind(const ScriptModule::UsedProperty &used) const {
        if (used.object < 0 || ClassOf(used.object) >= 0) return false;
        const std::string &type = module_->types[used.object].name;
        return type == "VehicleCar" || type == "TrackManiaPlayer" ||
               type == "TrackManiaLocalPlayer" || type == "GameBlock" ||
               type == "PickerGame" || type == "PickerCustom";
    }

    // ---- Modules ---------------------------------------------------------

    void Module(bool main) {
        strings_.clear();
        for (const std::string &text : module_->strings) {
            strings_.push_back(AddScriptText(image_, text));
        }
        globals_.clear();
        for (const ScriptModule::UsedGlobal &used : module_->usedGlobals) {
            globals_.push_back(GlobalAddress(used));
        }
        targets_.clear();
        for (const ScriptModule::UsedFunction &used : module_->usedFunctions) {
            targets_.push_back(Resolve(used));
        }
        if (Good()) Classes();
        for (std::size_t index = 0u;
             index < module_->functions.size() && Good(); ++index) {
            Link(module_->functions[index]);
            if (!Good()) {
                problem_ += " in " + module_->functions[index].signature.name;
            }
        }
        if (!Good()) return;
        ScriptModuleInfo info;
        info.firstInitialiser =
                static_cast<std::uint32_t>(image_.initialisers.size());
        for (const ScriptModule::Global &global : module_->globals) {
            if (global.initialiser < 0) continue;
            image_.initialisers.push_back(FunctionNumber(global.initialiser));
            ++info.initialiserCount;
        }
        for (std::uint32_t &event : info.events) {
            event = ScriptModuleInfo::None;
        }
        for (const std::int32_t index : module_->globalFunctions) {
            const Signature &signature = module_->functions[index].signature;
            if (!signature.nameSpace.empty()) continue;
            const std::string declaration = TypeText(signature.returns) + " " +
                                            signature.name +
                                            Parameters(signature);
            for (const auto &[event, wanted] : EventDeclarations) {
                if (declaration == wanted) {
                    info.events[static_cast<std::uint32_t>(event)] =
                            FunctionNumber(index);
                }
            }
        }
        if (main) image_.mainModule = number_;
        image_.modules.push_back(info);
    }

    // ---- Functions -------------------------------------------------------

    // The byte code counts one word for an object on the stack; it is as
    // large as the object really is.
    void MeasureFrame(const Function &function) {
        shifts_.clear();
        for (const Function::Variable &variable : function.variables) {
            if (variable.offset <= 0 || variable.onHeap ||
                variable.type.token != Token::Named ||
                IsNumber(variable.type)) {
                continue;
            }
            const std::uint32_t words = WordsOf(variable.type);
            if (words <= 1u) continue;
            const std::size_t offset =
                    static_cast<std::size_t>(variable.offset);
            if (offset > MaximumPlace) {
                Fail("a damaged variable");
                return;
            }
            if (shifts_.size() <= offset) shifts_.resize(offset + 1u, 0u);
            shifts_[offset] = words - 1u;
        }
        for (std::size_t index = 1u; index < shifts_.size(); ++index) {
            shifts_[index] += shifts_[index - 1u];
        }
    }

    std::int32_t Shifted(std::int32_t place) const {
        if (place < 0 || shifts_.empty()) return place;
        const std::size_t index = std::min(static_cast<std::size_t>(place),
                                           shifts_.size() - 1u);
        return place + static_cast<std::int32_t>(shifts_[index]);
    }

    std::int16_t Placed(std::int16_t place, const ScriptFunction &function) {
        const std::int32_t shifted = Shifted(place);
        if (shifted > static_cast<std::int32_t>(function.variableWords) ||
            shifted <= -static_cast<std::int32_t>(
                               std::max(function.argumentWords, 1u)) ||
            shifted > INT16_MAX) {
            Fail("a damaged variable");
            return 0;
        }
        return static_cast<std::int16_t>(shifted);
    }

    void Link(const Function &source) {
        ScriptFunction function;
        function.argumentWords = ArgumentWords(source.signature);
        if (!source.hasCode) {
            // Nothing calls it: an instruction refuses the event if one does.
            function.code = static_cast<std::uint32_t>(image_.code.size());
            function.stackWords = 0u;
            ScriptOp refuse;
            refuse.code = static_cast<std::uint16_t>(Op::STR);
            image_.code.push_back(refuse);
            image_.functions.push_back(function);
            return;
        }
        MeasureFrame(source);
        if (source.variableSpace > MaximumPlace || !Good()) {
            Fail("a damaged function");
            return;
        }
        function.variableWords = static_cast<std::uint32_t>(
                Shifted(static_cast<std::int32_t>(source.variableSpace)));
        function.code = static_cast<std::uint32_t>(image_.code.size());
        Translate(source, function);
        if (!Good()) return;
        Pointers(source, function);
        Lives(source, function);
        function.stackWords =
                function.variableWords + MeasureStack(source, function);
        image_.functions.push_back(function);
    }

    const DataType *VariableAt(const Function &function,
                               std::int32_t offset) const {
        for (const Function::Variable &variable : function.variables) {
            if (variable.offset == offset) return &variable.type;
        }
        return nullptr;
    }

    std::uint32_t UsedType(std::uint64_t index) {
        if (index >= module_->usedTypes.size()) {
            Fail("a type is missing");
            return 0u;
        }
        return Named(module_->usedTypes[index]);
    }

    const Target *UsedFunction(std::uint32_t index) {
        if (index >= targets_.size()) {
            Fail("a function is missing");
            return nullptr;
        }
        return &targets_[index];
    }

    void Jump(ScriptOp &op, const Instruction &source, std::size_t index) {
        const std::int64_t by = static_cast<std::int32_t>(source.value);
        const std::int64_t to =
                static_cast<std::int64_t>(index) + 1 + by;
        if (to < 0 || to >= static_cast<std::int64_t>(newPlace_.size())) {
            Fail("a damaged jump");
            return;
        }
        op.value = newPlace_[static_cast<std::size_t>(to)];
    }

    static bool IsJump(Op code) {
        switch (code) {
        case Op::JMP:
        case Op::JZ:
        case Op::JNZ:
        case Op::JS:
        case Op::JNS:
        case Op::JP:
        case Op::JNP:
        case Op::JLowZ:
        case Op::JLowNZ: return true;
        default: return false;
        }
    }

    void Translate(const Function &source, ScriptFunction &function) {
        const std::vector<Instruction> &code = source.code;
        // What does nothing goes away; the list says where everything else
        // is afterwards.
        std::vector<bool> kept(code.size());
        const std::uint32_t begin = function.code;
        std::uint32_t next = begin;
        newPlace_.assign(code.size() + 1u, 0u);
        for (std::size_t index = 0u; index < code.size(); ++index) {
            const Op name = static_cast<Op>(code[index].code);
            newPlace_[index] = next;
            kept[index] = name != Op::SUSPEND && name != Op::JitEntry;
            if (name == Op::ADDSi && index + 2u < code.size() &&
                static_cast<Op>(code[index + 1u].code) == Op::RDSPtr &&
                static_cast<Op>(code[index + 2u].code) == Op::ADDSi) {
                const std::uint32_t property =
                        static_cast<std::uint16_t>(code[index].words[0]);
                if (property < module_->usedProperties.size() &&
                    Behind(module_->usedProperties[property])) {
                    kept[index] = false;
                    kept[index + 1u] = false;
                    newPlace_[index + 1u] = next;
                    newPlace_[index + 2u] = next++;
                    kept[index + 2u] = true;
                    index += 2u;
                    continue;
                }
            }
            if (kept[index]) ++next;
        }
        newPlace_[code.size()] = next;
        if (code.empty() || static_cast<Op>(code.back().code) != Op::RET) {
            // Every way through the code has to end in it.
            if (next == begin) {
                Fail("a damaged function");
                return;
            }
        }
        // Elements of a { } that is being filled.
        struct Values {
            std::int32_t offset = 0;
            std::size_t allocation = 0u;
            std::uint32_t elementBytes = 4u;
            std::uint32_t bytes = 4u;
        };
        std::vector<Values> values;
        for (std::size_t index = 0u; index < code.size() && Good(); ++index) {
            if (!kept[index]) continue;
            const Instruction &from = code[index];
            const Op name = static_cast<Op>(from.code);
            ScriptOp op;
            op.code = from.code;
            op.value = static_cast<std::uint32_t>(from.value);
            op.second = from.second != 0u
                                ? from.second
                                : static_cast<std::uint32_t>(from.value >> 32u);
            std::int16_t *words[] = {&op.a, &op.b, &op.c};
            for (int word = 0; word < 3; ++word) {
                const bool place =
                        (Instructions[from.code].places >> word & 1) != 0;
                *words[word] = place ? Placed(from.words[word], function)
                                     : from.words[word];
            }
            if (IsJump(name)) {
                Jump(op, from, index);
                image_.code.push_back(op);
                continue;
            }
            switch (name) {
            case Op::ADDSi: {
                const bool behind = index >= 2u && !kept[index - 1u] &&
                                    static_cast<Op>(code[index - 1u].code) ==
                                            Op::RDSPtr;
                op.a = static_cast<std::int16_t>(
                        PropertyOffset(static_cast<std::uint16_t>(
                                code[behind ? index - 2u : index].words[0])));
                op.value = 0u;
                break;
            }
            case Op::LoadThisR:
                op.a = static_cast<std::int16_t>(PropertyOffset(
                        static_cast<std::uint16_t>(from.words[0])));
                op.value = 0u;
                break;
            case Op::LoadRObjR:
            case Op::LoadVObjR:
                op.b = static_cast<std::int16_t>(PropertyOffset(
                        static_cast<std::uint16_t>(from.words[1])));
                op.value = 0u;
                break;
            case Op::PGA:
            case Op::PshGPtr:
            case Op::PshG4:
            case Op::LDG:
            case Op::LdGRdR4:
            case Op::CpyGtoV4:
            case Op::CpyVtoG4:
            case Op::SetG4: {
                const std::uint32_t number = op.value >> 1u;
                const bool variable = (op.value & 1u) != 0u;
                const std::vector<std::uint32_t> &addresses =
                        variable ? globals_ : strings_;
                if (number >= addresses.size()) {
                    Fail("a variable is missing");
                    break;
                }
                op.value = addresses[number];
                // A text stands for itself, a variable for its place.
                if (!variable && name == Op::PshGPtr) {
                    op.code = static_cast<std::uint16_t>(Op::PGA);
                }
                break;
            }
            case Op::COPY:
                op.a = static_cast<std::int16_t>(CopyWords(op.value));
                op.value = 0u;
                break;
            case Op::OBJTYPE:
            case Op::FREE:
            case Op::REFCPY:
            case Op::RefCpyV:
                op.value = UsedType(op.value);
                break;
            case Op::TYPEID: Fail("a type as a value"); break;
            case Op::Cast: {
                const std::int32_t type =
                        op.value < module_->usedTypeIds.size()
                                ? module_->usedTypeIds[op.value].type
                                : -1;
                const std::int32_t scriptClass = ClassOf(type);
                if (scriptClass < 0) {
                    Fail("a cast");
                    break;
                }
                op.value = begins_[number_].scriptClass +
                           static_cast<std::uint32_t>(scriptClass);
                break;
            }
            case Op::CALL:
            case Op::CALLINTF:
            case Op::CALLSYS:
            case Op::Thiscall1:
            case Op::FuncPtr: Call(op, name); break;
            case Op::ALLOC: Create(op, from); break;
            case Op::JMPP: {
                op.value = 0u;
                for (std::size_t one = index + 1u;
                     one < code.size() &&
                     static_cast<Op>(code[one].code) == Op::JMP;
                     ++one) {
                    ++op.value;
                }
                break;
            }
            case Op::AllocMem: {
                Values one;
                one.offset = from.words[0];
                one.allocation = image_.code.size();
                const DataType *type = VariableAt(source, from.words[0]);
                if (type == nullptr || type->token != Token::Named) {
                    Fail("values in { }");
                    break;
                }
                const std::uint32_t list = Named(type->type);
                if (!Good()) break;
                if (image_.types[list].kind != ScriptTypeKind::Values) {
                    Fail("values in { }");
                    break;
                }
                one.elementBytes =
                        image_.types[image_.types[list].element].bytes;
                values.push_back(one);
                break;
            }
            case Op::SetListSize:
            case Op::PshListElmnt: {
                if (values.empty() || values.back().offset != from.words[0]) {
                    Fail("values in { }");
                    break;
                }
                Values &list = values.back();
                // The first is the count, then one for each element.
                const std::uint32_t number = op.value;
                if (number > MaximumElements ||
                    (number == 0u) != (name == Op::SetListSize)) {
                    Fail("values in { }");
                    break;
                }
                if (number == 0u) {
                    list.bytes = std::max(
                            list.bytes, 4u + op.second * list.elementBytes);
                    if (op.second > MaximumElements) Fail("values in { }");
                } else {
                    op.value = 4u + (number - 1u) * list.elementBytes;
                    list.bytes = std::max(list.bytes,
                                          op.value + list.elementBytes);
                }
                image_.code[list.allocation].value = list.bytes;
                break;
            }
            case Op::SetListType: Fail("values of any type"); break;
            case Op::STR:
            case Op::CALLBND: Fail("a damaged function"); break;
            default: break;
            }
            if (name == Op::FREE && !values.empty() &&
                values.back().offset == from.words[0]) {
                values.pop_back();
            }
            image_.code.push_back(op);
        }
    }

    std::uint32_t CopyWords(std::uint32_t index) {
        if (index >= module_->usedTypeIds.size()) {
            Fail("a type is missing");
            return 0u;
        }
        const DataType &type = module_->usedTypeIds[index];
        if (type.handle) return 1u;
        return (image_.types[TypeOf(type)].bytes + 3u) / 4u;
    }

    std::uint32_t OwnerOf(std::uint32_t used) {
        const std::int32_t object =
                module_->usedFunctions[used].signature.object;
        return object < 0 ? 0u : Named(object);
    }

    void Call(ScriptOp &op, Op name) {
        const std::uint32_t used = op.value;
        const Target *target = UsedFunction(used);
        if (target == nullptr) return;
        const Signature &signature = module_->usedFunctions[used].signature;
        // Constructors of array<T> are called as if a script had them.
        if (name == Op::CALLSYS || name == Op::Thiscall1 ||
            (name == Op::CALL && target->ofHost)) {
            if (!target->ofHost) {
                Fail("a damaged call");
                return;
            }
            if (name == Op::CALL) {
                op.code = static_cast<std::uint16_t>(Op::CALLSYS);
            }
            op.a = static_cast<std::int16_t>(ArgumentWords(signature));
            op.b = signature.object >= 0 ? 1 : 0;
            op.value = static_cast<std::uint32_t>(target->host);
            op.second = OwnerOf(used);
            return;
        }
        if (target->ofHost || target->function < 0) {
            Fail("function " + signature.name + " as a value");
            return;
        }
        const Function &function = module_->functions[target->function];
        if (name == Op::CALLINTF) {
            const std::int32_t owner = ClassOf(function.signature.object);
            if (owner < 0 ||
                (function.signature.kind != FunctionKind::Virtual &&
                 function.signature.kind != FunctionKind::Interface)) {
                Fail("a damaged call");
                return;
            }
            op.value = function.virtualIndex;
            op.second =
                    function.signature.kind == FunctionKind::Interface
                            ? begins_[number_].scriptClass +
                                      static_cast<std::uint32_t>(owner) + 1u
                            : 0u;
            return;
        }
        op.value = FunctionNumber(target->function) +
                   (name == Op::FuncPtr ? FunctionBase : 0u);
    }

    void Create(ScriptOp &op, const Instruction &from) {
        op.value = UsedType(from.value);
        op.second = 0u;
        if (!Good()) return;
        const bool script =
                image_.types[op.value].kind == ScriptTypeKind::Object;
        op.b = script ? 1 : 0;
        op.a = 1;
        if (from.second == 0u) {
            if (script) Fail("a damaged call");
            return;
        }
        const Target *target = UsedFunction(from.second - 1u);
        if (target == nullptr) return;
        if (target->ofHost == script ||
            (script && target->function < 0)) {
            Fail("a damaged call");
            return;
        }
        op.a = static_cast<std::int16_t>(ArgumentWords(
                module_->usedFunctions[from.second - 1u].signature));
        op.second = 1u + (script ? FunctionNumber(target->function)
                                 : static_cast<std::uint32_t>(target->host));
    }

    void Pointers(const Function &source, ScriptFunction &function) {
        function.firstPointer =
                static_cast<std::uint32_t>(image_.variables.size());
        for (const Function::Variable &variable : source.variables) {
            if (!variable.onHeap || variable.offset <= 0) continue;
            const std::int32_t place = Shifted(variable.offset);
            const auto begin =
                    image_.variables.begin() + function.firstPointer;
            if (place > static_cast<std::int32_t>(function.variableWords)) {
                Fail("a damaged variable");
                return;
            }
            if (std::find(begin, image_.variables.end(), place) ==
                image_.variables.end()) {
                image_.variables.push_back(place);
            }
        }
        function.pointerCount =
                static_cast<std::uint32_t>(image_.variables.size()) -
                function.firstPointer;
    }

    // Whether an exception has anything to do for an object of the type.
    bool HasEnd(std::uint32_t type) const {
        switch (image_.types[type].kind) {
        case ScriptTypeKind::Text:
        case ScriptTypeKind::List:
        case ScriptTypeKind::Object:
        case ScriptTypeKind::Handle:
        case ScriptTypeKind::Stream: return true;
        default: return false;
        }
    }

    void Lives(const Function &source, ScriptFunction &function) {
        // As the byte code numbers them.
        constexpr std::uint32_t ended = 0u;
        constexpr std::uint32_t created = 1u;
        constexpr std::uint32_t blockBegins = 2u;
        constexpr std::uint32_t blockEnds = 3u;
        constexpr std::uint32_t declared = 4u;
        const auto newPlace = [&](std::uint32_t place) {
            return newPlace_[std::min<std::size_t>(place,
                                                   newPlace_.size() - 1u)];
        };
        std::map<std::int32_t, std::uint32_t> declarations;
        for (const Function::ObjectLife &event : source.objectLives) {
            if (event.option == declared) {
                declarations.emplace(event.offset,
                                     newPlace(event.instruction));
            }
        }
        const auto declaredAt = [&](std::int32_t offset) {
            const auto found = declarations.find(offset);
            return found == declarations.end() ? ScriptObjectLife::Undeclared
                                               : found->second;
        };
        const std::uint32_t end = newPlace_.back();
        function.firstLife = static_cast<std::uint32_t>(image_.lives.size());
        for (const Function::Variable &variable : source.variables) {
            if (!variable.onHeap || variable.type.reference) continue;
            const std::uint32_t type = TypeOf(variable.type);
            if (!Good()) return;
            if (!HasEnd(type) &&
                (variable.type.handle ||
                 image_.types[type].kind == ScriptTypeKind::Host)) {
                continue;
            }
            image_.lives.push_back({function.code, end,
                                    declaredAt(variable.offset),
                                    Shifted(variable.offset), type, true});
        }
        std::int32_t place = source.signature.object >= 0 ? -1 : 0;
        if (ReturnedInPlace(source.signature.returns)) --place;
        for (const DataType &type : source.signature.parameters) {
            if (type.token == Token::Named && !type.reference &&
                !IsNumber(type)) {
                const std::uint32_t kind = TypeOf(type);
                if (!Good()) return;
                if (image_.types[kind].kind != ScriptTypeKind::Host) {
                    // Declared before every `try`.
                    image_.lives.push_back(
                            {function.code, end, 0u, place, kind, true});
                }
            }
            place -= IsWide(type) ? 2 : 1;
        }
        // Objects on the stack: alive from being created to being ended,
        // where leaving a block puts back what was before it.
        std::map<std::int32_t, std::uint32_t> alive;
        std::vector<std::map<std::int32_t, std::uint32_t>> blocks;
        const auto close = [&](std::int32_t offset, std::uint32_t begin,
                               std::uint32_t until) {
            const DataType *variable = nullptr;
            for (const Function::Variable &one : source.variables) {
                if (one.offset == offset && !one.onHeap) variable = &one.type;
            }
            if (variable == nullptr || begin >= until) return;
            const std::uint32_t type = TypeOf(*variable);
            if (!Good() || !HasEnd(type)) return;
            image_.lives.push_back({begin, until, declaredAt(offset),
                                    Shifted(offset), type, false});
        };
        for (const Function::ObjectLife &event : source.objectLives) {
            const std::uint32_t at = newPlace(event.instruction);
            if (event.option == created) {
                alive.emplace(event.offset, at);
            } else if (event.option == ended) {
                const auto found = alive.find(event.offset);
                if (found != alive.end()) {
                    close(event.offset, found->second, at);
                    alive.erase(found);
                }
            } else if (event.option == blockBegins) {
                blocks.push_back(alive);
            } else if (event.option == blockEnds && !blocks.empty()) {
                for (const auto &[offset, begin] : alive) {
                    if (blocks.back().count(offset) == 0u) {
                        close(offset, begin, at);
                    }
                }
                std::map<std::int32_t, std::uint32_t> before =
                        std::move(blocks.back());
                blocks.pop_back();
                for (auto &[offset, begin] : before) {
                    const auto now = alive.find(offset);
                    if (now == alive.end() || now->second != begin) {
                        if (now != alive.end()) {
                            close(offset, now->second, at);
                        }
                        begin = at;
                    }
                }
                alive = std::move(before);
            }
        }
        for (const auto &[offset, begin] : alive) close(offset, begin, end);
        function.lifeCount = static_cast<std::uint32_t>(image_.lives.size()) -
                             function.firstLife;
        for (std::uint32_t index = 0u; index < function.lifeCount; ++index) {
            const ScriptObjectLife &life =
                    image_.lives[function.firstLife + index];
            if (life.offset >
                        static_cast<std::int32_t>(function.variableWords) ||
                life.offset <=
                        -static_cast<std::int32_t>(function.argumentWords) -
                                1) {
                Fail("a damaged variable");
            }
        }
        function.firstGuard = static_cast<std::uint32_t>(image_.guards.size());
        function.guardCount = static_cast<std::uint32_t>(source.guards.size());
        for (const Function::Guard &guard : source.guards) {
            if (guard.begin >= guard.handler ||
                guard.handler >= source.code.size()) {
                Fail("a damaged function");
                return;
            }
            image_.guards.push_back(
                    {newPlace(guard.begin), newPlace(guard.handler)});
        }
    }

    // How far the function's own pushes go. Every way through the code has to
    // arrive everywhere with the same stack, as the compiler makes it.
    std::uint32_t MeasureStack(const Function &source,
                               const ScriptFunction &function) {
        const std::uint32_t count =
                static_cast<std::uint32_t>(image_.code.size()) - function.code;
        std::vector<std::int32_t> depths(count, -1);
        std::vector<std::uint32_t> open;
        std::int32_t largest = 0;
        const auto visit = [&](std::uint32_t place, std::int32_t depth) {
            const std::uint32_t index = place - function.code;
            if (index >= count) {
                Fail("a damaged function");
            } else if (depths[index] < 0) {
                depths[index] = depth;
                open.push_back(index);
            } else if (depths[index] != depth) {
                Fail("a damaged function");
            }
        };
        visit(function.code, 0);
        for (std::uint32_t one = 0u; one < function.guardCount; ++one) {
            visit(image_.guards[function.firstGuard + one].handler, 0);
        }
        // What the calls take is only in the byte code of the map.
        std::vector<const Instruction *> sources(count, nullptr);
        for (std::size_t index = 0u; index < source.code.size(); ++index) {
            const std::uint32_t place = newPlace_[index] - function.code;
            if (place < count) sources[place] = &source.code[index];
        }
        while (!open.empty() && Good()) {
            const std::uint32_t index = open.back();
            open.pop_back();
            const ScriptOp &op = image_.code[function.code + index];
            const Op name = static_cast<Op>(op.code);
            if (name == Op::RET) continue;
            int change = Instructions[op.code].stack;
            if (name == Op::Thiscall1 || change == Called) {
                change = -TakenBy(op, *sources[index], source);
            }
            const std::int32_t depth = depths[index] + change;
            if (depth < 0) Fail("a damaged function");
            largest = std::max(largest, std::max(depth, depths[index] + 1));
            const std::uint32_t place = function.code + index;
            if (name == Op::JMPP) {
                for (std::uint32_t one = 0u; one < op.value; ++one) {
                    visit(place + 1u + one, depth);
                }
                continue;
            }
            if (IsJump(name)) visit(op.value, depth);
            if (name != Op::JMP) visit(place + 1u, depth);
        }
        // CALLSYS of a constructor pushes the new object for a moment.
        return static_cast<std::uint32_t>(largest) + 2u;
    }

    int TakenBy(const ScriptOp &op, const Instruction &from,
                const Function &function) {
        switch (static_cast<Op>(op.code)) {
        case Op::CALLSYS:
        case Op::Thiscall1: return op.a;
        case Op::ALLOC: return op.a;
        case Op::CALL:
        case Op::CALLINTF:
            return static_cast<int>(ArgumentWords(
                    module_->usedFunctions[from.value].signature));
        case Op::CallPtr: {
            const DataType *type = VariableAt(function, from.words[0]);
            if (type != nullptr && type->type >= 0) {
                const TypeName &name = module_->types[type->type];
                for (const std::int32_t index : module_->functionTypes) {
                    const Signature &signature =
                            module_->functions[index].signature;
                    if (signature.name == name.name &&
                        signature.nameSpace == name.nameSpace) {
                        return static_cast<int>(ArgumentWords(signature));
                    }
                }
            }
            Fail("a call of a function as a value");
            return 0;
        }
        default: Fail("a damaged function"); return 0;
        }
    }

    static constexpr std::size_t MaximumPlace = 30000u;
    static constexpr std::uint32_t MaximumElements = 1000000u;

    const std::vector<LinkedModule> &modules_;
    LinkedScripts &out_;
    ScriptImage &image_;
    std::string problem_;
    std::vector<Begin> begins_;
    std::uint32_t functions_ = 0u;
    std::uint32_t classes_ = 0u;
    ScriptClassInfo curve_;
    // Of the module that is being linked.
    const ScriptModule *module_ = nullptr;
    std::uint32_t number_ = 0u;
    std::map<std::string, std::uint32_t> names_;
    std::vector<std::uint32_t> strings_;
    std::vector<std::uint32_t> globals_;
    std::vector<Target> targets_;
    std::vector<Layout> layouts_;
    // Of the function that is being linked.
    std::vector<std::uint32_t> shifts_;
    std::vector<std::uint32_t> newPlace_;
};

}  // namespace

bool LinkScripts(const std::vector<LinkedModule> &modules, LinkedScripts *out,
                 std::string *problem) {
    LinkedScripts linked;
    Linker linker(modules, linked);
    if (!linker.Run()) {
        *problem = linker.Problem();
        return false;
    }
    *out = std::move(linked);
    return true;
}

}  // namespace forevervalidator::scripts
