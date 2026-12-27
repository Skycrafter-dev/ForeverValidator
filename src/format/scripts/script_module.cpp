#include "format/scripts/script_module.h"

#include <array>
#include <utility>

#include "engine/scripts/script_instructions.h"

namespace forevervalidator::scripts {
namespace {

constexpr std::uint32_t MaximumEntries = 1000000u;
constexpr std::uint32_t MaximumParameters = 256u;
constexpr std::uint32_t MaximumArguments = 100u;
constexpr int MaximumDepth = 32;

enum class Operands : std::uint8_t {
    Invalid, None, W, WW, WWW, D, DD, Q, QD, WD, WQ, WWD, WDD,
};

constexpr std::array<Operands, 256> OperandTable() {
    std::array<Operands, 256> table{};
#define FV_SCRIPT_OPERANDS(number, name, operands, places, stack) \
    table[number] = Operands::operands;
    FOREVERVALIDATOR_SCRIPT_INSTRUCTIONS(FV_SCRIPT_OPERANDS)
#undef FV_SCRIPT_OPERANDS
    return table;
}
constexpr std::array<Operands, 256> InstructionOperands = OperandTable();

class Reader {
public:
    Reader(const std::uint8_t *data, std::size_t size, std::size_t offset,
           bool wideFlags, ScriptModule &module)
        : data_(data), size_(size), offset_(offset), wideFlags_(wideFlags),
          module_(module) {}

    bool Module() {
        debug_ = Number() == 0u;
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            Enumeration();
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            ScriptClass type;
            ClassName(type);
            module_.classes.push_back(std::move(type));
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            module_.functionTypes.push_back(NeededFunction());
        }
        for (const bool interfaces : {true, false}) {
            for (std::size_t index = 0u;
                 index < module_.classes.size() && good_; ++index) {
                if (module_.classes[index].isInterface() == interfaces) {
                    ClassFunctions(index);
                }
            }
        }
        for (std::size_t index = 0u; index < module_.classes.size() && good_;
             ++index) {
            if (!module_.classes[index].isInterface()) ClassProperties(index);
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            Alias();
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            ScriptModule::Global global;
            global.name = Text();
            global.nameSpace = Text();
            global.type = Type();
            global.initialiser = AnyFunction();
            module_.globals.push_back(std::move(global));
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            module_.scriptFunctions.push_back(NeededFunction());
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            module_.globalFunctions.push_back(NeededFunction());
        }
        // Functions of other modules: the mod binds none.
        if (Count() != 0u) Fail();
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            module_.usedTypes.push_back(Name(0));
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            module_.usedTypeIds.push_back(Type());
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            ScriptModule::UsedFunction used;
            used.origin = static_cast<char>(Byte());
            if (used.origin != 'n') used.signature = FunctionSignature();
            module_.usedFunctions.push_back(std::move(used));
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            ScriptModule::UsedGlobal used;
            used.name = Text();
            used.nameSpace = Text();
            used.type = Type();
            used.ofModule = Byte() != 0u;
            module_.usedGlobals.push_back(std::move(used));
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            module_.strings.push_back(Text());
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            ScriptModule::UsedProperty used;
            used.object = Name(0);
            used.name = Text();
            if (used.object < 0) Fail();
            module_.usedProperties.push_back(std::move(used));
        }
        return good_;
    }

    std::size_t Offset() const { return offset_; }

private:
    void Fail() { good_ = false; }

    std::uint8_t Byte() {
        if (!good_ || offset_ >= size_) {
            Fail();
            return 0u;
        }
        return data_[offset_++];
    }

    // The highest byte comes first.
    std::uint32_t Raw32() {
        std::uint32_t value = 0u;
        for (int count = 0; count < 4; ++count) value = (value << 8u) | Byte();
        return value;
    }

    // The first byte's leading ones tell how many bytes follow; its highest
    // bit is the sign.
    std::uint64_t Number64() {
        const std::uint8_t first = Byte();
        const std::uint32_t low = first & 0x7fu;
        std::uint32_t follow = 0u;
        while (follow < 7u && (low & (0x40u >> follow)) != 0u) ++follow;
        std::uint64_t value =
                follow >= 6u ? 0u : low & (0x3fu >> follow);
        if (follow == 6u) value = low & 1u;
        if (follow == 7u) follow = 8u;
        for (; follow != 0u; --follow) value = (value << 8u) | Byte();
        return (first & 0x80u) != 0u ? std::uint64_t{0} - value : value;
    }

    std::uint32_t Number() {
        const std::uint64_t value = Number64();
        const std::uint32_t high = static_cast<std::uint32_t>(value >> 32u);
        if (high != 0u && high != 0xffffffffu) Fail();
        return static_cast<std::uint32_t>(value);
    }

    std::int16_t Word() {
        const std::uint32_t value = Number();
        const std::uint32_t high = value >> 16u;
        if (high != 0u && high != 0xffffu) Fail();
        return static_cast<std::int16_t>(
                static_cast<std::uint16_t>(value & 0xffffu));
    }

    std::uint32_t Bounded(std::uint32_t maximum) {
        const std::uint32_t value = Number();
        if (value > maximum) Fail();
        return good_ ? value : 0u;
    }

    std::int32_t Place() {
        const std::int32_t value = static_cast<std::int32_t>(Number());
        if (value > 20000 || value < -20000) Fail();
        return good_ ? value : 0;
    }

    // Every element takes a byte at least, which bounds a damaged count.
    std::uint32_t Count(std::uint32_t maximum = MaximumEntries) {
        const std::uint32_t count = Bounded(maximum);
        if (count > size_ - offset_) Fail();
        return good_ ? count : 0u;
    }

    std::string Text() {
        const std::uint32_t code = Bounded(MaximumEntries);
        if (code == 0u) return {};
        const std::size_t value = code / 2u;
        if ((code & 1u) != 0u) {
            if (value >= texts_.size()) {
                Fail();
                return {};
            }
            return texts_[value];
        }
        if (!good_ || value > size_ - offset_) {
            Fail();
            return {};
        }
        std::string text(reinterpret_cast<const char *>(data_) + offset_,
                         value);
        offset_ += value;
        texts_.push_back(text);
        return text;
    }

    DataType Type(int depth = 0) {
        const std::uint32_t known = Number();
        if (known != 0u) {
            if (known > dataTypes_.size()) {
                Fail();
                return {};
            }
            return dataTypes_[known - 1u];
        }
        DataType type;
        const std::uint32_t token = Bounded(0xffu);
        type.token = static_cast<Token>(token);
        const std::size_t slot = dataTypes_.size();
        dataTypes_.emplace_back();
        if (type.token == Token::Named) type.type = Name(depth + 1);
        const std::uint8_t bits = Byte();
        type.handle = (bits & 1u) != 0u;
        type.handleToConst = (bits & 2u) != 0u;
        type.reference = (bits & 4u) != 0u;
        type.readOnly = (bits & 8u) != 0u;
        dataTypes_[slot] = type;
        return type;
    }

    std::int32_t Name(int depth) {
        if (depth > MaximumDepth) Fail();
        if (!good_) return -1;
        TypeName type;
        switch (Byte()) {
        case 'a': {
            type.kind = TypeName::Kind::Template;
            type.name = Text();
            type.nameSpace = Text();
            for (std::uint32_t left = Count(MaximumArguments);
                 left != 0u && good_; --left) {
                if (Byte() == 's') {
                    type.arguments.push_back(Type(depth + 1));
                } else {
                    DataType argument;
                    argument.token = static_cast<Token>(Bounded(0xffu));
                    type.arguments.push_back(argument);
                }
            }
            break;
        }
        case 'l':
            type.kind = TypeName::Kind::List;
            type.inner = Name(depth + 1);
            if (type.inner < 0) Fail();
            break;
        case 's':
            type.kind = TypeName::Kind::TemplateSubType;
            type.name = Text();
            break;
        case 'o':
            type.name = Text();
            type.nameSpace = Text();
            if (type.name.empty()) return -1;
            if (type.name == "$obj") {
                type.kind = TypeName::Kind::ScriptObject;
            } else if (type.name == "$func") {
                type.kind = TypeName::Kind::FunctionObject;
            }
            break;
        case 'c':
            type.kind = TypeName::Kind::FunctionOfClass;
            type.name = Text();
            type.inner = Name(depth + 1);
            if (type.inner < 0) Fail();
            break;
        default:
            return -1;
        }
        return good_ ? AddName(std::move(type)) : -1;
    }

    static bool Same(const DataType &left, const DataType &right) {
        return left.token == right.token && left.type == right.type &&
               left.handle == right.handle &&
               left.handleToConst == right.handleToConst &&
               left.reference == right.reference &&
               left.readOnly == right.readOnly;
    }

    // One index per type, so that indices can be compared.
    std::int32_t AddName(TypeName type) {
        for (std::size_t index = 0u; index < module_.types.size(); ++index) {
            const TypeName &known = module_.types[index];
            bool same = known.kind == type.kind && known.name == type.name &&
                        known.nameSpace == type.nameSpace &&
                        known.inner == type.inner &&
                        known.arguments.size() == type.arguments.size();
            for (std::size_t argument = 0u;
                 same && argument < type.arguments.size(); ++argument) {
                same = Same(known.arguments[argument],
                            type.arguments[argument]);
            }
            if (same) return static_cast<std::int32_t>(index);
        }
        module_.types.push_back(std::move(type));
        return static_cast<std::int32_t>(module_.types.size() - 1u);
    }

    Signature FunctionSignature() {
        Signature signature;
        signature.name = Text();
        // The mod's scripts have no delegates; one has no more data.
        if (signature.name == "$dlgte") Fail();
        signature.returns = Type();
        const std::uint32_t count = Count(MaximumParameters);
        for (std::uint32_t index = 0u; index < count && good_; ++index) {
            signature.parameters.push_back(Type());
        }
        signature.modifiers.assign(signature.parameters.size(), 0u);
        if (count != 0u) {
            const std::uint32_t given = Bounded(count);
            for (std::uint32_t index = 0u; index < given && good_; ++index) {
                signature.modifiers[index] =
                        static_cast<std::uint8_t>(Bounded(0xffu));
            }
        }
        const std::uint32_t kind = Number();
        signature.kind = kind <= 5u ? static_cast<FunctionKind>(kind)
                                    : FunctionKind::Unknown;
        if (count != 0u) {
            // Default values, as text.
            for (std::uint32_t left = Bounded(count); left != 0u && good_;
                 --left) {
                Text();
            }
        }
        signature.object = Name(0);
        if (signature.object >= 0 ||
            signature.name.compare(0u, 4u, "get_") == 0 ||
            signature.name.compare(0u, 4u, "set_") == 0) {
            signature.readOnly = (Byte() & 1u) != 0u;
        }
        if (signature.object < 0) {
            if (signature.kind != FunctionKind::FunctionType) {
                signature.nameSpace = Text();
            } else {
                const std::uint8_t place = Byte();
                if (place == 'n') {
                    signature.nameSpace = Text();
                } else if (place == 'o') {
                    Name(0);
                } else {
                    Fail();
                }
            }
        }
        return signature;
    }

    std::int32_t NeededFunction() {
        const std::int32_t function = AnyFunction();
        if (function < 0) Fail();
        return function;
    }

    std::int32_t AnyFunction() {
        const std::uint8_t what = Byte();
        if (what == 0u) return -1;
        if (what == 'r') {
            const std::uint32_t index = Number();
            if (index >= module_.functions.size()) {
                Fail();
                return -1;
            }
            return static_cast<std::int32_t>(index);
        }
        const std::size_t index = module_.functions.size();
        module_.functions.emplace_back();
        Function function;
        function.signature = FunctionSignature();
        switch (function.signature.kind) {
        case FunctionKind::Script:
            Body(function);
            break;
        case FunctionKind::Virtual:
        case FunctionKind::Interface:
            function.virtualIndex = Bounded(MaximumEntries);
            break;
        case FunctionKind::FunctionType:
            function.shared = (Byte() & 1u) != 0u;
            break;
        case FunctionKind::System:
        case FunctionKind::Imported:
        case FunctionKind::Delegate:
        case FunctionKind::Unknown:
            break;
        }
        module_.functions[index] = std::move(function);
        return good_ ? static_cast<std::int32_t>(index) : -1;
    }

    void Body(Function &function) {
        const std::uint8_t bits = Byte();
        function.shared = (bits & 1u) != 0u;
        // Code that another module holds: maps have one module with code.
        if ((bits & 4u) != 0u) {
            Fail();
            return;
        }
        function.hasCode = true;
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            function.code.push_back(Code());
        }
        function.variableSpace = Bounded(MaximumEntries);
        if ((bits & 8u) != 0u) {
            for (std::uint32_t left = Count(); left != 0u && good_; --left) {
                Function::ObjectLife life;
                life.instruction = Bounded(MaximumEntries);
                life.offset = Place();
                life.option = Bounded(4u);
                function.objectLives.push_back(life);
            }
        }
        if ((bits & 16u) != 0u) {
            for (std::uint32_t left = Count(); left != 0u && good_; --left) {
                Function::Guard guard;
                guard.begin = Bounded(MaximumEntries);
                guard.handler = Bounded(MaximumEntries);
                function.guards.push_back(guard);
            }
        }
        if (debug_) {
            for (std::uint32_t left = Count(); left != 0u && good_; --left) {
                Number();
            }
            const std::uint32_t sections = Count();
            for (std::uint32_t index = 0u; index < sections && good_;
                 ++index) {
                if ((index & 1u) == 0u) {
                    Number();
                } else {
                    Text();
                }
            }
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            if (debug_) {
                Number();
                Text();
            }
            Function::Variable variable;
            const std::int32_t place = Place();
            variable.onHeap = (place & 1) != 0;
            variable.offset = (place - (place & 1)) / 2;
            variable.type = Type();
            function.variables.push_back(variable);
        }
        if (debug_) {
            Text();
            Number();
            for (std::uint32_t left = Count(MaximumParameters);
                 left != 0u && good_; --left) {
                Text();
            }
        }
    }

    Instruction Code() {
        Instruction instruction;
        instruction.code = Byte();
        switch (InstructionOperands[instruction.code]) {
        case Operands::Invalid:
            Fail();
            break;
        case Operands::None:
            break;
        case Operands::W:
            instruction.words[0] = Word();
            break;
        case Operands::WW:
            instruction.words[0] = Word();
            instruction.words[1] = Word();
            break;
        case Operands::WWW:
            for (std::int16_t &word : instruction.words) word = Word();
            break;
        case Operands::D:
            instruction.value = Number();
            break;
        case Operands::DD:
            instruction.value = Number();
            instruction.second = Number();
            break;
        case Operands::Q:
            instruction.value = Number64();
            break;
        case Operands::QD:
            instruction.value = Number64();
            instruction.second = Number();
            break;
        case Operands::WD:
            instruction.words[0] = Word();
            instruction.value = Number();
            break;
        case Operands::WQ:
            instruction.words[0] = Word();
            instruction.value = Number64();
            break;
        case Operands::WWD:
            instruction.words[0] = Word();
            instruction.words[1] = Word();
            instruction.value = Number();
            break;
        case Operands::WDD:
            instruction.words[0] = Word();
            instruction.value = Number();
            instruction.second = Number();
            break;
        }
        return instruction;
    }

    // What kind of type it is, which one of the flags has to say.
    std::uint64_t Flags(std::uint64_t kind) {
        std::uint64_t flags = Raw32();
        if (wideFlags_) flags = (flags << 32u) | Raw32();
        if ((flags & kind) == 0u) Fail();
        return flags;
    }

    // What a declaration of any kind begins with.
    void Declaration(std::string &name, std::string &nameSpace,
                     std::uint64_t kind, std::uint64_t &flags,
                     std::uint32_t &size) {
        name = Text();
        flags = Flags(kind);
        size = Bounded(MaximumEntries);
        nameSpace = Text();
        constexpr std::uint64_t shared = 1u << 22u;
        if ((flags & shared) != 0u && Byte() != ' ') Fail();
    }

    void Enumeration() {
        ScriptModule::Enumeration type;
        constexpr std::uint64_t enumeration = 1u << 26u;
        std::uint64_t flags = 0u;
        std::uint32_t size = 0u;
        Declaration(type.name, type.nameSpace, enumeration, flags, size);
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            Text();
            Raw32();
        }
        module_.enumerations.push_back(std::move(type));
    }

    void Alias() {
        ScriptModule::Alias type;
        constexpr std::uint64_t alias = 1u << 28u;
        std::uint64_t flags = 0u;
        std::uint32_t size = 0u;
        Declaration(type.name, type.nameSpace, alias, flags, size);
        type.token = static_cast<Token>(Bounded(0xffu));
        module_.aliases.push_back(std::move(type));
    }

    void ClassName(ScriptClass &type) {
        constexpr std::uint64_t object = 1u << 21u;
        Declaration(type.name, type.nameSpace, object, type.flags, type.size);
    }

    void ClassFunctions(std::size_t index) {
        // Reading a function does not add a class.
        ScriptClass &type = module_.classes[index];
        type.base = Name(0);
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            ScriptClass::Interface entry;
            entry.type = Name(0);
            if (!type.isInterface()) {
                entry.firstVirtual = Bounded(MaximumEntries);
            }
            type.interfaces.push_back(entry);
        }
        if (!type.isInterface()) {
            type.destructor = AnyFunction();
            for (std::uint32_t left = Count(); left != 0u && good_; --left) {
                type.constructors.push_back(NeededFunction());
                type.factories.push_back(NeededFunction());
            }
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            type.methods.push_back(NeededFunction());
        }
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            type.virtualFunctions.push_back(NeededFunction());
        }
    }

    void ClassProperties(std::size_t index) {
        ScriptClass &type = module_.classes[index];
        for (std::uint32_t left = Count(); left != 0u && good_; --left) {
            ScriptClass::Property property;
            property.name = Text();
            property.type = Type();
            Number();  // who may use it
            type.properties.push_back(std::move(property));
        }
    }

    const std::uint8_t *data_;
    std::size_t size_;
    std::size_t offset_;
    bool wideFlags_;
    ScriptModule &module_;
    bool good_ = true;
    bool debug_ = false;
    std::vector<std::string> texts_;
    std::vector<DataType> dataTypes_;
};

}  // namespace

bool ReadScriptModule(const std::uint8_t *data, std::size_t size,
                      std::size_t *offset, ScriptModule *out) {
    if (*offset > size) return false;
    // The first maps of version 2.0 come from an older AngelScript, which
    // stored the flags of a type in 32 bits.
    for (const bool wideFlags : {true, false}) {
        ScriptModule module;
        Reader reader(data, size, *offset, wideFlags, module);
        if (reader.Module()) {
            *offset = reader.Offset();
            *out = std::move(module);
            return true;
        }
    }
    return false;
}

}  // namespace forevervalidator::scripts
