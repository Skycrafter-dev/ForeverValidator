#ifndef FOREVERVALIDATOR_FORMAT_SCRIPTS_SCRIPT_MODULE_H
#define FOREVERVALIDATOR_FORMAT_SCRIPTS_SCRIPT_MODULE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// A script of a TMUnlimiter 2.0 map as the map stores it: byte code of
// AngelScript 2.37. Nothing in here is trusted or linked yet; indices point
// into the vectors of ScriptModule and are in range or -1.
namespace forevervalidator::scripts {

// The token numbers of the primitive types.
enum class Token : std::uint8_t {
    Null = 0,
    Named = 5,
    AnyType = 59,
    Bool = 65,
    Int = 68,
    Int8 = 69,
    Int16 = 70,
    Int64 = 71,
    UInt = 75,
    UInt8 = 76,
    UInt16 = 77,
    UInt64 = 78,
    Float = 79,
    Void = 80,
    Double = 92,
};

struct DataType {
    Token token = Token::Void;
    std::int32_t type = -1;  // ScriptModule::types
    bool handle = false;
    bool handleToConst = false;
    bool reference = false;
    bool readOnly = false;
};

struct TypeName {
    enum class Kind : std::uint8_t {
        Named,
        Template,        // name<arguments>
        List,            // the values between { and } for `inner`
        TemplateSubType, // T
        ScriptObject,    // what every script class has
        FunctionObject,
        FunctionOfClass, // a function type declared inside `inner`
    };
    Kind kind = Kind::Named;
    std::string name;
    std::string nameSpace;
    std::vector<DataType> arguments;
    std::int32_t inner = -1;
};

enum class FunctionKind : std::uint8_t {
    System = 0,
    Script = 1,
    Interface = 2,
    Virtual = 3,
    FunctionType = 4,
    Imported = 5,
    Delegate = 6,
    Unknown = 255,
};

struct Signature {
    std::string name;
    std::string nameSpace;
    DataType returns;
    std::vector<DataType> parameters;
    std::vector<std::uint8_t> modifiers;  // 1 in, 2 out, 3 both
    FunctionKind kind = FunctionKind::Unknown;
    std::int32_t object = -1;  // types
    bool readOnly = false;
};

struct Instruction {
    std::uint8_t code = 0u;
    std::int16_t words[3] = {};
    std::uint64_t value = 0u;
    std::uint32_t second = 0u;
};

struct Function {
    struct Variable {
        std::int32_t offset = 0;
        bool onHeap = false;
        DataType type;
    };
    // Where a variable that holds an object starts and stops being one.
    struct ObjectLife {
        std::uint32_t instruction = 0u;
        std::int32_t offset = 0;
        std::uint32_t option = 0u;
    };
    struct Guard {
        std::uint32_t begin = 0u;
        std::uint32_t handler = 0u;
    };
    Signature signature;
    bool shared = false;
    bool hasCode = false;
    std::vector<Instruction> code;
    std::uint32_t variableSpace = 0u;
    std::vector<ObjectLife> objectLives;
    std::vector<Guard> guards;
    std::vector<Variable> variables;
    std::uint32_t virtualIndex = 0u;
};

struct ScriptClass {
    struct Property {
        std::string name;
        DataType type;
    };
    struct Interface {
        std::int32_t type = -1;
        std::uint32_t firstVirtual = 0u;
    };
    std::string name;
    std::string nameSpace;
    std::uint64_t flags = 0u;
    std::uint32_t size = 0u;
    std::int32_t base = -1;  // types
    std::vector<Interface> interfaces;
    std::int32_t destructor = -1;  // functions, like the following
    std::vector<std::int32_t> constructors;
    std::vector<std::int32_t> factories;
    std::vector<std::int32_t> methods;
    std::vector<std::int32_t> virtualFunctions;
    std::vector<Property> properties;  // those of the base class come first

    bool isInterface() const {
        return (flags & (std::uint64_t{1} << 21)) != 0u && size == 0u;
    }
};

struct ScriptModule {
    struct Enumeration {
        std::string name;
        std::string nameSpace;
    };
    struct Alias {
        std::string name;
        std::string nameSpace;
        Token token = Token::Void;
    };
    struct Global {
        std::string name;
        std::string nameSpace;
        DataType type;
        std::int32_t initialiser = -1;  // functions
    };
    struct UsedFunction {
        char origin = 'n';  // n none, m this module, s shared, a the host
        Signature signature;
    };
    struct UsedGlobal {
        std::string name;
        std::string nameSpace;
        DataType type;
        bool ofModule = false;
    };
    struct UsedProperty {
        std::int32_t object = -1;  // types
        std::string name;
    };
    std::vector<TypeName> types;
    std::vector<Enumeration> enumerations;
    std::vector<ScriptClass> classes;
    std::vector<Alias> aliases;
    std::vector<Global> globals;
    std::vector<Function> functions;  // every one, in the order of the stream
    std::vector<std::int32_t> functionTypes;
    std::vector<std::int32_t> scriptFunctions;
    std::vector<std::int32_t> globalFunctions;

    // What the instructions' operands count.
    std::vector<std::int32_t> usedTypes;  // types, -1 for none
    std::vector<DataType> usedTypeIds;
    std::vector<UsedFunction> usedFunctions;
    std::vector<UsedGlobal> usedGlobals;
    std::vector<std::string> strings;  // UTF-16, little endian
    std::vector<UsedProperty> usedProperties;
};

// Reads the byte code that begins at data[*offset] and leaves *offset right
// after it: the map does not store its length. False if it is damaged or
// needs something that no map of the mod can have.
bool ReadScriptModule(const std::uint8_t *data, std::size_t size,
                      std::size_t *offset, ScriptModule *out);

}  // namespace forevervalidator::scripts

#endif
