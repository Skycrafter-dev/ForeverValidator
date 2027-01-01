#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_PROGRAM_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_PROGRAM_H

#include <cstdint>

#include "engine/scripts/script_instructions.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_SCRIPT_HD __host__ __device__
#define FV_SCRIPT_CALL __host__ __device__ __noinline__
#else
#define FV_SCRIPT_HD
#define FV_SCRIPT_CALL
#endif

// A map's scripts, linked and checked, as every engine runs them: plain words
// that a graphics card can hold.
namespace forevervalidator::scripts {

enum class Op : std::uint16_t {
#define FV_SCRIPT_OP(number, name, operands, places, stack) name = number,
    FOREVERVALIDATOR_SCRIPT_INSTRUCTIONS(FV_SCRIPT_OP)
#undef FV_SCRIPT_OP
};

// Addresses. A script's pointers are 32 bit numbers here as in the game.
//   MemoryBase + n    byte n of the race's ScriptMemory
//   ConstantBase + n  byte n of ScriptProgram::constants
//   StackBase + n     byte n of the stack, which no event leaves behind
//   FunctionBase + n  ScriptProgram::functions[n]
//   HostBase | ...    something of the game (script_host.h)
inline constexpr std::uint32_t MemoryBase = 0x00010000u;
inline constexpr std::uint32_t ConstantBase = 0x10000000u;
inline constexpr std::uint32_t StackBase = 0x20000000u;
inline constexpr std::uint32_t FunctionBase = 0x40000000u;
inline constexpr std::uint32_t HostBase = 0x80000000u;

struct ScriptOp {
    std::uint16_t code = 0u;
    std::int16_t a = 0;
    std::int16_t b = 0;
    std::int16_t c = 0;
    // Jumps: the instruction to go on with. Calls: the function. Memory:
    // an address. Types: ScriptProgram::types.
    std::uint32_t value = 0u;
    // The upper half of a 64 bit constant. SetG4: the value. ALLOC: the
    // constructor + 1. CALLINTF: the interface's class + 1. Calls of the mod:
    // the type of the object. They and ALLOC have the words of arguments in
    // `a`; `b` is 1 for a method, for ALLOC for an object of the scripts.
    std::uint32_t second = 0u;
};

struct ScriptFunction {
    std::uint32_t code = 0u;
    std::uint32_t variableWords = 0u;
    std::uint32_t argumentWords = 0u;  // with the object and the result's place
    std::uint32_t stackWords = 0u;     // variables and what it pushes
    // In ScriptProgram::lives.
    std::uint32_t firstLife = 0u;
    std::uint32_t lifeCount = 0u;
    // In ScriptProgram::variables: pointers that start as null.
    std::uint32_t firstPointer = 0u;
    std::uint32_t pointerCount = 0u;
    // In ScriptProgram::guards.
    std::uint32_t firstGuard = 0u;
    std::uint32_t guardCount = 0u;
};

// An object in a function's frame that an exception has to end when it ends
// one of the instructions from `begin` to before `end`.
struct ScriptObjectLife {
    static constexpr std::uint32_t Undeclared = 0xffffffffu;
    std::uint32_t begin = 0u;
    std::uint32_t end = 0u;
    // The variable's declaration; objects without a name have none.
    std::uint32_t declared = Undeclared;
    std::int32_t offset = 0;
    std::uint32_t type = 0u;
    // The place holds a pointer, null when there is no object.
    bool onHeap = false;
};

// try { } catch { }: what `handler` goes on from.
struct ScriptGuard {
    std::uint32_t begin = 0u;
    std::uint32_t handler = 0u;
};

enum class ScriptTypeKind : std::uint32_t {
    Plain,   // bytes, also what counts no references
    Text,
    List,    // array<element>
    Object,  // of a script's class: a pointer
    Handle,  // to such an object
    Values,  // what { } holds: a count and the elements
    Stream,  // bytes to read or write
    Host,    // a pointer to something of the game
};

// So deep may values hold values that have to be created or copied.
inline constexpr int MaximumScriptDepth = 4;

// How two values of a Plain type compare.
enum class ScriptNumber : std::uint32_t {
    Whole,
    Real,  // floats only
    Wide,  // a double
};

struct ScriptType {
    ScriptTypeKind kind = ScriptTypeKind::Plain;
    std::uint32_t bytes = 4u;
    std::uint32_t element = 0u;  // List, Values: a type. Object: a class.
    ScriptNumber number = ScriptNumber::Whole;
    std::uint32_t name = 0u;  // List: the address of a text
};

struct ScriptMember {
    std::uint32_t offset = 0u;
    std::uint32_t type = 0u;
    // Behind a pointer and created with its owner.
    bool apart = false;
};

struct ScriptInterface {
    std::uint32_t interfaceClass = 0u;
    std::uint32_t firstVirtual = 0u;
};

struct ScriptClassInfo {
    static constexpr std::uint32_t None = 0xffffffffu;
    std::uint32_t bytes = 0u;
    std::uint32_t base = None;
    std::uint32_t firstMember = 0u;
    std::uint32_t memberCount = 0u;
    std::uint32_t firstVirtual = 0u;
    std::uint32_t virtualCount = 0u;
    std::uint32_t firstInterface = 0u;
    std::uint32_t interfaceCount = 0u;
};

enum class ScriptEvent : std::uint32_t {
    GetStartBlock,
    Tick,
    BindInput,
    VehicleInput,
    VehicleCollision,
    Chat,
    Start,
    CheckPoint,
    Lap,
    Finish,
    TunnelData,
    Frame,
    ParameterSet,
    TriggerCondition,
    TriggerEnter,
    TriggerInside,
    TriggerLeave,
    Count,
};

inline constexpr std::uint32_t ScriptEventCount =
        static_cast<std::uint32_t>(ScriptEvent::Count);

struct ScriptModuleInfo {
    static constexpr std::uint32_t None = 0xffffffffu;
    std::uint32_t events[ScriptEventCount] = {};  // functions
    // In ScriptProgram::initialisers.
    std::uint32_t firstInitialiser = 0u;
    std::uint32_t initialiserCount = 0u;
};

struct ScriptDigestOp;

// Pointers into the memory of the processor or of a graphics card.
struct ScriptProgram {
    const ScriptOp *code = nullptr;
    const ScriptFunction *functions = nullptr;
    const ScriptObjectLife *lives = nullptr;
    const ScriptGuard *guards = nullptr;
    const std::int32_t *variables = nullptr;
    const ScriptType *types = nullptr;
    const ScriptClassInfo *classes = nullptr;
    const ScriptMember *members = nullptr;
    const ScriptInterface *interfaces = nullptr;
    const std::uint32_t *virtualFunctions = nullptr;
    const ScriptModuleInfo *modules = nullptr;
    const std::uint32_t *initialisers = nullptr;
    // What a script can read and never changes: texts and facts of the map.
    const std::uint32_t *constants = nullptr;
    std::uint32_t constantWords = 0u;
    std::uint32_t codeSize = 0u;
    std::uint32_t functionCount = 0u;
    std::uint32_t classCount = 0u;
    std::uint32_t moduleCount = 0u;
    // What the events come to (script_digest.h); null: nothing of it is there.
    const ScriptDigestOp *digest = nullptr;
    const std::uint32_t *digestStarts = nullptr;
    // The module whose events the game calls; those from ParameterSet on are
    // called in the module that a map names.
    std::uint32_t mainModule = ScriptModuleInfo::None;
    std::uint32_t globalWords = 0u;
    // Of a race's ScriptMemory and of the stack.
    std::uint32_t memoryWords = 0u;
    std::uint32_t stackWords = 0u;
    // So many words in the middle of the stack have no place in memory, above
    // the first stackFrames words: hardly a script comes there. One that does
    // ends, and ScriptMachine::NeedsStack() tells it from the others.
    std::uint32_t stackGap = 0u;
    std::uint32_t stackFrames = 0u;
    // So many instructions may one event take. The mod has no limit; a map
    // that builds its road in the start event needs more than 4 million.
    std::uint32_t longestEvent = 50000000u;
};

}  // namespace forevervalidator::scripts

#endif
