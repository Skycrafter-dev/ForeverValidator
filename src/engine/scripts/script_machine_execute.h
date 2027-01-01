#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_MACHINE_EXECUTE_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_MACHINE_EXECUTE_H

#include "engine/scripts/script_machine.h"

namespace forevervalidator::scripts {

// Both functions follow asCContext::ExecuteNext of AngelScript 2.37 on 32 bit
// processors. The frame's place n is fp - n; the stack grows down.
//
#if !defined(__CUDACC__) && !defined(__HIPCC__) && \
        !defined(FOREVERVALIDATOR_SCRIPTS_AS_ON_A_CARD)

// The same on a processor, where what the loop above does for every
// instruction alike costs more than the instruction itself: each does here
// only what it needs. One that names a place where something is to be looked
// at, or that is not here, is Execute's; nothing of it is done here.
template <class Host>
std::uint32_t ScriptMachine<Host>::ExecuteCommon(std::uint32_t left,
                                                 std::uint32_t &) {
    if (program_.stackGap != 0u) return left;
    const ScriptOp *const code = program_.code;
    std::uint32_t *const stack = stack_;
    const std::uint32_t room = program_.stackWords;
    std::uint32_t *const words = memory_.Words();
    const std::uint32_t used = memory_.Used();
    std::uint32_t pc = pc_, sp = sp_, fp = fp_;
    std::uint32_t frames = frames_ * FrameWords;
    std::uint64_t value = value_;
    // Where a word that the scripts read or write is, or null.
    const auto readable = [&](std::uint32_t address) -> const std::uint32_t * {
        if ((address & 3u) != 0u) return nullptr;
        if (address < ConstantBase) {
            const std::uint32_t word = (address - MemoryBase) / 4u;
            return address >= MemoryBase && word >= ScriptMemory::HeaderWords &&
                                   word < used
                           ? words + word
                           : nullptr;
        }
        if (address >= HostBase) return nullptr;
        if (address >= StackBase) {
            const std::uint32_t word = (address - StackBase) / 4u;
            return word < room ? stack + word : nullptr;
        }
        const std::uint32_t word = (address - ConstantBase) / 4u;
        return word < program_.constantWords ? program_.constants + word
                                             : nullptr;
    };
    const auto writable = [&](std::uint32_t address) -> std::uint32_t * {
        if ((address & 3u) != 0u) return nullptr;
        if (address < ConstantBase) {
            const std::uint32_t word = (address - MemoryBase) / 4u;
            return address >= MemoryBase && word >= ScriptMemory::HeaderWords &&
                                   word < used
                           ? words + word
                           : nullptr;
        }
        if (address < StackBase || address >= HostBase) return nullptr;
        const std::uint32_t word = (address - StackBase) / 4u;
        return word < room && word >= frames ? stack + word : nullptr;
    };
    const auto at = [&](std::int16_t place) {
        return fp - static_cast<std::uint32_t>(std::int32_t{place});
    };
    const auto real = [](std::uint32_t word) { return math::FloatOf(word); };
    const auto order = [&] {
        return static_cast<std::int32_t>(static_cast<std::uint32_t>(value));
    };
    const auto compared = [](auto first, auto second) -> std::uint64_t {
        return first == second ? 0u : first < second ? 0xffffffffu : 1u;
    };
    for (; left != 0u; --left) {
        const ScriptOp &op = code[pc];
        const Op which = static_cast<Op>(op.code);
        switch (which) {
#define FV_SCRIPT_PLACE(name, place) \
    const std::uint32_t name = at(place); \
    if (name >= room) goto others
#define FV_SCRIPT_PUSH(word) \
    { \
        const std::uint32_t pushed = (word); \
        if (sp - 1u >= room) goto others; \
        stack[--sp] = pushed; \
        break; \
    }
#define FV_SCRIPT_TWO(what) \
    { \
        FV_SCRIPT_PLACE(to, op.a); \
        FV_SCRIPT_PLACE(first, op.b); \
        FV_SCRIPT_PLACE(second, op.c); \
        const std::uint32_t x = stack[first], y = stack[second]; \
        stack[to] = (what); \
        break; \
    }
#define FV_SCRIPT_ONE_AND_VALUE(what) \
    { \
        FV_SCRIPT_PLACE(to, op.a); \
        FV_SCRIPT_PLACE(first, op.b); \
        const std::uint32_t x = stack[first], y = op.value; \
        stack[to] = (what); \
        break; \
    }
#define FV_SCRIPT_OWN(what) \
    { \
        FV_SCRIPT_PLACE(to, op.a); \
        const std::uint32_t x = stack[to]; \
        stack[to] = (what); \
        break; \
    }
#define FV_SCRIPT_JUMP(when) \
    if (when) { \
        pc = op.value; \
        continue; \
    } \
    break
        case Op::PopPtr: ++sp; break;
        case Op::PshGPtr:
        case Op::PshG4: {
            const std::uint32_t *const from = readable(op.value);
            if (from == nullptr) goto others;
            FV_SCRIPT_PUSH(*from);
        }
        case Op::PshC4:
        case Op::TYPEID:
        case Op::OBJTYPE:
        case Op::PGA:
        case Op::FuncPtr: FV_SCRIPT_PUSH(op.value);
        case Op::PshC8:
            if (sp - 2u >= room - 1u) goto others;
            stack[sp - 1u] = op.second;
            stack[sp - 2u] = op.value;
            sp -= 2u;
            break;
        case Op::PshV4:
        case Op::PshVPtr: {
            FV_SCRIPT_PLACE(from, op.a);
            FV_SCRIPT_PUSH(stack[from]);
        }
        case Op::PSF: FV_SCRIPT_PUSH(StackBase + at(op.a) * 4u);
        case Op::VAR:
            FV_SCRIPT_PUSH(static_cast<std::uint32_t>(std::int32_t{op.a}));
        case Op::PshNull: FV_SCRIPT_PUSH(0u);
        case Op::PshRPtr: FV_SCRIPT_PUSH(static_cast<std::uint32_t>(value));
        case Op::PopRPtr:
            if (sp >= room) goto others;
            value = stack[sp++];
            break;
        case Op::RDSPtr: {
            if (sp >= room) goto others;
            const std::uint32_t *const from = readable(stack[sp]);
            if (from == nullptr) goto others;
            stack[sp] = *from;
            break;
        }
        case Op::ADDSi:
            if (sp >= room || stack[sp] == 0u) goto others;
            stack[sp] += static_cast<std::uint32_t>(std::int32_t{op.a});
            break;
        case Op::CHKREF:
            if (sp >= room || stack[sp] == 0u) goto others;
            break;
        case Op::ChkNullV: {
            FV_SCRIPT_PLACE(from, op.a);
            if (stack[from] == 0u) goto others;
            break;
        }
        case Op::ClrVPtr: {
            FV_SCRIPT_PLACE(to, op.a);
            stack[to] = 0u;
            break;
        }

        case Op::CALL:
        case Op::RET:
            pc_ = pc + 1u;
            sp_ = sp;
            value_ = value;
            if (which == Op::CALL) {
                Enter(op.value);
            } else {
                Leave();
            }
            pc = pc_;
            sp = sp_;
            fp = fp_;
            frames = frames_ * FrameWords;
            if (state_ != ScriptResult::Running) return left - 1u;
            continue;

        case Op::JMP: pc = op.value; continue;
        case Op::JZ: FV_SCRIPT_JUMP(order() == 0);
        case Op::JNZ: FV_SCRIPT_JUMP(order() != 0);
        case Op::JS: FV_SCRIPT_JUMP(order() < 0);
        case Op::JNS: FV_SCRIPT_JUMP(order() >= 0);
        case Op::JP: FV_SCRIPT_JUMP(order() > 0);
        case Op::JNP: FV_SCRIPT_JUMP(order() <= 0);
        case Op::JLowZ: FV_SCRIPT_JUMP((value & 0xffu) == 0u);
        case Op::JLowNZ: FV_SCRIPT_JUMP((value & 0xffu) != 0u);
        case Op::TZ: value = order() == 0 ? 1u : 0u; break;
        case Op::TNZ: value = order() != 0 ? 1u : 0u; break;
        case Op::TS: value = order() < 0 ? 1u : 0u; break;
        case Op::TNS: value = order() >= 0 ? 1u : 0u; break;
        case Op::TP: value = order() > 0 ? 1u : 0u; break;
        case Op::TNP: value = order() <= 0 ? 1u : 0u; break;
        case Op::ClrHi: value &= ~std::uint64_t{0xffffff00u}; break;

        case Op::CMPi:
        case Op::CMPu:
        case Op::CmpPtr:
        case Op::CMPf: {
            FV_SCRIPT_PLACE(first, op.a);
            FV_SCRIPT_PLACE(second, op.b);
            const std::uint32_t x = stack[first], y = stack[second];
            value = which == Op::CMPf ? compared(real(x), real(y))
                    : which == Op::CMPi
                            ? compared(static_cast<std::int32_t>(x),
                                       static_cast<std::int32_t>(y))
                            : compared(x, y);
            break;
        }
        case Op::CMPIi: {
            FV_SCRIPT_PLACE(first, op.a);
            value = compared(static_cast<std::int32_t>(stack[first]),
                             static_cast<std::int32_t>(op.value));
            break;
        }
        case Op::CMPIu: {
            FV_SCRIPT_PLACE(first, op.a);
            value = compared(stack[first], op.value);
            break;
        }
        case Op::CMPIf: {
            FV_SCRIPT_PLACE(first, op.a);
            value = compared(real(stack[first]), real(op.value));
            break;
        }

        case Op::SetV1:
        case Op::SetV2:
        case Op::SetV4: {
            FV_SCRIPT_PLACE(to, op.a);
            stack[to] = op.value;
            break;
        }
        case Op::SetG4: {
            std::uint32_t *const to = writable(op.value);
            if (to == nullptr) goto others;
            *to = op.second;
            break;
        }
        case Op::CpyVtoV4: {
            FV_SCRIPT_PLACE(to, op.a);
            FV_SCRIPT_PLACE(from, op.b);
            stack[to] = stack[from];
            break;
        }
        case Op::CpyVtoR4: {
            FV_SCRIPT_PLACE(from, op.a);
            value = (value & ~std::uint64_t{0xffffffffu}) | stack[from];
            break;
        }
        case Op::CpyVtoG4:
        case Op::WRTV4: {
            FV_SCRIPT_PLACE(from, op.a);
            std::uint32_t *const to =
                    writable(which == Op::WRTV4
                                     ? static_cast<std::uint32_t>(value)
                                     : op.value);
            if (to == nullptr) goto others;
            *to = stack[from];
            break;
        }
        case Op::CpyRtoV4: {
            FV_SCRIPT_PLACE(to, op.a);
            stack[to] = static_cast<std::uint32_t>(value);
            break;
        }
        case Op::CpyGtoV4:
        case Op::LdGRdR4:
        case Op::RDR4: {
            FV_SCRIPT_PLACE(to, op.a);
            const std::uint32_t *const from =
                    readable(which == Op::RDR4
                                     ? static_cast<std::uint32_t>(value)
                                     : op.value);
            if (from == nullptr) goto others;
            stack[to] = *from;
            if (which == Op::LdGRdR4) value = op.value;
            break;
        }
        case Op::RDR1: {
            FV_SCRIPT_PLACE(to, op.a);
            const std::uint32_t address = static_cast<std::uint32_t>(value);
            const std::uint32_t *const from = readable(address & ~3u);
            if (from == nullptr) goto others;
            stack[to] = *from >> (address & 3u) * 8u & 0xffu;
            break;
        }
        case Op::WRTV1: {
            FV_SCRIPT_PLACE(from, op.a);
            const std::uint32_t address = static_cast<std::uint32_t>(value);
            std::uint32_t *const to = writable(address & ~3u);
            if (to == nullptr) goto others;
            const std::uint32_t shift = (address & 3u) * 8u;
            *to = (*to & ~(0xffu << shift)) | (stack[from] & 0xffu) << shift;
            break;
        }
        case Op::INCi:
        case Op::DECi: {
            std::uint32_t *const to =
                    writable(static_cast<std::uint32_t>(value));
            if (to == nullptr) goto others;
            *to += which == Op::INCi ? 1u : 0xffffffffu;
            break;
        }

        // Objects: here only what no count of references hangs on.
        case Op::FREE: {
            FV_SCRIPT_PLACE(to, op.a);
            if (stack[to] == 0u) break;
            if (Type(op.value).kind != ScriptTypeKind::Host) goto others;
            stack[to] = 0u;
            break;
        }
        case Op::RefCpyV: {
            FV_SCRIPT_PLACE(to, op.a);
            const ScriptTypeKind kind = Type(op.value).kind;
            if (sp >= room || kind == ScriptTypeKind::Object ||
                kind == ScriptTypeKind::Handle) {
                goto others;
            }
            stack[to] = stack[sp];
            break;
        }
        case Op::STOREOBJ: {
            FV_SCRIPT_PLACE(to, op.a);
            stack[to] = object_;
            object_ = 0u;
            break;
        }
        case Op::LOADOBJ: {
            FV_SCRIPT_PLACE(from, op.a);
            object_ = stack[from];
            stack[from] = 0u;
            break;
        }

        case Op::LDG: value = op.value; break;
        case Op::LDV: value = StackBase + at(op.a) * 4u; break;
        case Op::LoadThisR: {
            if (fp >= room || stack[fp] == 0u) goto others;
            value = stack[fp] + static_cast<std::uint32_t>(std::int32_t{op.a});
            break;
        }
        case Op::LoadRObjR: {
            FV_SCRIPT_PLACE(from, op.a);
            if (stack[from] == 0u) goto others;
            value = stack[from] +
                    static_cast<std::uint32_t>(std::int32_t{op.b});
            break;
        }
        case Op::LoadVObjR:
            value = StackBase + at(op.a) * 4u +
                    static_cast<std::uint32_t>(std::int32_t{op.b});
            break;

        case Op::NOT: FV_SCRIPT_OWN(x == 0u ? 1u : 0u);
        case Op::NEGi: FV_SCRIPT_OWN(0u - x);
        case Op::NEGf: FV_SCRIPT_OWN(x ^ 0x80000000u);
        case Op::IncVi: FV_SCRIPT_OWN(x + 1u);
        case Op::DecVi: FV_SCRIPT_OWN(x - 1u);
        case Op::iTOf:
            FV_SCRIPT_OWN(math::BitsOf(
                    static_cast<float>(static_cast<std::int32_t>(x))));
        case Op::ADDi: FV_SCRIPT_TWO(x + y);
        case Op::SUBi: FV_SCRIPT_TWO(x - y);
        case Op::MULi: FV_SCRIPT_TWO(x * y);
        case Op::BAND: FV_SCRIPT_TWO(x & y);
        case Op::BOR: FV_SCRIPT_TWO(x | y);
        case Op::ADDf: FV_SCRIPT_TWO(math::BitsOf(real(x) + real(y)));
        case Op::SUBf: FV_SCRIPT_TWO(math::BitsOf(real(x) - real(y)));
        case Op::MULf: FV_SCRIPT_TWO(math::BitsOf(real(x) * real(y)));
        case Op::ADDIi: FV_SCRIPT_ONE_AND_VALUE(x + y);
        case Op::SUBIi: FV_SCRIPT_ONE_AND_VALUE(x - y);
        case Op::MULIi: FV_SCRIPT_ONE_AND_VALUE(x * y);
        case Op::ADDIf:
            FV_SCRIPT_ONE_AND_VALUE(math::BitsOf(real(x) + real(y)));
        case Op::SUBIf:
            FV_SCRIPT_ONE_AND_VALUE(math::BitsOf(real(x) - real(y)));
        case Op::MULIf:
            FV_SCRIPT_ONE_AND_VALUE(math::BitsOf(real(x) * real(y)));
        case Op::SUSPEND:
        case Op::JitEntry: break;
        default: goto others;
#undef FV_SCRIPT_PLACE
#undef FV_SCRIPT_PUSH
#undef FV_SCRIPT_TWO
#undef FV_SCRIPT_ONE_AND_VALUE
#undef FV_SCRIPT_OWN
#undef FV_SCRIPT_JUMP
        }
        ++pc;
    }
others:
    pc_ = pc;
    sp_ = sp;
    value_ = value;
    return left;
}

#else

namespace detail {

// The cars of a warp that run a script side by side. Once one of them has taken
// another branch they would come to the same instructions one after the other
// from then on, each of them at the whole warp's cost: so those go first that
// are the least far in the program, and meet the others where the branches do.
class Lanes {
public:
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    FV_SCRIPT_HD Lanes() : mask_(__activemask()) {}
    // The least of the lanes' numbers. All that began together have to ask.
    FV_SCRIPT_HD std::uint32_t Least(std::uint32_t number, std::uint32_t) const {
        return __reduce_min_sync(mask_, number);
    }

private:
    std::uint32_t mask_;
#elif (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700) || \
        (defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__)
#if defined(__CUDA_ARCH__)
    FV_SCRIPT_HD Lanes() : mask_(__activemask()) {}
#else
    FV_SCRIPT_HD Lanes() {}
#endif
    // Bit by bit from the highest of most, which no number is above.
    FV_SCRIPT_HD std::uint32_t Least(std::uint32_t number,
                                     std::uint32_t most) const {
        std::uint32_t least = 0u;
        bool among = true;
#if defined(__CUDA_ARCH__)
        const int above = __clz(static_cast<int>(most | 1u));
#else
        const int above = __builtin_clz(most | 1u);
#endif
        for (std::uint32_t bit = 0x80000000u >> above; bit != 0u; bit >>= 1u) {
            const bool without = among && (number & bit) == 0u;
            if (__any_sync(mask_, without)) {
                among = without;
            } else {
                least |= bit;
            }
        }
        return least;
    }

private:
#if defined(__CUDA_ARCH__)
    std::uint32_t mask_;
#else
    static constexpr std::uint64_t mask_ = ~std::uint64_t{0u};
#endif
#else
    FV_SCRIPT_HD Lanes() {}
    FV_SCRIPT_HD std::uint32_t Least(std::uint32_t number, std::uint32_t) const {
        return number;
    }
#endif
};

}  // namespace detail

// How many instructions at the most go in the round of another.
constexpr std::uint32_t MostFollowing = 8u;
// The places where the cars of a warp part.
FV_SCRIPT_HD constexpr bool Jumps(Op op) {
    return (op >= Op::JMP && op <= Op::JNP) || op == Op::JLowZ ||
           op == Op::JLowNZ;
}

// The common instructions one after another with the machine's own numbers at
// hand; memory has them again only at one that is not among them, or that names
// a place where something is to be looked at: that one is Execute's, nothing
// of it is done here. On a graphics card each number of the machine that is read
// from memory costs a wait of hundreds of cycles, and all cars of a warp wait for
// the last one that leaves this loop. "rounds": how many of the loop's rounds
// there still are for the event. After them each car goes on by itself with
// Execute, so that no car can wait here for ever, whatever the others do.
template <class Host>
FV_SCRIPT_HD std::uint32_t ScriptMachine<Host>::ExecuteCommon(
        std::uint32_t left, std::uint32_t &rounds) {
    const ScriptOp *const code = program_.code;
    std::uint32_t *const stack = stack_;
    const std::uint32_t gap = program_.stackGap;
    const std::uint32_t lowest = gap + program_.stackFrames;
    const std::uint32_t room = program_.stackWords - lowest;
    const std::uint32_t last = program_.codeSize - 1u;
    std::uint32_t *const words = memory_.Words();
    const ScriptType *const types = program_.types;
    const bool dropped = dropped_ != 0u;
    std::uint32_t used = memory_.Used();
    std::uint32_t fp = fp_, frames = frames_ * FrameWords;
    std::uint32_t pc = pc_, sp = sp_;
    std::uint64_t value = value_;
    std::uint32_t object = object_;
    if (pc >= last || rounds == 0u) return left;
    ScriptOp op = code[pc], next = code[pc + 1u];
    const detail::Lanes lanes;
    bool leaves = false;
    std::uint32_t round = 0u;
    // (all that began together count alike, and leave together)
    for (; round < MostRounds; ++round) {
        // (one that leaves takes all of them along: Execute does one
        // instruction of any kind for each)
        const std::uint32_t turn = lanes.Least(
                leaves || left == 0u || round >= rounds ? 0u : pc + 1u,
                program_.codeSize);
        if (turn == 0u) break;
        if (turn != pc + 1u) continue;
        // Into a function of the scripts and out of it: as Execute does it, but
        // not where that ends the event.
        if (const bool calls = static_cast<Op>(op.code) == Op::CALL;
            calls || static_cast<Op>(op.code) == Op::RET) {
            const std::uint32_t bottom = frames + FrameWords,
                                needs = calls ? program_.functions[op.value]
                                                        .stackWords
                                              : 0u;
            if (calls ? sp < bottom || sp - bottom < needs ||
                                (gap != 0u && (bottom > program_.stackFrames ||
                                               sp - needs < lowest))
                      : frames <= FrameWords) {
                leaves = true;
                continue;
            }
            pc_ = pc + 1u;
            sp_ = sp;
            if (calls) {
                Enter(op.value);
            } else {
                Leave();
            }
            --left;
            pc = pc_;
            sp = sp_;
            fp = fp_;
            frames = frames_ * FrameWords;
            if (state_ != ScriptResult::Running || pc >= last) {
                leaves = true;
                continue;
            }
            op = code[pc];
            next = code[pc + 1u];
            continue;
        }
        // The places of the instruction, and what the first ones hold.
        const std::uint32_t a = fp - static_cast<std::uint32_t>(
                                             std::int32_t{op.a});
        const std::uint32_t b = fp - static_cast<std::uint32_t>(
                                             std::int32_t{op.b});
        const std::uint32_t c = fp - static_cast<std::uint32_t>(
                                             std::int32_t{op.c});
        const bool hasA = a - lowest < room, hasB = b - lowest < room,
                   hasC = c - lowest < room;
        const bool hasTop = sp - lowest < room;
        const std::uint32_t spBefore = sp;
        const std::uint64_t valueBefore = value;
        const std::uint32_t objectBefore = object;
        const std::int32_t order = static_cast<std::int32_t>(
                static_cast<std::uint32_t>(value));
        // What the instruction does in the end: a word to store at `to` on
        // the stack, and where to go on.
        constexpr std::uint32_t Nowhere = 0xffffffffu;
        std::uint32_t to = Nowhere, word = 0u, target = pc + 1u;
        std::uint32_t clears = Nowhere;  // (a place that is 0 then)
        // Reading at an address, for the memory of the scripts and the stack.
        std::uint32_t from = 0u;
        enum { Done, Loads, Stores, Adds } then = Done;
        bool byte = false;
        // (what the mod's lists and the instructions read on their way)
        const auto look = [&](std::uint32_t address, std::uint32_t *found) {
            const std::uint32_t inMemory = (address - MemoryBase) / 4u,
                                onStack = (address - StackBase) / 4u;
            const std::uint32_t *at = nullptr;
            if ((address & 3u) != 0u || address >= HostBase) return false;
            if (address >= StackBase) {
                if (onStack - lowest >= room) return false;
                at = stack + (onStack - gap);
            } else if (address >= ConstantBase) {
                const std::uint32_t index = (address - ConstantBase) / 4u;
                if (index >= program_.constantWords) return false;
                at = program_.constants + index;
            } else {
                if (address < MemoryBase ||
                    inMemory < ScriptMemory::HeaderWords || inMemory >= used) {
                    return false;
                }
                at = words + inMemory;
            }
            *found = *at;
            return true;
        };
        bool known = true, pushes = false;
        switch (static_cast<Op>(op.code)) {
        case Op::PopPtr: ++sp; break;
        case Op::PshGPtr:
        case Op::PshG4:
            from = op.value;
            pushes = true;
            then = Loads;
            break;
        case Op::PshC4:
        case Op::TYPEID:
        case Op::OBJTYPE:
        case Op::PGA:
        case Op::FuncPtr:
            word = op.value;
            pushes = true;
            break;
        case Op::PshV4:
        case Op::PshVPtr:
            known = hasA;
            if (known) word = stack[a - gap];
            pushes = true;
            break;
        case Op::PSF:
            word = StackBase + a * 4u;
            pushes = true;
            break;
        case Op::VAR:
            word = static_cast<std::uint32_t>(std::int32_t{op.a});
            pushes = true;
            break;
        case Op::PshNull: pushes = true; break;
        case Op::PshRPtr:
            word = static_cast<std::uint32_t>(value);
            pushes = true;
            break;
        case Op::PopRPtr:
            known = hasTop;
            if (known) value = stack[sp - gap];
            ++sp;
            break;
        case Op::RDSPtr:
            known = hasTop;
            if (known) from = stack[sp - gap];
            to = sp;
            then = Loads;
            break;
        case Op::ADDSi:
            known = hasTop;
            if (known) word = stack[sp - gap];
            known = known && word != 0u;
            word += static_cast<std::uint32_t>(std::int32_t{op.a});
            to = sp;
            break;
        case Op::CHKREF: known = hasTop && stack[sp - gap] != 0u; break;
        case Op::ChkNullV: known = hasA && stack[a - gap] != 0u; break;
        case Op::ClrVPtr: to = a; break;
        // Objects: here only what no count of references hangs on.
        case Op::FREE: {
            const std::uint32_t old = hasA ? stack[a - gap] : 0u;
            known = hasA && (old == 0u || types[op.value].kind ==
                                                  ScriptTypeKind::Host);
            to = a;
            break;
        }
        case Op::RefCpyV: {
            const ScriptTypeKind kind = types[op.value].kind;
            known = hasTop && kind != ScriptTypeKind::Object &&
                    kind != ScriptTypeKind::Handle;
            if (known) word = stack[sp - gap];
            to = a;
            break;
        }
        case Op::STOREOBJ:
            word = object;
            object = 0u;
            to = a;
            break;
        case Op::LOADOBJ:
            known = hasA;
            if (known) object = stack[a - gap];
            to = a;
            break;
        case Op::GETOBJ:
        case Op::GETOBJREF: {
            const std::uint32_t top = sp + static_cast<std::uint16_t>(op.a);
            known = top - lowest < room;
            const std::uint32_t variable = known ? fp - stack[top - gap] : 0u;
            known = known && variable - lowest < room;
            if (known) word = stack[variable - gap];
            if (static_cast<Op>(op.code) == Op::GETOBJ) clears = variable;
            to = top;
            break;
        }
        case Op::CALLSYS:
        case Op::Thiscall1: {
            // (the first two words that the script pushed)
            known = !dropped && hasTop && sp + 1u - lowest < room &&
                    target < last;   // (a random number is drawn only once)
            if (!known) break;
            const std::uint32_t first = stack[sp - gap],
                                second = stack[sp + 1u - gap];
            std::uint32_t answer = 0u;
            known = op.b == 0 || first != 0u;
            if (!known) break;
            if (static_cast<HostFunction>(op.value) == HostFunction::ListIndex) {
                const ScriptType &element = types[types[op.second].element];
                std::uint32_t count = 0u, values = 0u;
                known = look(first, &count) && second < count &&
                        look(first + 4u, &values);
                if (!known) break;
                answer = values + second * element.bytes;
                if (element.kind == ScriptTypeKind::Object) {
                    known = look(answer, &answer);
                }
                value = answer;
            } else {
                const HostAnswer kind = host_.Answer(
                        static_cast<HostFunction>(op.value), first, second,
                        &answer);
                known = kind != HostAnswer::None;
                if (kind == HostAnswer::Number) value = answer;
                if (kind == HostAnswer::Object) object = answer;
            }
            sp += static_cast<std::uint16_t>(op.a);
            break;
        }

        case Op::JMP: target = op.value; break;
        case Op::JZ: target = order == 0 ? op.value : target; break;
        case Op::JNZ: target = order != 0 ? op.value : target; break;
        case Op::JS: target = order < 0 ? op.value : target; break;
        case Op::JNS: target = order >= 0 ? op.value : target; break;
        case Op::JP: target = order > 0 ? op.value : target; break;
        case Op::JNP: target = order <= 0 ? op.value : target; break;
        case Op::JLowZ:
            target = (value & 0xffu) == 0u ? op.value : target;
            break;
        case Op::JLowNZ:
            target = (value & 0xffu) != 0u ? op.value : target;
            break;
        case Op::TZ: value = order == 0 ? 1u : 0u; break;
        case Op::TNZ: value = order != 0 ? 1u : 0u; break;
        case Op::TS: value = order < 0 ? 1u : 0u; break;
        case Op::TNS: value = order >= 0 ? 1u : 0u; break;
        case Op::TP: value = order > 0 ? 1u : 0u; break;
        case Op::TNP: value = order <= 0 ? 1u : 0u; break;
        case Op::ClrHi: value &= ~std::uint64_t{0xffffff00u}; break;

        case Op::CMPi:
        case Op::CMPu:
        case Op::CmpPtr:
        case Op::CMPf:
        case Op::CMPIi:
        case Op::CMPIu:
        case Op::CMPIf: {
            const Op which = static_cast<Op>(op.code);
            const bool constant = which == Op::CMPIi || which == Op::CMPIu ||
                                  which == Op::CMPIf;
            known = hasA && (constant || hasB);
            if (!known) break;
            const std::uint32_t x = stack[a - gap];
            const std::uint32_t y = constant ? op.value : stack[b - gap];
            if (which == Op::CMPf || which == Op::CMPIf) {
                const float first = math::FloatOf(x), second = math::FloatOf(y);
                value = first == second ? 0u : first < second ? 0xffffffffu : 1u;
            } else if (which == Op::CMPi || which == Op::CMPIi) {
                const std::int32_t first = static_cast<std::int32_t>(x),
                                   second = static_cast<std::int32_t>(y);
                value = first == second ? 0u : first < second ? 0xffffffffu : 1u;
            } else {
                value = x == y ? 0u : x < y ? 0xffffffffu : 1u;
            }
            break;
        }

        case Op::SetV1:
        case Op::SetV2:
        case Op::SetV4:
            word = op.value;
            to = a;
            break;
        case Op::SetG4:
            word = op.second;
            from = op.value;
            then = Stores;
            break;
        case Op::CpyVtoV4:
            known = hasB;
            if (known) word = stack[b - gap];
            to = a;
            break;
        case Op::CpyVtoR4:
            known = hasA;
            if (known) {
                value = (value & ~std::uint64_t{0xffffffffu}) |
                        stack[a - gap];
            }
            break;
        case Op::CpyVtoG4:
        case Op::WRTV4:
            known = hasA;
            if (known) word = stack[a - gap];
            from = static_cast<Op>(op.code) == Op::WRTV4
                           ? static_cast<std::uint32_t>(value)
                           : op.value;
            then = Stores;
            break;
        case Op::WRTV1:
            known = hasA;
            if (known) word = stack[a - gap];
            from = static_cast<std::uint32_t>(value);
            then = Stores;
            byte = true;
            break;
        case Op::INCi:
        case Op::DECi:
            word = static_cast<Op>(op.code) == Op::INCi ? 1u : 0xffffffffu;
            from = static_cast<std::uint32_t>(value);
            then = Adds;
            break;
        case Op::CpyRtoV4:
            word = static_cast<std::uint32_t>(value);
            to = a;
            break;
        case Op::CpyGtoV4:
        case Op::LdGRdR4:
            from = op.value;
            to = a;
            then = Loads;
            break;
        case Op::RDR4:
            from = static_cast<std::uint32_t>(value);
            to = a;
            then = Loads;
            break;
        case Op::RDR1:
            from = static_cast<std::uint32_t>(value);
            to = a;
            then = Loads;
            byte = true;
            break;
        case Op::LDG: value = op.value; break;
        case Op::LDV: value = StackBase + a * 4u; break;
        case Op::LoadThisR:
        case Op::LoadRObjR: {
            const bool own = static_cast<Op>(op.code) == Op::LoadThisR;
            const std::uint32_t at = own ? fp : a;
            known = at - lowest < room;
            const std::uint32_t object = known ? stack[at - gap] : 0u;
            known = object != 0u;
            if (known) {
                value = object + static_cast<std::uint32_t>(
                                         std::int32_t{own ? op.a : op.b});
            }
            break;
        }
        case Op::LoadVObjR:
            value = StackBase + a * 4u +
                    static_cast<std::uint32_t>(std::int32_t{op.b});
            break;

        case Op::NOT:
        case Op::NEGi:
        case Op::NEGf:
        case Op::IncVi:
        case Op::DecVi:
        case Op::iTOf: {
            known = hasA;
            if (!known) break;
            const std::uint32_t x = stack[a - gap];
            switch (static_cast<Op>(op.code)) {
            case Op::NOT: word = x == 0u ? 1u : 0u; break;
            case Op::NEGi: word = 0u - x; break;
            case Op::NEGf: word = x ^ 0x80000000u; break;
            case Op::IncVi: word = x + 1u; break;
            case Op::DecVi: word = x - 1u; break;
            default:
                word = math::BitsOf(
                        static_cast<float>(static_cast<std::int32_t>(x)));
                break;
            }
            to = a;
            break;
        }
        case Op::ADDi:
        case Op::SUBi:
        case Op::MULi:
        case Op::BAND:
        case Op::BOR:
        case Op::BXOR:
        case Op::ADDf:
        case Op::SUBf:
        case Op::MULf: {
            known = hasB && hasC;
            if (!known) break;
            const std::uint32_t x = stack[b - gap], y = stack[c - gap];
            switch (static_cast<Op>(op.code)) {
            case Op::ADDi: word = x + y; break;
            case Op::SUBi: word = x - y; break;
            case Op::MULi: word = x * y; break;
            case Op::BAND: word = x & y; break;
            case Op::BOR: word = x | y; break;
            case Op::BXOR: word = x ^ y; break;
            case Op::ADDf:
                word = math::BitsOf(math::FloatOf(x) + math::FloatOf(y));
                break;
            case Op::SUBf:
                word = math::BitsOf(math::FloatOf(x) - math::FloatOf(y));
                break;
            default:
                word = math::BitsOf(math::FloatOf(x) * math::FloatOf(y));
                break;
            }
            to = a;
            break;
        }
        case Op::ADDIi:
        case Op::SUBIi:
        case Op::MULIi:
        case Op::ADDIf:
        case Op::SUBIf:
        case Op::MULIf: {
            known = hasB;
            if (!known) break;
            const std::uint32_t x = stack[b - gap], y = op.value;
            switch (static_cast<Op>(op.code)) {
            case Op::ADDIi: word = x + y; break;
            case Op::SUBIi: word = x - y; break;
            case Op::MULIi: word = x * y; break;
            case Op::ADDIf:
                word = math::BitsOf(math::FloatOf(x) + math::FloatOf(y));
                break;
            case Op::SUBIf:
                word = math::BitsOf(math::FloatOf(x) - math::FloatOf(y));
                break;
            default:
                word = math::BitsOf(math::FloatOf(x) * math::FloatOf(y));
                break;
            }
            to = a;
            break;
        }
        case Op::SUSPEND:
        case Op::JitEntry: break;
        default: known = false; break;
        }
        if (pushes) to = --sp;
        const std::uint32_t *place = nullptr;
        const std::uint32_t shift = byte ? (from & 3u) * 8u : 0u;
        const std::uint32_t mask = byte ? 0xffu << shift : 0xffffffffu;
        if (byte) from &= ~3u;
        std::uint32_t atHost = 0u;
        if (known && then != Done) {
            const std::uint32_t inMemory = (from - MemoryBase) / 4u,
                                onStack = (from - StackBase) / 4u;
            if ((from & 3u) != 0u) {
                known = false;
            } else if (from >= HostBase) {
                // (the car, its wheels, the player)
                known = then == Loads && (to == Nowhere || to - lowest < room) &&
                        LoadHost(from, &atHost);
                used = memory_.Used();
                place = &atHost;
            } else if (from >= StackBase && from < HostBase) {
                known = onStack - lowest < room &&
                        (then == Loads || onStack >= frames);
                place = stack + (onStack - gap);
            } else if (from >= ConstantBase) {
                const std::uint32_t index = (from - ConstantBase) / 4u;
                known = then == Loads && index < program_.constantWords;
                place = program_.constants + index;
            } else {
                known = from >= MemoryBase && from < ConstantBase &&
                        inMemory >= ScriptMemory::HeaderWords &&
                        inMemory < used;
                place = words + inMemory;
            }
        }
        if (!known || (to != Nowhere && to - lowest >= room) ||
            target >= last) {   // (as if it had not been looked at)
            sp = spBefore;
            value = valueBefore;
            object = objectBefore;
            leaves = true;
            continue;
        }
        if (then == Loads) word = (*place & mask) >> shift;
        if (then == Stores || then == Adds) {
            std::uint32_t &stored = *const_cast<std::uint32_t *>(place);
            if (then == Adds) {
                stored += word;
            } else if (byte) {
                stored = (stored & ~mask) | (word << shift & mask);
            } else {
                stored = word;
            }
        } else if (to != Nowhere) {
            stack[to - gap] = word;
        }
        if (clears != Nowhere) stack[clears - gap] = 0u;
        if (static_cast<Op>(op.code) == Op::LdGRdR4) value = op.value;
        --left;
        // The instructions behind it that have to wait for nothing from the
        // memory (constants, tests, jumps, what the one before has just put on
        // the stack) go in the same round: more than half of a script's. A
        // jump ends it, so that all cars begin their rounds at the same places.
        std::uint32_t at = clears == Nowhere && then != Stores && then != Adds
                                   ? to
                                   : Nowhere,
                      held = word;  // (a place of the stack and what is in it)
        bool goes = !Jumps(static_cast<Op>(op.code));
        bool jumps = target != pc + 1u;
        for (std::uint32_t more = 0u;; ++more) {
            pc = target;
            op = jumps ? code[pc] : next;
            next = code[pc + 1u];
            if (!goes || more == MostFollowing || left == 0u) break;
            const Op which = static_cast<Op>(op.code);
            const std::uint32_t own = fp - static_cast<std::uint32_t>(
                                                   std::int32_t{op.a});
            // (Nowhere is no place: what comes to it is the next round's)
            if (own == Nowhere || sp == 0u) break;
            const bool top = sp == at;
            const std::int32_t sign = static_cast<std::int32_t>(
                    static_cast<std::uint32_t>(value));
            std::uint32_t putAt = Nowhere, put = 0u, below = sp;
            std::uint64_t result = value;
            std::uint32_t handed = object;
            target = pc + 1u;
            goes = true;
            switch (which) {
            case Op::PopPtr: ++below; break;
            case Op::PshC4:
            case Op::TYPEID:
            case Op::OBJTYPE:
            case Op::PGA:
            case Op::FuncPtr:
                putAt = --below;
                put = op.value;
                break;
            case Op::PSF:
                putAt = --below;
                put = StackBase + own * 4u;
                break;
            case Op::VAR:
                putAt = --below;
                put = static_cast<std::uint32_t>(std::int32_t{op.a});
                break;
            case Op::PshNull: putAt = --below; break;
            case Op::PshRPtr:
                putAt = --below;
                put = static_cast<std::uint32_t>(value);
                break;
            case Op::PshV4:
            case Op::PshVPtr:
                goes = own == at;
                putAt = --below;
                put = held;
                break;
            case Op::PopRPtr:
                goes = top;
                result = held;
                ++below;
                break;
            case Op::ADDSi:
                goes = top && held != 0u;
                putAt = sp;
                put = held + static_cast<std::uint32_t>(std::int32_t{op.a});
                break;
            case Op::ClrVPtr: putAt = own; break;
            case Op::SetV1:
            case Op::SetV2:
            case Op::SetV4:
                putAt = own;
                put = op.value;
                break;
            case Op::CpyRtoV4:
                putAt = own;
                put = static_cast<std::uint32_t>(value);
                break;
            case Op::STOREOBJ:
                putAt = own;
                put = object;
                handed = 0u;
                break;
            case Op::FREE:
                goes = types[op.value].kind == ScriptTypeKind::Host ||
                       (own == at && held == 0u);
                putAt = own;
                break;
            case Op::RefCpyV: {
                const ScriptTypeKind kind = types[op.value].kind;
                goes = top && kind != ScriptTypeKind::Object &&
                       kind != ScriptTypeKind::Handle;
                putAt = own;
                put = held;
                break;
            }
            case Op::CpyVtoV4:
                goes = at != Nowhere &&
                       fp - static_cast<std::uint32_t>(std::int32_t{op.b}) ==
                               at;
                putAt = own;
                put = held;
                break;
            case Op::CpyVtoR4:
                goes = own == at;
                result = (value & ~std::uint64_t{0xffffffffu}) | held;
                break;
            case Op::NOT:
                goes = own == at;
                putAt = own;
                put = held == 0u ? 1u : 0u;
                break;
            case Op::JMP: target = op.value; break;
            case Op::JZ: target = sign == 0 ? op.value : target; break;
            case Op::JNZ: target = sign != 0 ? op.value : target; break;
            case Op::JS: target = sign < 0 ? op.value : target; break;
            case Op::JNS: target = sign >= 0 ? op.value : target; break;
            case Op::JP: target = sign > 0 ? op.value : target; break;
            case Op::JNP: target = sign <= 0 ? op.value : target; break;
            case Op::JLowZ:
                target = (value & 0xffu) == 0u ? op.value : target;
                break;
            case Op::JLowNZ:
                target = (value & 0xffu) != 0u ? op.value : target;
                break;
            case Op::TZ: result = sign == 0 ? 1u : 0u; break;
            case Op::TNZ: result = sign != 0 ? 1u : 0u; break;
            case Op::TS: result = sign < 0 ? 1u : 0u; break;
            case Op::TNS: result = sign >= 0 ? 1u : 0u; break;
            case Op::TP: result = sign > 0 ? 1u : 0u; break;
            case Op::TNP: result = sign <= 0 ? 1u : 0u; break;
            case Op::ClrHi: result = value & ~std::uint64_t{0xffffff00u}; break;
            case Op::LDG: result = op.value; break;
            case Op::LDV: result = StackBase + own * 4u; break;
            case Op::LoadVObjR:
                result = StackBase + own * 4u +
                         static_cast<std::uint32_t>(std::int32_t{op.b});
                break;
            case Op::SUSPEND:
            case Op::JitEntry: break;
            default: goes = false; break;
            }
            // (one that does not go is the next round's, where it is looked at)
            if (!goes || (putAt != Nowhere && putAt - lowest >= room) ||
                target >= last) {
                break;
            }
            sp = below;
            value = result;
            object = handed;
            if (putAt != Nowhere) {
                stack[putAt - gap] = put;
                at = putAt;
                held = put;
            }
            --left;
            goes = !Jumps(which);
            jumps = target != pc + 1u;
        }
    }
    rounds -= round < rounds ? round : rounds;
    pc_ = pc;
    sp_ = sp;
    value_ = value;
    object_ = object;
    return left;
}

#endif

template <class Host>
FV_SCRIPT_CALL bool ScriptMachine<Host>::Digest(std::uint32_t at,
                                                const std::uint32_t *given) {
    using What = ScriptDigestOp::What;
    if (host_.Wheels() != ScriptDigestOp::Wheels) return false;
    std::uint32_t has[ScriptDigestOp::Places];
    std::uint32_t *const words = memory_.Words();
    const std::uint32_t drawn = words[ScriptMemory::DrawCount];
    for (std::uint32_t left = ScriptDigestOp::MostSteps; left != 0u; --left) {
        const ScriptDigestOp op = program_.digest[at];
        ++at;
        const std::uint32_t x =
                op.x == ScriptDigestOp::Constant ? op.other : has[op.x];
        const std::uint32_t y =
                op.y == ScriptDigestOp::Constant ? op.value : has[op.y];
        std::uint32_t made = y;  // (Value)
        switch (op.what) {
        case What::Value: break;
        case What::Given: made = given[op.value]; break;
        case What::Memory: made = words[op.value]; break;
        case What::Look: {
            const std::uint32_t address = x + op.value;
            const bool byte = op.how == 1u;
            if (!byte && (address & 3u) != 0u) {
                at = 0u;  // (gives up)
                continue;
            }
            bool there = false;
            if (address >= HostBase) {
                there = LoadHost(address & ~3u, &made);
            } else if (address < StackBase) {
                const std::uint32_t *const place = Readable(address);
                there = place != nullptr;
                if (there) made = *place;
            }
            if (!there) {
                at = 0u;
                continue;
            }
            if (byte) made = made >> (address & 3u) * 8u & 0xffu;
            break;
        }
        case What::Work: made = ScriptDigestWork(op.how, op.order, x, y); break;
        case What::Draw: {
            if (op.how == 1u) {
                made = host_.AnyReal(x, y);
                break;
            }
            std::uint32_t answer = 0u;
            static_cast<void>(
                    host_.Answer(HostFunction::MathRandUintUint, x, y, &answer));
            made = answer;
            break;
        }
        case What::Part:
            if ((ScriptDigestResult(op.order, x, y) & op.how) == 0u) at = op.other;
            continue;
        case What::Go: at = op.other; continue;
        case What::Write:
            if (op.how == 1u) {
                const std::uint32_t shift = op.byte * 8u;
                words[op.value] = (words[op.value] & ~(0xffu << shift)) |
                                  (x & 0xffu) << shift;
            } else {
                words[op.value] = x;
            }
            continue;
        // (what is refused here the machine is refused too. It can't begin
        // again: the game is no longer as it was)
        case What::Store:
            if (!host_.Store(op.value, 4u, x)) {
                state_ = ScriptResult::NotSimulated;
                return true;
            }
            continue;
        case What::Play: host_.PlayClip(x, y); continue;
        case What::Scale:
            if (!host_.ScaleCar(x, y, has[op.to])) {
                state_ = ScriptResult::NotSimulated;
                return true;
            }
            continue;
        case What::End:
            value_ = x;
            state_ = ScriptResult::Finished;
            return true;
        default: left = 1u; continue;  // (gives up)
        }
        has[op.to] = made;
    }
    words[ScriptMemory::DrawCount] = drawn;
    return false;
}

template <class Host>
FV_SCRIPT_CALL void ScriptMachine<Host>::Execute() {
    std::uint32_t left = program_.longestEvent;
    std::uint32_t rounds = MostRounds;
    while (state_ == ScriptResult::Running) {
        left = ExecuteCommon(left, rounds);
        if (state_ != ScriptResult::Running) return;
        if (left-- == 0u) {
            Stop(ScriptResult::TooLong);
            return;
        }
        const ScriptOp &op = program_.code[pc_];
        ++pc_;
        switch (static_cast<Op>(op.code)) {
        case Op::PopPtr: ++sp_; break;
        case Op::PshGPtr:
        case Op::PshG4: Push(Load(op.value)); break;
        case Op::PshC4:
        case Op::TYPEID:
        case Op::OBJTYPE:
        case Op::PGA:
        case Op::FuncPtr: Push(op.value); break;
        case Op::PshV4:
        case Op::PshVPtr: Push(Word(op.a)); break;
        case Op::PSF: Push(AddressOf(op.a)); break;
        case Op::VAR:
            Push(static_cast<std::uint32_t>(std::int32_t{op.a}));
            break;
        case Op::PshNull: Push(0u); break;
        case Op::PshRPtr: Push(static_cast<std::uint32_t>(value_)); break;
        case Op::PopRPtr: value_ = Pop(); break;
        case Op::PshC8:
            Push(op.second);
            Push(op.value);
            break;
        case Op::PshV8: {
            const std::uint64_t value = Wide(op.a);
            Push(static_cast<std::uint32_t>(value >> 32u));
            Push(static_cast<std::uint32_t>(value));
            break;
        }
        case Op::SwapPtr: {
            const std::uint32_t word = Top();
            Top() = Top(1u);
            Top(1u) = word;
            break;
        }
        case Op::RDSPtr: Top() = Load(Top()); break;
        case Op::ADDSi:
            if (Top() == 0u) {
                Raise();
            } else {
                Top() += static_cast<std::uint32_t>(std::int32_t{op.a});
            }
            break;
        case Op::CHKREF:
            if (Top() == 0u) Raise();
            break;
        case Op::ChkRefS:
            if (Load(Top()) == 0u) Raise();
            break;
        case Op::ChkNullS:
            if (Top(static_cast<std::uint16_t>(op.a)) == 0u) Raise();
            break;
        case Op::ChkNullV:
            if (Word(op.a) == 0u) Raise();
            break;
        case Op::GETOBJ: {
            std::uint32_t &at = Top(static_cast<std::uint16_t>(op.a));
            std::uint32_t &variable = Word(static_cast<std::int32_t>(at));
            at = variable;
            variable = 0u;
            break;
        }
        case Op::GETOBJREF: {
            std::uint32_t &at = Top(static_cast<std::uint16_t>(op.a));
            at = Word(static_cast<std::int32_t>(at));
            break;
        }
        case Op::GETREF: {
            std::uint32_t &at = Top(static_cast<std::uint16_t>(op.a));
            at = AddressOf(static_cast<std::int32_t>(at));
            break;
        }
        case Op::ClrVPtr: Word(op.a) = 0u; break;
        case Op::STOREOBJ:
            Word(op.a) = object_;
            object_ = 0u;
            break;
        case Op::LOADOBJ:
            object_ = Word(op.a);
            Word(op.a) = 0u;
            break;

        case Op::CALL: Enter(op.value); break;
        case Op::CALLINTF: EnterMethod(op.value, op.second); break;
        case Op::RET: Leave(); break;
        case Op::CALLSYS:
        case Op::Thiscall1:
            if (op.b != 0 && Top() == 0u) {
                Raise();
            } else {
                CallHost(op, static_cast<std::uint16_t>(op.a));
            }
            break;

        case Op::JMP: pc_ = op.value; break;
        case Op::JZ:
            if (Order() == 0) pc_ = op.value;
            break;
        case Op::JNZ:
            if (Order() != 0) pc_ = op.value;
            break;
        case Op::JS:
            if (Order() < 0) pc_ = op.value;
            break;
        case Op::JNS:
            if (Order() >= 0) pc_ = op.value;
            break;
        case Op::JP:
            if (Order() > 0) pc_ = op.value;
            break;
        case Op::JNP:
            if (Order() <= 0) pc_ = op.value;
            break;
        case Op::JLowZ:
            if ((value_ & 0xffu) == 0u) pc_ = op.value;
            break;
        case Op::JLowNZ:
            if ((value_ & 0xffu) != 0u) pc_ = op.value;
            break;
        case Op::JMPP:
            // The linker has counted the jumps that follow.
            if (Word(op.a) < op.value) {
                pc_ += Word(op.a);
            } else {
                Refuse();
            }
            break;

        case Op::TZ: value_ = Order() == 0 ? 1u : 0u; break;
        case Op::TNZ: value_ = Order() != 0 ? 1u : 0u; break;
        case Op::TS: value_ = Order() < 0 ? 1u : 0u; break;
        case Op::TNS: value_ = Order() >= 0 ? 1u : 0u; break;
        case Op::TP: value_ = Order() > 0 ? 1u : 0u; break;
        case Op::TNP: value_ = Order() <= 0 ? 1u : 0u; break;
        case Op::ClrHi: value_ &= ~std::uint64_t{0xffffff00u}; break;

        case Op::CMPi: Compare(Whole(op.a), Whole(op.b)); break;
        case Op::CMPu:
        case Op::CmpPtr: Compare(Word(op.a), Word(op.b)); break;
        case Op::CMPf: Compare(Real(op.a), Real(op.b)); break;
        case Op::CMPIi:
            Compare(Whole(op.a), static_cast<std::int32_t>(op.value));
            break;
        case Op::CMPIu: Compare(Word(op.a), op.value); break;
        case Op::CMPIf:
            Compare(Real(op.a), math::FloatOf(op.value));
            break;

        case Op::SetV1:
        case Op::SetV2:
        case Op::SetV4: Word(op.a) = op.value; break;
        case Op::SetV8:
            Word(op.a) = op.value;
            Word(op.a - 1) = op.second;
            break;
        case Op::SetG4: Store(op.value, 4u, op.second); break;
        case Op::CpyVtoV4: Word(op.a) = Word(op.b); break;
        case Op::CpyVtoV8: SetWide(op.a, Wide(op.b)); break;
        case Op::CpyVtoR4:
            value_ = (value_ & ~std::uint64_t{0xffffffffu}) | Word(op.a);
            break;
        case Op::CpyVtoR8: value_ = Wide(op.a); break;
        case Op::CpyVtoG4: Store(op.value, 4u, Word(op.a)); break;
        case Op::CpyRtoV4:
            Word(op.a) = static_cast<std::uint32_t>(value_);
            break;
        case Op::CpyRtoV8: SetWide(op.a, value_); break;
        case Op::CpyGtoV4: Word(op.a) = Load(op.value); break;
        case Op::LdGRdR4:
            value_ = op.value;
            Word(op.a) = Load(op.value);
            break;
        case Op::LDG: value_ = op.value; break;
        case Op::LDV: value_ = AddressOf(op.a); break;
        case Op::LoadThisR:
        case Op::LoadRObjR: {
            const bool own = static_cast<Op>(op.code) == Op::LoadThisR;
            const std::uint32_t object = own ? Word(0) : Word(op.a);
            if (object == 0u) {
                Raise();
            } else {
                value_ = object + static_cast<std::uint32_t>(
                                          std::int32_t{own ? op.a : op.b});
            }
            break;
        }
        case Op::LoadVObjR:
            value_ = AddressOf(op.a) +
                     static_cast<std::uint32_t>(std::int32_t{op.b});
            break;
        case Op::WRTV1:
            Store(static_cast<std::uint32_t>(value_), 1u, Word(op.a));
            break;
        case Op::WRTV2:
            Store(static_cast<std::uint32_t>(value_), 2u, Word(op.a));
            break;
        case Op::WRTV4:
            Store(static_cast<std::uint32_t>(value_), 4u, Word(op.a));
            break;
        case Op::RDR1:
            Word(op.a) = Load(static_cast<std::uint32_t>(value_), 1u);
            break;
        case Op::RDR2:
            Word(op.a) = Load(static_cast<std::uint32_t>(value_), 2u);
            break;
        case Op::RDR4:
            Word(op.a) = Load(static_cast<std::uint32_t>(value_));
            break;

        case Op::NOT: Word(op.a) = Word(op.a) == 0u ? 1u : 0u; break;
        case Op::NEGi: Word(op.a) = 0u - Word(op.a); break;
        case Op::NEGf: Word(op.a) ^= 0x80000000u; break;
        case Op::IncVi: ++Word(op.a); break;
        case Op::DecVi: --Word(op.a); break;
        case Op::INCi:
        case Op::DECi: {
            const std::uint32_t at = static_cast<std::uint32_t>(value_);
            const std::uint32_t old = Load(at);
            Store(at, 4u,
                  static_cast<Op>(op.code) == Op::INCi ? old + 1u : old - 1u);
            break;
        }
        case Op::ADDi: Word(op.a) = Word(op.b) + Word(op.c); break;
        case Op::SUBi: Word(op.a) = Word(op.b) - Word(op.c); break;
        case Op::MULi: Word(op.a) = Word(op.b) * Word(op.c); break;
        case Op::ADDIi: Word(op.a) = Word(op.b) + op.value; break;
        case Op::SUBIi: Word(op.a) = Word(op.b) - op.value; break;
        case Op::MULIi: Word(op.a) = Word(op.b) * op.value; break;
        case Op::ADDf: SetReal(op.a, Real(op.b) + Real(op.c)); break;
        case Op::SUBf: SetReal(op.a, Real(op.b) - Real(op.c)); break;
        case Op::MULf: SetReal(op.a, Real(op.b) * Real(op.c)); break;
        case Op::DIVf:
            if (Real(op.c) == 0.0f) {
                Raise();
            } else {
                SetReal(op.a, Real(op.b) / Real(op.c));
            }
            break;
        case Op::ADDIf:
            SetReal(op.a, Real(op.b) + math::FloatOf(op.value));
            break;
        case Op::SUBIf:
            SetReal(op.a, Real(op.b) - math::FloatOf(op.value));
            break;
        case Op::MULIf:
            SetReal(op.a, Real(op.b) * math::FloatOf(op.value));
            break;
        case Op::BAND: Word(op.a) = Word(op.b) & Word(op.c); break;
        case Op::BOR: Word(op.a) = Word(op.b) | Word(op.c); break;
        case Op::BXOR: Word(op.a) = Word(op.b) ^ Word(op.c); break;
        case Op::BNOT: Word(op.a) = ~Word(op.a); break;
        case Op::iTOf:
            SetReal(op.a, static_cast<float>(Whole(op.a)));
            break;
        case Op::uTOf: SetReal(op.a, static_cast<float>(Word(op.a))); break;
        case Op::fTOi:
        case Op::fTOu:
            Word(op.a) = static_cast<std::uint32_t>(
                    math::ToInt32(static_cast<double>(Real(op.a))));
            break;

        case Op::SUSPEND:
        case Op::JitEntry: break;
        default: ExecuteRare(op); break;
        }
    }
}

namespace detail {

// False if the result does not fit, as in AngelScript.
template <class Whole>
FV_SCRIPT_HD bool WholePower(bool negativePower, std::uint64_t size,
                             bool negativeBase, Whole power,
                             std::uint64_t limit, std::uint64_t *result) {
    *result = 0u;
    if (negativePower) return size != 0u;
    if (power == Whole{0}) {
        *result = 1u;
        return size != 0u;
    }
    if (size == 0u) return true;
    std::uint64_t product = 1u;
    const bool odd = (power & Whole{1}) != Whole{0};
    if (size > 1u) {
        for (Whole count = Whole{0}; count < power; ++count) {
            if (product > limit / size) return false;
            product *= size;
        }
    }
    *result = negativeBase && odd ? 0u - product : product;
    return true;
}

}  // namespace detail

// Numbers of 64 bits, divisions of whole numbers, objects.
template <class Host>
FV_SCRIPT_CALL void ScriptMachine<Host>::ExecuteRare(const ScriptOp &op) {
    constexpr std::uint32_t lowest32 = 0x80000000u;
    constexpr std::uint64_t lowest64 = std::uint64_t{1} << 63u;
    const std::uint32_t at = static_cast<std::uint32_t>(value_);
    switch (static_cast<Op>(op.code)) {
    case Op::ALLOC: {
        const std::uint32_t words = static_cast<std::uint16_t>(op.a);
        if (op.b != 0) {
            const std::uint32_t object = NewObject(Type(op.value).element);
            if (!Runs()) break;
            const std::uint32_t place = Top(words - 1u);
            if (place != 0u) Store(place, 4u, object);
            Push(object);
            Enter(op.second - 1u);
            break;
        }
        const std::uint32_t memory = Allocate(Type(op.value).bytes);
        if (!Runs()) break;
        if (op.second != 0u) {
            Push(memory);
            host_.Call(*this, op.second - 1u, op.value);
            sp_ += words;
        }
        const std::uint32_t place = Pop();
        if (place != 0u) Store(place, 4u, Runs() ? memory : 0u);
        break;
    }
    case Op::FREE: FreeVariable(op.a, op.value); break;
    case Op::REFCPY: {
        const std::uint32_t place = Pop();
        const std::uint32_t object = Top();
        CopyHandle(op.value, Load(place), object);
        Store(place, 4u, object);
        break;
    }
    case Op::RefCpyV: {
        const std::uint32_t object = Top();
        CopyHandle(op.value, Word(op.a), object);
        Word(op.a) = object;
        break;
    }
    case Op::COPY: {
        const std::uint32_t to = Pop();
        const std::uint32_t from = Top();
        if (to == 0u || from == 0u) {
            Raise();
            break;
        }
        Copy(to, from, static_cast<std::uint16_t>(op.a) * 4u);
        Top() = to;
        break;
    }
    case Op::Cast: {
        const std::uint32_t place = Pop();
        const std::uint32_t object = place == 0u ? 0u : Load(place);
        const std::uint32_t type = object == 0u ? 0u : Load(object);
        if (type != 0u && type <= program_.classCount && Runs() &&
            IsA(type - 1u, op.value)) {
            Keep(object);
            object_ = object;
        }
        break;
    }
    case Op::CallPtr: {
        const std::uint32_t function = Word(op.a);
        if (function < FunctionBase ||
            function - FunctionBase >= program_.functionCount) {
            Raise();
        } else {
            Enter(function - FunctionBase);
        }
        break;
    }
    case Op::AllocMem: Word(op.a) = Allocate(op.value); break;
    case Op::SetListSize:
        Store(Word(op.a) + op.value, 4u, op.second);
        break;
    case Op::PshListElmnt: Push(Word(op.a) + op.value); break;

    case Op::WRTV8: StoreWide(at, Wide(op.a)); break;
    case Op::RDR8: SetWide(op.a, LoadWide(at)); break;
    case Op::INCi8: Store(at, 1u, Load(at, 1u) + 1u); break;
    case Op::DECi8: Store(at, 1u, Load(at, 1u) - 1u); break;
    case Op::INCi16: Store(at, 2u, Load(at, 2u) + 1u); break;
    case Op::DECi16: Store(at, 2u, Load(at, 2u) - 1u); break;
    case Op::INCi64: StoreWide(at, LoadWide(at) + 1u); break;
    case Op::DECi64: StoreWide(at, LoadWide(at) - 1u); break;
    case Op::INCf: StoreReal(at, LoadReal(at) + 1.0f); break;
    case Op::DECf: StoreReal(at, LoadReal(at) - 1.0f); break;
    case Op::INCd:
    case Op::DECd: {
        const double step = static_cast<Op>(op.code) == Op::INCd ? 1.0 : -1.0;
        const double old = math::DoubleOf(LoadWide(at));
        StoreWide(at, math::BitsOf(math::Round24(old + step)));
        break;
    }

    // The processor uses the lowest five or six bits of what it shifts by.
    case Op::BSLL: Word(op.a) = Word(op.b) << (Word(op.c) & 31u); break;
    case Op::BSRL: Word(op.a) = Word(op.b) >> (Word(op.c) & 31u); break;
    case Op::BSRA: {
        const std::uint32_t value = Word(op.b);
        const std::uint32_t by = Word(op.c) & 31u;
        const std::uint32_t sign = 0u - (value >> 31u);
        Word(op.a) = by == 0u ? value : (value >> by) | (sign << (32u - by));
        break;
    }
    case Op::DIVi:
    case Op::MODi: {
        const std::int32_t left = Whole(op.b);
        const std::int32_t right = Whole(op.c);
        if (right == 0 || (right == -1 && Word(op.b) == lowest32)) {
            Raise();
            break;
        }
        Word(op.a) = static_cast<std::uint32_t>(
                static_cast<Op>(op.code) == Op::DIVi ? left / right
                                                     : left % right);
        break;
    }
    case Op::DIVu:
    case Op::MODu: {
        const std::uint32_t left = Word(op.b);
        const std::uint32_t right = Word(op.c);
        if (right == 0u) {
            Raise();
            break;
        }
        Word(op.a) = static_cast<Op>(op.code) == Op::DIVu ? left / right
                                                          : left % right;
        break;
    }
    case Op::MODf:
        if (Real(op.c) == 0.0f) {
            Raise();
            break;
        }
        SetReal(op.a, static_cast<float>(math::Remainder(
                              static_cast<double>(Real(op.b)),
                              static_cast<double>(Real(op.c)))));
        break;
    case Op::POWf: {
        const float result = math::Pow(Real(op.b), Real(op.c));
        SetReal(op.a, result);
        if (math::BitsOf(result) == 0x7f800000u) Raise();
        break;
    }
    case Op::POWi:
    case Op::POWu: {
        const bool sign = static_cast<Op>(op.code) == Op::POWi;
        const bool negative = sign && Whole(op.b) < 0;
        const std::uint32_t size = negative ? 0u - Word(op.b) : Word(op.b);
        std::uint64_t result = 0u;
        const bool fits = detail::WholePower(
                sign && Whole(op.c) < 0, size, negative, Word(op.c),
                sign ? std::uint64_t{0x7fffffffu} : std::uint64_t{0xffffffffu},
                &result);
        Word(op.a) = static_cast<std::uint32_t>(fits ? result : 0u);
        if (!fits) Raise();
        break;
    }

    case Op::sbTOi:
        Word(op.a) = ((Word(op.a) & 0xffu) ^ 0x80u) - 0x80u;
        break;
    case Op::swTOi:
        Word(op.a) = ((Word(op.a) & 0xffffu) ^ 0x8000u) - 0x8000u;
        break;
    case Op::ubTOi:
    case Op::iTOb: Word(op.a) &= 0xffu; break;
    case Op::uwTOi:
    case Op::iTOw: Word(op.a) &= 0xffffu; break;
    case Op::dTOi:
    case Op::dTOu:
        Word(op.a) = static_cast<std::uint32_t>(math::ToInt32(Double(op.b)));
        break;
    case Op::dTOf: SetReal(op.a, static_cast<float>(Double(op.b))); break;
    case Op::iTOd: SetDouble(op.a, static_cast<double>(Whole(op.b))); break;
    case Op::uTOd: {
        const std::uint32_t value = Word(op.b);
        const double wide = static_cast<double>(value);
        SetDouble(op.a, value < lowest32 ? wide : math::Round24(wide));
        break;
    }
    case Op::fTOd: SetDouble(op.a, static_cast<double>(Real(op.b))); break;
    case Op::i64TOi: Word(op.a) = Word(op.b); break;
    case Op::uTOi64: SetWide(op.a, Word(op.b)); break;
    case Op::iTOi64:
        SetWide(op.a, static_cast<std::uint64_t>(std::int64_t{Whole(op.b)}));
        break;
    case Op::fTOi64:
    case Op::fTOu64:
        SetWide(op.a, static_cast<std::uint64_t>(math::ToInt64(
                              static_cast<double>(Real(op.b)))));
        break;
    case Op::dTOi64:
    case Op::dTOu64:
        SetWide(op.a,
                static_cast<std::uint64_t>(math::ToInt64(Double(op.a))));
        break;
    case Op::i64TOf:
        SetReal(op.a, static_cast<float>(
                              static_cast<std::int64_t>(Wide(op.b))));
        break;
    case Op::u64TOf: SetReal(op.a, static_cast<float>(Wide(op.b))); break;
    case Op::i64TOd:
        SetDouble(op.a, static_cast<double>(
                                static_cast<std::int64_t>(Wide(op.a))));
        break;
    case Op::u64TOd: {
        const std::uint64_t value = Wide(op.a);
        const double wide = static_cast<double>(value);
        SetDouble(op.a, value < lowest64 ? wide : math::Round24(wide));
        break;
    }

    case Op::NEGd: Word(op.a - 1) ^= 0x80000000u; break;
    case Op::ADDd:
        SetDouble(op.a, math::Round24(Double(op.b) + Double(op.c)));
        break;
    case Op::SUBd:
        SetDouble(op.a, math::Round24(Double(op.b) - Double(op.c)));
        break;
    case Op::MULd:
        SetDouble(op.a, math::Round24(Double(op.b) * Double(op.c)));
        break;
    case Op::DIVd:
        if (Double(op.c) == 0.0) {
            Raise();
            break;
        }
        SetDouble(op.a, math::Round24(Double(op.b) / Double(op.c)));
        break;
    case Op::MODd:
        if (Double(op.c) == 0.0) {
            Raise();
            break;
        }
        SetDouble(op.a, math::Remainder(Double(op.b), Double(op.c)));
        break;
    case Op::POWd:
    case Op::POWdi: {
        const double power = static_cast<Op>(op.code) == Op::POWd
                                     ? Double(op.c)
                                     : static_cast<double>(Whole(op.c));
        const double result = math::PowWide(Double(op.b), power);
        SetDouble(op.a, result);
        if (result == math::Infinity()) Raise();
        break;
    }
    case Op::CMPd: Compare(Double(op.a), Double(op.b)); break;
    case Op::CMPi64:
        Compare(static_cast<std::int64_t>(Wide(op.a)),
                static_cast<std::int64_t>(Wide(op.b)));
        break;
    case Op::CMPu64: Compare(Wide(op.a), Wide(op.b)); break;

    case Op::NEGi64: SetWide(op.a, 0u - Wide(op.a)); break;
    case Op::BNOT64: SetWide(op.a, ~Wide(op.a)); break;
    case Op::ADDi64: SetWide(op.a, Wide(op.b) + Wide(op.c)); break;
    case Op::SUBi64: SetWide(op.a, Wide(op.b) - Wide(op.c)); break;
    case Op::MULi64: SetWide(op.a, Wide(op.b) * Wide(op.c)); break;
    case Op::BAND64: SetWide(op.a, Wide(op.b) & Wide(op.c)); break;
    case Op::BOR64: SetWide(op.a, Wide(op.b) | Wide(op.c)); break;
    case Op::BXOR64: SetWide(op.a, Wide(op.b) ^ Wide(op.c)); break;
    case Op::BSLL64: SetWide(op.a, Wide(op.b) << (Word(op.c) & 63u)); break;
    case Op::BSRL64: SetWide(op.a, Wide(op.b) >> (Word(op.c) & 63u)); break;
    case Op::BSRA64: {
        const std::uint64_t value = Wide(op.b);
        const std::uint32_t by = Word(op.c) & 63u;
        const std::uint64_t sign = std::uint64_t{0} - (value >> 63u);
        SetWide(op.a,
                by == 0u ? value : (value >> by) | (sign << (64u - by)));
        break;
    }
    case Op::DIVi64:
    case Op::MODi64: {
        const std::int64_t left = static_cast<std::int64_t>(Wide(op.b));
        const std::int64_t right = static_cast<std::int64_t>(Wide(op.c));
        if (right == 0 || (right == -1 && Wide(op.b) == lowest64)) {
            Raise();
            break;
        }
        SetWide(op.a, static_cast<std::uint64_t>(
                              static_cast<Op>(op.code) == Op::DIVi64
                                      ? left / right
                                      : left % right));
        break;
    }
    case Op::DIVu64:
    case Op::MODu64: {
        const std::uint64_t left = Wide(op.b);
        const std::uint64_t right = Wide(op.c);
        if (right == 0u) {
            Raise();
            break;
        }
        SetWide(op.a, static_cast<Op>(op.code) == Op::DIVu64 ? left / right
                                                             : left % right);
        break;
    }
    case Op::POWi64:
    case Op::POWu64: {
        const bool sign = static_cast<Op>(op.code) == Op::POWi64;
        const std::uint64_t base = Wide(op.b);
        const std::uint64_t power = Wide(op.c);
        const bool negative = sign && base >= lowest64;
        std::uint64_t result = 0u;
        const bool fits = detail::WholePower(
                sign && power >= lowest64, negative ? 0u - base : base,
                negative, power,
                sign ? lowest64 - 1u : ~std::uint64_t{0}, &result);
        SetWide(op.a, fits ? result : 0u);
        if (!fits) Raise();
        break;
    }
    default: Refuse(); break;
    }
}

}  // namespace forevervalidator::scripts

#endif
