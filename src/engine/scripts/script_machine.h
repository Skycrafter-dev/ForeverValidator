#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_MACHINE_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_MACHINE_H

#include <cstdint>

#include "engine/scripts/script_digest.h"
#include "engine/scripts/script_interface.h"
#include "engine/scripts/script_math.h"
#include "engine/scripts/script_memory.h"
#include "engine/scripts/script_program.h"

namespace forevervalidator::scripts {

enum class ScriptResult : std::uint32_t {
    Running,
    Finished,
    // The script did what the mod answers with an exception. What it changed
    // before stays.
    Exception,
    // These end the simulation: the game would go on in a way that is not
    // known here.
    TooLong,
    TooMuchMemory,
    NotSimulated,
};

// Runs a map's scripts as AngelScript 2.37 does. Every engine compiles this
// same code; nothing in it depends on the processor. `Host` is what the mod
// offers to scripts:
//   bool Load(std::uint32_t address, std::uint32_t *word)
//   bool Store(std::uint32_t address, std::uint32_t bytes, std::uint32_t word)
//   void Call(ScriptMachine &, std::uint32_t function, std::uint32_t type)
template <class Host>
class ScriptMachine {
public:
    FV_SCRIPT_HD ScriptMachine(const ScriptProgram &program,
                               ScriptMemory memory, std::uint32_t *stack,
                               Host &host)
        : program_(program), memory_(memory), stack_(stack), host_(host) {}
    ScriptMachine(const ScriptMachine &) = delete;
    ScriptMachine &operator=(const ScriptMachine &) = delete;

    // Variables of all modules get the values the scripts give them.
    FV_SCRIPT_HD ScriptResult Initialise() {
        memory_.Clear(program_.globalWords);
        for (std::uint32_t index = 0u; index < program_.moduleCount; ++index) {
            const ScriptModuleInfo &module = program_.modules[index];
            for (std::uint32_t one = 0u; one < module.initialiserCount;
                 ++one) {
                const ScriptResult result =
                        Run(program_.initialisers[module.firstInitialiser +
                                                  one],
                            nullptr, 0u);
                if (result == ScriptResult::Exception) break;
                if (result != ScriptResult::Finished) return result;
            }
        }
        return ScriptResult::Finished;
    }

    // Calls a function with words as its arguments. What it returns is
    // Returned() then.
    FV_SCRIPT_HD ScriptResult Run(std::uint32_t function,
                                  const std::uint32_t *arguments,
                                  std::uint32_t count) {
        state_ = ScriptResult::Running;
        value_ = 0u;
        object_ = 0u;
        frames_ = 0u;
        event_ = ScriptModuleInfo::None;
        sp_ = program_.stackWords - 1u;
        fp_ = sp_;
        if (function >= program_.functionCount ||
            program_.functions[function].argumentWords != count ||
            count >= sp_) {
            return ScriptResult::NotSimulated;
        }
        if (program_.digestStarts != nullptr && dropped_ == 0u &&
            program_.digestStarts[function] != 0u &&
            Digest(program_.digestStarts[function], arguments)) {
            state_ = ScriptResult::Finished;
            return state_;
        }
        sp_ -= count;
        for (std::uint32_t index = 0u; index < count; ++index) {
            At(sp_ + index) = arguments[index];
        }
        Enter(function);
        Execute();
        while (state_ == ScriptResult::Exception && FreeFrames()) Execute();
        return state_;
    }

    // Whether the last event came to its end without an exception.
    FV_SCRIPT_HD bool Ended() const {
        return state_ == ScriptResult::Finished;
    }

    // Whether the last event took too many instructions.
    FV_SCRIPT_HD bool TookTooLong() const {
        return state_ == ScriptResult::TooLong;
    }

    // Whether a script needed what stackGap leaves out.
    FV_SCRIPT_HD bool NeedsStack() const { return needsStack_; }

    FV_SCRIPT_HD std::uint32_t Returned() const {
        return static_cast<std::uint32_t>(value_);
    }

    // ---- For the host's functions ----------------------------------------

    FV_SCRIPT_HD void Raise() { Stop(ScriptResult::Exception); }
    FV_SCRIPT_HD void Refuse() { Stop(ScriptResult::NotSimulated); }
    FV_SCRIPT_HD bool Runs() const { return state_ == ScriptResult::Running; }

    // The words the script pushed: the object, the place of the result, the
    // arguments.
    FV_SCRIPT_HD std::uint32_t Argument(std::uint32_t index) const {
        const std::uint32_t at = sp_ + index;
        return at < program_.stackWords &&
                               at >= program_.stackGap + program_.stackFrames
                       ? stack_[at - program_.stackGap]
                       : 0u;
    }
    FV_SCRIPT_HD float RealArgument(std::uint32_t index) const {
        return math::FloatOf(Argument(index));
    }
    FV_SCRIPT_HD std::uint64_t WideArgument(std::uint32_t index) const {
        return Argument(index) |
               static_cast<std::uint64_t>(Argument(index + 1u)) << 32u;
    }

    FV_SCRIPT_HD void Return(std::uint32_t value) { value_ = value; }
    FV_SCRIPT_HD void ReturnWide(std::uint64_t value) { value_ = value; }
    FV_SCRIPT_HD void ReturnReal(float value) { value_ = math::BitsOf(value); }
    FV_SCRIPT_HD void ReturnObject(std::uint32_t address) {
        object_ = address;
    }

    // An event that the host's function raises. It runs before the script goes
    // on, and an exception in it ends only the event.
    FV_SCRIPT_HD void RaiseEvent(std::uint32_t function, std::uint32_t first,
                                 std::uint32_t second) {
        event_ = function;
        eventArguments_[0] = first;
        eventArguments_[1] = second;
    }

    FV_SCRIPT_HD ScriptMemory &Memory() { return memory_; }
    FV_SCRIPT_HD const ScriptProgram &Program() const { return program_; }

    // 0 and the end of the event when there is no memory left.
    FV_SCRIPT_HD std::uint32_t Allocate(std::uint32_t bytes) {
        const std::uint32_t address = memory_.Allocate(bytes);
        if (address == 0u) Stop(ScriptResult::TooMuchMemory);
        return address;
    }

    FV_SCRIPT_CALL std::uint32_t Load(std::uint32_t address) {
        std::uint32_t word = 0u;
        const std::uint32_t *at = Readable(address);
        if (at != nullptr) {
            word = *at;
        } else if (address < HostBase || !host_.Load(address & ~3u, &word)) {
            Raise();
            return 0u;
        }
        const std::uint32_t shift = (address & 3u) * 8u;
        return word >> shift;
    }

    FV_SCRIPT_HD std::uint32_t Load(std::uint32_t address,
                                    std::uint32_t bytes) {
        const std::uint32_t word = Load(address);
        return bytes >= 4u ? word : word & ((1u << (bytes * 8u)) - 1u);
    }

    FV_SCRIPT_HD float LoadReal(std::uint32_t address) {
        return math::FloatOf(Load(address));
    }

    // 1, 2 or 4 bytes that do not cross a word.
    FV_SCRIPT_CALL void Store(std::uint32_t address, std::uint32_t bytes,
                              std::uint32_t value) {
        std::uint32_t *at = nullptr;
        if (address >= HostBase) {
            if (!host_.Store(address, bytes, value)) Raise();
            return;
        }
        if (address >= StackBase) {
            const std::uint32_t word = (address - StackBase) / 4u;
            if (word < program_.stackWords && word >= frames_ * FrameWords) {
                at = &At(word);
            }
        } else if (address < ConstantBase) {
            at = memory_.At(address);
        }
        if (at == nullptr) {
            Raise();
            return;
        }
        if (bytes >= 4u) {
            *at = value;
            return;
        }
        const std::uint32_t shift = (address & 3u) * 8u;
        const std::uint32_t mask = ((1u << (bytes * 8u)) - 1u) << shift;
        *at = (*at & ~mask) | ((value << shift) & mask);
    }

    FV_SCRIPT_HD void StoreReal(std::uint32_t address, float value) {
        Store(address, 4u, math::BitsOf(value));
    }

    FV_SCRIPT_HD std::uint64_t LoadWide(std::uint32_t address) {
        const std::uint32_t low = Load(address);
        return low | static_cast<std::uint64_t>(Load(address + 4u)) << 32u;
    }

    FV_SCRIPT_HD void StoreWide(std::uint32_t address, std::uint64_t value) {
        Store(address, 4u, static_cast<std::uint32_t>(value));
        Store(address + 4u, 4u, static_cast<std::uint32_t>(value >> 32u));
    }

    // Also for places that overlap.
    FV_SCRIPT_HD void Copy(std::uint32_t to, std::uint32_t from,
                           std::uint32_t bytes) {
        const std::uint32_t step =
                ((to | from | bytes) & 3u) == 0u
                        ? 4u
                        : ((to | from | bytes) & 1u) == 0u ? 2u : 1u;
        if (to <= from) {
            for (std::uint32_t at = 0u; at < bytes && Runs(); at += step) {
                Store(to + at, step, Load(from + at));
            }
        } else {
            for (std::uint32_t at = bytes; at >= step && Runs(); at -= step) {
                Store(to + at - step, step, Load(from + at - step));
            }
        }
    }

    // ---- Texts: a count of characters and where they are, 16 bits each ----

    FV_SCRIPT_HD std::uint32_t TextLength(std::uint32_t text) {
        return Load(text);
    }

    FV_SCRIPT_HD std::uint32_t TextAt(std::uint32_t text,
                                      std::uint32_t index) {
        return Load(Load(text + 4u) + index * 2u, 2u);
    }

    // Makes a text of `length` characters where there was none before.
    FV_SCRIPT_HD std::uint32_t NewText(std::uint32_t at,
                                       std::uint32_t length) {
        if (length > 0x00ffffffu) {
            Stop(ScriptResult::TooMuchMemory);
            return 0u;
        }
        const std::uint32_t letters =
                length == 0u ? 0u : Allocate(length * 2u);
        if (!Runs()) return 0u;
        Store(at, 4u, length);
        Store(at + 4u, 4u, letters);
        return letters;
    }

    FV_SCRIPT_HD void CopyText(std::uint32_t to, std::uint32_t from) {
        const std::uint32_t length = TextLength(from);
        const std::uint32_t source = Load(from + 4u);
        const std::uint32_t letters = NewText(to, length);
        if (length != 0u && Runs()) Copy(letters, source, length * 2u);
    }

    FV_SCRIPT_HD void FreeText(std::uint32_t at) {
        memory_.Free(Load(at + 4u));
        Store(at, 4u, 0u);
        Store(at + 4u, 4u, 0u);
    }

    FV_SCRIPT_HD void AssignText(std::uint32_t to, std::uint32_t from) {
        if (to == from) return;
        const std::uint32_t old = Load(to + 4u);
        CopyText(to, from);
        if (Runs()) memory_.Free(old);
    }

    FV_SCRIPT_HD bool SameText(std::uint32_t left, std::uint32_t right) {
        const std::uint32_t length = TextLength(left);
        if (TextLength(right) != length) return false;
        for (std::uint32_t index = 0u; index < length && Runs(); ++index) {
            if (TextAt(left, index) != TextAt(right, index)) return false;
        }
        return Runs();
    }

    // ---- Values of any type ----------------------------------------------

    FV_SCRIPT_HD const ScriptType &Type(std::uint32_t type) const {
        return program_.types[type];
    }

    // Fills a place that holds nothing yet. `from` is what a script passes:
    // the address of a value or of a handle, but an object's own address.
    template <int Depth = 0>
    FV_SCRIPT_CALL void CopyNew(std::uint32_t type, std::uint32_t to,
                                std::uint32_t from) {
        const ScriptType &kind = Type(type);
        switch (kind.kind) {
        case ScriptTypeKind::Text: CopyText(to, from); return;
        case ScriptTypeKind::Handle: {
            const std::uint32_t object = Load(from);
            Keep(object);
            Store(to, 4u, object);
            return;
        }
        case ScriptTypeKind::Object: {
            const std::uint32_t object = NewWholeObject<Depth>(kind.element);
            if (!Runs()) return;
            AssignObject<Depth>(kind.element, object, from);
            Store(to, 4u, object);
            return;
        }
        case ScriptTypeKind::List:
            CopyList<Depth>(kind.element, to, from);
            return;
        default: Copy(to, from, kind.bytes); return;
        }
    }

    // Ends what a place holds; the place itself stays. For an object the place
    // of the pointer. Objects nobody needs any more go in FreeDropped().
    FV_SCRIPT_HD void Destroy(std::uint32_t type, std::uint32_t at) {
        const ScriptType &kind = Type(type);
        switch (kind.kind) {
        case ScriptTypeKind::Text: FreeText(at); return;
        case ScriptTypeKind::Handle:
        case ScriptTypeKind::Object:
            Drop(Load(at));
            Store(at, 4u, 0u);
            return;
        case ScriptTypeKind::List: FreeList(kind.element, at); return;
        case ScriptTypeKind::Values: {
            const std::uint32_t count = Load(at);
            const ScriptType &element = Type(kind.element);
            if (element.kind == ScriptTypeKind::Plain) return;
            for (std::uint32_t index = 0u; index < count && Runs(); ++index) {
                DestroyOne(kind.element, at + 4u + index * element.bytes);
            }
            return;
        }
        default: return;
        }
    }

    // ---- array<T>: a count, where the elements are, for how many there is
    // room -------------------------------------------------------------------

    template <int Depth = 0>
    FV_SCRIPT_HD void CopyList(std::uint32_t element, std::uint32_t to,
                               std::uint32_t from) {
        const std::uint32_t count = Load(from);
        const std::uint32_t source = Load(from + 4u);
        FillList<Depth>(element, to, source, count);
    }

    template <int Depth = 0>
    FV_SCRIPT_HD void FillList(std::uint32_t element, std::uint32_t to,
                               std::uint32_t source, std::uint32_t count) {
        const std::uint32_t bytes = Type(element).bytes;
        Store(to, 4u, 0u);
        Store(to + 4u, 4u, 0u);
        Store(to + 8u, 4u, 0u);
        if (count == 0u || !Runs()) return;
        const std::uint32_t values = Allocate(Size(count, bytes));
        if (!Runs()) return;
        Store(to, 4u, count);
        Store(to + 4u, 4u, values);
        Store(to + 8u, 4u, count);
        if (Type(element).kind == ScriptTypeKind::Plain) {
            Copy(values, source, count * bytes);
            return;
        }
        for (std::uint32_t index = 0u; index < count && Runs(); ++index) {
            const std::uint32_t from = source + index * bytes;
            const bool object =
                    Type(element).kind == ScriptTypeKind::Object;
            if constexpr (Depth < MaximumScriptDepth) {
                CopyNew<Depth + 1>(element, values + index * bytes,
                                   object ? Load(from) : from);
            } else {
                Refuse();
            }
        }
    }

    template <int Depth = 0>
    FV_SCRIPT_HD void FreeList(std::uint32_t element, std::uint32_t list) {
        const std::uint32_t values = Load(list + 4u);
        if (Type(element).kind != ScriptTypeKind::Plain) {
            const std::uint32_t count = Load(list);
            for (std::uint32_t index = 0u; index < count && Runs(); ++index) {
                DestroyOne<Depth>(element,
                                  values + index * Type(element).bytes);
            }
        }
        memory_.Free(values);
        Store(list, 4u, 0u);
        Store(list + 4u, 4u, 0u);
        Store(list + 8u, 4u, 0u);
    }

    template <int Depth = 0>
    FV_SCRIPT_HD void AssignList(std::uint32_t element, std::uint32_t to,
                                 std::uint32_t from) {
        if (to == from) return;
        FreeList(element, to);
        CopyList<Depth>(element, to, from);
    }

    // Moves the elements from `index` on by one and returns the free place.
    FV_SCRIPT_HD std::uint32_t OpenList(std::uint32_t element,
                                        std::uint32_t list,
                                        std::uint32_t index) {
        const std::uint32_t bytes = Type(element).bytes;
        const std::uint32_t count = Load(list);
        std::uint32_t values = Load(list + 4u);
        std::uint32_t room = Load(list + 8u);
        if (count >= room) {
            room = room < 4u ? 4u : room * 2u;
            const std::uint32_t larger = Allocate(Size(room, bytes));
            if (!Runs()) return 0u;
            if (count != 0u) Copy(larger, values, count * bytes);
            memory_.Free(values);
            values = larger;
            Store(list + 4u, 4u, values);
            Store(list + 8u, 4u, room);
        }
        Copy(values + (index + 1u) * bytes, values + index * bytes,
             (count - index) * bytes);
        Store(list, 4u, count + 1u);
        return values + index * bytes;
    }

    FV_SCRIPT_HD void CloseList(std::uint32_t element, std::uint32_t list,
                                std::uint32_t index, std::uint32_t count) {
        const std::uint32_t bytes = Type(element).bytes;
        const std::uint32_t values = Load(list + 4u);
        const std::uint32_t old = Load(list);
        if (Type(element).kind != ScriptTypeKind::Plain) {
            for (std::uint32_t one = 0u; one < count && Runs(); ++one) {
                DestroyOne(element, values + (index + one) * bytes);
            }
        }
        const std::uint32_t behind = index + count;
        Copy(values + index * bytes, values + behind * bytes,
             (old - behind) * bytes);
        Store(list, 4u, old - count);
    }

    // ---- Objects of the script's classes: class + 1, references, members --

    static constexpr std::uint32_t ObjectHeaderBytes = 8u;

    // For a constructor, which creates the members.
    FV_SCRIPT_HD std::uint32_t NewObject(std::uint32_t type) {
        const std::uint32_t object = Allocate(program_.classes[type].bytes);
        if (object == 0u) return 0u;
        Store(object, 4u, type + 1u);
        Store(object + 4u, 4u, 1u);
        return object;
    }

    // To copy another one into.
    template <int Depth = 0>
    FV_SCRIPT_CALL std::uint32_t NewWholeObject(std::uint32_t type) {
        const std::uint32_t object = NewObject(type);
        if (object == 0u) return 0u;
        const ScriptClassInfo &info = program_.classes[type];
        for (std::uint32_t index = 0u; index < info.memberCount && Runs();
             ++index) {
            const ScriptMember &member =
                    program_.members[info.firstMember + index];
            if (!member.apart) continue;
            const ScriptType &kind = Type(member.type);
            std::uint32_t inner = 0u;
            if (kind.kind != ScriptTypeKind::Object) {
                inner = Allocate(kind.bytes);
            } else if constexpr (Depth < MaximumScriptDepth) {
                inner = NewWholeObject<Depth + 1>(kind.element);
            } else {
                Refuse();
            }
            if (inner != 0u) Store(object + member.offset, 4u, inner);
        }
        return object;
    }

    // Objects among the constants are not counted.
    FV_SCRIPT_HD static bool Counts(std::uint32_t object) {
        return object != 0u &&
               (object < ConstantBase || object >= StackBase);
    }

    FV_SCRIPT_HD void Keep(std::uint32_t object) {
        if (Counts(object)) Store(object + 4u, 4u, Load(object + 4u) + 1u);
    }

    // One reference less. An object without any waits for FreeDropped(), in a
    // list that its count of references links.
    FV_SCRIPT_HD void Drop(std::uint32_t object) {
        if (!Counts(object)) return;
        const std::uint32_t references = Load(object + 4u) - 1u;
        Store(object + 4u, 4u, references == 0u ? dropped_ : references);
        if (references == 0u && Runs()) dropped_ = object;
    }

    FV_SCRIPT_HD void FreeDropped() {
        if (dropped_ != 0u) FreeObjects();
    }

    template <int Depth = 0>
    FV_SCRIPT_CALL void AssignObject(std::uint32_t type, std::uint32_t to,
                                     std::uint32_t from) {
        if (to == from) return;
        if (from == 0u) {
            Raise();
            return;
        }
        const ScriptClassInfo &info = program_.classes[type];
        // What is not listed as a member is plain bytes; those are copied
        // first, around the pointers.
        std::uint32_t at = ObjectHeaderBytes;
        for (std::uint32_t index = 0u; index <= info.memberCount && Runs();
             ++index) {
            const bool last = index == info.memberCount;
            const std::uint32_t next =
                    last ? info.bytes
                         : program_.members[info.firstMember + index].offset;
            Copy(to + at, from + at, next - at);
            if (last) break;
            const ScriptMember &member =
                    program_.members[info.firstMember + index];
            AssignMember<Depth>(member, to + next, from + next);
            at = next + 4u;
        }
    }

    FV_SCRIPT_HD bool IsA(std::uint32_t type, std::uint32_t wanted) const {
        for (std::uint32_t one = type; one != ScriptClassInfo::None;
             one = program_.classes[one].base) {
            if (one == wanted) return true;
            const ScriptClassInfo &info = program_.classes[one];
            for (std::uint32_t index = 0u; index < info.interfaceCount;
                 ++index) {
                if (program_.interfaces[info.firstInterface + index]
                            .interfaceClass == wanted) {
                    return true;
                }
            }
        }
        return false;
    }

private:
    // Of a function that called another: itself, its place in the code, its
    // frame. They grow up from the bottom of the stack.
    static constexpr std::uint32_t FrameWords = 3u;
    // In a frame's first word: what it leads back to is a host's function.
    static constexpr std::uint32_t EventFrame = 0x80000000u;

    FV_SCRIPT_HD void Stop(ScriptResult result) {
        if (state_ == ScriptResult::Running) state_ = result;
    }

    FV_SCRIPT_HD static std::uint32_t Size(std::uint32_t count,
                                           std::uint32_t bytes) {
        const std::uint64_t size = std::uint64_t{count} * bytes;
        return size > 0x7fffffffu ? 0x7fffffffu
                                  : static_cast<std::uint32_t>(size);
    }

    FV_SCRIPT_HD const std::uint32_t *Readable(std::uint32_t address) {
        if (address >= StackBase) {
            const std::uint32_t word = (address - StackBase) / 4u;
            return word < program_.stackWords ? &At(word) : nullptr;
        }
        if (address >= ConstantBase) {
            const std::uint32_t word = (address - ConstantBase) / 4u;
            return word < program_.constantWords ? program_.constants + word
                                                 : nullptr;
        }
        return memory_.At(address);
    }

    FV_SCRIPT_CALL void FreeObjects() {
        while (dropped_ != 0u && Runs()) {
            const std::uint32_t object = dropped_;
            const std::uint32_t type = Load(object) - 1u;
            dropped_ = Load(object + 4u);
            if (type >= program_.classCount) {
                Refuse();
                return;
            }
            const ScriptClassInfo &info = program_.classes[type];
            for (std::uint32_t index = info.memberCount; index > 0u && Runs();
                 --index) {
                const ScriptMember &member =
                        program_.members[info.firstMember + index - 1u];
                const std::uint32_t at = object + member.offset;
                if (!member.apart ||
                    Type(member.type).kind == ScriptTypeKind::Object) {
                    Destroy(member.type, at);
                    continue;
                }
                const std::uint32_t inner = Load(at);
                if (inner == 0u) continue;
                Destroy(member.type, inner);
                memory_.Free(inner);
            }
            memory_.Free(object);
        }
    }

    template <int Depth = 0>
    FV_SCRIPT_HD void DestroyOne(std::uint32_t type, std::uint32_t at) {
        const ScriptTypeKind kind = Type(type).kind;
        if (kind == ScriptTypeKind::Text) {
            FreeText(at);
        } else if (kind == ScriptTypeKind::Object ||
                   kind == ScriptTypeKind::Handle) {
            Drop(Load(at));
            Store(at, 4u, 0u);
        } else if (kind == ScriptTypeKind::List) {
            if constexpr (Depth < MaximumScriptDepth) {
                FreeList<Depth + 1>(Type(type).element, at);
            } else {
                Refuse();
            }
        }
    }

    template <int Depth>
    FV_SCRIPT_HD void AssignMember(const ScriptMember &member,
                                   std::uint32_t to, std::uint32_t from) {
        const ScriptType &kind = Type(member.type);
        const std::uint32_t source = Load(from);
        if (kind.kind == ScriptTypeKind::Handle) {
            const std::uint32_t old = Load(to);
            Keep(source);
            Store(to, 4u, source);
            Drop(old);
        } else if (kind.kind == ScriptTypeKind::Object) {
            if constexpr (Depth < MaximumScriptDepth) {
                AssignObject<Depth + 1>(kind.element, Load(to), source);
            } else {
                Refuse();
            }
        } else if (kind.kind == ScriptTypeKind::Text) {
            AssignText(Load(to), source);
        } else if (kind.kind == ScriptTypeKind::List) {
            AssignList<Depth>(kind.element, Load(to), source);
        } else {
            Copy(Load(to), source, kind.bytes);
        }
    }

    // Where a word of the stack is.
    FV_SCRIPT_HD std::uint32_t &At(std::uint32_t at) {
        const std::uint32_t lowest = program_.stackGap + program_.stackFrames;
        if (at - lowest < program_.stackWords - lowest) {
            return stack_[at - program_.stackGap];
        }
        if (at < program_.stackFrames) return stack_[at];
        // The last word is for places that a damaged script could name.
        if (at < lowest) StopForStack();
        return stack_[program_.stackWords - program_.stackGap - 1u];
    }
    FV_SCRIPT_CALL void StopForStack() {
        needsStack_ = true;
        Stop(ScriptResult::TooMuchMemory);
    }

    FV_SCRIPT_HD std::uint32_t &Word(std::int32_t place) {
        return At(fp_ - static_cast<std::uint32_t>(place));
    }
    FV_SCRIPT_HD std::uint32_t &Top(std::uint32_t index = 0u) {
        return At(sp_ + index);
    }
    FV_SCRIPT_HD std::int32_t Whole(std::int32_t place) {
        return static_cast<std::int32_t>(Word(place));
    }
    FV_SCRIPT_HD float Real(std::int32_t place) {
        return math::FloatOf(Word(place));
    }
    FV_SCRIPT_HD void SetReal(std::int32_t place, float value) {
        Word(place) = math::BitsOf(value);
    }
    FV_SCRIPT_HD std::uint64_t Wide(std::int32_t place) {
        return Word(place) |
               static_cast<std::uint64_t>(Word(place - 1)) << 32u;
    }
    FV_SCRIPT_HD void SetWide(std::int32_t place, std::uint64_t value) {
        Word(place) = static_cast<std::uint32_t>(value);
        Word(place - 1) = static_cast<std::uint32_t>(value >> 32u);
    }
    FV_SCRIPT_HD double Double(std::int32_t place) {
        return math::DoubleOf(Wide(place));
    }
    FV_SCRIPT_HD void SetDouble(std::int32_t place, double value) {
        SetWide(place, math::BitsOf(value));
    }
    FV_SCRIPT_HD void Push(std::uint32_t word) {
        --sp_;
        Top() = word;
    }
    FV_SCRIPT_HD std::uint32_t Pop() {
        const std::uint32_t word = Top();
        ++sp_;
        return word;
    }
    FV_SCRIPT_HD std::uint32_t AddressOf(std::int32_t place) const {
        return StackBase + (fp_ - static_cast<std::uint32_t>(place)) * 4u;
    }
    template <class Number>
    FV_SCRIPT_HD void Compare(Number left, Number right) {
        value_ = left == right ? 0u : left < right ? 0xffffffffu : 1u;
    }
    FV_SCRIPT_HD std::int32_t Order() const {
        return static_cast<std::int32_t>(static_cast<std::uint32_t>(value_));
    }

    FV_SCRIPT_HD void Enter(std::uint32_t index, std::uint32_t flags = 0u) {
        const ScriptFunction &function = program_.functions[index];
        const std::uint32_t bottom = (frames_ + 1u) * FrameWords;
        if (sp_ < bottom || sp_ - bottom < function.stackWords) {
            Stop(ScriptResult::TooMuchMemory);
            return;
        }
        if (program_.stackGap != 0u &&
            (bottom > program_.stackFrames ||
             sp_ - function.stackWords <
                     program_.stackGap + program_.stackFrames)) {
            StopForStack();
            return;
        }
        std::uint32_t *frame = stack_ + frames_ * FrameWords;
        frame[0] = function_ | flags;
        frame[1] = pc_;
        frame[2] = fp_;
        ++frames_;
        function_ = index;
        pc_ = function.code;
        fp_ = sp_;
        sp_ -= function.variableWords;
        for (std::uint32_t one = 0u; one < function.pointerCount; ++one) {
            Word(program_.variables[function.firstPointer + one]) = 0u;
        }
    }

    FV_SCRIPT_HD void Leave() {
        --frames_;
        sp_ = fp_ + program_.functions[function_].argumentWords;
        const std::uint32_t *frame = stack_ + frames_ * FrameWords;
        function_ = frame[0] & ~EventFrame;
        pc_ = frame[1];
        fp_ = frame[2];
        if (frames_ == 0u) {
            Stop(ScriptResult::Finished);
        } else if (function_ >= program_.functionCount ||
                   pc_ >= program_.codeSize) {
            Refuse();
        }
    }

    FV_SCRIPT_HD void EnterMethod(std::uint32_t index,
                                  std::uint32_t interfaceClass) {
        const std::uint32_t object = Top();
        const std::uint32_t type = object == 0u ? 0u : Load(object);
        if (type == 0u || type > program_.classCount || !Runs()) {
            Raise();
            return;
        }
        const ScriptClassInfo &info = program_.classes[type - 1u];
        std::uint32_t first = 0u;
        if (interfaceClass != 0u) {
            std::uint32_t one = 0u;
            while (one < info.interfaceCount &&
                   program_.interfaces[info.firstInterface + one]
                                   .interfaceClass != interfaceClass - 1u) {
                ++one;
            }
            if (one == info.interfaceCount) {
                Raise();
                return;
            }
            first = program_.interfaces[info.firstInterface + one]
                            .firstVirtual;
        }
        if (first + index >= info.virtualCount) {
            Refuse();
            return;
        }
        Enter(program_.virtualFunctions[info.firstVirtual + first + index]);
    }

    // Ends the objects in the frames that an exception leaves. True if one of
    // them catches it.
    FV_SCRIPT_HD bool FreeFrames() {
        state_ = ScriptResult::Running;
        std::uint32_t last = pc_ - 1u;
        while (frames_ > 0u && Runs()) {
            const ScriptFunction &function = program_.functions[function_];
            const ScriptGuard *guard = nullptr;
            for (std::uint32_t index = 0u; index < function.guardCount;
                 ++index) {
                const ScriptGuard &one =
                        program_.guards[function.firstGuard + index];
                if (last >= one.begin && last < one.handler) guard = &one;
            }
            for (std::uint32_t index = 0u; index < function.lifeCount;
                 ++index) {
                const ScriptObjectLife &life =
                        program_.lives[function.firstLife + index];
                if (last < life.begin || last >= life.end) continue;
                if (guard != nullptr && life.declared < guard->begin) continue;
                if (life.onHeap) {
                    FreeVariable(life.offset, life.type);
                } else {
                    Destroy(life.type, AddressOf(life.offset));
                }
            }
            if (guard != nullptr) {
                FreeDropped();
                pc_ = guard->handler;
                sp_ = fp_ - function.variableWords;
                return Runs();
            }
            --frames_;
            const std::uint32_t *frame = stack_ + frames_ * FrameWords;
            if ((frame[0] & EventFrame) != 0u) {
                FreeDropped();
                sp_ = fp_ + function.argumentWords;
                function_ = frame[0] & ~EventFrame;
                pc_ = frame[1];
                fp_ = frame[2];
                return Runs();
            }
            function_ = frame[0];
            last = frame[1] - 1u;
            fp_ = frame[2];
            if (frames_ != 0u && function_ >= program_.functionCount) {
                Refuse();
            }
        }
        FreeDropped();
        if (Runs()) state_ = ScriptResult::Exception;
        return false;
    }

    // A variable that points to an object of its own.
    FV_SCRIPT_HD void FreeVariable(std::int32_t place, std::uint32_t type) {
        const std::uint32_t object = Word(place);
        if (object == 0u) return;
        Word(place) = 0u;
        const ScriptTypeKind kind = Type(type).kind;
        if (kind == ScriptTypeKind::Object ||
            kind == ScriptTypeKind::Handle) {
            Drop(object);
            FreeDropped();
            return;
        }
        if (kind == ScriptTypeKind::Host) return;
        Destroy(type, object);
        memory_.Free(object);
    }

    FV_SCRIPT_HD void CopyHandle(std::uint32_t type, std::uint32_t old,
                                 std::uint32_t object) {
        if (Type(type).kind != ScriptTypeKind::Object &&
            Type(type).kind != ScriptTypeKind::Handle) {
            return;
        }
        Drop(old);
        Keep(object);
        FreeDropped();
    }

    // An event by its digest. False: it is the machine's, and nothing of it is
    // done yet.
    FV_SCRIPT_CALL bool Digest(std::uint32_t at, const std::uint32_t *given);
    FV_SCRIPT_CALL void Execute();
    // Of ExecuteCommon on a graphics card, for one event.
    static constexpr std::uint32_t MostRounds = 262144u;
    FV_SCRIPT_HD std::uint32_t ExecuteCommon(std::uint32_t left,
                                             std::uint32_t &rounds);
    FV_SCRIPT_CALL bool LoadHost(std::uint32_t address, std::uint32_t *word) {
        return host_.Load(address, word);
    }
    FV_SCRIPT_CALL void ExecuteRare(const ScriptOp &op);
    FV_SCRIPT_HD void CallHost(const ScriptOp &op, std::uint32_t words) {
        host_.Call(*this, op.value, op.second);
        FreeDropped();
        sp_ += words;
        if (event_ != ScriptModuleInfo::None && Runs()) EnterEvent();
    }

    FV_SCRIPT_HD void EnterEvent() {
        constexpr std::uint32_t Words = 2u;
        const std::uint32_t function = event_;
        event_ = ScriptModuleInfo::None;
        if (function >= program_.functionCount ||
            program_.functions[function].argumentWords != Words ||
            sp_ < Words + frames_ * FrameWords) {
            Refuse();
            return;
        }
        sp_ -= Words;
        for (std::uint32_t index = 0u; index < Words; ++index) {
            At(sp_ + index) = eventArguments_[index];
        }
        Enter(function, EventFrame);
    }

    const ScriptProgram &program_;
    ScriptMemory memory_;
    std::uint32_t *stack_;
    Host &host_;
    ScriptResult state_ = ScriptResult::Running;
    std::uint64_t value_ = 0u;
    std::uint32_t object_ = 0u;
    std::uint32_t dropped_ = 0u;  // the first object that nobody needs
    std::uint32_t function_ = 0u;
    std::uint32_t pc_ = 0u;  // the instruction after the one that runs
    std::uint32_t sp_ = 0u;
    std::uint32_t fp_ = 0u;
    std::uint32_t frames_ = 0u;
    std::uint32_t event_ = ScriptModuleInfo::None;
    std::uint32_t eventArguments_[2] = {0u, 0u};
    bool needsStack_ = false;
};

}  // namespace forevervalidator::scripts

#include "engine/scripts/script_machine_execute.h"

#endif
