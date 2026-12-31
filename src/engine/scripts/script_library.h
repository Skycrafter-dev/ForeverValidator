#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_LIBRARY_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_LIBRARY_H

#include <cstdint>

#include "engine/scripts/script_geometry.h"
#include "engine/scripts/script_interface.h"
#include "engine/scripts/script_machine.h"
#include "engine/scripts/script_text.h"

// The functions the mod offers to scripts that have nothing to do with the
// race: texts, lists, numbers, places. Argument 0 is the object, then comes
// the place of a result that is no number, then what the script passes.
namespace forevervalidator::scripts {

template <class Machine>
class ScriptLibrary {
public:
    FV_SCRIPT_HD explicit ScriptLibrary(Machine &machine) : m(machine) {}

    // False for a function of the game's objects.
    FV_SCRIPT_CALL bool Call(HostFunction function, std::uint32_t type) {
        using F = HostFunction;
        if (function == F::ObjectAssign) {
            // Of a class that has no opAssign.
            const std::uint32_t object = A(0u);
            const std::uint32_t scriptClass = m.Load(object) - 1u;
            if (!m.Runs()) return true;
            if (scriptClass >= m.Program().classCount) {
                m.Refuse();
                return true;
            }
            m.AssignObject(scriptClass, object, A(1u));
            m.Return(object);
        } else if (function <= F::TextEquals) {
            Text(function);
        } else if (function <= F::ListFind) {
            List(function, type);
        } else if (function <= F::Vec3MultIso4) {
            Vector(function);
        } else if (function <= F::QuatSet) {
            Place(function);
        } else if (function <= F::ColorSetByteRgba) {
            Colour(function);
        } else if (function <= F::MathRadToDeg) {
            Number(function);
        } else if (function <= F::WritableStreamReset) {
            Stream(function);
        } else {
            return false;
        }
        return true;
    }

    // Math.rand
    FV_SCRIPT_HD static std::uint32_t AnyBetween(ScriptMemory &memory,
                                                 std::uint32_t low,
                                                 std::uint32_t high) {
        const double part = static_cast<double>(memory.Random()) / 32768.0;
        const double grown =
                math::Round24(part * FromUnsigned(high - low + 1u));
        const double sum = math::Round24(grown + FromUnsigned(low));
        return static_cast<std::uint32_t>(math::ToInt64(sum));
    }
    FV_SCRIPT_HD static float AnyBetween(ScriptMemory &memory, float low,
                                         float high) {
        const float part = static_cast<float>(memory.Random()) / 32767.0f;
        const float span = high - low;
        const float grown = span * part;
        return grown + low;
    }

private:
    FV_SCRIPT_HD std::uint32_t A(std::uint32_t index) const {
        return m.Argument(index);
    }
    FV_SCRIPT_HD float R(std::uint32_t index) const {
        return m.RealArgument(index);
    }

    // ---- Texts -----------------------------------------------------------

    FV_SCRIPT_HD void Append(std::uint32_t text, const ScriptCharacters &add) {
        const std::uint32_t old = m.Load(text + 4u);
        const std::uint32_t length = m.TextLength(text);
        const std::uint32_t letters = m.NewText(text, length + add.Count());
        if (letters == 0u) return;
        m.Copy(letters, old, length * 2u);
        for (std::uint32_t index = 0u; index < add.Count(); ++index) {
            m.Store(letters + (length + index) * 2u, 2u,
                    static_cast<std::uint8_t>(add.At(index)));
        }
        m.Memory().Free(old);
    }

    FV_SCRIPT_HD void AppendText(std::uint32_t text, std::uint32_t add) {
        const std::uint32_t old = m.Load(text + 4u);
        const std::uint32_t length = m.TextLength(text);
        const std::uint32_t more = m.TextLength(add);
        const std::uint32_t source = m.Load(add + 4u);  // may be the same text
        const std::uint32_t letters = m.NewText(text, length + more);
        if (letters == 0u) return;
        m.Copy(letters, old, length * 2u);
        m.Copy(letters + length * 2u, source, more * 2u);
        m.Memory().Free(old);
    }

    // As the mod compares: a letter that ends a partial match is not looked
    // at again as the beginning of another.
    FV_SCRIPT_HD std::uint32_t Find(std::uint32_t text, std::uint32_t part) {
        const std::uint32_t length = m.TextLength(text);
        const std::uint32_t wanted = m.TextLength(part);
        if (wanted == 0u || wanted > length) return 0xffffffffu;
        std::uint32_t same = 0u;
        for (std::uint32_t at = 0u; at < length && m.Runs(); ++at) {
            same = m.TextAt(text, at) == m.TextAt(part, same) ? same + 1u : 0u;
            if (same == wanted) return at + 1u - wanted;
        }
        return 0xffffffffu;
    }
    FV_SCRIPT_HD std::uint32_t FindLast(std::uint32_t text,
                                        std::uint32_t part) {
        const std::uint32_t length = m.TextLength(text);
        const std::uint32_t wanted = m.TextLength(part);
        if (wanted == 0u || wanted > length) return 0xffffffffu;
        std::uint32_t left = wanted;
        for (std::uint32_t at = length; at > 0u && m.Runs(); --at) {
            left = m.TextAt(text, at - 1u) == m.TextAt(part, left - 1u)
                           ? left - 1u
                           : wanted;
            if (left == 0u) return at - 1u;
        }
        return 0xffffffffu;
    }

    FV_SCRIPT_HD void Shorten(std::uint32_t text, std::uint32_t length) {
        if (length == 0u) {
            m.FreeText(text);
        } else {
            m.Store(text, 4u, length);
        }
    }

    FV_SCRIPT_HD void Slice(std::uint32_t text, std::uint32_t from,
                            std::uint32_t to) {
        const std::uint32_t length = m.TextLength(text);
        if (length == 0u) return;
        if (from >= 0x80000000u) {
            from += length;
            if (from >= 0x80000000u) from = 0u;
        } else if (from > length) {
            from = length;
        }
        if (to >= 0x80000000u) {
            to += length;
            if (to >= 0x80000000u) to = 0u;
        } else if (to > length) {
            to = length;
        }
        if (from >= to) {
            Shorten(text, 0u);
            return;
        }
        const std::uint32_t letters = m.Load(text + 4u);
        m.Copy(letters, letters + from * 2u, (to - from) * 2u);
        Shorten(text, to - from);
    }

    // The mod moves only half of what follows: it counts letters as bytes.
    FV_SCRIPT_HD void Remove(std::uint32_t text, std::uint32_t from,
                             std::uint32_t count) {
        const std::uint32_t length = m.TextLength(text);
        if (from >= length || count == 0u) return;
        const std::uint32_t end = from + count;
        if (end < from) {
            m.Refuse();  // the mod writes behind the text
            return;
        }
        if (end >= length) {
            Shorten(text, from);
            return;
        }
        const std::uint32_t letters = m.Load(text + 4u);
        m.Copy(letters + from * 2u, letters + end * 2u, length - end);
        Shorten(text, length - count);
    }

    // What a script adds to a text, from argument `at` on.
    FV_SCRIPT_HD void Written(ScriptCharacters &out, std::uint32_t kind,
                              std::uint32_t at) const {
        const std::uint32_t word = A(at);
        switch (kind) {  // in the order of the mod's functions
        case 0u: out.Add((word & 0xffu) != 0u ? "true" : "false"); break;
        case 1u: out.AddSigned(static_cast<std::int8_t>(word)); break;
        case 2u: out.AddSigned(static_cast<std::int16_t>(word)); break;
        case 3u: out.AddSigned(static_cast<std::int32_t>(word)); break;
        case 4u:
            out.AddSigned(static_cast<std::int64_t>(m.WideArgument(at)));
            break;
        case 5u: out.AddWhole(word & 0xffu); break;
        case 6u: out.AddWhole(word & 0xffffu); break;
        case 7u: out.AddWhole(word); break;
        case 8u: out.AddWhole(m.WideArgument(at)); break;
        case 9u: out.AddReal(static_cast<double>(R(at))); break;
        default: out.AddReal(math::DoubleOf(m.WideArgument(at))); break;
        }
    }

    FV_SCRIPT_CALL void Text(HostFunction function) {
        using F = HostFunction;
        const std::uint32_t text = A(0u);
        if (function >= F::TextAddBool && function <= F::TextAddAssignString) {
            const bool same = function >= F::TextAddAssignBool;
            const std::uint32_t kind =
                    static_cast<std::uint32_t>(function) -
                    static_cast<std::uint32_t>(same ? F::TextAddAssignBool
                                                    : F::TextAddBool);
            const std::uint32_t to = same ? text : A(1u);
            const std::uint32_t value = same ? 1u : 2u;
            if (!same) m.CopyText(to, text);
            if (function == F::TextAddString ||
                function == F::TextAddAssignString) {
                AppendText(to, A(value));
            } else {
                ScriptCharacters written;
                Written(written, kind, value);
                Append(to, written);
            }
            if (same) m.Return(text);
            return;
        }
        switch (function) {
        case F::TextCreate: m.NewText(text, 0u); break;
        case F::TextCreateOfString: m.CopyText(text, A(1u)); break;
        case F::TextEnd: m.FreeText(text); break;
        case F::TextFind: m.Return(Find(text, A(1u))); break;
        case F::TextFindLast: m.Return(FindLast(text, A(1u))); break;
        case F::TextSliceInt:
            Slice(text, A(1u), m.TextLength(text));
            m.Return(text);
            break;
        case F::TextSliceIntInt:
            Slice(text, A(1u), A(2u));
            m.Return(text);
            break;
        case F::TextRemoveUint:
            Remove(text, A(1u), 1u);
            m.Return(text);
            break;
        case F::TextRemoveUintUint:
            Remove(text, A(1u), A(2u));
            m.Return(text);
            break;
        case F::TextAssign:
            m.AssignText(text, A(1u));
            m.Return(text);
            break;
        case F::TextEquals: m.Return(m.SameText(text, A(1u)) ? 1u : 0u); break;
        default: m.Refuse(); break;
        }
    }

    // ---- Lists -----------------------------------------------------------

    FV_SCRIPT_HD bool Same(const ScriptType &type, std::uint32_t left,
                           std::uint32_t right) {
        if (type.kind == ScriptTypeKind::Text) return m.SameText(left, right);
        const std::uint32_t step = type.bytes < 4u ? type.bytes : 4u;
        if (type.number == ScriptNumber::Wide) {
            return math::DoubleOf(m.LoadWide(left)) ==
                   math::DoubleOf(m.LoadWide(right));
        }
        for (std::uint32_t at = 0u; at < type.bytes; at += step) {
            const std::uint32_t one = m.Load(left + at, step);
            const std::uint32_t other = m.Load(right + at, step);
            const bool same =
                    type.number == ScriptNumber::Real
                            ? math::FloatOf(one) == math::FloatOf(other)
                            : one == other;
            if (!same) return false;
        }
        return true;
    }

    FV_SCRIPT_CALL void List(HostFunction function, std::uint32_t type) {
        using F = HostFunction;
        const std::uint32_t list = A(0u);
        const std::uint32_t element = m.Type(type).element;
        const std::uint32_t bytes = m.Type(element).bytes;
        switch (function) {
        case F::ListCreate:
        case F::ListCreateEmpty: m.FillList(element, list, 0u, 0u); break;
        case F::ListEnd: m.FreeList(element, list); break;
        case F::ListFill:
        case F::ListFillFrom: {
            const std::uint32_t values =
                    A(function == F::ListFill ? 2u : 1u);
            m.FillList(element, list, values + 4u, m.Load(values));
            break;
        }
        case F::ListAdd: {
            const std::uint32_t count = m.Load(list);
            Insert(element, list, count, A(1u));
            m.Return(count + 1u);
            break;
        }
        case F::ListInsertAt: {
            const std::uint32_t index = A(1u);
            if (index > m.Load(list)) {
                m.Raise();
            } else {
                Insert(element, list, index, A(2u));
            }
            break;
        }
        case F::ListRemoveAt: {
            const std::uint32_t index = A(1u);
            const std::uint32_t removed = A(2u);
            const std::uint32_t count = m.Load(list);
            if (removed == 0u) break;
            if (index >= count || index + removed > count) {
                m.Raise();
            } else if (removed > count) {
                m.Refuse();  // a sum too large for 32 bits
            } else {
                m.CloseList(element, list, index, removed);
            }
            break;
        }
        case F::ListIndex: {
            const std::uint32_t index = A(1u);
            if (index >= m.Load(list)) {
                m.Raise();
                break;
            }
            const std::uint32_t at = m.Load(list + 4u) + index * bytes;
            m.Return(m.Type(element).kind == ScriptTypeKind::Object
                             ? m.Load(at)
                             : at);
            break;
        }
        case F::ListAssign:
            m.AssignList(element, list, A(1u));
            m.Return(list);
            break;
        case F::ListFind: {
            const std::uint32_t count = m.Load(list);
            const std::uint32_t values = m.Load(list + 4u);
            if (m.Type(element).kind == ScriptTypeKind::List) {
                m.Refuse();
                break;
            }
            std::uint32_t found = 0xffffffffu;
            for (std::uint32_t index = 0u; index < count && m.Runs();
                 ++index) {
                if (Same(m.Type(element), values + index * bytes, A(1u))) {
                    found = index;
                    break;
                }
            }
            m.Return(found);
            break;
        }
        case F::ListToString: {
            const std::uint32_t to = A(1u);
            const std::uint32_t name = m.Type(type).name;
            if (name == 0u) {
                m.Refuse();
                break;
            }
            m.CopyText(to, name);
            ScriptCharacters count;
            count.Add('(');
            count.AddWhole(m.Load(list));
            count.Add(')');
            Append(to, count);
            break;
        }
        default: m.Refuse(); break;
        }
    }

    FV_SCRIPT_HD void Insert(std::uint32_t element, std::uint32_t list,
                             std::uint32_t index, std::uint32_t value) {
        const std::uint32_t bytes = m.Type(element).bytes;
        // The value may be in the list, which moves.
        const std::uint32_t copy = m.Allocate(bytes);
        if (copy == 0u) return;
        m.CopyNew(element, copy, value);
        const std::uint32_t at = m.OpenList(element, list, index);
        if (at != 0u) m.Copy(at, copy, bytes);
        m.Memory().Free(copy);
    }

    // ---- Nat3, Vec2, Vec3 -------------------------------------------------

    FV_SCRIPT_HD void Fill(std::uint32_t to, std::uint32_t words) {
        for (std::uint32_t index = 0u; index < words; ++index) {
            m.Store(to + index * 4u, 4u, A(1u + index));
        }
    }
    FV_SCRIPT_HD void FillSame(std::uint32_t to, std::uint32_t words,
                               std::uint32_t value) {
        for (std::uint32_t index = 0u; index < words; ++index) {
            m.Store(to + index * 4u, 4u, value);
        }
    }

    // `kind`: + - * / with a number, then with a vector; from 8 on the same
    // that change the vector itself.
    FV_SCRIPT_HD void Combine(std::uint32_t kind, std::uint32_t count) {
        const std::uint32_t left = A(0u);
        const bool same = kind >= 8u;
        const std::uint32_t to = same ? left : A(1u);
        const std::uint32_t right = same ? 1u : 2u;
        const bool number = (kind & 4u) == 0u;
        const std::uint32_t what = kind & 3u;
        float result[3] = {};
        for (std::uint32_t index = 0u; index < count; ++index) {
            const float one = m.LoadReal(left + index * 4u);
            const float other = number ? m.LoadReal(A(right))
                                       : m.LoadReal(A(right) + index * 4u);
            if (what == 0u) {
                result[index] = one + other;
            } else if (what == 1u) {
                result[index] = one - other;
            } else if (what == 2u) {
                result[index] = one * other;
            } else if (number && count == 2u) {
                const float inverse = 1.0f / other;
                result[index] = one * inverse;
            } else {
                result[index] = one / other;
            }
        }
        for (std::uint32_t index = 0u; index < count; ++index) {
            m.StoreReal(to + index * 4u, result[index]);
        }
        if (same) m.Return(left);
    }

    FV_SCRIPT_HD void WriteVector(std::uint32_t count) {
        ScriptCharacters text;
        text.Add(count == 2u ? "Vec2 {" : "Vec3 {");
        for (std::uint32_t index = 0u; index < count; ++index) {
            if (index != 0u) text.Add(", ");
            text.AddReal(static_cast<double>(m.LoadReal(A(0u) + index * 4u)));
        }
        text.Add('}');
        m.NewText(A(1u), 0u);
        Append(A(1u), text);
    }

    FV_SCRIPT_CALL void Vector(HostFunction function) {
        using F = HostFunction;
        const std::uint32_t at = A(0u);
        const std::uint32_t number = static_cast<std::uint32_t>(function);
        const std::uint32_t two = static_cast<std::uint32_t>(F::Vec2AddFloat);
        const std::uint32_t three =
                static_cast<std::uint32_t>(F::Vec3AddFloat);
        if (number >= two && number < two + 16u) {
            Combine(number - two, 2u);
            return;
        }
        if (number >= three && number < three + 16u) {
            Combine(number - three, 3u);
            return;
        }
        switch (function) {
        case F::Nat3Create:
        case F::Vec3Create: FillSame(at, 3u, 0u); break;
        case F::Vec2Create: FillSame(at, 2u, 0u); break;
        case F::Nat3CreateOfUint:
        case F::Vec3CreateOfFloat: FillSame(at, 3u, A(1u)); break;
        case F::Vec2CreateOfFloat: FillSame(at, 2u, A(1u)); break;
        case F::Nat3CreateOfUintUintUint:
        case F::Vec3CreateOfFloatFloatFloat: Fill(at, 3u); break;
        case F::Vec2CreateOfFloatFloat: Fill(at, 2u); break;
        case F::Vec2Equals:
        case F::Vec3Equals: {
            const std::uint32_t count = function == F::Vec2Equals ? 2u : 3u;
            bool same = true;
            for (std::uint32_t index = 0u; index < count; ++index) {
                same = same && m.LoadReal(at + index * 4u) ==
                                       m.LoadReal(A(1u) + index * 4u);
            }
            m.Return(same ? 1u : 0u);
            break;
        }
        case F::Vec2ToString: WriteVector(2u); break;
        case F::Vec3ToString: WriteVector(3u); break;
        case F::Vec2Angle:
        case F::Vec2Distance:
        case F::Vec2Dot: {
            const float ax = m.LoadReal(at);
            const float ay = m.LoadReal(at + 4u);
            const float bx = m.LoadReal(A(1u));
            const float by = m.LoadReal(A(1u) + 4u);
            m.ReturnReal(function == F::Vec2Angle
                                 ? geometry::Angle(ax, ay, bx, by)
                         : function == F::Vec2Dot
                                 ? geometry::Dot(ax, ay, bx, by)
                                 : geometry::Length(ax - bx, ay - by));
            break;
        }
        case F::Vec3Angle:
            m.ReturnReal(geometry::Angle(LoadVector(at), LoadVector(A(1u))));
            break;
        case F::Vec3Distance:
            m.ReturnReal(
                    geometry::Distance(LoadVector(at), LoadVector(A(1u))));
            break;
        case F::Vec3Dot:
            m.ReturnReal(geometry::Dot(LoadVector(at), LoadVector(A(1u))));
            break;
        case F::Vec3MultMat3:
            StoreVector(at, geometry::Turn(LoadMatrix(A(1u)), LoadVector(at)));
            break;
        case F::Vec3MultIso4:
            StoreVector(at, geometry::Move(LoadMatrix(A(1u)),
                                           LoadVector(A(1u) + 36u),
                                           LoadVector(at)));
            break;
        default: m.Refuse(); break;
        }
    }

    FV_SCRIPT_HD geometry::Vector LoadVector(std::uint32_t at) {
        return {m.LoadReal(at), m.LoadReal(at + 4u), m.LoadReal(at + 8u)};
    }
    FV_SCRIPT_HD void StoreVector(std::uint32_t at,
                                  const geometry::Vector &value) {
        m.StoreReal(at, value.x);
        m.StoreReal(at + 4u, value.y);
        m.StoreReal(at + 8u, value.z);
    }
    FV_SCRIPT_HD geometry::Matrix LoadMatrix(std::uint32_t at) {
        geometry::Matrix result;
        for (std::uint32_t index = 0u; index < 9u; ++index) {
            result.m[index] = m.LoadReal(at + index * 4u);
        }
        return result;
    }
    FV_SCRIPT_HD void StoreMatrix(std::uint32_t at,
                                  const geometry::Matrix &value) {
        for (std::uint32_t index = 0u; index < 9u; ++index) {
            m.StoreReal(at + index * 4u, value.m[index]);
        }
    }
    FV_SCRIPT_HD geometry::Quaternion LoadQuaternion(std::uint32_t at) {
        return {m.LoadReal(at), m.LoadReal(at + 4u), m.LoadReal(at + 8u),
                m.LoadReal(at + 12u)};
    }
    FV_SCRIPT_HD void StoreQuaternion(std::uint32_t at,
                                      const geometry::Quaternion &value) {
        m.StoreReal(at, value.w);
        m.StoreReal(at + 4u, value.x);
        m.StoreReal(at + 8u, value.y);
        m.StoreReal(at + 12u, value.z);
    }

    // ---- Mat3, Iso4, Quat -------------------------------------------------

    FV_SCRIPT_CALL void Place(HostFunction function) {
        using F = HostFunction;
        const std::uint32_t at = A(0u);
        switch (function) {
        case F::Mat3Create:
        case F::Mat3SetIdentity: StoreMatrix(at, geometry::Matrix()); break;
        case F::Mat3Transpose:
            StoreMatrix(at, geometry::Transposed(LoadMatrix(at)));
            break;
        case F::Mat3Inverse: {
            geometry::Matrix value = LoadMatrix(at);
            const bool possible = geometry::Invert(&value);
            if (possible) StoreMatrix(at, value);
            m.Return(possible ? 1u : 0u);
            break;
        }
        case F::Mat3Mult:
            StoreMatrix(at, geometry::Product(LoadMatrix(A(1u)),
                                              LoadMatrix(at)));
            break;
        case F::Mat3LeftMult:
            StoreMatrix(at, geometry::Product(LoadMatrix(at),
                                              LoadMatrix(A(1u))));
            break;
        case F::Mat3Set:
            StoreMatrix(at, geometry::MatrixOf(LoadQuaternion(A(1u))));
            break;
        case F::Mat3SetRotateX:
        case F::Iso4SetRotateX:
        case F::Mat3SetRotateY:
        case F::Iso4SetRotateY:
        case F::Mat3SetRotateZ:
        case F::Iso4SetRotateZ: {
            const int axis = function == F::Mat3SetRotateX ||
                                             function == F::Iso4SetRotateX
                                     ? 0
                             : function == F::Mat3SetRotateY ||
                                             function == F::Iso4SetRotateY
                                     ? 1
                                     : 2;
            StoreMatrix(at, geometry::Rotated(LoadMatrix(at), axis, R(1u)));
            break;
        }
        case F::Iso4Create:
        case F::Iso4SetIdentity:
            StoreMatrix(at, geometry::Matrix());
            FillSame(at + 36u, 3u, 0u);
            break;
        case F::Iso4GetUp:
        case F::Iso4GetDir: {
            const std::uint32_t column =
                    at + (function == F::Iso4GetUp ? 4u : 8u);
            StoreVector(A(1u), {m.LoadReal(column), m.LoadReal(column + 12u),
                                m.LoadReal(column + 24u)});
            break;
        }
        case F::Iso4Inverse: {
            const geometry::Matrix turn =
                    geometry::Transposed(LoadMatrix(at));
            const geometry::Vector place = LoadVector(at + 36u);
            StoreMatrix(at, turn);
            StoreVector(at + 36u,
                        geometry::Turn(turn, {-place.x, -place.y, -place.z}));
            break;
        }
        case F::Iso4Mult: {
            const geometry::Matrix turn = LoadMatrix(A(1u));
            const geometry::Vector place = LoadVector(A(1u) + 36u);
            StoreMatrix(at, geometry::Product(turn, LoadMatrix(at)));
            StoreVector(at + 36u,
                        geometry::Move(turn, place, LoadVector(at + 36u)));
            break;
        }
        case F::QuatCreate: StoreQuaternion(at, geometry::Quaternion()); break;
        case F::QuatCreateOfFloatFloatFloatFloat:
            StoreQuaternion(at, {R(4u), R(1u), R(2u), R(3u)});
            break;
        case F::QuatGetYawPitchRoll: {
            const geometry::Vector angles =
                    geometry::YawPitchRoll(LoadQuaternion(at));
            m.StoreReal(A(1u), angles.x);
            m.StoreReal(A(2u), angles.y);
            m.StoreReal(A(3u), angles.z);
            break;
        }
        case F::QuatSetYawPitchRoll:
            StoreQuaternion(at, geometry::OfYawPitchRoll(R(1u), R(2u), R(3u)));
            break;
        case F::QuatMult:
            StoreQuaternion(at, geometry::Product(LoadQuaternion(at),
                                                  LoadQuaternion(A(1u))));
            break;
        case F::QuatSet:
            StoreQuaternion(at, geometry::QuaternionOf(LoadMatrix(A(1u))));
            break;
        default: m.Refuse(); break;
        }
    }

    // ---- Color ------------------------------------------------------------

    FV_SCRIPT_CALL void Colour(HostFunction function) {
        using F = HostFunction;
        const std::uint32_t at = A(0u);
        switch (function) {
        case F::ColorCreate:
            FillSame(at, 3u, 0u);
            m.StoreReal(at + 12u, 1.0f);
            break;
        case F::ColorCreateOfFloatFloatFloatFloat: Fill(at, 4u); break;
        case F::ColorGetHsv:
            StoreVector(A(1u), geometry::HueSaturationValue(LoadVector(at)));
            break;
        case F::ColorGetHsl:
            StoreVector(A(1u),
                        geometry::HueSaturationLightness(LoadVector(at)));
            break;
        case F::ColorSetHsv:
            StoreVector(at, geometry::OfHueSaturationValue(LoadVector(A(1u))));
            break;
        case F::ColorSetHsl:
            StoreVector(at,
                        geometry::OfHueSaturationLightness(LoadVector(A(1u))));
            break;
        case F::ColorSetByteRgb:
        case F::ColorSetByteRgba:
            for (std::uint32_t index = 0u;
                 index < (function == F::ColorSetByteRgb ? 3u : 4u); ++index) {
                m.StoreReal(at + index * 4u,
                            static_cast<float>(A(1u + index) & 0xffu) /
                                    255.0f);
            }
            break;
        default: m.Refuse(); break;
        }
    }

    // ---- Math -------------------------------------------------------------

    template <class Value>
    FV_SCRIPT_HD static Value Smaller(Value x, Value y) {
        return y > x ? x : y;
    }
    template <class Value>
    FV_SCRIPT_HD static Value Larger(Value x, Value y) {
        return y > x ? y : x;
    }
    template <class Value>
    FV_SCRIPT_HD static Value Between(Value value, Value least, Value most) {
        return least > value ? least : value > most ? most : value;
    }
    FV_SCRIPT_HD std::int32_t I(std::uint32_t index) const {
        return static_cast<std::int32_t>(A(index));
    }
    FV_SCRIPT_HD double D(std::uint32_t index) const {
        return math::DoubleOf(m.WideArgument(index * 2u));
    }
    // Only the larger half of the numbers is rounded on the way.
    FV_SCRIPT_HD static double FromUnsigned(std::uint32_t value) {
        const double wide = static_cast<double>(value);
        return value < 0x80000000u ? wide : math::Round24(wide);
    }
    FV_SCRIPT_HD void ReturnWhole(std::int32_t value) {
        m.Return(static_cast<std::uint32_t>(value));
    }
    FV_SCRIPT_HD void ReturnDouble(double value) {
        m.ReturnWide(math::BitsOf(value));
    }

    FV_SCRIPT_CALL void Number(HostFunction function) {
        using F = HostFunction;
        const float x = R(0u);
        switch (function) {
        case F::MathAbsInt:
            m.Return((A(0u) >> 31u) != 0u ? 0u - A(0u) : A(0u));
            break;
        case F::MathAbsFloat: m.Return(A(0u) & 0x7fffffffu); break;
        case F::MathSin: m.ReturnReal(math::Sin(x)); break;
        case F::MathAsin: m.ReturnReal(math::Asin(x)); break;
        case F::MathCos: m.ReturnReal(math::Cos(x)); break;
        case F::MathAcos: m.ReturnReal(math::Acos(x)); break;
        case F::MathTan: m.ReturnReal(math::Tan(x)); break;
        case F::MathAtan: m.ReturnReal(math::Atan(x)); break;
        case F::MathAtan2: m.ReturnReal(math::Atan2(x, R(1u))); break;
        case F::MathExp: m.ReturnReal(math::Exp(x)); break;
        case F::MathPow: m.ReturnReal(math::Pow(x, R(1u))); break;
        case F::MathSqrt: m.ReturnReal(math::Sqrt(x)); break;
        case F::MathLog: m.ReturnReal(math::Log(x)); break;
        case F::MathLog2: m.ReturnReal(math::Log2(x)); break;
        case F::MathLog10: m.ReturnReal(math::Log10(x)); break;
        case F::MathFloor:
            m.ReturnReal(
                    static_cast<float>(math::Floor(static_cast<double>(x))));
            break;
        case F::MathCeil:
            m.ReturnReal(
                    static_cast<float>(math::Ceil(static_cast<double>(x))));
            break;
        case F::MathRound: m.ReturnReal(math::Round(x)); break;
        case F::MathMinIntInt: ReturnWhole(Smaller(I(0u), I(1u))); break;
        case F::MathMinUintUint: m.Return(Smaller(A(0u), A(1u))); break;
        case F::MathMinFloatFloat: m.ReturnReal(Smaller(x, R(1u))); break;
        case F::MathMinDoubleDouble: ReturnDouble(Smaller(D(0u), D(1u))); break;
        case F::MathMaxIntInt: ReturnWhole(Larger(I(0u), I(1u))); break;
        case F::MathMaxUintUint: m.Return(Larger(A(0u), A(1u))); break;
        case F::MathMaxFloatFloat: m.ReturnReal(Larger(x, R(1u))); break;
        case F::MathMaxDoubleDouble: ReturnDouble(Larger(D(0u), D(1u))); break;
        case F::MathClampIntIntInt:
            ReturnWhole(Between(I(0u), I(1u), I(2u)));
            break;
        case F::MathClampUintUintUint:
            m.Return(Between(A(0u), A(1u), A(2u)));
            break;
        case F::MathClampFloatFloatFloat:
            m.ReturnReal(Between(x, R(1u), R(2u)));
            break;
        case F::MathClampDoubleDoubleDouble:
            ReturnDouble(Between(D(0u), D(1u), D(2u)));
            break;
        case F::MathIsNaN:
            m.Return((A(0u) & 0x7fffffffu) > 0x7f800000u ? 1u : 0u);
            break;
        case F::MathIsInfinite:
            m.Return((A(0u) & 0x7fffffffu) == 0x7f800000u ? 1u : 0u);
            break;
        case F::MathRandUintUint: {
            m.Return(AnyBetween(m.Memory(), A(0u), A(1u)));
            break;
        }
        case F::MathRandFloatFloat: {
            m.ReturnReal(AnyBetween(m.Memory(), x, R(1u)));
            break;
        }
        case F::MathDegToRad: {
            const float turned = static_cast<float>(static_cast<double>(x) *
                                                    math::Pi);
            m.ReturnReal(turned / 180.0f);
            break;
        }
        case F::MathRadToDeg: {
            const float turned = x * 180.0f;
            m.ReturnReal(static_cast<float>(static_cast<double>(turned) /
                                            3.1415927410125732));
            break;
        }
        default: m.Refuse(); break;
        }
    }

    // ---- ReadableStream, WritableStream: where the bytes are, 1 to read or 2
    // to write, for how many there is room, how many there are, the next -----

    static constexpr std::uint32_t Reads = 1u;
    static constexpr std::uint32_t Writes = 2u;
    static constexpr std::uint32_t Mode = 4u;
    static constexpr std::uint32_t Room = 8u;
    static constexpr std::uint32_t Size = 16u;
    static constexpr std::uint32_t Next = 20u;

    // The address of the next bytes, or 0 after an exception.
    FV_SCRIPT_HD std::uint32_t Take(std::uint32_t stream,
                                    std::uint32_t bytes) {
        const std::uint32_t next = m.Load(stream + Next);
        if (m.Load(stream + Mode) != Reads ||
            m.Load(stream + Size) - next < bytes) {
            m.Raise();
            return 0u;
        }
        m.Store(stream + Next, 4u, next + bytes);
        return m.Load(stream) + next;
    }
    FV_SCRIPT_HD std::uint32_t Grow(std::uint32_t stream,
                                    std::uint32_t bytes) {
        if (m.Load(stream + Mode) != Writes) {
            m.Raise();
            return 0u;
        }
        const std::uint32_t next = m.Load(stream + Next);
        std::uint32_t values = m.Load(stream);
        if (bytes > 0x00ffffffu || next + bytes > m.Load(stream + Room)) {
            const std::uint32_t room = (next + bytes) * 2u;
            const std::uint32_t larger =
                    m.Allocate(bytes > 0x00ffffffu ? 0x7fffffffu : room);
            if (larger == 0u) return 0u;
            if (next != 0u) m.Copy(larger, values, next);
            m.Memory().Free(values);
            values = larger;
            m.Store(stream, 4u, values);
            m.Store(stream + Room, 4u, room);
        }
        m.Store(stream + Next, 4u, next + bytes);
        m.Store(stream + Size, 4u, next + bytes);
        return values + next;
    }
    FV_SCRIPT_HD std::uint64_t TakeNumber(std::uint32_t stream,
                                          std::uint32_t bytes) {
        const std::uint32_t from = Take(stream, bytes);
        std::uint64_t value = 0u;
        for (std::uint32_t index = 0u; from != 0u && index < bytes; ++index) {
            value |= std::uint64_t{m.Load(from + index, 1u)} << (index * 8u);
        }
        return value;
    }
    FV_SCRIPT_HD void PutNumber(std::uint32_t stream, std::uint32_t bytes,
                                std::uint64_t value) {
        const std::uint32_t to = Grow(stream, bytes);
        for (std::uint32_t index = 0u; to != 0u && index < bytes; ++index) {
            m.Store(to + index, 1u,
                    static_cast<std::uint32_t>(value >> (index * 8u)) & 0xffu);
        }
    }

    FV_SCRIPT_HD void AssignStream(std::uint32_t to, std::uint32_t from,
                                   std::uint32_t mode) {
        if (to != from) {
            const std::uint32_t size = m.Load(from + Size);
            const std::uint32_t values =
                    size == 0u ? 0u : m.Allocate(size);
            if (!m.Runs()) return;
            m.Copy(values, m.Load(from), size);
            m.Memory().Free(m.Load(to));
            m.Store(to, 4u, values);
            m.Store(to + Room, 4u, size);
            m.Store(to + Size, 4u, size);
            m.Store(to + Next, 4u, m.Load(from + Next));
        }
        m.Store(to + Mode, 4u, mode);
        if (mode == Reads) m.Store(to + Next, 4u, 0u);
        m.Return(to);
    }

    FV_SCRIPT_HD void ReadText(std::uint32_t stream, std::uint32_t text) {
        const std::uint32_t length =
                static_cast<std::uint32_t>(TakeNumber(stream, 4u));
        if (!m.Runs()) return;
        if (length >= 0x10000000u || m.TextLength(text) != 0u) {
            m.Raise();
            return;
        }
        const std::uint32_t from = Take(stream, length);
        if (length == 0u || !m.Runs()) return;
        // Never more letters than bytes.
        const std::uint32_t letters = m.NewText(text, length);
        std::uint32_t count = 0u;
        for (std::uint32_t at = 0u; at < length && m.Runs();) {
            const std::uint32_t first = m.Load(from + at, 1u);
            const std::uint32_t more = first < 0xc0u   ? 0u
                                       : first < 0xe0u ? 1u
                                       : first < 0xf0u ? 2u
                                                       : 3u;
            std::uint32_t letter =
                    more == 0u ? first : first & (0x3fu >> more);
            for (std::uint32_t one = 1u; one <= more && at + one < length;
                 ++one) {
                letter = letter << 6u | (m.Load(from + at + one, 1u) & 0x3fu);
            }
            at += more + 1u;
            if (letter >= 0x10000u) {
                letter -= 0x10000u;
                m.Store(letters + count++ * 2u, 2u, 0xd800u | letter >> 10u);
                letter = 0xdc00u | (letter & 0x3ffu);
            }
            m.Store(letters + count++ * 2u, 2u, letter);
        }
        m.Store(text, 4u, count);
    }

    // The bytes of letter `*index` in UTF-8, the first in the lowest bits.
    FV_SCRIPT_HD std::uint32_t Encoded(std::uint32_t text,
                                       std::uint32_t *index,
                                       std::uint32_t *bytes) {
        std::uint32_t letter = m.TextAt(text, (*index)++);
        if (letter >= 0xd800u && letter < 0xdc00u &&
            *index < m.TextLength(text)) {
            letter = 0x10000u + ((letter & 0x3ffu) << 10u) +
                     (m.TextAt(text, (*index)++) & 0x3ffu);
        }
        *bytes = letter < 0x80u      ? 1u
                 : letter < 0x800u   ? 2u
                 : letter < 0x10000u ? 3u
                                     : 4u;
        if (*bytes == 1u) return letter;
        std::uint32_t result = 0u;
        for (std::uint32_t one = *bytes - 1u; one > 0u; --one) {
            result = (result | 0x80u | (letter & 0x3fu)) << 8u;
            letter >>= 6u;
        }
        return result | (0xf00u >> *bytes & 0xffu) | letter;
    }

    FV_SCRIPT_HD void WriteText(std::uint32_t stream, std::uint32_t text) {
        const std::uint32_t length = m.TextLength(text);
        std::uint32_t size = 0u;
        std::uint32_t bytes = 0u;
        for (std::uint32_t index = 0u; index < length && m.Runs();) {
            Encoded(text, &index, &bytes);
            size += bytes;
        }
        PutNumber(stream, 4u, size);
        for (std::uint32_t index = 0u; index < length && m.Runs();) {
            const std::uint32_t letter = Encoded(text, &index, &bytes);
            PutNumber(stream, bytes, letter);
        }
    }

    FV_SCRIPT_CALL void Stream(HostFunction function) {
        using F = HostFunction;
        const std::uint32_t at = A(0u);
        switch (function) {
        case F::ReadableStreamCreate:
        case F::WritableStreamCreate:
            FillSame(at, 8u, 0u);
            m.Store(at + Mode, 4u,
                    function == F::ReadableStreamCreate ? Reads : Writes);
            break;
        case F::ReadableStreamEnd:
        case F::WritableStreamEnd:
            m.Memory().Free(m.Load(at));
            m.Store(at, 4u, 0u);
            break;
        case F::ReadableStreamAssignReadableStream:
        case F::ReadableStreamAssignWritableStream:
            AssignStream(at, A(1u), Reads);
            break;
        case F::WritableStreamAssignReadableStream:
        case F::WritableStreamAssignWritableStream:
            AssignStream(at, A(1u), Writes);
            break;
        case F::ReadableStreamSkipData: Take(at, A(1u)); break;
        case F::ReadableStreamReadInt8:
        case F::ReadableStreamReadNat8: m.ReturnWide(TakeNumber(at, 1u)); break;
        case F::ReadableStreamReadInt16:
        case F::ReadableStreamReadNat16:
            m.ReturnWide(TakeNumber(at, 2u));
            break;
        case F::ReadableStreamReadInt32:
        case F::ReadableStreamReadNat32:
        case F::ReadableStreamReadFloat:
            m.ReturnWide(TakeNumber(at, 4u));
            break;
        case F::ReadableStreamReadInt64:
        case F::ReadableStreamReadNat64:
        case F::ReadableStreamReadDouble:
            m.ReturnWide(TakeNumber(at, 8u));
            break;
        case F::ReadableStreamReadString: ReadText(at, A(1u)); break;
        case F::ReadableStreamReadData: {
            const std::uint32_t list = A(1u);
            const std::uint32_t bytes = A(2u);
            if (m.Load(list) != 0u) {
                m.Raise();
                break;
            }
            const std::uint32_t from = Take(at, bytes);
            if (from == 0u || bytes == 0u) break;
            m.Memory().Free(m.Load(list + 4u));
            const std::uint32_t values = m.Allocate(bytes);
            if (values == 0u) break;
            m.Copy(values, from, bytes);
            m.Store(list, 4u, bytes);
            m.Store(list + 4u, 4u, values);
            m.Store(list + 8u, 4u, bytes);
            break;
        }
        case F::WritableStreamWriteInt8:
        case F::WritableStreamWriteNat8: PutNumber(at, 1u, A(1u)); break;
        case F::WritableStreamWriteInt16:
        case F::WritableStreamWriteNat16: PutNumber(at, 2u, A(1u)); break;
        case F::WritableStreamWriteInt32:
        case F::WritableStreamWriteNat32:
        case F::WritableStreamWriteFloat: PutNumber(at, 4u, A(1u)); break;
        case F::WritableStreamWriteInt64:
        case F::WritableStreamWriteNat64:
        case F::WritableStreamWriteDouble:
            PutNumber(at, 8u, m.WideArgument(1u));
            break;
        case F::WritableStreamWriteString: WriteText(at, A(1u)); break;
        case F::WritableStreamWriteData: {
            const std::uint32_t bytes = m.Load(A(1u));
            const std::uint32_t to = Grow(at, bytes);
            if (to != 0u) m.Copy(to, m.Load(A(1u) + 4u), bytes);
            break;
        }
        case F::ReadableStreamReset:
        case F::WritableStreamReset:
            m.Store(at + Next, 4u, 0u);
            if (function == F::WritableStreamReset) {
                m.Store(at + Size, 4u, 0u);
            }
            break;
        default: m.Refuse(); break;
        }
    }

    Machine &m;
};

}  // namespace forevervalidator::scripts

#endif
