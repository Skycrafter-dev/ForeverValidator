#include "engine/scripts/script_digest_builder.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

#include "engine/scripts/script_digest.h"
#include "engine/scripts/script_fields.h"
#include "engine/scripts/script_host_address.h"
#include "engine/scripts/script_interface.h"
#include "engine/scripts/script_memory.h"

namespace forevervalidator::scripts {
namespace {

using What = ScriptDigestOp::What;
using D = ScriptDigestOp;

// A word of which the event's end or its way may depend.
struct Node {
    enum class Kind : std::uint8_t { Constant, Given, Memory, Look, Work, Draw };
    Kind kind = Kind::Constant;
    std::uint32_t how = 0u;    // Work: how. Look: the bytes
    std::uint32_t order = 0u;  // Work::Against
    std::uint32_t value = 0u;  // Constant, Given, Memory: which. Look: the offset. Draw: which draw
    std::uint32_t x = 0u, y = 0u;

    auto Key() const {
        return std::make_tuple(kind, how, order, value, x, y);
    }
};

// What an event does to the game, in its order.
struct Effect {
    enum class Kind : std::uint32_t { Store, Play, Scale };
    Kind kind = Kind::Store;
    std::uint32_t address = 0u;
    std::array<std::uint32_t, 3> of{};  // (nodes)
};

// What is known at a place of the event, whatever the race is like.
struct State {
    std::uint32_t pc = 0u, sp = 0u, fp = 0u;
    std::vector<std::array<std::uint32_t, 3>> frames;  // function, pc, fp of the caller
    std::uint32_t function = 0u;
    std::map<std::uint32_t, std::uint32_t> stack;
    std::uint32_t value = 0u, object = 0u;  // (nodes)
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> writes;  // address, bytes
    std::vector<Effect> effects;
    std::uint32_t draws = 0u;
    std::map<std::uint32_t, std::uint32_t> known;  // a node and the constant it is here
    std::map<std::uint32_t, std::uint32_t> results;  // of a comparison: which there may be
    std::set<std::uint32_t> made;  // nodes that have their place
};

class Builder {
public:
    Builder(ScriptImage &image, std::uint32_t race, std::uint32_t ownWords)
        : image_(image), race_(race),
          firstOwn_(MemoryBase + ScriptMemory::HeaderWords * 4u),
          lastOwn_(firstOwn_ + ownWords * 4u) {
        image_.digest.assign(1u, ScriptDigestOp{});
        image_.digestStarts.assign(image_.functions.size(), 0u);
    }

    void Digest(std::uint32_t function) {
        if (function >= image_.functions.size() ||
            image_.digestStarts[function] != 0u) {
            return;
        }
        const ScriptFunction &its = image_.functions[function];
        if (its.argumentWords == 0u || its.argumentWords > 3u) return;
        nodes_.clear();
        byKey_.clear();
        places_.clear();
        met_.clear();
        steps_ = 0u;
        Constant(0u);
        State state;
        const std::uint32_t top = image_.stackWords - 1u;
        state.sp = top - its.argumentWords;
        state.fp = top;
        for (std::uint32_t index = 0u; index < its.argumentWords; ++index) {
            state.stack[state.sp + index] =
                    index == 0u ? Constant(race_)
                                : Add({Node::Kind::Given, 0u, 0u, index});
        }
        const std::size_t before = image_.digest.size();
        firstOp_ = before;
        if (Enter(state, function)) Follow(std::move(state));
        // (nothing but a giving up is worth nothing)
        const bool ends = std::any_of(
                image_.digest.begin() + static_cast<std::ptrdiff_t>(before),
                image_.digest.end(), [](const ScriptDigestOp &op) { return op.what == What::End; });
        if (!ends) {
            image_.digest.resize(before);
            return;
        }
        image_.digestStarts[function] = static_cast<std::uint32_t>(before);
    }

private:
    static constexpr std::size_t MostOps = 4096u;
    static constexpr std::uint32_t MostSteps = 400000u;
    static constexpr std::uint32_t FrameWords = 3u;
    static constexpr std::uint32_t Any = D::Less | D::Same | D::More;

    std::uint32_t Add(const Node &node) {
        const auto found = byKey_.find(node.Key());
        if (found != byKey_.end()) return found->second;
        nodes_.push_back(node);
        const auto index = static_cast<std::uint32_t>(nodes_.size() - 1u);
        byKey_.emplace(node.Key(), index);
        return index;
    }
    std::uint32_t Constant(std::uint32_t value) {
        return Add({Node::Kind::Constant, 0u, 0u, value});
    }
    bool IsConstant(std::uint32_t node) const {
        return nodes_[node].kind == Node::Kind::Constant;
    }

    // The largest that it can be.
    std::uint32_t Most(std::uint32_t node) const {
        const Node &its = nodes_[node];
        if (its.kind == Node::Kind::Constant) return its.value;
        if (its.kind == Node::Kind::Look && its.how == 1u) return 255u;
        if (its.kind == Node::Kind::Work && its.how == D::And) {
            return std::min(Most(its.x), Most(its.y));
        }
        return 0xffffffffu;
    }

    std::uint32_t Work(std::uint32_t how, std::uint32_t x, std::uint32_t y,
                       std::uint32_t order = 0u) {
        if (IsConstant(x) && IsConstant(y)) {
            return Constant(ScriptDigestWork(how, order, nodes_[x].value,
                                             nodes_[y].value));
        }
        if (how == D::And && IsConstant(y)) {
            const std::uint32_t mask = nodes_[y].value;
            if (mask == 0u) return Constant(0u);
            if ((mask & (mask + 1u)) == 0u && Most(x) <= mask) return x;
        }
        return Add({Node::Kind::Work, how, order, 0u, x, y});
    }

    // The node with what is known of it here.
    std::uint32_t Here(const State &state, std::uint32_t node) {
        const auto known = state.known.find(node);
        if (known != state.known.end()) return Constant(known->second);
        const Node its = nodes_[node];
        if (its.kind != Node::Kind::Work) return node;
        const std::uint32_t x = Here(state, its.x), y = Here(state, its.y);
        const std::uint32_t result =
                x == its.x && y == its.y ? node
                                         : Work(its.how, x, y, its.order);
        const auto some = state.results.find(result);
        if (some != state.results.end()) {
            if (some->second == D::Less) return Constant(0xffffffffu);
            if (some->second == D::Same) return Constant(0u);
            if (some->second == D::More) return Constant(1u);
        }
        return result;
    }

    // ---- The digest's instructions -----------------------------------------

    std::uint32_t At() const { return static_cast<std::uint32_t>(image_.digest.size()); }
    std::uint32_t Put(const ScriptDigestOp &op) {
        image_.digest.push_back(op);
        return At() - 1u;
    }
    bool Place(std::uint32_t node, std::uint8_t *place) {
        const auto found = places_.find(node);
        if (found != places_.end()) {
            *place = found->second;
            return true;
        }
        if (places_.size() >= D::Places) return false;
        *place = static_cast<std::uint8_t>(places_.size());
        places_.emplace(node, *place);
        return true;
    }
    void UseX(ScriptDigestOp &op, std::uint32_t node) {
        if (IsConstant(node)) {
            op.x = D::Constant;
            op.other = nodes_[node].value;
        } else {
            op.x = places_.at(node);
        }
    }
    void UseY(ScriptDigestOp &op, std::uint32_t node) {
        if (IsConstant(node)) {
            op.y = D::Constant;
            op.value = nodes_[node].value;
        } else {
            op.y = places_.at(node);
        }
    }
    // Instructions that give a node its place, if it has none yet.
    bool Make(State &state, std::uint32_t node) {
        const Node its = nodes_[node];
        if (its.kind == Node::Kind::Constant || state.made.count(node) != 0u) {
            return true;
        }
        ScriptDigestOp op;
        switch (its.kind) {
        case Node::Kind::Given:
            op.what = What::Given;
            op.value = its.value;
            break;
        case Node::Kind::Memory:
            op.what = What::Memory;
            op.value = its.value;
            break;
        case Node::Kind::Look:
            if (!Make(state, its.x)) return false;
            op.what = What::Look;
            op.how = static_cast<std::uint8_t>(its.how);
            op.value = its.value;
            UseX(op, its.x);
            break;
        case Node::Kind::Draw: return false;  // (is made where it is drawn)
        default:
            if (!Make(state, its.x) || !Make(state, its.y)) return false;
            op.what = What::Work;
            op.how = static_cast<std::uint8_t>(its.how);
            op.order = static_cast<std::uint8_t>(its.order);
            UseX(op, its.x);
            UseY(op, its.y);
            break;
        }
        if (!Place(node, &op.to)) return false;
        Put(op);
        state.made.insert(node);
        return true;
    }

    // ---- The event, place by place -----------------------------------------

    bool Enter(State &state, std::uint32_t index) {
        if (index >= image_.functions.size()) return false;
        const ScriptFunction &function = image_.functions[index];
        const auto bottom =
                static_cast<std::uint32_t>(state.frames.size() + 1u) * FrameWords;
        if (state.sp < bottom || state.sp - bottom < function.stackWords ||
            state.frames.size() > 64u) {
            return false;
        }
        state.frames.push_back({state.function, state.pc, state.fp});
        state.function = index;
        state.pc = function.code;
        state.fp = state.sp;
        state.sp -= function.variableWords;
        Forget(state);
        for (std::uint32_t one = 0u; one < function.pointerCount; ++one) {
            state.stack[state.fp -
                        static_cast<std::uint32_t>(
                                image_.variables[function.firstPointer + one])] =
                    Constant(0u);
        }
        return true;
    }
    // What lies below the top of the stack is nobody's.
    static void Forget(State &state) {
        state.stack.erase(state.stack.begin(), state.stack.lower_bound(state.sp));
    }

    bool Read(const State &state, std::uint32_t place, std::uint32_t *node) {
        const auto found = state.stack.find(place);
        if (found == state.stack.end()) return false;
        *node = Here(state, found->second);
        return true;
    }

    // What is at an address. False: it is not known here.
    bool Load(State &state, std::uint32_t address, std::uint32_t bytes,
              std::uint32_t *node) {
        if (!IsConstant(address)) {
            if (!state.writes.empty() || !state.effects.empty()) return false;
            const Node its = nodes_[address];
            std::uint32_t from = address, offset = 0u;
            if (its.kind == Node::Kind::Work && its.how == D::Add &&
                IsConstant(its.y)) {
                from = its.x;
                offset = nodes_[its.y].value;
            }
            *node = Add({Node::Kind::Look, bytes, 0u, offset, from});
            return Make(state, *node);
        }
        const std::uint32_t at = nodes_[address].value;
        if (bytes == 4u && (at & 3u) != 0u) return false;
        const std::uint32_t shift = (at & 3u) * 8u, whole = at & ~3u;
        if (at >= HostBase) {
            // (what only looks: the car, its wheels and its body, the player)
            const HostObject object = HostObjectOf(at);
            if (object != HostObject::Player && object != HostObject::Car &&
                object != HostObject::Dyna && object != HostObject::Wheel) {
                return false;
            }
            for (const Effect &effect : state.effects) {
                if (effect.kind != Effect::Kind::Store || effect.address == whole || !OfBody(at)) return false;
            }
            *node = Add({Node::Kind::Look, bytes, 0u, at, Constant(0u)});
            return Make(state, *node);
        }
        if (at >= StackBase) {
            if (bytes != 4u) {
                if (!Read(state, (whole - StackBase) / 4u, node) || shift != 0u) return false;
                *node = Work(D::And, *node, Constant(0xffu));
                return true;
            }
            return Read(state, (at - StackBase) / 4u, node);
        }
        if (at >= ConstantBase) {
            const std::uint32_t index = (at - ConstantBase) / 4u;
            if (index >= image_.constants.size()) return false;
            const std::uint32_t word = image_.constants[index] >> shift;
            *node = Constant(bytes == 4u ? word : word & 0xffu);
            return true;
        }
        for (const auto &write : state.writes) {
            if ((write.first.first & ~3u) != whole) continue;
            if (write.first != std::make_pair(at, bytes)) return false;
            *node = bytes == 4u ? Here(state, write.second)
                                : Work(D::And, Here(state, write.second), Constant(0xffu));
            return true;
        }
        if (!Own(at)) {
            // (there for certain only if it is a variable)
            for (const Effect &effect : state.effects) {
                if (effect.kind != Effect::Kind::Store) return false;
            }
            *node = Add({Node::Kind::Look, bytes, 0u, at, Constant(0u)});
            return Make(state, *node);
        }
        if (bytes == 4u) {
            *node = Here(state, Add({Node::Kind::Memory, 0u, 0u, (at - MemoryBase) / 4u}));
            return true;
        }
        *node = Here(state, Add({Node::Kind::Look, 1u, 0u, at, Constant(0u)}));
        return true;
    }
    bool Own(std::uint32_t address) const {
        return address >= firstOwn_ && address < lastOwn_;
    }
    // Of the body's present state: nothing else is the same word, and the game
    // does nothing else when it is written.
    static bool OfBody(std::uint32_t address) {
        const std::uint32_t offset = HostOffsetOf(address);
        return HostObjectOf(address) == HostObject::Dyna && offset >= 448u && offset < 448u + fields::DynaStateBytes;
    }
    bool Store(State &state, std::uint32_t address, std::uint32_t bytes,
               std::uint32_t node) {
        if (!IsConstant(address)) return false;
        const std::uint32_t at = nodes_[address].value;
        if (at >= HostBase) {
            if (bytes != 4u || (at & 3u) != 0u || !OfBody(at)) return false;
            state.effects.push_back({Effect::Kind::Store, at, {node, 0u, 0u}});
            return true;
        }
        if (at >= StackBase && at < HostBase) {
            if (bytes != 4u || (at & 3u) != 0u) return false;
            const std::uint32_t place = (at - StackBase) / 4u;
            if (place < state.sp || place >= image_.stackWords) return false;
            state.stack[place] = node;
            return true;
        }
        if (!Own(at) || (bytes == 4u && (at & 3u) != 0u)) return false;
        for (const auto &write : state.writes) {
            if ((write.first.first & ~3u) == (at & ~3u) &&
                write.first != std::make_pair(at, bytes)) {
                return false;
            }
        }
        state.writes[{at, bytes}] = node;
        return true;
    }

    // What the way from here on can depend on, and nothing else.
    std::vector<std::uint32_t> Key(State &state) {
        std::set<std::uint32_t> used;
        const auto use = [&](auto &&self, std::uint32_t node) -> void {
            if (!used.insert(node).second) return;
            const Node &its = nodes_[node];
            if (its.kind == Node::Kind::Work) {
                self(self, its.x);
                self(self, its.y);
            } else if (its.kind == Node::Kind::Look) {
                self(self, its.x);
            }
        };
        for (auto &word : state.stack) {
            word.second = Here(state, word.second);
            use(use, word.second);
        }
        for (auto &write : state.writes) {
            write.second = Here(state, write.second);
            use(use, write.second);
        }
        for (Effect &effect : state.effects) {
            for (std::uint32_t &node : effect.of) {
                node = Here(state, node);
                use(use, node);
            }
        }
        state.value = Here(state, state.value);
        state.object = Here(state, state.object);
        use(use, state.value);
        use(use, state.object);
        const auto unused = [&](auto &of, auto &&node) {
            for (auto at = of.begin(); at != of.end();) {
                at = used.count(node(*at)) != 0u ? std::next(at) : of.erase(at);
            }
        };
        unused(state.known, [](const auto &one) { return one.first; });
        for (auto at = state.results.begin(); at != state.results.end();) {
            // (what is known of a word that is still there)
            at = used.count(at->first) != 0u || used.count(nodes_[at->first].x) != 0u ? std::next(at) : state.results.erase(at);
        }
        unused(state.made, [](std::uint32_t one) { return one; });
        std::vector<std::uint32_t> key{state.pc, state.sp, state.fp, state.function,
                                       state.value, state.object, state.draws};
        const auto put = [&](std::size_t count) { key.push_back(static_cast<std::uint32_t>(count)); };
        put(state.frames.size());
        for (const auto &frame : state.frames) key.insert(key.end(), frame.begin(), frame.end());
        put(state.stack.size());
        for (const auto &word : state.stack) key.insert(key.end(), {word.first, word.second});
        put(state.writes.size());
        for (const auto &write : state.writes) {
            key.insert(key.end(), {write.first.first, write.first.second, write.second});
        }
        put(state.effects.size());
        for (const Effect &effect : state.effects) {
            key.insert(key.end(), {static_cast<std::uint32_t>(effect.kind), effect.address, effect.of[0], effect.of[1], effect.of[2]});
        }
        put(state.known.size());
        for (const auto &one : state.known) key.insert(key.end(), {one.first, one.second});
        put(state.results.size());
        for (const auto &one : state.results) key.insert(key.end(), {one.first, one.second});
        put(state.made.size());
        key.insert(key.end(), state.made.begin(), state.made.end());
        return key;
    }

    bool Full() const {
        return image_.digest.size() - firstOp_ > MostOps || steps_ > MostSteps;
    }

    // Parts where x against y decides: 'state' goes on where the result is one
    // of 'wanted', 'to' is where it goes on otherwise. False: that is where no
    // digest goes.
    bool Part(State &state, std::uint32_t order, std::uint32_t x, std::uint32_t y,
              std::uint32_t wanted, std::optional<std::uint32_t> otherwise,
              bool *goes) {
        x = Here(state, x);
        y = Here(state, y);
        const std::uint32_t node = Work(D::Against, x, y, order);
        std::uint32_t can = Any;
        if (IsConstant(node)) {
            const std::uint32_t its = nodes_[node].value;
            can = its == 0u ? D::Same : its == 1u ? D::More : D::Less;
        } else {
            if (const auto some = state.results.find(node); some != state.results.end()) can = some->second;
            if (y == Constant(0u) && (order == D::Unsigned || (order == D::Whole && Most(x) <= 0x7fffffffu))) can &= ~D::Less;
        }
        if ((can & wanted) == can || (can & wanted) == 0u) {
            *goes = (can & wanted) != 0u;
            return true;
        }
        if (Full() || !Make(state, x) || !Make(state, y)) return false;
        ScriptDigestOp op;
        op.what = What::Part;
        op.how = static_cast<std::uint8_t>(wanted);
        op.order = static_cast<std::uint8_t>(order);
        // (x is no constant: it would take the place of where to go)
        std::uint32_t first = x, second = y;
        if (IsConstant(first)) {
            std::swap(first, second);
            op.how = static_cast<std::uint8_t>((wanted & D::Same) | ((wanted & D::Less) != 0u ? D::More : 0u) | ((wanted & D::More) != 0u ? D::Less : 0u));
            if (order == D::Real) return false;  // (no number is neither less nor more the other way round)
        }
        op.x = places_.at(first);
        UseY(op, second);
        const std::uint32_t at = Put(op);
        State left = state;
        Learn(state, node, order, x, y, can & wanted);
        Learn(left, node, order, x, y, can & ~wanted);
        *goes = true;
        if (otherwise.has_value()) {
            left.pc = *otherwise;
            waiting_.push_back({at, std::move(left)});
        } else {
            image_.digest[at].other = 0u;  // (gives up)
        }
        return true;
    }
    void Learn(State &state, std::uint32_t node, std::uint32_t order, std::uint32_t x,
               std::uint32_t y, std::uint32_t results) {
        state.results[node] = results;
        if (order == D::Real || !IsConstant(y)) return;
        if (results == D::Same) {
            state.known[x] = nodes_[y].value;
        } else if ((results & D::Same) == 0u && nodes_[y].value == 0u && Most(x) == 1u) {
            state.known[x] = 1u;
        }
    }

    // A jump: on a word's order against 0 or on its lowest byte.
    bool Jump(State &state, std::uint32_t wanted, bool low, std::uint32_t target) {
        const std::uint32_t node = Here(state, state.value);
        const std::uint32_t behind = state.pc;
        bool goes = false;
        std::uint32_t order = D::Whole, x = node, y = Constant(0u), results = wanted;
        const Node its = nodes_[node];
        if (low) {
            order = D::Unsigned;
            // (wanted: Same for 0, the two others for anything else)
            if (its.kind == Node::Kind::Work && its.how == D::Against) {
                // (0, 1 or all bits: its lowest byte says the same as all of it)
                order = its.order; x = its.x; y = its.y;
            } else {
                x = Work(D::And, node, Constant(0xffu));
                if (wanted != D::Same) results = D::More;
            }
        } else if (its.kind == Node::Kind::Work && its.how == D::Against) {
            order = its.order; x = its.x; y = its.y;
        }
        // The way without the jump comes next; the other is made later.
        if (!Part(state, order, x, y, Any & ~results, target, &goes)) return false;
        state.pc = goes ? behind : target;
        return true;
    }
    // A word that is 1 where a result is one of 'wanted', else 0: a parting, as
    // what the scripts ask of it is nearly always the next jump.
    bool Test(State &state, std::uint32_t wanted) {
        const std::uint32_t node = Here(state, state.value);
        const Node its = nodes_[node];
        std::uint32_t order = D::Whole, x = node, y = Constant(0u);
        if (its.kind == Node::Kind::Work && its.how == D::Against) {
            order = its.order; x = its.x; y = its.y;
        }
        return Decide(state, order, x, y, wanted);
    }
    // The state's value becomes 1 or 0; the way where it is 0 is made later.
    bool Decide(State &state, std::uint32_t order, std::uint32_t x, std::uint32_t y,
                std::uint32_t wanted) {
        bool goes = false;
        const std::size_t before = waiting_.size();
        if (!Part(state, order, x, y, wanted, state.pc, &goes)) return false;
        state.value = Constant(goes ? 1u : 0u);
        if (waiting_.size() != before) waiting_.back().state.value = Constant(0u);
        return true;
    }

    // Follows an event to its end, and all ways that part from it.
    void Follow(State start) {
        waiting_.clear();
        Way(std::move(start));
        while (!waiting_.empty()) {
            Waiting next = std::move(waiting_.back());
            waiting_.pop_back();
            const std::uint32_t at = Start(next.state);
            image_.digest[next.op].other = at;
        }
    }
    std::uint32_t Start(State &state) {
        if (Full()) return 0u;
        std::vector<std::uint32_t> key = Key(state);
        if (const auto found = met_.find(key); found != met_.end()) return found->second;
        const std::uint32_t at = At();
        met_.emplace(std::move(key), at);
        Way(std::move(state));
        return at;
    }

    void Way(State state) {
        for (;;) {
            const std::size_t waited = waiting_.size();
            switch (Step(state)) {
            case Next::On: break;
            case Next::Over: return;
            case Next::Unknown:
                Put(ScriptDigestOp{});
                return;
            }
            if (waiting_.size() != waited) {
                // After a parting: this may be where another way has been.
                std::vector<std::uint32_t> key = Key(state);
                const auto found = met_.find(key);
                if (found != met_.end()) {
                    ScriptDigestOp op;
                    op.what = What::Go;
                    op.other = found->second;
                    Put(op);
                    return;
                }
                met_.emplace(std::move(key), At());
            }
        }
    }

    enum class Next { On, Over, Unknown };

    Next Step(State &state) {
        if (Full() || state.pc >= image_.code.size()) return Next::Unknown;
        ++steps_;
        const ScriptOp &op = image_.code[state.pc];
        ++state.pc;
        const std::uint32_t a = state.fp - static_cast<std::uint32_t>(std::int32_t{op.a}),
                            b = state.fp - static_cast<std::uint32_t>(std::int32_t{op.b}),
                            c = state.fp - static_cast<std::uint32_t>(std::int32_t{op.c});
        std::uint32_t x = 0u, y = 0u;
        const auto good = [](bool is) { return is ? Next::On : Next::Unknown; };
        const auto push = [&](std::uint32_t node) { state.stack[--state.sp] = node; };
        const auto nonzero = [&](std::uint32_t node) {
            bool goes = false;
            return Part(state, D::Unsigned, node, Constant(0u), D::More | D::Less, std::nullopt, &goes) && goes;
        };
        switch (static_cast<Op>(op.code)) {
        case Op::PopPtr:
            ++state.sp;
            Forget(state);
            return Next::On;
        case Op::PshGPtr:
        case Op::PshG4:
            if (!Load(state, Constant(op.value), 4u, &x)) return Next::Unknown;
            push(x);
            return Next::On;
        case Op::PshC4:
        case Op::TYPEID:
        case Op::OBJTYPE:
        case Op::PGA:
        case Op::FuncPtr: push(Constant(op.value)); return Next::On;
        case Op::PshV4:
        case Op::PshVPtr:
            if (!Read(state, a, &x)) return Next::Unknown;
            push(x);
            return Next::On;
        case Op::PSF: push(Constant(StackBase + a * 4u)); return Next::On;
        case Op::VAR:
            push(Constant(static_cast<std::uint32_t>(std::int32_t{op.a})));
            return Next::On;
        case Op::PshNull: push(Constant(0u)); return Next::On;
        case Op::PshRPtr: push(state.value); return Next::On;
        case Op::PopRPtr:
            if (!Read(state, state.sp, &x)) return Next::Unknown;
            state.value = x;
            ++state.sp;
            Forget(state);
            return Next::On;
        case Op::RDSPtr:
            if (!Read(state, state.sp, &x) || !Load(state, x, 4u, &y)) return Next::Unknown;
            state.stack[state.sp] = y;
            return Next::On;
        case Op::ADDSi:
            if (!Read(state, state.sp, &x) || !nonzero(x)) return Next::Unknown;
            state.stack[state.sp] = Work(D::Add, x, Constant(static_cast<std::uint32_t>(std::int32_t{op.a})));
            return Next::On;
        case Op::CHKREF: return good(Read(state, state.sp, &x) && nonzero(x));
        case Op::ChkNullV: return good(Read(state, a, &x) && nonzero(x));
        case Op::ClrVPtr: state.stack[a] = Constant(0u); return Next::On;
        case Op::FREE:
            if (!Read(state, a, &x)) return Next::Unknown;
            if (x != Constant(0u) && image_.types[op.value].kind != ScriptTypeKind::Host) return Next::Unknown;
            state.stack[a] = Constant(0u);
            return Next::On;
        case Op::RefCpyV: {
            const ScriptTypeKind kind = image_.types[op.value].kind;
            if (kind == ScriptTypeKind::Object || kind == ScriptTypeKind::Handle || !Read(state, state.sp, &x)) return Next::Unknown;
            state.stack[a] = x;
            return Next::On;
        }
        case Op::STOREOBJ:
            state.stack[a] = state.object;
            state.object = Constant(0u);
            return Next::On;
        case Op::LOADOBJ:
            if (!Read(state, a, &x)) return Next::Unknown;
            state.object = x;
            state.stack[a] = Constant(0u);
            return Next::On;
        case Op::GETOBJ:
        case Op::GETOBJREF: {
            const std::uint32_t top = state.sp + static_cast<std::uint16_t>(op.a);
            if (!Read(state, top, &x) || !IsConstant(x)) return Next::Unknown;
            const std::uint32_t variable = state.fp - nodes_[x].value;
            if (!Read(state, variable, &y)) return Next::Unknown;
            state.stack[top] = y;
            if (static_cast<Op>(op.code) == Op::GETOBJ) state.stack[variable] = Constant(0u);
            return Next::On;
        }
        case Op::GETREF: {
            const std::uint32_t top = state.sp + static_cast<std::uint16_t>(op.a);
            if (!Read(state, top, &x) || !IsConstant(x)) return Next::Unknown;
            state.stack[top] = Constant(StackBase + (state.fp - nodes_[x].value) * 4u);
            return Next::On;
        }
        case Op::COPY: {
            if (!Read(state, state.sp, &x) || !Read(state, state.sp + 1u, &y) || !nonzero(x) || !nonzero(y)) return Next::Unknown;
            ++state.sp;
            state.stack[state.sp] = x;
            Forget(state);
            return good(CopyWords(state, x, y, static_cast<std::uint16_t>(op.a)));
        }
        case Op::CALLSYS:
        case Op::Thiscall1: return good(Ask(state, op));
        case Op::CALL: return good(Enter(state, op.value));
        case Op::RET: {
            if (state.frames.size() == 1u) return End(state) ? Next::Over : Next::Unknown;
            state.sp = state.fp + image_.functions[state.function].argumentWords;
            state.function = state.frames.back()[0];
            state.pc = state.frames.back()[1];
            state.fp = state.frames.back()[2];
            state.frames.pop_back();
            Forget(state);
            return Next::On;
        }

        case Op::JMP: state.pc = op.value; return Next::On;
        case Op::JZ: return good(Jump(state, D::Same, false, op.value));
        case Op::JNZ: return good(Jump(state, D::Less | D::More, false, op.value));
        case Op::JS: return good(Jump(state, D::Less, false, op.value));
        case Op::JNS: return good(Jump(state, D::Same | D::More, false, op.value));
        case Op::JP: return good(Jump(state, D::More, false, op.value));
        case Op::JNP: return good(Jump(state, D::Same | D::Less, false, op.value));
        case Op::JLowZ: return good(Jump(state, D::Same, true, op.value));
        case Op::JLowNZ: return good(Jump(state, D::Less | D::More, true, op.value));
        case Op::TZ: return good(Test(state, D::Same));
        case Op::TNZ: return good(Test(state, D::Less | D::More));
        case Op::TS: return good(Test(state, D::Less));
        case Op::TNS: return good(Test(state, D::Same | D::More));
        case Op::TP: return good(Test(state, D::More));
        case Op::TNP: return good(Test(state, D::Same | D::Less));
        case Op::ClrHi:
            state.value = Work(D::And, Here(state, state.value), Constant(0xffu));
            return Next::On;

        case Op::CMPi:
        case Op::CMPu:
        case Op::CmpPtr:
        case Op::CMPf:
        case Op::CMPIi:
        case Op::CMPIu:
        case Op::CMPIf: {
            const Op which = static_cast<Op>(op.code);
            const bool constant = which == Op::CMPIi || which == Op::CMPIu || which == Op::CMPIf;
            if (!Read(state, a, &x) || (!constant && !Read(state, b, &y))) return Next::Unknown;
            if (constant) y = Constant(op.value);
            state.value = Work(D::Against, x, y,
                               which == Op::CMPf || which == Op::CMPIf   ? D::Real
                               : which == Op::CMPi || which == Op::CMPIi ? D::Whole
                                                                         : D::Unsigned);
            return Next::On;
        }
        case Op::SetV1:
        case Op::SetV2:
        case Op::SetV4: state.stack[a] = Constant(op.value); return Next::On;
        case Op::SetG4: return good(Store(state, Constant(op.value), 4u, Constant(op.second)));
        case Op::CpyVtoV4:
            if (!Read(state, b, &x)) return Next::Unknown;
            state.stack[a] = x;
            return Next::On;
        case Op::CpyVtoR4:
            if (!Read(state, a, &x)) return Next::Unknown;
            state.value = x;
            return Next::On;
        case Op::CpyVtoG4:
            return good(Read(state, a, &x) && Store(state, Constant(op.value), 4u, x));
        case Op::WRTV4:
            return good(Read(state, a, &x) && Store(state, Here(state, state.value), 4u, x));
        case Op::WRTV1:
            return good(Read(state, a, &x) && Store(state, Here(state, state.value), 1u, x));
        case Op::INCi:
        case Op::DECi: {
            const std::uint32_t at = Here(state, state.value);
            return good(IsConstant(at) && Load(state, at, 4u, &x) &&
                        Store(state, at, 4u, Work(D::Add, x, Constant(static_cast<Op>(op.code) == Op::INCi ? 1u : 0xffffffffu))));
        }
        case Op::CpyRtoV4: state.stack[a] = state.value; return Next::On;
        case Op::CpyGtoV4:
        case Op::LdGRdR4:
            if (!Load(state, Constant(op.value), 4u, &x)) return Next::Unknown;
            state.stack[a] = x;
            if (static_cast<Op>(op.code) == Op::LdGRdR4) state.value = Constant(op.value);
            return Next::On;
        case Op::RDR4:
        case Op::RDR1:
            if (!Load(state, Here(state, state.value), static_cast<Op>(op.code) == Op::RDR4 ? 4u : 1u, &x)) return Next::Unknown;
            state.stack[a] = x;
            return Next::On;
        case Op::LDG: state.value = Constant(op.value); return Next::On;
        case Op::LDV: state.value = Constant(StackBase + a * 4u); return Next::On;
        case Op::LoadThisR:
        case Op::LoadRObjR: {
            const bool own = static_cast<Op>(op.code) == Op::LoadThisR;
            if (!Read(state, own ? state.fp : a, &x) || !nonzero(x)) return Next::Unknown;
            state.value = Work(D::Add, x, Constant(static_cast<std::uint32_t>(std::int32_t{own ? op.a : op.b})));
            return Next::On;
        }
        case Op::LoadVObjR:
            state.value = Constant(StackBase + a * 4u + static_cast<std::uint32_t>(std::int32_t{op.b}));
            return Next::On;

        case Op::NOT: {
            if (!Read(state, a, &x)) return Next::Unknown;
            const std::uint32_t before = state.value;
            const std::size_t waited = waiting_.size();
            if (!Decide(state, D::Unsigned, x, Constant(0u), D::Same)) return Next::Unknown;
            const auto back = [&](State &to) { to.stack[a] = to.value; to.value = before; };
            back(state);
            if (waiting_.size() != waited) back(waiting_.back().state);
            return Next::On;
        }
        case Op::NEGi: return Own1(state, a, D::Subtract, 0u, true);
        case Op::NEGf: return Own1(state, a, D::Xor, 0x80000000u, false);
        case Op::IncVi: return Own1(state, a, D::Add, 1u, false);
        case Op::DecVi: return Own1(state, a, D::Add, 0xffffffffu, false);
        case Op::iTOf: return Own1(state, a, D::RealOfWhole, 0u, false);
        case Op::ADDi: return Two(state, a, b, c, D::Add);
        case Op::SUBi: return Two(state, a, b, c, D::Subtract);
        case Op::MULi: return Two(state, a, b, c, D::Times);
        case Op::BAND: return Two(state, a, b, c, D::And);
        case Op::BOR: return Two(state, a, b, c, D::Or);
        case Op::BXOR: return Two(state, a, b, c, D::Xor);
        case Op::ADDf: return Two(state, a, b, c, D::AddReal);
        case Op::SUBf: return Two(state, a, b, c, D::SubtractReal);
        case Op::MULf: return Two(state, a, b, c, D::TimesReal);
        case Op::DIVi: return Divided(state, a, b, c, D::Quotient, D::Whole);
        case Op::MODi: return Divided(state, a, b, c, D::Remainder, D::Whole);
        case Op::DIVu: return Divided(state, a, b, c, D::Quotient, D::Unsigned);
        case Op::MODu: return Divided(state, a, b, c, D::Remainder, D::Unsigned);
        case Op::DIVf: return Divided(state, a, b, c, D::QuotientReal, D::Real);
        case Op::ADDIi: return WithValue(state, a, b, op.value, D::Add);
        case Op::SUBIi: return WithValue(state, a, b, op.value, D::Subtract);
        case Op::MULIi: return WithValue(state, a, b, op.value, D::Times);
        case Op::ADDIf: return WithValue(state, a, b, op.value, D::AddReal);
        case Op::SUBIf: return WithValue(state, a, b, op.value, D::SubtractReal);
        case Op::MULIf: return WithValue(state, a, b, op.value, D::TimesReal);
        case Op::SUSPEND:
        case Op::JitEntry: return Next::On;
        default: return Next::Unknown;
        }
    }
    bool CopyWords(State &state, std::uint32_t to, std::uint32_t from, std::uint32_t count) {
        if (count > 16u) return false;
        std::array<std::uint32_t, 16> words{};
        for (std::uint32_t index = 0u; index < count; ++index) {
            if (!Load(state, Work(D::Add, from, Constant(index * 4u)), 4u, &words[index])) return false;
        }
        for (std::uint32_t index = 0u; index < count; ++index) {
            // (places that overlap, which the machine copies in an order)
            const std::uint32_t at = Work(D::Add, to, Constant(index * 4u));
            for (std::uint32_t other = 0u; other < count; ++other) {
                if (at == Work(D::Add, from, Constant(other * 4u))) return false;
            }
            if (!Store(state, at, 4u, words[index])) return false;
        }
        return true;
    }
    Next Own1(State &state, std::uint32_t at, std::uint32_t how, std::uint32_t value, bool turned) {
        std::uint32_t x = 0u;
        if (!Read(state, at, &x)) return Next::Unknown;
        state.stack[at] = turned ? Work(how, Constant(value), x) : Work(how, x, Constant(value));
        return Next::On;
    }
    Next Two(State &state, std::uint32_t to, std::uint32_t first, std::uint32_t second, std::uint32_t how) {
        std::uint32_t x = 0u, y = 0u;
        if (!Read(state, first, &x) || !Read(state, second, &y)) return Next::Unknown;
        state.stack[to] = Work(how, x, y);
        return Next::On;
    }
    // (what might be an exception is left to the machine)
    Next Divided(State &state, std::uint32_t to, std::uint32_t first, std::uint32_t second, std::uint32_t how, std::uint32_t order) {
        std::uint32_t x = 0u, y = 0u;
        if (!Read(state, first, &x) || !Read(state, second, &y) || !IsConstant(y)) return Next::Unknown;
        const std::uint32_t by = nodes_[y].value;
        if (order == D::Real ? math::FloatOf(by) == 0.0f : by == 0u || (order == D::Whole && by == 0xffffffffu)) return Next::Unknown;
        state.stack[to] = Work(how, x, y, order == D::Real ? 0u : order);
        return Next::On;
    }
    Next WithValue(State &state, std::uint32_t to, std::uint32_t first, std::uint32_t value, std::uint32_t how) {
        std::uint32_t x = 0u;
        if (!Read(state, first, &x)) return Next::Unknown;
        state.stack[to] = Work(how, x, Constant(value));
        return Next::On;
    }

    // What the mod's functions answer that only look (ScriptHost::Answer).
    bool Ask(State &state, const ScriptOp &op) {
        using F = HostFunction;
        const F function = static_cast<F>(op.value);
        std::uint32_t first = 0u, second = Constant(0u);
        if (!Read(state, state.sp, &first)) return false;
        const bool hasSecond = Read(state, state.sp + 1u, &second);
        if (op.b != 0 && first == Constant(0u)) return false;
        const auto there = [&](std::uint32_t node) {
            bool goes = false;
            return Part(state, D::Unsigned, node, Constant(0u), D::More | D::Less, std::nullopt, &goes) && goes;
        };
        const auto object = [&](HostObject which, std::uint32_t index = 0u) {
            state.object = Constant(HostAddress(which, index));
        };
        if (op.b != 0 && !there(first)) return false;
        const auto argument = [&](std::uint32_t index, std::uint32_t *node) { return Read(state, state.sp + index, node); };
        // A small vector at the first address.
        const auto fill = [&](std::uint32_t count, auto &&value) {
            for (std::uint32_t index = 0u; index < count; ++index) {
                std::uint32_t node = 0u;
                if (!value(index, &node) || !Store(state, Work(D::Add, first, Constant(index * 4u)), 4u, node)) return false;
            }
            return true;
        };
        const auto nothing = [&](std::uint32_t, std::uint32_t *node) { *node = Constant(0u); return true; };
        const auto same = [&](std::uint32_t, std::uint32_t *node) { return argument(1u, node); };
        const auto each = [&](std::uint32_t index, std::uint32_t *node) { return argument(1u + index, node); };
        switch (function) {
        case F::ListIndex: {
            const ScriptType &element = image_.types[image_.types[op.second].element];
            std::uint32_t count = 0u, values = 0u;
            const auto behind = [&](std::uint32_t by) { return Work(D::Add, first, Constant(by)); };
            bool goes = false;
            if (!hasSecond || !Load(state, first, 4u, &count) ||
                !Part(state, D::Unsigned, second, count, D::Less, std::nullopt, &goes) || !goes ||
                !Load(state, behind(4u), 4u, &values)) {
                return false;
            }
            std::uint32_t at = Work(D::Add, values, Work(D::Times, second, Constant(element.bytes)));
            if (element.kind == ScriptTypeKind::Object && !Load(state, at, 4u, &at)) return false;
            state.value = at;
            break;
        }
        case F::MathAbsFloat: state.value = Work(D::And, first, Constant(0x7fffffffu)); break;
        case F::Vec3Create: if (!fill(3u, nothing)) return false; break;
        case F::Vec2Create: if (!fill(2u, nothing)) return false; break;
        case F::Vec3CreateOfFloat: if (!fill(3u, same)) return false; break;
        case F::Vec2CreateOfFloat: if (!fill(2u, same)) return false; break;
        case F::Vec3CreateOfFloatFloatFloat: if (!fill(3u, each)) return false; break;
        case F::Vec2CreateOfFloatFloat: if (!fill(2u, each)) return false; break;
        case F::ClipPlayerPlay:
            if (!hasSecond || !there(second)) return false;
            state.effects.push_back({Effect::Kind::Play, 0u, {first, second, 0u}});
            break;
        case F::PlayerScaleVehicle: {
            Effect effect{Effect::Kind::Scale, 0u, {}};
            for (std::uint32_t index = 0u; index < 3u; ++index) {
                if (!hasSecond || !Load(state, Work(D::Add, second, Constant(index * 4u)), 4u, &effect.of[index])) return false;
            }
            state.effects.push_back(effect);
            break;
        }
        case F::MathRandFloatFloat:
        case F::MathRandUintUint: {
            if (!hasSecond) return false;
            ScriptDigestOp draw;
            draw.what = What::Draw;
            draw.how = function == F::MathRandFloatFloat ? 1u : 0u;
            if (Full() || !Make(state, first) || !Make(state, second)) return false;
            UseX(draw, first);
            UseY(draw, second);
            const std::uint32_t node = Add({Node::Kind::Draw, draw.how, 0u, state.draws, first, second});
            ++state.draws;
            if (!Place(node, &draw.to)) return false;
            Put(draw);
            state.made.insert(node);
            state.value = node;
            break;
        }
        case F::RaceGetPlayingPlayer:
        case F::PhysicalContactGetPlayer: object(HostObject::Player); break;
        case F::PlayerGetVehicleCar: object(HostObject::Car); break;
        case F::VehicleCarGetHmsDyna: object(HostObject::Dyna); break;
        case F::VehicleCarGetCarTunings: object(HostObject::Tunings); break;
        case F::VehicleCarGetWheel:
            if (!hasSecond || !IsConstant(second)) return false;
            if (nodes_[second].value < D::Wheels) object(HostObject::Wheel, nodes_[second].value);
            else state.object = Constant(0u);
            break;
        case F::TuningsGetTuningCount: state.value = Constant(1u); break;
        case F::TuningsGetCurrentTuningIndex: state.value = Constant(0u); break;
        case F::VehicleCarGetWheelCount: state.value = Constant(D::Wheels); break;
        default: return false;
        }
        state.sp += static_cast<std::uint16_t>(op.a);
        Forget(state);
        return true;
    }

    bool End(State &state) {
        std::vector<std::pair<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t>> writes;
        for (const auto &write : state.writes) {
            const std::uint32_t node = Here(state, write.second);
            if (!Make(state, node)) return false;
            writes.emplace_back(write.first, node);
        }
        const std::uint32_t result = Here(state, state.value);
        if (!Make(state, result)) return false;
        std::vector<ScriptDigestOp> effects;
        for (const Effect &effect : state.effects) {
            std::array<std::uint32_t, 3> of{};
            for (std::size_t index = 0u; index < of.size(); ++index) {
                of[index] = Here(state, effect.of[index]);
                if (!Make(state, of[index])) return false;
            }
            ScriptDigestOp op;
            UseX(op, of[0]);
            switch (effect.kind) {
            case Effect::Kind::Store:
                op.what = What::Store;
                op.value = effect.address;
                break;
            case Effect::Kind::Play:
                op.what = What::Play;
                UseY(op, of[1]);
                break;
            case Effect::Kind::Scale:
                op.what = What::Scale;
                UseY(op, of[1]);
                if (IsConstant(of[2])) return false;
                op.to = places_.at(of[2]);
                break;
            }
            effects.push_back(op);
        }
        // (nobody stops among these: the card takes no more steps than that)
        if (At() - firstOp_ + effects.size() + writes.size() + 1u > D::MostSteps) return false;
        for (const ScriptDigestOp &op : effects) Put(op);
        for (const auto &write : writes) {
            ScriptDigestOp op;
            op.what = What::Write;
            op.how = static_cast<std::uint8_t>(write.first.second);
            op.byte = static_cast<std::uint16_t>(write.first.first & 3u);
            op.value = (write.first.first - MemoryBase) / 4u;
            UseX(op, write.second);
            Put(op);
        }
        ScriptDigestOp op;
        op.what = What::End;
        UseX(op, result);
        Put(op);
        return true;
    }

    struct Waiting {
        std::uint32_t op;  // that leads there
        State state;
    };
    ScriptImage &image_;
    std::uint32_t race_, firstOwn_, lastOwn_;
    std::vector<Node> nodes_;
    std::map<decltype(std::declval<Node>().Key()), std::uint32_t> byKey_;
    std::map<std::uint32_t, std::uint8_t> places_;
    std::map<std::vector<std::uint32_t>, std::uint32_t> met_;
    std::vector<Waiting> waiting_;
    std::size_t firstOp_ = 0u;
    std::uint32_t steps_ = 0u;
};

}  // namespace

void DigestScripts(ScriptImage &image, const std::vector<std::uint32_t> &events,
                   std::uint32_t race, std::uint32_t ownWords) {
    image.digest.clear();
    image.digestStarts.clear();
    if (image.functions.empty() || image.stackWords < 1024u ||
        std::getenv("FOREVERVALIDATOR_NO_SCRIPT_DIGEST") != nullptr) {
        return;
    }
    Builder builder(image, race, ownWords);
    for (const std::uint32_t function : events) builder.Digest(function);
}

}  // namespace forevervalidator::scripts
