#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_CONTACT_ORDER_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_CONTACT_ORDER_H

// The order in which the contacts of a step are answered.

#include <array>
#include <cstddef>
#include <limits>
#include <utility>

#include "engine/core/gm_inline.h"
#include "engine/physics/collision/hms_collision.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define FV_CONTACT_ORDER_NOINLINE __declspec(noinline) inline
#elif defined(__GNUC__) || defined(__clang__)
#define FV_CONTACT_ORDER_NOINLINE __attribute__((noinline)) inline
#else
#define FV_CONTACT_ORDER_NOINLINE inline
#endif

namespace forevervalidator::simulation {

// What SHmsPhysicalCollision::CompareForCollisionResponseSort answers.
GM_INLINE int CompareCollisions(const SHmsPhysicalCollision &left,
                                const SHmsPhysicalCollision &right) {
    const auto differs = [](float a, float b, int &result) {
        if (a == b) {
            return false;
        }
        result = b < a ? -1 : 1;
        return true;
    };
    int result = 1;
    if (differs(left.contactPoint.x, right.contactPoint.x, result) ||
        differs(left.contactPoint.y, right.contactPoint.y, result) ||
        differs(left.contactPoint.z, right.contactPoint.z, result) ||
        differs(left.impulseNormal.x, right.impulseNormal.x, result) ||
        differs(left.impulseNormal.y, right.impulseNormal.y, result) ||
        differs(left.impulseNormal.z, right.impulseNormal.z, result) ||
        differs(left.separation.x, right.separation.x, result) ||
        differs(left.separation.y, right.separation.y, result) ||
        differs(left.separation.z, right.separation.z, result)) {
        return result;
    }
    return !left.sphereMergePrimary && right.sphereMergePrimary ? -1 : 1;
}

constexpr std::size_t MaximumShortSort = 8u;

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
// The order of four numbers from the largest to the smallest, by which of six
// pairs have the smaller one first: 0 < 1, 1 < 2, 2 < 3, 3 < 0, 0 < 2, 1 < 3.
struct FallingOrders {
    std::array<std::array<unsigned char, 4u>, 64u> places{};

    constexpr FallingOrders(void) {
        for (u32 pairs = 0u; pairs < 64u; pairs++) {
            for (u32 own = 0u; own < 4u; own++) {
                u32 place = 0u;
                for (u32 other = 0u; other < 4u; other++) {
                    if (other == own) {
                        continue;
                    }
                    u32 first = own;
                    u32 bit = own;
                    if (other == (own + 1u) % 4u) {
                        bit = own;
                    } else if (own == (other + 1u) % 4u) {
                        first = other;
                        bit = other;
                    } else {
                        first = own < other ? own : other;
                        bit = 4u + first;
                    }
                    const bool firstIsSmaller = ((pairs >> bit) & 1u) != 0u;
                    place += (first == own) == firstIsSmaller ? 1u : 0u;
                }
                // Not all of the 64 can be.
                places[pairs][place] = static_cast<unsigned char>(own);
            }
        }
    }
};
constexpr FallingOrders FallingOrderTable;

// The pairs that count, for one to four numbers.
constexpr std::array<u32, 5u> PairsOfCount = {0u, 0u, 1u, 19u, 63u};

// The places of up to four collisions with different first coordinates, own, in
// the order of the response. Null when some are the same. Where there are fewer
// the others are minus infinity.
GM_INLINE const unsigned char *QuickSortOrderOf(__m128 own, u32 count) {
    const __m128 next = _mm_shuffle_ps(own, own, _MM_SHUFFLE(0, 3, 2, 1));
    const __m128 opposite = _mm_shuffle_ps(own, own, _MM_SHUFFLE(1, 0, 3, 2));
    const u32 smaller = static_cast<u32>(
            _mm_movemask_ps(_mm_cmplt_ps(own, next)) |
            (_mm_movemask_ps(_mm_cmplt_ps(own, opposite)) & 3) << 4);
    const u32 larger = static_cast<u32>(
            _mm_movemask_ps(_mm_cmplt_ps(next, own)) |
            (_mm_movemask_ps(_mm_cmplt_ps(opposite, own)) & 3) << 4);
    return (~(smaller | larger) & PairsOfCount[count]) != 0u
            ? nullptr
            : FallingOrderTable.places[smaller].data();
}

// The same where firstOf(index) refers to the first coordinate.
template <typename FirstOf>
GM_INLINE const unsigned char *QuickSortOrder(
        const FirstOf &firstOf, u32 count) {
    const __m128 none = _mm_set_ss(-std::numeric_limits<float>::infinity());
    const auto lane = [&](u32 index) {
        return index < count ? _mm_load_ss(&firstOf(index))
                             : none;
    };
    return QuickSortOrderOf(
            _mm_movelh_ps(_mm_unpacklo_ps(lane(0u), lane(1u)),
                          _mm_unpacklo_ps(lane(2u), lane(3u))),
            count);
}
#endif

using ShortOrder = std::array<unsigned char, MaximumShortSort>;

// The same for as many collisions as there is room for.
template <typename FirstOf, std::size_t Room>
FV_CONTACT_ORDER_NOINLINE const unsigned char *ShortOrderOfDifferent(
        const FirstOf &firstOf, u32 count,
        std::array<unsigned char, Room> &order) {
    static_assert(Room < 32u);
    u32 places = 0u;
    for (u32 index = 0u; index < count; index++) {
        const float own = firstOf(index);
        u32 place = 0u;
        for (u32 other = 0u; other < count; other++) {
            place += own < firstOf(other) ? 1u : 0u;
        }
        order[place] = static_cast<unsigned char>(index);
        places |= 1u << place;
    }
    return places == (1u << count) - 1u ? order.data() : nullptr;
}

// The same for up to MaximumShortSort collisions, whatever they are. Nearly
// always the first coordinates all differ and tell the order. Without a branch,
// as no two orders follow from each other.
FV_CONTACT_ORDER_NOINLINE const unsigned char *AnyShortSortOrder(
        const SHmsPhysicalCollision *first, u32 count, ShortOrder &order) {
    u32 places = 0u;
    for (u32 index = 0u; index < count; index++) {
        const float own = first[index].contactPoint.x;
        u32 place = 0u;
        for (u32 other = 0u; other < count; other++) {
            place += own < first[other].contactPoint.x ? 1u : 0u;
        }
        order[place] = static_cast<unsigned char>(index);
        places |= 1u << place;
    }
    if (places == (1u << count) - 1u) {
        return order.data();
    }
    for (u32 index = 0u; index < count; index++) {
        order[index] = static_cast<unsigned char>(index);
    }
    for (u32 high = count; high-- > 1u;) {
        u32 selected = 0u;
        for (u32 cursor = 1u; cursor <= high; cursor++) {
            if (CompareCollisions(first[order[cursor]],
                                  first[order[selected]]) > 0) {
                selected = cursor;
            }
        }
        std::swap(order[selected], order[high]);
    }
    return order.data();
}

// SortForCollisionResponse's order of one to MaximumShortSort collisions, as
// their places.
GM_INLINE const unsigned char *ShortSortOrder(
        const SHmsPhysicalCollision *first, u32 count, ShortOrder &order) {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    if (count <= 4u) {
        const unsigned char *const quick = QuickSortOrder(
                [first](u32 index) -> const float & {
                    return first[index].contactPoint.x;
                },
                count);
        if (quick != nullptr) {
            return quick;
        }
    }
#endif
    return AnyShortSortOrder(first, count, order);
}

}  // namespace forevervalidator::simulation

#undef FV_CONTACT_ORDER_NOINLINE

#endif
