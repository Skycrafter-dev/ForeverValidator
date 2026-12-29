// The shapes of a car that is not Stadium's go into their packet as one lane
// after the other does, bit for bit, and a shape's box is never taken for much
// smaller than it is.
//
//   (no arguments)       a million packets
//   FIRST_SEED PACKETS   that many from there

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>

#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_shape_places.h"

namespace {

class Random {
public:
    explicit Random(std::uint64_t seed) : state_(seed * 0x2545f4914f6cdd1dull) {}
    std::uint32_t Next() {
        std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
        return static_cast<std::uint32_t>((z ^ (z >> 31u)) >> 32u);
    }
    std::uint32_t Below(std::uint32_t count) {
        return static_cast<std::uint32_t>((std::uint64_t{Next()} * count) >> 32u);
    }
    float Between(float low, float high) {
        return low + (high - low) *
                (static_cast<float>(Next() >> 8u) / 16777216.0f);
    }

private:
    std::uint64_t state_;
};

// Now and then something that is no ordinary number.
float Value(Random &random, float size) {
    if (random.Below(300u) != 0u) {
        return random.Below(8u) == 0u ? 0.0f : random.Between(-size, size);
    }
    switch (random.Below(4u)) {
    case 0u: return -0.0f;
    case 1u: return std::numeric_limits<float>::infinity();
    case 2u: return std::numeric_limits<float>::denorm_min() *
                     static_cast<float>(random.Below(9u));
    default: return random.Between(-3.0e38f, 3.0e38f);
    }
}

bool Same(float a, float b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

using Packet = OptimizedCpuPreparedEllipsoidMeshPacket;

bool SamePacket(const Packet &packet,
                const GmIso4 *const (&places)[8u],
                const GmVec3 (&radii)[8u]) {
    bool same = true;
    Packet expected;
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        expected.SetRadii(lane, radii[lane]);
        for (const auto values : {&Packet::radiiX, &Packet::radiiY,
                                  &Packet::radiiZ, &Packet::inverseRadiiX,
                                  &Packet::inverseRadiiY,
                                  &Packet::inverseRadiiZ,
                                  &Packet::largestInverse,
                                  &Packet::turnRoom}) {
            same = same && Same((packet.*values).values[lane],
                                (expected.*values).values[lane]);
        }
        const auto is = [&](const OptimizedCpuPacketFloatLanes &lanes,
                            float value) {
            same = same && Same(lanes.values[lane], value);
        };
        const GmMat3 &turn = places[lane]->rotation;
        const GmVec3 &middle = places[lane]->translation;
        is(packet.worldXx, turn.basisX.x);
        is(packet.worldXy, turn.basisY.x);
        is(packet.worldXz, turn.basisZ.x);
        is(packet.worldYx, turn.basisX.y);
        is(packet.worldYy, turn.basisY.y);
        is(packet.worldYz, turn.basisZ.y);
        is(packet.worldZx, turn.basisX.z);
        is(packet.worldZy, turn.basisY.z);
        is(packet.worldZz, turn.basisZ.z);
        is(packet.worldTx, middle.x);
        is(packet.worldTy, middle.y);
        is(packet.worldTz, middle.z);
    }
    return same;
}

bool IsReachRight(Random &random) {
    const auto place = [&](void) {
        return GmVec3{random.Between(-3.0f, 3.0f), random.Between(-3.0f, 3.0f),
                      random.Between(-3.0f, 3.0f)};
    };
    GmBoxAligned box;
    box.center = place();
    box.halfExtents = {random.Between(0.0f, 3.0f), random.Between(0.0f, 3.0f),
                       random.Between(0.0f, 3.0f)};
    const GmVec3 from = place();
    const auto along = [&](float GmVec3::*axis) {
        return std::fabs(static_cast<double>(box.center.*axis) - from.*axis) +
               static_cast<double>(box.halfExtents.*axis);
    };
    const double x = along(&GmVec3::x);
    const double y = along(&GmVec3::y);
    const double z = along(&GmVec3::z);
    const double squared = (x * x + y * y) + z * z;
    // The search takes one part in a hundred more.
    return std::fabs(OptimizedCpuSquaredBoxReach(box, from) - squared) <=
           1.0e-5 * squared;
}

}  // namespace

int main(int argc, char **argv) {
    const std::uint64_t seed =
            argc == 3 ? std::strtoull(argv[1], nullptr, 10) : 1u;
    const std::uint64_t count =
            argc == 3 ? std::strtoull(argv[2], nullptr, 10) : 1000000u;
    Random random(seed);
    std::uint64_t different = 0u;
    for (std::uint64_t number = 0u; number < count; ++number) {
        GmIso4 all[8u];
        const GmIso4 *places[8u];
        GmVec3 radii[8u];
        Packet packet;
        for (std::size_t lane = 0u; lane < 8u; ++lane) {
            float values[12u];
            for (std::size_t index = 0u; index < 12u; ++index) {
                values[index] = Value(random, index < 9u ? 1.0f : 1000.0f);
            }
            std::memcpy(&all[lane], values, sizeof(values));
            places[lane] = &all[random.Below(static_cast<u32>(lane) + 1u)];
            const auto radius = [&](void) {
                return random.Between(0.01f, 8.0f);
            };
            radii[lane] = {radius(), radius(), radius()};
            packet.radiiX.values[lane] = radii[lane].x;
            packet.radiiY.values[lane] = radii[lane].y;
            packet.radiiZ.values[lane] = radii[lane].z;
        }
        FillOptimizedCpuShapePacket(places, &packet);
        if ((!SamePacket(packet, places, radii) || !IsReachRight(random)) &&
            ++different <= 10u) {
            std::cerr << "seed " << seed << " packet " << number
                      << ": different\n";
        }
    }
    std::cout << count << " packets of shapes, " << different
              << " different\n";
    return different == 0u ? 0 : 1;
}
