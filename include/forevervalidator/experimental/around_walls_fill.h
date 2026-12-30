#ifndef FOREVERVALIDATOR_EXPERIMENTAL_AROUND_WALLS_FILL_H
#define FOREVERVALIDATOR_EXPERIMENTAL_AROUND_WALLS_FILL_H

// Which corners of a table (around_walls_table.h) the host fills when a GPU
// batch has marked some as missed.

#include <forevervalidator/experimental/around_walls_table.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace forevervalidator::experimental::around_walls {

// The missed ones, first, and unfilled ones near them: up to `more`, the
// nearest first, to three corners to the side and one up and down (6 m and
// 2 m at the usual distance). A batch that misses
// a corner runs again, so the ones that the next attempts come to are worth
// filling now. A corner's content does not depend on when it is filled.
inline std::vector<std::uint64_t> MissedAndNear(const unsigned char *bytes, std::vector<std::uint64_t> missed,
                                                std::size_t more = 8192u) {
    const detail::Table table(bytes);
    const Header &header = *table.header;
    const Corner *corners = table.Array<Corner>(header.corners);
    std::vector<bool> taken(header.cornerCount);
    for (const std::uint64_t corner : missed) taken[corner] = true;
    const std::size_t asked = missed.size(), most = asked + more;
    const auto add = [&](std::uint64_t corner) {
        if (missed.size() < most && !taken[corner] && corners[corner].direct == kCornerUnfilled) {
            taken[corner] = true;
            missed.push_back(corner);
        }
    };
    for (int ring = 1; ring <= 3; ++ring) {
        for (std::size_t i = 0u; i < asked && missed.size() < most; ++i) {
            const detail::V at = table.CornerPoint(missed[i]);
            for (int x = -ring; x <= ring; ++x) {
                for (int z = -ring; z <= ring; ++z) {
                    if (ring > 1 && x > -ring && x < ring && z > -ring && z < ring) continue;   // (done before)
                    for (int y = -1; y <= 1; ++y) {
                        const detail::V beside{at.x + x * header.cell, at.y + y * header.cell, at.z + z * header.cell};
                        std::uint64_t around[8], floors[kFloorPoints];
                        table.CornersAround(beside, around);
                        add(around[0]);
                        const int count = table.FloorPointsAround(beside, floors);
                        for (int f = 0; f < count; ++f) add(floors[f]);
                    }
                }
            }
        }
    }
    return missed;
}

}  // namespace forevervalidator::experimental::around_walls

#endif
