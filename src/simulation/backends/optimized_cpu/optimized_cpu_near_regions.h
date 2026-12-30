#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_REGIONS_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_NEAR_REGIONS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"

// The triangles of a region of the scene, and the largest
// OptimizedCpuNearLanes::boxReach that they are for.
struct OptimizedCpuNearRegion {
    OptimizedCpuNearTriangleSet triangles;
    float boxReach = 0.0f;

    bool IsFor(const OptimizedCpuNearLanes &lanes) const noexcept {
        return triangles.Covers(lanes.minimumOfAll, lanes.maximumOfAll) &&
               lanes.boxReach <= boxReach;
    }
};

// Regions of the scene. The first ones are there from the start and the owner's
// to use. The others are dense: they have so many triangles that collecting them takes longer than the
// car's whole way through. The attempts of a search all come by at about the
// same places, so these are kept for the next ones, up to a size of a few
// megabytes: then the one that was not used for the longest gives way, about.
// None of them ever moves in memory.
class OptimizedCpuNearRegions {
public:
    // A region with this many triangles is dense, and the next one will be.
    static constexpr std::size_t LeastTriangles = 512u;
    // Dense regions begin and end at multiples of this, so that another car
    // that comes by a little to the side finds itself within.
    static constexpr float Grid = 0.5f;
    static constexpr std::size_t None = ~std::size_t{0u};

    explicit OptimizedCpuNearRegions(std::size_t firstOnes)
        : firstOnes_(firstOnes) {
        regions_.reserve(firstOnes + Most);
        regions_.resize(firstOnes);
        ends_[0u].fill(std::numeric_limits<float>::infinity());
    }
    // A copy would have no room to grow without moving.
    OptimizedCpuNearRegions(const OptimizedCpuNearRegions &) = delete;
    OptimizedCpuNearRegions &operator=(const OptimizedCpuNearRegions &) = delete;
    // Both have their first ones afterwards.
    OptimizedCpuNearRegions(OptimizedCpuNearRegions &&other)
        : OptimizedCpuNearRegions(other.firstOnes_) {
        *this = std::move(other);
    }
    OptimizedCpuNearRegions &operator=(OptimizedCpuNearRegions &&other) noexcept {
        std::swap(firstOnes_, other.firstOnes_);
        std::swap(regions_, other.regions_);
        std::swap(ends_, other.ends_);
        std::swap(counts_, other.counts_);
        std::swap(wasUsed_, other.wasUsed_);
        std::swap(triangleCount_, other.triangleCount_);
        std::swap(next_, other.next_);
        return *this;
    }

    bool IsDense(std::size_t index) const noexcept {
        return index >= firstOnes_;
    }
    OptimizedCpuNearRegion &operator[](std::size_t index) noexcept {
        return regions_[index];
    }
    // A dense one that is for the lanes.
    std::size_t FindDense(const OptimizedCpuNearLanes &lanes) noexcept {
        const std::size_t size = regions_.size() - firstOnes_;
        const float own[6u] = {
            lanes.minimumOfAll.x,  lanes.minimumOfAll.y,  lanes.minimumOfAll.z,
            -lanes.maximumOfAll.x, -lanes.maximumOfAll.y, -lanes.maximumOfAll.z};
        for (std::size_t first = 0u; first < size; first += Together) {
            std::int32_t apart[Together] = {};
            for (std::size_t end = 0u; end < 6u; ++end) {
                const float *const row = ends_[end].data() + first;
                for (std::size_t lane = 0u; lane < Together; ++lane) {
                    apart[lane] |= row[lane] <= own[end] ? 0 : 1;
                }
            }
            for (std::size_t lane = 0u; lane < Together; ++lane) {
                if (apart[lane] == 0 && first + lane < size &&
                    regions_[firstOnes_ + first + lane].IsFor(lanes)) {
                    wasUsed_[first + lane] = 1u;
                    return firstOnes_ + first + lane;
                }
            }
        }
        return None;
    }
    // The dense one to collect next.
    std::size_t TakeDense(void) {
        const std::size_t size = regions_.size() - firstOnes_;
        std::size_t index = size;
        if (index == Most || (triangleCount_ >= MostTriangles && index > 1u)) {
            do {
                next_ = (next_ + 1u) % size;
            } while (wasUsed_[next_] != 0u && (wasUsed_[next_] = 0u, true));
            index = next_;
            triangleCount_ -= counts_[index];
        } else {
            regions_.emplace_back();
        }
        counts_[index] = 0u;
        wasUsed_[index] = 0u;
        // Until it is there it is for nothing.
        ends_[0u][index] = std::numeric_limits<float>::infinity();
        return firstOnes_ + index;
    }
    // The dense one has its triangles now.
    void KeepDense(std::size_t place) noexcept {
        const std::size_t index = place - firstOnes_;
        const OptimizedCpuNearTriangleSet &set = regions_[place].triangles;
        counts_[index] = set.Size();
        triangleCount_ += counts_[index];
        const GmVec3 &minimum = set.Minimum();
        const GmVec3 &maximum = set.Maximum();
        const float ends[6u] = {minimum.x,  minimum.y,  minimum.z,
                                -maximum.x, -maximum.y, -maximum.z};
        for (std::size_t end = 0u; end < 6u; ++end) {
            ends_[end][index] = ends[end];
        }
    }
    void Clear(void) noexcept {
        // They stay, as others know them by their place and revision.
        for (OptimizedCpuNearRegion &region : regions_) {
            region.triangles.Clear();
        }
        ends_[0u].fill(std::numeric_limits<float>::infinity());
        counts_.fill(0u);
        wasUsed_.fill(0u);
        triangleCount_ = 0u;
    }

private:
    static constexpr std::size_t Most = 256u;
    static constexpr std::size_t MostTriangles = std::size_t{1u} << 17u;
    static constexpr std::size_t Together = 16u;

    std::size_t firstOnes_;
    std::vector<OptimizedCpuNearRegion> regions_;
    // Of the dense ones, as all that follows.
    // The lower ends by axis, and the upper ones' negatives.
    std::array<std::array<float, Most>, 6u> ends_{};
    std::array<std::size_t, Most> counts_{};
    std::array<unsigned char, Most> wasUsed_{};
    std::size_t triangleCount_ = 0u;
    std::size_t next_ = 0u;
};

#endif
