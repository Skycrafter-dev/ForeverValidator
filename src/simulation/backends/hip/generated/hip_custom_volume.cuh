// Generated from src/simulation/backends/cuda/cuda_custom_volume.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#pragma once

#include "simulation/backends/hip/generated/hip_search_executor.h"

#include <cmath>

#if defined(__HIPCC__)
#define FV_VOLUME_HD __host__ __device__
#else
#define FV_VOLUME_HD
#endif

namespace forevervalidator::simulation::hip::custom_volume {

struct Point {
    double x, y, normal;
};

FV_VOLUME_HD inline Point Project(const HipSearchEvaluatorConfiguration &volume,
                                 double x, double y, double z) {
    x -= volume.values[0];
    y -= volume.values[1];
    z -= volume.values[2];
    if ((volume.optionFlags & HipSearchTurnedVolume) != 0u) {
        const double *axes = volume.values + HipSearchTurnedVolumeAxes;
        const double turnedX = (x * axes[0] + y * axes[1]) + z * axes[2];
        const double turnedY = (x * axes[3] + y * axes[4]) + z * axes[5];
        z = (x * axes[6] + y * axes[7]) + z * axes[8];
        x = turnedX;
        y = turnedY;
    }
    // The plane is the low bits; HipSearchEntrySpeed and
    // HipSearchTurnedVolume sit above them.
    const std::uint32_t plane = volume.optionFlags & 0xffu;
    if (plane == 0u) return {x, y, z};
    if (plane == 1u) return {x, z, y};
    return {y, z, x};
}

FV_VOLUME_HD inline bool Contains(const HipSearchEvaluatorConfiguration &volume,
                                  const Point &point) {
    if (point.normal < 0.0 || point.normal > volume.values[3]) return false;
    bool inside = false;
    for (std::uint32_t i = 0u, previous = volume.customVolumeVertexCount - 1u;
         i < volume.customVolumeVertexCount; previous = i++) {
        const auto &a = volume.customVolumeVertices[previous];
        const auto &b = volume.customVolumeVertices[i];
        const double cross = (point.x - a[0]) * (b[1] - a[1]) -
                (point.y - a[1]) * (b[0] - a[0]);
        if (fabs(cross) <= 1e-9 &&
            point.x >= fmin(a[0], b[0]) - 1e-9 &&
            point.x <= fmax(a[0], b[0]) + 1e-9 &&
            point.y >= fmin(a[1], b[1]) - 1e-9 &&
            point.y <= fmax(a[1], b[1]) + 1e-9) return true;
        if ((a[1] > point.y) != (b[1] > point.y)) {
            const double crossing = (b[0] - a[0]) * (point.y - a[1]) /
                    (b[1] - a[1]) + a[0];
            if (point.x < crossing) inside = !inside;
        }
    }
    return inside;
}

// Where on the way from a to b the volume's faces are met, in order: the first place more than 1e-9 behind "after", 2 behind the last
// one. (Found anew each time: a list of them all would lie on the stack of every search kernel, 2 KB for a volume that most searches lack.)
FV_VOLUME_HD inline double NextBoundary(const HipSearchEvaluatorConfiguration &volume,
                                        const Point &a, const Point &b, double after) {
    double next = 2.0;
    const auto take = [&](double value) {
        if (value < -1e-9 || value > 1.0 + 1e-9) return;
        value = fmin(1.0, fmax(0.0, value));
        if (value - after > 1e-9 && value < next) next = value;
    };
    take(1.0);
    const double normalDelta = b.normal - a.normal;
    if (fabs(normalDelta) > 1e-12) {
        take(-a.normal / normalDelta);
        take((volume.values[3] - a.normal) / normalDelta);
    }
    const double pathX = b.x - a.x, pathY = b.y - a.y;
    for (std::uint32_t i = 0u; i < volume.customVolumeVertexCount; ++i) {
        const auto &start = volume.customVolumeVertices[i];
        const auto &end = volume.customVolumeVertices[(i + 1u) % volume.customVolumeVertexCount];
        const double edgeX = end[0] - start[0], edgeY = end[1] - start[1];
        const double denominator = pathX * edgeY - pathY * edgeX;
        if (fabs(denominator) <= 1e-12) continue;
        const double offsetX = start[0] - a.x, offsetY = start[1] - a.y;
        const double edgeFraction = (offsetX * pathY - offsetY * pathX) / denominator;
        if (edgeFraction >= -1e-9 && edgeFraction <= 1.0 + 1e-9) take((offsetX * edgeY - offsetY * edgeX) / denominator);
    }
    return next;
}

// Match the CPU prism evaluator's sorted boundary candidates and midpoint
// probes, including concave polygons, tangencies and tolerance deduplication.
FV_VOLUME_HD inline bool SegmentEntry(
        const HipSearchEvaluatorConfiguration &volume,
        double fromX, double fromY, double fromZ,
        double toX, double toY, double toZ, double *fraction) {
    const Point a = Project(volume, fromX, fromY, fromZ);
    const Point b = Project(volume, toX, toY, toZ);
    // Interpolate world coordinates before projection, just like the CPU.
    const auto inside = [&](double at) {
        return Contains(volume, Project(volume,
                    fromX + (toX - fromX) * at,
                    fromY + (toY - fromY) * at,
                    fromZ + (toZ - fromZ) * at));
    };
    for (double candidate = 0.0;;) {
        if (inside(candidate)) {
            *fraction = candidate;
            return true;
        }
        const double next = NextBoundary(volume, a, b, candidate);
        if (next > 1.0) return false;
        if (inside((candidate + next) * 0.5)) {
            *fraction = candidate;
            return true;
        }
        candidate = next;
    }
}

}  // namespace forevervalidator::simulation::hip::custom_volume

#undef FV_VOLUME_HD
