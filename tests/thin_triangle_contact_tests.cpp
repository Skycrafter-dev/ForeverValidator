// Contacts of an ellipsoid that only just touches a triangle, thin ones too:
// the optimized query has to find those that Reference finds.
#include "engine/core/binary32_math.h"
#include "engine/physics/collision/gm_collision_buffer.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/gmsurf_collision.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_native_binary32_collision.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_mesh_triangle_sidecar.h"
#include "simulation/runtime/replay_deterministic_execution.h"

#include <cmath>
#include <cstddef>
#include <deque>
#include <iostream>
#include <random>
#include <vector>

namespace {

struct Contacts final : CGmCollisionBuffer {
    std::deque<GmCollision> all;

    GmCollision &GetCollision(unsigned long index) override {
        return all[index];
    }
    GmCollision &AddCollision(void) override {
        all.emplace_back();
        return all.back();
    }
    unsigned long GetCurrentCount(void) override {
        return static_cast<unsigned long>(all.size());
    }
};

struct Vector {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Vector operator+(const Vector &a, const Vector &b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
Vector operator-(const Vector &a, const Vector &b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
Vector operator*(const Vector &a, double scale) {
    return {a.x * scale, a.y * scale, a.z * scale};
}
double Dot(const Vector &a, const Vector &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
Vector Cross(const Vector &a, const Vector &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
Vector Unit(const Vector &a) { return a * (1.0 / std::sqrt(Dot(a, a))); }
GmVec3 Float(const Vector &a) {
    return {static_cast<float>(a.x), static_cast<float>(a.y),
            static_cast<float>(a.z)};
}
Vector Double(const GmVec3 &a) { return {a.x, a.y, a.z}; }

bool Same(const GmVec3 &a, const GmVec3 &b) {
    return Binary32::HaveSameEncoding(a.x, b.x) &&
           Binary32::HaveSameEncoding(a.y, b.y) &&
           Binary32::HaveSameEncoding(a.z, b.z);
}

bool Same(const Contacts &a, const Contacts &b) {
    if (a.all.size() != b.all.size()) return false;
    for (std::size_t index = 0u; index < a.all.size(); ++index) {
        if (!Same(a.all[index].separation, b.all[index].separation) ||
            !Same(a.all[index].impulseNormal, b.all[index].impulseNormal) ||
            !Same(a.all[index].contactPoint, b.all[index].contactPoint)) {
            return false;
        }
    }
    return true;
}

class Random {
public:
    double Between(double low, double high) {
        return low + (high - low) *
                (static_cast<double>(engine_() >> 11u) * 0x1.0p-53);
    }
    // As many small values as large ones.
    double Scale(double low, double high) {
        return std::exp(Between(std::log(low), std::log(high)));
    }
    Vector Direction() {
        for (;;) {
            const Vector value = {Between(-1.0, 1.0), Between(-1.0, 1.0),
                                  Between(-1.0, 1.0)};
            const double squared = Dot(value, value);
            if (squared > 1.0e-3 && squared <= 1.0) return Unit(value);
        }
    }

private:
    std::mt19937_64 engine_{20261227u};
};

}  // namespace

int main() {
    const tmnf::simulation::DeterministicExecutionScope deterministic;
    const Binary32::NativeSqrtScope nativeSqrt;
    Random random;
    unsigned touching = 0u;
    unsigned different = 0u;
    unsigned refused = 0u;
    for (unsigned meshIndex = 0u; meshIndex < 4000u; ++meshIndex) {
        const double range = meshIndex % 2u == 0u ? 32.0 : 1000.0;
        const Vector start = {random.Between(-range, range),
                              random.Between(-range, range),
                              random.Between(-range, range)};
        const Vector along = random.Direction();
        const Vector across = Unit(Cross(along, random.Direction()));
        const double length = random.Scale(0.05, 64.0);
        const double width = random.Scale(1.0e-4, 64.0);
        const std::vector<GmVec3> vertices = {
                Float(start), Float(start + along * length),
                Float(start + along * (random.Between(-0.2, 1.2) * length) +
                      across * width)};
        GmSurfMeshTriangle triangle;
        triangle.vertexIndex = {0u, 1u, 2u};
        GmSurfMesh mesh;
        OptimizedCpuStaticMeshTriangleSidecar prepared;
        if (!mesh.SetGeometry(vertices, {triangle}) ||
            !prepared.TryBuild(mesh)) {
            ++refused;
            continue;
        }
        const Vector first = Double(vertices[0]);
        const Vector toSecond = Double(vertices[1]) - first;
        const Vector toThird = Double(vertices[2]) - first;
        Vector normal = Cross(toSecond, toThird);
        if (!(Dot(normal, normal) > 0.0)) continue;
        normal = Unit(normal);
        GmIso4 meshPlace;
        meshPlace.SetIdentity();
        LocatedGmSurf locatedMesh;
        locatedMesh.surf = &mesh;
        locatedMesh.iso = &meshPlace;

        for (unsigned index = 0u; index < 64u; ++index) {
            const double size = random.Scale(0.2, 16.0);
            const Vector radii = {random.Between(0.2, 1.0) * size,
                                  random.Between(0.2, 1.0) * size,
                                  random.Between(0.2, 1.0) * size};
            const Vector x = random.Direction();
            const Vector y = Unit(Cross(x, random.Direction()));
            const Vector z = Cross(x, y);
            // The face, the first edge or the first corner is touched.
            double second = random.Between(0.0, 1.0);
            double third = random.Between(0.0, 1.0 - second);
            if (index % 3u != 0u) third = 0.0;
            if (index % 3u == 2u) second = 0.0;
            const Vector point = first + toSecond * second + toThird * third;
            const Vector away = index % 2u == 0u
                    ? normal
                    : Unit(normal * random.Between(0.0, 1.0) +
                           random.Direction() * random.Scale(1.0e-4, 1.0));
            const Vector local = {Dot(x, away) * radii.x,
                                  Dot(y, away) * radii.y,
                                  Dot(z, away) * radii.z};
            const double reach = std::sqrt(Dot(local, local));
            const double gap = random.Scale(1.0e-8, 0.1) *
                    (random.Between(0.0, 1.0) < 0.5 ? -1.0 : 1.0);
            const Vector center = point +
                    x * (radii.x * local.x / reach) +
                    y * (radii.y * local.y / reach) +
                    z * (radii.z * local.z / reach) + away * gap;

            GmSurfEllipsoid ellipsoid;
            ellipsoid.radii = Float(radii);
            GmIso4 place;
            place.rotation.basisX = Float(x);
            place.rotation.basisY = Float(y);
            place.rotation.basisZ = Float(z);
            place.translation = Float(center);
            LocatedGmSurf located;
            located.surf = &ellipsoid;
            located.iso = &place;
            Contacts expected;
            Contacts found;
            GmCollision_Ellipsoid_Mesh(located, locatedMesh, expected);
            GmCollision_Ellipsoid_Mesh_InlineMathOptimizedCpuNativeBinary32WithStaticCache(
                    located, locatedMesh, meshPlace, prepared, found);
            if (!expected.all.empty()) ++touching;
            if (!Same(expected, found)) ++different;
        }
    }
    std::cout << touching << " ellipsoids touch their triangle, " << different
              << " with other contacts than Reference\n";
    if (refused != 0u || touching < 50000u || different != 0u) {
        std::cerr << "FAILED (" << refused << " meshes refused)\n";
        return 1;
    }
    return 0;
}
