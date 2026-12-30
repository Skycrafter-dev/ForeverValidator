// The search core's map table (cuda/core/map_table.h, map_fill.h) against the exact collision: whatever a shape of the car touches is in the list of the cell
// that near_table.cuh's look-up asks, and neither the cell's two planes nor the pieces' boxes leave it out. The scenes are made here (no game files): roads,
// steps, loose triangles, needles and points, turned by quarters and in any way, near the world's origin and far from it. The poses put a shape at the edge of
// touching a triangle, half of them with the asked point at the border of a cell or a block. One car has eight ellipsoids, the other has spheres for wheels,
// seven shapes, and some that hang on another.
//
// Arguments: a seed, the number of thousands of poses for each scene and car, and how much shorter the table takes the shapes' reach, in meters, to see that
// the test finds what is lost then (0.01 loses a few).

#include "simulation/backends/cuda/cuda_code_on_processor.h"

#include "cuda_map_table_scenes.h"

namespace {

struct Counts { std::uint64_t poses = 0u, touched = 0u, unsure = 0u, before = 0u, left = 0u, lost = 0u, behind = 0u, boxed = 0u; };

// The exact collision of the present kernel (cuda_collision.cuh, TryLeaf).
bool Touches(const GmIso4 &world, const Shape &shape, bool sphere, const CudaSceneSurfacePlace &place, const CudaSceneMeshLeaf &leaf, GmVec3 normal) {
    const GmVec3 radii = {shape.radius[0], shape.radius[1], shape.radius[2]};
    if (!cd::BoundsIntersect(cd::TransformBox({{0.0f, 0.0f, 0.0f}, radii}, world), place.worldBounds)) return false;
    cd::SphereContact contact;
    if (sphere) {
        const cd::ShapeOnMesh placed = cd::PlaceShapeOnMesh<true>(place.worldToLocal, radii, {}, world);
        return cd::BoundsIntersect(placed.box, leaf.bounds) && cd::CollideLeaf<true>(placed, radii.y, leaf.vertices, normal, contact);
    }
    const cd::ShapeOnMesh placed = cd::PlaceShapeOnMesh<false>(place.worldToLocal, radii, cd::InverseRadii(radii), world);
    return cd::BoundsIntersect(placed.box, leaf.bounds) && cd::CollideLeaf<false>(placed, radii.y, leaf.vertices, normal, contact);
}

bool Check(V place, bool other, std::uint64_t poses, float shorter, Counts &counts) {
    std::vector<std::uint64_t> scene;
    const std::vector<std::uint64_t> configuration = Configuration(other);
    if (!PackedScene(place, scene)) { std::printf("no scene\n"); return false; }
    const Built near = MakeScene(scene.data());
    Car car;
    AnyShapes any;
    if (!near.good || !MakeCar(configuration.data(), car, &any)) { std::printf("no near scene (%s) or car\n", near.why); return false; }
    MapFillPlan plan;
    plan.Prepare(scene.data(), near, car, nullptr);
    if (!plan.good) { std::printf("no table\n"); return false; }
    plan.reach.wheel -= shorter;
    plan.reach.body -= shorter;
    Car asks = car;
    TableCar(asks);   // (as near_table.cuh has it)
    const auto *const base = reinterpret_cast<const std::byte *>(scene.data());
    const auto &header = *reinterpret_cast<const CudaPackedSceneHeader *>(base);
    const auto *const leaves = reinterpret_cast<const CudaSceneMeshLeaf *>(base + header.meshLeaves.offset);
    const auto *const places = reinterpret_cast<const CudaSceneSurfacePlace *>(base + header.surfacePlaces.offset);
    const auto *const normals = reinterpret_cast<const CudaSceneMeshLeafNormal *>(base + header.meshLeafNormals.offset);
    const TableMaker &maker = plan.maker;
    const MapTable &table = maker.table;
    const Hot &hot = asks.hot;
    std::vector<std::uint32_t> candidates, list;
    for (std::uint64_t pose = 0u; pose < poses; ++pose) {
        // A turned car, and one of its shapes beside a place of a triangle, often on a side or a corner.
        const bool level = OneIn(4u);
        const GmMat3 r = Turned(Uniform(-1, 1) * (level ? 0.05 : 1.0), Uniform(-1, 1), Uniform(-1, 1) * (level ? 0.05 : 1.0), Uniform(-1, 1));
        const auto turned = [&](double x, double y, double z) { return V{double(r.basisX.x) * x + double(r.basisY.x) * y + double(r.basisZ.x) * z, double(r.basisX.y) * x + double(r.basisY.y) * y + double(r.basisZ.y) * z,
                                                                         double(r.basisX.z) * x + double(r.basisY.z) * y + double(r.basisZ.z) * z}; };
        std::uint32_t h = gRandom() % 8u;
        while (!ShapeThere(car, h)) h = gRandom() % 8u;
        const bool wheel = h < 4u;
        const std::uint32_t s = car.hot.shape[h];
        const Shape &shape = car.shape[s];
        const auto &piece = maker.pieces[gRandom() % maker.pieces.size()];
        const int half = piece.two ? static_cast<int>(gRandom() & 1u) : 0;
        const V a = piece.corner[0], b = piece.corner[1 + half], c = piece.corner[2 + half];
        double u = Uniform(0, 1), v = Uniform(0, 1);
        if (u + v > 1.0) { u = 1.0 - u; v = 1.0 - v; }
        switch (gRandom() % 6u) { case 0u: u = 0.0; break; case 1u: v = 0.0; break; case 2u: v = 1.0 - u; break; case 3u: u = v = 0.0; break; default: break; }
        const V at = Plus(a, Plus(Times(Minus(b, a), u), Times(Minus(c, a), v)));
        V d = Around(1.0);
        if (OneIn(2u)) { d = TableMaker::Cross(Minus(b, a), Minus(c, a)); if (OneIn(2u)) d = Plus(d, Times(Around(1.0), 0.15 * TableMaker::Length(d))); }
        if (!(TableMaker::Length(d) > 1.0e-12)) continue;
        d = Times(d, 1.0 / TableMaker::Length(d));
        // (how far the ellipsoid reaches along d; nearly not touching, mostly)
        V reach = {0.0, 0.0, 0.0};
        double squares = 0.0;
        for (int e = 0; e < 3; ++e) { const V axis = turned(shape.axis[3 * e], shape.axis[3 * e + 1], shape.axis[3 * e + 2]); const double g = Dot(axis, d) * shape.radius[e]; squares += g * g; reach = Plus(reach, Times(axis, g * shape.radius[e])); }
        const V center = Plus(at, Times(reach, (OneIn(4u) ? Uniform(0, 1) : 1.0 - std::pow(10.0, Uniform(-7.0, -2.0))) / std::sqrt(squares)));
        const float height = wheel ? shape.center[1] + static_cast<float>(Uniform(-0.1, 0.1)) : shape.center[1];
        const float asked[3] = {wheel ? car.hot.x[h] : table.middle[0], wheel ? height : table.middle[1], wheel ? car.hot.z[h] : table.middle[2]};
        const std::uint32_t bits = wheel ? WheelBits : BodyBits, low = (1u << bits) - 1u;
        V body = Minus(center, turned(shape.center[0], height, shape.center[2]));
        if (OneIn(2u)) {   // the asked point onto a border, or a few of its last bits beside it: the shape slides along the plane
            const int axis = static_cast<int>(gRandom() % 3u);
            const double from = Axis(Plus(body, turned(asked[0], asked[1], asked[2])), axis), cell = OneIn(2u) ? BlockSize : BlockSize / (1u << bits), by = std::round(from / cell) * cell + (static_cast<double>(gRandom() % 9u) - 4.0) * 3.0e-5 - from;
            const V e = {axis == 0 ? 1.0 : 0.0, axis == 1 ? 1.0 : 0.0, axis == 2 ? 1.0 : 0.0}, slide = Minus(e, Times(d, Dot(e, d)));
            body = Plus(body, Dot(slide, e) > 0.05 ? Times(slide, by / Dot(slide, e)) : Times(e, by));
        }
        const GmVec3 t = Rounded(body);
        // near_table.cuh, LookUp: the block and the cell.
        std::uint32_t block[3], inside[3];
        for (int k = 0; k < 3; ++k) {
            const float place1 = (std::fma(asked[2], Axis(r.basisZ, k), std::fma(asked[1], Axis(r.basisY, k), std::fma(asked[0], Axis(r.basisX, k), Axis(t, k)))) - table.origin[k]) * (static_cast<float>(1u << bits) / BlockSize);
            const std::uint32_t cell = std::min(static_cast<std::uint32_t>(std::fmax(place1, 0.0f)), (table.size[k] << bits) - 1u);
            block[k] = cell >> bits;
            inside[k] = cell & low;
        }
        const std::uint32_t in = wheel ? CellOf(inside[0], inside[1], inside[2]) : inside[0] | inside[1] << BodyBits | inside[2] << 2u * BodyBits;
        const std::uint32_t number = block[0] + table.size[0] * (block[1] + table.size[1] * block[2]);
        if (plan.Rim(number)) continue;
        candidates.clear();
        plan.Candidates(number, candidates);
        std::int32_t xyz[3];
        plan.Place(number, xyz);
        if (candidates.size() > MostCandidates) continue;
        FillListOf(plan, candidates, xyz, !wheel, in, list);
        if (list.size() > (wheel ? MostWheelNames : MostBodyPieces)) continue;   // (such a cell sends its cars to the lists)
        ++counts.poses;
        std::uint32_t before = 0u, least = 0u, most = BoxHigh;
        FillFloor floor{};
        if (!wheel && !list.empty()) {
            floor = FillFloorOf(plan, list, xyz, in);
            const auto dot = [](const float (&p)[4], const GmVec3 &n) { return std::fma(p[2], n.z, std::fma(p[1], n.y, p[0] * n.x)); };
            const auto square = [](const float (&g)[4], float x, float y, float z) { return std::fma(y * z, g[3], std::fma(z * z, g[2], std::fma(y * y, g[1], x * x * g[0]))); };
            for (std::uint32_t f = 0u; f < 2u; ++f) {   // which of the cell's planes all of the body is before
                const FillVec &n = floor.normal[f];
                if (n.x == 0.0f && n.y == 0.0f && n.z == 0.0f) continue;
                double by = floor.offset[f];
                by += double(n.x) * (table.origin[0] + 4.0 * xyz[0]) + double(n.y) * (table.origin[1] + 4.0 * xyz[1]) + double(n.z) * (table.origin[2] + 4.0 * xyz[2]);
                const float p[4] = {n.x, n.y, n.z, static_cast<float>(by)}, nx = dot(p, r.basisX), ny = dot(p, r.basisY), nz = dot(p, r.basisZ), away = dot(p, t) - (p[3] + BodyRoom);
                bool all = true;
                for (std::uint32_t k = 0u; k < 4u; ++k) {
                    const float beyond = std::fma(nz, hot.z[4u + k], std::fma(ny, hot.y[4u + k], std::fma(nx, hot.x[4u + k], away)));
                    all = all && !std::signbit(beyond) && !std::signbit(std::fma(beyond, beyond, -square(hot.support[k], nx, ny, nz)));
                }
                if (all) before |= 1u << f;
            }
            for (int k = 0; k < 3; ++k) {   // RunTable: the box round the body
                const float x = Axis(r.basisX, k), y = Axis(r.basisY, k), z = Axis(r.basisZ, k), from = static_cast<float>(xyz[k]) * BlockSize + (table.origin[k] - BoxAside);
                float lowest = 1.0e9f, highest = -1.0e9f;
                for (std::uint32_t j = 0u; j < 4u; ++j) {
                    const float middle = std::fma(z, hot.z[4u + j], std::fma(y, hot.y[4u + j], x * hot.x[4u + j])), wide = std::sqrt(square(hot.support[j], x, y, z)) * 0.99999f;
                    lowest = std::fmin(lowest, middle - wide); highest = std::fmax(highest, middle + wide);
                }
                const auto step = [](float place2) { return static_cast<std::uint32_t>(std::fmin(std::fmax(place2, 0.0f), 511.0f)); };
                least |= step((Axis(t, k) - from + lowest - 0.005f) * StepsAMeter) << 10 * k;
                most |= step((Axis(t, k) - from + highest + 0.005f) * StepsAMeter + 1.0f) << 10 * k;
            }
            counts.before += before != 0u;
        }
        // The shape in the world by the exact collision's own steps, and all triangles near it.
        const GmIso4 carWorld = {r, t}, inCar = {{{shape.axis[0], shape.axis[1], shape.axis[2]}, {shape.axis[3], shape.axis[4], shape.axis[5]}, {shape.axis[6], shape.axis[7], shape.axis[8]}}, {shape.center[0], height, shape.center[2]}};
        GmIso4 world = cd::Compose(inCar, carWorld);
        if (std::uint32_t parents = any.parents[s]; parents != 0u) {
            GmIso4 on = carWorld;
            for (; parents != 0u; parents >>= 8u) on = cd::Compose(any.local[(parents & 255u) - 1u], on);
            world = cd::Compose(any.local[s], on);
        }
        for (std::uint32_t i = 0u; i < maker.pieces.size(); ++i) {
            const auto &its = maker.pieces[i];
            bool away = false;
            for (int k = 0; k < 3; ++k) away = away || Axis(its.low, k) - 4.0 > Axis(world.translation, k) || Axis(its.high, k) + 4.0 < Axis(world.translation, k);
            if (away) continue;
            for (int j = 0; j < (its.two ? 2 : 1); ++j) {
                if (!Touches(world, shape, (any.spheres >> s & 1u) != 0u, places[its.surface], leaves[its.cell[j]], normals[its.cell[j]].normal)) continue;
                ++counts.touched;
                counts.unsure += !its.known;
                if (!std::binary_search(list.begin(), list.end(), i)) { ++counts.lost; continue; }
                if (wheel) continue;
                const FillLocal local = FillLocalOf(plan.pieces[i], xyz);
                const PieceBox box = BoxOf(local, plan.reach.slack);
                counts.behind += (FillBehind(local, floor, plan.reach.slack) & before) != 0u;
                counts.boxed += (((box.high - least) & (most - box.low)) & BoxHigh) != BoxHigh;
            }
        }
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    const tmnf::simulation::DeterministicExecutionScope scope;
    gRandom.seed(argc > 1 ? static_cast<std::uint32_t>(std::strtoul(argv[1], nullptr, 10)) : 1u);
    const std::uint64_t poses = 1000u * (argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 40u);
    const float shorter = argc > 3 ? std::strtof(argv[3], nullptr) : 0.0f;
    bool good = true;
    for (const bool other : {false, true}) {
        Counts counts;
        for (const double far : {0.0, 700.0, 700.0, 8000.0}) good = Check({far, 0.1 * far, -0.7 * far}, other, poses, shorter, counts) && good;
        std::printf("%s: %llu poses, %llu touches (%llu of triangles whose plane is not known), before a plane %llu times; not in the list %llu, behind a plane %llu, outside of its box %llu\n", other ? "spheres and seven shapes" : "eight ellipsoids",
                    static_cast<unsigned long long>(counts.poses), static_cast<unsigned long long>(counts.touched), static_cast<unsigned long long>(counts.unsure), static_cast<unsigned long long>(counts.before),
                    static_cast<unsigned long long>(counts.lost), static_cast<unsigned long long>(counts.behind), static_cast<unsigned long long>(counts.boxed));
        good = good && counts.touched > poses && counts.before != 0u && counts.lost == 0u && counts.behind == 0u && counts.boxed == 0u;
    }
    std::printf("%s\n", good ? "ok" : "FAIL");
    return good ? 0 : 1;
}
