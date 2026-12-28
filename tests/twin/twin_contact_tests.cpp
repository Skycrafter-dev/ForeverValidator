// Twin contact code against the game's (no assets needed):
//   sort     RespSortOrder gives the order of CHmsCollisionBuffer::SortForCollisionResponse, full ties included (a wheel on
//            two coplanar surfaces: the last contact names the wheel's material and block);
//   payload  the noise narrow phase's way back to world (noise::WorldPayload) gives the bits of FV's composed maps;
//   spheres  a round shape and a triangle, anywhere around it, touch where GmCollision_Sphere_Mesh says, with its bits (two
//            triangles that share an edge touch at one point: the last digit of the normal decides which contact comes
//            first); one of more than a metre takes corners beyond its surface, of the triangles whose box meets its own;
//   hanging  a body shape that hangs on another one is in the world where the game's two steps put it, to the bit;
//   levers   a contact's impulse turns the car with the game's lever (world positions rounded at map coordinates);
//   turning  a body that a map gave another tuning during the race turns as fast as the first one allows, and an impulse on it
//            is held to the new one's limit.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "car_tuning.h"
#include "cc_lanes.h"
#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/gmsurf_collision.h"
#include "forces.h"
#include "impulse.h"
#include "response.h"
#include "simulation/backends/cuda/cuda_static_configuration.h"
#include "tw_collide.h"
#include "tw_exact_fast.h"
#include "tw_moving_collide.h"

namespace {

int failures = 0;

void Check(bool ok, const char *what, int at) {
    if (ok) return;
    if (++failures <= 20) std::fprintf(stderr, "FAILED: %s (case %d)\n", what, at);
}

void TestSort() {
    std::mt19937 random(20261226u);
    const auto pick = [&](unsigned n) { return static_cast<int>(random() % n); };
    int tied = 0;
    for (int round = 0; round < 60000; ++round) {
        const int n = 1 + pick(round % 4 == 0 ? tw::model::kRespMaxContacts : 9);
        const int keys = 1 + pick(6);   // few distinct points: many ties
        std::vector<tw::model::RespContact> contacts(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            tw::model::RespContact &c = contacts[static_cast<std::size_t>(i)];
            std::memset(&c, 0, sizeof c);
            c.P[0] = 512.0f + static_cast<float>(pick(static_cast<unsigned>(keys)));
            c.P[1] = pick(4) == 0 ? 41.0f : 40.0f;
            c.P[2] = pick(4) == 0 ? 17.0f : 16.0f;
            c.N[1] = 1.0f;
            c.Sep[1] = pick(5) == 0 ? -0.02f : -0.01f;
            c.flags = pick(3) == 0 ? 0u : static_cast<std::uint8_t>(tw::model::kRespPrimary);
            c.shape = static_cast<std::uint8_t>(4 * i / n + 4);
            if (round % 2 == 0 && pick(6) == 0) c.flags = static_cast<std::uint8_t>(c.flags | tw::model::kRespTrigger);
            if (round % 2 == 0 && pick(6) == 0) c.flags = static_cast<std::uint8_t>(c.flags | tw::model::kRespMoving);
        }
        // the game's list: the shapes by the first pass (triggers, not collision static, static) that touched them
        std::vector<int> list(static_cast<std::size_t>(n)), pass(8, 2);
        for (int i = 0; i < n; ++i) {
            const tw::model::RespContact &c = contacts[static_cast<std::size_t>(i)];
            list[static_cast<std::size_t>(i)] = i;
            pass[c.shape] = std::min(pass[c.shape], (c.flags & tw::model::kRespTrigger) ? 0 : (c.flags & tw::model::kRespMoving) ? 1 : 2);
        }
        std::stable_sort(list.begin(), list.end(), [&](int a, int b) {
            return pass[contacts[static_cast<std::size_t>(a)].shape] < pass[contacts[static_cast<std::size_t>(b)].shape];
        });
        CHmsCollisionBuffer buffer;
        for (const int i : list) {
            const tw::model::RespContact &c = contacts[static_cast<std::size_t>(i)];
            SHmsPhysicalCollision collision{};
            collision.contactPoint = {c.P[0], c.P[1], c.P[2]};
            collision.impulseNormal = {c.N[0], c.N[1], c.N[2]};
            collision.separation = {c.Sep[0], c.Sep[1], c.Sep[2]};
            collision.sphereMergePrimary = (c.flags & tw::model::kRespPrimary) != 0u;
            collision.materialA = static_cast<EPlugSurfaceMaterialId>(i);   // names the contact in the sorted list
            buffer.AddPhysicalCollision(collision);
        }
        buffer.SortForCollisionResponse();
        std::uint8_t order[tw::model::kRespMaxContacts];
        tw::model::RespSortOrder(contacts.data(), n, order);
        bool same = true, stable = true;
        for (int i = 0; i < n; ++i) {
            same = same && static_cast<int>(buffer.PhysicalCollisionAtOrNull(static_cast<u32>(i))->materialA) == order[i];
            stable = stable && (i == 0 || order[i - 1] < order[i]);
        }
        tied += stable ? 0 : 1;
        Check(same, "the contacts' order is the game's", round);
    }
    Check(tied > 1000, "the cases reorder contacts", tied);
}

void TestPayload() {
    namespace L = tw::exact::lanes;
    std::mt19937 random(7u);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f), place(0.0f, 1000.0f);
    const auto rotation = [&](float r[9]) {
        const tw::model::V3 x = tw::model::v3(unit(random), unit(random), unit(random)), y = tw::model::v3(unit(random), unit(random), unit(random));
        const auto norm = [](tw::model::V3 v) { return v * (1.0f / std::sqrt(dot(v, v))); };
        const tw::model::V3 a = norm(x), c = norm(cross(a, y)), b = cross(c, a);
        const float v[9] = {a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z};
        std::memcpy(r, v, sizeof v);
    };
    for (int round = 0; round < 20000; ++round) {
        float car[9], mesh[12];
        rotation(car);
        rotation(mesh);
        for (int i = 0; i < 3; ++i) mesh[9 + i] = place(random);
        const float at[3] = {mesh[9] + 16.0f * unit(random), mesh[10] + 4.0f * unit(random), mesh[11] + 16.0f * unit(random)};
        const float radii[3] = {0.182f, 0.364f, 0.364f};
        tw::exact::Frame frame;
        tw::exact::MakeFrameFv(car, at, radii, mesh, &frame);
        L::I3<float> ell, iso, back;
        std::memcpy(&ell.r, car, sizeof car);
        std::memcpy(&ell.t, at, sizeof at);
        std::memcpy(&iso, mesh, sizeof mesh);
        const L::V3<float> r = {radii[0], radii[1], radii[2]}, ir = {1.0f / r.x, 1.0f / r.y, 1.0f / r.z};
        tw::collide_c::noise::MakeMeshToUnitInv(ell, ir, iso, &back);
        const tw::exact::V p = {unit(random), unit(random), unit(random)}, n = {unit(random), unit(random), unit(random)},
                           s = {0.05f * n.x, 0.05f * n.y, 0.05f * n.z};
        L::V3<float> pw, nw, sw;
        tw::collide_c::noise::WorldPayload<float, bool>(iso, back, r, ir, {p.x, p.y, p.z}, {n.x, n.y, n.z}, {s.x, s.y, s.z}, tw::exact::kDirEpsSq, &pw,
                                                        &nw, &sw);
        const tw::exact::V P = tw::exact::TPoint(frame.c2w, p), N = tw::exact::NormalizeForCollision(tw::exact::TDir(frame.n2w.r, n), tw::exact::kDirEpsSq),
                           S = tw::exact::TDir(frame.c2w.r, s);
        Check(pw.x == P.x && pw.y == P.y && pw.z == P.z, "contact point = FV's bits", round);
        Check(nw.x == N.x && nw.y == N.y && nw.z == N.z, "contact normal = FV's bits", round);
        Check(sw.x == S.x && sw.y == S.y && sw.z == S.z, "push-out = FV's bits", round);
    }
}

void TestSpheres() {
    namespace M = tw::collide::moving;
    std::mt19937 random(11u);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    const auto direction = [&] {
        GmVec3 v{unit(random), unit(random), unit(random)};
        const float inverse = 1.0f / std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        return GmVec3{v.x * inverse, v.y * inverse, v.z * inverse};
    };
    const auto place = [&](float reach) {
        GmIso4 iso;
        const GmVec3 x = direction(), y = direction();
        const GmVec3 z = x.Cross(y).NormalizeForCollision(1.0e-10f);
        iso.rotation.basisX = x;
        iso.rotation.basisY = z.Cross(x);
        iso.rotation.basisZ = z;
        iso.translation = {500.0f + reach * unit(random), 50.0f + reach * unit(random), 500.0f + reach * unit(random)};
        return iso;
    };
    int touches = 0, beyond = 0, differ = 0;
    for (int round = 0; round < 200000; ++round) {
        const float radius = round % 2 == 0 ? 1.65f + 1.35f * unit(random) : 0.4f + 0.2f * unit(random);   // (wheels are of the second kind)
        const GmIso4 meshIso = place(0.0f), sphereIso = place(1.5f * radius);
        const float size = 1.25f * radius;
        std::vector<GmVec3> corners;
        for (int c = 0; c < 3; ++c) corners.push_back({size * unit(random), size * unit(random), size * unit(random)});
        GmSurfMeshTriangle triangle;
        triangle.vertexIndex = {0u, 1u, 2u};
        GmSurfMesh mesh;
        if (!mesh.SetGeometry(corners, {triangle}, {}, GmSurfMesh::PlaneSource::Generated)) {
            Check(false, "a mesh of one triangle", round);
            return;
        }
        GmSurfSphere sphere;
        sphere.radius = radius;
        CHmsCollisionBuffer found;
        found.Reset(4u);
        const bool game = GmCollision_Sphere_Mesh({&sphere, &sphereIso, true}, {&mesh, &meshIso, true}, found) != 0;

        M::Shape shape{};
        shape.world = M::IsoOf(sphereIso);
        shape.rad = {radius, radius, radius};
        shape.irad = {1.0f / radius, 1.0f / radius, 1.0f / radius};
        shape.sphere = radius;
        const M::Frame frame = M::FrameOf(shape, M::IsoOf(meshIso));
        M::Corners at;
        for (int c = 0; c < 3; ++c) {
            at.v[3 * c] = corners[c].x;
            at.v[3 * c + 1] = corners[c].y;
            at.v[3 * c + 2] = corners[c].z;
        }
        const GmVec3 normal = mesh.Triangle(0u).normal;
        at.n[0] = normal.x; at.n[1] = normal.y; at.n[2] = normal.z;
        const M::Touch touch = M::TouchOf(frame, radius, at);
        const bool twin = touch.face || touch.feature;
        if (twin != game) {   // on the edge of a rule
            ++differ;
            continue;
        }
        if (!game) continue;
        ++touches;
        M::V3 P, N, S;
        tw::collide_c::noise::WorldPayload<float, bool, true>(frame.mesh, frame.back, shape.rad, shape.irad, touch.P, touch.N, touch.Sep,
                                                              tw::exact::kDirEpsSq, &P, &N, &S, &shape.sphere);
        const GmCollision &contact = found.GetCollision(0u);
        const auto same = [](const M::V3 &a, const GmVec3 &b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
        Check(same(P, contact.contactPoint), "a sphere's contact point = the game's bits", round);
        Check(same(N, contact.impulseNormal), "a sphere's contact normal = the game's bits", round);
        Check(same(S, contact.separation), "a sphere's push-out = the game's bits", round);
        Check(same(touch.K, contact.extraNegated), "the normal that the merge compares = the game's bits", round);
        const float x = contact.contactPoint.x - sphereIso.translation.x, y = contact.contactPoint.y - sphereIso.translation.y,
                    z = contact.contactPoint.z - sphereIso.translation.z;
        beyond += std::sqrt(x * x + y * y + z * z) > 1.01f * radius;
    }
    Check(touches > 10000 && beyond > 500, "spheres that touch, also beyond their surface", beyond);
    Check(differ <= 5, "a sphere touches a triangle when the game's does", differ);
}

// One wheel contact far from the map's origin: the change of the angular velocity against the game's operations
// (AddVehicleImpulse: world point minus world centre of mass, both rounded), and against the unrounded lever, which must differ.
// The SnowCar's body: two shapes on a third, then the wheels.
// wheelsFirst: the order of the shapes, as in two of the game's cars (else the bodies come first)
void TestHanging(bool wheelsFirst) {
    using forevervalidator::simulation::CudaVehicleCollisionShape;
    const float centres[7][3] = {{0.0f, 0.702f, -0.401549f}, {0.002096f, -0.202838f, 1.60845f}, {0.002097f, -0.134363f, -1.11676f},
                                 {-0.793f, 0.329765f, 1.32764f}, {0.788812f, 0.329765f, 1.32764f}, {0.789f, 0.33f, -1.4f}, {-0.793f, 0.33f, -1.4f}};
    const std::uint32_t bodies[7] = {2u, 0u, 1u, 3u, 4u, 5u, 6u}, wheels4[7] = {6u, 4u, 5u, 0u, 1u, 2u, 3u};
    const std::uint32_t *const order = wheelsFirst ? wheels4 : bodies;
    const std::uint32_t wheel[7] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, 1u, 0u, 3u, 2u};
    CudaVehicleCollisionShape shapes[7]{};
    struct { GmIso4 restSurfacePose; } wheels[4]{};
    for (std::uint32_t i = 0u; i < 7u; ++i) {
        CudaVehicleCollisionShape &shape = shapes[i];
        shape.localPose.SetIdentity();
        shape.localPose.translation = {centres[i][0], centres[i][1], centres[i][2]};
        shape.parentShapeIndex = i == 1u || i == 2u ? 0u : UINT32_MAX;
        shape.bodyPose = shape.localPose;
        if (shape.parentShapeIndex == 0u) shape.bodyPose.SetMult(shape.localPose, shapes[0].bodyPose);
        shape.wheelIndex = wheel[i];
        if (wheel[i] != UINT32_MAX) wheels[wheel[i]].restSurfacePose = shape.localPose;
        shape.traversalOrder = order[i];
        shape.surfaceType = static_cast<std::uint32_t>(i < 3u ? GmSurf::EGmSurfType::Ellipsoid : GmSurf::EGmSurfType::Sphere);
        shape.localBounds.halfExtents = i < 3u ? GmVec3{1.1f, 0.5f, 1.2f} : GmVec3{0.33f, 0.33f, 0.33f};
    }
    tw::collide::CarShapes car;
    Check(tw::fv::TakeShapes(shapes, 7u, wheels, car) == nullptr, "a car whose shapes hang on others is taken", 0);
    Check(car.hanging == (wheelsFirst ? 0x30u : 3u), "which shapes hang on others", 0);
    std::mt19937 random(19u);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f), place(0.0f, 2000.0f);
    int twoSteps = 0;
    for (int round = 0; round < 20000; ++round) {
        float quat[4] = {unit(random), unit(random), unit(random), unit(random)};
        const float size = std::sqrt(quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3]);
        for (float &q : quat) q /= size;
        const float pos[3] = {place(random), 0.1f * place(random), place(random)}, absorb[4] = {};
        const tw::model::M3 R = tw::model::rot_from_quat(quat);
        GmIso4 body;
        body.rotation.basisX = {R.c0.x, R.c0.y, R.c0.z};
        body.rotation.basisY = {R.c1.x, R.c1.y, R.c1.z};
        body.rotation.basisZ = {R.c2.x, R.c2.y, R.c2.z};
        body.translation = {pos[0], pos[1], pos[2]};
        tw::collide::ShapePose poses[8];
        tw::collide::ShapePoses(car, pos, quat, absorb, poses);
        for (std::uint32_t i = 0u; i < 7u; ++i) {
            GmIso4 on = body, world, once;
            if (shapes[i].parentShapeIndex == 0u) on.SetMult(shapes[0].localPose, body);
            world.SetMult(shapes[i].localPose, on);
            once.SetMult(shapes[i].bodyPose, body);
            const tw::collide::Iso &got = poses[order[i]].world;
            const float want[12] = {world.rotation.basisX.x, world.rotation.basisX.y, world.rotation.basisX.z, world.rotation.basisY.x,
                                    world.rotation.basisY.y, world.rotation.basisY.z, world.rotation.basisZ.x, world.rotation.basisZ.y,
                                    world.rotation.basisZ.z, world.translation.x,     world.translation.y,     world.translation.z};
            for (int j = 0; j < 12; ++j) Check((j < 9 ? got.r[j] : got.t[j - 9]) == want[j], "a shape's place in the world = FV's bits", round);
            twoSteps += once.translation.x != world.translation.x;
        }
    }
    Check(twoSteps > 1000, "the two steps round otherwise than one", twoSteps);
}

void TestLevers() {
    using namespace tw::model;
    std::mt19937 random(11u);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    static CarForceConsts k;
    std::memset(static_cast<void *>(&k), 0, sizeof k);
    k.com[1] = 0.5f;
    k.com[2] = 0.1f;
    k.invMass = 1.0f;
    k.inertiaInvBody[0] = 0.6f;
    k.inertiaInvBody[1] = 0.5f;
    k.inertiaInvBody[2] = 2.0f;
    k.wheelImpulseOther = k.wheelImpulseMetal = k.bodyImpulseOther = k.bodyImpulseMetal = -0.5f;
    k.angularImpulseScale = k.angularImpulseYScale = 1.0f;
    k.growthLimitSq = 1.0e6f;
    k.maxAngularSpeed = 100.0f;
    k.maxAbs = 0.2f;
    for (std::int8_t &wheel : k.wheelOfShape) wheel = 0;
    double game = 0.0, clean = 0.0;
    for (int round = 0; round < 4000; ++round) {
        const float yaw = 3.0f * unit(random);
        TwinState s;
        std::memset(static_cast<void *>(&s), 0, sizeof s);
        s.quat[0] = std::cos(yaw / 2.0f);
        s.quat[2] = std::sin(yaw / 2.0f);
        s.pos[0] = 700.0f + 100.0f * unit(random);
        s.pos[1] = 40.0f;
        s.pos[2] = 700.0f + 100.0f * unit(random);
        s.vel[1] = -3.0f;
        s.absorb[0] = 0.3f;   // the suspension is at its stop: the whole impulse at the contact point
        const M3 R = rot_from_quat(s.quat);
        const V3 x = v3(s.pos), com = v3(k.com), point = mul(R, V3{0.9f, 0.0f, 1.7f}) + x, up = V3{0.0f, 1.0f, 0.0f};
        RespContact c;
        std::memset(&c, 0, sizeof c);
        store(c.P, point);
        store(c.N, up);
        c.Sep[1] = -0.001f;
        c.flags = kRespPrimary;
        const auto turned = [&](V3 lever) {   // the change of omega for the impulse at `lever` (world frame), K at the car-frame lever
            const V3 n = mul_t(R, up), local = mul_t(R, point - x) - com, ln = cross(local, n);
            const V3 a = V3{ln.x * k.inertiaInvBody[0], ln.y * k.inertiaInvBody[1], ln.z * k.inertiaInvBody[2]};
            const float j = (0.5f - 1.0f) * -3.0f / (k.invMass + dot(a, ln));
            const V3 t = mul_t(R, cross(lever, up * j));
            return mul(R, V3{t.x * k.inertiaInvBody[0], t.y * k.inertiaInvBody[1], t.z * k.inertiaInvBody[2]});
        };
        const V3 want = turned(point - (mul(R, com) + x)), unrounded = turned(mul(R, V3{0.9f, 0.0f, 1.7f} - com));
        RespTick tick;
        std::memset(&tick, 0, sizeof tick);
        RespOut out;
        Respond(k, s, R, &c, 1, tick, out);
        const V3 got = v3(s.angVel);
        const double e = std::sqrt(static_cast<double>(len2(got - want))), u = std::sqrt(static_cast<double>(len2(got - unrounded)));
        game = e > game ? e : game;
        clean += u / 4000.0;
        Check(e < 2.0e-6, "the impulse turns the car by the game's lever", round);
    }
    std::printf("levers: largest difference to the game's %.2e rad/s, mean difference to the unrounded lever %.2e rad/s\n", game, clean);
    Check(clean > 1.0e-5, "the rounding of the world positions matters here", 0);
}

void TestTurning() {
    using namespace tw::model;
    static CarForceConsts k;
    std::memset(static_cast<void *>(&k), 0, sizeof k);
    k.invMass = k.angularImpulseScale = k.angularImpulseYScale = 1.0f;
    k.inertiaInvBody[0] = k.inertiaInvBody[1] = k.inertiaInvBody[2] = 1.0f;
    k.growthLimitSq = 1.0e6f;
    const auto turned = [](float body, float impulse) {   // how fast after a step, and after an impulse on it
        k.bodyMaxAngularSpeed = body;
        k.maxAngularSpeed = impulse;
        TwinState s;
        std::memset(static_cast<void *>(&s), 0, sizeof s);
        s.quat[3] = 1.0f;
        s.angVel[1] = 4.0f;
        CarForceOut none;
        std::memset(static_cast<void *>(&none), 0, sizeof none);
        CarIntegrate(k, s, none, 0.01f);
        V3 v = v3(s.vel), w = v3(s.angVel);
        ApplyPointImpulseLocal(k, rot_from_quat(s.quat), v3(s.pos), V3{0.0f, 0.0f, 0.5f}, V3{-1.0f, 0.0f, 0.0f}, v, w);
        return std::pair<float, float>(s.angVel[1], std::sqrt(len2(w)));
    };
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1.0e-5f; };
    Check(near(turned(100.0f, 2.5f).first, 4.0f), "the step leaves the turn that the body's limit allows", 0);
    Check(near(turned(100.0f, 2.5f).second, 2.5f), "an impulse takes it down to the tuning's limit", 1);
    Check(near(turned(3.0f, 100.0f).first, 3.0f), "the step holds the body to its own limit", 2);
    Check(near(turned(3.0f, 100.0f).second, 3.5f), "an impulse may turn it faster", 3);
    Check(near(turned(0.0f, 100.0f).first, 4.0f), "no limit", 4);
}

}  // namespace

int main() {
    TestSort();
    TestPayload();
    TestSpheres();
    TestHanging(false);
    TestHanging(true);
    TestLevers();
    TestTurning();
    if (failures != 0) {
        std::fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    std::puts("twin contacts: order, world payload, spheres, hanging shapes, levers and turning are the game's");
    return 0;
}
