#include "engine/scene/tmunlimiter_placement.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "engine/core/binary32_math.h"
#include "engine/physics/geometry/geometry_helpers.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/rendering/plug_tree.h"
#include "engine/scene/plug_solid.h"

namespace {

// The mod's angle: degrees * pi, rounded, then / 180, rounded. Version 1.3.0.2
// is compiled to round the result only.
float AngleFromDegrees(float degrees, bool roundsOnce = false) {
    if (roundsOnce) {
        return static_cast<float>(static_cast<double>(degrees) *
                                  3.141592653589793 / 180.0);
    }
    const float scaled = static_cast<float>(
            static_cast<double>(degrees) * 3.141592653589793);
    return static_cast<float>(static_cast<double>(scaled) / 180.0);
}

GmMat3 IdentityRotation() {
    GmMat3 rotation;
    rotation.SetIdentity();
    return rotation;
}

// Versions up to 1.3 turn a block about its own x, y and z in this order, each
// against the angle's sign.
void TurnUpToV13(GmMat3 &rotation, const TMUnlimiterBlockChange &change) {
    const GmVec3 &degrees = change.rotation;
    const bool once = change.roundsAnglesOnce;
    GmMat3 turn = IdentityRotation();
    turn.RotateX(-AngleFromDegrees(degrees.x, once));
    rotation.LeftMult(turn);
    turn = IdentityRotation();
    turn.RotateY(-AngleFromDegrees(degrees.y, once));
    rotation.LeftMult(turn);
    turn = IdentityRotation();
    turn.RotateZ(-AngleFromDegrees(degrees.z, once));
    rotation.LeftMult(turn);
}

// Version 1.3 rebuilds a block's direction through sine and cosine, so the
// zeros of a quarter turn come out near 4e-8.
GmMat3 DirectionV13(ECardinalDir direction) {
    GmMat3 rotation = IdentityRotation();
    rotation.RotateY(-AngleFromDegrees(
            static_cast<float>(static_cast<int>(direction) * 90)));
    return rotation;
}

// Version 2.0 turns about y, z and x, with the angle's sign, through a
// quaternion.
GmMat3 RotationV20(const GmVec3 &degrees) {
    const float halfX = AngleFromDegrees(degrees.x) * 0.5f;
    const float halfY = AngleFromDegrees(degrees.y) * 0.5f;
    const float halfZ = AngleFromDegrees(degrees.z) * 0.5f;
    const float sinX = CIsin(halfX), cosX = CIcos(halfX);
    const float sinY = CIsin(halfY), cosY = CIcos(halfY);
    const float sinZ = CIsin(halfZ), cosZ = CIcos(halfZ);
    const float a = sinZ * sinY;
    const float b = cosZ * cosY;
    const float c = sinZ * cosY;
    const float d = cosZ * sinY;
    GmQuat quaternion;
    quaternion.w = a * sinX - b * cosX;
    quaternion.x = -(a * cosX) - b * sinX;
    quaternion.y = -(c * sinX) - d * cosX;
    quaternion.z = d * sinX - c * cosX;
    GmMat3 rotation;
    rotation.Set(quaternion);
    return rotation;
}

void Turn(GmMat3 &rotation, const TMUnlimiterBlockChange &change) {
    if (change.version == ETMUnlimiterVersion::V20) {
        rotation.LeftMult(RotationV20(change.rotation));
    } else {
        TurnUpToV13(rotation, change);
    }
}

bool HasOffset(const TMUnlimiterBlockChange &change) {
    return change.offset.x != 0.0f || change.offset.y != 0.0f ||
           change.offset.z != 0.0f;
}

bool HasRotation(const TMUnlimiterBlockChange &change) {
    return change.rotation.x != 0.0f || change.rotation.y != 0.0f ||
           change.rotation.z != 0.0f;
}

bool HasScale(const TMUnlimiterBlockChange &change) {
    return change.scale.x != 1.0f || change.scale.y != 1.0f ||
           change.scale.z != 1.0f;
}

// How much a tree's points grow along its own axes when the block grows along
// the block's: the mod takes the diagonal of rotation * scale * transpose.
GmVec3 ScaleInTree(const GmMat3 &rotation, const GmVec3 &scale) {
    const auto along = [&scale](float x, float y, float z) {
        return std::fabs(((x * scale.x) * x + (y * scale.y) * y) +
                         (z * scale.z) * z);
    };
    return {along(rotation.basisX.x, rotation.basisY.x, rotation.basisZ.x),
            along(rotation.basisX.y, rotation.basisY.y, rotation.basisZ.y),
            along(rotation.basisX.z, rotation.basisY.z, rotation.basisZ.z)};
}

GmVec3 Scaled(const GmVec3 &value, const GmVec3 &scale) {
    return {value.x * scale.x, value.y * scale.y, value.z * scale.z};
}

// Scales the collision shapes of a tree and of those under it, and where they
// sit in the block. The block's location stays without the scale.
void ScaleSolidTree(CPlugTree &tree, const GmIso4 &parentLocation,
                    const GmVec3 &scale) {
    GmIso4 location;
    tree.ComposeCollisionIso(parentLocation, location);
    if (tree.Surface() != nullptr) {
        std::unique_ptr<CPlugSurface> surface = tree.Surface()->CloneScaled(
                ScaleInTree(location.rotation, scale));
        if (surface != nullptr) {
            tree.SetSurface(surface.release());
        }
    }
    if (tree.HasLocalTransform()) {
        // Where a part sits is measured along the axes of what holds it.
        GmIso4 local = tree.LocalIso();
        local.translation =
                Scaled(local.translation,
                       ScaleInTree(parentLocation.rotation, scale));
        tree.SetLocation(local);
    }
    for (u32 index = 0u; index < tree.GetChildCount(); ++index) {
        if (CPlugTree *child = tree.GetChild(index)) {
            ScaleSolidTree(*child, location, scale);
        }
    }
}

// The turns of a tree and of those above it, the outermost first, in the order
// the mod multiplies them.
GmMat3 TurnOf(const std::vector<GmMat3> &turns) {
    GmMat3 turn = IdentityRotation();
    for (auto step = turns.rbegin(); step != turns.rend(); ++step) {
        turn.LeftMult(*step);
    }
    return turn;
}

// Version 1.3's way: the location of the block keeps the scale, so meshes keep
// their boxes and places. `turns` are the rotations above the tree, the
// outermost first.
void ScaleSolidTreeV13(CPlugTree &tree, std::vector<GmMat3> &turns,
                       const GmVec3 &scale) {
    const bool located = tree.HasLocalTransform();
    if (located) turns.push_back(tree.LocalIso().rotation);
    if (const CPlugSurface *shape = tree.Surface()) {
        const GmVec3 factor = ScaleInTree(TurnOf(turns), scale);
        const bool isMesh =
                dynamic_cast<const GmSurfMesh *>(shape->Geometry()) != nullptr;
        std::unique_ptr<CPlugSurface> surface = shape->CloneScaled(factor);
        if (surface != nullptr) {
            if (isMesh) surface->SetGeomBox(shape->GeomBox());
            tree.SetSurface(surface.release());
        }
        if (!isMesh && located) {
            GmIso4 local = tree.LocalIso();
            local.translation = Scaled(local.translation, factor);
            tree.SetLocation(local);
        }
    }
    for (u32 index = 0u; index < tree.GetChildCount(); ++index) {
        if (CPlugTree *child = tree.GetChild(index)) {
            ScaleSolidTreeV13(*child, turns, scale);
        }
    }
    if (located) turns.pop_back();
}

// Version 2.0's way to the same shapes: each point is turned into the block's
// axes, scaled there and turned back. The boxes grow with the shapes.
void ScaleSolidTreeV20(CPlugTree &tree, std::vector<GmMat3> &turns,
                       const GmVec3 &scale) {
    const bool located = tree.HasLocalTransform();
    if (located) turns.push_back(tree.LocalIso().rotation);
    if (tree.Surface() != nullptr) {
        std::unique_ptr<CPlugSurface> surface =
                tree.Surface()->CloneScaledThrough(TurnOf(turns), scale);
        if (surface != nullptr) {
            tree.SetSurface(surface.release());
        }
    }
    for (u32 index = 0u; index < tree.GetChildCount(); ++index) {
        if (CPlugTree *child = tree.GetChild(index)) {
            ScaleSolidTreeV20(*child, turns, scale);
        }
    }
    if (located) turns.pop_back();
}

void RemoveCollision(CPlugTree &tree) {
    if (tree.Surface() != nullptr) {
        tree.SetCollisionEnabled(false);
    }
    for (u32 index = 0u; index < tree.GetChildCount(); ++index) {
        if (CPlugTree *child = tree.GetChild(index)) {
            RemoveCollision(*child);
        }
    }
}

// Turns a tree over, from the bottom of the block to its top.
void InvertSolidTree(CPlugTree &tree, const TMUnlimiterBlockShape &shape) {
    if (shape.invertsChildren) {
        for (u32 index = 0u; index < tree.GetChildCount(); ++index) {
            if (CPlugTree *child = tree.GetChild(index)) {
                InvertSolidTree(*child, shape);
            }
        }
    }
    // Without a location of its own a tree stays as it is: the mod changes the
    // location but does not make the tree use it.
    if (!tree.HasLocalTransform()) return;
    GmIso4 location = tree.LocalIso();
    location.rotation.basisY.y = -location.rotation.basisY.y;
    if (shape.turboCurve) {
        location.rotation.basisZ.x = -location.rotation.basisZ.x;
        location.translation.x = 32.0f;
        location.translation.y = 24.0f;
    } else {
        location.rotation.basisX.x = -location.rotation.basisX.x;
        location.translation.x = shape.width - location.translation.x;
        location.translation.y = shape.height - location.translation.y;
    }
    tree.SetLocation(location);
}

// An inverted block of version 1.3 follows no other change.
bool OnlyInverted(const TMUnlimiterBlockChange &change) {
    return change.inverted && change.version == ETMUnlimiterVersion::V13;
}

void MoveAndTurn(const TMUnlimiterBlockChange &change, GmIso4 &location) {
    location.translation = GmMath::Add(location.translation, change.offset);
    if (HasRotation(change)) {
        Turn(location.rotation, change);
    }
}

// A mirrored block keeps its sign in the location; its size is in its mesh.
void Mirror(const TMUnlimiterBlockChange &change, GmMat3 &rotation) {
    if (change.scale.x < 0.0f) {
        rotation.basisX = GmMath::Negate(rotation.basisX);
    }
    if (change.scale.y < 0.0f) {
        rotation.basisY = GmMath::Negate(rotation.basisY);
    }
    if (change.scale.z < 0.0f) {
        rotation.basisZ = GmMath::Negate(rotation.basisZ);
    }
}

}  // namespace

float TMUnlimiterRadians(float degrees) {
    return AngleFromDegrees(degrees);
}

bool TMUnlimiter1302TurnsDifferently(const TMUnlimiterBlockChange &change) {
    const auto differs = [](float degrees) {
        return AngleFromDegrees(degrees, true) !=
               AngleFromDegrees(degrees, false);
    };
    return differs(change.rotation.x) || differs(change.rotation.y) ||
           differs(change.rotation.z);
}

bool TMUnlimiter20PlacesDifferently(const TMUnlimiterBlockChange &change) {
    return HasScale(change) && !OnlyInverted(change);
}

void ApplyTMUnlimiterChange(const TMUnlimiterBlockChange &change,
                            GmIso4 &location) {
    if (OnlyInverted(change)) {
        return;
    }
    MoveAndTurn(change, location);
    Mirror(change, location.rotation);
}

std::optional<ScaledCorpusLocation> TMUnlimiterScaledLocation(
        const TMUnlimiterBlockChange &change,
        ECardinalDir direction,
        const GmIso4 &location) {
    if (!HasScale(change) || OnlyInverted(change)) return std::nullopt;
    ScaledCorpusLocation scaled;
    scaled.location = location;
    GmMat3 &axes = scaled.location.rotation;
    axes.basisX = GmMath::Scale(axes.basisX, std::fabs(change.scale.x));
    axes.basisY = GmMath::Scale(axes.basisY, std::fabs(change.scale.y));
    axes.basisZ = GmMath::Scale(axes.basisZ, std::fabs(change.scale.z));
    if (change.version == ETMUnlimiterVersion::V20) {
        scaled.rotation = location.rotation;
        scaled.sign = {1.0f, 1.0f, 1.0f};
        scaled.turnsAll = true;
        scaled.boxesAgain = true;
        return scaled;
    }
    scaled.rotation = DirectionV13(direction);
    scaled.boxesAgain = change.placedByV20;
    if (HasRotation(change)) Turn(scaled.rotation, change);
    scaled.sign = {std::copysign(1.0f, change.scale.x),
                   std::copysign(1.0f, change.scale.y),
                   std::copysign(1.0f, change.scale.z)};
    return scaled;
}

float TMUnlimiterForwardLength(const TMUnlimiterBlockChange &change) {
    return OnlyInverted(change) ? 1.0f : std::fabs(change.scale.z);
}

GmIso4 TMUnlimiterHelperLocation(const TMUnlimiterBlockChange &change,
                                 const GmIso4 &blockLocation) {
    GmIso4 location = blockLocation;
    if (change.version == ETMUnlimiterVersion::V11) {
        MoveAndTurn(change, location);
    }
    return location;
}

GmIso4 TMUnlimiterTriggerLocation(const TMUnlimiterBlockChange &change,
                                  const GmIso4 &blockLocation,
                                  GmIso4 link,
                                  bool linkIsActive) {
    if (change.version == ETMUnlimiterVersion::V11 && !linkIsActive &&
        (HasOffset(change) || HasRotation(change))) {
        return TMUnlimiterHelperLocation(change, blockLocation);
    }
    if (change.version == ETMUnlimiterVersion::V13 && !OnlyInverted(change)) {
        link.translation = Scaled(
                link.translation,
                {std::fabs(change.scale.x), std::fabs(change.scale.y),
                 std::fabs(change.scale.z)});
    }
    link.Mult(blockLocation);
    return link;
}

StaticSolidPrototype ChangedTMUnlimiterSolid(
        const TMUnlimiterBlockChange &change,
        const TMUnlimiterBlockShape &shape,
        TMUnlimiterBlockPart part,
        const StaticSolidPrototype &prototype) {
    // Version 2.0 gives the triggers the origin and the scale of their block,
    // and leaves the helper as the game has it.
    const bool model = part == TMUnlimiterBlockPart::Model ||
                       change.version != ETMUnlimiterVersion::V20;
    const bool only = OnlyInverted(change);
    const bool invert = change.inverted && model;
    const bool scale = HasScale(change) && !only &&
                       (model || part == TMUnlimiterBlockPart::Trigger);
    const bool noCollision =
            (change.noCollision && !only) ||
            (change.noTrigger && part == TMUnlimiterBlockPart::Trigger);
    const bool origin = !only &&
                        (model || part == TMUnlimiterBlockPart::Trigger) &&
                        (change.origin.x != 0.0f ||
                         change.origin.y != 0.0f || change.origin.z != 0.0f);
    if (!prototype.IsValid() ||
        (!invert && !scale && !noCollision && !origin)) {
        return prototype;
    }
    std::unique_ptr<CPlugTree> tree = prototype.CreateTreeInstance();
    if (tree == nullptr) {
        return prototype;
    }
    if (invert) {
        InvertSolidTree(*tree, shape);
    }
    if (origin) {
        GmIso4 location;
        if (tree->HasLocalTransform()) {
            location = tree->LocalIso();
        } else {
            location.SetIdentity();
        }
        location.translation =
                GmMath::Add(location.translation, change.origin);
        tree->SetUseLocation(1);
        tree->SetLocation(location);
    }
    if (scale) {
        const GmVec3 size{std::fabs(change.scale.x),
                          std::fabs(change.scale.y),
                          std::fabs(change.scale.z)};
        std::vector<GmMat3> turns;
        if (change.version == ETMUnlimiterVersion::V20 || change.placedByV20) {
            ScaleSolidTreeV20(*tree, turns, size);
        } else {
            ScaleSolidTreeV13(*tree, turns, size);
        }
    }
    if (noCollision) {
        RemoveCollision(*tree);
    }
    tree->UpdateBoundingBox(0);
    return StaticSolidPrototype::Compose(std::move(tree), prototype);
}

StaticSolidPrototype ScaledTMUnlimiterSolid(
        const GmMat3 &rotation,
        const GmVec3 &scale,
        const StaticSolidPrototype &prototype) {
    std::unique_ptr<CPlugTree> tree = prototype.CreateTreeInstance();
    if (tree == nullptr) return prototype;
    GmIso4 location;
    location.SetIdentity();
    location.rotation = rotation;
    ScaleSolidTree(*tree, location,
                   {std::fabs(scale.x), std::fabs(scale.y),
                    std::fabs(scale.z)});
    tree->UpdateBoundingBox(0);
    return StaticSolidPrototype::Compose(std::move(tree), prototype);
}

GmIso4 TMUnlimiterSpawn(const TMUnlimiterBlockChange &change,
                        const TMUnlimiterSpawnBlock &block) {
    if (change.spawn == ETMUnlimiterSpawn::OwnPoint) {
        GmIso4 spawn;
        spawn.rotation = RotationV20(change.spawnRotation);
        spawn.translation = change.spawnPosition;
        spawn.Mult(block.grid);
        return spawn;
    }
    if (change.version == ETMUnlimiterVersion::V20) {
        GmIso4 spawn = block.localSpawn;
        spawn.translation = GmMath::Add(spawn.translation, change.origin);
        spawn.translation = Scaled(spawn.translation, change.scale);
        GmIso4 turn;
        turn.SetIdentity();
        turn.rotation = RotationV20(change.rotation);
        spawn.Mult(turn);
        spawn.Mult(block.grid);
        spawn.translation = GmMath::Add(spawn.translation, change.offset);
        return spawn;
    }

    const GmVec3 &local = block.localSpawn.translation;
    const GmVec3 p{change.scale.x * local.x, change.scale.y * local.y,
                   change.scale.z * local.z};
    GmVec3 point = p;
    const bool turned = HasRotation(change);
    if (turned) {
        // Each turn starts from the same point; their three effects add up.
        const float x = AngleFromDegrees(change.rotation.x,
                                         change.roundsAnglesOnce);
        const float y = AngleFromDegrees(change.rotation.y,
                                         change.roundsAnglesOnce);
        const float z = AngleFromDegrees(change.rotation.z,
                                         change.roundsAnglesOnce);
        const float xTurnY = p.y * CIcos(x) + p.z * CIsin(x);
        const float xTurnZ = p.z * CIcos(x) - p.y * CIsin(x);
        const float yTurnX = p.x * CIcos(y) - p.z * CIsin(y);
        const float yTurnZ = p.z * CIcos(y) + p.x * CIsin(y);
        const float zTurnX = p.x * CIcos(z) + p.y * CIsin(z);
        const float zTurnY = p.y * CIcos(z) - p.x * CIsin(z);
        point.x = ((yTurnX - p.x) + p.x) + (zTurnX - p.x);
        point.y = ((xTurnY - p.y) + p.y) + (zTurnY - p.y);
        point.z = ((xTurnZ - p.z) + p.z) + (yTurnZ - p.z);
    }

    GmVec3 shift = point;
    switch (block.direction) {
    case ECardinalDir::North:
        break;
    case ECardinalDir::West:
        shift.x = block.sizeZ - point.z;
        shift.z = point.x;
        break;
    case ECardinalDir::South:
        shift.x = block.sizeX - point.x;
        shift.z = block.sizeZ - point.z;
        break;
    case ECardinalDir::East:
        shift.x = point.z;
        // The mod takes the block's other side here; the game uses sizeX.
        shift.z = block.sizeZ - point.x;
        break;
    }
    shift = GmMath::Add(shift, change.offset);

    GmIso4 spawn;
    spawn.SetIdentity();
    // The start point's own rotation is dropped.
    spawn.rotation = DirectionV13(block.direction);
    spawn.translation = GmMath::Add(shift, block.corner);
    if (turned) {
        TurnUpToV13(spawn.rotation, change);
    }
    return spawn;
}

GmMat3 TMUnlimiterTypeSpawnRotation(const GmVec3 &degrees) {
    GmMat3 rotation = IdentityRotation();
    GmMat3 turn = IdentityRotation();
    turn.RotateX(AngleFromDegrees(degrees.x));
    rotation.LeftMult(turn);
    turn = IdentityRotation();
    turn.RotateY(AngleFromDegrees(degrees.y));
    rotation.LeftMult(turn);
    turn = IdentityRotation();
    turn.RotateZ(AngleFromDegrees(degrees.z));
    rotation.LeftMult(turn);
    return rotation;
}
