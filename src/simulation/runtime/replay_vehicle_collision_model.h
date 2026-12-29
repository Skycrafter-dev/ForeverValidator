#ifndef TMNF_REPLAY_VEHICLE_COLLISION_MODEL_H
#define TMNF_REPLAY_VEHICLE_COLLISION_MODEL_H

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include "engine/game/replay_vehicle_collision_definition.h"
struct CPlugTree;

class ReplayVehicleCollisionModel {
public:
    bool Build(const VehicleCollisionModelDefinition &definition);
    CPlugTree *Shape(VehicleCollisionRole role) const;
    // Every shape's tree, as VehicleCollisionModelDefinition lists them
    // (kept once the tree is released to the car's corpus).
    const std::vector<CPlugTree *> &ShapesInArchiveOrder() const { return archiveShapes; }
    std::unique_ptr<CPlugTree> ReleaseTree();
    // Where the car's corpus at the location has every shape, added at the
    // end in the same order. False where the corpus has another tree.
    bool AppendShapeLocations(const CPlugTree *root, const GmIso4 &location,
                              std::vector<GmIso4> &locations) const;
    // Every shape `scale` times as large and as far from the car's origin as
    // built. The wheels' own trees follow the wheels.
    void SetScale(const GmVec3 &scale) noexcept;

private:
    struct ShapeSize {
        GmVec3 radii;
        GmVec3 position;
        bool wheel = false;
        bool sphere = false;
    };

    std::unique_ptr<CPlugTree> tree;
    const CPlugTree *builtRoot = nullptr;
    std::vector<CPlugTree *> archiveShapes;
    // The shape a shape is a child of, always an earlier one; none: the root's.
    std::vector<std::optional<std::size_t>> parentShapes;
    std::vector<ShapeSize> sizes;  // as built, in the same order
    GmVec3 scale{1.0f, 1.0f, 1.0f};
    std::array<CPlugTree *, VehicleCollisionRolesInDetectorOrder.size()>
            shapes{};
};

#endif
