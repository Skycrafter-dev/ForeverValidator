#ifndef TMNF_REPLAY_VEHICLE_COLLISION_MODEL_H
#define TMNF_REPLAY_VEHICLE_COLLISION_MODEL_H

#include <array>
#include <memory>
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
    std::vector<CPlugTree *> archiveShapes;
    std::vector<ShapeSize> sizes;  // as built, in the same order
    GmVec3 scale{1.0f, 1.0f, 1.0f};
    std::array<CPlugTree *, VehicleCollisionRolesInDetectorOrder.size()>
            shapes{};
};

#endif
