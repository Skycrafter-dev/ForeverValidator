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

private:
    std::unique_ptr<CPlugTree> tree;
    std::vector<CPlugTree *> archiveShapes;
    std::array<CPlugTree *, VehicleCollisionRolesInDetectorOrder.size()>
            shapes{};
};

#endif
