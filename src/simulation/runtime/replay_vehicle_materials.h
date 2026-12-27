#ifndef TMNF_REPLAY_VEHICLE_MATERIALS_H
#define TMNF_REPLAY_VEHICLE_MATERIALS_H

#include <cstdint>
#include <vector>

#include "engine/game/replay_vehicle_simulation_definition.h"
#include "engine/rendering/plug_bitmap.h"
#include "engine/resources/plug_file_img.h"
#include "engine/scene/scene_vehicle_car.h"
#include "engine/scene/scene_vehicle_material.h"
class ReplayVehicleMaterials {
public:
    void Install(CSceneVehicleCar &car,
                 const VehicleMaterialSetDefinition &materials);
    // Gives every material numbers that a script has written, eight each, or
    // its own again for null.
    void SetNumbers(const std::uint32_t *numbers);

private:
    void Reset();
    CPlugBitmap *BuildFakeContactBitmap(
            const VehicleFakeContactTextureDefinition &texture);

    CSceneVehicleMaterialContainer container;
    std::vector<std::uint32_t> own_;
    bool written_ = false;
    CMwNodRef<CPlugFileImg> fakeContactFileImg_;
    CMwNodRef<CPlugBitmap> fakeContactBitmap_;
};

#endif // TMNF_REPLAY_VEHICLE_MATERIALS_H
