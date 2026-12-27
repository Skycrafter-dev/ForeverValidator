#include "simulation/runtime/replay_vehicle_materials.h"
#include <cstring>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t NumberCount = 8u;

// In the order of scripts::vehicle_material.
template <class Action>
void ForNumbers(CSceneVehicleMaterial &material, Action action) {
    float *const numbers[NumberCount] = {
            &material.blendableVals.x,       &material.blendableVals.y,
            &material.blendableVals.z,       &material.blendableVals.w,
            &material.fakeContactSpeedScale, &material.fakeContactDepthMax,
            &material.feedbackSpeedDivisor,  &material.feedbackScale};
    for (std::size_t index = 0u; index < NumberCount; ++index) {
        action(index, *numbers[index]);
    }
}

}  // namespace

void ReplayVehicleMaterials::SetNumbers(const std::uint32_t *numbers) {
    if (numbers == nullptr && !written_) return;
    written_ = numbers != nullptr;
    const std::uint32_t *from = written_ ? numbers : own_.data();
    for (u32 index = 0u; index < container.MaterialCount(); ++index) {
        ForNumbers(*container.MaterialAt(index),
                   [&](std::size_t number, float &value) {
                       std::memcpy(&value, from + index * NumberCount + number,
                                   sizeof(value));
                   });
    }
}

void ReplayVehicleMaterials::Reset() {
    own_.clear();
    written_ = false;
    container.Clear();
    fakeContactBitmap_.MwSetNod(nullptr);
    fakeContactFileImg_.MwSetNod(nullptr);
}

CPlugBitmap *ReplayVehicleMaterials::BuildFakeContactBitmap(
        const VehicleFakeContactTextureDefinition &texture) {
    if (!texture.HasExpectedShape()) {
        return nullptr;
    }

    fakeContactFileImg_ = MakeMwNod<CPlugFileImg>();
    CPlugFileImg *image = fakeContactFileImg_.Get();
    image->AssignPixels(
            texture.width,
            texture.height,
            1ul,
            CPlugFileImg::EFormat_RGB8,
            texture.rgbPixels);

    fakeContactBitmap_ = MakeMwNod<CPlugBitmap>();
    CPlugBitmap *bitmap = fakeContactBitmap_.Get();
    bitmap->SetImage(image);
    return bitmap;
}

void ReplayVehicleMaterials::Install(
        CSceneVehicleCar &car,
        const VehicleMaterialSetDefinition &materials) {
    Reset();
    car.ClearMaterialRemap();

    CPlugBitmap *bitmap = nullptr;
    if (materials.fakeContactTexture.has_value()) {
        bitmap = BuildFakeContactBitmap(*materials.fakeContactTexture);
    }

    for (const VehicleMaterialDefinition &definition : materials.materials) {
        CSceneVehicleMaterial::SBlendableVals blendableVals{};
        blendableVals.x = definition.blendableValues.x;
        blendableVals.y = definition.blendableValues.y;
        blendableVals.z = definition.blendableValues.z;
        blendableVals.w = definition.blendableValues.w;
        CSceneVehicleMaterial &material = container.AddMaterial();
        material.Configure(blendableVals,
                                     definition.fakeContactPeriodX,
                                     definition.fakeContactPeriodZ,
                                     definition.fakeContactSpeedScale,
                                     definition.fakeContactDepthMax,
                                     definition.feedbackSpeedDivisor,
                                     definition.feedbackScale,
                                     definition.naturalId);
        if (definition.usesFakeContactTexture && bitmap != nullptr) {
            material.AttachFakeContactBitmap(bitmap);
        }
        ForNumbers(material, [&](std::size_t, float &value) {
            std::memcpy(&own_.emplace_back(), &value, sizeof(value));
        });
    }

    car.BindMaterialContainer(container);
    car.SetMaterialRemap(materials.materialIndexByNaturalId);
}
