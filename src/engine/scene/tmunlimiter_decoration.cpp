#include "engine/scene/tmunlimiter_decoration.h"

#include <utility>

#include "engine/physics/geometry/geometry_helpers.h"
#include "engine/scene/static_scene_model.h"
#include "engine/scene/tmunlimiter_placement.h"

namespace {

// Which part of an environment's scene is the ground far around the map (the
// mod calls it warp), and which the land right around it.
struct SceneryParts {
    std::string_view environment;
    std::uint32_t warp;
    std::uint32_t land;
};

constexpr SceneryParts Parts[] = {
        {"Alpine", 0u, 1u}, {"Bay", 0u, 1u},    {"Coast", 0u, 1u},
        {"Rally", 0u, 1u},  {"Island", 1u, 0u}, {"Speed", 2u, 0u},
};

bool IsHidden(ETMUnlimiterDecoration shown,
              std::string_view environment,
              const StaticSceneProvenance &part) {
    switch (shown) {
    case ETMUnlimiterDecoration::Everything:
        return false;
    case ETMUnlimiterDecoration::Nothing:
        return true;
    case ETMUnlimiterDecoration::SkyOnly:
    case ETMUnlimiterDecoration::Background:
        break;
    }
    const bool skyOnly = shown == ETMUnlimiterDecoration::SkyOnly;
    if (environment == "Stadium") {
        return part.sceneObjectId == "Warp" ||
               (skyOnly && part.sceneObjectId == "Flags");
    }
    for (const SceneryParts &parts : Parts) {
        if (parts.environment == environment) {
            return *part.decorationPart ==
                   (skyOnly ? parts.land : parts.warp);
        }
    }
    return false;
}

}  // namespace

bool ApplyTMUnlimiterDecoration(const TMUnlimiterMapSettings &settings,
                                std::string_view decorationEnvironment,
                                StaticSceneModelCollection *models) {
    const GmVec3 &scale = settings.decorationScale;
    const GmVec3 &offset = settings.decorationOffset;
    const bool scaled =
            scale.x != 1.0f || scale.y != 1.0f || scale.z != 1.0f;
    const bool moved =
            offset.x != 0.0f || offset.y != 0.0f || offset.z != 0.0f;
    if (settings.decoration == ETMUnlimiterDecoration::Everything &&
        !scaled && !moved) {
        return true;
    }
    StaticSceneModelCollection changed;
    if (!changed.Reserve(models->Models().size())) return false;
    if (!models->IsComplete()) changed.MarkIncomplete();
    for (const StaticSceneModel &model : models->Models()) {
        const StaticSceneProvenance &part = model.Provenance();
        if (!part.decorationPart.has_value()) {
            if (!changed.Add(model)) return false;
            continue;
        }
        if (IsHidden(settings.decoration, decorationEnvironment, part)) {
            continue;
        }
        GmIso4 location = model.WorldIso();
        location.translation = GmMath::Add(location.translation, offset);
        StaticSceneModel copy(
                scaled ? ScaledTMUnlimiterSolid(location.rotation, scale,
                                                model.Prototype())
                       : model.Prototype(),
                location, model.Purpose());
        copy.SetProvenance(part);
        if (model.ItemProperties().has_value()) {
            copy.SetItemProperties(*model.ItemProperties());
        }
        if (!changed.Add(std::move(copy))) return false;
    }
    *models = std::move(changed);
    return true;
}
