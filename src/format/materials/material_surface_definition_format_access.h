#pragma once

#include <optional>

#include "engine/game/material_definition.h"
#include "engine/game/surface_material.h"
struct MaterialSurfaceDefinitionFormatAccess {
    // Nothing for a surface id the game does not have: the engine indexes
    // its material tables with it.
    static std::optional<MaterialSurfaceDefinition> FromArchiveFlags(
            u32 flags) {
        const u32 materialId = flags & 0xffu;
        if (materialId >= EPlugSurfaceMaterialId_Count) {
            return std::nullopt;
        }
        MaterialSurfaceDefinition definition;
        definition.materialId_ =
                static_cast<EPlugSurfaceMaterialId>(materialId);
        return definition;
    }
};
