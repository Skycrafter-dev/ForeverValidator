#pragma once

#include <array>

#include "engine/core/cmw_nod.h"
#include "engine/rendering/plug_material.h"
// The default surface materials, one per surface id, shared by every map the
// process loads on any thread: created once (PlugSurfaceMaterials), never freed.
class CPlugSurfaceMaterialLibrary {
public:
    CPlugSurfaceMaterialLibrary();
    CPlugMaterial *Default(EPlugSurfaceMaterialId id);
    CPlugMaterial *Default(u32 id);

private:
    std::array<CMwNodRef<CPlugMaterial>, EPlugSurfaceMaterialId_Count>
            materials_;
};

CPlugSurfaceMaterialLibrary &PlugSurfaceMaterials();
