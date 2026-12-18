#include "engine/physics/geometry/plug_surface_material_library.h"
CPlugSurfaceMaterialLibrary::CPlugSurfaceMaterialLibrary() {
    for (u32 id = 0; id < materials_.size(); ++id) {
        CPlugMaterial *material = new CPlugMaterial();
        material->SetSurfaceMaterialId(
                static_cast<EPlugSurfaceMaterialId>(id));
        materials_[id].MwSetNod(material);
        material->MwMakeProcessLifetime();
    }
}

CPlugMaterial *CPlugSurfaceMaterialLibrary::Default(
        EPlugSurfaceMaterialId id) {
    return Default(static_cast<u32>(id));
}

CPlugMaterial *CPlugSurfaceMaterialLibrary::Default(u32 id) {
    return id < materials_.size() ? materials_[id].Get() : nullptr;
}

CPlugSurfaceMaterialLibrary &PlugSurfaceMaterials() {
    // Thread-safe one-time construction; never destroyed, so maps freed at
    // process exit still find their materials.
    static CPlugSurfaceMaterialLibrary *const library = new CPlugSurfaceMaterialLibrary();
    return *library;
}
