#include "engine/physics/collision/static_surface_placement.h"

#include "engine/physics/geometry/geometry_helpers.h"
#include "engine/rendering/plug_tree.h"

namespace {

bool SameSize(const GmBoxAligned &a, const GmBoxAligned &b) {
    return a.halfExtents.x == b.halfExtents.x &&
           a.halfExtents.y == b.halfExtents.y &&
           a.halfExtents.z == b.halfExtents.z;
}

}  // namespace

void StaticTreePath::Turn(GmMat3 &rotation) const {
    for (const StaticTreePath *step = this; step != nullptr;
         step = step->parents) {
        if (step->tree->HasLocalTransform()) {
            rotation.LeftMult(step->tree->LocalIso().rotation);
        }
    }
}

void PlaceScaledSurface(const ScaledCorpusLocation &scaled,
                        const StaticTreePath &path,
                        const GmBoxAligned &geomBox,
                        GmIso4 &iso,
                        GmBoxAligned &bounds) {
    const bool turns = scaled.turnsAll || !SameSize(bounds, geomBox);
    if (scaled.turnsAll) {
        iso.rotation = scaled.rotation;
        path.Turn(iso.rotation);
    } else if (turns) {
        GmMat3 trees;
        trees.SetIdentity();
        path.Turn(trees);
        iso.rotation = scaled.rotation;
        iso.rotation.LeftMult(trees);
        GmMat3 &axes = iso.rotation;
        axes.basisX = GmMath::Scale(axes.basisX, scaled.sign.x);
        axes.basisY = GmMath::Scale(axes.basisY, scaled.sign.y);
        axes.basisZ = GmMath::Scale(axes.basisZ, scaled.sign.z);
    }
    if (turns && scaled.boxesAgain) {
        bounds.SetMult(geomBox, iso);
    }
}
