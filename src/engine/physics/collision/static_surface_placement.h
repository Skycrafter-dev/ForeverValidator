#pragma once

#include "engine/core/gm_types.h"
#include "engine/physics/dynamics/scaled_corpus_location.h"

struct CPlugTree;

// A tree and those that hold it, up to the body's own.
struct StaticTreePath {
    const CPlugTree *tree = nullptr;
    const StaticTreePath *parents = nullptr;

    // Turns `rotation` as all of them do, in TMUnlimiter's order: not the one
    // that places the tree.
    void Turn(GmMat3 &rotation) const;
};

// Where a static surface of a body goes whose location holds a scale: `iso` and
// `bounds` come in as the trees and the shape's own box, `geomBox`, give them
// from ScaledCorpusLocation::location. For every engine's static surfaces.
void PlaceScaledSurface(const ScaledCorpusLocation &scaled,
                        const StaticTreePath &path,
                        const GmBoxAligned &geomBox,
                        GmIso4 &iso,
                        GmBoxAligned &bounds);
