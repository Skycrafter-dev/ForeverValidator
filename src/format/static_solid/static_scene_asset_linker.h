#pragma once

class CGameCtnReplayArchiveStaticModelCollection;
class ReplaySceneBlockPlacements;
class StaticSolidArchiveLoadSession;
class StaticSceneModelCollection;
class StaticSolidArchiveAssembler;
class StaticSolidArchiveReferenceCatalog;

// Gives the solids of the loaded archives to the blocks and pylons they are for.
bool LinkStaticSceneAssets(
        StaticSolidArchiveLoadSession &payloads,
        StaticSolidArchiveAssembler &archive,
        CGameCtnReplayArchiveStaticModelCollection &archiveModels,
        const ReplaySceneBlockPlacements &placements,
        const StaticSolidArchiveReferenceCatalog &references);

bool BuildStaticSceneFromArchive(
        StaticSolidArchiveLoadSession &payloads,
        CGameCtnReplayArchiveStaticModelCollection &archiveModels,
        const ReplaySceneBlockPlacements &placements,
        StaticSceneModelCollection &models);
