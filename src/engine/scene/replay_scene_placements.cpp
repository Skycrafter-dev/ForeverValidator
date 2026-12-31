#include "engine/scene/replay_scene_placements.h"
#include <algorithm>
#include <limits>
#include <utility>
#include "engine/game/game_ctn_block.h"
#include "engine/game/game_ctn_block_info.h"
#include "engine/game/game_ctn_challenge.h"
#include "engine/game/game_ctn_app.h"
#include "engine/scene/scene_mobil.h"

namespace {

// (placements come in with ever higher ordinals)
template <class Placement>
auto FirstOfOrdinal(std::vector<Placement> &placements,
                    ReplaySceneInstallationOrdinal ordinal) {
    return std::lower_bound(
            placements.begin(), placements.end(), ordinal,
            [](const Placement &placement,
               ReplaySceneInstallationOrdinal wanted) {
                return placement.InstallationOrdinal() < wanted;
            });
}

}  // namespace

u32 ReplaySceneModelCounts::TotalWithEnvironment(
        u32 environmentModelCount) const {
    return placedBlocks + blockSubMobils + clipAssemblies + helperAssemblies +
           checkpointTriggers + pylons + environmentModelCount;
}

void ReplaySceneBlockPlacements::Clear() {
    placements_.clear();
    collisionPlacements_.clear();
    dedicatedCollisionPlacements_.clear();
    pylonPlacements_.clear();
    installationStream_.clear();
    installationsOfMobil_.clear();
    retainedLogicalStartPlacements_.clear();
    nextInstallationOrdinal_ = 0u;
}

void ReplaySceneBlockPlacements::SetRetainedLogicalStartPlacements(
        std::vector<ReplaySceneLogicalStartPlacement> placements) {
    retainedLogicalStartPlacements_ = std::move(placements);
    std::stable_sort(retainedLogicalStartPlacements_.begin(),
                     retainedLogicalStartPlacements_.end(),
                     [](const ReplaySceneLogicalStartPlacement &left,
                        const ReplaySceneLogicalStartPlacement &right) {
                         return left.authoredOrdinal < right.authoredOrdinal;
                     });
}

void ReplaySceneBlockPlacements::AppendBlockMobil(
        const CGameCtnBlock &block) {
    AppendBlock(block, nextInstallationOrdinal_++);
}

void ReplaySceneBlockPlacements::AppendPylonMobil(
        CSceneMobil &mobil,
        const GmIso4 &worldIso) {
    const ReplaySceneInstallationOrdinal ordinal =
            nextInstallationOrdinal_++;
    ReplayScenePylonPlacement placement(mobil, worldIso, ordinal);
    pylonPlacements_.push_back(placement);
    AppendToStream(ReplaySceneInstallation(std::move(placement)), {&mobil});
}

void ReplaySceneBlockPlacements::AppendToStream(
        ReplaySceneInstallation installation,
        const std::unordered_set<const CSceneMobil *> &mobils) {
    for (const CSceneMobil *mobil : mobils) {
        if (mobil != nullptr) {
            installationsOfMobil_[mobil].push_back(installationStream_.size());
        }
    }
    installationStream_.push_back(std::move(installation));
}

void ReplaySceneBlockPlacements::AppendBlock(
        const CGameCtnBlock &block,
        ReplaySceneInstallationOrdinal ordinal) {
    const CGameCtnBlockInfo *blockInfo = block.BlockInfoRef();
    if (blockInfo == nullptr) {
        return;
    }
    ReplaySceneBlockPlacement placement(
            block, block.PlacedLocation(), ordinal);
    const bool hasPublic = placement.HasPublicSceneRepresentation();
    const bool hasDedicated =
            placement.HasDedicatedCollisionRepresentation();
    if (!hasPublic && !hasDedicated) {
        return;
    }

    collisionPlacements_.push_back(placement);
    if (hasPublic) {
        placements_.push_back(placement);
    }
    if (hasDedicated) {
        dedicatedCollisionPlacements_.push_back(placement);
    }
    std::unordered_set<const CSceneMobil *> mobils;
    placement.AddMobilsTo(&mobils);
    AppendToStream(ReplaySceneInstallation(std::move(placement)), mobils);
}

void ReplaySceneBlockPlacements::AppendLogicalStart(
        const CGameCtnBlock &block) {
    const CGameCtnBlockInfo *blockInfo = block.BlockInfoRef();
    if (blockInfo == nullptr || !::IsStartLine(blockInfo->RaceRole())) {
        return;
    }
    const bool alreadyPresent = std::any_of(
            placements_.begin(),
            placements_.end(),
            [&block](const ReplaySceneBlockPlacement &placement) {
                return &placement.Block() == &block;
    });
    if (!alreadyPresent) {
        placements_.emplace_back(
                block, block.PlacedLocation(), nextInstallationOrdinal_++);
    }
}

void ReplaySceneBlockPlacements::RemoveBlockOrdinal(
        ReplaySceneInstallationOrdinal ordinal,
        const CSceneMobil *mobil,
        bool remainsActive) {
    const auto update = [ordinal, mobil, remainsActive](
            std::vector<ReplaySceneBlockPlacement> &placements,
            bool publicView,
            bool dedicatedView) {
        for (auto placement = FirstOfOrdinal(placements, ordinal);
             placement != placements.end() &&
             placement->InstallationOrdinal() == ordinal;) {
            (void)placement->RemoveMobilFromGeneration(mobil);
            const bool hasPublic =
                    placement->HasPublicSceneRepresentation();
            const bool hasDedicated =
                    placement->HasDedicatedCollisionRepresentation();
            const bool represented = publicView
                    ? hasPublic
                    : (dedicatedView
                               ? hasDedicated
                               : hasPublic || hasDedicated);
            if (!remainsActive || !represented) {
                placement = placements.erase(placement);
            } else {
                ++placement;
            }
        }
    };
    update(placements_, true, false);
    update(collisionPlacements_, false, false);
    update(dedicatedCollisionPlacements_, false, true);
}

void ReplaySceneBlockPlacements::RemovePylonOrdinal(
        ReplaySceneInstallationOrdinal ordinal) {
    const auto first = FirstOfOrdinal(pylonPlacements_, ordinal);
    auto last = first;
    while (last != pylonPlacements_.end() &&
           last->InstallationOrdinal() == ordinal) {
        ++last;
    }
    pylonPlacements_.erase(first, last);
}

void ReplaySceneBlockPlacements::RemoveMobilFromScene(
        CSceneMobil &mobil) {
    const auto known = installationsOfMobil_.find(&mobil);
    if (known == installationsOfMobil_.end()) {
        return;
    }
    for (const std::size_t index : known->second) {
        ReplaySceneInstallation &installation = installationStream_[index];
        if (!installation.ContainsMobil(&mobil)) {
            continue;
        }
        const ReplaySceneInstallationTag tag = installation.Tag();
        const ReplaySceneInstallationOrdinal ordinal =
                installation.InstallationOrdinal();
        if (!installation.RemoveMobil(&mobil)) {
            continue;
        }
        if (tag == ReplaySceneInstallationTag::Block) {
            RemoveBlockOrdinal(
                    ordinal, &mobil, installation.IsActive());
        } else {
            RemovePylonOrdinal(ordinal);
        }
    }
}

void ReplaySceneBlockPlacements::RemoveRetiredLogicalBlock(
        const CGameCtnBlock &block) {
    placements_.erase(
            std::remove_if(
                    placements_.begin(),
                    placements_.end(),
                    [this, &block](
                            const ReplaySceneBlockPlacement &placement) {
                        if (&placement.Block() != &block) {
                            return false;
                        }
                        return std::none_of(
                                installationStream_.begin(),
                                installationStream_.end(),
                                [&placement](
                                        const ReplaySceneInstallation &entry) {
                                    return entry.InstallationOrdinal() ==
                                           placement.InstallationOrdinal();
                                });
                    }),
            placements_.end());
}

void ReplaySceneBlockPlacements::PopulateFromChallenge(
        CGameCtnChallenge &challenge) {
    Clear();
    placements_.reserve(challenge.Blocks().size());
    collisionPlacements_.reserve(challenge.Blocks().size());
    dedicatedCollisionPlacements_.reserve(challenge.Blocks().size());

    CGameCtnApp app(*this,
                    challenge,
                    challenge.CollectionSquareSize(),
                    challenge.CollectionSquareHeight());
    app.UpdateBlockMobils();
    app.AddClipsToScene();

    for (const auto &owned : challenge.Blocks()) {
        if (owned != nullptr) {
            AppendLogicalStart(*owned);
        }
    }
}

const std::vector<ReplaySceneBlockPlacement> &
ReplaySceneBlockPlacements::Placements() const {
    return placements_;
}

const std::vector<ReplaySceneBlockPlacement> &
ReplaySceneBlockPlacements::CollisionPlacements() const {
    return collisionPlacements_;
}

const std::vector<ReplaySceneBlockPlacement> &
ReplaySceneBlockPlacements::DedicatedCollisionPlacements() const {
    return dedicatedCollisionPlacements_;
}

const std::vector<ReplayScenePylonPlacement> &
ReplaySceneBlockPlacements::PylonPlacements() const {
    return pylonPlacements_;
}

const std::vector<ReplaySceneInstallation> &
ReplaySceneBlockPlacements::InstallationStream() const {
    return installationStream_;
}

bool ReplaySceneBlockPlacements::ContainsMobil(
        const CSceneMobil *mobil) const {
    const auto known = installationsOfMobil_.find(mobil);
    return known != installationsOfMobil_.end() && std::any_of(
            known->second.begin(),
            known->second.end(),
            [this, mobil](std::size_t index) {
                return installationStream_[index].IsActive() &&
                       installationStream_[index].ContainsMobil(mobil);
            });
}

ReplaySceneBlockReferences ReplaySceneBlockPlacements::BlockReferences()
        const {
    ReplaySceneBlockReferences references;
    std::unordered_set<ReplaySceneInstallationOrdinal> installedOrdinals;
    for (const ReplaySceneInstallation &installation : installationStream_) {
        installedOrdinals.insert(installation.InstallationOrdinal());
        const ReplaySceneBlockPlacement *placement =
                installation.BlockPlacement();
        if (placement != nullptr) {
            references.installed.insert(&placement->Block());
        }
    }
    for (const auto *placements :
         {&collisionPlacements_, &dedicatedCollisionPlacements_}) {
        for (const ReplaySceneBlockPlacement &placement : *placements) {
            references.installed.insert(&placement.Block());
        }
    }
    for (const ReplaySceneBlockPlacement &placement : placements_) {
        if (installedOrdinals.count(placement.InstallationOrdinal()) != 0u) {
            references.installed.insert(&placement.Block());
        } else {
            references.logicalOnly.insert(&placement.Block());
        }
    }
    return references;
}

bool ReplaySceneBlockPlacements::Empty() const {
    return collisionPlacements_.empty() && pylonPlacements_.empty();
}

ReplaySceneModelCounts ReplaySceneBlockPlacements::ModelCounts() const {
    ReplaySceneModelCounts counts;
    for (const ReplaySceneBlockPlacement &placement : placements_) {
        if (placement.IsSuppressed()) {
            continue;
        }
        if (placement.IsClip()) {
            counts.clipAssemblies +=
                    placement.ClipAssetPlacements().empty() ? 0u : 1u;
            continue;
        }
        counts.placedBlocks +=
                placement.MainAssetPlacement().has_value() ? 1u : 0u;
        counts.blockSubMobils += static_cast<u32>(
                placement.SubMobilAssetPlacements().size());
        counts.helperAssemblies +=
                placement.HelperAssetPlacements().empty() ? 0u : 1u;
        counts.checkpointTriggers +=
                placement.CheckpointTriggerAssetPlacement().has_value()
                ? 1u
                : 0u;
    }
    counts.pylons = static_cast<u32>(pylonPlacements_.size());
    return counts;
}

std::optional<GmIso4>
ReplaySceneBlockPlacements::FirstSurvivingStartLineSpawn()
        const {
    const std::vector<GmIso4> spawns = SurvivingStartLineSpawns();
    return spawns.empty() ? std::nullopt : std::make_optional(spawns.front());
}

std::optional<GmIso4>
ReplaySceneBlockPlacements::FirstRetainedLogicalStartLineSpawn() const {
    if (retainedLogicalStartPlacements_.empty()) {
        return std::nullopt;
    }
    return retainedLogicalStartPlacements_.front().spawnLocation;
}

const ReplaySceneBlockPlacement *ReplaySceneBlockPlacements::Find(
        u32 blockInstance) const {
    for (const ReplaySceneBlockPlacement &placement : placements_) {
        const auto &instance = placement.Block().BlockInstanceId();
        if (instance.has_value() && instance->Value() == blockInstance) {
            return &placement;
        }
    }
    return nullptr;
}

// The game goes through the map's list of blocks (5ac670), not through the
// order in which it puts them into the scene.
std::vector<GmIso4> ReplaySceneBlockPlacements::SurvivingStartLineSpawns()
        const {
    std::vector<const ReplaySceneBlockPlacement *> starts;
    for (const ReplaySceneBlockPlacement &placement : placements_) {
        if (placement.IsStartLine()) starts.push_back(&placement);
    }
    const auto place = [](const ReplaySceneBlockPlacement *placement) {
        const auto &instance = placement->Block().BlockInstanceId();
        return instance.has_value() ? instance->Value()
                                    : std::numeric_limits<u32>::max();
    };
    std::stable_sort(starts.begin(), starts.end(),
                     [&place](const ReplaySceneBlockPlacement *left,
                              const ReplaySceneBlockPlacement *right) {
                         return place(left) < place(right);
                     });
    std::vector<GmIso4> spawns;
    for (const ReplaySceneBlockPlacement *placement : starts) {
        spawns.push_back(placement->BlockSpawnIso());
    }
    return spawns;
}

std::vector<GmIso4> ReplaySceneBlockPlacements::StartLineSpawns() const {
    std::vector<GmIso4> spawns = SurvivingStartLineSpawns();
    if (!spawns.empty()) return spawns;
    for (const auto &placement : retainedLogicalStartPlacements_) {
        spawns.push_back(placement.spawnLocation);
    }
    return spawns;
}

std::optional<GmIso4> ReplaySceneBlockPlacements::FirstStartLineSpawn()
        const {
    const std::optional<GmIso4> surviving =
            FirstSurvivingStartLineSpawn();
    return surviving.has_value()
            ? surviving
            : FirstRetainedLogicalStartLineSpawn();
}
