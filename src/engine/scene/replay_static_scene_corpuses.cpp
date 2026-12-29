#include "engine/scene/replay_static_scene_corpuses.h"
#include "engine/game/game_ctn_block.h"
#include "engine/scene/scene_mobil.h"
#include "engine/scene/tmunlimiter_motion.h"
#include <new>
bool ReplayStaticCorpusBody::ConstructStaticMobil(
        const StaticSolidPrototype &prototype,
        const GmIso4 &worldIso) {
    CMwNodRef<CPlugSolid> solid = prototype.CreateInstance();
    if (solid.Get() == nullptr || solid->CollisionTree() == nullptr) {
        return false;
    }
    item.SetSolid(solid.Get());
    corpus.SetDynamics(nullptr);
    corpus.SetItem(&item);
    corpus.SetLocation(worldIso);
    return true;
}
bool ReplayStaticCorpusBody::OwnsTreeInAncestry(
        const CPlugTree *tree) const {
    return tree != nullptr && tree == CollisionTree();
}

void ReplayStaticCorpusBody::MarkCollisionTreeAsTrigger() {
    if (CPlugTree *tree = CollisionTree()) {
        tree->SetCollisionEnabled(true);
    }
}

CHmsItem &ReplayStaticCorpusBody::Item() {
    return item;
}

const CHmsItem &ReplayStaticCorpusBody::Item() const {
    return item;
}

CHmsCorpus &ReplayStaticCorpusBody::Corpus() {
    return corpus;
}

const CHmsCorpus &ReplayStaticCorpusBody::Corpus() const {
    return corpus;
}

CPlugTree *ReplayStaticCorpusBody::CollisionTree() const {
    return item.Solid() != nullptr ? item.Solid()->CollisionTree() : nullptr;
}

ReplayStaticCorpus::~ReplayStaticCorpus() {
    DetachFromWorld();
}

bool ReplayStaticCorpus::Configure(
        const StaticSceneModel &model,
        u32 installationOrder) {
    if (!body_.ConstructStaticMobil(model.Prototype(), model.WorldIso())) {
        return false;
    }
    body_.Corpus().SetForwardLength(model.ForwardLength());
    body_.Corpus().SetScaledLocation(model.ScaledLocation());
    purpose = model.Purpose();
    installationOrder_ = installationOrder;
    blockInstance_ = model.Provenance().blockInstanceId;
    component_ = model.Provenance().componentIndex;
    if (model.ItemProperties().has_value()) {
        body_.Item().SetProperties(*model.ItemProperties());
        if (purpose == StaticScenePurpose::CheckpointTrigger) {
            body_.Item().SetIsCollisionStatic(1);
        }
    } else {
        body_.Item().ApplyBlockMobilDefaults();
    }
    collisionCanReturn_ = model.CollisionCanReturn();
    mover_ = model.Mover();
    if (mover_.has_value()) {
        motionKeys_ = TMUnlimiterMotionKeys(*mover_->motion);
        body_.Item().SetIsCollisionStatic(0);
    }
    checkpointIdentity = model.CheckpointIdentity();
    checkpointSpawnIso = model.CheckpointSpawnIso();
    return true;
}

void ReplayStaticCorpus::InstallIntoZone(
        CHmsCollisionManager::SZone &zone) {
    zone.AddCorpus(&body_.Corpus());
}

bool ReplayStaticCorpus::Moves() const {
    return mover_.has_value() && !mover_->motion->keys.empty();
}

void ReplayStaticCorpus::MoveTo(u32 clockMs) {
    clockMs_ = clockMs;
    body_.Corpus().SetLocation(TMUnlimiterMovedLocation(
            motionKeys_, mover_->motion->wave, mover_->blockLocation,
            clockMs));
}

bool ReplayStaticCorpus::IsMainBody() const {
    return blockInstance_.has_value() && component_ == 0u &&
           (purpose == StaticScenePurpose::PlacedBlock ||
            purpose == StaticScenePurpose::Clip);
}

bool SetSurfaceCollision(CPlugTree &tree, bool enabled) {
    // Every tree above a surface follows it.
    bool any = tree.Surface() != nullptr;
    for (u32 index = 0u; index < tree.GetChildCount(); ++index) {
        if (CPlugTree *child = tree.GetChild(index)) {
            any = SetSurfaceCollision(*child, enabled) || any;
        }
    }
    if (any) tree.SetCollisionEnabled(enabled);
    return any;
}

CollidingSurfaces CountCollidingSurfaces(const CPlugTree &tree) {
    CollidingSurfaces surfaces;
    if (tree.Surface() != nullptr) {
        surfaces.all = 1u;
        surfaces.count = tree.AllowsSurfaceCollision() ? 1u : 0u;
    }
    for (u32 index = 0u; index < tree.GetChildCount(); ++index) {
        if (const CPlugTree *child = tree.GetChild(index)) {
            const CollidingSurfaces below = CountCollidingSurfaces(*child);
            surfaces.all += below.all;
            surfaces.count += below.count;
        }
    }
    return surfaces;
}

void ReplayStaticCorpus::SetCollision(bool enabled) {
    CPlugTree *tree = body_.CollisionTree();
    if (tree != nullptr && (CountCollidingSurfaces(*tree).count != 0u) != enabled) {
        SetSurfaceCollision(*tree, enabled);
        if (CHmsCollisionManager::SZone *zone =
                    body_.Corpus().RegisteredCollisionManagerZone()) {
            zone->NoteBodiesChanged();
        }
    }
}

void ReplayStaticCorpus::SetLocation(const GmIso4 *location) {
    if (!mover_.has_value()) return;
    if (location == nullptr && Moves()) {
        MoveTo(clockMs_);
    } else {
        body_.Corpus().SetLocation(location != nullptr
                                           ? *location
                                           : mover_->blockLocation);
    }
}

void ReplayStaticCorpus::DetachFromWorld() {
    body_.Corpus().DetachFromWorld();
    body_.Item().SetSolid(nullptr);
}

bool ReplayStaticCorpus::IsRaceTriggerMobil() const {
    return purpose == StaticScenePurpose::CheckpointTrigger;
}

u32 ReplayStaticCorpus::InstallationOrder() const {
    return installationOrder_;
}

StaticScenePurpose ReplayStaticCorpus::Purpose() const {
    return purpose;
}

const CHmsItem &ReplayStaticCorpus::Item() const {
    return body_.Item();
}

const CHmsCorpus &ReplayStaticCorpus::Corpus() const {
    return body_.Corpus();
}

u32 ReplayStaticCorpus::InstallRaceTriggerHook(
        ReplayCheckpointContactObserver &observer) {
    if (!IsRaceTriggerMobil() || !checkpointIdentity.has_value()) {
        return 0u;
    }
    checkpointTrigger.PrepareOwner(*checkpointIdentity, observer);
    CHmsItem &item = body_.Item();
    CSceneMobil *owner = checkpointTrigger.MobilOwner();
    const bool alreadyInstalled = item.SceneMobilOwner() == owner;
    if (owner != nullptr) {
        owner->AttachTriggerPhysicsItem(item);
    }
    body_.MarkCollisionTreeAsTrigger();
    return alreadyInstalled ? 0u : 1u;
}

const GmIso4 *
ReplayStaticCorpus::SpawnIsoForCheckpointBlock(
        const CGameCtnBlock *block) const {
    return checkpointSpawnIso.has_value() &&
                   checkpointTrigger.OwnsBlock(block)
            ? &*checkpointSpawnIso
            : nullptr;
}

u32 ReplayStaticCorpus::RaceBlockIdForCheckpointBlock(
        const CGameCtnBlock *block) const {
    return checkpointTrigger.OwnsBlock(block)
            ? checkpointTrigger.Identity().raceBlockId
            : 0u;
}

CGameCtnBlock *ReplayStaticCorpus::CheckpointBlock(u32 raceBlockId) {
    return IsRaceTriggerMobil() && checkpointIdentity.has_value() &&
                   checkpointIdentity->raceBlockId == raceBlockId
            ? checkpointTrigger.BlockOwner()
            : nullptr;
}

bool ReplayStaticCorpus::IsCheckpoint() const {
    return checkpointIdentity.has_value() &&
           checkpointIdentity->raceRole == BlockRaceRole::Checkpoint;
}

const CGameCtnBlock *ReplayStaticCorpus::TriggerBlock() const {
    return checkpointTrigger.BlockOwner();
}

bool ReplayStaticCorpus::OwnsTreeInAncestry(
        const CPlugTree *tree) const {
    return body_.OwnsTreeInAncestry(tree);
}

void ReplayStaticCorpusCollection::Clear() {
    moving_.clear();
    mainBodies_.clear();
    byBody_.clear();
    triggerBlocks_.clear();
    corpuses.clear();
}

bool ReplayStaticCorpusCollection::BuildFromModels(
        const StaticSceneModelCollection &models,
        ReplayStaticCorpusModelSelection selection) {
    Clear();
    try {
        corpuses.reserve(models.Models().size());
        for (u32 modelIndex = 0u;
             modelIndex < models.Models().size();
             ++modelIndex) {
            const StaticSceneModel &model = models.Models()[modelIndex];
            const bool dedicated = model.Purpose() ==
                    StaticScenePurpose::DedicatedInitialCollision;
            if ((selection == ReplayStaticCorpusModelSelection::
                                      ExcludeDedicatedInitialCollision &&
                 dedicated) ||
                (selection == ReplayStaticCorpusModelSelection::
                                      DedicatedInitialCollisionOnly &&
                 !dedicated)) {
                continue;
            }
            auto corpus =
                    std::make_unique<ReplayStaticCorpus>();
            if (!corpus->Configure(model, modelIndex)) {
                Clear();
                return false;
            }
            if (corpus->Moves()) moving_.push_back(corpus.get());
            corpuses.push_back(std::move(corpus));
        }
    } catch (const std::bad_alloc &) {
        Clear();
        return false;
    }
    return true;
}

bool ReplayStaticCorpusCollection::
        InstallIntoZone(CHmsCollisionManager::SZone &zone) {
    for (const std::unique_ptr<ReplayStaticCorpus> &corpus :
         corpuses) {
        corpus->InstallIntoZone(zone);
    }
    LetCollide(true);
    zone.UpdateStaticCollisionTrees();
    LetCollide(false);
    return true;
}

void ReplayStaticCorpusCollection::LetCollide(bool all) {
    for (const std::unique_ptr<ReplayStaticCorpus> &corpus : corpuses) {
        if (corpus->CollisionCanReturn()) corpus->SetCollision(all);
    }
}

void ReplayStaticCorpusCollection::MoveTo(u32 clockMs) {
    for (ReplayStaticCorpus *corpus : moving_) {
        corpus->MoveTo(clockMs);
    }
}

ReplayStaticCorpus *ReplayStaticCorpusCollection::MainBody(
        u32 blockInstance) {
    if (mainBodies_.empty()) {
        for (const std::unique_ptr<ReplayStaticCorpus> &corpus : corpuses) {
            if (corpus->IsMainBody()) {
                mainBodies_.emplace(*corpus->BlockInstance(), corpus.get());
            }
        }
    }
    const auto found = mainBodies_.find(blockInstance);
    return found != mainBodies_.end() ? found->second : nullptr;
}

u32 ReplayStaticCorpusCollection::Count() const {
    return static_cast<u32>(corpuses.size());
}

const GmIso4 *
ReplayStaticCorpusCollection::SpawnIsoForCheckpointBlock(
        const CGameCtnBlock *block) const {
    const auto found = triggerBlocks_.find(block);
    return found != triggerBlocks_.end() ? found->second.spawnIso : nullptr;
}

u32 ReplayStaticCorpusCollection::RaceBlockIdForCheckpointBlock(
        const CGameCtnBlock *block) const {
    const auto found = triggerBlocks_.find(block);
    return found != triggerBlocks_.end() ? found->second.raceBlockId : 0u;
}

u32 ReplayStaticCorpusCollection::CheckpointCount() const {
    u32 count = 0u;
    for (const std::unique_ptr<ReplayStaticCorpus> &corpus : corpuses) {
        count += corpus->IsCheckpoint() ? 1u : 0u;
    }
    return count;
}

const ReplayStaticCorpus *ReplayStaticCorpusCollection::Find(
        const CHmsCorpus *body) const {
    if (byBody_.empty()) {
        for (const std::unique_ptr<ReplayStaticCorpus> &corpus : corpuses) {
            byBody_.emplace(&corpus->Corpus(), corpus.get());
        }
    }
    const auto found = byBody_.find(body);
    return found != byBody_.end() ? found->second : nullptr;
}

CGameCtnBlock *ReplayStaticCorpusCollection::CheckpointBlock(
        u32 raceBlockId) {
    for (const std::unique_ptr<ReplayStaticCorpus> &corpus : corpuses) {
        if (CGameCtnBlock *block = corpus->CheckpointBlock(raceBlockId)) {
            return block;
        }
    }
    return nullptr;
}

std::optional<u32>
ReplayStaticCorpusCollection::CheckpointSlotForBlock(
        const CGameCtnBlock *block) const {
    const auto found = triggerBlocks_.find(block);
    return found != triggerBlocks_.end() ? found->second.checkpointSlot
                                         : std::nullopt;
}

u32 ReplayStaticCorpusCollection::InstallRaceTriggerHooks(
        ReplayCheckpointContactObserver &observer) {
    u32 installed = 0u;
    u32 checkpointSlot = 0u;
    triggerBlocks_.clear();
    for (const std::unique_ptr<ReplayStaticCorpus> &corpus :
         corpuses) {
        installed += corpus->InstallRaceTriggerHook(observer);
        if (const CGameCtnBlock *block = corpus->TriggerBlock()) {
            TriggerBlock &facts = triggerBlocks_[block];
            // The first trigger of a block that has an answer gives it.
            if (facts.raceBlockId == 0u) {
                facts.raceBlockId =
                        corpus->RaceBlockIdForCheckpointBlock(block);
            }
            if (facts.spawnIso == nullptr) {
                facts.spawnIso = corpus->SpawnIsoForCheckpointBlock(block);
            }
            if (corpus->IsCheckpoint() && !facts.checkpointSlot) {
                facts.checkpointSlot = checkpointSlot;
            }
        }
        if (corpus->IsCheckpoint()) ++checkpointSlot;
    }
    return installed;
}

ReplayStaticCorpus *ReplayStaticCorpusCollection::CorpusAt(u32 index) {
    return index < corpuses.size() ? corpuses[index].get() : nullptr;
}

const ReplayStaticCorpus *ReplayStaticCorpusCollection::CorpusAt(
        u32 index) const {
    return index < corpuses.size() ? corpuses[index].get() : nullptr;
}

void ReplayDedicatedCollisionCorpusCollection::Clear() {
    corpuses_.Clear();
}

bool ReplayDedicatedCollisionCorpusCollection::BuildFromModels(
        const StaticSceneModelCollection &models) {
    return corpuses_.BuildFromModels(
            models,
            ReplayStaticCorpusModelSelection::
                    DedicatedInitialCollisionOnly);
}

u32 ReplayDedicatedCollisionCorpusCollection::Count() const {
    return corpuses_.Count();
}

void ReplayDedicatedCollisionCorpusCollection::LetCollide(bool all) {
    corpuses_.LetCollide(all);
}

ReplayStaticCorpus *ReplayDedicatedCollisionCorpusCollection::CorpusAt(
        u32 index) {
    return corpuses_.CorpusAt(index);
}

const ReplayStaticCorpus *
ReplayDedicatedCollisionCorpusCollection::CorpusAt(u32 index) const {
    return corpuses_.CorpusAt(index);
}

bool InstallReplaySceneCollisionCorpuses(
        ReplayStaticCorpusCollection &staticCorpuses,
        ReplayDedicatedCollisionCorpusCollection &dedicatedCorpuses,
        CHmsCollisionManager::SZone &zone) {
    u32 staticIndex = 0u;
    u32 dedicatedIndex = 0u;
    while (staticIndex < staticCorpuses.Count() ||
           dedicatedIndex < dedicatedCorpuses.Count()) {
        ReplayStaticCorpus *stationary =
                staticCorpuses.CorpusAt(staticIndex);
        ReplayStaticCorpus *dedicated =
                dedicatedCorpuses.CorpusAt(dedicatedIndex);
        if (dedicated == nullptr ||
            (stationary != nullptr &&
             stationary->InstallationOrder() <
                     dedicated->InstallationOrder())) {
            stationary->InstallIntoZone(zone);
            ++staticIndex;
        } else {
            dedicated->InstallIntoZone(zone);
            ++dedicatedIndex;
        }
    }
    staticCorpuses.LetCollide(true);
    dedicatedCorpuses.LetCollide(true);
    zone.UpdateStaticCollisionTrees();
    staticCorpuses.LetCollide(false);
    dedicatedCorpuses.LetCollide(false);
    return true;
}
