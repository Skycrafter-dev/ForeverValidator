#pragma once

#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/game/replay_checkpoint_trigger.h"
#include "engine/scene/static_scene_model.h"
class CGameCtnBlock;
class ReplaySceneBlockPlacements;

// The surfaces in a tree, and how many of them collide.
struct CollidingSurfaces {
    u32 all = 0u;
    u32 count = 0u;
};
CollidingSurfaces CountCollidingSurfaces(const CPlugTree &tree);
// For every surface in the tree. Returns whether there is one.
bool SetSurfaceCollision(CPlugTree &tree, bool enabled);

class ReplayStaticCorpusBody {
public:
    bool ConstructStaticMobil(const StaticSolidPrototype &prototype,
                              const GmIso4 &worldIso);
    bool OwnsTreeInAncestry(const CPlugTree *tree) const;
    void MarkCollisionTreeAsTrigger();

    CHmsItem &Item();
    const CHmsItem &Item() const;
    CHmsCorpus &Corpus();
    const CHmsCorpus &Corpus() const;
    CPlugTree *CollisionTree() const;

private:
    CHmsItem item;
    CHmsCorpus corpus;
};

class ReplayStaticCorpus {
public:
    ReplayStaticCorpus() = default;
    ~ReplayStaticCorpus();

    bool Configure(const StaticSceneModel &model,
                   u32 installationOrder = 0u);
    void InstallIntoZone(CHmsCollisionManager::SZone &zone);
    void DetachFromWorld();
    u32 InstallRaceTriggerHook(ReplayCheckpointContactObserver &observer);
    const GmIso4 *SpawnIsoForCheckpointBlock(
            const CGameCtnBlock *block) const;
    u32 RaceBlockIdForCheckpointBlock(const CGameCtnBlock *block) const;
    bool IsCheckpoint() const;
    CGameCtnBlock *CheckpointBlock(u32 raceBlockId);
    const CGameCtnBlock *TriggerBlock() const;
    bool OwnsTreeInAncestry(const CPlugTree *tree) const;
    bool IsRaceTriggerMobil() const;
    u32 InstallationOrder() const;
    // The placement it belongs to; nothing for what the game adds itself.
    std::optional<u32> BlockInstance() const { return blockInstance_; }
    StaticScenePurpose Purpose() const;
    const CHmsItem &Item() const;
    const CHmsCorpus &Corpus() const;
    // Whether the body leaves its place during a race.
    bool Moves() const;
    // Puts it where it is when the blocks' clock shows this time.
    void MoveTo(u32 clockMs);

    // The body that a script of TMUnlimiter reaches through its block: the
    // block's own, without its trigger and the parts that hang on it.
    bool IsMainBody() const;
    // Lets every surface of the body collide, or none.
    void SetCollision(bool enabled);
    bool CollisionCanReturn() const { return collisionCanReturn_; }
    // Only of a block whose map lets scripts move it; null puts it back to
    // where it is without them.
    void SetLocation(const GmIso4 *location);

private:
    ReplayStaticCorpusBody body_;
    std::optional<TMUnlimiterMover> mover_;
    bool collisionCanReturn_ = false;
    std::vector<tmunlimiter_motion::Key> motionKeys_;
    u32 clockMs_ = 0u;  // of the last MoveTo
    CGameCtnReplayCheckpointTrigger checkpointTrigger;
    StaticScenePurpose purpose = StaticScenePurpose::PlacedBlock;
    std::optional<
            CGameCtnReplayCheckpointTrigger::RaceCheckpointIdentity>
            checkpointIdentity;
    std::optional<GmIso4> checkpointSpawnIso;
    u32 installationOrder_ = 0u;
    std::optional<u32> blockInstance_;
    u32 component_ = 0u;
};

enum class ReplayStaticCorpusModelSelection {
    All,
    ExcludeDedicatedInitialCollision,
    DedicatedInitialCollisionOnly,
};

class ReplayStaticCorpusCollection {
public:
    void Clear();
    bool BuildFromModels(
            const StaticSceneModelCollection &models,
            ReplayStaticCorpusModelSelection selection =
                    ReplayStaticCorpusModelSelection::All);
    bool InstallIntoZone(
            CHmsCollisionManager::SZone &zone);

    u32 Count() const;
    const GmIso4 *SpawnIsoForCheckpointBlock(
            const CGameCtnBlock *block) const;
    u32 RaceBlockIdForCheckpointBlock(const CGameCtnBlock *block) const;
    u32 CheckpointCount() const;
    // Null for a body that is none of these.
    const ReplayStaticCorpus *Find(const CHmsCorpus *body) const;
    // Null for a block that is neither a checkpoint nor a finish.
    CGameCtnBlock *CheckpointBlock(u32 raceBlockId);
    std::optional<u32> CheckpointSlotForBlock(
            const CGameCtnBlock *block) const;
    u32 InstallRaceTriggerHooks(ReplayCheckpointContactObserver &observer);
    ReplayStaticCorpus *CorpusAt(u32 index);
    const ReplayStaticCorpus *CorpusAt(u32 index) const;
    void MoveTo(u32 clockMs);
    // Gives the bodies that have no collision but can get it back theirs, or
    // takes it again. The zone only knows the surfaces that collide while it
    // takes them in.
    void LetCollide(bool all);
    // Null without one. The number is the block's among those of the map.
    ReplayStaticCorpus *MainBody(u32 blockInstance);

private:
    std::vector<std::unique_ptr<ReplayStaticCorpus>> corpuses;
    // Filled by the first MainBody().
    std::unordered_map<u32, ReplayStaticCorpus *> mainBodies_;
    // Filled by the first Find().
    mutable std::unordered_map<const CHmsCorpus *, const ReplayStaticCorpus *>
            byBody_;
    // Those that move.
    std::vector<ReplayStaticCorpus *> moving_;
    // What a race asks about a trigger's block, on every contact with it.
    // Filled as the triggers get their blocks.
    struct TriggerBlock {
        u32 raceBlockId = 0u;
        std::optional<u32> checkpointSlot;
        const GmIso4 *spawnIso = nullptr;
    };
    std::unordered_map<const CGameCtnBlock *, TriggerBlock> triggerBlocks_;
};

class ReplayDedicatedCollisionCorpusCollection {
public:
    void Clear();
    bool BuildFromModels(const StaticSceneModelCollection &models);
    u32 Count() const;
    ReplayStaticCorpus *CorpusAt(u32 index);
    const ReplayStaticCorpus *CorpusAt(u32 index) const;
    void MoveTo(u32 clockMs) { corpuses_.MoveTo(clockMs); }
    void LetCollide(bool all);

private:
    ReplayStaticCorpusCollection corpuses_;
};

bool InstallReplaySceneCollisionCorpuses(
        ReplayStaticCorpusCollection &staticCorpuses,
        ReplayDedicatedCollisionCorpusCollection &dedicatedCorpuses,
        CHmsCollisionManager::SZone &zone);

bool AppendBlockPlacementModels(
        const ReplaySceneBlockPlacements &placements,
        StaticSceneModelCollection &models);
