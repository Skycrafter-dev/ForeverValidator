#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/physics/dynamics/scaled_corpus_location.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/game/replay_checkpoint_trigger.h"
#include "engine/game/tmunlimiter_map.h"
#include "engine/resources/static_solid_asset.h"
#include "engine/scene/tmunlimiter_motion.h"
enum class StaticScenePurpose {
    Environment,
    PlacedBlock,
    SubMobil,
    Clip,
    Helper,
    CheckpointTrigger,
    DedicatedInitialCollision,
    Pylon,
    Decoration,
    Terrain,
    Generated,
};

struct StaticSceneProvenance {
    std::string blockName;
    std::string collection;
    std::string descriptorPath;
    std::string sceneObjectId;
    std::optional<std::uint64_t> placementIdentity;
    std::optional<std::uint32_t> blockInstanceId;
    std::optional<std::uint32_t> variant;
    std::uint32_t componentIndex = 0u;
    // For a part of the decoration: which one of its scene it is.
    std::optional<std::uint32_t> decorationPart;
    bool authored = false;
};

class StaticSceneModel {
public:
    StaticSceneModel(StaticSolidPrototype prototype,
                     const GmIso4 &worldIso,
                     StaticScenePurpose purpose);

    const StaticSolidPrototype &Prototype() const;
    const GmIso4 &WorldIso() const;
    StaticScenePurpose Purpose() const;
    void SetProvenance(StaticSceneProvenance provenance);
    const StaticSceneProvenance &Provenance() const;

    void SetItemProperties(const CHmsItem::Properties &properties);
    const std::optional<CHmsItem::Properties> &ItemProperties() const;

    // The length of the model's forward axis, which boosts are measured by.
    void SetForwardLength(float length);
    float ForwardLength() const;
    void SetScaledLocation(const std::optional<ScaledCorpusLocation> &scaled);
    const std::optional<ScaledCorpusLocation> &ScaledLocation() const;
    GmVec3 BoostAxis() const;
    // A model that moves leaves WorldIso() from the first step on.
    void SetMover(TMUnlimiterMover mover);
    // It has no collision now, but the race can give it back: the zone has to
    // know its surfaces.
    void SetCollisionCanReturn(bool canReturn) {
        collisionCanReturn_ = canReturn;
    }
    bool CollisionCanReturn() const { return collisionCanReturn_; }
    const std::optional<TMUnlimiterMover> &Mover() const;

    void SetCheckpoint(
            CGameCtnReplayCheckpointTrigger::RaceCheckpointIdentity identity,
            std::optional<GmIso4> spawnIso);
    const std::optional<
            CGameCtnReplayCheckpointTrigger::RaceCheckpointIdentity> &
    CheckpointIdentity() const;
    const std::optional<GmIso4> &CheckpointSpawnIso() const;

private:
    StaticSolidPrototype prototype_;
    GmIso4 worldIso_{};
    StaticScenePurpose purpose_ = StaticScenePurpose::PlacedBlock;
    StaticSceneProvenance provenance_;
    std::optional<CHmsItem::Properties> itemProperties_;
    float forwardLength_ = 1.0f;
    std::optional<ScaledCorpusLocation> scaledLocation_;
    std::optional<TMUnlimiterMover> mover_;
    bool collisionCanReturn_ = false;
    std::optional<CGameCtnReplayCheckpointTrigger::RaceCheckpointIdentity>
            checkpointIdentity_;
    std::optional<GmIso4> checkpointSpawnIso_;
};

class StaticSceneModelCollection {
public:
    void Clear();
    bool Reserve(std::size_t count);
    bool Add(StaticSceneModel model);
    const std::vector<StaticSceneModel> &Models() const;
    bool Empty() const;
    void MarkIncomplete();
    bool IsComplete() const;

private:
    std::vector<StaticSceneModel> models_;
    bool complete_ = true;
};
