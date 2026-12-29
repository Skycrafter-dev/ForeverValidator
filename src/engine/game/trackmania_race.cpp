#include "engine/game/trackmania_race.h"
#include <algorithm>
#include <limits>
#include <new>
#include <stdexcept>

#include "engine/game/game_ctn_block_info.h"
#include "engine/core/mw_cmd_buffer_core.h"
#include "engine/scene/replay_static_scene_corpuses.h"
void CTrackManiaRace::ResetValidationSession() {
    player = {};
    checkpointSlotsPassed_.clear();
    playerSpawnLocation_.reset();
    lastAcceptedSpawnLocation_.reset();
    currentSpawnLocationInitialized_ = false;
    preparedEventTimeMs_ = 0u;
    progress_ = {};
    acceptedCheckpointEvents_.clear();
    acceptedCheckpointEventCount_ = 0u;
    progress_.requiredLapCount = replayNbLaps_;
    vehicle = nullptr;
    checkpointCourse = nullptr;
    ConfigureReplayStuntsSimulation(false, 0u);
}

void CTrackManiaRace::SetReplayChallengePlayMode(
        EChallengePlayMode playMode) {
    replayPlayMode_ = playMode;
}

void CTrackManiaRace::InitNbLapsAndCheckpoints(unsigned long nbLaps) {
    replayNbLaps_ = nbLaps <= std::numeric_limits<u32>::max()
            ? static_cast<u32>(nbLaps)
            : std::numeric_limits<u32>::max();
    progress_.requiredLapCount = replayNbLaps_;
}

void CTrackManiaRace::BindVehicle(CSceneVehicleCar *vehicleForRaceEvents) {
    vehicle = vehicleForRaceEvents;
}

void CTrackManiaRace::BindCheckpointCourse(
        ReplayStaticCorpusCollection *course) {
    checkpointCourse = course;
}

void CTrackManiaRace::SetCurrentTransformCheckpointFreewheelClearEnabled(
        bool enabled) {
    currentTransformCheckpointFreewheelClearEnabled_ = enabled;
}

void CTrackManiaRace::SetInitialSpawnLocation(const GmIso4 &spawnIso) {
    player.Info().SetSpawnLoc(spawnIso, 1);
    playerSpawnLocation_ = spawnIso;
    currentSpawnLocationInitialized_ = true;
}

void CTrackManiaRace::SetRespawnLocation(const GmIso4 &location) {
    player.Info().SetSpawnLoc(location, 0);
    playerSpawnLocation_ = location;
}

bool CTrackManiaRace::HasRespawnLocation() const {
    return playerSpawnLocation_.has_value();
}

const GmIso4 &CTrackManiaRace::RespawnLocation() const {
    return player.Info().CurrentSpawnLocation();
}

CTrackManiaPlayer *CTrackManiaRace::GetPlayerFromMobil(CSceneMobil *mobil) {
    return vehicle != nullptr && mobil == static_cast<CSceneMobil *>(vehicle)
                   ? &player
                   : nullptr;
}

CTrackManiaPlayer *CTrackManiaRace::GetPlayingPlayer(void) {
    return &player;
}

CGameCtnBlock *CTrackManiaRace::GetBlockFromCheckpointMobil(CSceneMobil *mobil) {
    return mobil != nullptr ? mobil->OwningBlock() : nullptr;
}

void CTrackManiaRace::InternalPrepareEvent(CTrackManiaPlayer *eventPlayer) {
    if (eventPlayer == nullptr) {
        return;
    }

    const CMwCmdBufferCore *commandBuffer = CMwCmdBufferCore::Current();
    preparedEventTimeMs_ =
            commandBuffer != nullptr ? commandBuffer->Timer().GetTickTime() : 0ul;
    eventPlayer->Info().MarkEventPrepared();
    progress_.lastPrepareTimeMs = preparedEventTimeMs_;
    ++progress_.preparedEventCount;
}

void CTrackManiaRace::StoreSpawnLocation(const GmIso4 &spawnIso) {
    lastAcceptedSpawnLocation_ = spawnIso;
    playerSpawnLocation_ = spawnIso;
    player.Info().SetSpawnLoc(spawnIso, 0);
}

void CTrackManiaRace::EnsurePreviousSpawnLocationInitialized(
        const GmIso4 &spawnIso) {
    if (currentSpawnLocationInitialized_) {
        return;
    }
    player.Info().SetPreviousSpawnLocation(spawnIso);
    currentSpawnLocationInitialized_ = true;
}

void CTrackManiaRace::ResetCheckpointSlots() {
    std::fill(checkpointSlotsPassed_.begin(),
              checkpointSlotsPassed_.end(), 0u);
    progress_.currentLapCheckpointCount = 0u;
}

void CTrackManiaRace::OnCheckpoint(CTrackManiaPlayer *checkpointPlayer,
                                   CGameCtnBlock *checkpointBlock) {
    (void)checkpointPlayer;
    const CGameCtnBlockInfo *blockInfo =
            checkpointBlock != nullptr ? checkpointBlock->BlockInfoRef() : nullptr;
    progress_.lastBlockRole = blockInfo != nullptr
            ? static_cast<u32>(blockInfo->RaceRole())
            : 0u;
    progress_.lastContactBlockId =
            checkpointCourse != nullptr
                    ? checkpointCourse->RaceBlockIdForCheckpointBlock(checkpointBlock)
                    : 0u;
    if (currentTransformCheckpointFreewheelClearEnabled_ &&
        blockInfo != nullptr && blockInfo->RespawnUsesCurrentTransform()) {
        ClearVehicleFreewheelState();
    }
    const std::optional<u32> checkpointSlot =
            checkpointCourse != nullptr
                    ? checkpointCourse->CheckpointSlotForBlock(checkpointBlock)
                    : std::nullopt;
    if (!checkpointSlot.has_value()) {
        return;
    }

    const GmIso4 *spawnIso = checkpointCourse != nullptr
                                     ? checkpointCourse->SpawnIsoForCheckpointBlock(checkpointBlock)
                                     : nullptr;
    if (blockInfo != nullptr && blockInfo->RespawnUsesCurrentTransform()) {
        spawnIso = &player.Info().CurrentSpawnLocation();
    }
    if (InternalOnCheckpoint(
                preparedEventTimeMs_, 0u,
                progress_.currentLapCheckpointCount,
                *checkpointSlot, &player.Info(), spawnIso,
                checkpointBlock != nullptr
                        ? checkpointBlock->TriggerMobil()
                        : nullptr,
                1) == 0) {
        return;
    }
    progress_.lastAcceptedBlockId = progress_.lastContactBlockId;
    TellWaypoint(RaceWaypoint::Checkpoint, checkpointBlock);
}

void CTrackManiaRace::GiveUp() {
    if (!progress_.raceCompleted) {
        progress_.raceGivenUp = true;
    }
}

void CTrackManiaRace::OnFinishLine(CTrackManiaPlayer *finishPlayer,
                                   CGameCtnBlock *finishBlock) {
    (void)finishPlayer;
    const CGameCtnBlockInfo *blockInfo =
            finishBlock != nullptr ? finishBlock->BlockInfoRef() : nullptr;
    progress_.lastBlockRole = blockInfo != nullptr
            ? static_cast<u32>(blockInfo->RaceRole())
            : 0u;
    if (IsOver() ||
        progress_.currentLapCheckpointCount <
                progress_.requiredCheckpointCount) {
        return;
    }

    if (replayPlayMode_ == EChallengePlayMode::Shortcut) {
        TellWaypoint(RaceWaypoint::Finish, finishBlock);
        RecordAcceptedCheckpoint(progress_.requiredCheckpointCount,
                                 progress_.requiredCheckpointCount, true);
        ++progress_.finishCount;
        progress_.completedLapCount = 1u;
        progress_.raceCompleted = true;
        return;
    }

    const u32 finishSlot = progress_.requiredCheckpointCount;
    if (InternalOnCheckpoint(
                preparedEventTimeMs_, 0u, finishSlot, finishSlot,
                &player.Info(), nullptr,
                finishBlock != nullptr ? finishBlock->TriggerMobil() : nullptr,
                0) == 0) {
        return;
    }

    const bool last = progress_.requiredLapCount != 0u &&
                      progress_.completedLapCount + 1u >=
                              progress_.requiredLapCount;
    TellWaypoint(last ? RaceWaypoint::Finish : RaceWaypoint::Lap, finishBlock);
    ++progress_.finishCount;
    ++progress_.completedLapCount;
    if (last) {
        progress_.raceCompleted = true;
        return;
    }
    ResetCheckpointSlots();
}

int CTrackManiaRace::InternalOnCheckpoint(
        unsigned long raceTime,
        unsigned long score,
        unsigned long checkpointIndex,
        unsigned long checkpointSlot,
        CTrackManiaPlayerInfo *playerInfo,
        const GmIso4 *spawnIso,
        const CSceneMobil *triggerMobil,
        int playSound) {
    (void)raceTime;
    (void)score;
    (void)triggerMobil;
    (void)playSound;
    if (progress_.raceGivenUp || playerInfo == nullptr ||
        checkpointIndex >= checkpointSlotsPassed_.size() ||
        checkpointSlot >= checkpointSlotsPassed_.size()) {
        return 0;
    }
    const std::size_t slot = static_cast<std::size_t>(checkpointSlot);
    if (checkpointSlotsPassed_[slot] != 0u) {
        return 0;
    }
    // Record only accepted transitions, before mutating race state so an
    // allocation failure cannot leave an unreported acceptance behind.
    RecordAcceptedCheckpoint(static_cast<u32>(checkpointIndex), static_cast<u32>(checkpointSlot),
                             checkpointSlot == progress_.requiredCheckpointCount);
    checkpointSlotsPassed_[slot] = 1u;
    if (checkpointIndex != progress_.requiredCheckpointCount) {
        ++progress_.currentLapCheckpointCount;
        ++progress_.checkpointCount;
    }
    ++progress_.totalCheckpointEventCount;
    if (spawnIso != nullptr) {
        EnsurePreviousSpawnLocationInitialized(*spawnIso);
        StoreSpawnLocation(*spawnIso);
    } else {
        const GmIso4 &previousSpawn = playerInfo->previousSpawnIso_;
        playerInfo->SetSpawnLoc(previousSpawn, 0);
        if (currentSpawnLocationInitialized_) {
            playerSpawnLocation_ = previousSpawn;
        }
    }
    ClearVehicleFreewheelState();
    return 1;
}

void CTrackManiaRace::RecordAcceptedCheckpoint(u32 checkpointIndex, u32 checkpointSlot, bool finish) {
    if (acceptedCheckpointEventCount_ == UINT64_MAX) {
        throw std::overflow_error("accepted checkpoint event sequence exhausted");
    }
    acceptedCheckpointEvents_.push_back({checkpointSlot, checkpointIndex,
            static_cast<std::uint64_t>(progress_.completedLapCount) + 1u,
            acceptedCheckpointEventCount_ + 1u, finish});
    ++acceptedCheckpointEventCount_;
}

void CTrackManiaRace::ClearVehicleFreewheelState() {
    if (vehicle != nullptr) {
        vehicle->VehicleFreeWheelingSet(0);
    }
    ++progress_.freewheelClearCount;
}

void CTrackManiaRace::PrepareCheckpoints() {
    progress_.installedTriggerCount = checkpointCourse != nullptr
                                              ? checkpointCourse->InstallRaceTriggerHooks(*this)
                                              : 0u;
    progress_.requiredCheckpointCount = checkpointCourse != nullptr
            ? checkpointCourse->CheckpointCount()
            : 0u;
    try {
        checkpointSlotsPassed_.assign(
                static_cast<std::size_t>(
                        progress_.requiredCheckpointCount) + 1u,
                0u);
    } catch (const std::bad_alloc &) {
        checkpointSlotsPassed_.clear();
    }
}

void CTrackManiaRace::TellWaypoint(RaceWaypoint waypoint,
                                   const CGameCtnBlock *block) {
    if (waypointObserver_ != nullptr) {
        waypointObserver_->OnWaypoint(
                waypoint,
                checkpointCourse->RaceBlockIdForCheckpointBlock(block));
    }
}

std::vector<GmVec3> CTrackManiaRace::FinishPlaces() const {
    std::vector<GmVec3> places;
    const u32 count =
            checkpointCourse != nullptr ? checkpointCourse->Count() : 0u;
    for (u32 index = 0u; index < count; ++index) {
        const ReplayStaticCorpus &corpus =
                *static_cast<const ReplayStaticCorpusCollection *>(
                         checkpointCourse)->CorpusAt(index);
        if (corpus.TriggerBlock() == nullptr ||
            corpus.TriggerBlock()->BlockInfoRef() == nullptr) {
            continue;
        }
        const BlockRaceRole role =
                corpus.TriggerBlock()->BlockInfoRef()->RaceRole();
        if (role == BlockRaceRole::FinishLine ||
            role == BlockRaceRole::StartFinishLine) {
            places.push_back(corpus.Corpus().LocalLocation().translation);
        }
    }
    return places;
}

const ReplayStaticCorpus *CTrackManiaRace::FindBody(
        const CHmsCorpus *body) const {
    return checkpointCourse != nullptr ? checkpointCourse->Find(body) : nullptr;
}

ReplayStaticCorpus *CTrackManiaRace::BodyOfBlock(u32 blockInstance) {
    return checkpointCourse != nullptr
            ? checkpointCourse->MainBody(blockInstance)
            : nullptr;
}

void CTrackManiaRace::PassBlock(CGameCtnBlock &block) {
    InternalPrepareEvent(&player);
    switch (block.BlockInfoRef()->RaceRole()) {
    case BlockRaceRole::FinishLine:
    case BlockRaceRole::StartFinishLine: OnFinishLine(&player, &block); return;
    case BlockRaceRole::Checkpoint: OnCheckpoint(&player, &block); return;
    default: return;
    }
}

void CTrackManiaRace::TriggerWaypoint(u32 raceBlockId) {
    CGameCtnBlock *block = checkpointCourse != nullptr
            ? checkpointCourse->CheckpointBlock(raceBlockId)
            : nullptr;
    if (block != nullptr && block->BlockInfoRef() != nullptr) {
        PassBlock(*block);
    }
}

CGameCtnBlock *CTrackManiaRace::TouchedBlock(
        CHmsItem &item,
        const CHmsPhysicalContact &contact) {
    if (contact.peer == nullptr || contact.peer->Item() == nullptr) {
        return nullptr;
    }

    CSceneMobil *itemMobil = item.SceneMobilOwner();
    if (itemMobil == nullptr) {
        return nullptr;
    }

    CGameCtnBlock *block = GetBlockFromCheckpointMobil(itemMobil);
    if (block == nullptr || block->BlockInfoRef() == nullptr ||
        block->BlockInfoRef()->RaceRole() == BlockRaceRole::None) {
        return nullptr;
    }

    CTrackManiaPlayer *contactPlayer =
            GetPlayerFromMobil(contact.peer->Item()->SceneMobilOwner());
    if (contactPlayer == nullptr || contactPlayer != GetPlayingPlayer()) {
        return nullptr;
    }
    return block;
}

void CTrackManiaRace::OnCheckpointContact(
        CHmsItem &item,
        CHmsPhysicalContact &contact) {
    if (CGameCtnBlock *const block = TouchedBlock(item, contact)) {
        PassBlock(*block);
    }
}

bool CTrackManiaRace::PassingCounts(const CGameCtnBlock &block) const {
    const CGameCtnBlockInfo &info = *block.BlockInfoRef();
    switch (info.RaceRole()) {
    case BlockRaceRole::FinishLine:
    case BlockRaceRole::StartFinishLine:
        return !IsOver() && progress_.currentLapCheckpointCount >=
                                    progress_.requiredCheckpointCount;
    case BlockRaceRole::Checkpoint: {
        if (info.RespawnUsesCurrentTransform()) {
            return true;
        }
        const std::optional<u32> slot =
                checkpointCourse != nullptr
                        ? checkpointCourse->CheckpointSlotForBlock(&block)
                        : std::nullopt;
        return slot.has_value() && *slot < checkpointSlotsPassed_.size() &&
               checkpointSlotsPassed_[*slot] == 0u;
    }
    default:
        return false;
    }
}

bool CTrackManiaRace::OnlyNoteCheckpointContact(
        CHmsItem &item,
        CHmsPhysicalContact &contact) {
    if (CGameCtnBlock *const block = TouchedBlock(item, contact)) {
        if (PassingCounts(*block)) {
            return false;
        }
        PassBlock(*block);
    }
    return true;
}

CTrackManiaRace::RuntimeClone
CTrackManiaRace::CaptureRuntimeClone() const {
    RuntimeClone clone;
    CaptureRuntimeClone(clone);
    return clone;
}

void CTrackManiaRace::CaptureRuntimeClone(RuntimeClone &clone) const {
    CaptureFinishTickClone(clone);
    if (!replayStuntsEnabled_) {
        CaptureStuntClone(clone);
    }
}

void CTrackManiaRace::CaptureFinishTickClone(RuntimeClone &clone) const {
    clone.player = player;
    clone.checkpointSlotsPassed = checkpointSlotsPassed_;
    clone.playerSpawnLocation = playerSpawnLocation_;
    clone.lastAcceptedSpawnLocation = lastAcceptedSpawnLocation_;
    clone.currentSpawnLocationInitialized = currentSpawnLocationInitialized_;
    clone.preparedEventTimeMs = preparedEventTimeMs_;
    clone.replayPlayMode = replayPlayMode_;
    clone.replayNbLaps = replayNbLaps_;
    clone.progress = progress_;
    clone.replayStuntsEnabled = replayStuntsEnabled_;
    clone.stuntsScore = stuntsScore_;
    clone.stuntEvents = stuntEvents_;
    clone.acceptedCheckpointEvents = acceptedCheckpointEvents_;
    clone.acceptedCheckpointEventCount = acceptedCheckpointEventCount_;
    if (replayStuntsEnabled_) {
        CaptureStuntClone(clone);
    }
}

void CTrackManiaRace::CaptureStuntClone(RuntimeClone &clone) const {
    clone.replayStuntStateAvailable = replayStuntStateAvailable_;
    clone.replayStuntsTimeLimitMs = replayStuntsTimeLimitMs_;
    clone.replayStuntsRaceStartTimeMs = replayStuntsRaceStartTimeMs_;
    clone.replayStuntState = replayStuntState_;
    replayStuntInputHistory_.CopyTo(clone.replayStuntInputHistory);
    clone.replayStuntInputHistorySize = replayStuntInputHistory_.Size();
    replayStuntLocationHistory_.CopyTo(clone.replayStuntLocationHistory);
    clone.replayStuntLocationHistorySize = replayStuntLocationHistory_.Size();
    clone.replayStuntPreviousLocation = replayStuntPreviousLocation_;
    clone.replayStuntTakeoffLocation = replayStuntTakeoffLocation_;
    clone.replayStuntRotation = replayStuntRotation_;
    clone.replayStuntLandingDirection = replayStuntLandingDirection_;
    clone.replayStuntTakeoffTick = replayStuntTakeoffTick_;
    clone.replayStuntLandingTick = replayStuntLandingTick_;
    clone.replayStuntPreviousLandingTick = replayStuntPreviousLandingTick_;
    clone.replayStuntChain = replayStuntChain_;
    clone.replayStuntComboWindowMs = replayStuntComboWindowMs_;
    clone.replayStuntInProgress = replayStuntInProgress_;
    clone.replayStuntMasterJump = replayStuntMasterJump_;
    clone.replayStuntBadLanding = replayStuntBadLanding_;
    clone.replayStuntScoreAtTimeLimit = replayStuntScoreAtTimeLimit_;
    clone.replayStuntFigureScores = replayStuntFigureScores_;
}

bool CTrackManiaRace::PrepareRuntimeCloneRestore(
        const RuntimeClone &clone) {
    if (clone.checkpointSlotsPassed.size() !=
            checkpointSlotsPassed_.size()) {
        return false;
    }
    try {
        checkpointSlotsPassed_.reserve(clone.checkpointSlotsPassed.size());
        stuntEvents_.reserve(clone.stuntEvents.size());
        acceptedCheckpointEvents_.reserve(clone.acceptedCheckpointEvents.size());
        return clone.replayStuntInputHistorySize <=
                       ReplayStuntInputHistoryCount &&
               clone.replayStuntLocationHistorySize <=
                       ReplayStuntLocationHistoryCount;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

void CTrackManiaRace::RestoreRuntimeClone(
        const RuntimeClone &clone) noexcept {
    player = clone.player;
    checkpointSlotsPassed_ = clone.checkpointSlotsPassed;
    playerSpawnLocation_ = clone.playerSpawnLocation;
    lastAcceptedSpawnLocation_ = clone.lastAcceptedSpawnLocation;
    currentSpawnLocationInitialized_ = clone.currentSpawnLocationInitialized;
    preparedEventTimeMs_ = clone.preparedEventTimeMs;
    replayPlayMode_ = clone.replayPlayMode;
    replayNbLaps_ = clone.replayNbLaps;
    progress_ = clone.progress;
    acceptedCheckpointEvents_ = clone.acceptedCheckpointEvents;
    acceptedCheckpointEventCount_ = clone.acceptedCheckpointEventCount;
    replayStuntsEnabled_ = clone.replayStuntsEnabled;
    replayStuntStateAvailable_ = clone.replayStuntStateAvailable;
    replayStuntsTimeLimitMs_ = clone.replayStuntsTimeLimitMs;
    replayStuntsRaceStartTimeMs_ = clone.replayStuntsRaceStartTimeMs;
    replayStuntState_ = clone.replayStuntState;
    replayStuntInputHistory_.Set(clone.replayStuntInputHistory,
                                 clone.replayStuntInputHistorySize);
    replayStuntLocationHistory_.Set(clone.replayStuntLocationHistory,
                                    clone.replayStuntLocationHistorySize);
    replayStuntPreviousLocation_ = clone.replayStuntPreviousLocation;
    replayStuntTakeoffLocation_ = clone.replayStuntTakeoffLocation;
    replayStuntRotation_ = clone.replayStuntRotation;
    replayStuntLandingDirection_ = clone.replayStuntLandingDirection;
    replayStuntTakeoffTick_ = clone.replayStuntTakeoffTick;
    replayStuntLandingTick_ = clone.replayStuntLandingTick;
    replayStuntPreviousLandingTick_ = clone.replayStuntPreviousLandingTick;
    replayStuntChain_ = clone.replayStuntChain;
    replayStuntComboWindowMs_ = clone.replayStuntComboWindowMs;
    replayStuntInProgress_ = clone.replayStuntInProgress;
    replayStuntMasterJump_ = clone.replayStuntMasterJump;
    replayStuntBadLanding_ = clone.replayStuntBadLanding;
    replayStuntScoreAtTimeLimit_ = clone.replayStuntScoreAtTimeLimit;
    replayStuntFigureScores_ = clone.replayStuntFigureScores;
    stuntsScore_ = clone.stuntsScore;
    stuntEvents_ = clone.stuntEvents;
}
