#ifndef TMNF_TRACKMANIA_RACE_H
#define TMNF_TRACKMANIA_RACE_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "engine/core/engine_types.h"
#include "engine/game/game_ctn_block.h"
#include "engine/game/game_ctn_types.h"
#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/game/replay_checkpoint_trigger.h"
#include "engine/game/trackmania_player.h"
#include "engine/scene/scene_mobil.h"
#include "engine/scene/scene_vehicle_car.h"
class ReplayStaticCorpus;
class ReplayStaticCorpusCollection;

struct ReplayRaceProgress {
    u32 installedTriggerCount = 0u;
    u32 preparedEventCount = 0u;
    u32 checkpointCount = 0u;
    u32 finishCount = 0u;
    u32 freewheelClearCount = 0u;
    u32 lastBlockRole = 0u;
    u32 lastPrepareTimeMs = 0u;
    u32 lastAcceptedBlockId = 0u;
    u32 lastContactBlockId = 0u;
    u32 currentLapCheckpointCount = 0u;
    u32 totalCheckpointEventCount = 0u;
    u32 completedLapCount = 0u;
    u32 requiredLapCount = 1u;
    u32 requiredCheckpointCount = 0u;
    bool raceCompleted = false;
    // A script gave up: the attempt is over without a finish. The game starts
    // the race again then, so what the car does afterwards counts for nothing.
    bool raceGivenUp = false;
};
// The graphics card engines hold it as it is.
static_assert(sizeof(ReplayRaceProgress) == 60u);

struct ReplayAcceptedCheckpointEvent {
    u32 checkpointSlot = 0u;
    u32 checkpointIndex = 0u;
    std::uint64_t lap = 1u;
    std::uint64_t eventIndex = 0u;
    bool finish = false;
};

enum EFigures : u32 {
    EFigures_Unknown = 0u,
};

struct ReplayStuntSimulationState {
    u32 tickTimeMs = 0u;
    u32 inputQueryTimeOffsetMs = 0u;
    bool raceStart = false;
    bool finishRace = false;
    GmIso4 vehicleLocation{};
    float forwardSpeed = 0.0f;
    float sideSpeed = 0.0f;
    bool hasWheelContact = false;
    bool hasBodyContact = false;
    float bodyContactVerticalAngle = 0.0f;
    float bodyContactHorizontalAngle = 0.0f;
    bool noGroundFrictionGuard = false;
    std::array<u32, 6u> inputLastChangeTimeMs{};
};

struct ReplayStuntEvent {
    EFigures figure = EFigures_Unknown;
    u32 degree = 0u;
    u32 score = 0u;
    float bonus = 0.0f;
    bool straightLanding = false;
    bool reverseLanding = false;
    bool masterJump = false;
    u32 chain = 0u;
};

// The last `Kept` of many entries, in order. A new one takes no other's place
// until the room behind them is used up.
template<typename Entry, std::size_t Kept>
class ReplayStuntHistory {
public:
    using Window = std::array<Entry, Kept>;

    std::size_t Size() const noexcept { return size_; }
    const Entry &operator[](std::size_t index) const noexcept {
        return entries_[first_ + index];
    }
    void Clear() noexcept { first_ = size_ = 0u; }
    void Push(const Entry &entry) noexcept {
        if (first_ + size_ == entries_.size()) {
            std::copy_n(entries_.begin() +
                                static_cast<std::ptrdiff_t>(first_ + 1u),
                        Kept - 1u, entries_.begin());
            first_ = 0u;
            size_ = Kept - 1u;
        }
        entries_[first_ + size_] = entry;
        if (size_ == Kept) {
            ++first_;
        } else {
            ++size_;
        }
    }
    void CopyTo(Window &window) const noexcept {
        const auto end = std::copy_n(
                entries_.begin() + static_cast<std::ptrdiff_t>(first_), size_,
                window.begin());
        std::fill(end, window.end(), Entry{});
    }
    void Set(const Window &window, std::size_t size) noexcept {
        first_ = 0u;
        size_ = size;
        std::copy_n(window.begin(), size, entries_.begin());
    }

private:
    std::array<Entry, Kept * 8u> entries_{};
    std::size_t first_ = 0u;
    std::size_t size_ = 0u;
};

enum class RaceWaypoint { Checkpoint, Lap, Finish };

// Told of every block that counts, before the race goes on with it.
class RaceWaypointObserver {
public:
    virtual ~RaceWaypointObserver() = default;
    virtual void OnWaypoint(RaceWaypoint waypoint, u32 raceBlockId) = 0;
};

class CTrackManiaRace : public ReplayCheckpointContactObserver {
public:
    struct ReplayStuntInputSnapshot {
        u32 tickTimeMs = 0u;
        std::array<u32, 6u> lastChangeTimeMs{};
    };

    struct RuntimeClone {
        CTrackManiaPlayer player{};
        std::vector<std::uint8_t> checkpointSlotsPassed;
        std::optional<GmIso4> playerSpawnLocation;
        std::optional<GmIso4> lastAcceptedSpawnLocation;
        bool currentSpawnLocationInitialized = false;
        u32 preparedEventTimeMs = 0u;
        EChallengePlayMode replayPlayMode = EChallengePlayMode::Race;
        u32 replayNbLaps = 1u;
        ReplayRaceProgress progress{};
        bool replayStuntsEnabled = false;
        bool replayStuntStateAvailable = false;
        u32 replayStuntsTimeLimitMs = 0u;
        u32 replayStuntsRaceStartTimeMs = 0u;
        ReplayStuntSimulationState replayStuntState{};
        std::array<ReplayStuntInputSnapshot, 32u> replayStuntInputHistory{};
        std::size_t replayStuntInputHistorySize = 0u;
        std::array<GmIso4, 20u> replayStuntLocationHistory{};
        std::size_t replayStuntLocationHistorySize = 0u;
        GmIso4 replayStuntPreviousLocation{};
        GmIso4 replayStuntTakeoffLocation{};
        GmVec3 replayStuntRotation{};
        float replayStuntLandingDirection = 0.0f;
        u32 replayStuntTakeoffTick = UINT32_MAX;
        u32 replayStuntLandingTick = UINT32_MAX;
        u32 replayStuntPreviousLandingTick = UINT32_MAX;
        u32 replayStuntChain = 0u;
        u32 replayStuntComboWindowMs = 0u;
        bool replayStuntInProgress = false;
        bool replayStuntMasterJump = false;
        bool replayStuntBadLanding = false;
        std::optional<u32> replayStuntScoreAtTimeLimit;
        std::array<u32, 39u> replayStuntFigureScores{};
        u32 stuntsScore = 0u;
        std::vector<ReplayStuntEvent> stuntEvents;
        std::vector<ReplayAcceptedCheckpointEvent> acceptedCheckpointEvents;
        std::uint64_t acceptedCheckpointEventCount = 0u;
    };
    static float s_MasterJumpFactor;
    static unsigned long s_ReverseBonus;
    static unsigned long s_TimeBonus;
    static unsigned long s_InterComboDelay;
    static unsigned long s_MinStuntTime;
    static unsigned long s_MinGrindTime;
    static unsigned long s_MaxGrindInterval;
    static float s_MaxGrindRotation;
    static float s_FigureRepeatMalus;
    static unsigned long s_FigureRepeatCompensation;
    static float s_ChainBonus1;
    static float s_ChainBonus2;
    static float s_ChainBonus3;
    static float s_ChainBonus4;
    static float s_ChainBonus5;
    static unsigned long s_StuntRespawnPenalty;

    void ResetValidationSession();
    void BindVehicle(CSceneVehicleCar *vehicle);
    void BindCheckpointCourse(
            ReplayStaticCorpusCollection *course);
    void SetCurrentTransformCheckpointFreewheelClearEnabled(bool enabled);
    void SetInitialSpawnLocation(const GmIso4 &spawnIso);
    bool HasRespawnLocation() const;
    const GmIso4 &RespawnLocation() const;
    const ReplayRaceProgress &Progress() const { return progress_; }
    bool IsOver() const {
        return progress_.raceCompleted || progress_.raceGivenUp;
    }
    void GiveUp();
    void ClearAcceptedCheckpointEvents() { acceptedCheckpointEvents_.clear(); }
    // This lap's passed checkpoint slots as bits (slot n: bit n % 32 of
    // words[n / 32]); slots beyond the words are left out.
    void PassedCheckpointSlotBits(std::uint32_t *words, std::size_t count) const {
        for (std::size_t slot = 0u;
             slot < checkpointSlotsPassed_.size() && slot / 32u < count; ++slot) {
            if (checkpointSlotsPassed_[slot] != 0u) {
                words[slot / 32u] |= 1u << (slot % 32u);
            }
        }
    }
    const std::vector<ReplayAcceptedCheckpointEvent> &AcceptedCheckpointEvents() const {
        return acceptedCheckpointEvents_;
    }

    CTrackManiaPlayer *GetPlayerFromMobil(CSceneMobil *mobil);
    CTrackManiaPlayer *GetPlayingPlayer(void);
    CGameCtnBlock *GetBlockFromCheckpointMobil(CSceneMobil *mobil);
    void InternalPrepareEvent(CTrackManiaPlayer *player);
    virtual void OnCheckpoint(CTrackManiaPlayer *player,
                              CGameCtnBlock *block);
    virtual void OnFinishLine(CTrackManiaPlayer *player,
                              CGameCtnBlock *block);
    void PrepareCheckpoints();
    void InitNbLapsAndCheckpoints(unsigned long nbLaps);
    virtual int InternalOnCheckpoint(
            unsigned long raceTime,
            unsigned long score,
            unsigned long checkpointIndex,
            unsigned long checkpointSlot,
            CTrackManiaPlayerInfo *playerInfo,
            const GmIso4 *spawnIso,
            const CSceneMobil *triggerMobil,
            int playSound);
    void SetReplayChallengePlayMode(EChallengePlayMode playMode);

    int IsReverseLanding(void);
    int IsStraightLanding(void);
    unsigned long GetTimePenalty(unsigned long timeMs);
    void UpdateStuntTime(void);
    virtual void DisplayStuntMessages(
            EFigures figure,
            unsigned long degree,
            unsigned long score,
            float bonus,
            int straightLanding,
            int reverseLanding,
            int masterJump,
            unsigned long chain);
    int IsStuntTimeOver(unsigned long tickTimeMs);
    int IsMasterJump(unsigned long startTimeMs,
                     unsigned long endTimeMs);
    void ResetStunts(void);
    void UpdateStunts(void);
    virtual void ComputeStunt(void);

    void ConfigureReplayStuntsSimulation(bool enabled,
                                         u32 timeLimitMs);
    void SetReplayStuntSimulationState(
            const ReplayStuntSimulationState &state);
    void ApplyReplayStuntTimePenalty(unsigned long overtimeMs);
    void ApplyReplayStuntRespawnPenalty();
    void ApplyReplayStuntRespawnPenalty(unsigned long tickTimeMs);
    u32 StuntsScore() const { return stuntsScore_; }
    const std::vector<ReplayStuntEvent> &StuntEvents() const {
        return stuntEvents_;
    }

    // Null for nobody. The race does not own it.
    void SetWaypointObserver(RaceWaypointObserver *observer) {
        waypointObserver_ = observer;
    }
    // A script passes a block, as if the car touched its trigger.
    void TriggerWaypoint(u32 raceBlockId);
    // Where the map has blocks that finish a lap.
    std::vector<const CHmsCorpus *> FinishBodies() const;
    // The body of the map that a contact is with, null for another.
    const ReplayStaticCorpus *FindBody(const CHmsCorpus *body) const;
    // The body of a block, null for one that has none.
    ReplayStaticCorpus *BodyOfBlock(u32 blockInstance);
    // Where the car comes back to, and where it does without a checkpoint's.
    void SetRespawnLocation(const GmIso4 &location);
    const GmIso4 &PreviousSpawnLocation() const {
        return player.Info().PreviousSpawnLocation();
    }
    void SetPreviousSpawnLocation(const GmIso4 &location) {
        player.Info().SetPreviousSpawnLocation(location);
    }

    void OnCheckpointContact(CHmsItem &item,
                             CHmsPhysicalContact &contact) override;
    // Most contacts with a trigger: the race took it when the car came in.
    bool OnlyNoteCheckpointContact(CHmsItem &item,
                                   CHmsPhysicalContact &contact) override;
    RuntimeClone CaptureRuntimeClone() const;
    void CaptureRuntimeClone(RuntimeClone &clone) const;
    // What a tick's finish estimate goes back to: all but the stunts' state of
    // a race without stunts, which nothing reads.
    void CaptureFinishTickClone(RuntimeClone &clone) const;
    bool PrepareRuntimeCloneRestore(const RuntimeClone &clone);
    void RestoreRuntimeClone(const RuntimeClone &clone) noexcept;

private:
    void CaptureStuntClone(RuntimeClone &clone) const;
    static constexpr std::size_t ReplayStuntInputHistoryCount = 32u;
    static constexpr std::size_t ReplayStuntLocationHistoryCount = 20u;

    // The race's block that the playing car touches, null for none.
    CGameCtnBlock *TouchedBlock(CHmsItem &item,
                                const CHmsPhysicalContact &contact);
    // Whether PassBlock changes more than the notes of what was touched last.
    bool PassingCounts(const CGameCtnBlock &block) const;
    void PassBlock(CGameCtnBlock &block);
    void TellWaypoint(RaceWaypoint waypoint, const CGameCtnBlock *block);
    void StoreSpawnLocation(const GmIso4 &spawnIso);
    void EnsurePreviousSpawnLocationInitialized(const GmIso4 &spawnIso);
    void ResetCheckpointSlots();
    void RecordAcceptedCheckpoint(u32 checkpointIndex, u32 checkpointSlot, bool finish);
    void ClearVehicleFreewheelState();
    void PushReplayStuntInputSnapshot();
    void PushReplayStuntVehicleLocation();

    CTrackManiaPlayer player{};
    CSceneVehicleCar *vehicle = nullptr;
    ReplayStaticCorpusCollection *checkpointCourse = nullptr;
    RaceWaypointObserver *waypointObserver_ = nullptr;
    std::vector<std::uint8_t> checkpointSlotsPassed_{};
    std::optional<GmIso4> playerSpawnLocation_;
    std::optional<GmIso4> lastAcceptedSpawnLocation_;
    bool currentSpawnLocationInitialized_ = false;
    bool currentTransformCheckpointFreewheelClearEnabled_ = false;
    u32 preparedEventTimeMs_ = 0u;
    EChallengePlayMode replayPlayMode_ = EChallengePlayMode::Race;
    u32 replayNbLaps_ = 1u;
    ReplayRaceProgress progress_{};
    std::vector<ReplayAcceptedCheckpointEvent> acceptedCheckpointEvents_;
    std::uint64_t acceptedCheckpointEventCount_ = 0u;

    bool replayStuntsEnabled_ = false;
    bool replayStuntStateAvailable_ = false;
    u32 replayStuntsTimeLimitMs_ = 0u;
    u32 replayStuntsRaceStartTimeMs_ = 0u;
    ReplayStuntSimulationState replayStuntState_{};
    ReplayStuntHistory<ReplayStuntInputSnapshot,
                       ReplayStuntInputHistoryCount> replayStuntInputHistory_;
    ReplayStuntHistory<GmIso4, ReplayStuntLocationHistoryCount>
            replayStuntLocationHistory_;
    GmIso4 replayStuntPreviousLocation_{};
    GmIso4 replayStuntTakeoffLocation_{};
    GmVec3 replayStuntRotation_{};
    float replayStuntLandingDirection_ = 0.0f;
    u32 replayStuntTakeoffTick_ = UINT32_MAX;
    u32 replayStuntLandingTick_ = UINT32_MAX;
    u32 replayStuntPreviousLandingTick_ = UINT32_MAX;
    u32 replayStuntChain_ = 0u;
    u32 replayStuntComboWindowMs_ = 0u;
    bool replayStuntInProgress_ = false;
    bool replayStuntMasterJump_ = false;
    bool replayStuntBadLanding_ = false;
    std::optional<u32> replayStuntScoreAtTimeLimit_;
    std::array<u32, 39u> replayStuntFigureScores_{};
    u32 stuntsScore_ = 0u;
    std::vector<ReplayStuntEvent> stuntEvents_;

    friend struct CTrackManiaRaceTestPeer;
};

#endif
