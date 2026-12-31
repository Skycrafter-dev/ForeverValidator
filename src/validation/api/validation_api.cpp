#include <forevervalidator/validation.h>
#include <forevervalidator/experimental/around_walls_table.h>
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/experimental/velocity_hold.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/physics/geometry/gm_surface.h"
#include "format/custom_blocks/custom_block_assets.h"
#include "format/custom_blocks/custom_block_file.h"
#include "format/pack/block_info_catalog/installed_pack_asset_repository.h"
#include "format/pack/block_info_catalog/joined_asset_repository.h"
#include "format/assets/replay_asset_repository.h"
#include "format/pack/default_vehicle_pack_archive.h"
#include "format/pack/installed/installed_pack_key_catalog.h"
#include "format/pack/installed/plug_file_pack.h"
#include "format/pack/installed_vehicle_asset_graph.h"
#include "format/pack/replay_vehicle_source_bundle.h"
#include "format/replay/replay_file.h"
#include "format/static_solid/default_vehicle_solid_archive.h"
#include "format/static_solid/static_solid_loose_trees.h"
#include "format/vehicle_tuning/vehicle_tuning_archive.h"
#include "engine/game/game_random_sequence.h"
#include "engine/game/tmunlimiter_map_version.h"
#include "engine/resources/block_info_catalog.h"
#include "engine/scene/tmunlimiter_motion.h"
#include "engine/scene/tmunlimiter_placement.h"
#include "simulation/runtime/replay_deterministic_execution.h"
#include "simulation/runtime/replay_simulation_definition.h"
#include "simulation/runtime/replay_simulation_session.h"
#include "simulation/runtime/replay_tick_recorder.h"
#include "simulation/backends/gpu_memory_budget.h"
#include "simulation/backends/scripted_lines.h"
#include <forevervalidator/experimental/temporal_history.h>
#include <forevervalidator/experimental/trigger_zone.h>
#include "simulation/backends/simulation_backend.h"
#include "simulation/backends/twin/twin_backend.h"
#if FOREVERVALIDATOR_HAS_HIP
#include "simulation/backends/hip/hip_state_bridge.h"
#endif
#include "simulation/control/replay_control_plan.h"
#include "validation/evaluation/replay_invalid_cause.h"
#include "validation/evaluation/replay_recorded_drive.h"
#include "validation/evaluation/replay_recorded_countdown.h"
#include "validation/evaluation/replay_validation_session.h"
#include "validation/api/physics_sandbox_static_scene_test_access.h"
#include "validation/api/physics_sandbox_cuda_test_access.h"
#include "validation/api/physics_sandbox_twin_test_access.h"
#include "validation/planning/replay_asset_route.h"
#include "validation/planning/replay_challenge_map_preload.h"
#include "validation/planning/search_event_capacity.h"
#include "validation/planning/search_input_boundary.h"

namespace forevervalidator {

namespace {

struct CachedInstalledPack {
    std::string packName;
    InstalledPackImage image;
};

struct CachedPackAssets {
    std::string packName;
    std::unique_ptr<ReplayAssetRepository> repository;
};

struct CachedVehicleAssets {
    std::string packName;
    ::ReplayVehicleModel vehicleModel = ::ReplayVehicleModel::Unknown;
    InstalledVehicleAssetGraph assetGraph;
    ReplayVehicleSourceBundle vehicleSources;
};

// The blocks of a map that holds some of several environments.
struct CachedJoinedAssets {
    std::vector<std::string> packNames;  // the map's own first
    // The names that no pack has: looked for in the player's own block files.
    std::vector<std::string> customNames;
    // What the map brings along itself; null without any.
    std::shared_ptr<const TMUnlimiterEmbeddedBlocks> embedded;
    std::unique_ptr<ReplayAssetRepository> repository;
    // The textures that players drew for these blocks.
    std::vector<std::string> textures;
};

struct AssetProviders {
    AssetProvider files;
    CustomBlockProvider customBlocks;
    MapFileProvider mapFiles;
    BlockTextureCheck blockTextures;
};

// A car that triggers of the map can put in place of the player's.
struct OtherCarSources {
    std::string name;
    const ReplayVehicleSourceBundle *sources = nullptr;
};

struct PreparedAssets {
    ReplayAssetRepository *mapAssets = nullptr;
    // Set when the map holds blocks that are from other environments: only
    // TMUnlimiter builds those.
    ReplayAssetRepository *allEnvironmentAssets = nullptr;
    ReplayAssetRepository *decorationAssets = nullptr;
    const ReplayVehicleSourceBundle *vehicleSources = nullptr;
    // The name the map's triggers have for that car, if any does.
    std::string vehicleName;
    std::vector<OtherCarSources> otherCars;
    // The names of the map's blocks that are in none of them.
    std::vector<std::string> missingBlocks;
    // Of the textures of its blocks, those that the player does not have.
    std::vector<std::string> missingTextures;

    ReplayAssetRepository &MapAssets(
            const CGameCtnReplayMapInput &mapInput) const {
        return allEnvironmentAssets != nullptr &&
                               mapInput.BuiltByTMUnlimiter()
                ? *allEnvironmentAssets
                : *mapAssets;
    }
};

struct ValidationState {
    explicit ValidationState(AssetProviders value)
        : provider(std::move(value.files)),
          customBlockProvider(std::move(value.customBlocks)),
          mapFileProvider(std::move(value.mapFiles)),
          blockTextureCheck(std::move(value.blockTextures)) {}

    AssetProvider provider;
    CustomBlockProvider customBlockProvider;
    MapFileProvider mapFileProvider;
    BlockTextureCheck blockTextureCheck;
    AssetBytes packlistBytes;
    std::unique_ptr<InstalledPackKeyCatalog> packKeys;
    std::vector<std::unique_ptr<CachedInstalledPack>> installedPacks;
    std::vector<std::unique_ptr<CachedPackAssets>> assetRepositories;
    std::vector<std::unique_ptr<CachedJoinedAssets>> joinedAssets;
    std::vector<std::unique_ptr<CachedVehicleAssets>> vehicleAssets;
};

}  // namespace

struct AssetSource::Impl {
    explicit Impl(AssetProviders value) : providers(std::move(value)) {}
    AssetProviders providers;
};

namespace detail {

struct PhysicsSandboxAssetSourceAccess {
    static AssetProviders Take(AssetSource &source) {
        if (source.impl_ == nullptr) {
            return {};
        }
        AssetProviders providers = std::move(source.impl_->providers);
        source.impl_.reset();
        return providers;
    }
};

}  // namespace detail

struct ValidationContext::Impl {
    explicit Impl(AssetProviders value) : state(std::move(value)) {}
    ValidationState state;
};

namespace {

ValidationError MakeError(
        ValidationErrorCategory category,
        ValidationErrorCode code,
        ValidationStage stage,
        ValidationFailureReason reason,
        const ReplayIdentity &identity,
        const char *diagnostic) {
    ValidationError error;
    error.category = category;
    error.code = code;
    error.stage = stage;
    error.reason = reason;
    error.replay = identity;
    error.diagnostic = diagnostic == nullptr ? "" : diagnostic;
    return error;
}

ValidationError AllocationError(
        ValidationStage stage,
        const ReplayIdentity &identity,
        const char *diagnostic) {
    return MakeError(
            ValidationErrorCategory::Allocation,
            ValidationErrorCode::AllocationFailed,
            stage,
            ValidationFailureReason::AllocationFailed,
            identity,
            diagnostic);
}

bool IsCudaSupportedRoute(const ReplayAssetRoute &route) noexcept {
    return route.mapEnvironment != ReplayMapEnvironment::Unknown &&
           route.vehicleModel != ReplayVehicleModel::Unknown;
}

ValidationError CudaScopeError(
        const ReplayAssetRoute &route,
        const ReplayIdentity &identity,
        SimulationBackend backend) {
    const bool hip = backend == SimulationBackend::Hip;
    ValidationError error = MakeError(
            ValidationErrorCategory::Simulation,
            hip ? ValidationErrorCode::HipUnavailable
                : ValidationErrorCode::CudaUnavailable,
            ValidationStage::SimulationStartup,
            hip ? ValidationFailureReason::HipUnsupportedSimulationScope
                : ValidationFailureReason::CudaUnsupportedSimulationScope,
            identity,
            hip ? "HIP supports only certified map and vehicle combinations"
                : "CUDA supports only certified map and vehicle combinations");
    error.relatedAsset =
            std::string(ReplayMapEnvironmentName(route.mapEnvironment)) +
            "/" + ReplayVehicleModelName(route.vehicleModel);
    return error;
}

// The twin models Stadium maps with the StadiumCar, outside Stunts mode
// (docs/twin/design.md; Stunts is out of scope by the user's decision).
bool IsTwinSupportedRoute(const ReplayAssetRoute &route) noexcept {
    return route.mapEnvironment == route.decorationEnvironment &&
           route.mapEnvironment == ReplayMapEnvironment::Stadium &&
           route.vehicleModel == ReplayVehicleModel::StadiumCar &&
           route.validationMode != ReplayValidationMode::Stunts;
}

ValidationError TwinScopeError(
        const ReplayAssetRoute &route,
        const ReplayIdentity &identity) {
    const bool stunts = route.validationMode == ReplayValidationMode::Stunts;
    ValidationError error = MakeError(
            ValidationErrorCategory::Simulation,
            ValidationErrorCode::TwinUnavailable,
            ValidationStage::SimulationStartup,
            ValidationFailureReason::TwinUnsupportedSimulationScope,
            identity,
            stunts ? "twin: Stunts mode is not supported"
                   : "twin: only Stadium maps with the StadiumCar are supported");
    error.relatedAsset =
            std::string(ReplayMapEnvironmentName(route.mapEnvironment)) +
            "/" + ReplayVehicleModelName(route.vehicleModel) +
            (stunts ? "/Stunts" : "");
    return error;
}

// Refuses the twin before any asset is loaded when it cannot run; the
// debug delegate (TwinValidationOptions) needs only FV and always runs.
std::optional<ValidationError> TwinAvailabilityError(
        const ValidationOptions &options,
        const ReplayIdentity &identity) {
    if (options.twin.debugDelegateToOptimizedCpu) {
        return std::nullopt;
    }
    const TwinBackendDiagnostics twin = QueryTwinBackendDiagnostics();
    // Only a build without the twin refuses up front. A twin whose step is
    // still incomplete runs FV's load and prestart, the hand-off and the
    // world compile, and fails at the first tick it cannot run, with the
    // timeline's diagnostic (src/twin/fv/twin_timeline.cpp).
    if (twin.IsReady() || twin.status != TwinBackendStatus::NotCompiled) {
        return std::nullopt;
    }
    return MakeError(
            ValidationErrorCategory::Simulation,
            ValidationErrorCode::TwinUnavailable,
            ValidationStage::SimulationStartup,
            twin.status == TwinBackendStatus::NotCompiled
                    ? ValidationFailureReason::TwinNotCompiled
                    : ValidationFailureReason::TwinNotImplemented,
            identity,
            twin.diagnostic.c_str());
}

ValidationStatus ToPublicStatus(ReplayValidationStatus status) {
    switch (status) {
    case ReplayValidationStatus::Valid: return ValidationStatus::Valid;
    case ReplayValidationStatus::ValidPrefix:
        return ValidationStatus::ValidPrefix;
    case ReplayValidationStatus::WrongSimulation:
        return ValidationStatus::WrongSimulation;
    case ReplayValidationStatus::IncompleteStandaloneRun:
        return ValidationStatus::IncompleteStandaloneRun;
    case ReplayValidationStatus::RaceCompletionUnavailable:
        return ValidationStatus::RaceCompletionUnavailable;
    case ReplayValidationStatus::ExpectingCompletedRace:
        return ValidationStatus::ExpectingCompletedRace;
    case ReplayValidationStatus::RaceTimeMismatch:
        return ValidationStatus::RaceTimeMismatch;
    case ReplayValidationStatus::StuntsScoreMismatch:
        return ValidationStatus::StuntsScoreMismatch;
    case ReplayValidationStatus::RespawnCountMismatch:
        return ValidationStatus::RespawnCountMismatch;
    case ReplayValidationStatus::RespawnExpectationUnavailable:
        return ValidationStatus::RespawnExpectationUnavailable;
    case ReplayValidationStatus::ObservationError:
        return ValidationStatus::ObservationError;
    case ReplayValidationStatus::IncompatibleReplayVersion:
        return ValidationStatus::IncompatibleReplayVersion;
    case ReplayValidationStatus::InputUnavailable:
        return ValidationStatus::InputUnavailable;
    }
    return ValidationStatus::ObservationError;
}

ValidationOutcome ToPublicOutcome(ReplayValidationOutcome outcome) {
    switch (outcome) {
    case ReplayValidationOutcome::Invalid: return ValidationOutcome::Invalid;
    case ReplayValidationOutcome::Valid: return ValidationOutcome::Valid;
    case ReplayValidationOutcome::WrongSimulation:
        return ValidationOutcome::WrongSimulation;
    case ReplayValidationOutcome::Unavailable:
        return ValidationOutcome::Unavailable;
    case ReplayValidationOutcome::Error: return ValidationOutcome::Error;
    }
    return ValidationOutcome::Error;
}

Vector3 ToPublicVector(const GmVec3 &value) {
    return {value.x, value.y, value.z};
}

ValidationDeviation ToPublicDeviation(
        const ReplayValidationDeviation &value) {
    ValidationDeviation result;
    result.comparisonOrdinal = value.comparisonOrdinal;
    result.ghostTimeMs = value.ghostTimeMs;
    result.simulationTimeMs = value.simulationTimeMs;
    result.distance = value.distance;
    result.simulatedPosition = ToPublicVector(value.simulatedPosition);
    result.writePosition = ToPublicVector(value.writePosition);
    result.targetPosition = ToPublicVector(value.targetPosition);
    return result;
}

std::optional<ObservationError> ToPublicObservationError(
        const std::optional<ReplayObservationError> &error) {
    if (!error.has_value()) {
        return std::nullopt;
    }
    switch (*error) {
    case ReplayObservationError::NonFiniteDistance:
        return ObservationError::NonFiniteDistance;
    case ReplayObservationError::ReplayMetadataUnavailable:
        return ObservationError::ReplayMetadataUnavailable;
    }
    return ObservationError::ReplayMetadataUnavailable;
}

MapEnvironment ToPublicMapEnvironment(
        ::ReplayMapEnvironment environment) noexcept {
    switch (environment) {
    case ::ReplayMapEnvironment::Alpine: return MapEnvironment::Alpine;
    case ::ReplayMapEnvironment::Speed: return MapEnvironment::Speed;
    case ::ReplayMapEnvironment::Rally: return MapEnvironment::Rally;
    case ::ReplayMapEnvironment::Island: return MapEnvironment::Island;
    case ::ReplayMapEnvironment::Coast: return MapEnvironment::Coast;
    case ::ReplayMapEnvironment::Bay: return MapEnvironment::Bay;
    case ::ReplayMapEnvironment::Stadium: return MapEnvironment::Stadium;
    case ::ReplayMapEnvironment::Unknown: return MapEnvironment::Unknown;
    }
    return MapEnvironment::Unknown;
}

VehicleModel ToPublicVehicleModel(::ReplayVehicleModel vehicle) noexcept {
    switch (vehicle) {
    case ::ReplayVehicleModel::SnowCar: return VehicleModel::SnowCar;
    case ::ReplayVehicleModel::DesertCar: return VehicleModel::DesertCar;
    case ::ReplayVehicleModel::RallyCar: return VehicleModel::RallyCar;
    case ::ReplayVehicleModel::IslandCar: return VehicleModel::IslandCar;
    case ::ReplayVehicleModel::CoastCar: return VehicleModel::CoastCar;
    case ::ReplayVehicleModel::BayCar: return VehicleModel::BayCar;
    case ::ReplayVehicleModel::StadiumCar: return VehicleModel::StadiumCar;
    case ::ReplayVehicleModel::Unknown: return VehicleModel::Unknown;
    }
    return VehicleModel::Unknown;
}

PlayMode ToPublicPlayMode(EChallengePlayMode mode) noexcept {
    switch (mode) {
    case EChallengePlayMode::Race: return PlayMode::Race;
    case EChallengePlayMode::Platform: return PlayMode::Platform;
    case EChallengePlayMode::Puzzle: return PlayMode::Puzzle;
    case EChallengePlayMode::Crazy: return PlayMode::Crazy;
    case EChallengePlayMode::Shortcut: return PlayMode::Shortcut;
    case EChallengePlayMode::Stunts: return PlayMode::Stunts;
    }
    return PlayMode::Race;
}

MapWorld ToPublicMapWorld(EMapWorld world) noexcept {
    switch (world) {
    case EMapWorld::TMUnlimiter: return MapWorld::TMUnlimiter;
    case EMapWorld::TMUnlimiter1302: return MapWorld::TMUnlimiter1302;
    case EMapWorld::TMUnlimiter13: return MapWorld::TMUnlimiter13;
    case EMapWorld::TMUnlimiter20: return MapWorld::TMUnlimiter20;
    case EMapWorld::GameInMapSize: return MapWorld::GameInMapSize;
    case EMapWorld::Game: break;
    }
    return MapWorld::Game;
}

EMapWorld FromPublicMapWorld(MapWorld world) noexcept {
    switch (world) {
    case MapWorld::TMUnlimiter: return EMapWorld::TMUnlimiter;
    case MapWorld::TMUnlimiter1302: return EMapWorld::TMUnlimiter1302;
    case MapWorld::TMUnlimiter13: return EMapWorld::TMUnlimiter13;
    case MapWorld::TMUnlimiter20: return EMapWorld::TMUnlimiter20;
    case MapWorld::GameInMapSize: return EMapWorld::GameInMapSize;
    case MapWorld::Game: break;
    }
    return EMapWorld::Game;
}

ETMUnlimiterVersion ClipVersion(const CGameCtnReplayMapInput &map) {
    return map.Clips().storedInTriggers ? ETMUnlimiterVersion::V07
                                        : map.TMUnlimiter().version;
}

// What the map's clips or triggers do to a car, when TMUnlimiter runs them.
// What the map's clips and triggers do to the car, and the cars they need.
void SetRaceClips(const CGameCtnReplayMapInput &map,
                  const ReplaySimulationSession &session,
                  const GmVec3 &cellSize, const std::string &vehicleName,
                  std::vector<RaceCarChoice> otherCars,
                  ReplaySimulationDefinition &definition) {
    // Version 2.0 left the world as the game builds it.
    if (map.World() == EMapWorld::Game &&
        ClipVersion(map) != ETMUnlimiterVersion::V20) {
        return;
    }
    TMUnlimiterClips clips = map.Clips();
    if (clips.scripts != nullptr) {
        auto scripts = std::make_shared<TMUnlimiterMapScripts>(*clips.scripts);
        session.DescribeBlocks(*scripts);
        clips.scripts = std::move(scripts);
    }
    definition.raceClips =
            BuildRaceClipPlan(clips, ClipVersion(map), map.World(), cellSize,
                              definition.vehicle, vehicleName, otherCars);
    if (definition.raceClips.carChanges.empty()) return;
    definition.otherCars = std::move(otherCars);
}

void SetBlockMotion(const CGameCtnReplayMapInput &map,
                    ReplaySimulationDefinition &definition) {
    std::set<std::uint32_t> periodsMs;
    for (const CGameCtnReplayMapInputBlock &block : map.Blocks()) {
        if (block.Change() && block.Change()->motion != nullptr &&
            !block.Change()->motion->keys.empty()) {
            periodsMs.insert(block.Change()->motion->keys.back().timeMs);
        }
    }
    periodsMs.erase(0u);
    definition.blockPeriodsMs.assign(periodsMs.begin(), periodsMs.end());
    definition.blocksMoveFromRaceStart =
            map.TMUnlimiter().motionFromRaceStart;
}

// Whether an engine lets a map's clips change the car and moves its blocks.
constexpr bool FollowsMapChanges(SimulationBackend backend) {
    return backend == SimulationBackend::Reference ||
           backend == SimulationBackend::OptimizedCpu ||
           backend == SimulationBackend::Cuda ||
           backend == SimulationBackend::Hip ||
           backend == SimulationBackend::Twin;
}

// Whether an engine runs RaceClipPlan::scripts.
constexpr bool FollowsEveryFrame(SimulationBackend backend) {
    return backend == SimulationBackend::Reference ||
           backend == SimulationBackend::OptimizedCpu ||
           backend == SimulationBackend::Cuda ||
           backend == SimulationBackend::Hip;
}

// Whether all cars the triggers ask for are cars of the game.
bool KnowsCarsOf(const TMUnlimiterClips &clips) {
    const std::vector<std::string> names = CarsOfRaceClips(clips);
    return std::none_of(names.begin(), names.end(), [](const auto &name) {
        return DecodeReplayVehicleModel(name) == ::ReplayVehicleModel::Unknown;
    });
}

// What a map has that `backend` does not simulate.
std::vector<TMUnlimiterFeature> NotSimulated(const ReplayFile &replay,
                                             SimulationBackend backend) {
    constexpr std::pair<std::uint32_t, TMUnlimiterFeature> Features[] = {
            {TMUnlimiterChangedBlocks, TMUnlimiterFeature::ChangedBlocks},
            {TMUnlimiterChangedDecoration,
             TMUnlimiterFeature::ChangedDecoration},
            {TMUnlimiterMovingBlocks, TMUnlimiterFeature::MovingBlocks},
            {TMUnlimiterCustomBlocks, TMUnlimiterFeature::CustomBlocks},
            {TMUnlimiterTriggers, TMUnlimiterFeature::Triggers},
            {TMUnlimiterScripts, TMUnlimiterFeature::Scripts},
            {TMUnlimiterRandomStart, TMUnlimiterFeature::RandomStart},
            {TMUnlimiterUnknown, TMUnlimiterFeature::Unknown},
            {TMUnlimiterMovingTriggers, TMUnlimiterFeature::MovingBlocks},
    };
    const TMUnlimiterMapSettings &settings = replay.MapInput().TMUnlimiter();
    std::uint32_t contents = settings.contents & ~SimulatedTMUnlimiterContents;
    if (settings.blocksMissing) {
        contents |= settings.contents & TMUnlimiterCustomBlocks;
    }
    const TMUnlimiterClips &clips = replay.MapInput().Clips();
    const ETMUnlimiterVersion version = ClipVersion(replay.MapInput());
    const bool magnets = clips.Any() && RaceClipsUseMagnets(clips, version);
    if (clips.Any() && FollowsMapChanges(backend) &&
        RaceClipsAreSimulated(clips, version) &&
        (FollowsEveryFrame(backend) || !RaceClipsNeedEveryFrame(clips)) &&
        KnowsCarsOf(clips)) {
        contents &= ~static_cast<std::uint32_t>(TMUnlimiterTriggers);
    }
    if (FollowsMapChanges(backend)) {
        contents &= ~static_cast<std::uint32_t>(TMUnlimiterMovingBlocks);
    }
    if (!FollowsMapChanges(backend) && RaceClipsHaveScripts(clips)) {
        contents |= TMUnlimiterScripts;
    }
    if (FollowsEveryFrame(backend) && clips.scripts != nullptr &&
        clips.scripts->AreSimulated()) {
        contents &= ~static_cast<std::uint32_t>(TMUnlimiterScripts);
    }
    std::vector<TMUnlimiterFeature> features;
    for (const auto &[content, feature] : Features) {
        if ((contents & content) != 0u &&
            std::find(features.begin(), features.end(), feature) ==
                    features.end()) {
            features.push_back(feature);
        }
    }
    if (magnets) features.push_back(TMUnlimiterFeature::Magnets);
    if (settings.carsCollide) {
        features.push_back(TMUnlimiterFeature::CarCollisions);
    }
    if ((contents & TMUnlimiterScripts) == 0u &&
        (RaceClipScriptsDependOnPlayer(clips) ||
         (clips.scripts != nullptr && clips.scripts->UseUnstoredInput()))) {
        features.push_back(TMUnlimiterFeature::UnstoredInput);
    }
    return features;
}

// For a recording that is not repeated: `scriptsStopped` when the scripts
// turned out to do what is not simulated.
void AddWhyNotRepeated(std::vector<TMUnlimiterFeature> &features,
                       const TMUnlimiterClips &clips, bool scriptsStopped) {
    const auto has = [&](TMUnlimiterFeature feature) {
        return std::find(features.begin(), features.end(), feature) !=
               features.end();
    };
    if (scriptsStopped) {
        // It says more than that they use what the replay does not store.
        features.erase(std::remove(features.begin(), features.end(),
                                   TMUnlimiterFeature::UnstoredInput),
                       features.end());
        if (!has(TMUnlimiterFeature::Scripts)) {
            features.push_back(TMUnlimiterFeature::Scripts);
        }
    } else if (clips.scripts != nullptr &&
               clips.scripts->UseRandomOrServer() &&
               !has(TMUnlimiterFeature::Scripts) &&
               !has(TMUnlimiterFeature::UnstoredInput)) {
        // The recorded positions did not show what the replay lacks.
        features.push_back(TMUnlimiterFeature::UnstoredInput);
    }
}

ReplayProvenance ToPublicReplayProvenance(
        ReplayInputProvenance provenance) noexcept {
    switch (provenance) {
    case ReplayInputProvenance::Unmarked:
        return ReplayProvenance::Unmarked;
    case ReplayInputProvenance::Scripted:
        return ReplayProvenance::Scripted;
    }
    return ReplayProvenance::Unmarked;
}

ValidationReport ToPublicReport(
        const ReplayIdentity &identity,
        const ReplayFileValidationResult &source,
        const ReplayFile &replay,
        const ReplayAssetRoute &route) {
    ValidationReport report;
    report.replay = identity;
    report.valid = source.validation.status == ReplayValidationStatus::Valid;
    report.status = ToPublicStatus(source.validation.status);
    report.outcome = ToPublicOutcome(source.validation.outcome);
    report.measuredSamples = source.validation.measuredSamples;
    report.expectedSamples = source.validation.expectedSamples;
    report.comparedExactGhostStateCount =
            source.validation.comparedExactGhostStateCount;
    report.wrongSimulation = source.validation.wrongSimulation;
    if (source.validation.firstDivergence.has_value()) {
        report.firstDivergence =
                ToPublicDeviation(*source.validation.firstDivergence);
    }
    if (source.validation.firstExactDeviation.has_value()) {
        report.firstExactDeviation =
                ToPublicDeviation(*source.validation.firstExactDeviation);
    }
    report.maxDeviation = source.validation.maxDeviation;
    report.maxDeviationTimeMs = source.validation.maxDeviationTimeMs;
    report.maxDeviationDistance = source.validation.maxDeviationDistance;
    report.observationError =
            ToPublicObservationError(source.validation.observationError);
    report.metadata.replayProvenance = ToPublicReplayProvenance(
            replay.InputTimeline().Provenance());
    if (report.metadata.replayProvenance == ReplayProvenance::Scripted) {
        if (source.validation.status ==
            ReplayValidationStatus::WrongSimulation) {
            report.inputGhostMatch = InputGhostMatch::Mismatch;
        } else if (source.validation.expectedSamples > 0u &&
                   source.validation.measuredSamples ==
                           source.validation.expectedSamples) {
            report.inputGhostMatch = InputGhostMatch::Match;
        }
        if (source.validation.status == ReplayValidationStatus::Valid ||
            source.validation.status == ReplayValidationStatus::ValidPrefix) {
            report.valid = false;
            report.status = ValidationStatus::ScriptedReplay;
            report.outcome = ValidationOutcome::Invalid;
            report.wrongSimulation = false;
        }
    }
    report.metadata.mapEnvironment =
            ToPublicMapEnvironment(route.mapEnvironment);
    report.metadata.vehicleModel = ToPublicVehicleModel(route.vehicleModel);
    report.metadata.playMode = ToPublicPlayMode(route.playMode);
    if (route.validationMode == ReplayValidationMode::Stunts) {
        report.metadata.expectedStuntsScore =
                replay.InputTimeline().Metadata().stuntScore;
    }
    report.metadata.sampleCount = source.metadata.sampleCount;
    report.metadata.samplePeriodMs = source.metadata.samplePeriodMs;
    report.metadata.encodedGhostSampleByteCount =
            source.metadata.encodedGhostSampleByteCount;
    report.metadata.encodedGhostStateByteCount =
            source.metadata.encodedGhostStateByteCount;
    report.metadata.inputDurationMs = source.metadata.inputDurationMs;
    report.metadata.expectedRaceTimeMs = source.metadata.expectedRaceTimeMs;
    report.metadata.expectedRespawns = source.metadata.expectedRespawns;
    report.metadata.requestedSamples = source.metadata.requestedSamples;
    report.metadata.expectedSamples = source.metadata.expectedSamples;
    report.metadata.actionCount = source.metadata.actionCount;
    report.metadata.eventCount = source.metadata.eventCount;
    report.simulation.raceCompleted = source.raceOutcome.raceCompleted;
    report.simulation.raceTimeMs = source.raceOutcome.raceTimeMs;
    report.simulation.raceTime = source.raceOutcome.raceTime;
    report.simulation.stuntsScore = source.raceOutcome.stuntsScore;
    report.simulation.respawnCount = source.raceOutcome.respawnCount;
    return report;
}

ValidationError ReplayRouteError(
        ReplayAssetRouteResult routeResult,
        const ReplayIdentity &identity,
        const ReplayFile &replay) {
    ValidationFailureReason reason = ValidationFailureReason::UnsupportedPlayMode;
    std::string relatedIdentifier;
    switch (routeResult) {
    case ReplayAssetRouteResult::UnsupportedMapEnvironment:
        reason = ValidationFailureReason::UnsupportedMapEnvironmentIdentifier;
        relatedIdentifier = replay.MapInput().DefaultCollectionName();
        break;
    case ReplayAssetRouteResult::UnsupportedDecorationEnvironment:
        reason = ValidationFailureReason::UnsupportedMapEnvironmentIdentifier;
        relatedIdentifier =
                replay.MapInput().DecorationCollection().Name();
        break;
    case ReplayAssetRouteResult::UnsupportedVehicleIdentifier:
        reason = ValidationFailureReason::UnsupportedVehicleIdentifier;
        relatedIdentifier = replay.VehicleIdentifier().id;
        break;
    case ReplayAssetRouteResult::MissingPlayMode:
    case ReplayAssetRouteResult::UnsupportedPlayMode:
        reason = ValidationFailureReason::UnsupportedPlayMode;
        if (replay.ChallengeMetadata().playMode.has_value()) {
            relatedIdentifier = EChallengePlayModeName(
                    *replay.ChallengeMetadata().playMode);
        }
        break;
    case ReplayAssetRouteResult::Success:
    case ReplayAssetRouteResult::MissingOutput:
        reason = ValidationFailureReason::UnexpectedFailure;
        break;
    }
    ValidationError error = MakeError(
            ValidationErrorCategory::Replay,
            ValidationErrorCode::ReplayDecodingFailed,
            ValidationStage::ReplayDecoding,
            reason,
            identity,
            ReplayAssetRouteResultName(routeResult));
    error.relatedAsset = std::move(relatedIdentifier);
    return error;
}

ValidationFailureReason ReplayReadReason(ReplayFileReadError error) {
    switch (error) {
    case ReplayFileReadError::Success: return ValidationFailureReason::None;
    case ReplayFileReadError::InvalidRequest:
        return ValidationFailureReason::ReplayInvalidRequest;
    case ReplayFileReadError::FileReadFailed:
        return ValidationFailureReason::ReplayFileReadFailed;
    case ReplayFileReadError::InvalidContainer:
        return ValidationFailureReason::ReplayInvalidContainer;
    case ReplayFileReadError::AllocationFailed:
        return ValidationFailureReason::AllocationFailed;
    case ReplayFileReadError::RootBodyDecompressionFailed:
        return ValidationFailureReason::ReplayRootBodyDecompressionFailed;
    case ReplayFileReadError::MissingGhostBuffer:
        return ValidationFailureReason::ReplayMissingGhostBuffer;
    case ReplayFileReadError::MissingInputStream:
    case ReplayFileReadError::NoRecordedInputs:
        return ValidationFailureReason::ReplayMissingInputStream;
    case ReplayFileReadError::TooManyInputActions:
        return ValidationFailureReason::ReplayTooManyInputActions;
    case ReplayFileReadError::InvalidGhostMetadata:
        return ValidationFailureReason::ReplayInvalidGhostMetadata;
    case ReplayFileReadError::InvalidInputHeader:
        return ValidationFailureReason::ReplayInvalidInputHeader;
    case ReplayFileReadError::InvalidInputActions:
        return ValidationFailureReason::ReplayInvalidInputActions;
    case ReplayFileReadError::InvalidInputEventHeader:
        return ValidationFailureReason::ReplayInvalidInputEventHeader;
    case ReplayFileReadError::InvalidInputEvents:
        return ValidationFailureReason::ReplayInvalidInputEvents;
    case ReplayFileReadError::InvalidInputTimeline:
        return ValidationFailureReason::ReplayInvalidInputTimeline;
    case ReplayFileReadError::MissingGhostState:
        return ValidationFailureReason::ReplayMissingGhostState;
    case ReplayFileReadError::GhostStateDecompressionFailed:
        return ValidationFailureReason::ReplayGhostStateDecompressionFailed;
    case ReplayFileReadError::InvalidGhostState:
        return ValidationFailureReason::ReplayInvalidGhostState;
    case ReplayFileReadError::GhostTrajectoryAllocationFailed:
        return ValidationFailureReason::ReplayGhostTrajectoryAllocationFailed;
    case ReplayFileReadError::MissingEmbeddedChallenge:
        return ValidationFailureReason::ReplayMissingEmbeddedChallenge;
    case ReplayFileReadError::InvalidEmbeddedChallenge:
        return ValidationFailureReason::ReplayInvalidEmbeddedChallenge;
    case ReplayFileReadError::InvalidMap:
        return ValidationFailureReason::ReplayInvalidMap;
    }
    return ValidationFailureReason::UnexpectedFailure;
}

ValidationError ReplayDecodeError(
        ReplayFileReadError readError,
        const ReplayIdentity &identity) {
    const bool allocation =
            readError == ReplayFileReadError::AllocationFailed ||
            readError == ReplayFileReadError::GhostTrajectoryAllocationFailed;
    ValidationError error = MakeError(
            allocation ? ValidationErrorCategory::Allocation
                       : ValidationErrorCategory::Replay,
            allocation ? ValidationErrorCode::AllocationFailed
                       : ValidationErrorCode::ReplayDecodingFailed,
            ValidationStage::ReplayDecoding,
            ReplayReadReason(readError),
            identity,
            ReplayFileReadErrorName(readError));
    return error;
}

ValidationFailureReason PreloadReason(ReplayChallengePreloadResult result) {
    switch (result) {
    case ReplayChallengePreloadResult::Success:
        return ValidationFailureReason::None;
    case ReplayChallengePreloadResult::InvalidRequest:
        return ValidationFailureReason::ChallengeInvalidRequest;
    case ReplayChallengePreloadResult::BlocksMissing:
        return ValidationFailureReason::ChallengeBlocksMissing;
    case ReplayChallengePreloadResult::AllocationFailed:
        return ValidationFailureReason::AllocationFailed;
    case ReplayChallengePreloadResult::WaterDefinitionFailed:
        return ValidationFailureReason::ChallengeWaterDefinitionFailed;
    case ReplayChallengePreloadResult::SceneDefinitionFailed:
        return ValidationFailureReason::ChallengeSceneDefinitionFailed;
    case ReplayChallengePreloadResult::ChallengeConstructionFailed:
        return ValidationFailureReason::ChallengeConstructionFailed;
    case ReplayChallengePreloadResult::StaticSceneFailed:
        return ValidationFailureReason::ChallengeStaticSceneFailed;
    }
    return ValidationFailureReason::UnexpectedFailure;
}

// What a map that does not load can fail from, for its diagnostic.
std::string NotSimulatedText(const std::vector<TMUnlimiterFeature> &features,
                             const std::vector<std::string> &missingBlocks) {
    std::string text;
    for (const TMUnlimiterFeature feature : features) {
        // These keep no map from loading.
        if (feature == TMUnlimiterFeature::Magnets ||
            feature == TMUnlimiterFeature::CarCollisions ||
            feature == TMUnlimiterFeature::UnstoredInput) {
            continue;
        }
        text += text.empty() ? "; TMUnlimiter content not simulated: " : ", ";
        text += TMUnlimiterFeatureName(feature);
    }
    bool first = true;
    for (const std::string &name : missingBlocks) {
        text += first ? "; blocks missing: " : ", ";
        text += name;
        first = false;
    }
    return text;
}

ValidationError PreloadError(
        ReplayChallengePreloadResult result,
        const ReplayFile &replay,
        const std::vector<std::string> &missingBlocks,
        const ReplayIdentity &identity) {
    const bool allocation =
            result == ReplayChallengePreloadResult::AllocationFailed;
    return MakeError(
            allocation ? ValidationErrorCategory::Allocation
                       : ValidationErrorCategory::Simulation,
            allocation ? ValidationErrorCode::AllocationFailed
                       : ValidationErrorCode::ChallengePreloadFailed,
            result == ReplayChallengePreloadResult::ChallengeConstructionFailed
                    ? ValidationStage::MapConstruction
                    : ValidationStage::ChallengePreload,
            PreloadReason(result),
            identity,
            ("replay challenge preload failed" +
             NotSimulatedText(
                     NotSimulated(replay, SimulationBackend::OptimizedCpu),
                     missingBlocks))
                    .c_str());
}

ValidationFailureReason DefinitionReason(
        ReplaySimulationDefinitionBuildResult result) {
    switch (result) {
    case ReplaySimulationDefinitionBuildResult::Success:
        return ValidationFailureReason::None;
    case ReplaySimulationDefinitionBuildResult::MissingVehicleDefinition:
        return ValidationFailureReason::SimulationMissingVehicleDefinition;
    case ReplaySimulationDefinitionBuildResult::InvalidVehiclePhysics:
        return ValidationFailureReason::SimulationInvalidVehiclePhysics;
    case ReplaySimulationDefinitionBuildResult::InvalidInitialParameters:
        return ValidationFailureReason::SimulationInvalidInitialParameters;
    case ReplaySimulationDefinitionBuildResult::AllocationFailure:
        return ValidationFailureReason::AllocationFailed;
    case ReplaySimulationDefinitionBuildResult::InvalidEnvironment:
        return ValidationFailureReason::SimulationInvalidEnvironment;
    case ReplaySimulationDefinitionBuildResult::InvalidMaterials:
        return ValidationFailureReason::SimulationInvalidMaterials;
    }
    return ValidationFailureReason::UnexpectedFailure;
}

ValidationError DefinitionError(
        ReplaySimulationDefinitionBuildResult result,
        const ReplayIdentity &identity) {
    const bool allocation =
            result == ReplaySimulationDefinitionBuildResult::AllocationFailure;
    return MakeError(
            allocation ? ValidationErrorCategory::Allocation
                       : ValidationErrorCategory::Simulation,
            allocation ? ValidationErrorCode::AllocationFailed
                       : ValidationErrorCode::SimulationDefinitionFailed,
            ValidationStage::SimulationStartup,
            DefinitionReason(result),
            identity,
            "simulation definition build failed");
}

ValidationFailureReason ExecutionReason(
        ReplayValidationExecutionResult result,
        SimulationBackend backend) {
    switch (result) {
    case ReplayValidationExecutionResult::Success:
        return ValidationFailureReason::None;
    case ReplayValidationExecutionResult::MissingInput:
        return ValidationFailureReason::SimulationMissingInput;
    case ReplayValidationExecutionResult::InvalidPlan:
        return ValidationFailureReason::SimulationInvalidPlan;
    case ReplayValidationExecutionResult::ControlPlanInvalidRequest:
        return ValidationFailureReason::SimulationControlPlanInvalidRequest;
    case ReplayValidationExecutionResult::ControlTargetAllocationFailed:
        return ValidationFailureReason::SimulationControlTargetAllocationFailed;
    case ReplayValidationExecutionResult::ControlTargetTimeOutOfRange:
        return ValidationFailureReason::SimulationControlTargetTimeOutOfRange;
    case ReplayValidationExecutionResult::ControlTargetNonFinite:
        return ValidationFailureReason::SimulationControlTargetNonFinite;
    case ReplayValidationExecutionResult::ControlTickReservationFailed:
        return ValidationFailureReason::SimulationControlTickReservationFailed;
    case ReplayValidationExecutionResult::ControlTickAllocationFailed:
        return ValidationFailureReason::SimulationControlTickAllocationFailed;
    case ReplayValidationExecutionResult::ControlTargetMissing:
        return ValidationFailureReason::SimulationControlTargetMissing;
    case ReplayValidationExecutionResult::ControlOutputMissing:
        return ValidationFailureReason::SimulationControlOutputMissing;
    case ReplayValidationExecutionResult::InvalidControlPlan:
        return ValidationFailureReason::SimulationInvalidControlPlan;
    case ReplayValidationExecutionResult::PhysicsInputInvalid:
        return ValidationFailureReason::SimulationPhysicsInputInvalid;
    case ReplayValidationExecutionResult::MapStartUnavailable:
        return ValidationFailureReason::SimulationMapStartUnavailable;
    case ReplayValidationExecutionResult::ObservationAllocationFailed:
        return ValidationFailureReason::ObservationAllocationFailed;
    case ReplayValidationExecutionResult::DeterministicExecutionUnavailable:
        return ValidationFailureReason::DeterministicExecutionUnavailable;
    case ReplayValidationExecutionResult::CudaUnavailable: {
        if (backend == SimulationBackend::Hip) {
            const auto diagnostics = QueryHipBackendDiagnostics();
            switch (diagnostics.status) {
            case HipBackendStatus::NotCompiled:
                return ValidationFailureReason::HipNotCompiled;
            case HipBackendStatus::RuntimeUnavailable:
                return ValidationFailureReason::HipRuntimeUnavailable;
            case HipBackendStatus::NoDevice:
                return ValidationFailureReason::HipDeviceUnavailable;
            case HipBackendStatus::UnsupportedDevice:
                return ValidationFailureReason::HipDeviceUnsupported;
            case HipBackendStatus::InitializationFailed:
            case HipBackendStatus::Ready:
                return ValidationFailureReason::HipInitializationFailed;
            }
        }
        const CudaBackendDiagnostics diagnostics =
                QueryCudaBackendDiagnostics();
        switch (diagnostics.status) {
        case CudaBackendStatus::NotCompiled:
            return ValidationFailureReason::CudaNotCompiled;
        case CudaBackendStatus::RuntimeUnavailable:
            return ValidationFailureReason::CudaRuntimeUnavailable;
        case CudaBackendStatus::NoDevice:
            return ValidationFailureReason::CudaDeviceUnavailable;
        case CudaBackendStatus::UnsupportedDevice:
            return ValidationFailureReason::CudaDeviceUnsupported;
        case CudaBackendStatus::InitializationFailed:
        case CudaBackendStatus::Ready:
            return ValidationFailureReason::CudaInitializationFailed;
        }
        return ValidationFailureReason::CudaInitializationFailed;
    }
    case ReplayValidationExecutionResult::CudaInitializationFailed:
        return backend == SimulationBackend::Hip
                ? ValidationFailureReason::HipInitializationFailed
                : ValidationFailureReason::CudaInitializationFailed;
    case ReplayValidationExecutionResult::CudaExecutionFailed:
        return backend == SimulationBackend::Hip
                ? ValidationFailureReason::HipExecutionFailed
                : ValidationFailureReason::CudaExecutionFailed;
    case ReplayValidationExecutionResult::TwinUnavailable:
        return ValidationFailureReason::TwinNotCompiled;
    case ReplayValidationExecutionResult::TwinNotImplemented:
        return ValidationFailureReason::TwinNotImplemented;
    case ReplayValidationExecutionResult::TwinExecutionFailed:
        return ValidationFailureReason::TwinExecutionFailed;
    }
    return ValidationFailureReason::UnexpectedFailure;
}

ValidationError ExecutionError(
        ReplayValidationExecutionResult result,
        const ReplayIdentity &identity,
        SimulationBackend backend) {
    const bool hip = backend == SimulationBackend::Hip;
    ValidationErrorCategory category = ValidationErrorCategory::Simulation;
    ValidationErrorCode code = ValidationErrorCode::SimulationFailed;
    ValidationStage stage = ValidationStage::SimulationStep;
    const char *diagnostic = "replay simulation failed";
    switch (result) {
    case ReplayValidationExecutionResult::ControlTargetAllocationFailed:
    case ReplayValidationExecutionResult::ControlTickReservationFailed:
    case ReplayValidationExecutionResult::ControlTickAllocationFailed:
        category = ValidationErrorCategory::Allocation;
        code = ValidationErrorCode::AllocationFailed;
        break;
    case ReplayValidationExecutionResult::MapStartUnavailable:
        stage = ValidationStage::SimulationStartup;
        break;
    case ReplayValidationExecutionResult::ObservationAllocationFailed:
        category = ValidationErrorCategory::Observation;
        code = ValidationErrorCode::ObservationFailed;
        stage = ValidationStage::Observation;
        break;
    case ReplayValidationExecutionResult::DeterministicExecutionUnavailable:
        code = ValidationErrorCode::DeterministicExecutionUnavailable;
        stage = ValidationStage::SimulationStartup;
        diagnostic = "deterministic execution mode unavailable";
        break;
    case ReplayValidationExecutionResult::CudaUnavailable:
        code = hip ? ValidationErrorCode::HipUnavailable
                   : ValidationErrorCode::CudaUnavailable;
        stage = ValidationStage::SimulationStartup;
        diagnostic = hip ? "HIP backend unavailable"
                         : "CUDA backend unavailable";
        break;
    case ReplayValidationExecutionResult::CudaInitializationFailed:
        code = hip ? ValidationErrorCode::HipInitializationFailed
                   : ValidationErrorCode::CudaInitializationFailed;
        stage = ValidationStage::SimulationStartup;
        diagnostic = hip
                ? "HIP backend initialization or certification failed"
                : "CUDA backend initialization or certification failed";
        break;
    case ReplayValidationExecutionResult::CudaExecutionFailed:
        code = hip ? ValidationErrorCode::HipExecutionFailed
                   : ValidationErrorCode::CudaExecutionFailed;
        stage = ValidationStage::SimulationStep;
        diagnostic = hip ? "HIP backend execution failed"
                         : "CUDA backend execution failed";
        break;
    case ReplayValidationExecutionResult::TwinUnavailable:
        code = ValidationErrorCode::TwinUnavailable;
        stage = ValidationStage::SimulationStartup;
        diagnostic = "twin backend unavailable";
        break;
    case ReplayValidationExecutionResult::TwinNotImplemented:
        code = ValidationErrorCode::TwinUnavailable;
        stage = ValidationStage::SimulationStartup;
        diagnostic = "twin backend is not implemented yet";
        break;
    case ReplayValidationExecutionResult::TwinExecutionFailed:
        code = ValidationErrorCode::TwinExecutionFailed;
        stage = ValidationStage::SimulationStep;
        diagnostic = "twin backend execution failed";
        break;
    case ReplayValidationExecutionResult::Success:
    case ReplayValidationExecutionResult::MissingInput:
    case ReplayValidationExecutionResult::InvalidPlan:
    case ReplayValidationExecutionResult::ControlPlanInvalidRequest:
    case ReplayValidationExecutionResult::ControlTargetTimeOutOfRange:
    case ReplayValidationExecutionResult::ControlTargetNonFinite:
    case ReplayValidationExecutionResult::ControlTargetMissing:
    case ReplayValidationExecutionResult::ControlOutputMissing:
    case ReplayValidationExecutionResult::InvalidControlPlan:
    case ReplayValidationExecutionResult::PhysicsInputInvalid:
        break;
    }
    ValidationError error = MakeError(
            category, code, stage, ExecutionReason(result, backend),
            identity, diagnostic);
    if (result == ReplayValidationExecutionResult::TwinUnavailable ||
        result == ReplayValidationExecutionResult::TwinNotImplemented) {
        const std::string twinDiagnostic =
                QueryTwinBackendDiagnostics().diagnostic;
        if (!twinDiagnostic.empty()) {
            error.diagnostic = twinDiagnostic;
        }
    }
    if (result == ReplayValidationExecutionResult::CudaUnavailable ||
        result == ReplayValidationExecutionResult::CudaInitializationFailed ||
        result == ReplayValidationExecutionResult::CudaExecutionFailed) {
        const std::string runtimeDiagnostic = hip
                ? QueryHipBackendDiagnostics().diagnostic
                : QueryCudaBackendDiagnostics().diagnostic;
        if (!runtimeDiagnostic.empty()) {
            error.diagnostic = runtimeDiagnostic;
        }
    }
    return error;
}

Result<AssetBytes> LoadRequiredAsset(
        ValidationState &context,
        const char *identifier,
        ValidationFailureReason missingReason,
        const ReplayIdentity &identity) {
    const AssetRequest request{identifier};
    Result<AssetBytes> loaded = [&]() -> Result<AssetBytes> {
        try {
            return context.provider(request);
        } catch (const std::bad_alloc &) {
            ValidationError error = AllocationError(
                    ValidationStage::AssetLoading,
                    identity,
                    "allocation failed in asset provider");
            error.relatedAsset = identifier;
            return Result<AssetBytes>::Failure(std::move(error));
        } catch (...) {
            ValidationError error = MakeError(
                    ValidationErrorCategory::Asset,
                    ValidationErrorCode::AssetLoadingFailed,
                    ValidationStage::AssetLoading,
                    ValidationFailureReason::AssetProviderFailed,
                    identity,
                    "asset provider threw an unexpected exception");
            error.relatedAsset = identifier;
            return Result<AssetBytes>::Failure(std::move(error));
        }
    }();
    if (!loaded) {
        ValidationError error = std::move(loaded).Error();
        error.stage = ValidationStage::AssetLoading;
        error.replay = identity;
        if (error.category == ValidationErrorCategory::Internal &&
            error.code == ValidationErrorCode::UnexpectedFailure &&
            error.reason == ValidationFailureReason::UnexpectedFailure) {
            error.category = ValidationErrorCategory::Asset;
            error.code = ValidationErrorCode::AssetLoadingFailed;
            error.reason = ValidationFailureReason::AssetProviderFailed;
        }
        if (error.relatedAsset.empty()) {
            error.relatedAsset = identifier;
        }
        return Result<AssetBytes>::Failure(std::move(error));
    }
    AssetBytes bytes = std::move(loaded).Value();
    if (bytes.empty()) {
        ValidationError error = MakeError(
                ValidationErrorCategory::Asset,
                ValidationErrorCode::AssetLoadingFailed,
                ValidationStage::AssetLoading,
                missingReason,
                identity,
                "required installed-pack asset is empty or unavailable");
        error.relatedAsset = identifier;
        return Result<AssetBytes>::Failure(std::move(error));
    }
    return Result<AssetBytes>::Success(std::move(bytes));
}

ValidationFailureReason MissingPackReason(std::string_view packName) noexcept {
    return packName == "Stadium"
            ? ValidationFailureReason::StadiumPackMissing
            : ValidationFailureReason::InstalledPackMissing;
}

ValidationFailureReason InvalidPackReason(std::string_view packName) noexcept {
    return packName == "Stadium"
            ? ValidationFailureReason::StadiumPackInvalid
            : ValidationFailureReason::InstalledPackInvalid;
}

Result<InstalledPackKeyCatalog *> PreparePackKeys(
        ValidationState &context,
        const ReplayIdentity &identity) {
    if (context.packKeys != nullptr) {
        return Result<InstalledPackKeyCatalog *>::Success(
                context.packKeys.get());
    }
    Result<AssetBytes> packlist = LoadRequiredAsset(
            context,
            "packlist.dat",
            ValidationFailureReason::PacklistMissing,
            identity);
    if (!packlist) {
        return Result<InstalledPackKeyCatalog *>::Failure(
                std::move(packlist).Error());
    }
    auto keys = std::make_unique<InstalledPackKeyCatalog>();
    context.packlistBytes = std::move(packlist).Value();
    if (!keys->LoadFromMemory(
                context.packlistBytes.data(),
                context.packlistBytes.size())) {
        context.packlistBytes.clear();
        ValidationError error = MakeError(
                ValidationErrorCategory::Asset,
                ValidationErrorCode::AssetLoadingFailed,
                ValidationStage::AssetLoading,
                ValidationFailureReason::InstalledPackInvalid,
                identity,
                "could not authenticate or decode packlist.dat");
        error.relatedAsset = "packlist.dat";
        return Result<InstalledPackKeyCatalog *>::Failure(std::move(error));
    }
    context.packKeys = std::move(keys);
    return Result<InstalledPackKeyCatalog *>::Success(context.packKeys.get());
}

Result<CachedInstalledPack *> PrepareInstalledPack(
        ValidationState &context,
        std::string_view packName,
        const ReplayIdentity &identity) {
    for (const auto &cached : context.installedPacks) {
        if (cached->packName == packName) {
            return Result<CachedInstalledPack *>::Success(cached.get());
        }
    }

    Result<InstalledPackKeyCatalog *> keyResult =
            PreparePackKeys(context, identity);
    if (!keyResult) {
        return Result<CachedInstalledPack *>::Failure(
                std::move(keyResult).Error());
    }
    try {
        const std::string packNameText(packName);
        const std::string identifier = packNameText + ".pak";
        Result<AssetBytes> loaded = LoadRequiredAsset(
                context,
                identifier.c_str(),
                MissingPackReason(packName),
                identity);
        if (!loaded) {
            return Result<CachedInstalledPack *>::Failure(
                    std::move(loaded).Error());
        }
        auto cached = std::make_unique<CachedInstalledPack>();
        cached->packName = packNameText;
        cached->image = InstalledPackImage::Take(std::move(loaded).Value());
        CPlugFilePack probe;
        if (!probe.OpenFromImage(
                    cached->image,
                    *keyResult.Value(),
                    cached->packName.c_str())) {
            ValidationError error = MakeError(
                    ValidationErrorCategory::Asset,
                    ValidationErrorCode::AssetLoadingFailed,
                    ValidationStage::AssetLoading,
                    InvalidPackReason(packName),
                    identity,
                    "could not decode the selected installed pack");
            error.relatedAsset = identifier;
            return Result<CachedInstalledPack *>::Failure(std::move(error));
        }
        // The provider read and its own catalog check must both succeed first.
        // Share only the immutable payload, never the reader or parsed state.
        cached->image = InstalledPackImage::ShareVerified(
                std::move(cached->image), packName, context.packlistBytes);
        CachedInstalledPack *result = cached.get();
        context.installedPacks.push_back(std::move(cached));
        return Result<CachedInstalledPack *>::Success(result);
    } catch (const std::bad_alloc &) {
        return Result<CachedInstalledPack *>::Failure(AllocationError(
                ValidationStage::AssetLoading,
                identity,
                "allocation failed while caching an installed pack"));
    }
}

Result<CachedPackAssets *> PreparePackAssets(
        ValidationState &context,
        std::string_view packName,
        const ReplayIdentity &identity) {
    for (const auto &cached : context.assetRepositories) {
        if (cached->packName == packName) {
            return Result<CachedPackAssets *>::Success(cached.get());
        }
    }
    Result<CachedInstalledPack *> packResult =
            PrepareInstalledPack(context, packName, identity);
    if (!packResult) {
        return Result<CachedPackAssets *>::Failure(
                std::move(packResult).Error());
    }
    try {
        CachedInstalledPack &pack = *packResult.Value();
        auto cached = std::make_unique<CachedPackAssets>();
        cached->packName = pack.packName;
        cached->repository = OpenReplayAssetRepository(
                pack.image,
                *context.packKeys,
                pack.packName.c_str());
        if (!cached->repository) {
            ValidationError error = MakeError(
                    ValidationErrorCategory::Asset,
                    ValidationErrorCode::AssetLoadingFailed,
                    ValidationStage::AssetLoading,
                    ValidationFailureReason::AssetRepositoryUnavailable,
                    identity,
                    "could not create the routed pack asset repository");
            error.relatedAsset = pack.packName + ".pak";
            return Result<CachedPackAssets *>::Failure(std::move(error));
        }
        CachedPackAssets *result = cached.get();
        context.assetRepositories.push_back(std::move(cached));
        return Result<CachedPackAssets *>::Success(result);
    } catch (const std::bad_alloc &) {
        return Result<CachedPackAssets *>::Failure(AllocationError(
                ValidationStage::AssetLoading,
                identity,
                "allocation failed while caching routed pack assets"));
    }
}

Result<CachedVehicleAssets *> PrepareVehicleAssets(
        ValidationState &context,
        ::ReplayVehicleModel vehicleModel,
        std::string_view packName,
        const ReplayIdentity &identity) {
    for (const auto &cached : context.vehicleAssets) {
        if (cached->vehicleModel == vehicleModel &&
            cached->packName == packName) {
            return Result<CachedVehicleAssets *>::Success(cached.get());
        }
    }
    Result<CachedInstalledPack *> packResult =
            PrepareInstalledPack(context, packName, identity);
    if (!packResult) {
        return Result<CachedVehicleAssets *>::Failure(
                std::move(packResult).Error());
    }
    try {
        CachedInstalledPack &installed = *packResult.Value();
        CPlugFilePack pack;
        if (!pack.OpenFromImage(
                    installed.image,
                    *context.packKeys,
                    installed.packName.c_str())) {
            ValidationError error = MakeError(
                    ValidationErrorCategory::Asset,
                    ValidationErrorCode::AssetLoadingFailed,
                    ValidationStage::AssetLoading,
                    InvalidPackReason(packName),
                    identity,
                    "could not reopen the routed vehicle pack");
            error.relatedAsset = installed.packName + ".pak";
            return Result<CachedVehicleAssets *>::Failure(std::move(error));
        }
        std::optional<InstalledVehicleAssetGraph> assetGraph =
                InstalledVehicleAssetGraph::ResolveFromPack(pack);
        if (!assetGraph.has_value()) {
            ValidationError error = MakeError(
                    ValidationErrorCategory::Asset,
                    ValidationErrorCode::AssetLoadingFailed,
                    ValidationStage::AssetLoading,
                    ValidationFailureReason::DefaultVehicleUnavailable,
                    identity,
                    "could not resolve the routed vehicle asset graph");
            error.relatedAsset = installed.packName + ".pak";
            return Result<CachedVehicleAssets *>::Failure(std::move(error));
        }
        std::optional<DefaultVehiclePackData> vehicle =
                DefaultVehiclePackArchive::LoadFromPack(pack, *assetGraph);
        std::optional<ReplayVehicleSolidDefinition> solid =
                DefaultVehicleSolidArchive::LoadFromPack(pack, *assetGraph);
        if (!vehicle.has_value() || !solid.has_value()) {
            ValidationError error = MakeError(
                    ValidationErrorCategory::Asset,
                    ValidationErrorCode::AssetLoadingFailed,
                    ValidationStage::AssetLoading,
                    ValidationFailureReason::DefaultVehicleUnavailable,
                    identity,
                    "could not load the routed vehicle definitions");
            error.relatedAsset = installed.packName + ".pak";
            return Result<CachedVehicleAssets *>::Failure(std::move(error));
        }
        auto cached = std::make_unique<CachedVehicleAssets>();
        cached->packName = installed.packName;
        cached->vehicleModel = vehicleModel;
        cached->assetGraph = std::move(*assetGraph);
        cached->vehicleSources = ReplayVehicleSourceBundle{
                std::move(*solid),
                std::move(vehicle->tuning),
                std::move(vehicle->vehicle),
                std::move(vehicle->tuningFile)};
        if (!cached->vehicleSources.IsComplete()) {
            ValidationError error = MakeError(
                    ValidationErrorCategory::Asset,
                    ValidationErrorCode::AssetLoadingFailed,
                    ValidationStage::AssetLoading,
                    ValidationFailureReason::DefaultVehicleUnavailable,
                    identity,
                    "routed vehicle definitions are incomplete");
            error.relatedAsset = installed.packName + ".pak";
            return Result<CachedVehicleAssets *>::Failure(std::move(error));
        }
        CachedVehicleAssets *result = cached.get();
        context.vehicleAssets.push_back(std::move(cached));
        return Result<CachedVehicleAssets *>::Success(result);
    } catch (const std::bad_alloc &) {
        return Result<CachedVehicleAssets *>::Failure(AllocationError(
                ValidationStage::AssetLoading,
                identity,
                "allocation failed while caching routed vehicle assets"));
    }
}

// The names of the map's blocks that the catalog has no block type for.
std::vector<std::string> UnknownBlocks(
        const BlockInfoCatalog &catalog,
        const CGameCtnReplayMapInput &mapInput) {
    std::vector<std::string> unknown;
    // The list holds TMUnlimiter's placeholder instead of the blocks.
    if (mapInput.TMUnlimiter().blocksMissing) return unknown;
    for (const CGameCtnReplayMapInputBlock &block : mapInput.Blocks()) {
        bool ambiguous = false;
        if (block.Identifier().HasName() &&
            catalog.FindForBlock(block, &ambiguous) == nullptr &&
            !ambiguous &&
            catalog.FindTerrainOfCustomBlock(block) == nullptr) {
            unknown.push_back(block.Identifier().Name());
        }
    }
    std::sort(unknown.begin(), unknown.end());
    unknown.erase(std::unique(unknown.begin(), unknown.end()), unknown.end());
    return unknown;
}

// The player's own block files of these types. Adds the textures that players
// drew for them.
std::vector<CustomBlockModel> ReadCustomBlockFiles(
        const ValidationState &context,
        const std::vector<std::string> &names,
        std::vector<std::string> &textures) {
    std::vector<CustomBlockModel> models;
    if (names.empty() || !context.customBlockProvider) return models;
    context.customBlockProvider([&](ByteView file) {
        std::optional<CustomBlockModel> model = ReadCustomBlockFile(
                reinterpret_cast<const std::uint8_t *>(file.data), file.size);
        if (model.has_value() &&
            std::binary_search(names.begin(), names.end(),
                               model->identifier)) {
            textures.insert(textures.end(), model->textures.begin(),
                            model->textures.end());
            models.push_back(std::move(*model));
        }
    });
    return models;
}

constexpr std::array<std::string_view, 7> EnvironmentPacks{
        "Alpine", "Speed", "Rally", "Island", "Coast", "Bay", "Stadium"};

// The environment whose files most of the map's block types use; `own` when
// they use none.
std::string EnvironmentOfFiles(const TMUnlimiterEmbeddedBlocks &blocks,
                               const std::string &own) {
    std::map<std::string, std::size_t> uses;
    for (const StaticSolidLooseTrees::File &file : blocks.solids.files) {
        const std::string folder =
                file.path.substr(0u, file.path.find('\\'));
        // Others, such as "Techno2", hold what all environments share.
        if (std::find(EnvironmentPacks.begin(), EnvironmentPacks.end(),
                      folder) != EnvironmentPacks.end()) {
            ++uses[folder];
        }
    }
    const auto most = std::max_element(
            uses.begin(), uses.end(), [](const auto &a, const auto &b) {
                return a.second < b.second;
            });
    return most == uses.end() ? own : most->first;
}

// The block types that are not the game's: those of the map itself, and the
// player's own files of these types. Nothing when there are none.
std::unique_ptr<CustomBlockAssets> PrepareCustomBlocks(
        ValidationState &context,
        std::vector<std::string> names,
        std::shared_ptr<const TMUnlimiterEmbeddedBlocks> embedded,
        const CachedPackAssets &own,
        const ReplayIdentity &identity,
        std::vector<std::string> &textures) {
    std::vector<StaticSolidAssetHandle> solids;
    if (embedded != nullptr) {
        const std::string environment =
                EnvironmentOfFiles(*embedded, own.packName);
        const CachedPackAssets *pack = &own;
        if (environment != own.packName) {
            Result<CachedPackAssets *> other =
                    PreparePackAssets(context, environment, identity);
            pack = other ? other.Value() : nullptr;
        }
        auto *installed =
                pack != nullptr ? dynamic_cast<InstalledPackAssetRepository *>(
                                          pack->repository.get())
                                : nullptr;
        std::optional<std::vector<StaticSolidAssetHandle>> read;
        if (installed != nullptr) {
            read = LoadStaticSolidLooseTrees(*installed, embedded->solids);
        }
        if (read.has_value()) {
            solids = std::move(*read);
        } else {
            embedded = nullptr;
        }
    }
    // The map's own type counts, also when the player has a file of that name.
    if (embedded != nullptr) {
        for (const TMUnlimiterEmbeddedBlocks::Type &type : embedded->types) {
            names.erase(std::remove(names.begin(), names.end(), type.name),
                        names.end());
        }
    }
    std::vector<CustomBlockModel> models =
            ReadCustomBlockFiles(context, names, textures);
    if (models.empty() && embedded == nullptr) return nullptr;
    return std::make_unique<CustomBlockAssets>(
            std::move(models), std::move(embedded), std::move(solids));
}

bool SameEmbeddedBlocks(const TMUnlimiterEmbeddedBlocks *left,
                        const TMUnlimiterEmbeddedBlocks *right) {
    if (left == right) return true;
    // The bytes hold everything about the types but the files they use.
    return left != nullptr && right != nullptr &&
           left->solids.bytes == right->solids.bytes &&
           left->types.size() == right->types.size() &&
           std::equal(left->solids.files.begin(), left->solids.files.end(),
                      right->solids.files.begin(), right->solids.files.end(),
                      [](const StaticSolidLooseTrees::File &a,
                         const StaticSolidLooseTrees::File &b) {
                          return a.node == b.node && a.path == b.path;
                      });
}

// The map's own pack together with those of the environments its other blocks
// are from, and with the block types that players made. Nothing when every
// block is the own environment's, or when none of the others is installed.
const CachedJoinedAssets *PrepareJoinedAssets(
        ValidationState &context,
        std::vector<std::string> unknown,
        const std::shared_ptr<const TMUnlimiterEmbeddedBlocks> &embedded,
        const CachedPackAssets &own,
        const ReplayIdentity &identity) {
    // What a terrain block is made from can be in another environment.
    std::vector<std::string> terrains;
    for (const std::string &name : unknown) {
        const std::string terrain = ReadTerrainBlockName(name).terrain;
        if (!terrain.empty()) terrains.push_back(terrain);
    }
    unknown.insert(unknown.end(), terrains.begin(), terrains.end());
    std::sort(unknown.begin(), unknown.end());
    unknown.erase(std::unique(unknown.begin(), unknown.end()), unknown.end());
    std::vector<std::string> packNames{own.packName};
    std::vector<ReplayAssetRepository *> others;
    for (const std::string_view environment : EnvironmentPacks) {
        const std::string packName(environment);
        if (unknown.empty()) break;
        if (own.packName == packName) continue;
        Result<CachedPackAssets *> pack =
                PreparePackAssets(context, packName, identity);
        const BlockInfoCatalog *otherCatalog =
                pack ? pack.Value()->repository->Catalog() : nullptr;
        if (otherCatalog == nullptr) continue;
        bool used = false;
        for (const BlockInfoCatalogEntry &entry : otherCatalog->Entries()) {
            const auto found = std::lower_bound(
                    unknown.begin(), unknown.end(), entry.identifier);
            if (found == unknown.end() || *found != entry.identifier) continue;
            unknown.erase(found);
            used = true;
        }
        if (!used) continue;
        packNames.push_back(packName);
        others.push_back(pack.Value()->repository.get());
    }
    for (const auto &cached : context.joinedAssets) {
        if (cached->packNames == packNames && cached->customNames == unknown &&
            SameEmbeddedBlocks(cached->embedded.get(), embedded.get())) {
            return cached.get();
        }
    }
    std::vector<std::string> textures;
    std::unique_ptr<CustomBlockAssets> customBlocks =
            PrepareCustomBlocks(context, unknown, embedded, own, identity,
                                textures);
    std::sort(textures.begin(), textures.end());
    textures.erase(std::unique(textures.begin(), textures.end()),
                   textures.end());
    if (others.empty() && customBlocks == nullptr) return nullptr;
    auto joined = std::make_unique<CachedJoinedAssets>();
    joined->packNames = std::move(packNames);
    joined->customNames = std::move(unknown);
    joined->textures = std::move(textures);
    joined->embedded = embedded;
    joined->repository = JoinedAssetRepository::Open(
            *own.repository, others, std::move(customBlocks));
    if (!joined->repository) return nullptr;
    context.joinedAssets.push_back(std::move(joined));
    return context.joinedAssets.back().get();
}

// As maps and scripts know the game's cars.
const char *GameVehicleName(::ReplayVehicleModel vehicle) {
    switch (vehicle) {
    case ::ReplayVehicleModel::DesertCar: return "American";
    case ::ReplayVehicleModel::RallyCar: return "Rally";
    case ::ReplayVehicleModel::IslandCar: return "SportCar";
    default: return ReplayVehicleModelName(vehicle);
    }
}

Result<PreparedAssets> PrepareAssets(
        ValidationState &context,
        const ReplayAssetRoute &route,
        const CGameCtnReplayMapInput &mapInput,
        const ReplayIdentity &identity) {
    Result<CachedPackAssets *> mapResult =
            PreparePackAssets(context, route.mapPackName, identity);
    if (!mapResult) {
        return Result<PreparedAssets>::Failure(std::move(mapResult).Error());
    }
    Result<CachedPackAssets *> decorationResult = PreparePackAssets(
            context, route.decorationPackName, identity);
    if (!decorationResult) {
        return Result<PreparedAssets>::Failure(
                std::move(decorationResult).Error());
    }
    Result<CachedVehicleAssets *> vehicleResult = PrepareVehicleAssets(
            context,
            route.vehicleModel,
            route.vehiclePackName,
            identity);
    if (!vehicleResult) {
        return Result<PreparedAssets>::Failure(
                std::move(vehicleResult).Error());
    }
    PreparedAssets prepared;
    prepared.mapAssets = mapResult.Value()->repository.get();
    prepared.decorationAssets = decorationResult.Value()->repository.get();
    prepared.vehicleSources = &vehicleResult.Value()->vehicleSources;
    // A map's list of cars need not have its own.
    prepared.vehicleName = GameVehicleName(route.vehicleModel);
    for (std::string &name : CarsOfRaceClips(mapInput.Clips())) {
        const ::ReplayVehicleModel model = DecodeReplayVehicleModel(name);
        if (model != route.vehicleModel &&
            model != ::ReplayVehicleModel::Unknown) {
            Result<CachedVehicleAssets *> other = PrepareVehicleAssets(
                    context, model, VehiclePackName(model), identity);
            if (!other) {
                return Result<PreparedAssets>::Failure(
                        std::move(other).Error());
            }
            prepared.otherCars.push_back(
                    {std::move(name), &other.Value()->vehicleSources});
        }
    }
    if (const BlockInfoCatalog *catalog = prepared.mapAssets->Catalog()) {
        prepared.missingBlocks = UnknownBlocks(*catalog, mapInput);
    }
    if (!prepared.missingBlocks.empty()) {
        const CachedJoinedAssets *joined = PrepareJoinedAssets(
                context, prepared.missingBlocks,
                mapInput.SharedEmbeddedBlocks(), *mapResult.Value(), identity);
        if (joined != nullptr) {
            prepared.allEnvironmentAssets = joined->repository.get();
            for (const std::string &texture : joined->textures) {
                if (context.blockTextureCheck &&
                    !context.blockTextureCheck(texture)) {
                    prepared.missingTextures.push_back(texture);
                }
            }
        }
    }
    if (prepared.allEnvironmentAssets != nullptr) {
        prepared.missingBlocks = UnknownBlocks(
                *prepared.allEnvironmentAssets->Catalog(), mapInput);
    }
    return Result<PreparedAssets>::Success(std::move(prepared));
}

ReplayValidationConfiguration ValidationConfiguration(
        const ValidationOptions &options) {
    return {options.requestedSamples,
            options.controlTickMs,
            options.validationPrestartMs,
            {},
            100000u};
}

// The countdown with which the game validates.
constexpr std::uint32_t StockCountdownMs = 2600u;

bool ReproducesRecording(const ReplayValidationResult &validation) {
    return validation.status == ReplayValidationStatus::Valid &&
           !validation.firstExactDeviation.has_value();
}

// How a map built with TMUnlimiter differs from the game's own.
struct MapWorldDifference {
    bool any = false;
    bool blockOutsideMap = false;
    bool size = false;
};

bool SameSize(const GmNat3 &left, const GmNat3 &right) {
    return left.x == right.x && left.y == right.y && left.z == right.z;
}

// Whether the map says it has another size than its decoration.
bool HasOwnSize(const ReplayFile &replay, const PreparedAssets &prepared) {
    const auto decoration =
            prepared.decorationAssets->DecorationSize(replay.MapInput());
    return decoration.has_value() &&
           !SameSize(replay.MapInput().Size(), decoration->gameMapSize);
}

void SetWorld(EMapWorld world,
              const PreparedAssets &prepared,
              CGameCtnReplayMapInput &map) {
    map.SetWorld(world);
    if (world != EMapWorld::Game || map.BuiltByTMUnlimiter()) return;
    if (const auto decoration =
                prepared.decorationAssets->DecorationSize(map)) {
        map.SetSize(decoration->gameMapSize);
    }
}

MapWorldDifference WorldDifference(
        const CGameCtnReplayChallengeMapPreload &preload,
        const PreparedAssets &prepared,
        const ReplayFile &replay) {
    const bool size = HasOwnSize(replay, prepared);
    return {preload.WorldsDiffer() ||
                    prepared.allEnvironmentAssets != nullptr ||
                    replay.MapInput().Clips().Any() ||
                    size,
            preload.BlockOutsideMap(), size};
}

void SetRecordedDrive(RecordedDrive drive,
                      ReplaySimulationDefinition &definition) {
    definition.raceClockMs = drive.raceClockMs;
    definition.raceClips.startDelays = std::move(drive.clipStartDelays);
    definition.raceClips.bodyAsOnGround = drive.bodyAsOnGround;
    definition.ticksWithoutFrame = std::move(drive.ticksWithoutFrame);
    definition.ticksWithMoreFrames = std::move(drive.ticksWithMoreFrames);
    definition.raceClips.scriptDraws = std::move(drive.scriptDraws);
    definition.raceClips.scriptStart = std::move(drive.scriptStart);
}

void SetStartLine(const ReplayFile &replay,
                  const CGameCtnReplayMapInput &map,
                  const ReplaySimulationSession &session,
                  ReplaySimulationDefinition &definition) {
    if ((map.TMUnlimiter().contents & TMUnlimiterRandomStart) != 0u) {
        definition.startLine = RecordedStartLine(replay, session);
    }
}

// All tunings of a car, when triggers of the map ask for another one.
std::shared_ptr<const VehicleTuningSet> TuningsForRace(
        const CGameCtnReplayMapInput &mapInput,
        const ReplayVehicleSourceBundle &sources) {
    if (!RaceClipsChangeTuning(mapInput.Clips())) return nullptr;
    std::optional<VehicleTuningSet> all =
            VehicleTuningArchive::DecodeAll(sources.tuningFile);
    if (!all.has_value()) return nullptr;
    return std::make_shared<const VehicleTuningSet>(std::move(*all));
}

// Adds to a definition with the car what the map makes of the race.
std::optional<ReplaySimulationDefinitionBuildResult> SetMapOfRace(
        const CGameCtnReplayMapInput &mapInput,
        const ReplayAssetRoute &route,
        const PreparedAssets &prepared,
        const ReplaySimulationSession &session,
        const GmVec3 &cellSize,
        SimulationBackend backend,
        ReplaySimulationDefinition &definition) {
    std::vector<RaceCarChoice> otherCars;
    if (FollowsMapChanges(backend)) {
        for (const OtherCarSources &other : prepared.otherCars) {
            ReplaySimulationDefinitionBuild car =
                    BuildReplaySimulationDefinition(*other.sources,
                                                    std::nullopt);
            if (!car) return car.Error();
            otherCars.push_back({other.name, std::move(car.Value().vehicle)});
            otherCars.back().vehicle.tunings =
                    TuningsForRace(mapInput, *other.sources);
        }
    }
    definition.vehicle.tunings =
            TuningsForRace(mapInput, *prepared.vehicleSources);
    SetRaceClips(mapInput, session, cellSize, prepared.vehicleName,
                 std::move(otherCars), definition);
    SetBlockMotion(mapInput, definition);
    definition.optimizedCpuStadiumSpecializationsEnabled =
            definition.otherCars.empty() &&
            definition.vehicle.tunings == nullptr &&
            route.vehicleModel == ::ReplayVehicleModel::StadiumCar;
    return std::nullopt;
}

// What a replay does not store of its race, as far as the recorded positions
// show it.
struct RaceAssumptions {
    std::uint32_t countdownMs = 0u;
    // ReplayValidationConfiguration::ghostClockMs.
    std::uint32_t ghostClockMs = 0u;
    RecordedDrive drive;

    bool NeedsFrameTimes() const {
        return !drive.clipStartDelays.empty() || drive.bodyAsOnGround ||
               !drive.ticksWithoutFrame.empty() ||
               !drive.ticksWithMoreFrames.empty();
    }
    bool HasDrive() const {
        return drive.raceClockMs != 0u || NeedsFrameTimes() ||
               !drive.scriptDraws.empty() || drive.scriptStart != nullptr;
    }
};

struct RaceValidation : ReplayFileValidationResult {
    RaceAssumptions assumed;
    // Valid also with nothing assumed.
    bool validWithoutAssumptions = false;
    bool gameOpensMap = true;
    std::optional<ReplayInvalidCause> cause;
};

std::optional<ValidationCause> ToPublicCause(
        const std::optional<ReplayInvalidCause> &cause) {
    if (!cause.has_value()) return std::nullopt;
    ValidationCause result;
    switch (cause->kind) {
    case ReplayInvalidCauseKind::StateReloaded:
        result.kind = ValidationCauseKind::StateReloaded;
        break;
    case ReplayInvalidCauseKind::PositionWritten:
        result.kind = ValidationCauseKind::PositionWritten;
        break;
    case ReplayInvalidCauseKind::OtherGameVersion:
        result.kind = ValidationCauseKind::OtherGameVersion;
        break;
    }
    result.atMs = cause->atMs;
    result.version = cause->version;
    return result;
}

// Builds the map and drives the recorded input on it, compared with the ghost:
// under `given` assumptions, or else those that repeat the recording.
Result<RaceValidation> ValidateInWorld(
        const ReplayFile &replayFile,
        const CGameCtnReplayMapInput &mapInput,
        const ReplayAssetRoute &route,
        const PreparedAssets &prepared,
        const ReplayIdentity &identity,
        const ValidationOptions &options,
        const ReplayValidationConfiguration &requestedConfiguration,
        MapWorldDifference *difference,
        const RaceAssumptions *given = nullptr) {
    // The twin backend's session runs FV optimized_cpu for loading and the
    // prestart and hands the timeline to the twin (ExecuteTwinTimeline).
    ReplaySimulationSession simulationSession(options.backend);
    CGameCtnReplayChallengeMapPreload preload;
    const ReplayChallengePreloadResult preloadResult = preload.Preload(
            mapInput,
            prepared.MapAssets(mapInput),
            *prepared.decorationAssets,
            simulationSession);
    if (preloadResult != ReplayChallengePreloadResult::Success) {
        ValidationError error =
                PreloadError(preloadResult, replayFile,
                             prepared.missingBlocks, identity);
        if ((options.backend == SimulationBackend::Cuda ||
             options.backend == SimulationBackend::Hip ||
             options.backend == SimulationBackend::Vulkan) &&
            !simulationSession.CudaInitializationDiagnostic().empty()) {
            error.diagnostic =
                    simulationSession.CudaInitializationDiagnostic();
        }
        return Result<RaceValidation>::Failure(
                std::move(error));
    }

    if (difference != nullptr) {
        *difference = WorldDifference(preload, prepared, replayFile);
    }

    ReplaySimulationDefinitionBuild definition =
            BuildReplaySimulationDefinition(
                    *prepared.vehicleSources, preload.WaterDefinition());
    if (!definition) {
        return Result<RaceValidation>::Failure(
                DefinitionError(definition.Error(), identity));
    }
    if (const auto error = SetMapOfRace(mapInput, route, prepared,
                                        simulationSession, preload.CellSize(),
                                        options.backend, definition.Value())) {
        return Result<RaceValidation>::Failure(
                DefinitionError(*error, identity));
    }

    simulationSession.ActivateStaticScene();
    SetStartLine(replayFile, mapInput, simulationSession, definition.Value());
    ReplayValidationConfiguration configuration = requestedConfiguration;
    RaceAssumptions assumed;
    if (given != nullptr) {
        assumed = *given;
        configuration.validationPrestartMs = given->countdownMs;
        configuration.ghostClockMs = given->ghostClockMs;
        SetRecordedDrive(given->drive, definition.Value());
    } else {
        configuration.ghostClockMs = RecordedClockMs(
                replayFile, route.validationMode, simulationSession,
                definition.Value(), requestedConfiguration);
    }
    const auto recordedCountdownMs = [&] {
        return RecordedCountdownMs(
                replayFile, route.validationMode, simulationSession,
                definition.Value(), configuration);
    };
    if (options.backend == SimulationBackend::Twin) {
        // The twin's own run cannot tell: it is never exact.
        if (given == nullptr) {
            configuration.validationPrestartMs = recordedCountdownMs();
        }
        simulationSession.ConfigureTwinTimeline(
                options.twin, configuration.validationPrestartMs);
    }
    const auto validate = [&] {
        return ValidateReplayFile(
                replayFile,
                route.validationMode,
                simulationSession,
                definition.Value(),
                configuration);
    };
    const std::uint32_t randomState =
            tmnf::simulation::CaptureGameRandomState();
    ReplayFileValidationBuild validation = validate();
    const bool validWithoutAssumptions =
            validation && given == nullptr &&
            validation.Value().validation.status ==
                    ReplayValidationStatus::Valid &&
            configuration.validationPrestartMs == StockCountdownMs &&
            configuration.ghostClockMs == 0u;
    if (validation && given == nullptr &&
        options.backend != SimulationBackend::Twin &&
        LeavesRecordingAtStart(validation.Value().validation)) {
        configuration.validationPrestartMs = recordedCountdownMs();
        if (configuration.validationPrestartMs !=
            requestedConfiguration.validationPrestartMs) {
            tmnf::simulation::RestoreGameRandomState(randomState);
            validation = validate();
        }
    }
    // Without a search the drive repeats all that can be told apart.
    assumed.drive.repeats = true;
    if (validation && given == nullptr &&
        CouldBeAnotherDrive(validation.Value().validation,
                            definition.Value())) {
        assumed.drive = FindRecordedDrive(
                replayFile, route.validationMode, simulationSession,
                definition.Value(), configuration);
        SetRecordedDrive(assumed.drive, definition.Value());
        if (assumed.HasDrive()) {
            tmnf::simulation::RestoreGameRandomState(randomState);
            validation = validate();
        }
    }
    if (!validation) {
        ValidationError error =
                ExecutionError(validation.Error(), identity,
                               options.backend);
        if (options.backend == SimulationBackend::Twin &&
            !simulationSession.TwinDiagnostic().empty()) {
            error.diagnostic = simulationSession.TwinDiagnostic();
        }
        if ((options.backend == SimulationBackend::Cuda ||
             options.backend == SimulationBackend::Hip ||
             options.backend == SimulationBackend::Vulkan) &&
            !simulationSession.CudaInitializationDiagnostic().empty()) {
            error.diagnostic =
                    simulationSession.CudaInitializationDiagnostic();
        }
        return Result<RaceValidation>::Failure(
                std::move(error));
    }
    assumed.countdownMs = configuration.validationPrestartMs;
    assumed.ghostClockMs = configuration.ghostClockMs;
    std::optional<ReplayInvalidCause> cause;
    if (given == nullptr && options.backend != SimulationBackend::Twin &&
        validation.Value().validation.wrongSimulation) {
        cause = FindInvalidCause(replayFile, route.validationMode,
                                 simulationSession, definition.Value(),
                                 configuration, validation.Value().validation);
    }
    return Result<RaceValidation>::Success(RaceValidation{
            std::move(validation).Value(), std::move(assumed),
            validWithoutAssumptions, preload.GameOpensMap(),
            std::move(cause)});
}

// Whether TMUnlimiter stored something in the map that only the mod builds.
bool HoldsTMUnlimiterContents(const ReplayFile &replay) noexcept {
    const TMUnlimiterMapSettings &stored = replay.MapInput().TMUnlimiter();
    return stored.version != ETMUnlimiterVersion::None &&
           stored.contents != 0u;
}

// The world to build a map in as far as the map itself tells, by the rules of
// TMUnlimiter: a recording can still have been driven in another one. Whether a
// block lies outside the map is only known once the map was built.
EMapWorld ExpectedWorld(const ReplayFile &replay,
                        const PreparedAssets &prepared,
                        bool blockOutsideMap = false) {
    const CGameCtnReplayMapInput &map = replay.MapInput();
    const ReplayArchiveIdentifier &identifier =
            replay.ChallengeMetadata().mapIdentifier;
    TMUnlimiterMapEvidence evidence;
    evidence.id = identifier.id;
    evidence.environment = identifier.collection;
    evidence.author = identifier.author;
    evidence.ownBlocks = prepared.mapAssets->Catalog();
    if (prepared.allEnvironmentAssets != nullptr) {
        evidence.allBlocks = prepared.allEnvironmentAssets->Catalog();
    }
    if (const auto decoration =
                prepared.decorationAssets->DecorationSize(map)) {
        evidence.decorationSize = decoration->gameMapSize;
    }
    evidence.blockOutsideMap = blockOutsideMap;
    return WorldOfTMUnlimiterVersion(
            RecognizeTMUnlimiterVersion(map, evidence));
}

// Whether version 1.3.0.2 makes another world of the map than 1.3.0.1.
bool TMUnlimiter1302Differs(const ReplayFile &replay) {
    if (TMUnlimiter1302RunsClipsDifferently(replay.MapInput().Clips())) {
        return true;
    }
    const std::vector<CGameCtnReplayMapInputBlock> &blocks =
            replay.MapInput().Blocks();
    return std::any_of(
            blocks.begin(), blocks.end(),
            [](const CGameCtnReplayMapInputBlock &block) {
                return block.Change() &&
                       TMUnlimiter1302TurnsDifferently(*block.Change());
            });
}

// Whether version 2.0 makes another race of a map of an older version.
bool TMUnlimiter20Differs(const ReplayFile &replay) {
    if (TMUnlimiter20RunsClipsDifferently(replay.MapInput().Clips())) {
        return true;
    }
    const std::vector<CGameCtnReplayMapInputBlock> &blocks =
            replay.MapInput().Blocks();
    return std::any_of(
            blocks.begin(), blocks.end(),
            [](const CGameCtnReplayMapInputBlock &block) {
                return block.Change() &&
                       TMUnlimiter20PlacesDifferently(*block.Change());
            });
}

// The worlds, other than the expected one, that a file can have been recorded
// in, the likelier first. A map says at most which version saved it, not which
// one was running when it was driven.
std::vector<EMapWorld> OtherWorlds(const ReplayFile &replay,
                                   EMapWorld expected,
                                   const MapWorldDifference &difference) {
    const TMUnlimiterMapSettings &stored = replay.MapInput().TMUnlimiter();
    // 2.0 stores everything it does, and builds the rest like the game.
    if (stored.version == ETMUnlimiterVersion::V20) return {};
    std::vector<EMapWorld> worlds;
    if (HoldsTMUnlimiterContents(replay)) {
        if (stored.version == ETMUnlimiterVersion::V13) {
            worlds.push_back(EMapWorld::TMUnlimiter13);
            if (TMUnlimiter1302Differs(replay)) {
                worlds.push_back(EMapWorld::TMUnlimiter1302);
            }
        } else {
            worlds.push_back(EMapWorld::TMUnlimiter);
            worlds.push_back(EMapWorld::TMUnlimiter13);
        }
        if (TMUnlimiter20Differs(replay)) {
            worlds.push_back(EMapWorld::TMUnlimiter20);
        }
        // The game reads such a map too, without what the mod stored. Of one
        // that 2.0 saved it only gets a placeholder.
        if (!stored.savedByVersion20) worlds.push_back(EMapWorld::Game);
    } else {
        if (difference.any || expected == EMapWorld::TMUnlimiter13) {
            worlds.push_back(EMapWorld::Game);
        }
        if (difference.any) worlds.push_back(EMapWorld::TMUnlimiter);
        worlds.push_back(EMapWorld::TMUnlimiter13);
        if (difference.size) worlds.push_back(EMapWorld::GameInMapSize);
    }
    worlds.erase(std::remove(worlds.begin(), worlds.end(), expected),
                 worlds.end());
    return worlds;
}

// Most files do not say whether TMUnlimiter was running while they were
// recorded, or which one, but the recording shows it: it was driven in the
// world that reproduces more of it, and in the likelier one when both do as
// well.
Result<RaceValidation> ValidateInRecordedWorld(
        const ReplayFile &replayFile,
        const ReplayAssetRoute &route,
        const PreparedAssets &prepared,
        const ReplayIdentity &identity,
        const ValidationOptions &options,
        const ReplayValidationConfiguration &configuration,
        EMapWorld *world) {
    *world = ExpectedWorld(replayFile, prepared);
    CGameCtnReplayMapInput map = replayFile.MapInput();
    SetWorld(*world, prepared, map);
    MapWorldDifference difference;
    Result<RaceValidation> best = ValidateInWorld(
            replayFile, map, route, prepared, identity, options,
            configuration, &difference);
    if (best && *world == EMapWorld::Game && !best.Value().gameOpensMap) {
        *world = EMapWorld::TMUnlimiter;
        map = replayFile.MapInput();
        SetWorld(*world, prepared, map);
        tmnf::simulation::ResetGameRandomSequence();
        best = ValidateInWorld(replayFile, map, route, prepared, identity,
                               options, configuration, &difference);
    }
    if (!best) return best;
    if (*world == EMapWorld::TMUnlimiter && !difference.any &&
        !HoldsTMUnlimiterContents(replayFile)) {
        // The older versions of the mod build this map as the game does.
        *world = EMapWorld::Game;
    }
    // Only TMUnlimiter can have made a map with blocks that lie outside it, so
    // it is the mod's as soon as the recording fits that too.
    const bool gameIsUnlikely =
            *world == EMapWorld::Game && difference.any &&
            ExpectedWorld(replayFile, prepared, difference.blockOutsideMap) !=
                    EMapWorld::Game;
    const bool approximate = options.backend == SimulationBackend::Twin;
    const auto fits = [approximate](const ReplayValidationResult &result) {
        return approximate ? result.status == ReplayValidationStatus::Valid
                           : ReproducesRecording(result);
    };
    if (!gameIsUnlikely && fits(best.Value().validation)) return best;

    std::vector<EMapWorld> others =
            OtherWorlds(replayFile, *world, difference);
    if (approximate && !others.empty()) {
        // The twin only follows a recording approximately: the exact engine
        // tells the worlds apart.
        ValidationOptions exactOptions = options;
        exactOptions.backend = SimulationBackend::OptimizedCpu;
        EMapWorld recorded = *world;
        tmnf::simulation::ResetGameRandomSequence();
        if (!ValidateInRecordedWorld(replayFile, route, prepared, identity,
                                     exactOptions, configuration,
                                     &recorded) ||
            recorded == *world) {
            return best;
        }
        others = {recorded};
    }
    for (const EMapWorld other : others) {
        map = replayFile.MapInput();
        SetWorld(other, prepared, map);
        tmnf::simulation::ResetGameRandomSequence();
        Result<RaceValidation> next = ValidateInWorld(
                replayFile, map, route, prepared, identity, options,
                configuration, nullptr);
        if (!next ||
            (other == EMapWorld::Game && !next.Value().gameOpensMap)) {
            continue;
        }
        const ReplayValidationResult &result = next.Value().validation;
        if (approximate || ReproducesRecording(result)) {
            *world = other;
            return next;
        }
        if (result.reproducedSamples > best.Value().validation.reproducedSamples) {
            *world = other;
            best = std::move(next);
        }
    }
    return best;
}

// Whether TMUnlimiter 0.6 or 0.7 can have stored more of the replay's map in the
// player's own file of it: the later versions store all in the replay as well.
bool CouldNeedPlayerFile(const ValidationState &context,
                         const ReplayFile &replay) {
    return context.mapFileProvider &&
           !replay.ChallengeMetadata().mapIdentifier.id.empty() &&
           replay.MapInput().TMUnlimiter().version ==
                   ETMUnlimiterVersion::None;
}

struct PlayerMap {
    CGameCtnReplayMapInput map;
    std::string path;  // of the player's file
};

// The replay's map with what TMUnlimiter 0.6 or 0.7 only stored in the map's own
// file, when the player has that file and it holds any of it.
std::optional<PlayerMap> MapFromPlayerFile(
        const ValidationState &context,
        const ReplayFile &replay) {
    const std::string &identifier = replay.ChallengeMetadata().mapIdentifier.id;
    if (!CouldNeedPlayerFile(context, replay)) return std::nullopt;
    std::optional<PlayerMap> found;
    context.mapFileProvider(identifier, [&](ByteView file,
                                            const std::string &path) {
        ReplayFile original;
        if (found.has_value() ||
            ReadChallengeBytes(
                    reinterpret_cast<const std::uint8_t *>(file.data),
                    file.size, &original) != ReplayFileReadError::Success ||
            original.ChallengeMetadata().mapIdentifier.id != identifier) {
            return;
        }
        CGameCtnReplayMapInput map = replay.MapInput();
        if (map.TakeBlockMarks(original.MapInput())) {
            found = PlayerMap{std::move(map), path};
        }
    });
    return found;
}

// How the map was when the recording was made.
struct RecordedMap {
    EMapWorld world = EMapWorld::Game;
    // Set when only the player's own file of the map has all of it.
    std::optional<PlayerMap> playerFile;
    // Whether the recording is repeated on it, and else the player's file that
    // was tried for more of the map.
    bool repeats = false;
    std::string triedFile;
    // The map as the replay has it, if playerFile is set.
    std::optional<CGameCtnReplayMapInput> stored = std::nullopt;
};

// Validates in the recorded world, and when that does not repeat the recording
// also on the map of the player's own file; that one counts when more of the
// recording is repeated on it. `replay` then has it.
Result<RaceValidation> ValidateOnRecordedMap(
        const ValidationState &context,
        ReplayFile &replay,
        const ReplayAssetRoute &route,
        const PreparedAssets &prepared,
        const ReplayIdentity &identity,
        const ValidationOptions &options,
        const ReplayValidationConfiguration &configuration,
        RecordedMap *recorded) {
    Result<RaceValidation> validation = ValidateInRecordedWorld(
            replay, route, prepared, identity, options, configuration,
            &recorded->world);
    // The twin's own run is never exact.
    const bool approximate = options.backend == SimulationBackend::Twin;
    const auto repeats = [&](const ReplayValidationResult &result) {
        return approximate ? result.status == ReplayValidationStatus::Valid
                           : ReproducesRecording(result);
    };
    if (validation && repeats(validation.Value().validation)) {
        recorded->repeats = true;
        return validation;
    }
    std::optional<PlayerMap> playerFile =
            MapFromPlayerFile(context, replay);
    if (!playerFile.has_value()) return validation;
    recorded->triedFile = playerFile->path;
    CGameCtnReplayMapInput stored = replay.MapInput();
    replay.SetMapInput(playerFile->map);
    EMapWorld world = EMapWorld::Game;
    tmnf::simulation::ResetGameRandomSequence();
    Result<RaceValidation> second = ValidateInRecordedWorld(
            replay, route, prepared, identity, options, configuration, &world);
    const bool better =
            second &&
            (!validation ||
             (approximate
                      ? repeats(second.Value().validation)
                      : second.Value().validation.reproducedSamples >
                                validation.Value()
                                        .validation.reproducedSamples));
    if (!better) {
        replay.SetMapInput(std::move(stored));
        return validation;
    }
    recorded->world = world;
    recorded->playerFile = std::move(playerFile);
    recorded->stored = std::move(stored);
    return second;
}

// The version of the mod that builds a map as `world`, as far as it is known.
std::string TMUnlimiterVersionOf(const ReplayFile &replay, EMapWorld world) {
    switch (world) {
    case EMapWorld::TMUnlimiter13: return "1.3";
    case EMapWorld::TMUnlimiter1302: return "1.3.0.2";
    case EMapWorld::TMUnlimiter20: return "2.0";
    case EMapWorld::GameInMapSize: return {};
    case EMapWorld::TMUnlimiter:
    case EMapWorld::Game: break;
    }
    switch (replay.MapInput().TMUnlimiter().version) {
    case ETMUnlimiterVersion::V04: return "0.4";
    case ETMUnlimiterVersion::V06: return "0.6";
    case ETMUnlimiterVersion::V07: return "0.7";
    case ETMUnlimiterVersion::V11: return "1.1";
    case ETMUnlimiterVersion::V12: return "1.2";
    case ETMUnlimiterVersion::V13: return "1.3";
    case ETMUnlimiterVersion::V20: return "2.0";
    case ETMUnlimiterVersion::None: break;
    }
    return {};
}

// What a valid replay needs of the assumptions it was validated with. The game
// makes none, so there are some only when it finds the replay invalid.
std::vector<ValidationCaveat> CaveatsOf(
        const ReplayFile &replay,
        const ReplayAssetRoute &route,
        const PreparedAssets &prepared,
        const ReplayIdentity &identity,
        const ValidationOptions &options,
        const ReplayValidationConfiguration &configuration,
        const RecordedMap &recorded,
        const RaceValidation &validation) {
    struct Assumed {
        EMapWorld world;
        bool playerFile;
        RaceAssumptions race;
    };
    using Kind = ValidationCaveatKind;
    Assumed assumed{recorded.world, recorded.playerFile.has_value(),
                    validation.assumed};
    // What 2.0 saves is in the map for the mod alone, also when an older version
    // made it. The game only gets a placeholder of it. A plain map stays one.
    const TMUnlimiterMapSettings &settings = replay.MapInput().TMUnlimiter();
    const bool onlyForMod = settings.version == ETMUnlimiterVersion::V20 ||
                            (settings.savedByVersion20 &&
                             settings.version != ETMUnlimiterVersion::None);
    if (!onlyForMod && !assumed.playerFile &&
        assumed.world == EMapWorld::Game &&
        validation.validWithoutAssumptions) {
        return {};
    }

    const auto has = [onlyForMod](const Assumed &of, Kind kind) {
        const RecordedDrive &drive = of.race.drive;
        switch (kind) {
        case Kind::CountdownLength:
            return of.race.countdownMs != StockCountdownMs;
        case Kind::MapWorld: return onlyForMod || of.world != EMapWorld::Game;
        case Kind::MapFile: return of.playerFile;
        case Kind::RaceClock: return drive.raceClockMs != 0u;
        case Kind::RecordingClock: return of.race.ghostClockMs != 0u;
        case Kind::FrameTimes: return of.race.NeedsFrameTimes();
        case Kind::RandomNumbers: return !drive.scriptDraws.empty();
        case Kind::ScriptState: return drive.scriptStart != nullptr;
        case Kind::PuzzleMap: break;  // not assumed for a run
        }
        return false;
    };
    const auto drop = [](Assumed &from, Kind kind) {
        RecordedDrive &drive = from.race.drive;
        switch (kind) {
        case Kind::CountdownLength:
            from.race.countdownMs = StockCountdownMs;
            break;
        case Kind::MapWorld: from.world = EMapWorld::Game; break;
        case Kind::MapFile: from.playerFile = false; break;
        case Kind::RaceClock: drive.raceClockMs = 0u; break;
        case Kind::RecordingClock: from.race.ghostClockMs = 0u; break;
        case Kind::FrameTimes:
            drive.clipStartDelays.clear();
            drive.bodyAsOnGround = false;
            drive.ticksWithoutFrame.clear();
            drive.ticksWithMoreFrames.clear();
            break;
        case Kind::RandomNumbers: drive.scriptDraws.clear(); break;
        case Kind::ScriptState: drive.scriptStart = nullptr; break;
        case Kind::PuzzleMap: break;
        }
    };
    ValidationOptions exact = options;
    if (exact.backend != SimulationBackend::Reference) {
        exact.backend = SimulationBackend::OptimizedCpu;
    }
    const auto accepts = [&](const Assumed &with) {
        CGameCtnReplayMapInput map =
                !with.playerFile && recorded.stored.has_value()
                        ? *recorded.stored
                        : replay.MapInput();
        SetWorld(with.world, prepared, map);
        tmnf::simulation::ResetGameRandomSequence();
        const Result<RaceValidation> run = ValidateInWorld(
                replay, map, route, prepared, identity, exact, configuration,
                nullptr, &with.race);
        return run &&
               (with.world != EMapWorld::Game || run.Value().gameOpensMap) &&
               run.Value().validation.status == ReplayValidationStatus::Valid;
    };
    constexpr Kind Kinds[] = {
            Kind::CountdownLength, Kind::MapWorld,       Kind::MapFile,
            Kind::RaceClock,       Kind::RecordingClock, Kind::FrameTimes,
            Kind::RandomNumbers,   Kind::ScriptState};
    const auto count = [&](const Assumed &of) {
        return std::count_if(std::begin(Kinds), std::end(Kinds),
                             [&](Kind kind) { return has(of, kind); });
    };
    if (count(assumed) == 0) return {};
    if (!onlyForMod) {
        Assumed nothing = assumed;
        for (const Kind kind : Kinds) drop(nothing, kind);
        if (accepts(nothing)) return {};
    }
    // The last one that is left is needed.
    for (const Kind kind : Kinds) {
        if (!has(assumed, kind) || count(assumed) == 1 ||
            (kind == Kind::MapWorld && onlyForMod)) {
            continue;
        }
        Assumed fewer = assumed;
        drop(fewer, kind);
        if (accepts(fewer)) assumed = std::move(fewer);
    }

    std::vector<ValidationCaveat> caveats;
    for (const Kind kind : Kinds) {
        if (!has(assumed, kind)) continue;
        ValidationCaveat caveat;
        caveat.kind = kind;
        if (kind == Kind::CountdownLength) {
            caveat.recordedMs = assumed.race.countdownMs;
            caveat.stockMs = StockCountdownMs;
        } else if (kind == Kind::RaceClock) {
            const std::uint32_t clockMs = assumed.race.drive.raceClockMs;
            if (clockMs < LongRunningClockMs / 2u) caveat.recordedMs = clockMs;
        } else if (kind == Kind::RecordingClock) {
            caveat.recordedMs = assumed.race.ghostClockMs;
        } else if (kind == Kind::MapWorld) {
            caveat.world = ToPublicMapWorld(assumed.world);
            caveat.version = TMUnlimiterVersionOf(replay, assumed.world);
        }
        caveats.push_back(std::move(caveat));
    }
    return caveats;
}

Result<ValidationReport> RunReplayValidation(
        ValidationState &context,
        ByteView replayBytes,
        const ReplayIdentity &identity,
        const ValidationOptions &options) {
    ReplayFile replayFile;
    const ReplayFileReadError readError = ReadReplayBytes(
            reinterpret_cast<const std::uint8_t *>(replayBytes.data),
            replayBytes.size,
            &replayFile);
    if (readError != ReplayFileReadError::Success) {
        return Result<ValidationReport>::Failure(
                ReplayDecodeError(readError, identity));
    }

    ReplayAssetRoute route;
    const ReplayAssetRouteResult routeResult =
            BuildReplayAssetRoute(replayFile, &route);
    if (routeResult != ReplayAssetRouteResult::Success) {
        return Result<ValidationReport>::Failure(
                ReplayRouteError(routeResult, identity, replayFile));
    }
    if ((options.backend == SimulationBackend::Cuda ||
         options.backend == SimulationBackend::Hip) &&
        !IsCudaSupportedRoute(route)) {
        return Result<ValidationReport>::Failure(
                CudaScopeError(route, identity, options.backend));
    }
    if (options.backend == SimulationBackend::Twin) {
        if (!IsTwinSupportedRoute(route)) {
            return Result<ValidationReport>::Failure(
                    TwinScopeError(route, identity));
        }
        std::optional<ValidationError> unavailable =
                TwinAvailabilityError(options, identity);
        if (unavailable.has_value()) {
            return Result<ValidationReport>::Failure(
                    std::move(*unavailable));
        }
    }

    const ReplayValidationConfiguration configuration =
            ValidationConfiguration(options);
    std::optional<ReplayFileValidationResult> compatibility =
            ClassifyReplayCompatibility(replayFile, configuration);
    if (compatibility.has_value()) {
        return Result<ValidationReport>::Success(ToPublicReport(
                identity, *compatibility, replayFile, route));
    }
    std::optional<ReplayFileValidationResult> inputAvailability =
            ClassifyReplayInputAvailability(replayFile, configuration);
    if (inputAvailability.has_value()) {
        return Result<ValidationReport>::Success(ToPublicReport(
                identity, *inputAvailability, replayFile, route));
    }

    Result<PreparedAssets> preparedResult =
            PrepareAssets(
                    context, route, replayFile.MapInput(), identity);
    if (!preparedResult) {
        return Result<ValidationReport>::Failure(
                std::move(preparedResult).Error());
    }
    const PreparedAssets prepared = preparedResult.Value();

    RecordedMap recorded;
    Result<RaceValidation> validation = ValidateOnRecordedMap(
            context, replayFile, route, prepared, identity, options,
            configuration, &recorded);
    if (!validation) {
        return Result<ValidationReport>::Failure(
                std::move(validation).Error());
    }
    ValidationReport report =
            ToPublicReport(identity, validation.Value(), replayFile, route);
    report.mapWorld = ToPublicMapWorld(recorded.world);
    report.usesPlayerMapFile = recorded.playerFile.has_value();
    report.notSimulated = NotSimulated(replayFile, options.backend);
    const RecordedDrive &drive = validation.Value().assumed.drive;
    if (!drive.repeats) {
        AddWhyNotRepeated(report.notSimulated, replayFile.MapInput().Clips(),
                          drive.scriptsStopped);
    }
    if (report.valid) {
        report.caveats = CaveatsOf(replayFile, route, prepared, identity,
                                   options, configuration, recorded,
                                   validation.Value());
        if (report.metadata.playMode == PlayMode::Puzzle) {
            report.caveats.push_back({ValidationCaveatKind::PuzzleMap});
        }
    } else if (report.wrongSimulation) {
        report.cause = ToPublicCause(validation.Value().cause);
    }
    report.missingBlocks = prepared.missingBlocks;
    return Result<ValidationReport>::Success(std::move(report));
}

}  // namespace

std::vector<TMUnlimiterFeature> TMUnlimiterFeaturesNotSimulated(
        ByteView file) {
    if (!file.IsValid() || file.size == 0u) return {};
    const auto *bytes = reinterpret_cast<const std::uint8_t *>(file.data);
    ReplayFile replay;
    if (ReadReplayBytes(bytes, file.size, &replay) !=
                ReplayFileReadError::Success &&
        ReadChallengeBytes(bytes, file.size, &replay) !=
                ReplayFileReadError::Success) {
        return {};
    }
    return NotSimulated(replay, SimulationBackend::OptimizedCpu);
}

namespace experimental {

namespace {

constexpr std::uint32_t SandboxInputTimeBaseMs = 100000u;
constexpr std::uint32_t SandboxRuntimeCloneSchema = 1u;

PhysicsSandboxError SandboxError(
        PhysicsSandboxErrorCode code,
        const char *diagnostic,
        ValidationError validationError = {}) {
    PhysicsSandboxError error;
    error.code = code;
    error.validationError = std::move(validationError);
    error.diagnostic = diagnostic == nullptr ? "" : diagnostic;
    return error;
}

// Keys that do nothing but on a map whose scripts read them.
bool IsScriptKey(ReplayInputActionKind action) {
    return action == ReplayInputActionKind::Horn ||
           action == ReplayInputActionKind::TMUnlimiterKey1 ||
           action == ReplayInputActionKind::TMUnlimiterKey2;
}

PhysicsSandboxInputAction ToSandboxAction(ReplayInputActionKind action) {
    switch (action) {
    case ReplayInputActionKind::Accelerate:
        return PhysicsSandboxInputAction::Accelerate;
    case ReplayInputActionKind::Gas: return PhysicsSandboxInputAction::Gas;
    case ReplayInputActionKind::Brake: return PhysicsSandboxInputAction::Brake;
    case ReplayInputActionKind::Steer: return PhysicsSandboxInputAction::Steer;
    case ReplayInputActionKind::SteerLeft:
        return PhysicsSandboxInputAction::SteerLeft;
    case ReplayInputActionKind::SteerRight:
        return PhysicsSandboxInputAction::SteerRight;
    case ReplayInputActionKind::RaceRunning:
        return PhysicsSandboxInputAction::RaceRunning;
    case ReplayInputActionKind::FinishLine:
        return PhysicsSandboxInputAction::FinishLine;
    case ReplayInputActionKind::Respawn:
        return PhysicsSandboxInputAction::Respawn;
    case ReplayInputActionKind::Horn: return PhysicsSandboxInputAction::Horn;
    case ReplayInputActionKind::TMUnlimiterKey1:
        return PhysicsSandboxInputAction::TMUnlimiterKey1;
    case ReplayInputActionKind::TMUnlimiterKey2:
        return PhysicsSandboxInputAction::TMUnlimiterKey2;
    case ReplayInputActionKind::Unmapped:
        return PhysicsSandboxInputAction::Unmapped;
    }
    return PhysicsSandboxInputAction::Unmapped;
}

ReplayInputActionKind FromSandboxAction(PhysicsSandboxInputAction action) {
    switch (action) {
    case PhysicsSandboxInputAction::Accelerate:
        return ReplayInputActionKind::Accelerate;
    case PhysicsSandboxInputAction::Gas: return ReplayInputActionKind::Gas;
    case PhysicsSandboxInputAction::Brake: return ReplayInputActionKind::Brake;
    case PhysicsSandboxInputAction::Steer: return ReplayInputActionKind::Steer;
    case PhysicsSandboxInputAction::SteerLeft:
        return ReplayInputActionKind::SteerLeft;
    case PhysicsSandboxInputAction::SteerRight:
        return ReplayInputActionKind::SteerRight;
    case PhysicsSandboxInputAction::RaceRunning:
        return ReplayInputActionKind::RaceRunning;
    case PhysicsSandboxInputAction::FinishLine:
        return ReplayInputActionKind::FinishLine;
    case PhysicsSandboxInputAction::Respawn:
        return ReplayInputActionKind::Respawn;
    case PhysicsSandboxInputAction::Horn: return ReplayInputActionKind::Horn;
    case PhysicsSandboxInputAction::TMUnlimiterKey1:
        return ReplayInputActionKind::TMUnlimiterKey1;
    case PhysicsSandboxInputAction::TMUnlimiterKey2:
        return ReplayInputActionKind::TMUnlimiterKey2;
    case PhysicsSandboxInputAction::Unmapped:
        return ReplayInputActionKind::Unmapped;
    }
    return ReplayInputActionKind::Unmapped;
}

PhysicsSandboxInputValue ToSandboxValue(
        const ReplayInputActionValue &value) {
    PhysicsSandboxInputValue result;
    switch (value.Kind()) {
    case ReplayInputActionValueKind::None:
        result.kind = PhysicsSandboxInputValueKind::None;
        break;
    case ReplayInputActionValueKind::Analog:
        result.kind = PhysicsSandboxInputValueKind::Analog;
        result.analog = value.AnalogValue();
        break;
    case ReplayInputActionValueKind::Switch:
        result.kind = PhysicsSandboxInputValueKind::Switch;
        if (!value.IsActive()) {
            result.switchState = PhysicsSandboxSwitchState::Released;
        } else if (value.IsCanonicalPress()) {
            result.switchState = PhysicsSandboxSwitchState::Pressed;
        } else {
            result.switchState =
                    PhysicsSandboxSwitchState::NonCanonicalActive;
        }
        break;
    }
    return result;
}

PhysicsSandboxTransform ToPublicTransform(const GmIso4 &iso) {
    return {ToPublicVector(iso.rotation.basisX),
            ToPublicVector(iso.rotation.basisY),
            ToPublicVector(iso.rotation.basisZ),
            ToPublicVector(iso.translation)};
}

GmVec3 ToEngineVector(const Vector3 &value) {
    return {value.x, value.y, value.z};
}

// The car's shapes and engine. The caller knows which model it is.
PhysicsSandboxOtherCar SandboxCar(const VehicleSimulationDefinition &vehicle) {
    PhysicsSandboxOtherCar car;
    const std::vector<VehicleCollisionShapeEntry> &shapes =
            vehicle.collisionModel.ShapesInArchiveOrder();
    std::vector<GmIso4> absolutePoses;
    absolutePoses.reserve(shapes.size());
    car.carEllipsoids.reserve(shapes.size());
    car.engineRevsMaximum = vehicle.tuning.gearedDrive.input.engineInputMaximum;
    for (const VehicleCollisionShapeEntry &entry : shapes) {
        GmIso4 absolutePose = entry.shape.localPose;
        if (entry.parentShapeIndex.has_value()) {
            absolutePose.Mult(absolutePoses[*entry.parentShapeIndex]);
        }
        absolutePoses.push_back(absolutePose);

        GmVec3 center;
        center.SetMult(entry.shape.localBounds.center, absolutePose);
        GmQuat rotation;
        rotation.Set(absolutePose.rotation);
        rotation.Normalize();
        const GmVec3 &halfExtents = entry.shape.localBounds.halfExtents;
        car.carEllipsoids.push_back({
                rotation.x,
                rotation.y,
                rotation.z,
                rotation.w,
                ToPublicVector(center),
                {std::fabs(halfExtents.x),
                 std::fabs(halfExtents.y),
                 std::fabs(halfExtents.z)},
                entry.shape.surfaceType ==
                        static_cast<std::uint32_t>(
                                GmSurf::EGmSurfType::Sphere)});
    }
    // the wheels' (FillWheelShapes' order)
    const auto &wheels = vehicle.wheels.wheels;
    for (std::size_t wheel = 0u; wheel < car.carWheelShapes.size() && wheel < wheels.size(); ++wheel) {
        for (std::size_t index = 0u; index < shapes.size(); ++index) {
            if (shapes[index].wheelRole.has_value() && *shapes[index].wheelRole == wheels[wheel].collisionRole) {
                car.carWheelShapes[wheel] = static_cast<std::int32_t>(index);
                break;
            }
        }
    }
    return car;
}

PhysicsSandboxSceneView BuildSandboxScene(
        const ReplaySimulationSession &session,
        const ReplaySimulationDefinition &definition) {
    PhysicsSandboxSceneView scene;
    const std::vector<ReplayStaticCollisionTriangle> &triangles =
            session.StaticCollisionTriangles();
    scene.collisionTriangles.reserve(triangles.size());
    for (const ReplayStaticCollisionTriangle &triangle : triangles) {
        scene.collisionTriangles.push_back({
                ToPublicVector(triangle.a),
                ToPublicVector(triangle.b),
                ToPublicVector(triangle.c),
                triangle.material,
                triangle.helper,
                triangle.blockMotion});
    }
    for (const ReplayBlockMotion &moving : session.BlockMotions()) {
        PhysicsSandboxBlockMotion motion;
        for (const tmunlimiter_motion::Key &key :
             TMUnlimiterMotionKeys(*moving.mover.motion)) {
            motion.keys.push_back({key.timeMs, ToPublicVector(key.position),
                                   ToPublicVector(key.angles)});
        }
        motion.wave = static_cast<std::uint32_t>(moving.mover.motion->wave);
        motion.blockTransform = ToPublicTransform(moving.mover.blockLocation);
        motion.restTransform = ToPublicTransform(moving.rest);
        scene.blockMotions.push_back(std::move(motion));
    }
    scene.blockClockWaitsForStart = definition.blocksMoveFromRaceStart;

    for (const ReplayCheckpointTriggerSurface &surface :
         session.CheckpointTriggerSurfaces()) {
        PhysicsSandboxCheckpointTrigger trigger;
        trigger.role = surface.role;
        trigger.checkpointSlot = surface.checkpointSlot;
        trigger.blockMotion = surface.blockMotion;
        trigger.triangles.reserve(surface.triangles.size());
        for (const ReplayStaticCollisionTriangle &triangle :
             surface.triangles) {
            trigger.triangles.push_back({ToPublicVector(triangle.a),
                                         ToPublicVector(triangle.b),
                                         ToPublicVector(triangle.c)});
            trigger.triangles.back().blockMotion = surface.blockMotion;
        }
        scene.checkpointTriggers.push_back(std::move(trigger));
    }

    PhysicsSandboxOtherCar own = SandboxCar(definition.vehicle);
    scene.carEllipsoids = std::move(own.carEllipsoids);
    scene.carWheelShapes = own.carWheelShapes;
    scene.engineRevsMaximum = own.engineRevsMaximum;
    for (const RaceCarChoice &other : definition.otherCars) {
        scene.otherCars.push_back(SandboxCar(other.vehicle));
        scene.otherCars.back().model =
                ToPublicVehicleModel(DecodeReplayVehicleModel(other.name));
    }
    return scene;
}

// No calculated position goes in: its last digit is the compiler's. The blocks
// are as the replay or the player's own file has them.
std::uint64_t MapFingerprint(const PhysicsSandboxSceneView &scene,
                             const CGameCtnReplayMapInput &map) {
    std::uint64_t hash = 0xcbf29ce484222325u;  // FNV-1a
    const auto number = [&hash](std::uint64_t value) {
        for (int byte = 0; byte < 8; ++byte) {
            hash = (hash ^ ((value >> (8 * byte)) & 0xffu)) * 0x100000001b3u;
        }
    };
    const auto text = [&hash, &number](const std::string &value) {
        number(value.size());
        for (const char letter : value) {
            hash = (hash ^ static_cast<std::uint8_t>(letter)) *
                   0x100000001b3u;
        }
    };
    number(static_cast<std::uint64_t>(scene.raceRules.mapWorld));
    number(map.BlockCount());
    for (const CGameCtnReplayMapInputBlock &block : map.Blocks()) {
        text(block.Identifier().Name());
        text(block.CustomAuthor().value_or(std::string()));
        number(static_cast<std::uint64_t>(block.Coordinate().x) << 32u |
               block.Coordinate().y);
        number(static_cast<std::uint64_t>(block.Coordinate().z) << 32u |
               static_cast<std::uint32_t>(block.Direction()) << 1u |
               (block.Change().has_value() && block.Change()->inverted
                        ? 1u
                        : 0u));
    }
    number(scene.collisionTriangles.size());
    for (const PhysicsSandboxCollisionTriangle &triangle :
         scene.collisionTriangles) {
        number(static_cast<std::uint64_t>(triangle.material) << 33u |
               static_cast<std::uint64_t>(triangle.helper) << 32u |
               static_cast<std::uint32_t>(triangle.blockMotion));
    }
    number(scene.blockMotions.size());
    number(scene.checkpointTriggers.size());
    for (const PhysicsSandboxCheckpointTrigger &trigger :
         scene.checkpointTriggers) {
        number(static_cast<std::uint64_t>(trigger.role) << 32u |
               static_cast<std::uint32_t>(trigger.triangles.size()));
    }
    return hash;
}

ReplayInputActionValue FromSandboxValue(
        const PhysicsSandboxInputValue &value) {
    switch (value.kind) {
    case PhysicsSandboxInputValueKind::None:
        return ReplayInputActionValue::None();
    case PhysicsSandboxInputValueKind::Analog:
        return ReplayInputActionValue::Analog(value.analog);
    case PhysicsSandboxInputValueKind::Switch:
        switch (value.switchState) {
        case PhysicsSandboxSwitchState::Released:
            return ReplayInputActionValue::Switch(
                    ReplayInputSwitchState::Released);
        case PhysicsSandboxSwitchState::Pressed:
            return ReplayInputActionValue::Switch(
                    ReplayInputSwitchState::Pressed);
        case PhysicsSandboxSwitchState::NonCanonicalActive:
            return ReplayInputActionValue::Switch(
                    ReplayInputSwitchState::NonCanonicalActive);
        }
    }
    return ReplayInputActionValue::None();
}

bool SameInputEvent(const PhysicsSandboxInputEvent &left,
                    const PhysicsSandboxInputEvent &right) {
    return left.timeMs == right.timeMs && left.action == right.action &&
           left.value.kind == right.value.kind &&
           left.value.switchState == right.value.switchState &&
           left.value.analog == right.value.analog;
}

constexpr std::uint64_t TMUnlimiterFingerprint = 0x544d556e6c696d69ull;

std::uint64_t Fingerprint(ByteView bytes) {
    constexpr std::uint64_t Offset = 1469598103934665603ull;
    constexpr std::uint64_t Prime = 1099511628211ull;
    std::uint64_t result = Offset;
    for (std::size_t index = 0u; index < bytes.size; ++index) {
        result ^= static_cast<std::uint8_t>(bytes.data[index]);
        result *= Prime;
    }
    return result;
}

// The answers of MapOfRecording.
class KnownRecordedMaps {
public:
    std::optional<RecordedMap> Find(std::uint64_t replayFingerprint) {
        const std::lock_guard<std::mutex> lock(mutex_);
        for (const auto &entry : known_) {
            if (entry.first == replayFingerprint) return entry.second;
        }
        return std::nullopt;
    }

    void Add(std::uint64_t replayFingerprint, RecordedMap map) {
        constexpr std::size_t Limit = 256u;
        const std::lock_guard<std::mutex> lock(mutex_);
        for (auto &entry : known_) {
            if (entry.first == replayFingerprint) {
                entry.second = std::move(map);
                return;
            }
        }
        if (known_.size() >= Limit) known_.erase(known_.begin());
        known_.emplace_back(replayFingerprint, std::move(map));
    }

private:
    std::mutex mutex_;
    std::vector<std::pair<std::uint64_t, RecordedMap>> known_;
};

KnownRecordedMaps &KnownMaps() {
    static KnownRecordedMaps maps;
    return maps;
}

// The recorded drives that were looked for, by all that the answer depends on:
// on a map with scripts the search takes seconds, and the same replay is opened
// again for every backend and every time the player comes back to it.
struct RecordedDriveQuestion {
    std::uint64_t replayFingerprint = 0u;
    EMapWorld world = EMapWorld::Game;
    std::string playerMapFile;
    std::vector<std::string> missingBlocks;
    std::size_t blocks = 0u;
    std::size_t triangles = 0u;
    std::uint32_t tickDurationMs = 0u;
    std::uint32_t prestartMs = 0u;
    std::uint32_t raceClockMs = 0u;
    std::uint32_t ghostClockMs = 0u;
    bool wholeRace = false;

    bool operator==(const RecordedDriveQuestion &other) const {
        return replayFingerprint == other.replayFingerprint &&
               world == other.world && playerMapFile == other.playerMapFile &&
               missingBlocks == other.missingBlocks &&
               blocks == other.blocks && triangles == other.triangles &&
               tickDurationMs == other.tickDurationMs &&
               prestartMs == other.prestartMs &&
               raceClockMs == other.raceClockMs &&
               ghostClockMs == other.ghostClockMs &&
               wholeRace == other.wholeRace;
    }
};

class KnownRecordedDrives {
public:
    std::optional<RecordedDrive> Find(const RecordedDriveQuestion &question) {
        const std::lock_guard<std::mutex> lock(mutex_);
        for (const auto &entry : known_) {
            if (entry.first == question) return entry.second;
        }
        return std::nullopt;
    }

    void Add(RecordedDriveQuestion question, const RecordedDrive &drive) {
        constexpr std::size_t Limit = 32u;
        const std::lock_guard<std::mutex> lock(mutex_);
        for (const auto &entry : known_) {
            if (entry.first == question) return;
        }
        if (known_.size() >= Limit) known_.erase(known_.begin());
        known_.emplace_back(std::move(question), drive);
    }

private:
    std::mutex mutex_;
    std::vector<std::pair<RecordedDriveQuestion, RecordedDrive>> known_;
};

KnownRecordedDrives &KnownDrives() {
    static KnownRecordedDrives drives;
    return drives;
}

// The remembered answer. One that does not repeat the recording is asked again
// once the player has a file of the map that was not tried: they put it into
// their folder after they opened the replay.
std::optional<RecordedMap> FindKnownMap(const ValidationState &context,
                                        const ReplayFile &replay,
                                        std::uint64_t replayFingerprint) {
    std::optional<RecordedMap> known = KnownMaps().Find(replayFingerprint);
    if (known.has_value() && !known->repeats &&
        !known->playerFile.has_value()) {
        const std::optional<PlayerMap> file =
                MapFromPlayerFile(context, replay);
        if (file.has_value() && file->path != known->triedFile) {
            return std::nullopt;
        }
    }
    return known;
}

// How the map was when a replay was recorded; `replay` gets the player's map
// file when that is it. Every sandbox of a replay asks (the race view, each
// search thread), so the answer is remembered.
RecordedMap MapOfRecording(
        const ValidationState &context,
        ReplayFile &replay,
        std::uint64_t replayFingerprint,
        const ReplayAssetRoute &route,
        const PreparedAssets &prepared,
        const ReplayIdentity &identity) {
    if (std::optional<RecordedMap> known =
                FindKnownMap(context, replay, replayFingerprint)) {
        if (known->playerFile.has_value()) {
            replay.SetMapInput(known->playerFile->map);
        }
        return *std::move(known);
    }
    const std::uint32_t randomState =
            tmnf::simulation::CaptureGameRandomState();
    RecordedMap recorded{ExpectedWorld(replay, prepared), std::nullopt,
                         false, {}};
    bool decided = false;
    {
        tmnf::simulation::DeterministicExecutionScope deterministicScope;
        if (deterministicScope.Established()) {
            ValidationOptions options;
            options.backend = SimulationBackend::OptimizedCpu;
            decided = static_cast<bool>(ValidateOnRecordedMap(
                    context, replay, route, prepared, identity, options,
                    ValidationConfiguration(options), &recorded));
        }
    }
    tmnf::simulation::RestoreGameRandomState(randomState);
    if (decided) KnownMaps().Add(replayFingerprint, recorded);
    return recorded;
}

}  // namespace

namespace {

struct SandboxInputWindow {
    std::int64_t minimumTimeMs = 0;
    std::int64_t maximumTimeMs = 0;
    std::vector<PhysicsSandboxInputEvent> events;
};

// Time-ordered input events of one array.
struct SandboxInputSpan {
    const PhysicsSandboxInputEvent *first = nullptr;
    const PhysicsSandboxInputEvent *last = nullptr;

    const PhysicsSandboxInputEvent *begin() const noexcept { return first; }
    const PhysicsSandboxInputEvent *end() const noexcept { return last; }

    SandboxInputSpan Before(std::int64_t timeMs) const {
        return {first, std::lower_bound(
                first, last, timeMs,
                [](const PhysicsSandboxInputEvent &event,
                   std::int64_t limitMs) {
                    return event.timeMs < limitMs;
                })};
    }

    SandboxInputSpan After(std::int64_t timeMs) const {
        return {std::upper_bound(
                first, last, timeMs,
                [](std::int64_t limitMs,
                   const PhysicsSandboxInputEvent &event) {
                    return limitMs < event.timeMs;
                }), last};
    }
};

struct SandboxInputStorage {
    std::shared_ptr<const std::vector<PhysicsSandboxInputEvent>> base;
    std::optional<SandboxInputWindow> window;

    static std::shared_ptr<const SandboxInputStorage> Full(
            std::vector<PhysicsSandboxInputEvent> events) {
        auto storage = std::make_shared<SandboxInputStorage>();
        storage->base = std::make_shared<const std::vector<
                PhysicsSandboxInputEvent>>(std::move(events));
        return storage;
    }

    std::size_t Size() const noexcept {
        if (!base) return 0u;
        if (!window) return base->size();
        const auto first = std::lower_bound(
                base->begin(), base->end(), window->minimumTimeMs,
                [](const PhysicsSandboxInputEvent &event,
                   std::int64_t timeMs) {
                    return event.timeMs < timeMs;
                });
        const auto last = std::upper_bound(
                first, base->end(), window->maximumTimeMs,
                [](std::int64_t timeMs,
                   const PhysicsSandboxInputEvent &event) {
                    return timeMs < event.timeMs;
                });
        return base->size() - static_cast<std::size_t>(last - first) +
                window->events.size();
    }

    std::vector<PhysicsSandboxInputEvent> Materialize() const {
        if (!base) return {};
        if (!window) return *base;
        const auto first = std::lower_bound(
                base->begin(), base->end(), window->minimumTimeMs,
                [](const PhysicsSandboxInputEvent &event,
                   std::int64_t timeMs) {
                    return event.timeMs < timeMs;
                });
        const auto last = std::upper_bound(
                first, base->end(), window->maximumTimeMs,
                [](std::int64_t timeMs,
                   const PhysicsSandboxInputEvent &event) {
                    return timeMs < event.timeMs;
                });
        std::vector<PhysicsSandboxInputEvent> result;
        result.reserve(Size());
        result.insert(result.end(), base->begin(), first);
        result.insert(result.end(), window->events.begin(),
                      window->events.end());
        result.insert(result.end(), last, base->end());
        return result;
    }

    // The events Materialize() joins: before, in and after the window.
    std::array<SandboxInputSpan, 3> Spans() const {
        std::array<SandboxInputSpan, 3> spans;
        if (!base) return spans;
        const SandboxInputSpan all{base->data(), base->data() + base->size()};
        if (!window) {
            spans[0] = all;
            return spans;
        }
        spans[0] = all.Before(window->minimumTimeMs);
        spans[1] = {window->events.data(),
                    window->events.data() + window->events.size()};
        spans[2] = all.After(window->maximumTimeMs);
        return spans;
    }
};

struct SandboxControlPlanStorage {
    std::shared_ptr<const ReplayControlPlan> base;
    std::size_t replacementBegin = 0u;
    std::vector<ReplayControlTick> replacement;

    static std::shared_ptr<const SandboxControlPlanStorage> Full(
            ReplayControlPlan plan) {
        auto storage = std::make_shared<SandboxControlPlanStorage>();
        storage->base =
                std::make_shared<const ReplayControlPlan>(std::move(plan));
        return storage;
    }

    std::size_t Size() const noexcept {
        return base ? base->ticks.size() : 0u;
    }

    const ReplayControlTick &Tick(std::size_t index) const {
        if (!replacement.empty() && index >= replacementBegin &&
            index - replacementBegin < replacement.size()) {
            return replacement[index - replacementBegin];
        }
        return base->ticks[index];
    }

    ReplayControlPlan Materialize() const {
        ReplayControlPlan result = base ? *base : ReplayControlPlan{};
        if (!replacement.empty()) {
            std::copy(replacement.begin(), replacement.end(),
                      result.ticks.begin() + replacementBegin);
        }
        return result;
    }

    std::vector<ReplayControlTick> CopyRange(
            std::size_t begin, std::size_t count) const {
        std::vector<ReplayControlTick> result;
        result.reserve(count);
        for (std::size_t index = begin; index < begin + count; ++index) {
            result.push_back(Tick(index));
        }
        return result;
    }
};

}  // namespace

struct PhysicsSandboxState::Impl {
    PhysicsSandboxStateView view{};
    std::shared_ptr<const ReplaySimulationInstanceClone> runtimeClone;
    std::shared_ptr<const SandboxInputStorage> inputs;
    std::shared_ptr<const SandboxControlPlanStorage> controlPlan;
    std::uint64_t scenarioFingerprint = 0u;
    std::uint32_t validationSeed = 0u;
    SimulationBackend backend = SimulationBackend::Reference;
    std::uint32_t tickDurationMs = 0u;
    std::uint32_t prestartDurationMs = 0u;
    std::uint32_t simulationHorizonMs = 0u;
    PhysicsSandboxTimelineMode timelineMode =
            PhysicsSandboxTimelineMode::RecordedReplay;
    std::size_t cursor = 0u;
    std::uint32_t runtimeCloneSchema = 0u;
};

namespace {

// What PhysicsSandboxTicks has of a tick, too.
void WriteDrive(PhysicsSandboxStateView &view, const ReplayDynaFrameState &frame,
                const ReplayVehicleControlState &controls, const ReplayRaceProgress &race) {
    view.car.rotationX = frame.rotationQuaternion.x;
    view.car.rotationY = frame.rotationQuaternion.y;
    view.car.rotationZ = frame.rotationQuaternion.z;
    view.car.rotationW = frame.rotationQuaternion.w;
    view.car.position = ToPublicVector(frame.position);
    view.car.linearSpeed = ToPublicVector(frame.linearSpeed);
    view.car.angularSpeed = ToPublicVector(frame.angularSpeed);
    view.car.force = ToPublicVector(frame.force);
    view.car.torque = ToPublicVector(frame.torque);
    view.car.localSpeed = ToPublicVector(frame.LocalSpeed());
    view.accelerate = controls.lowSpeedGateA;
    view.brake = controls.lowSpeedGateB;
    view.steering = controls.steering;
    view.checkpointsCollected = race.checkpointCount;
    view.checkpointsTotal = race.requiredCheckpointCount;
    view.currentLapCheckpoints = race.currentLapCheckpointCount;
    view.completedLaps = race.completedLapCount;
    view.totalLaps = race.requiredLapCount;
    view.raceCompleted = race.raceCompleted;
    view.raceGivenUp = race.raceGivenUp;
    view.body = {ToPublicVector(frame.rotation.basisX), ToPublicVector(frame.rotation.basisY),
                 ToPublicVector(frame.rotation.basisZ), ToPublicVector(frame.position)};
}

void WriteCondition(PhysicsSandboxStateView &view, const CSceneVehicleCar::SConditionState &condition) {
    view.car.freeWheeling = condition.freeWheeling;
    view.car.lateralContact = condition.lateralContact;
    view.car.sliding = condition.sliding;
    view.car.gear = condition.gear;
    view.car.rpm = condition.rpm;
    view.car.turningRate = condition.turningRate;
    view.car.turboType = condition.turboType;
    view.car.turboBoostFactor = condition.turboBoostFactor;
    view.car.burnoutPhase = condition.burnoutPhase;
    view.car.wheelContact = condition.wheelGroundContact;
    view.car.wheelSliding = condition.wheelSliding;
    view.car.wheelSurface = condition.wheelSurface;
}

PhysicsSandboxWheelShape ToPublicWheelShape(const GmIso4 &pose, const GmVec3 &radii) {
    return {{ToPublicVector(pose.rotation.basisX), ToPublicVector(pose.rotation.basisY),
             ToPublicVector(pose.rotation.basisZ), ToPublicVector(pose.translation)},
            ToPublicVector(radii)};
}

PhysicsSandboxAcceptedCheckpointEvent ToPublicEvent(
        const ReplayAcceptedCheckpointEvent &event, std::uint64_t tick, std::uint64_t timeMs) {
    return {event.checkpointSlot, event.checkpointIndex, event.lap, event.eventIndex, tick, timeMs, event.finish};
}

void WriteFinishTime(PhysicsSandboxStateView &view, const std::optional<FinishTimeEstimate> &finishTime,
                     const std::optional<std::uint32_t> &finishTimeMs, std::uint32_t prestartDurationMs) {
    view.finishTime.reset();
    view.finishTimeMs.reset();
    if (finishTime.has_value()) {
        const std::uint64_t prestartNs =
                static_cast<std::uint64_t>(
                        prestartDurationMs) *
                1000000u;
        view.finishTime = *finishTime;
        view.finishTime->lowerBoundNs =
                view.finishTime->lowerBoundNs >= prestartNs
                ? view.finishTime->lowerBoundNs - prestartNs
                : 0u;
        view.finishTime->upperBoundNs =
                view.finishTime->upperBoundNs >= prestartNs
                ? view.finishTime->upperBoundNs - prestartNs
                : 0u;
        view.finishTime->estimatedNs =
                view.finishTime->estimatedNs >= prestartNs
                ? view.finishTime->estimatedNs - prestartNs
                : 0u;
        view.finishTimeMs = static_cast<std::uint32_t>(
                view.finishTime->estimatedNs / 1000000u);
    } else if (finishTimeMs.has_value()) {
        view.finishTimeMs = *finishTimeMs >=
                        prestartDurationMs
                ? *finishTimeMs - prestartDurationMs
                : 0u;
    }
}

}  // namespace

struct PhysicsSandbox::Impl {
    Impl(AssetProviders providers, PhysicsSandboxOptions sandboxOptions)
        : validationState(std::move(providers)), options(sandboxOptions),
          requestedPrestartDurationMs(sandboxOptions.prestartDurationMs) {}

    ValidationState validationState;
    // prestartDurationMs is the loaded scenario's: a replay's recorded
    // countdown can differ from the requested one.
    PhysicsSandboxOptions options{};
    std::uint32_t requestedPrestartDurationMs = 0u;
    std::unique_ptr<ReplaySimulationSession> session;
    ReplaySimulationDefinition definition{};
    std::shared_ptr<const SandboxControlPlanStorage> controlPlan;
    ReplayInputMetadata inputMetadata{};
    std::vector<ReplayInputActionKind> definedActions;
    ReplayInputProvenance provenance = ReplayInputProvenance::Unmarked;
    std::shared_ptr<const SandboxInputStorage> inputs;
    // Canonical mode: PhysicsSandboxRecordedFrames::countdownInputs.
    std::vector<PhysicsSandboxInputEvent> countdownInputs;
    std::uint32_t simulationHorizonMs = 0u;
    ReplayChallengeMetadata challengeMetadata{};
    ReplayAssetRoute route{};
    ReplayIdentity identity{};
    std::uint64_t scenarioFingerprint = 0u;
    // Published only after load. Clones can share its map-space description;
    // ReadScene still returns an independently owned, mutable copy to callers.
    std::shared_ptr<const PhysicsSandboxSceneView> scene;
    PhysicsSandboxRenderSceneHandle renderScene;
    std::size_t cursor = 0u;
    std::size_t prestartTicks = 0u;
    bool loaded = false;

    // What a control plan holds where a window of it starts: a search
    // replaces the same window of the same inputs again and again.
    struct ControlWindowStart {
        std::shared_ptr<const SandboxInputStorage> inputs;
        std::int64_t minimumTimeMs = 0;
        ReplayControlPlanState state;
        // Events before the window that its first tick takes.
        std::vector<ReplayInputEvent> pending;
    };
    ControlWindowStart windowStart;

    // The plan that the last window made. Once neither the sandbox nor a state
    // has it any more, the next one's ticks take the place of its own.
    std::shared_ptr<SandboxControlPlanStorage> lastReplacement;

    std::vector<ReplayControlTick> TakeUnusedReplacement() {
        if (lastReplacement == nullptr || lastReplacement.use_count() != 1) {
            return {};
        }
        // (whoever let go of it last may have been another thread)
        std::atomic_thread_fence(std::memory_order_acquire);
        return std::move(lastReplacement->replacement);
    }
    // What AdvanceTicks last made a view of; its memory is used again.
    ReplaySimulationStateValues advancedState;

    static bool AppendTimelineEvents(
            SandboxInputSpan source, std::vector<ReplayInputEvent> *out) {
        for (const PhysicsSandboxInputEvent &event : source) {
            const std::int64_t absoluteTime =
                    static_cast<std::int64_t>(SandboxInputTimeBaseMs) +
                    event.timeMs;
            if (absoluteTime < 0 || absoluteTime >
                    std::numeric_limits<std::uint32_t>::max() ||
                (event.value.kind == PhysicsSandboxInputValueKind::Analog &&
                 !IsAnalogInputStateValid(event.value.analog))) {
                return false;
            }
            // Made in its place: a copy of one just made waits for its parts.
            out->emplace_back();
            ReplayInputEvent &converted = out->back();
            converted.timeMs = static_cast<std::uint32_t>(absoluteTime);
            converted.action = FromSandboxAction(event.action);
            converted.value = FromSandboxValue(event.value);
        }
        return true;
    }

    // Everything but the duration.
    ReplayControlPlanRequest ControlPlanRequest(
            const ReplayInputTimeline &timeline) const {
        ReplayControlPlanRequest request(timeline);
        request.controlTickMs = options.tickDurationMs;
        request.validationPrestartMs = options.prestartDurationMs;
        request.inputTimeBaseMs = SandboxInputTimeBaseMs;
        request.enableRaceSimulationAfterMs =
                static_cast<std::int32_t>(options.prestartDurationMs);
        request.establishRaceSpawnAtMs = 0;
        request.baseActions.enableStuntsSimulation =
                route.validationMode == ReplayValidationMode::Stunts;
        request.baseActions.stuntsTimeLimitMs =
                request.baseActions.enableStuntsSimulation
                        ? challengeMetadata.stuntsTimeLimitMs.value_or(
                                  DefaultChallengeStuntsTimeLimitMs)
                        : 0u;
        return request;
    }

    PhysicsSandboxResult<ReplayControlPlan> BuildControlPlan(
            const std::vector<PhysicsSandboxInputEvent> &source,
            std::optional<std::int64_t> durationOverrideMs =
                    std::nullopt) const {
        std::vector<ReplayInputEvent> events;
        try {
            events.reserve(countdownInputs.size() + source.size());
        } catch (const std::bad_alloc &) {
            return PhysicsSandboxResult<ReplayControlPlan>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                                 "could not allocate sandbox inputs"));
        }
        for (const std::vector<PhysicsSandboxInputEvent> *const part :
             {&countdownInputs, &source}) {
            if (!AppendTimelineEvents(
                        {part->data(), part->data() + part->size()},
                        &events)) {
                return PhysicsSandboxResult<ReplayControlPlan>::Failure(
                        SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                     "sandbox input is out of range"));
            }
        }

        ReplayInputTimeline timeline;
        const ReplayInputTimelineCreateResult timelineResult =
                ReplayInputTimeline::Create(
                        inputMetadata,
                        definedActions,
                        std::move(events),
                        &timeline,
                        provenance);
        if (timelineResult != ReplayInputTimelineCreateResult::Success) {
            return PhysicsSandboxResult<ReplayControlPlan>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "sandbox input timeline is invalid"));
        }

        const std::int64_t durationMs = durationOverrideMs.value_or(
                static_cast<std::int64_t>(simulationHorizonMs));
        if (durationMs < 0 ||
            durationMs > std::numeric_limits<std::int32_t>::max()) {
            return PhysicsSandboxResult<ReplayControlPlan>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "sandbox control duration is out of range"));
        }
        ReplayControlPlanRequest request = ControlPlanRequest(timeline);
        request.validationDurationMs =
                static_cast<std::int32_t>(durationMs);
        ReplayControlPlan plan;
        if (BuildReplayControlPlan(request, &plan) !=
                ReplayControlPlanBuildResult::Success || plan.ticks.empty()) {
            return PhysicsSandboxResult<ReplayControlPlan>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "could not build sandbox control ticks"));
        }
        return PhysicsSandboxResult<ReplayControlPlan>::Success(
                std::move(plan));
    }

    // The control plan's ticks from minimumTimeMs through lastTimeMs once the
    // current inputs from minimumTimeMs through maximumTimeMs are windowEvents,
    // as BuildControlPlan makes them for a race of lastTimeMs. Only what the
    // window changes is worked out again.
    std::optional<PhysicsSandboxError> BuildControlWindow(
            std::int64_t minimumTimeMs,
            std::int64_t maximumTimeMs,
            std::int64_t lastTimeMs,
            const std::vector<PhysicsSandboxInputEvent> &windowEvents,
            std::vector<ReplayControlTick> *ticks) {
        const auto invalid = [](const char *diagnostic) {
            return std::optional<PhysicsSandboxError>(SandboxError(
                    PhysicsSandboxErrorCode::InvalidRequest, diagnostic));
        };
        const std::int64_t tickMs = options.tickDurationMs;
        const std::int64_t prestartMs = options.prestartDurationMs;
        const std::int64_t lastTickMs = prestartMs + lastTimeMs;
        if (lastTickMs < tickMs || lastTickMs % tickMs != 0 ||
            lastTickMs > std::numeric_limits<std::int32_t>::max()) {
            return invalid("could not build sandbox control ticks");
        }
        const std::int64_t firstTickMs =
                std::max(tickMs, prestartMs + minimumTimeMs);

        const ReplayInputTimeline noTimeline;
        const ReplayControlPlanRequest request = ControlPlanRequest(noTimeline);
        const std::array<SandboxInputSpan, 3> spans = inputs->Spans();
        if (windowStart.inputs != inputs ||
            windowStart.minimumTimeMs != minimumTimeMs) {
            std::vector<ReplayInputEvent> past;
            bool inRange = AppendTimelineEvents(
                    {countdownInputs.data(),
                     countdownInputs.data() + countdownInputs.size()}, &past);
            for (const SandboxInputSpan &span : spans) {
                inRange = inRange && AppendTimelineEvents(
                        span.Before(minimumTimeMs), &past);
            }
            if (!inRange) return invalid("sandbox input is out of range");
            const ReplayInputEvent *next = past.data();
            const ReplayInputEvent *const last = next + past.size();
            windowStart.inputs.reset();
            windowStart.state = ReplayControlPlanStateBefore(
                    request, static_cast<std::uint32_t>(firstTickMs),
                    next, last);
            windowStart.pending.assign(next, last);
            windowStart.minimumTimeMs = minimumTimeMs;
            windowStart.inputs = inputs;
        }

        std::vector<ReplayInputEvent> events;
        events.reserve(windowStart.pending.size() + windowEvents.size() + 16u);
        events.assign(windowStart.pending.begin(), windowStart.pending.end());
        bool inRange = AppendTimelineEvents(
                {windowEvents.data(),
                 windowEvents.data() + windowEvents.size()}, &events);
        for (const SandboxInputSpan &span : spans) {
            const SandboxInputSpan after = span.After(maximumTimeMs);
            inRange = inRange && AppendTimelineEvents(
                    after.Before(lastTimeMs + 1), &events);
        }
        if (!inRange) return invalid("sandbox input is out of range");
        ReplayInputTimeline timeline;
        if (ReplayInputTimeline::Create({}, {}, std::move(events), &timeline) !=
                ReplayInputTimelineCreateResult::Success) {
            return invalid("sandbox input timeline is invalid");
        }

        const ReplayInputEvent *const next = timeline.Events().data();
        WriteReplayControlTicks(
                request, windowStart.state, next, next + timeline.EventCount(),
                static_cast<std::uint32_t>(firstTickMs),
                static_cast<std::uint32_t>(lastTickMs), ticks);
        return std::nullopt;
    }

    ReplaySimulationRunResult AdvanceControlPlan(
            std::size_t begin, std::size_t count,
            ReplayTickRecorder *recorder = nullptr) {
        if (!controlPlan || !session || begin > controlPlan->Size() ||
            count > controlPlan->Size() - begin) {
            return ReplaySimulationRunResult::InvalidControlTimeline;
        }
        std::size_t cursor = begin;
        std::size_t remaining = count;
        while (remaining != 0u) {
            const bool inReplacement =
                    !controlPlan->replacement.empty() &&
                    cursor >= controlPlan->replacementBegin &&
                    cursor - controlPlan->replacementBegin <
                            controlPlan->replacement.size();
            const std::vector<ReplayControlTick> *ticks = nullptr;
            std::size_t localBegin = 0u;
            std::size_t chunk = remaining;
            if (inReplacement) {
                ticks = &controlPlan->replacement;
                localBegin = cursor - controlPlan->replacementBegin;
                chunk = std::min(
                        chunk,
                        controlPlan->replacement.size() - localBegin);
            } else {
                ticks = &controlPlan->base->ticks;
                localBegin = cursor;
                if (!controlPlan->replacement.empty() &&
                    cursor < controlPlan->replacementBegin) {
                    chunk = std::min(
                            chunk,
                            controlPlan->replacementBegin - cursor);
                }
            }
            const ReplaySimulationRunResult advanced = session->AdvanceTicks(
                    ticks->data() + localBegin, chunk, localBegin, recorder);
            if (advanced != ReplaySimulationRunResult::Success) {
                return advanced;
            }
            cursor += chunk;
            remaining -= chunk;
        }
        return ReplaySimulationRunResult::Success;
    }

    PhysicsSandboxResult<PhysicsSandboxStateView> Restart(
            std::uint64_t raceTick) {
        if (!loaded || !session || raceTick >
                std::numeric_limits<std::size_t>::max() - prestartTicks) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "sandbox state cannot be restored"));
        }
        const std::size_t targetCursor = prestartTicks +
                static_cast<std::size_t>(raceTick);
        if (!controlPlan || targetCursor > controlPlan->Size()) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "sandbox state exceeds the input timeline"));
        }

        session->ConfigureReplayRace(
                challengeMetadata.playMode.value_or(EChallengePlayMode::Race),
                challengeMetadata.isLapRace,
                challengeMetadata.isLapRace ? challengeMetadata.lapCount : 1u);
        tmnf::simulation::DeterministicExecutionScope deterministicScope;
        if (!deterministicScope.Established()) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::SimulationFailed,
                            "deterministic execution mode is unavailable"));
        }
        ReplaySimulationRunResult start = session->StartIncremental(
                definition,
                controlPlan->Tick(0u),
                inputMetadata.validationSeed);
        if (start == ReplaySimulationRunResult::MapStartUnavailable) {
            deterministicScope.Restore();
            const PhysicsSandboxRaceRules &rules = scene->raceRules;
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 ("sandbox map has no start" +
                                  NotSimulatedText(rules.notSimulated,
                                                   rules.missingBlocks))
                                         .c_str()));
        }
        if (start != ReplaySimulationRunResult::Success) {
            deterministicScope.Restore();
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 "sandbox simulation could not start"));
        }
        const ReplaySimulationRunResult advanced =
                AdvanceControlPlan(0u, targetCursor);
        if (advanced != ReplaySimulationRunResult::Success ||
            !deterministicScope.Restore()) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 "sandbox simulation could not be restored"));
        }
        cursor = targetCursor;
        return ReadView();
    }

    PhysicsSandboxResult<PhysicsSandboxStateView> ReadView() const {
        // Made where it stays: whoever goes on tick by tick reads it each time.
        PhysicsSandboxResult<PhysicsSandboxStateView> result =
                PhysicsSandboxResult<PhysicsSandboxStateView>::SuccessInPlace();
        ReplaySimulationStateValues current;
        if (std::optional<PhysicsSandboxError> error =
                    ReadView(result.Value(), current)) {
            result = PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    std::move(*error));
        }
        return result;
    }

    // Into ones that may hold an earlier state, whose memory is used again.
    std::optional<PhysicsSandboxError> ReadView(
            PhysicsSandboxStateView &view,
            ReplaySimulationStateValues &current) const {
        if (!loaded || !session || cursor < prestartTicks) {
            return SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                "sandbox has no loaded scenario");
        }
        if (!session->ReadCurrentState(current, view.passedCheckpointSlots)) {
            return SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                "sandbox simulation is not running");
        }
        const ReplaySimulationStateValues *const state = &current;
        view.tick = cursor - prestartTicks;
        view.timeMs = view.tick * options.tickDurationMs;
        view.durationMs = simulationHorizonMs;
        view.mapEnvironment = ToPublicMapEnvironment(route.mapEnvironment);
        view.vehicleModel = ToPublicVehicleModel(route.vehicleModel);
        view.playMode = ToPublicPlayMode(
                challengeMetadata.playMode.value_or(EChallengePlayMode::Race));
        WriteDrive(view, state->frame, state->controls, state->race);
        view.car.signedSpeed = state->signedSpeed;
        view.car.turbo = state->turbo;
        view.car.cameraFlightTransition = state->cameraFlightTransition;
        view.car.burning = state->burning;
        view.car.gearChanged = state->gearChanged;
        view.car.wheelContact = state->wheelContact;
        view.car.wheelHasSurface = state->wheelHasSurface;
        view.car.cameraSupportUp = ToPublicVector(state->cameraSupportUp);
        view.car.freeWheeling = state->freeWheeling;
        view.car.lateralContact = state->lateralContact;
        view.car.sliding = state->sliding;
        view.car.gear = state->gear;
        view.car.rpm = state->rpm;
        view.car.turningRate = state->turningRate;
        view.car.turboType = state->turboType;
        view.car.turboBoostFactor = state->turboBoostFactor;
        view.car.burnoutPhase = state->burnoutPhase;
        view.car.wheelSliding = state->wheelSliding;
        view.car.wheelSurface = state->wheelSurface;
        view.acceptedCheckpointEvents.clear();
        view.acceptedCheckpointEvents.reserve(state->acceptedCheckpointEvents.size());
        for (const auto &event : state->acceptedCheckpointEvents) {
            view.acceptedCheckpointEvents.push_back(ToPublicEvent(event, view.tick, view.timeMs));
        }
        for (std::size_t wheel = 0u; wheel < view.wheelShapes.size(); ++wheel) {
            const GmIso4 *pose = nullptr;
            GmVec3 radii{};
            if (session->ReadCurrentWheelShape(wheel, pose, radii)) {
                view.wheelShapes[wheel] = ToPublicWheelShape(*pose, radii);
            } else {
                view.wheelShapes[wheel] = {{{}, {}, {}, {}}, {}};
            }
        }
        view.carScale = ToPublicVector(state->carScale);
        view.blockClockMs = state->blockClockMs;
        view.carNumber = state->car;
        const std::size_t shapeCount = state->contactCheckShapeCount;
        view.contactChecks.resize(state->contactCheckBodies.size());
        for (std::size_t check = 0u; check < view.contactChecks.size(); ++check) {
            PhysicsSandboxContactCheck &out = view.contactChecks[check];
            const auto &placed = state->contactCheckBodies[check];
            out.position = ToPublicVector(placed.position);
            out.rotationX = placed.rotation.x;
            out.rotationY = placed.rotation.y;
            out.rotationZ = placed.rotation.z;
            out.rotationW = placed.rotation.w;
            out.carScale = ToPublicVector(placed.carScale);
            out.blockClockMs = placed.blockClockMs;
            out.carNumber = placed.car;
            out.shapes.clear();
            out.shapes.reserve(shapeCount);
            for (std::size_t shape = 0u; shape < shapeCount &&
                 (check + 1u) * shapeCount <= state->contactCheckShapes.size(); ++shape) {
                const GmIso4 &iso = state->contactCheckShapes[check * shapeCount + shape];
                out.shapes.push_back({ToPublicVector(iso.rotation.basisX),
                                      ToPublicVector(iso.rotation.basisY),
                                      ToPublicVector(iso.rotation.basisZ),
                                      ToPublicVector(iso.translation)});
            }
        }
        WriteFinishTime(view, state->finishTime, state->finishTimeMs, options.prestartDurationMs);
        view.respawnCount = state->respawnCount;
        view.stuntsScore = state->stuntsScore;
        return std::nullopt;
    }
};

struct PhysicsSandboxCudaSearchSession::Impl {
    std::unique_ptr<simulation::CudaSearchExecutor> executor;
    std::unique_ptr<simulation::VulkanSearchExecutor> vulkanExecutor;
    // Twin CPU search (configuration.twin, docs/twin/m13-search.md).
    std::unique_ptr<simulation::TwinSearchExecutor> twinExecutor;
#if FOREVERVALIDATOR_HAS_HIP
    std::unique_ptr<simulation::HipSearchExecutor> hipExecutor;
#endif
    std::shared_ptr<const SandboxInputStorage> inputs;
    std::vector<PhysicsSandboxInputEvent> lateInputs;
    std::shared_ptr<const SandboxControlPlanStorage> controlPlan;
    std::uint64_t scenarioFingerprint = 0u;
    std::uint32_t validationSeed = 0u;
    std::uint32_t tickDurationMs = 0u;
    std::uint32_t prestartDurationMs = 0u;
    std::uint64_t durationMs = 0u;
    PhysicsSandboxTimelineMode timelineMode =
            PhysicsSandboxTimelineMode::RecordedReplay;
    std::size_t prestartTicks = 0u;
    MapEnvironment mapEnvironment = MapEnvironment::Unknown;
    VehicleModel vehicleModel = VehicleModel::Unknown;
    std::optional<PlayMode> playMode;
    SimulationBackend backend = SimulationBackend::Cuda;

    bool HasExecutor() const noexcept {
        return executor != nullptr || vulkanExecutor != nullptr ||
                twinExecutor != nullptr
#if FOREVERVALIDATOR_HAS_HIP
                || hipExecutor != nullptr
#endif
                ;
    }

    simulation::CudaSearchBatchExecution EvaluateBaseline(
            const std::function<bool()> &cancellationRequested) {
        if (twinExecutor) {
            return twinExecutor->EvaluateBaseline(cancellationRequested);
        }
#if FOREVERVALIDATOR_HAS_HIP
        if (hipExecutor) {
            return simulation::hip_bridge::ToCudaResult(
                    hipExecutor->EvaluateBaseline(cancellationRequested));
        }
#endif
        return vulkanExecutor
                ? vulkanExecutor->EvaluateBaseline(cancellationRequested)
                : executor->EvaluateBaseline(cancellationRequested);
    }

    simulation::CudaSearchBatchExecution RunBatch(
            std::uint64_t firstCandidateId,
            std::uint32_t candidateCount,
            const std::function<bool()> &cancellationRequested) {
        if (twinExecutor) {
            return twinExecutor->RunBatch(
                    firstCandidateId, candidateCount, cancellationRequested);
        }
#if FOREVERVALIDATOR_HAS_HIP
        if (hipExecutor) {
            return simulation::hip_bridge::ToCudaResult(
                    hipExecutor->RunBatch(
                            firstCandidateId, candidateCount,
                            cancellationRequested));
        }
#endif
        return vulkanExecutor
                ? vulkanExecutor->RunBatch(
                          firstCandidateId, candidateCount,
                          cancellationRequested)
                : executor->RunBatch(
                          firstCandidateId, candidateCount,
                          cancellationRequested);
    }

    bool ReserveBatchCapacity(
            std::uint32_t candidateCount,
            std::string *diagnostic) {
        if (twinExecutor) {
            return twinExecutor->ReserveBatchCapacity(
                    candidateCount, diagnostic);
        }
#if FOREVERVALIDATOR_HAS_HIP
        if (hipExecutor) {
            return hipExecutor->ReserveBatchCapacity(
                    candidateCount, diagnostic);
        }
#endif
        return vulkanExecutor
                ? vulkanExecutor->ReserveBatchCapacity(
                          candidateCount, diagnostic)
                : executor->ReserveBatchCapacity(
                          candidateCount, diagnostic);
    }

    std::uint32_t BatchCapacity() const noexcept {
        if (twinExecutor) {
            return twinExecutor->BatchCapacity();
        }
#if FOREVERVALIDATOR_HAS_HIP
        if (hipExecutor) {
            return hipExecutor->BatchCapacity();
        }
#endif
        return vulkanExecutor
                ? vulkanExecutor->BatchCapacity()
                : executor->BatchCapacity();
    }

    bool UpdateChangedSegmentCount(std::uint32_t count) noexcept {
        if (twinExecutor) return twinExecutor->UpdateChangedSegmentCount(count);
#if FOREVERVALIDATOR_HAS_HIP
        if (hipExecutor) return hipExecutor->UpdateChangedSegmentCount(count);
#endif
        return !vulkanExecutor && executor->UpdateChangedSegmentCount(count);
    }

    bool UpdateConditionConstants(
            const std::vector<simulation::SearchConditionConstantUpdate> &updates) noexcept {
        if (twinExecutor) return twinExecutor->UpdateConditionConstants(updates);
#if FOREVERVALIDATOR_HAS_HIP
        if (hipExecutor) return hipExecutor->UpdateConditionConstants(updates);
#endif
        return !vulkanExecutor && executor && executor->UpdateConditionConstants(updates);
    }

    bool UpdateConditionTimes(
            double lastImprovementTimeSeconds,
            double lastRestartTimeSeconds) noexcept {
        if (twinExecutor) {
            return twinExecutor->UpdateConditionTimes(
                    lastImprovementTimeSeconds, lastRestartTimeSeconds);
        }
#if FOREVERVALIDATOR_HAS_HIP
        if (hipExecutor) {
            return hipExecutor->UpdateConditionTimes(
                    lastImprovementTimeSeconds,
                    lastRestartTimeSeconds);
        }
#endif
        return vulkanExecutor
                ? vulkanExecutor->UpdateConditionTimes(
                          lastImprovementTimeSeconds,
                          lastRestartTimeSeconds)
                : executor->UpdateConditionTimes(
                          lastImprovementTimeSeconds,
                          lastRestartTimeSeconds);
    }

    PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch> Convert(
            simulation::CudaSearchBatchExecution execution);
};

namespace {

simulation::CudaSearchWindow CudaWindow(
        const PhysicsSandboxCudaModifierWindow &source) {
    return {source.minimumTimeMs,
            source.maximumTimeMs,
            source.seed};
}

simulation::CudaSearchModifierConfiguration CudaModifier(
        const PhysicsSandboxCudaModifier &source) {
    return std::visit(
            [](const auto &modifier) {
                using T = std::decay_t<decltype(modifier)>;
                simulation::CudaSearchModifierConfiguration result;
                result.window = CudaWindow(modifier.window);
                if constexpr (std::is_same_v<
                                      T,
                                      PhysicsSandboxCudaRandomSteeringModifier>) {
                    result.kind = simulation::CudaSearchModifierKind::
                            RandomSteering;
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaExistingEventModifier>) {
                    result.kind = simulation::CudaSearchModifierKind::
                            ExistingEvent;
                    result.minimumCount = modifier.minimumCount;
                    result.maximumCount = modifier.maximumCount;
                    result.timeParameterMs = modifier.maximumTimeShiftMs;
                    result.analogMinimum =
                            modifier.steeringDeltaMinimum;
                    result.analogMaximum =
                            modifier.steeringDeltaMaximum;
                    result.secondaryAnalogMinimum =
                            modifier.steeringAbsoluteMinimum;
                    result.secondaryAnalogMaximum =
                            modifier.steeringAbsoluteMaximum;
                    result.optionFlags =
                            (modifier.absoluteSteering ? 1u : 0u) |
                            (modifier.toggleAccelerate ? 2u : 0u) |
                            (modifier.toggleBrake ? 4u : 0u);
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaSmoothSteeringModifier>) {
                    result.kind = simulation::CudaSearchModifierKind::
                            SmoothSteering;
                    result.minimumCount = modifier.deformationCount;
                    result.timeParameterMs = modifier.radiusMs;
                    result.analogMinimum = modifier.amplitudeMinimum;
                    result.analogMaximum = modifier.amplitudeMaximum;
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaInputInsertionModifier>) {
                    result.kind = simulation::CudaSearchModifierKind::
                            InputInsertion;
                    result.timeParameterMs = modifier.steeringMinimumHoldMs;
                    const auto channel = [](const auto &value) {
                        return simulation::CudaSearchChannel{
                                value.enabled ? 1u : 0u,
                                value.minimumCount,
                                value.maximumCount,
                                value.maximumHoldMs};
                    };
                    result.steering = channel(modifier.steering);
                    result.accelerate = channel(modifier.accelerate);
                    result.brake = channel(modifier.brake);
                    result.analogMinimum =
                            modifier.steeringAbsoluteMinimum;
                    result.analogMaximum =
                            modifier.steeringAbsoluteMaximum;
                    result.secondaryAnalogMinimum =
                            modifier.steeringOffsetMinimum;
                    result.secondaryAnalogMaximum =
                            modifier.steeringOffsetMaximum;
                    result.optionFlags =
                            modifier.steeringOffset ? 1u : 0u;
                } else {
                    result.kind = simulation::CudaSearchModifierKind::
                            InputDeletion;
                    const auto channel = [](const auto &value) {
                        return simulation::CudaSearchChannel{
                                value.enabled ? 1u : 0u,
                                0u,
                                value.maximumCount,
                                0};
                    };
                    result.steering = channel(modifier.steering);
                    result.accelerate = channel(modifier.accelerate);
                    result.brake = channel(modifier.brake);
                }
                return result;
            },
            source);
}

// Gives every read of the latest ticks (ticks_at_least, ticks_ago, sum_ticks,
// max_ticks) its place in a candidate's history: answers and values are
// numbered apart, over all the programs that run together. Each read's length
// is checked against its own program's end, never against the programs that
// follow it in the same table, and one inside another ends inside it. The
// reads are listed from a program's last to its first: an inner one before
// the one it is in. `error` says what does not fit.
bool BindLatestTickReads(simulation::CudaSearchEvaluatorConfiguration *evaluator,
                         simulation::CudaSearchConditionConfiguration *condition,
                         bool useVulkan, std::uint32_t tickDurationMs, std::string *error) {
    using Op = simulation::CudaSearchConditionOpcode;
    using Source = simulation::CudaSearchConditionValue;
    const auto reads = [](Op op) {
        return op == Op::TicksAtLeast || op == Op::TickAgo || op == Op::SumTicks || op == Op::MaxTicks ||
               op == Op::FirstTick;
    };
    const auto integral = [](double x, double lo, double hi) {
        return x >= lo && x <= hi && std::floor(x) == x;
    };
    const auto fail = [&](const char *why) {
        *error = why;
        return false;
    };
    const auto places = [&] { return evaluator->temporalPredicateCount + evaluator->temporalScalarCount; };
    // `size` instructions of the table from `first`
    const auto assign = [&](simulation::CudaSearchConditionInstruction *table, std::uint32_t first, std::uint32_t size,
                            bool target) {
        auto *instructions = table + first;
        for (std::uint32_t i = size; i-- > 0u;) {
            auto &code = instructions[i];
            if (!reads(code.opcode)) continue;
            if (code.opcode == Op::FirstTick && !target)
                return fail("first() is for scripted targets: a condition has no window it starts with");
            if (useVulkan) return fail("reads of the latest ticks are not available on Vulkan");
            if (tickDurationMs != 10u) return fail("reads of the latest ticks need 10 ms ticks");
            if (places() >= experimental::kMaximumTemporalPredicates)
                return fail("the conditions and the target read the latest ticks in too many places");
            constexpr double kTicks = experimental::kMaximumTemporalTicks;
            // (x, y: the matches wanted and the ticks looked at; the age and age + 1; the ticks twice)
            const bool shape = integral(code.y, 1, kTicks) &&
                    (code.opcode == Op::FirstTick ? code.x == 1 && code.y == 1
                     : code.opcode == Op::TicksAtLeast ? integral(code.x, 1, code.y)
                     : code.opcode == Op::TickAgo ? integral(code.x, 0, kTicks - 1) && code.y == code.x + 1
                                                  : code.x == code.y);
            if (!shape || code.value != Source::Position || i + 1u >= size ||
                !integral(code.z, 1, static_cast<double>(size - i - 1u)))
                return fail("invalid read of the latest ticks");
            const auto end = i + static_cast<std::uint32_t>(code.z);
            for (std::uint32_t j = i + 1u; j <= end; ++j) {
                const auto &p = instructions[j];
                if (reads(p.opcode) && p.z > static_cast<double>(end - j)) return fail("invalid read of the latest ticks");
                if ((p.opcode == Op::Scalar || p.opcode == Op::Vector || p.opcode == Op::Previous) &&
                    (p.value == Source::Iterations || p.value == Source::LastImprovementTime ||
                     p.value == Source::LastRestartTime || p.value == Source::CurrentTime))
                    return fail("a read of the latest ticks cannot contain the search's own clock");
            }
            evaluator->temporalReads[places()] = first + i;
            const bool answers = code.opcode == Op::TicksAtLeast || code.opcode == Op::FirstTick;
            code.value = static_cast<Source>(answers ? evaluator->temporalPredicateCount++
                                                     : evaluator->temporalScalarCount++);
        }
        return true;
    };
    if (condition != nullptr) {
        auto *instructions = condition->instructions.data();
        if (!assign(instructions, 0u, condition->plainInstructionCount, false)) return false;
        for (std::uint32_t i = 0u; i < evaluator->conditionWindowCount; ++i) {
            const auto &window = evaluator->conditionWindows[i];
            if (!assign(instructions, window.first, window.count, false)) return false;
        }
    }
    evaluator->temporalConditionReads = places();
    for (std::uint32_t i = 0u; i < evaluator->scriptedObjectiveCount; ++i) {
        const auto objective = simulation::scripted_lines::Line<simulation::CudaSearchScriptedObjective>(*evaluator, i);
        if (!assign(evaluator->scriptedInstructions, objective.firstInstruction, objective.instructionCount, true)) return false;
    }
    evaluator->temporalScriptedReads = places() - evaluator->temporalConditionReads;
    return true;
}

// The boxes and shapes a scripted target's programs carry
// (experimental/trigger_zone.h), and where they can be.
bool CheckTriggerZones(const simulation::CudaSearchEvaluatorConfiguration &evaluator,
                       const simulation::CudaSearchConditionConfiguration *condition,
                       bool useVulkan, std::uint32_t tickDurationMs, std::string *error) {
    namespace zones = experimental::trigger_zone;
    using Instruction = simulation::CudaSearchConditionInstruction;
    using Op = simulation::CudaSearchConditionOpcode;
    const auto fail = [&](const char *why) {
        *error = why;
        return false;
    };
    const auto zone = [](const Instruction &code) { return code.opcode >= Op::TriggerEntryTime; };
    if (condition != nullptr && std::any_of(condition->instructions.begin(), condition->instructions.end(), zone))
        return fail("entry_time and entry_speed are for scripted targets, not conditions");
    for (std::uint32_t objective = 0u; objective < evaluator.scriptedObjectiveCount; ++objective) {
        const auto program = simulation::scripted_lines::Line<simulation::CudaSearchScriptedObjective>(evaluator, objective);
        const Instruction *const first = evaluator.scriptedInstructions + program.firstInstruction;
        if (std::none_of(first, first + program.instructionCount, zone)) continue;
        if (useVulkan) return fail("entries into a box or shape, and distances to a drawn shape, are not available in a scripted target on Vulkan");
        if (static_cast<double>(tickDurationMs) != zones::kTickMs) return fail("a trigger's entry needs 10 ms ticks");
        if (std::any_of(first, first + program.instructionCount,
                        [](const Instruction &code) { return code.opcode > Op::TriggerDistance; }) ||
            !zones::Whole(first, program.instructionCount, zone,
                          [](const Instruction &code) { return code.opcode == Op::ConstantVector; }))
            return fail("invalid trigger in a scripted target");
    }
    return true;
}

// The radii of each wheel's collision shape (a sphere's radius on all three).
std::array<GmVec3, 4> WheelShapeRadii(
        const VehicleSimulationDefinition &vehicle, std::uint32_t (&round)[4]) {
    const auto &wheels = vehicle.wheels.wheels;
    std::array<GmVec3, 4> radii{};
    for (std::size_t wheel = 0u; wheel < radii.size() && wheel < wheels.size(); ++wheel) {
        for (const VehicleCollisionShapeEntry &entry : vehicle.collisionModel.ShapesInArchiveOrder()) {
            if (!entry.wheelRole.has_value() || *entry.wheelRole != wheels[wheel].collisionRole) continue;
            const GmVec3 &half = entry.shape.localBounds.halfExtents;
            if (entry.shape.surfaceType == static_cast<std::uint32_t>(GmSurf::EGmSurfType::Sphere)) {
                radii[wheel] = {std::fabs(half.y), std::fabs(half.y), std::fabs(half.y)};
                round[wheel] = 1u;
            } else if (entry.shape.surfaceType == static_cast<std::uint32_t>(GmSurf::EGmSurfType::Ellipsoid)) {
                radii[wheel] = {std::fabs(half.x), std::fabs(half.y), std::fabs(half.z)};
            }
            break;
        }
    }
    return radii;
}

// The rest poses of the wheels' collision shapes, for the twin.
void FillWheelShapeRestPoses(const VehicleSimulationDefinition &vehicle, float (&poses)[4][12]) {
    const auto &wheels = vehicle.wheels.wheels;
    for (std::size_t wheel = 0u; wheel < std::size(poses) && wheel < wheels.size(); ++wheel) {
        const GmIso4 &rest = wheels[wheel].restSurfacePose;
        const GmVec3 *const parts[4] = {&rest.rotation.basisX, &rest.rotation.basisY, &rest.rotation.basisZ,
                                        &rest.translation};
        for (int part = 0; part < 4; ++part) {
            poses[wheel][3 * part] = parts[part]->x;
            poses[wheel][3 * part + 1] = parts[part]->y;
            poses[wheel][3 * part + 2] = parts[part]->z;
        }
    }
}

// The wheels' collision shapes for WheelShapeDistance: each wheel's radii (a
// sphere's radius on all three) into the programs' instructions, and the
// wheels' rest poses for the twin. Whether a program measures to one.
bool FillWheelShapes(const ReplaySimulationDefinition &definition,
                     simulation::CudaSearchEvaluatorConfiguration *evaluator,
                     std::vector<simulation::CudaSearchConditionInstruction> *condition) {
    const std::array<GmVec3, 4> radii = WheelShapeRadii(definition.vehicle, evaluator->wheelRound);
    FillWheelShapeRestPoses(definition.vehicle, evaluator->wheelShapeRestPoses);
    bool used = false;
    const auto put = [&](simulation::CudaSearchConditionInstruction &instruction) {
        if (instruction.opcode != simulation::CudaSearchConditionOpcode::WheelShapeDistance) return;
        used = true;
        const std::uint32_t wheel = static_cast<std::uint32_t>(instruction.value) -
                static_cast<std::uint32_t>(simulation::CudaSearchConditionValue::WheelShape0);
        const GmVec3 shape = wheel < radii.size() ? radii[wheel] : GmVec3{};
        instruction.x = shape.x;
        instruction.y = shape.y;
        instruction.z = shape.z;
    };
    if (condition != nullptr) {
        for (auto &instruction : *condition) put(instruction);
    }
    for (auto &instruction : evaluator->scriptedInstructions) put(instruction);
    return used;
}

// The values the programs read as the previous tick's (Previous
// instructions): each different one gets a place among the evaluator's
// previousValues, put in its instructions' x. False when there are more
// than the GPU keeps.
bool FillPreviousValues(simulation::CudaSearchEvaluatorConfiguration *evaluator,
                        std::vector<simulation::CudaSearchConditionInstruction> *condition) {
    bool fits = true;
    const auto put = [&](simulation::CudaSearchConditionInstruction &instruction) {
        if (instruction.opcode != simulation::CudaSearchConditionOpcode::Previous) return;
        std::uint32_t place = 0u;
        while (place < evaluator->previousValueCount && evaluator->previousValues[place] != instruction.value) ++place;
        if (place == evaluator->previousValueCount) {
            if (place == simulation::CudaSearchMaximumPreviousValues) {
                fits = false;
                return;
            }
            evaluator->previousValues[evaluator->previousValueCount++] = instruction.value;
        }
        instruction.x = static_cast<double>(place);
    };
    if (condition != nullptr) {
        for (auto &instruction : *condition) put(instruction);
    }
    for (auto &instruction : evaluator->scriptedInstructions) put(instruction);
    return fits;
}

// The ordinary Distance target keeps its selected triggers as a prefix.
// Explicit car-to-trigger expressions may append surfaces without changing
// that prefix or its around-walls table indexing.
void AppendDistanceTrigger(
        const ReplaySimulationSession &session,
        const ReplayCheckpointTriggerSurface &surface,
        simulation::CudaSearchTriggerTables *tables) {
    const bool finishLine = surface.role != PhysicsSandboxCheckpointTriggerRole::Checkpoint;
    std::uint32_t motion = 0u;
    if (surface.blockMotion >= 0) {
        const ReplayBlockMotion &moving = session.BlockMotions()[
                static_cast<std::size_t>(surface.blockMotion)];
        const std::vector<tmunlimiter_motion::Key> keys =
                TMUnlimiterMotionKeys(*moving.mover.motion);
        // (a motion a moving trigger: there are no more of them)
        tables->motions.push_back({
                moving.mover.blockLocation, moving.rest,
                static_cast<std::uint32_t>(tables->motionKeys.size()),
                static_cast<std::uint32_t>(keys.size()),
                static_cast<std::uint32_t>(moving.mover.motion->wave)});
        tables->motionKeys.insert(tables->motionKeys.end(), keys.begin(), keys.end());
        motion = static_cast<std::uint32_t>(tables->motions.size());
    }
    std::array<double, 9> trigger{};
    trigger[0] = finishLine ? -1.0 : static_cast<double>(surface.checkpointSlot);
    trigger[1] = static_cast<double>(tables->triangles.size());
    trigger[2] = static_cast<double>(surface.triangles.size());
    double minimum[3] = {1e300, 1e300, 1e300};
    double maximum[3] = {-1e300, -1e300, -1e300};
    for (const ReplayStaticCollisionTriangle &triangle :
         surface.triangles) {
        const GmVec3 *corners[3] = {&triangle.a, &triangle.b, &triangle.c};
        std::array<double, 9> &points = tables->triangles.emplace_back();
        for (std::size_t corner = 0u; corner < 3u; ++corner) {
            const double point[3] = {corners[corner]->x, corners[corner]->y,
                                     corners[corner]->z};
            for (std::size_t axis = 0u; axis < 3u; ++axis) {
                points[corner * 3u + axis] = point[axis];
                minimum[axis] = std::min(minimum[axis], point[axis]);
                maximum[axis] = std::max(maximum[axis], point[axis]);
            }
        }
    }
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        trigger[3u + axis] = minimum[axis];
        trigger[6u + axis] = maximum[axis];
    }
    tables->triggers.push_back(trigger);
    tables->triggerMotions.push_back(motion);
    tables->aroundWallsOffsets.push_back(0u);
    // The same in small numbers. Within these sizes a place is off by less than
    // a hundredth of a millimetre, a fraction of what
    // car_trigger_distance::MeasureRoughly allows for.
    simulation::CudaSearchRoughTrigger rough;
    rough.isRough = motion == 0u && !surface.triangles.empty();
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const double middle = (minimum[axis] + maximum[axis]) * 0.5;
        if (!(std::fabs(middle) < 1e4) || !(maximum[axis] - minimum[axis] < 50.0)) rough.isRough = 0u;
    }
    if (rough.isRough != 0u) {
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            rough.place[axis] = static_cast<float>((minimum[axis] + maximum[axis]) * 0.5);
            rough.lower[axis] = static_cast<float>(minimum[axis] - rough.place[axis]);
            rough.upper[axis] = static_cast<float>(maximum[axis] - rough.place[axis]);
        }
    }
    tables->roughTriggers.push_back(rough);
    tables->roughTriangles.resize(tables->triangles.size());
    if (rough.isRough != 0u) {
        for (std::size_t index = tables->triangles.size() - surface.triangles.size();
             index < tables->triangles.size(); ++index) {
            for (std::size_t number = 0u; number < 9u; ++number) {
                tables->roughTriangles[index][number] = static_cast<float>(
                        tables->triangles[index][number] - rough.place[number % 3u]);
            }
        }
    }
}

// Where the GPU has each of a car's collision shapes: in the order its tree is
// walked, a shape after those that hang on it (BuildCudaHostStaticConfiguration).
std::vector<std::uint32_t> ShapePlacesOnGpu(const VehicleSimulationDefinition &vehicle) {
    const std::vector<VehicleCollisionShapeEntry> &entries =
            vehicle.collisionModel.ShapesInArchiveOrder();
    std::vector<std::uint32_t> places(entries.size());
    std::uint32_t next = 0u;
    const auto walk = [&](const auto &self, std::size_t index) -> void {
        for (std::size_t child = index + 1u; child < entries.size(); ++child) {
            if (entries[child].parentShapeIndex == index) self(self, child);
        }
        places[index] = next++;
    };
    for (std::size_t index = 0u; index < entries.size(); ++index) {
        if (!entries[index].parentShapeIndex.has_value()) walk(walk, index);
    }
    return places;
}

// A car's collision shapes and the sphere around them all, into the fields of
// CudaSearchEvaluatorConfiguration or CudaSearchOtherCar.
template <typename Shapes, typename Sources, typename Wheels, typename Round>
bool FillDistanceShapes(
        const VehicleSimulationDefinition &vehicle,
        std::uint32_t &shapes, Shapes &shapeOf, Sources &sources, Wheels &wheels,
        Round &round,
        double &bodyBoundRadius, std::string *error) {
    const PhysicsSandboxOtherCar car = SandboxCar(vehicle);
    const auto &ellipsoids = car.carEllipsoids;
    const auto &wheelShapes = car.carWheelShapes;
    const std::vector<std::uint32_t> places = ShapePlacesOnGpu(vehicle);
    double radius = 0.0;
    shapes = 0u;
    for (const PhysicsSandboxEllipsoid &ellipsoid : ellipsoids) {
        if (!(ellipsoid.radii.x > 0.0f) || !(ellipsoid.radii.y > 0.0f) ||
            !(ellipsoid.radii.z > 0.0f)) {
            continue;
        }
        if (shapes == simulation::CudaSearchMaximumDistanceShapes) {
            *error = "the car has too many collision shapes for the GPU";
            return false;
        }
        const auto shapeIndex = static_cast<std::int32_t>(&ellipsoid - ellipsoids.data());
        sources[shapes] = places[static_cast<std::size_t>(shapeIndex)];
        const auto wheel = std::find(wheelShapes.begin(), wheelShapes.end(), shapeIndex);
        wheels[shapes] = wheel == wheelShapes.end()
                ? -1 : static_cast<std::int32_t>(wheel - wheelShapes.begin());
        round[shapes] = ellipsoid.sphere ? 1u : 0u;
        double *shape = shapeOf[shapes++];
        shape[0] = ellipsoid.position.x;
        shape[1] = ellipsoid.position.y;
        shape[2] = ellipsoid.position.z;
        shape[3] = ellipsoid.rotationX;
        shape[4] = ellipsoid.rotationY;
        shape[5] = ellipsoid.rotationZ;
        shape[6] = ellipsoid.rotationW;
        shape[7] = ellipsoid.radii.x;
        shape[8] = ellipsoid.radii.y;
        shape[9] = ellipsoid.radii.z;
        radius = std::max(radius,
                          std::sqrt(shape[0] * shape[0] + shape[1] * shape[1] +
                                    shape[2] * shape[2]) +
                                  std::max({shape[7], shape[8], shape[9]}));
    }
    bodyBoundRadius = radius;
    return true;
}

bool FillDistanceShapes(
        const VehicleSimulationDefinition &vehicle,
        simulation::CudaSearchEvaluatorConfiguration *configuration,
        double *bodyBoundRadius, std::string *error) {
    return FillDistanceShapes(
            vehicle, configuration->distanceShapeCount,
            configuration->distanceShapes, configuration->distanceShapeSources,
            configuration->distanceShapeWheels, configuration->distanceShapeRound,
            *bodyBoundRadius, error);
}

// The body sphere around walls: at the centre of the shapes' box, as wide as
// its smallest half size (ForeverTAS's MakeCarShape).
void FillBodySphere(const double (*shapes)[10], std::uint32_t count,
                    double *bodyCenter, double *bodyRadius) {
    if (count == 0u) return;
    double low[3] = {1e300, 1e300, 1e300};
    double high[3] = {-1e300, -1e300, -1e300};
    for (std::uint32_t s = 0u; s < count; ++s) {
        const double *shape = shapes[s];
        const double qx = shape[3], qy = shape[4], qz = shape[5], qw = shape[6];
        const auto rotate = [&](double vx, double vy, double vz, double *out) {
            const double tx = 2.0 * (qy * vz - qz * vy);
            const double ty = 2.0 * (qz * vx - qx * vz);
            const double tz = 2.0 * (qx * vy - qy * vx);
            out[0] = vx + qw * tx + (qy * tz - qz * ty);
            out[1] = vy + qw * ty + (qz * tx - qx * tz);
            out[2] = vz + qw * tz + (qx * ty - qy * tx);
        };
        double ex[3], ey[3], ez[3];
        rotate(shape[7], 0.0, 0.0, ex);
        rotate(0.0, shape[8], 0.0, ey);
        rotate(0.0, 0.0, shape[9], ez);
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const double half = std::sqrt(ex[axis] * ex[axis] + ey[axis] * ey[axis] +
                                          ez[axis] * ez[axis]);
            low[axis] = std::min(low[axis], shape[axis] - half);
            high[axis] = std::max(high[axis], shape[axis] + half);
        }
    }
    *bodyRadius = 1e300;
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        bodyCenter[axis] = (low[axis] + high[axis]) * 0.5;
        *bodyRadius = std::min(*bodyRadius, (high[axis] - low[axis]) * 0.5);
    }
}

bool DistanceTargetSelects(
        const ReplayCheckpointTriggerSurface &surface,
        const simulation::CudaSearchEvaluatorConfiguration &configuration) {
    const bool finish = configuration.values[0] != 0.0;
    const bool anySlot = configuration.values[3] < 0.0;
    const auto slot = static_cast<std::uint32_t>(anySlot ? 0.0 : configuration.values[3]);
    const bool finishLine = surface.role != PhysicsSandboxCheckpointTriggerRole::Checkpoint;
    return finish == finishLine && (finish || anySlot || surface.checkpointSlot == slot);
}

// The Distance evaluator's triggers, their triangles and the car shapes,
// from the loaded map. False when the target is missing.
bool FillDistanceGeometry(
        const ReplaySimulationSession &session,
        const ReplaySimulationDefinition &definition,
        simulation::CudaSearchEvaluatorConfiguration *configuration,
        simulation::CudaSearchTriggerTables *tables,
        std::string *error) {
    const bool finish = configuration->values[0] != 0.0;
    for (const ReplayCheckpointTriggerSurface &surface : session.CheckpointTriggerSurfaces()) {
        if (DistanceTargetSelects(surface, *configuration)) AppendDistanceTrigger(session, surface, tables);
    }
    if (tables->triangles.empty()) {
        *error = finish ? "this map has no finish" : "this map has no checkpoint at that map slot";
        return false;
    }
    configuration->distanceTriggerCount = static_cast<std::uint32_t>(tables->triggers.size());
    configuration->distanceTriangleCount = static_cast<std::uint32_t>(tables->triangles.size());
    double radius = 0.0;
    if (!FillDistanceShapes(definition.vehicle, configuration, &radius, error)) return false;
    FillBodySphere(configuration->distanceShapes, configuration->distanceShapeCount,
                   configuration->bodyCenter, &configuration->bodyRadius);
    configuration->values[6] = radius;
    return true;
}

// What targets and conditions measure from, of the cars that the map can put
// in place of the race's own.
bool FillOtherCars(const ReplaySimulationDefinition &definition,
                   simulation::CudaSearchEvaluatorConfiguration *evaluator,
                   std::string *error) {
    if (definition.otherCars.size() > std::size(evaluator->otherCars)) {
        *error = "the map has too many cars for the GPU";
        return false;
    }
    for (std::size_t index = 0u; index < definition.otherCars.size(); ++index) {
        const VehicleSimulationDefinition &vehicle = definition.otherCars[index].vehicle;
        simulation::CudaSearchOtherCar &car = evaluator->otherCars[index];
        if (!FillDistanceShapes(vehicle, car.shapeCount, car.shapes, car.shapeSources,
                                car.shapeWheels, car.shapeRound, car.radius, error)) {
            return false;
        }
        FillBodySphere(car.shapes, car.shapeCount, car.bodyCenter, &car.bodyRadius);
        const std::array<GmVec3, 4> radii = WheelShapeRadii(vehicle, car.wheelRound);
        for (std::size_t wheel = 0u; wheel < radii.size(); ++wheel) {
            car.wheelRadii[wheel][0] = radii[wheel].x;
            car.wheelRadii[wheel][1] = radii[wheel].y;
            car.wheelRadii[wheel][2] = radii[wheel].z;
        }
        FillWheelShapeRestPoses(vehicle, car.wheelShapeRestPoses);
    }
    return true;
}

bool FillCarTriggerExpressions(
        const ReplaySimulationSession &session,
        const ReplaySimulationDefinition &definition,
        simulation::CudaSearchEvaluatorConfiguration *evaluator,
        simulation::CudaSearchTriggerTables *tables,
        const std::vector<simulation::CudaSearchConditionInstruction> *conditions,
        bool useVulkan, std::string *error) {
    using Opcode = simulation::CudaSearchConditionOpcode;
    std::vector<std::int32_t> selectors;
    const auto scan = [&](const auto &instructions) {
        for (const auto &instruction : instructions) {
            if (instruction.opcode != Opcode::CarTriggerDistance) continue;
            const double slot = instruction.x;
            if (!std::isfinite(slot) || std::trunc(slot) != slot || slot < -2.0 ||
                slot > static_cast<double>(std::numeric_limits<std::int32_t>::max())) return false;
            const auto checked = static_cast<std::int32_t>(slot);
            if (std::find(selectors.begin(), selectors.end(), checked) == selectors.end())
                selectors.push_back(checked);
        }
        return true;
    };
    if ((conditions && !scan(*conditions)) || !scan(evaluator->scriptedInstructions)) {
        *error = "invalid car-to-trigger selector";
        return false;
    }
    if (selectors.empty()) return true;
    if (useVulkan) {
        *error = "car-to-trigger collision distance is not available on Vulkan";
        return false;
    }
    std::vector<bool> found(selectors.size(), false);
    for (const ReplayCheckpointTriggerSurface &surface : session.CheckpointTriggerSurfaces()) {
        if (surface.triangles.empty()) continue;
        const bool finish = surface.role != PhysicsSandboxCheckpointTriggerRole::Checkpoint;
        bool wanted = false;
        for (std::size_t i = 0u; i < selectors.size(); ++i) {
            const auto selector = selectors[i];
            if (finish ? selector == -2
                       : selector == -1 || (selector >= 0 &&
                                            static_cast<std::uint32_t>(selector) == surface.checkpointSlot)) {
                wanted = true;
                found[i] = true;
            }
        }
        const bool alreadyBound = evaluator->kind == simulation::CudaSearchEvaluatorKind::Distance &&
                DistanceTargetSelects(surface, *evaluator);
        if (wanted && !alreadyBound) AppendDistanceTrigger(session, surface, tables);
    }
    if (std::find(found.begin(), found.end(), false) != found.end()) {
        *error = "the map does not have collision geometry for a requested car-to-trigger distance";
        return false;
    }
    if (evaluator->distanceShapeCount == 0u) {
        double unusedRadius = 0.0;
        if (!FillDistanceShapes(definition.vehicle, evaluator, &unusedRadius, error)) return false;
    }
    if (evaluator->distanceShapeCount == 0u) {
        *error = "the car does not have collision shapes for a car-to-trigger distance";
        return false;
    }
    evaluator->carTriggerExpressionCount = static_cast<std::uint32_t>(tables->triggers.size());
    evaluator->distanceTriangleCount = static_cast<std::uint32_t>(tables->triangles.size());
    return true;
}

// Into result (default-constructed), not returned: the configuration is
// ~90 KB (the Distance target's tables), too much to copy through a thread's
// stack (1 MB on Windows).
void FillCudaEvaluator(const PhysicsSandboxCudaEvaluator &source,
                       simulation::CudaSearchEvaluatorConfiguration &result) {
    std::visit(
            [&result](const auto &evaluator) {
                using T = std::decay_t<decltype(evaluator)>;
                if constexpr (std::is_same_v<
                                      T,
                                      PhysicsSandboxCudaVelocityEvaluator>) {
                    result.kind =
                            simulation::CudaSearchEvaluatorKind::Velocity;
                    result.optionFlags =
                            (evaluator.projected ? 1u : 0u) |
                            (evaluator.alignmentEnabled ? 2u : 0u) |
                            (evaluator.towardsPoint
                                     ? simulation::CudaSearchVelocityTowardsPoint
                                     : 0u);
                    result.values[0] = evaluator.direction.x;
                    result.values[1] = evaluator.direction.y;
                    result.values[2] = evaluator.direction.z;
                    result.values[3] = evaluator.minimumAlignment;
                    result.values[4] = evaluator.point.x;
                    result.values[5] = evaluator.point.y;
                    result.values[6] = evaluator.point.z;
                    if (evaluator.holdTicks > 1u) {
                        result.optionFlags |= kVelocityHoldOptionFlag;
                        result.values[7] = static_cast<double>(evaluator.holdTicks);
                        result.values[8] = evaluator.holdAllowedDrop;
                    }
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaPointEvaluator>) {
                    result.kind =
                            simulation::CudaSearchEvaluatorKind::Point;
                    result.values[0] = evaluator.target.x;
                    result.values[1] = evaluator.target.y;
                    result.values[2] = evaluator.target.z;
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaPoseEvaluator>) {
                    result.kind =
                            simulation::CudaSearchEvaluatorKind::Pose;
                    result.values[0] = evaluator.targetPosition.x;
                    result.values[1] = evaluator.targetPosition.y;
                    result.values[2] = evaluator.targetPosition.z;
                    result.values[3] = evaluator.targetRotationX;
                    result.values[4] = evaluator.targetRotationY;
                    result.values[5] = evaluator.targetRotationZ;
                    result.values[6] = evaluator.targetRotationW;
                    result.values[7] = evaluator.rotationWeight;
                    for (std::size_t axis = 0u; axis < 6u; ++axis) {
                        result.values[8u + axis] = evaluator.axisWeights[axis];
                    }
                    result.optionFlags = pose_secondary::Flags(evaluator.secondaryMode);
                    result.values[14] = evaluator.secondaryTolerance;
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaVolumeEntryEvaluator>) {
                    result.kind =
                            simulation::CudaSearchEvaluatorKind::VolumeEntry;
                    result.values[0] = evaluator.minimum.x;
                    result.values[1] = evaluator.minimum.y;
                    result.values[2] = evaluator.minimum.z;
                    result.values[3] = evaluator.maximum.x;
                    result.values[4] = evaluator.maximum.y;
                    result.values[5] = evaluator.maximum.z;
                    result.optionFlags = evaluator.entrySpeed
                            ? simulation::CudaSearchEntrySpeed
                            : 0u;
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaCustomVolumeEntryEvaluator>) {
                    result.kind = simulation::CudaSearchEvaluatorKind::CustomVolumeEntry;
                    result.optionFlags =
                            static_cast<std::uint32_t>(evaluator.plane) |
                            (evaluator.entrySpeed
                                     ? simulation::CudaSearchEntrySpeed
                                     : 0u);
                    result.values[0] = evaluator.origin.x;
                    result.values[1] = evaluator.origin.y;
                    result.values[2] = evaluator.origin.z;
                    result.values[3] = evaluator.depth;
                    if (evaluator.turned) {
                        result.optionFlags |= simulation::CudaSearchTurnedVolume;
                        double *axes = result.values + simulation::CudaSearchTurnedVolumeAxes;
                        for (const PhysicsSandboxCudaVector3 &axis : evaluator.axes) {
                            *axes++ = axis.x;
                            *axes++ = axis.y;
                            *axes++ = axis.z;
                        }
                    }
                    result.customVolumeVertexCount = static_cast<std::uint32_t>(evaluator.polygon.size());
                    for (std::size_t i = 0u; i < evaluator.polygon.size(); ++i) {
                        result.customVolumeVertices[i][0] = evaluator.polygon[i].x;
                        result.customVolumeVertices[i][1] = evaluator.polygon[i].y;
                    }
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaDistanceEvaluator>) {
                    // The geometry comes from the session; see
                    // FillDistanceGeometry.
                    result.kind = simulation::CudaSearchEvaluatorKind::Distance;
                    // The CheckpointEvent layout, so its matching applies.
                    result.values[0] = evaluator.finish ? 1.0 : 0.0;
                    result.values[1] = evaluator.checkpointIndex;
                    result.values[2] = evaluator.lap;
                    result.values[3] = evaluator.checkpointSlot
                            ? static_cast<double>(*evaluator.checkpointSlot)
                            : -1.0;
                    result.values[4] = static_cast<double>(
                            evaluator.eventIndex & 0xffffffffull);
                    result.values[5] = static_cast<double>(
                            evaluator.eventIndex >> 32u);
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaGateEntryEvaluator>) {
                    static_assert(sizeof(result.customVolumeVertices) >=
                                          gate_entry::kMaximumGates * sizeof(gate_entry::Gate),
                                  "the gates fit where a custom volume's corners are");
                    result.kind = simulation::CudaSearchEvaluatorKind::GateEntry;
                    result.optionFlags = evaluator.soft ? 1u : 0u;
                    result.values[0] = evaluator.yawWeight;
                    result.values[1] = evaluator.speedWeight;
                    result.customVolumeVertexCount = static_cast<std::uint32_t>(evaluator.gates.size());
                    std::memcpy(result.customVolumeVertices, evaluator.gates.data(),
                                evaluator.gates.size() * sizeof(gate_entry::Gate));
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaStuntPointsEvaluator>) {
                    result.kind =
                            simulation::CudaSearchEvaluatorKind::StuntPoints;
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaCheckpointEvaluator>) {
                    result.kind =
                            simulation::CudaSearchEvaluatorKind::CheckpointEvent;
                    result.values[0] = evaluator.finish ? 1.0 : 0.0;
                    result.values[1] = evaluator.checkpointIndex;
                    result.values[2] = evaluator.lap;
                    result.values[3] = evaluator.checkpointSlot
                            ? static_cast<double>(*evaluator.checkpointSlot)
                            : -1.0;
                    result.values[4] = static_cast<double>(
                            evaluator.eventIndex & 0xffffffffull);
                    result.values[5] = static_cast<double>(
                            evaluator.eventIndex >> 32u);
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaConditionTimeEvaluator>) {
                    result.kind = evaluator.maximize
                            ? simulation::CudaSearchEvaluatorKind::ConditionTimeLatest
                            : simulation::CudaSearchEvaluatorKind::ConditionTimeEarliest;
                } else if constexpr (std::is_same_v<
                                             T,
                                             PhysicsSandboxCudaScriptedEvaluator>) {
                    result.kind =
                            simulation::CudaSearchEvaluatorKind::Scripted;
                    result.scriptedObjectiveCount = static_cast<std::uint32_t>(
                            evaluator.objectives.size());
                    std::uint32_t cursor = 0u;
                    for (std::uint32_t i = 0u;
                         i < result.scriptedObjectiveCount; ++i) {
                        const auto &source = evaluator.objectives[i];
                        simulation::CudaSearchScriptedObjective objective;
                        objective.kind = static_cast<std::uint32_t>(source.kind);
                        objective.target = source.target;
                        objective.firstInstruction = cursor;
                        objective.instructionCount = static_cast<std::uint32_t>(
                                source.instructions.size());
                        for (const auto &instruction : source.instructions) {
                            result.scriptedInstructions[cursor++] = {
                                    static_cast<simulation::CudaSearchConditionOpcode>(
                                            instruction.opcode),
                                    static_cast<simulation::CudaSearchConditionValue>(
                                            instruction.value),
                                    instruction.x, instruction.y, instruction.z};
                        }
                        simulation::scripted_lines::SetLine(&result, i, objective);
                    }
                } else {
                    result.kind =
                            simulation::CudaSearchEvaluatorKind::FinishTime;
                }
            },
            source);
}

simulation::CudaSearchInputEvent CudaInput(
        const PhysicsSandboxInputEvent &source) {
    simulation::CudaSearchInputEvent result;
    result.timeMs = source.timeMs;
    result.action = static_cast<std::uint32_t>(source.action);
    result.valueKind = static_cast<std::uint32_t>(source.value.kind);
    if (source.value.kind == PhysicsSandboxInputValueKind::Analog) {
        result.value = source.value.analog;
    } else {
        // A key that is down in some other way than most recordings have it
        // drives the car the same; the search engines know one way only.
        result.value =
                source.value.switchState == PhysicsSandboxSwitchState::Released
                ? 0 : 1;
    }
    return result;
}

PhysicsSandboxInputEvent PublicInput(
        const simulation::CudaSearchInputEvent &source) {
    PhysicsSandboxInputEvent result;
    result.timeMs = source.timeMs;
    result.action =
            static_cast<PhysicsSandboxInputAction>(source.action);
    result.value.kind =
            static_cast<PhysicsSandboxInputValueKind>(source.valueKind);
    if (result.value.kind == PhysicsSandboxInputValueKind::Analog) {
        result.value.analog = source.value;
    } else {
        result.value.switchState =
                static_cast<PhysicsSandboxSwitchState>(source.value);
    }
    return result;
}


bool OrthogonalUnitAxes(const std::array<PhysicsSandboxCudaVector3, 3> &axes) {
    for (std::size_t i = 0u; i < 3u; ++i) {
        for (std::size_t j = i; j < 3u; ++j) {
            const double dot = axes[i].x * axes[j].x + axes[i].y * axes[j].y + axes[i].z * axes[j].z;
            if (!(std::abs(dot - (i == j ? 1.0 : 0.0)) <= 1e-6)) return false;
        }
    }
    return true;
}

PhysicsSandboxError SearchError(
        PhysicsSandboxErrorCode code,
        const std::string &diagnostic) {
    PhysicsSandboxError result;
    result.code = code;
    result.diagnostic = diagnostic;
    return result;
}

}  // namespace

PhysicsSandboxState::PhysicsSandboxState(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl)) {}
PhysicsSandboxState::PhysicsSandboxState(const PhysicsSandboxState &) = default;
PhysicsSandboxState &PhysicsSandboxState::operator=(
        const PhysicsSandboxState &) = default;
PhysicsSandboxState::PhysicsSandboxState(PhysicsSandboxState &&) noexcept =
        default;
PhysicsSandboxState &PhysicsSandboxState::operator=(
        PhysicsSandboxState &&) noexcept = default;
PhysicsSandboxState::~PhysicsSandboxState() = default;

const PhysicsSandboxStateView &PhysicsSandboxState::View() const noexcept {
    static const PhysicsSandboxStateView empty;
    return impl_ ? impl_->view : empty;
}

PhysicsSandbox::PhysicsSandbox(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
PhysicsSandbox::PhysicsSandbox(PhysicsSandbox &&) noexcept = default;
PhysicsSandbox &PhysicsSandbox::operator=(PhysicsSandbox &&) noexcept = default;
PhysicsSandbox::~PhysicsSandbox() = default;

SimulationBackend PhysicsSandbox::Backend() const noexcept {
    return impl_ ? impl_->options.backend : SimulationBackend::Reference;
}

PhysicsSandboxResult<PhysicsSandboxStateView> PhysicsSandbox::LoadReplay(
        ByteView replayBytes,
        const ReplayIdentity &identity) noexcept {
    return LoadScenarioFile(replayBytes, identity, false);
}

PhysicsSandboxResult<PhysicsSandboxStateView> PhysicsSandbox::LoadScenario(
        ByteView scenarioBytes,
        const ReplayIdentity &identity) noexcept {
    return LoadScenarioFile(scenarioBytes, identity, true);
}

PhysicsSandboxResult<PhysicsSandboxStateView> PhysicsSandbox::LoadScenarioFile(
        ByteView replayBytes,
        const ReplayIdentity &identity,
        bool acceptStandaloneChallenge) noexcept {
    try {
        if (!impl_ || !replayBytes.IsValid() || replayBytes.size == 0u ||
            identity.name.empty()) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "invalid sandbox scenario request"));
        }
        ReplayFile replay;
        bool standaloneChallenge = false;
        ReplayFileReadError readError = ReadReplayBytes(
                reinterpret_cast<const std::uint8_t *>(replayBytes.data),
                replayBytes.size,
                &replay);
        if (readError == ReplayFileReadError::InvalidContainer &&
            acceptStandaloneChallenge) {
            readError = ReadChallengeBytes(
                    reinterpret_cast<const std::uint8_t *>(
                            replayBytes.data),
                    replayBytes.size,
                    &replay);
            standaloneChallenge =
                    readError == ReplayFileReadError::Success;
        }
        if (readError != ReplayFileReadError::Success) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::ReplayLoadingFailed,
                            readError == ReplayFileReadError::NoRecordedInputs
                                    ? "sandbox replay has no recorded inputs"
                                    : "sandbox scenario could not be decoded",
                            ReplayDecodeError(readError, identity)));
        }
        if (standaloneChallenge &&
            impl_->options.timelineMode !=
                    PhysicsSandboxTimelineMode::Canonical) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::InvalidRequest,
                            "standalone challenges require the canonical "
                            "timeline mode"));
        }
        if (impl_->options.timelineMode ==
                    PhysicsSandboxTimelineMode::RecordedReplay &&
            !replay.HasValidationInput()) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::ReplayLoadingFailed,
                                 "sandbox replay has no playable input"));
        }
        ReplayAssetRoute route;
        const ReplayAssetRouteResult routeResult =
                BuildReplayAssetRoute(replay, &route);
        if (routeResult != ReplayAssetRouteResult::Success) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::ReplayLoadingFailed,
                            "sandbox scenario route is unsupported",
                            ReplayRouteError(routeResult, identity, replay)));
        }
        if ((impl_->options.backend == SimulationBackend::Cuda ||
             impl_->options.backend == SimulationBackend::Hip) &&
            !IsCudaSupportedRoute(route)) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::SimulationFailed,
                            "CUDA simulation scope is unsupported",
                            CudaScopeError(route, identity,
                                           impl_->options.backend)));
        }
        Result<PreparedAssets> prepared = PrepareAssets(
                impl_->validationState, route, replay.MapInput(), identity);
        if (!prepared) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::MapLoadingFailed,
                            "sandbox assets could not be prepared",
                            std::move(prepared).Error()));
        }

        auto session = std::make_unique<ReplaySimulationSession>(
                impl_->options.backend);
        // The game's random sequence picks block variants while the map is
        // built: every load starts it where a validation starts it, so a map
        // gets the same blocks on any thread (race view, search threads) and
        // in any process, whatever was loaded there before.
        tmnf::simulation::ResetGameRandomSequence();
        CGameCtnReplayMapInput mapInput = replay.MapInput();
        SetWorld(!impl_->options.mapWorld.has_value()
                         ? ExpectedWorld(replay, prepared.Value())
                         : FromPublicMapWorld(*impl_->options.mapWorld),
                 prepared.Value(), mapInput);
        auto preload = std::make_unique<CGameCtnReplayChallengeMapPreload>();
        ReplayChallengePreloadResult preloadResult = preload->Preload(
                mapInput,
                prepared.Value().MapAssets(mapInput),
                *prepared.Value().decorationAssets,
                *session);
        MapWorldDifference difference =
                WorldDifference(*preload, prepared.Value(), replay);
        const bool recordingDecidesMap =
                !impl_->options.mapWorld.has_value() && !standaloneChallenge &&
                replay.HasValidationInput();
        const std::uint64_t replayFingerprint = Fingerprint(replayBytes);
        const std::optional<RecordedMap> known = FindKnownMap(
                impl_->validationState, replay, replayFingerprint);
        const bool asksForMap =
                recordingDecidesMap &&
                preloadResult == ReplayChallengePreloadResult::Success &&
                (known.has_value()
                         ? known->playerFile.has_value() ||
                                   known->world != mapInput.World()
                         : (difference.any ||
                            HoldsTMUnlimiterContents(replay)) &&
                                   !OtherWorlds(replay, mapInput.World(),
                                                difference).empty());
        bool usesPlayerMapFile = false;
        bool repeats = true;
        bool scriptsStopped = false;
        std::string playerMapFile;
        if (preloadResult == ReplayChallengePreloadResult::Success &&
            !impl_->options.mapWorld.has_value()) {
            RecordedMap recorded{mapInput.World(), std::nullopt, false, {}};
            if (asksForMap) {
                recorded = MapOfRecording(
                        impl_->validationState, replay, replayFingerprint,
                        route, prepared.Value(), identity);
            } else if (!recordingDecidesMap) {
                recorded.world = ExpectedWorld(replay, prepared.Value(),
                                               difference.blockOutsideMap);
            }
            usesPlayerMapFile = recorded.playerFile.has_value();
            if (usesPlayerMapFile) {
                playerMapFile = recorded.playerFile->path;
                difference.any = true;
            }
            if (usesPlayerMapFile || recorded.world != mapInput.World()) {
                mapInput = replay.MapInput();
                SetWorld(recorded.world, prepared.Value(), mapInput);
                session = std::make_unique<ReplaySimulationSession>(
                        impl_->options.backend);
                tmnf::simulation::ResetGameRandomSequence();
                preload =
                        std::make_unique<CGameCtnReplayChallengeMapPreload>();
                preloadResult = preload->Preload(
                        mapInput,
                        prepared.Value().MapAssets(mapInput),
                        *prepared.Value().decorationAssets,
                        *session);
            }
        }
        if (preloadResult != ReplayChallengePreloadResult::Success) {
            ValidationError error =
                    PreloadError(preloadResult, replay,
                                 prepared.Value().missingBlocks, identity);
            if ((impl_->options.backend == SimulationBackend::Cuda ||
                 impl_->options.backend == SimulationBackend::Hip ||
                 impl_->options.backend == SimulationBackend::Vulkan) &&
                !session->CudaInitializationDiagnostic().empty()) {
                error.diagnostic =
                        session->CudaInitializationDiagnostic();
            }
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::MapLoadingFailed,
                            ("sandbox map could not be loaded" +
                             NotSimulatedText(
                                     NotSimulated(
                                             replay,
                                             SimulationBackend::OptimizedCpu),
                                     prepared.Value().missingBlocks))
                                    .c_str(),
                            std::move(error)));
        }
        ReplaySimulationDefinitionBuild definition =
                BuildReplaySimulationDefinition(
                        *prepared.Value().vehicleSources,
                        preload->WaterDefinition());
        if (!definition) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::MapLoadingFailed,
                            "sandbox vehicle definition could not be built",
                            DefinitionError(definition.Error(), identity)));
        }
        if (const auto error = SetMapOfRace(
                    mapInput, route, prepared.Value(), *session,
                    preload->CellSize(), impl_->options.backend,
                    definition.Value())) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::MapLoadingFailed,
                            "sandbox vehicle definition could not be built",
                            DefinitionError(*error, identity)));
        }
        session->ActivateStaticScene();
        session->SetRecordContactChecks(impl_->options.recordContactChecks);
        std::uint32_t prestartDurationMs = impl_->requestedPrestartDurationMs;
        if (!standaloneChallenge) {
            SetStartLine(replay, mapInput, *session, definition.Value());
            ReplayValidationConfiguration start{
                    std::numeric_limits<std::uint32_t>::max(),
                    impl_->options.tickDurationMs, prestartDurationMs, {},
                    SandboxInputTimeBaseMs};
            start.ghostClockMs = RecordedClockMs(
                    replay, route.validationMode, *session,
                    definition.Value(), start);
            prestartDurationMs = RecordedCountdownMs(
                    replay, route.validationMode, *session,
                    definition.Value(), start);
            start.validationPrestartMs = prestartDurationMs;
            // An ordinary recording shows by its own drive that the map is
            // right; only one that does not needs the search for another.
            const bool checksMap = recordingDecidesMap && !asksForMap &&
                                   !known.has_value();
            RecordedDriveQuestion question;
            question.replayFingerprint = replayFingerprint;
            question.world = mapInput.World();
            question.playerMapFile = playerMapFile;
            question.missingBlocks = prepared.Value().missingBlocks;
            question.blocks = mapInput.BlockCount();
            question.triangles = session->StaticCollisionTriangles().size();
            question.tickDurationMs = start.controlTickMs;
            question.prestartMs = prestartDurationMs;
            question.raceClockMs = definition.Value().raceClockMs;
            question.ghostClockMs = start.ghostClockMs;
            // (all of the race is looked at anyway where the map does more)
            question.wholeRace =
                    checksMap || definition.Value().raceClips.Active() ||
                    !definition.Value().blockPeriodsMs.empty();
            std::optional<RecordedDrive> knownDrive =
                    KnownDrives().Find(question);
            if (!knownDrive.has_value()) {
                knownDrive = FindRecordedDrive(
                        replay, route.validationMode, *session,
                        definition.Value(), start, checksMap);
                KnownDrives().Add(std::move(question), *knownDrive);
            }
            RecordedDrive drive = *std::move(knownDrive);
            if (checksMap && drive.repeats) {
                KnownMaps().Add(replayFingerprint,
                                {mapInput.World(), std::nullopt, true, {}});
            } else if (checksMap) {
                const RecordedMap recorded = MapOfRecording(
                        impl_->validationState, replay, replayFingerprint,
                        route, prepared.Value(), identity);
                if (recorded.playerFile.has_value() ||
                    recorded.world != mapInput.World()) {
                    // Now the answer is known: the next load starts with it.
                    return LoadScenarioFile(replayBytes, identity,
                                            acceptStandaloneChallenge);
                }
            }
            repeats = drive.repeats;
            scriptsStopped = drive.scriptsStopped;
            SetRecordedDrive(std::move(drive), definition.Value());
        }

        const bool hasScripts = (replay.MapInput().TMUnlimiter().contents &
                                 TMUnlimiterScripts) != 0u;
        std::vector<PhysicsSandboxInputEvent> inputs;
        std::vector<PhysicsSandboxInputEvent> countdownInputs;
        if (impl_->options.timelineMode ==
            PhysicsSandboxTimelineMode::Canonical) {
            inputs.push_back({
                    0,
                    PhysicsSandboxInputAction::RaceRunning,
                    {PhysicsSandboxInputValueKind::Switch,
                     PhysicsSandboxSwitchState::Pressed,
                     0}});
            for (const ReplayInputEvent &event :
                 replay.InputTimeline().Events()) {
                const std::int64_t relative =
                        static_cast<std::int64_t>(event.timeMs) -
                        SandboxInputTimeBaseMs;
                if (hasScripts && !standaloneChallenge && relative < 0 &&
                    IsScriptKey(event.action)) {
                    countdownInputs.push_back(
                            {static_cast<std::int32_t>(relative),
                             ToSandboxAction(event.action),
                             ToSandboxValue(event.value)});
                }
            }
        } else {
            inputs.reserve(replay.InputTimeline().Events().size());
            for (const ReplayInputEvent &event :
                 replay.InputTimeline().Events()) {
                const std::int64_t relative =
                        static_cast<std::int64_t>(event.timeMs) -
                        SandboxInputTimeBaseMs;
                if (relative < std::numeric_limits<std::int32_t>::min() ||
                    relative > std::numeric_limits<std::int32_t>::max()) {
                    return PhysicsSandboxResult<
                            PhysicsSandboxStateView>::Failure(
                            SandboxError(
                                    PhysicsSandboxErrorCode::ReplayLoadingFailed,
                                    "sandbox replay input time is out of range"));
                }
                const std::int32_t timeMs = static_cast<std::int32_t>(relative);
                if (IsScriptKey(event.action) && !hasScripts) {
                    inputs.push_back({timeMs, PhysicsSandboxInputAction::Unmapped,
                                      {}});
                    continue;
                }
                inputs.push_back({timeMs, ToSandboxAction(event.action),
                                  ToSandboxValue(event.value)});
            }
        }

        PhysicsSandboxSceneView scene = BuildSandboxScene(
                *session, definition.Value());
        const ReplayChallengeMetadata &challenge = replay.ChallengeMetadata();
        PhysicsSandboxRaceRules &rules = scene.raceRules;
        rules.mapEnvironment = ToPublicMapEnvironment(route.mapEnvironment);
        rules.decorationEnvironment =
                ToPublicMapEnvironment(route.decorationEnvironment);
        rules.vehicleModel = ToPublicVehicleModel(route.vehicleModel);
        rules.playMode = ToPublicPlayMode(
                challenge.playMode.value_or(EChallengePlayMode::Race));
        rules.lapRace = challenge.isLapRace;
        rules.requiredLaps = challenge.isLapRace ? challenge.lapCount : 1u;
        rules.stuntsTimeLimitMs =
                route.validationMode == ReplayValidationMode::Stunts
                        ? challenge.stuntsTimeLimitMs.value_or(
                                  DefaultChallengeStuntsTimeLimitMs)
                        : 0u;
        // A map both build alike is the game's.
        const MapWorld mapWorld =
                difference.any || HoldsTMUnlimiterContents(replay) ||
                                CreatesLastBlockFirst(
                                        mapInput.World(),
                                        mapInput.TMUnlimiter().version)
                ? ToPublicMapWorld(mapInput.World())
                : MapWorld::Game;
        rules.mapWorld = mapWorld;
        rules.carChanges =
                definition.Value().raceClips.Active()
                        ? RaceClipsFingerprint(replay.MapInput().Clips())
                        : 0u;
        rules.notSimulated =
                NotSimulated(replay, impl_->options.backend);
        if (!repeats || scriptsStopped) {
            AddWhyNotRepeated(rules.notSimulated, replay.MapInput().Clips(),
                              scriptsStopped);
        }
        rules.missingBlocks = prepared.Value().missingBlocks;
        rules.missingTextures = prepared.Value().missingTextures;
        rules.usesPlayerMapFile = usesPlayerMapFile;
        rules.playerMapFile = std::move(playerMapFile);
        rules.mapFingerprint = MapFingerprint(scene, mapInput);
        PhysicsSandboxRecordedFrames &frames = scene.recordedFrames;
        const RaceClipPlan &raceClips = definition.Value().raceClips;
        if ((definition.Value().raceClockMs != 0u ||
             !definition.Value().blockPeriodsMs.empty() ||
             raceClips.scripts != nullptr) &&
            !standaloneChallenge) {
            frames.clockAtStartMs =
                    definition.Value().raceClockMs + prestartDurationMs;
        }
        frames.clipStartDelays = raceClips.startDelays;
        for (const std::uint32_t tickMs :
             definition.Value().ticksWithoutFrame) {
            frames.ticksWithoutFrame.push_back(static_cast<std::int32_t>(
                    tickMs - prestartDurationMs));
        }
        for (const std::uint32_t tickMs :
             definition.Value().ticksWithMoreFrames) {
            frames.ticksWithMoreFrames.push_back(static_cast<std::int32_t>(
                    tickMs - prestartDurationMs));
        }
        frames.bodyAsOnGround = raceClips.bodyAsOnGround;
        frames.scriptDraws = raceClips.scriptDraws;
        if (raceClips.scriptStart != nullptr) {
            frames.scriptStart = *raceClips.scriptStart;
        }
        frames.startLine = definition.Value().startLine;
        frames.countdownInputs = countdownInputs;
        if (prestartDurationMs != impl_->requestedPrestartDurationMs) {
            frames.countdownMs = prestartDurationMs;
        }
        PhysicsSandboxRenderSceneHandle renderScene =
                session->StaticRenderScene();
        if (!renderScene) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(
                            PhysicsSandboxErrorCode::MapLoadingFailed,
                            "sandbox visual scene could not be built"));
        }
        auto publishedScene = std::make_shared<const PhysicsSandboxSceneView>(std::move(scene));
        impl_->session = std::move(session);
        impl_->definition = std::move(definition).Value();
        impl_->inputMetadata = replay.InputTimeline().Metadata();
        if (impl_->options.timelineMode ==
            PhysicsSandboxTimelineMode::Canonical) {
            impl_->simulationHorizonMs =
                    *impl_->options.simulationHorizonMs;
            impl_->inputMetadata.durationMs = impl_->simulationHorizonMs;
            impl_->inputMetadata.raceTimeMs.reset();
            impl_->inputMetadata.respawnCount.reset();
            impl_->inputMetadata.stuntScore.reset();
            if (impl_->options.validationSeed.has_value()) {
                impl_->inputMetadata.validationSeed =
                        *impl_->options.validationSeed;
            }
            impl_->definedActions = {
                    ReplayInputActionKind::Accelerate,
                    ReplayInputActionKind::Gas,
                    ReplayInputActionKind::Brake,
                    ReplayInputActionKind::Steer,
                    ReplayInputActionKind::SteerLeft,
                    ReplayInputActionKind::SteerRight,
                    ReplayInputActionKind::RaceRunning,
                    ReplayInputActionKind::Respawn,
                    ReplayInputActionKind::Horn,
                    ReplayInputActionKind::TMUnlimiterKey1,
                    ReplayInputActionKind::TMUnlimiterKey2};
            impl_->provenance = ReplayInputProvenance::Scripted;
        } else {
            impl_->simulationHorizonMs = impl_->inputMetadata.durationMs;
            impl_->definedActions = replay.InputTimeline().DefinedActions();
            impl_->provenance = replay.InputTimeline().Provenance();
        }
        impl_->challengeMetadata = replay.ChallengeMetadata();
        impl_->route = route;
        impl_->identity = identity;
        // A state only fits a sandbox of the same world and map.
        impl_->scenarioFingerprint = replayFingerprint ^
                TMUnlimiterFingerprint *
                        (static_cast<std::uint64_t>(mapWorld) +
                         (usesPlayerMapFile ? 16u : 0u));
        impl_->scene = std::move(publishedScene);
        impl_->renderScene = std::move(renderScene);
        impl_->inputs = SandboxInputStorage::Full(std::move(inputs));
        impl_->countdownInputs = std::move(countdownInputs);
        impl_->options.prestartDurationMs = prestartDurationMs;
        impl_->prestartTicks =
                impl_->options.prestartDurationMs /
                impl_->options.tickDurationMs;
        PhysicsSandboxResult<ReplayControlPlan> plan =
                impl_->BuildControlPlan(*impl_->inputs->base);
        if (!plan) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    std::move(plan).Error());
        }
        impl_->controlPlan = SandboxControlPlanStorage::Full(
                std::move(plan).Value());
        impl_->loaded = true;
        return impl_->Restart(0u);
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed while loading sandbox"));
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox replay loading failure"));
    }
}

PhysicsSandboxResult<std::string> PhysicsSandbox::ReadMapName()
        const noexcept {
    try {
        if (!impl_ || !impl_->loaded) {
            return PhysicsSandboxResult<std::string>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "sandbox has no loaded map name"));
        }
        return PhysicsSandboxResult<std::string>::Success(
                impl_->challengeMetadata.mapName);
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<std::string>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "could not copy sandbox map name"));
    } catch (...) {
        return PhysicsSandboxResult<std::string>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox map name read failure"));
    }
}

PhysicsSandboxResult<std::vector<PhysicsSandboxInputEvent>>
PhysicsSandbox::ReadInputs() const noexcept {
    try {
        if (!impl_ || !impl_->loaded) {
            return PhysicsSandboxResult<
                    std::vector<PhysicsSandboxInputEvent>>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "sandbox has no loaded inputs"));
        }
        return PhysicsSandboxResult<
                std::vector<PhysicsSandboxInputEvent>>::Success(
                        impl_->inputs->Materialize());
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<
                std::vector<PhysicsSandboxInputEvent>>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "could not copy sandbox inputs"));
    } catch (...) {
        return PhysicsSandboxResult<
                std::vector<PhysicsSandboxInputEvent>>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox input read failure"));
    }
}

PhysicsSandboxResult<std::size_t> PhysicsSandbox::ReplaceInputs(
        std::vector<PhysicsSandboxInputEvent> events) noexcept {
    try {
        if (!impl_ || !impl_->loaded) {
            return PhysicsSandboxResult<std::size_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "sandbox has no loaded scenario"));
        }
        const std::int64_t currentTime = static_cast<std::int64_t>(
                impl_->cursor - impl_->prestartTicks) *
                impl_->options.tickDurationMs;
        const std::vector<PhysicsSandboxInputEvent> currentInputs =
                impl_->inputs->Materialize();
        std::vector<PhysicsSandboxInputEvent> oldPast;
        std::vector<PhysicsSandboxInputEvent> newPast;
        for (const PhysicsSandboxInputEvent &event : currentInputs) {
            if (event.timeMs < currentTime) oldPast.push_back(event);
        }
        for (const PhysicsSandboxInputEvent &event : events) {
            if (event.timeMs < currentTime) newPast.push_back(event);
        }
        if (oldPast.size() != newPast.size() ||
            !std::equal(oldPast.begin(), oldPast.end(), newPast.begin(),
                        SameInputEvent)) {
            return PhysicsSandboxResult<std::size_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "past sandbox inputs are immutable"));
        }
        PhysicsSandboxResult<ReplayControlPlan> plan =
                impl_->BuildControlPlan(events);
        if (!plan) {
            return PhysicsSandboxResult<std::size_t>::Failure(
                    std::move(plan).Error());
        }
        if (impl_->cursor > plan.Value().ticks.size()) {
            return PhysicsSandboxResult<std::size_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "input replacement ends before current tick"));
        }
        impl_->inputs = SandboxInputStorage::Full(std::move(events));
        impl_->controlPlan = SandboxControlPlanStorage::Full(
                std::move(plan).Value());
        return PhysicsSandboxResult<std::size_t>::Success(
                impl_->inputs->Size());
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<std::size_t>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed while replacing inputs"));
    } catch (...) {
        return PhysicsSandboxResult<std::size_t>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox input replacement failure"));
    }
}

PhysicsSandboxResult<std::size_t> PhysicsSandbox::ReplaceInputWindow(
        std::int64_t minimumTimeMs,
        std::int64_t maximumTimeMs,
        std::vector<PhysicsSandboxInputEvent> events) noexcept {
    try {
        if (!impl_ || !impl_->loaded || !impl_->inputs ||
            !impl_->controlPlan || minimumTimeMs < 0 ||
            maximumTimeMs < minimumTimeMs ||
            minimumTimeMs % impl_->options.tickDurationMs != 0 ||
            maximumTimeMs % impl_->options.tickDurationMs != 0 ||
            maximumTimeMs >
                    static_cast<std::int64_t>(
                            impl_->simulationHorizonMs)) {
            return PhysicsSandboxResult<std::size_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "invalid sandbox input window"));
        }
        const std::int64_t currentTimeMs =
                static_cast<std::int64_t>(
                        impl_->cursor - impl_->prestartTicks) *
                impl_->options.tickDurationMs;
        if (minimumTimeMs < currentTimeMs) {
            return PhysicsSandboxResult<std::size_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "past sandbox inputs are immutable"));
        }

        std::int32_t previousTimeMs = std::numeric_limits<std::int32_t>::min();
        for (const PhysicsSandboxInputEvent &event : events) {
            if (event.timeMs < minimumTimeMs ||
                event.timeMs > maximumTimeMs) {
                return PhysicsSandboxResult<std::size_t>::Failure(
                        SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                     "sandbox input window contains an event outside its bounds"));
            }
            if (event.timeMs < previousTimeMs) {
                return PhysicsSandboxResult<std::size_t>::Failure(
                        SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                     "sandbox input window is not time ordered"));
            }
            if (event.value.kind == PhysicsSandboxInputValueKind::Analog &&
                !IsAnalogInputStateValid(event.value.analog)) {
                return PhysicsSandboxResult<std::size_t>::Failure(
                        SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                     "sandbox input window contains an invalid analog value"));
            }
            previousTimeMs = event.timeMs;
        }

        const std::array<SandboxInputSpan, 3> current =
                impl_->inputs->Spans();

        // The plan after the window is the base plan again only from where
        // each input the window changes gets its next event: until then that
        // input still holds what the window left it at. An event of another
        // input is no such point, even one that wins at that moment: analog
        // gas hides the accelerate key only until the next key event.
        constexpr std::array<PhysicsSandboxInputAction, 6> heldActions{{
                PhysicsSandboxInputAction::Accelerate,
                PhysicsSandboxInputAction::Gas,
                PhysicsSandboxInputAction::Brake,
                PhysicsSandboxInputAction::Steer,
                PhysicsSandboxInputAction::SteerLeft,
                PhysicsSandboxInputAction::SteerRight,
        }};
        std::array<bool, heldActions.size()> affected{};
        const auto markAffected = [&](PhysicsSandboxInputAction action) {
            for (std::size_t index = 0u; index < heldActions.size(); ++index) {
                if (heldActions[index] == action) affected[index] = true;
            }
        };
        for (const SandboxInputSpan &span : current) {
            const SandboxInputSpan replaced{
                    span.Before(minimumTimeMs).last,
                    span.After(maximumTimeMs).first};
            for (const PhysicsSandboxInputEvent &event : replaced) {
                markAffected(event.action);
            }
        }
        for (const PhysicsSandboxInputEvent &event : events) {
            markAffected(event.action);
        }

        std::int64_t replacementEndTimeMs = maximumTimeMs;
        const std::int64_t horizonMs =
                static_cast<std::int64_t>(impl_->simulationHorizonMs);
        std::size_t waiting = static_cast<std::size_t>(
                std::count(affected.begin(), affected.end(), true));
        for (const SandboxInputSpan &span : current) {
            if (waiting == 0u) break;
            for (const PhysicsSandboxInputEvent &event :
                 span.After(maximumTimeMs)) {
                if (waiting == 0u) break;
                for (std::size_t index = 0u; index < heldActions.size();
                     ++index) {
                    if (!affected[index] || heldActions[index] != event.action) {
                        continue;
                    }
                    affected[index] = false;
                    --waiting;
                    replacementEndTimeMs = std::max(
                            replacementEndTimeMs,
                            std::min<std::int64_t>(event.timeMs, horizonMs));
                }
            }
        }
        if (waiting != 0u) {
            replacementEndTimeMs = std::max(replacementEndTimeMs, horizonMs);
        }
        replacementEndTimeMs =
                (replacementEndTimeMs /
                 impl_->options.tickDurationMs) *
                impl_->options.tickDurationMs;

        // (a search replaces the same window again and again)
        std::vector<ReplayControlTick> ticks =
                impl_->TakeUnusedReplacement();
        if (std::optional<PhysicsSandboxError> error =
                    impl_->BuildControlWindow(
                            minimumTimeMs, maximumTimeMs, replacementEndTimeMs,
                            events, &ticks)) {
            return PhysicsSandboxResult<std::size_t>::Failure(
                    std::move(*error));
        }
        const SandboxControlPlanStorage &previousPlan = *impl_->controlPlan;
        const std::size_t ticksBegin = ticks.empty()
                ? 0u
                : ticks.front().timeMs / impl_->options.tickDurationMs - 1u;
        if (ticks.empty() || ticksBegin + ticks.size() > previousPlan.Size()) {
            return PhysicsSandboxResult<std::size_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "sandbox input window exceeds the control plan"));
        }

        // A sandbox has one window over its base inputs and one replacement
        // over its base plan: where there is one already, it grows to cover
        // both.
        auto inputStorage = std::make_shared<SandboxInputStorage>();
        inputStorage->base = impl_->inputs->base;
        if (!impl_->inputs->window) {
            inputStorage->window = SandboxInputWindow{
                    minimumTimeMs, maximumTimeMs, std::move(events)};
        } else {
            SandboxInputWindow merged;
            merged.minimumTimeMs = std::min(
                    minimumTimeMs, impl_->inputs->window->minimumTimeMs);
            merged.maximumTimeMs = std::max(
                    maximumTimeMs, impl_->inputs->window->maximumTimeMs);
            for (const SandboxInputSpan &span : current) {
                merged.events.insert(
                        merged.events.end(),
                        span.Before(merged.minimumTimeMs).last,
                        span.Before(minimumTimeMs).last);
            }
            merged.events.insert(
                    merged.events.end(), events.begin(), events.end());
            for (const SandboxInputSpan &span : current) {
                merged.events.insert(
                        merged.events.end(),
                        span.After(maximumTimeMs).first,
                        span.After(merged.maximumTimeMs).first);
            }
            inputStorage->window = std::move(merged);
        }

        auto controlStorage =
                std::make_shared<SandboxControlPlanStorage>();
        controlStorage->base = previousPlan.base;
        controlStorage->replacementBegin = ticksBegin;
        if (previousPlan.replacement.empty()) {
            controlStorage->replacement = std::move(ticks);
        } else {
            const std::size_t ticksEnd = ticksBegin + ticks.size();
            const std::size_t begin = std::min(
                    ticksBegin, previousPlan.replacementBegin);
            const std::size_t end = std::max(
                    ticksEnd, previousPlan.replacementBegin +
                            previousPlan.replacement.size());
            std::vector<ReplayControlTick> &merged =
                    controlStorage->replacement;
            merged.reserve(end - begin);
            for (std::size_t index = begin; index < ticksBegin; ++index) {
                merged.push_back(previousPlan.Tick(index));
            }
            merged.insert(merged.end(), ticks.begin(), ticks.end());
            for (std::size_t index = ticksEnd; index < end; ++index) {
                merged.push_back(previousPlan.Tick(index));
            }
            controlStorage->replacementBegin = begin;
        }
        impl_->inputs = std::move(inputStorage);
        impl_->lastReplacement = controlStorage;
        impl_->controlPlan = std::move(controlStorage);
        return PhysicsSandboxResult<std::size_t>::Success(
                impl_->inputs->Size());
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<std::size_t>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed while replacing input window"));
    } catch (...) {
        return PhysicsSandboxResult<std::size_t>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox input window failure"));
    }
}

PhysicsSandboxResult<std::uint64_t> PhysicsSandbox::AdvanceTicks(
        std::uint32_t count, PhysicsSandboxStateView &state) noexcept {
    try {
        if (!impl_ || !impl_->loaded || count == 0u ||
            !impl_->controlPlan ||
            impl_->cursor > impl_->controlPlan->Size() ||
            count > impl_->controlPlan->Size() - impl_->cursor) {
            return PhysicsSandboxResult<std::uint64_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "invalid sandbox tick advance"));
        }
        tmnf::simulation::DeterministicExecutionScope deterministicScope;
        if (!deterministicScope.Established()) {
            return PhysicsSandboxResult<std::uint64_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 "deterministic execution mode is unavailable"));
        }
        const ReplaySimulationRunResult result =
                impl_->AdvanceControlPlan(impl_->cursor, count);
        if (result != ReplaySimulationRunResult::Success ||
            !deterministicScope.Restore()) {
            return PhysicsSandboxResult<std::uint64_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 "sandbox tick advance failed"));
        }
        impl_->cursor += count;
        if (std::optional<PhysicsSandboxError> error =
                    impl_->ReadView(state, impl_->advancedState)) {
            return PhysicsSandboxResult<std::uint64_t>::Failure(
                    std::move(*error));
        }
        return PhysicsSandboxResult<std::uint64_t>::Success(state.timeMs);
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<std::uint64_t>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed during sandbox advance"));
    } catch (...) {
        return PhysicsSandboxResult<std::uint64_t>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox advance failure"));
    }
}

struct PhysicsSandboxTicks::Impl {
    ReplayTickRecorder recorder;
    bool keepsConditions = false;
    bool keepsShapes = false;
    // Before the first of the ticks.
    std::uint64_t tick = 0u;
    std::uint32_t tickDurationMs = 0u;
    std::uint32_t prestartDurationMs = 0u;
};

PhysicsSandboxTicks::PhysicsSandboxTicks() noexcept = default;
PhysicsSandboxTicks::PhysicsSandboxTicks(PhysicsSandboxTicks &&) noexcept = default;
PhysicsSandboxTicks &PhysicsSandboxTicks::operator=(PhysicsSandboxTicks &&) noexcept = default;
PhysicsSandboxTicks::~PhysicsSandboxTicks() = default;

std::size_t PhysicsSandboxTicks::Size() const noexcept {
    return impl_ ? impl_->recorder.size : 0u;
}

void PhysicsSandboxTicks::Read(std::size_t index, PhysicsSandboxStateView &state) const {
    if (index >= Size()) {
        return;
    }
    const ReplayTickRecorder &recorder = impl_->recorder;
    const ReplayTickRecorder::Tick &tick = recorder.ticks[index];
    state.tick = impl_->tick + index + 1u;
    state.timeMs = state.tick * impl_->tickDurationMs;
    WriteDrive(state, tick.frame, tick.controls, tick.race);
    state.carScale = ToPublicVector(tick.carScale);
    state.carNumber = tick.carNumber;
    state.respawnCount = tick.respawnCount;
    if (tick.race.raceCompleted) {
        WriteFinishTime(state, recorder.finishTime, recorder.finishTimeMs, impl_->prestartDurationMs);
    } else {
        state.finishTime.reset();
        state.finishTimeMs.reset();
    }
    if (recorder.keepsConditions) {
        const ReplayTickRecorder::Condition &condition = recorder.conditions[index];
        WriteCondition(state, condition.car);
        state.stuntsScore = condition.stuntsScore;
    }
    if (recorder.keepsShapes) {
        const ReplayTickRecorder::Shapes &shapes = recorder.shapes[index];
        for (std::size_t wheel = 0u; wheel < shapes.wheels.size(); ++wheel) {
            const auto &shape = shapes.wheels[wheel];
            state.wheelShapes[wheel] = shape.hasShape
                    ? ToPublicWheelShape(shape.pose, shape.radii)
                    : PhysicsSandboxWheelShape{{{}, {}, {}, {}}, {}};
        }
        state.blockClockMs = shapes.blockClockMs;
    }
    state.acceptedCheckpointEvents.clear();
    for (const ReplayTickRecorder::Event &event : recorder.events) {
        if (event.tick == index) {
            state.acceptedCheckpointEvents.push_back(ToPublicEvent(event.event, state.tick, state.timeMs));
        }
    }
}

void PhysicsSandboxTicks::KeepCarCondition(bool keeps) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    impl_->keepsConditions = keeps;
}

void PhysicsSandboxTicks::KeepWheelShapes(bool keeps) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    impl_->keepsShapes = keeps;
}

std::size_t PhysicsSandboxTicks::QuietTicks(std::size_t first, std::size_t last) const noexcept {
    if (!impl_) {
        return 0u;
    }
    std::size_t end = std::min({last, Size(), impl_->recorder.overAt});
    for (const ReplayTickRecorder::Event &event : impl_->recorder.events) {
        if (event.tick >= first) {
            end = std::min(end, event.tick);
        }
    }
    return end > first ? end - first : 0u;
}

bool PhysicsSandboxTicks::ReadCar(std::size_t index, Vector3 &position,
                                  Vector3 &linearSpeed) const noexcept {
    if (index >= Size()) {
        return false;
    }
    const ReplayTickRecorder::Tick &tick = impl_->recorder.ticks[index];
    if (tick.race.raceCompleted || tick.race.raceGivenUp) {
        return false;
    }
    position = ToPublicVector(tick.frame.position);
    linearSpeed = ToPublicVector(tick.frame.linearSpeed);
    return true;
}

PhysicsSandboxResult<std::uint64_t> PhysicsSandbox::AdvanceTicks(
        std::uint32_t count, PhysicsSandboxTicks &ticks) noexcept {
    try {
        if (!impl_ || !impl_->loaded || count == 0u ||
            !impl_->controlPlan || impl_->cursor < impl_->prestartTicks ||
            impl_->cursor > impl_->controlPlan->Size() ||
            count > impl_->controlPlan->Size() - impl_->cursor) {
            return PhysicsSandboxResult<std::uint64_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "invalid sandbox tick advance"));
        }
        if (!ticks.impl_) {
            ticks.impl_ = std::make_unique<PhysicsSandboxTicks::Impl>();
        }
        PhysicsSandboxTicks::Impl &kept = *ticks.impl_;
        kept.recorder.keepsConditions = kept.keepsConditions;
        kept.recorder.keepsShapes = kept.keepsShapes;
        kept.recorder.Begin(count);
        kept.tick = impl_->cursor - impl_->prestartTicks;
        kept.tickDurationMs = impl_->options.tickDurationMs;
        kept.prestartDurationMs = impl_->options.prestartDurationMs;
        tmnf::simulation::DeterministicExecutionScope deterministicScope;
        if (!deterministicScope.Established()) {
            return PhysicsSandboxResult<std::uint64_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 "deterministic execution mode is unavailable"));
        }
        const ReplaySimulationRunResult result =
                impl_->AdvanceControlPlan(impl_->cursor, count, &kept.recorder);
        if (result != ReplaySimulationRunResult::Success ||
            !deterministicScope.Restore() || kept.recorder.size != count) {
            return PhysicsSandboxResult<std::uint64_t>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 "sandbox tick advance failed"));
        }
        impl_->cursor += count;
        return PhysicsSandboxResult<std::uint64_t>::Success(
                (kept.tick + count) * kept.tickDurationMs);
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<std::uint64_t>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed during sandbox advance"));
    } catch (...) {
        return PhysicsSandboxResult<std::uint64_t>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox advance failure"));
    }
}

PhysicsSandboxResult<PhysicsSandboxStateView> PhysicsSandbox::AdvanceTicks(
        std::uint32_t count) noexcept {
    PhysicsSandboxResult<PhysicsSandboxStateView> result =
            PhysicsSandboxResult<PhysicsSandboxStateView>::SuccessInPlace();
    PhysicsSandboxResult<std::uint64_t> advanced =
            AdvanceTicks(count, result.Value());
    if (!advanced) {
        result = PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                std::move(advanced).Error());
    }
    return result;
}

void PhysicsSandbox::SetRecordContactChecks(bool record) noexcept {
    if (!impl_) return;
    impl_->options.recordContactChecks = record;
    if (impl_->session) impl_->session->SetRecordContactChecks(record);
}

void PhysicsSandbox::SetLatestFinishTimeNs(
        std::optional<std::uint64_t> latestNs) noexcept {
    if (!impl_ || !impl_->session) return;
    // (the session's time starts with the ticks before the race)
    const std::uint64_t prestartNs =
            std::uint64_t{impl_->options.prestartDurationMs} * 1000000u;
    if (latestNs.has_value()) {
        *latestNs = *latestNs > std::numeric_limits<std::uint64_t>::max() - prestartNs
                ? std::numeric_limits<std::uint64_t>::max()
                : *latestNs + prestartNs;
    }
    impl_->session->SetLatestFinishTime(latestNs);
}

PhysicsSandboxResult<PhysicsSandboxStateView>
PhysicsSandbox::SetSimulationHorizonMs(
        std::uint32_t simulationHorizonMs) noexcept {
    try {
        constexpr std::uint32_t maximumHorizonMs =
                static_cast<std::uint32_t>(
                        std::numeric_limits<std::int32_t>::max());
        const std::uint32_t maximumCanonicalHorizonMs =
                impl_ && impl_->options.prestartDurationMs <= maximumHorizonMs
                ? maximumHorizonMs - impl_->options.prestartDurationMs
                : 0u;
        if (!impl_ || !impl_->loaded ||
            impl_->options.timelineMode !=
                    PhysicsSandboxTimelineMode::Canonical ||
            simulationHorizonMs < impl_->options.tickDurationMs ||
            simulationHorizonMs > maximumCanonicalHorizonMs ||
            simulationHorizonMs % impl_->options.tickDurationMs != 0u ||
            impl_->cursor > impl_->prestartTicks +
                    simulationHorizonMs / impl_->options.tickDurationMs) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "invalid canonical simulation horizon"));
        }
        PhysicsSandboxResult<ReplayControlPlan> rebuilt =
                impl_->BuildControlPlan(
                        impl_->inputs->Materialize(),
                        simulationHorizonMs);
        if (!rebuilt) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    std::move(rebuilt).Error());
        }
        impl_->simulationHorizonMs = simulationHorizonMs;
        impl_->options.simulationHorizonMs = simulationHorizonMs;
        impl_->inputMetadata.durationMs = simulationHorizonMs;
        impl_->controlPlan = SandboxControlPlanStorage::Full(
                std::move(rebuilt).Value());
        return impl_->ReadView();
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "could not resize canonical simulation horizon"));
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected canonical horizon resize failure"));
    }
}

PhysicsSandboxResult<PhysicsSandboxState> PhysicsSandbox::CaptureState()
        const noexcept {
    try {
        if (!impl_ || !impl_->loaded) {
            return PhysicsSandboxResult<PhysicsSandboxState>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "sandbox has no state to capture"));
        }
        PhysicsSandboxResult<PhysicsSandboxStateView> view = impl_->ReadView();
        if (!view) {
            return PhysicsSandboxResult<PhysicsSandboxState>::Failure(
                    std::move(view).Error());
        }
        auto state = std::make_shared<PhysicsSandboxState::Impl>();
        state->runtimeClone = impl_->session->CaptureRuntimeClone();
        if (!state->runtimeClone) {
            return PhysicsSandboxResult<PhysicsSandboxState>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "sandbox runtime is not at a capture boundary"));
        }
        state->view = view.Value();
        state->inputs = impl_->inputs;
        state->controlPlan = impl_->controlPlan;
        state->scenarioFingerprint = impl_->scenarioFingerprint;
        state->validationSeed = impl_->inputMetadata.validationSeed;
        state->backend = impl_->options.backend;
        state->tickDurationMs = impl_->options.tickDurationMs;
        state->prestartDurationMs = impl_->options.prestartDurationMs;
        state->simulationHorizonMs = impl_->simulationHorizonMs;
        state->timelineMode = impl_->options.timelineMode;
        state->cursor = impl_->cursor;
        state->runtimeCloneSchema = SandboxRuntimeCloneSchema;
        return PhysicsSandboxResult<PhysicsSandboxState>::Success(
                PhysicsSandboxState(std::move(state)));
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<PhysicsSandboxState>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed while capturing state"));
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandboxState>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox state capture failure"));
    }
}

PhysicsSandboxResult<PhysicsSandboxStateView> PhysicsSandbox::RestoreState(
        const PhysicsSandboxState &state) noexcept {
    try {
        const char *mismatch = nullptr;
        if (!impl_ || !impl_->loaded) mismatch = "destination is not loaded";
        else if (!state.impl_) mismatch = "source state is empty";
        else if (state.impl_->runtimeCloneSchema != SandboxRuntimeCloneSchema) mismatch = "runtime clone schema";
        else if (state.impl_->scenarioFingerprint != impl_->scenarioFingerprint) mismatch = "scenario fingerprint";
        else if (state.impl_->validationSeed != impl_->inputMetadata.validationSeed) mismatch = "validation seed";
        else if (state.impl_->backend != impl_->options.backend) mismatch = "backend";
        else if (state.impl_->tickDurationMs != impl_->options.tickDurationMs) mismatch = "tick duration";
        else if (state.impl_->prestartDurationMs != impl_->options.prestartDurationMs) mismatch = "prestart duration";
        else if (state.impl_->simulationHorizonMs != impl_->simulationHorizonMs &&
                 impl_->options.timelineMode != PhysicsSandboxTimelineMode::Canonical) mismatch = "simulation horizon";
        else if (state.impl_->timelineMode != impl_->options.timelineMode) mismatch = "timeline mode";
        if (mismatch) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::IncompatibleState,
                                 (std::string("sandbox state is incompatible: ") + mismatch).c_str()));
        }
        if (!state.impl_->runtimeClone) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::IncompatibleState,
                                 "sandbox state has no runtime clone"));
        }
        if (!state.impl_->inputs ||
            state.impl_->cursor < impl_->prestartTicks) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::IncompatibleState,
                                 "sandbox state cursor is incompatible"));
        }
        std::shared_ptr<const SandboxControlPlanStorage> restoredControlPlan =
                state.impl_->simulationHorizonMs ==
                                impl_->simulationHorizonMs
                ? state.impl_->controlPlan
                : nullptr;
        if (!restoredControlPlan) {
            PhysicsSandboxResult<ReplayControlPlan> rebuilt =
                    impl_->BuildControlPlan(
                            state.impl_->inputs->Materialize());
            if (!rebuilt) {
                return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                        std::move(rebuilt).Error());
            }
            restoredControlPlan = SandboxControlPlanStorage::Full(
                    std::move(rebuilt).Value());
        }
        if (state.impl_->cursor > restoredControlPlan->Size()) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::IncompatibleState,
                                 "sandbox state cursor is incompatible"));
        }
        const ReplaySimulationInstanceClone &runtimeClone =
                *state.impl_->runtimeClone;
        if (!impl_->session->PrepareRuntimeCloneRestore(runtimeClone)) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                                 "sandbox runtime clone could not be prepared"));
        }

        impl_->session->RestoreRuntimeClone(runtimeClone);
        impl_->inputs = state.impl_->inputs;
        impl_->controlPlan = std::move(restoredControlPlan);
        impl_->cursor = state.impl_->cursor;
        return impl_->ReadView();
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed while restoring state"));
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox state restore failure"));
    }
}

PhysicsSandboxResult<PhysicsSandboxStateView> PhysicsSandbox::ReadState()
        const noexcept {
    try {
        if (!impl_) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "sandbox is moved-from"));
        }
        return impl_->ReadView();
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox state read failure"));
    }
}

std::optional<float> PhysicsSandbox::IntersectStaticSegment(
        const Vector3 &start, const Vector3 &end) const noexcept {
    if (!impl_ || !impl_->loaded || !impl_->session) return std::nullopt;
    try {
        return impl_->session->IntersectStaticSegment(
                {start.x, start.y, start.z},
                {end.x - start.x, end.y - start.y, end.z - start.z});
    } catch (...) {
        return std::nullopt;
    }
}

bool operator==(const PhysicsSandboxRaceRules &a,
                const PhysicsSandboxRaceRules &b) noexcept {
    return a.mapEnvironment == b.mapEnvironment &&
           a.decorationEnvironment == b.decorationEnvironment &&
           a.vehicleModel == b.vehicleModel && a.playMode == b.playMode &&
           a.lapRace == b.lapRace && a.requiredLaps == b.requiredLaps &&
           a.stuntsTimeLimitMs == b.stuntsTimeLimitMs &&
           a.mapWorld == b.mapWorld &&
           a.carChanges == b.carChanges && a.notSimulated == b.notSimulated &&
           a.missingBlocks == b.missingBlocks &&
           a.usesPlayerMapFile == b.usesPlayerMapFile &&
           a.mapFingerprint == b.mapFingerprint;
}

PhysicsSandboxResult<PhysicsSandboxSceneView> PhysicsSandbox::ReadScene()
        const noexcept {
    try {
        if (!impl_ || !impl_->loaded) {
            return PhysicsSandboxResult<PhysicsSandboxSceneView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "sandbox has no loaded scene"));
        }
        return PhysicsSandboxResult<PhysicsSandboxSceneView>::Success(
                *impl_->scene);
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<PhysicsSandboxSceneView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "could not copy sandbox scene"));
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandboxSceneView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox scene read failure"));
    }
}

PhysicsSandboxResult<PhysicsSandboxRenderSceneHandle>
PhysicsSandbox::ReadRenderScene() const noexcept {
    try {
        if (!impl_ || !impl_->loaded || !impl_->renderScene) {
            return PhysicsSandboxResult<
                    PhysicsSandboxRenderSceneHandle>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "sandbox has no loaded render scene"));
        }
        return PhysicsSandboxResult<
                PhysicsSandboxRenderSceneHandle>::Success(
                impl_->renderScene);
    } catch (...) {
        return PhysicsSandboxResult<
                PhysicsSandboxRenderSceneHandle>::Failure(
                SandboxError(
                        PhysicsSandboxErrorCode::UnexpectedFailure,
                        "unexpected sandbox render scene read failure"));
    }
}

std::uint32_t BlockMotionClock(const PhysicsSandboxSceneView &scene,
                               std::int32_t raceTimeMs) noexcept {
    return scene.blockClockWaitsForStart
            ? static_cast<std::uint32_t>(std::max(raceTimeMs + 10, 0))
            : scene.recordedFrames.clockAtStartMs.value_or(0u) +
                    static_cast<std::uint32_t>(raceTimeMs);
}

PhysicsSandboxTransform BlockMotionTransform(
        const PhysicsSandboxBlockMotion &motion,
        std::uint32_t clockMs) noexcept {
    std::vector<tmunlimiter_motion::Key> keys;
    try {
        keys.reserve(motion.keys.size());
        for (const PhysicsSandboxBlockMotion::Key &key : motion.keys) {
            keys.push_back({key.timeMs, ToEngineVector(key.position),
                            ToEngineVector(key.angles)});
        }
    } catch (...) {
        return {};
    }
    const auto engine = [](const PhysicsSandboxTransform &transform) {
        return GmIso4{{ToEngineVector(transform.basisX),
                       ToEngineVector(transform.basisY),
                       ToEngineVector(transform.basisZ)},
                      ToEngineVector(transform.translation)};
    };
    return ToPublicTransform(tmunlimiter_motion::FromRest(
            engine(motion.restTransform),
            TMUnlimiterMovedLocation(
                    {keys.data(), static_cast<std::uint32_t>(keys.size()),
                     motion.wave},
                    engine(motion.blockTransform), clockMs)));
}

PhysicsSandboxResult<PhysicsSandbox> CreatePhysicsSandbox(
        AssetSource source,
        const PhysicsSandboxOptions &options) noexcept {
    try {
        AssetProviders providers =
                detail::PhysicsSandboxAssetSourceAccess::Take(source);
        const bool canonical = options.timelineMode ==
                PhysicsSandboxTimelineMode::Canonical;
        const std::uint32_t signedTimeLimit =
                static_cast<std::uint32_t>(
                        std::numeric_limits<std::int32_t>::max());
        const std::uint32_t maximumHorizon =
                options.prestartDurationMs <= signedTimeLimit
                ? signedTimeLimit - options.prestartDurationMs
                : 0u;
        if (!providers.files || options.tickDurationMs == 0u ||
            options.prestartDurationMs == 0u ||
            options.prestartDurationMs % options.tickDurationMs != 0u ||
            options.prestartDurationMs > signedTimeLimit ||
            (canonical &&
             (!options.simulationHorizonMs.has_value() ||
              *options.simulationHorizonMs < options.tickDurationMs ||
              *options.simulationHorizonMs % options.tickDurationMs != 0u ||
              *options.simulationHorizonMs > maximumHorizon)) ||
            (!canonical && options.simulationHorizonMs.has_value()) ||
            (!canonical && options.validationSeed.has_value()) ||
            !simulation::IsSimulationBackendSupported(options.backend)) {
            return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "invalid sandbox creation request"));
        }
        if (options.backend == SimulationBackend::Twin) {
            // design.md §8.2: the twin sandbox (AdvanceTicks etc. on a
            // TwinState) is not built yet. Load on optimized_cpu and use
            // <forevervalidator/experimental/twin.h>.
            return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "the twin backend has no physics sandbox "
                                 "yet; load the sandbox on optimized_cpu "
                                 "and use experimental/twin.h"));
        }
        return PhysicsSandboxResult<PhysicsSandbox>::Success(PhysicsSandbox(
                std::make_unique<PhysicsSandbox::Impl>(
                        std::move(providers), options)));
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed while creating sandbox"));
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox creation failure"));
    }
}

PhysicsSandboxResult<PhysicsSandbox> ClonePhysicsSandbox(
        const PhysicsSandbox &source) noexcept {
    if (source.impl_ && source.impl_->loaded &&
        source.impl_->options.backend != SimulationBackend::OptimizedCpu) {
        return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                             "only optimized CPU sandboxes can be cloned"));
    }
    return ClonePhysicsSandbox(source, SimulationBackend::OptimizedCpu);
}

PhysicsSandboxResult<PhysicsSandbox> ClonePhysicsSandbox(
        const PhysicsSandbox &source, SimulationBackend backend) noexcept {
    try {
        if (!source.impl_ || !source.impl_->loaded ||
            !source.impl_->session) {
            return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "source sandbox is not loaded"));
        }
        // (Vulkan and Twin simulate other parts of a map's race)
        if (source.impl_->options.backend == SimulationBackend::Vulkan ||
            backend == SimulationBackend::Vulkan ||
            backend == SimulationBackend::Twin ||
            !simulation::IsSimulationBackendSupported(backend)) {
            return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "the sandbox cannot be copied to this "
                                 "backend"));
        }
        if ((backend == SimulationBackend::Cuda ||
             backend == SimulationBackend::Hip) &&
            !IsCudaSupportedRoute(source.impl_->route)) {
            return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 "CUDA simulation scope is unsupported",
                                 CudaScopeError(source.impl_->route,
                                                source.impl_->identity,
                                                backend)));
        }
        std::unique_ptr<ReplaySimulationSession> session =
                source.impl_->session->ClonePrepared(backend);
        if (!session) {
            return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                                 "prepared sandbox scene could not be cloned"));
        }
        session->SetRecordContactChecks(source.impl_->options.recordContactChecks);

        auto impl = std::make_unique<PhysicsSandbox::Impl>(
                AssetProviders{
                        source.impl_->validationState.provider,
                        source.impl_->validationState.customBlockProvider,
                        source.impl_->validationState.mapFileProvider,
                        source.impl_->validationState.blockTextureCheck},
                source.impl_->options);
        impl->options.backend = backend;
        impl->requestedPrestartDurationMs =
                source.impl_->requestedPrestartDurationMs;
        impl->session = std::move(session);
        impl->definition = source.impl_->definition;
        impl->controlPlan = source.impl_->controlPlan;
        impl->inputMetadata = source.impl_->inputMetadata;
        impl->definedActions = source.impl_->definedActions;
        impl->provenance = source.impl_->provenance;
        impl->inputs = source.impl_->inputs;
        impl->countdownInputs = source.impl_->countdownInputs;
        impl->simulationHorizonMs = source.impl_->simulationHorizonMs;
        impl->challengeMetadata = source.impl_->challengeMetadata;
        impl->route = source.impl_->route;
        impl->identity = source.impl_->identity;
        impl->scenarioFingerprint = source.impl_->scenarioFingerprint;
        impl->scene = source.impl_->scene;
        impl->renderScene = source.impl_->renderScene;
        impl->cursor = 0u;
        impl->prestartTicks = source.impl_->prestartTicks;
        impl->loaded = true;

        PhysicsSandbox clone(std::move(impl));
        PhysicsSandboxResult<PhysicsSandboxStateView> started =
                clone.impl_->Restart(0u);
        if (!started) {
            return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                    std::move(started).Error());
        }
        if (backend != SimulationBackend::OptimizedCpu ||
            source.impl_->options.backend != backend) {
            return PhysicsSandboxResult<PhysicsSandbox>::Success(
                    std::move(clone));
        }
        PhysicsSandboxResult<PhysicsSandboxState> state =
                source.CaptureState();
        if (!state) {
            return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                    std::move(state).Error());
        }
        PhysicsSandboxResult<PhysicsSandboxStateView> restored =
                clone.RestoreState(state.Value());
        if (!restored) {
            return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                    std::move(restored).Error());
        }
        return PhysicsSandboxResult<PhysicsSandbox>::Success(
                std::move(clone));
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed while cloning sandbox"));
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandbox>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox clone failure"));
    }
}

PhysicsSandboxCudaSearchSession::PhysicsSandboxCudaSearchSession(
        std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
PhysicsSandboxCudaSearchSession::~PhysicsSandboxCudaSearchSession() =
        default;
PhysicsSandboxCudaSearchSession::PhysicsSandboxCudaSearchSession(
        PhysicsSandboxCudaSearchSession &&) noexcept = default;
PhysicsSandboxCudaSearchSession &
PhysicsSandboxCudaSearchSession::operator=(
        PhysicsSandboxCudaSearchSession &&) noexcept = default;

PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch>
PhysicsSandboxCudaSearchSession::Impl::Convert(
        simulation::CudaSearchBatchExecution execution) {
    if (execution.status != simulation::CudaSearchStatus::Success &&
        execution.status != simulation::CudaSearchStatus::Cancelled) {
        const PhysicsSandboxErrorCode code =
                execution.status ==
                                simulation::CudaSearchStatus::CapacityExceeded
                        ? PhysicsSandboxErrorCode::AllocationFailed
                        : execution.status ==
                                          simulation::CudaSearchStatus::
                                                  InvalidArgument ||
                                  execution.status ==
                                          simulation::CudaSearchStatus::
                                                  UnsupportedConfiguration
                        ? PhysicsSandboxErrorCode::InvalidRequest
                        : PhysicsSandboxErrorCode::SimulationFailed;
        std::string diagnostic = "GPU search batch failed";
        if (!execution.diagnostic.empty()) {
            diagnostic += ": " + execution.diagnostic;
        }
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchBatch>::Failure(
                SearchError(code, diagnostic));
    }

    PhysicsSandboxCudaSearchBatch result;
    result.firstCandidateId = execution.firstCandidateId;
    result.evaluationCurrentTimeSeconds =
            execution.evaluationCurrentTimeSeconds;
    result.candidateCount = execution.candidateCount;
    result.admittedCandidateCount = execution.admittedCandidateCount != 0u
            ? execution.admittedCandidateCount : execution.candidateCount;
    result.evaluatedCandidateCount =
            execution.evaluatedCandidateCount;
    result.evaluatorCalls = execution.evaluatorCalls;
    result.totalMutationCount = execution.totalMutationCount;
    result.mutationImprovementCount =
            execution.mutationImprovementCount;
    result.cancelled =
            execution.status == simulation::CudaSearchStatus::Cancelled;
    result.bestChanged = execution.bestChanged;
    result.bestValid = execution.best.valid;
    result.bestScoringReadings.reserve(execution.best.scoringReadings.size());
    for (const auto &reading : execution.best.scoringReadings) {
        result.bestScoringReadings.push_back({
                static_cast<PhysicsSandboxCudaConditionValue>(reading.source),
                reading.x, reading.y, reading.z, reading.vector});
    }
    result.metrics.residentDeviceBytes =
            execution.residentDeviceBytes;
    result.metrics.reservationBytesPerCandidate = execution.reservationBytesPerCandidate;
    result.metrics.bytesPerCandidate = execution.bytesPerCandidate;
    result.metrics.bytesPerLane = execution.bytesPerLane;
    result.metrics.releasableBytes = execution.releasableBytes;
    result.metrics.sessionBytes = execution.sessionBytes;
    result.metrics.lanes = execution.lanes;
    result.metrics.mostLanes = execution.mostLanes;
    result.metrics.mutationDeviceBytes =
            execution.mutationDeviceBytes;
    result.metrics.candidateInputDeviceBytes =
            execution.candidateInputDeviceBytes;
    result.metrics.mutationScratchDeviceBytes =
            execution.mutationScratchDeviceBytes;
    result.metrics.winnerSelectionDeviceBytes =
            execution.winnerSelectionDeviceBytes;
    result.metrics.hostToDeviceBytes = execution.hostToDeviceBytes;
    result.metrics.deviceToHostBytes = execution.deviceToHostBytes;
    result.metrics.kernelMilliseconds = execution.kernelMilliseconds;
    result.metrics.scoreInitializationKernelMilliseconds =
            execution.scoreInitializationKernelMilliseconds;
    result.metrics.mutationKernelMilliseconds =
            execution.mutationKernelMilliseconds;
    result.metrics.simulationKernelMilliseconds =
            execution.simulationKernelMilliseconds;
    result.metrics.finishRefinementKernelMilliseconds =
            execution.finishRefinementKernelMilliseconds;
    result.metrics.winnerKernelMilliseconds =
            execution.winnerKernelMilliseconds;
    result.metrics.winnerReductionKernelMilliseconds =
            execution.winnerReductionKernelMilliseconds;
    result.metrics.winnerStateCaptureKernelMilliseconds =
            execution.winnerStateCaptureKernelMilliseconds;
    result.metrics.finalizationKernelMilliseconds =
            execution.finalizationKernelMilliseconds;
    result.metrics.simulationLaunches = execution.simulationLaunches;
    result.metrics.longestLaunchMilliseconds =
            execution.longestLaunchMilliseconds > 0.0
            ? execution.longestLaunchMilliseconds
            : execution.kernelMilliseconds;
    result.metrics.aroundWallsReruns = execution.aroundWallsReruns;
    result.metrics.simulationThreadsPerBlock =
            execution.simulationThreadsPerBlock;
    result.metrics.simulationRegistersPerThread =
            execution.simulationRegistersPerThread;
    result.metrics.simulationLocalBytesPerThread =
            execution.simulationLocalBytesPerThread;
    result.metrics.simulationActiveBlocksPerMultiprocessor =
            execution.simulationActiveBlocksPerMultiprocessor;
    result.metrics.simulationTheoreticalOccupancy =
            execution.simulationTheoreticalOccupancy;
    if (twinExecutor) {
        const simulation::TwinSearchHostMetrics &host =
                twinExecutor->LastMetrics();
        result.metrics.hostGenerationMilliseconds =
                host.generationMilliseconds;
        result.metrics.hostPhysicsMilliseconds = host.physicsMilliseconds;
        result.metrics.hostEvaluationMilliseconds =
                host.evaluationMilliseconds;
        result.metrics.hostSelectionMilliseconds =
                host.selectionMilliseconds;
        result.metrics.hostVerificationMilliseconds =
                host.verificationMilliseconds;
        result.metrics.hostThreads = host.threads;
        result.metrics.hostSimulatedTicks = host.simulatedTicks;
        result.metrics.hostSharedPrefixTicks = host.sharedPrefixTicks;
        result.metrics.winnerVerified = host.winnerVerified;
        result.metrics.winnerVerificationMatched =
                host.winnerVerificationMatched;
        result.metrics.winnerVerifiedScore = host.winnerVerifiedScore;
    }
    if (!execution.best.valid) {
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchBatch>::Success(
                std::move(result));
    }

    const simulation::CudaSearchBest &best = execution.best;
    result.bestIsMutation = best.mutation;
    if (best.mutation) {
        result.bestCandidateId = best.candidateId;
    }
    result.bestMutationCount = best.mutationCount;
    result.bestEvaluationTick = best.evaluationTick;
    result.bestScore = best.score;
    result.bestTimeMs = best.timeMs;
    result.bestDetail0 = best.detail0;
    result.bestDetail1 = best.detail1;
    result.bestObjectiveScores.assign(
            best.objectiveScores,
            best.objectiveScores + simulation::scripted_lines::InSample(best.scriptedObjectiveCount));
    result.bestMetricValues.assign(
            best.metricValues,
            best.metricValues + simulation::scripted_lines::InSample(best.scriptedObjectiveCount));
    for (std::size_t row = 0u; row + simulation::scripted_lines::RowWords <= best.moreRows.size();
         row += simulation::scripted_lines::RowWords) {
        result.bestObjectiveScores.push_back(simulation::scripted_lines::Number(best.moreRows.data() + row));
        result.bestMetricValues.push_back(simulation::scripted_lines::Number(best.moreRows.data() + row + 1u));
    }
    result.bestInputs.reserve(best.inputs.size());
    for (const simulation::CudaSearchInputEvent &input : best.inputs) {
        result.bestInputs.push_back(PublicInput(input));
    }
    result.bestInputs.insert(
            result.bestInputs.end(), lateInputs.begin(), lateInputs.end());

    if (!best.stateCaptured) {
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchBatch>::Success(std::move(result));
    }
    const simulation::CudaCandidateState &captured = *best.state;

    ReplaySimulationInstanceClone clone;
    if (simulation::DecodeCudaCandidateState(
                captured, &clone) !=
        simulation::CudaStateConversionResult::Success ||
        captured.controlCursor < prestartTicks ||
        captured.controlCursor >
                std::numeric_limits<std::size_t>::max()) {
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchBatch>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::SimulationFailed,
                        "CUDA winning state conversion failed"));
    }
    clone.runtime.vehicle.scripts = {best.scripts.memory,
                                     best.scripts.respawnCount,
                                     best.scripts.stopped};

    PhysicsSandboxStateView view;
    view.tick = captured.controlCursor - prestartTicks;
    view.timeMs = view.tick * tickDurationMs;
    view.durationMs = durationMs;
    view.mapEnvironment = mapEnvironment;
    view.vehicleModel = vehicleModel;
    view.playMode = playMode;
    const CHmsDyna::CHmsStateDyna &frame = captured.body.current;
    view.car.rotationX = frame.rotationQuat.x;
    view.car.rotationY = frame.rotationQuat.y;
    view.car.rotationZ = frame.rotationQuat.z;
    view.car.rotationW = frame.rotationQuat.w;
    view.car.position = ToPublicVector(frame.position);
    view.car.linearSpeed = ToPublicVector(frame.linearSpeed);
    view.car.angularSpeed = ToPublicVector(frame.angularSpeed);
    view.body = {ToPublicVector(frame.rotation.basisX), ToPublicVector(frame.rotation.basisY),
                 ToPublicVector(frame.rotation.basisZ), ToPublicVector(frame.position)};
    view.car.force = ToPublicVector(frame.force);
    view.car.torque = ToPublicVector(frame.torque);
    view.accelerate = captured.vehicle.controls.lowSpeedGateA;
    view.brake = captured.vehicle.controls.lowSpeedGateB;
    view.steering = captured.vehicle.controls.steeringControl;
    const ReplayRaceProgress &race = captured.race.progress;
    view.checkpointsCollected = race.checkpointCount;
    view.checkpointsTotal = race.requiredCheckpointCount;
    view.currentLapCheckpoints = race.currentLapCheckpointCount;
    view.completedLaps = race.completedLapCount;
    view.totalLaps = race.requiredLapCount;
    view.raceCompleted = race.raceCompleted;
    view.raceGivenUp = race.raceGivenUp;
    if (race.raceCompleted) {
        if (captured.finishTime.present) {
            const std::uint64_t prestartNs =
                    static_cast<std::uint64_t>(
                            prestartDurationMs) *
                    1000000u;
            view.finishTime = captured.finishTime.value;
            view.finishTime->lowerBoundNs =
                    view.finishTime->lowerBoundNs >= prestartNs
                    ? view.finishTime->lowerBoundNs - prestartNs
                    : 0u;
            view.finishTime->upperBoundNs =
                    view.finishTime->upperBoundNs >= prestartNs
                    ? view.finishTime->upperBoundNs - prestartNs
                    : 0u;
            view.finishTime->estimatedNs =
                    view.finishTime->estimatedNs >= prestartNs
                    ? view.finishTime->estimatedNs - prestartNs
                    : 0u;
            view.finishTimeMs = static_cast<std::uint32_t>(
                    view.finishTime->estimatedNs / 1000000u);
        } else {
            view.finishTimeMs =
                    race.lastPrepareTimeMs >= prestartDurationMs
                    ? race.lastPrepareTimeMs - prestartDurationMs
                    : 0u;
        }
    }
    view.respawnCount = captured.incrementalRespawnCount;
    if (captured.stuntsEnabled) {
        view.stuntsScore = captured.stunts.stuntsScore;
    }
    result.bestState = view;

    auto state = std::make_shared<PhysicsSandboxState::Impl>();
    state->view = view;
    state->runtimeClone =
            std::make_shared<ReplaySimulationInstanceClone>(
                    std::move(clone));
    state->inputs = SandboxInputStorage::Full(result.bestInputs);
    state->controlPlan.reset();
    state->scenarioFingerprint = scenarioFingerprint;
    state->validationSeed = validationSeed;
    state->backend = backend;
    state->tickDurationMs = tickDurationMs;
    state->prestartDurationMs = prestartDurationMs;
    state->simulationHorizonMs = static_cast<std::uint32_t>(durationMs);
    state->timelineMode = timelineMode;
    state->cursor =
            static_cast<std::size_t>(captured.controlCursor);
    state->runtimeCloneSchema = SandboxRuntimeCloneSchema;
    PhysicsSandboxState snapshot(std::move(state));
    result.bestSnapshot = std::move(snapshot);
    return PhysicsSandboxResult<
            PhysicsSandboxCudaSearchBatch>::Success(std::move(result));
}

PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch>
PhysicsSandboxCudaSearchSession::EvaluateBaseline() noexcept {
    return EvaluateBaseline(std::function<bool()>{});
}

PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch>
PhysicsSandboxCudaSearchSession::EvaluateBaseline(
        const std::function<bool()> &cancellationRequested) noexcept {
    try {
        if (!impl_ || !impl_->HasExecutor()) {
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchBatch>::Failure(
                    SearchError(
                            PhysicsSandboxErrorCode::InvalidSandbox,
                            "CUDA search session is invalid"));
        }
        return impl_->Convert(
                impl_->EvaluateBaseline(cancellationRequested));
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchBatch>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::AllocationFailed,
                        "CUDA baseline result allocation failed"));
    } catch (...) {
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchBatch>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::UnexpectedFailure,
                        "unexpected CUDA baseline evaluation failure"));
    }
}

PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch>
PhysicsSandboxCudaSearchSession::RunBatch(
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        bool cancellationRequested) noexcept {
    const std::function<bool()> probe = cancellationRequested
            ? std::function<bool()>([] { return true; })
            : std::function<bool()>{};
    return RunBatch(firstCandidateId, candidateCount, probe);
}

PhysicsSandboxResult<PhysicsSandboxCudaSearchBatch>
PhysicsSandboxCudaSearchSession::RunBatch(
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        const std::function<bool()> &cancellationRequested) noexcept {
    try {
        if (!impl_ || !impl_->HasExecutor()) {
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchBatch>::Failure(
                    SearchError(
                            PhysicsSandboxErrorCode::InvalidSandbox,
                            "CUDA search session is invalid"));
        }
        return impl_->Convert(impl_->RunBatch(
                firstCandidateId,
                candidateCount,
                cancellationRequested));
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchBatch>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::AllocationFailed,
                        "CUDA batch result allocation failed"));
    } catch (...) {
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchBatch>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::UnexpectedFailure,
                        "unexpected CUDA search batch failure"));
    }
}

PhysicsSandboxResult<std::uint32_t>
PhysicsSandboxCudaSearchSession::ReserveBatchCapacity(
        std::uint32_t candidateCount) noexcept {
    try {
        if (!impl_ || !impl_->HasExecutor() || candidateCount == 0u) {
            return PhysicsSandboxResult<std::uint32_t>::Failure(
                    SearchError(
                            PhysicsSandboxErrorCode::InvalidRequest,
                            "invalid CUDA calibration batch capacity"));
        }
        std::string diagnostic;
        if (!impl_->ReserveBatchCapacity(
                    candidateCount, &diagnostic)) {
            return PhysicsSandboxResult<std::uint32_t>::Failure(
                    SearchError(
                            PhysicsSandboxErrorCode::AllocationFailed,
                            diagnostic.empty()
                                    ? "CUDA calibration capacity allocation failed"
                                    : diagnostic));
        }
        return PhysicsSandboxResult<std::uint32_t>::Success(
                impl_->BatchCapacity());
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<std::uint32_t>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::AllocationFailed,
                        "CUDA calibration capacity allocation failed"));
    } catch (...) {
        return PhysicsSandboxResult<std::uint32_t>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::UnexpectedFailure,
                        "unexpected CUDA calibration capacity failure"));
    }
}

PhysicsSandboxResult<bool>
PhysicsSandboxCudaSearchSession::UpdateChangedSegmentCount(
        std::uint32_t changedSegmentCount) noexcept {
    if (!impl_ || !impl_->HasExecutor() ||
        !impl_->UpdateChangedSegmentCount(changedSegmentCount)) {
        return PhysicsSandboxResult<bool>::Failure(SearchError(
                PhysicsSandboxErrorCode::InvalidRequest,
                "GPU mutation segment count is unavailable or invalid"));
    }
    return PhysicsSandboxResult<bool>::Success(true);
}

std::string PhysicsSandboxCudaSearchSession::SetupTimes() const {
    return impl_ && impl_->twinExecutor ? impl_->twinExecutor->SetupTimes()
                                        : std::string();
}

PhysicsSandboxResult<bool>
PhysicsSandboxCudaSearchSession::UpdateConditionConstants(
        const std::vector<PhysicsSandboxCudaConditionConstantUpdate> &updates) noexcept {
    if (!impl_ || !impl_->HasExecutor()) {
        return PhysicsSandboxResult<bool>::Failure(SearchError(
                PhysicsSandboxErrorCode::InvalidSandbox, "CUDA search session is invalid"));
    }
    try {
        std::vector<simulation::SearchConditionConstantUpdate> native;
        native.reserve(updates.size());
        for (const auto &update : updates)
            native.push_back({update.instruction, update.x, update.y, update.z});
        if (impl_->UpdateConditionConstants(native)) return PhysicsSandboxResult<bool>::Success(true);
        return PhysicsSandboxResult<bool>::Failure(SearchError(
                PhysicsSandboxErrorCode::InvalidRequest, "GPU condition constant update rejected"));
    } catch (...) {
        return PhysicsSandboxResult<bool>::Failure(SearchError(
                PhysicsSandboxErrorCode::SimulationFailed, "GPU condition constant update failed"));
    }
}

PhysicsSandboxResult<bool>
PhysicsSandboxCudaSearchSession::UpdateConditionTimes(
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds) noexcept {
    if (!impl_ || !impl_->HasExecutor()) {
        return PhysicsSandboxResult<bool>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::InvalidSandbox,
                        "CUDA search session is invalid"));
    }
    if (!impl_->UpdateConditionTimes(
                lastImprovementTimeSeconds,
                lastRestartTimeSeconds)) {
        return PhysicsSandboxResult<bool>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::InvalidRequest,
                        "CUDA condition times are unavailable or invalid"));
    }
    return PhysicsSandboxResult<bool>::Success(true);
}

PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>
CreatePhysicsSandboxCudaSearchSession(
        PhysicsSandbox &sandbox,
        const PhysicsSandboxCudaSearchConfiguration &configuration) noexcept {
    return PromotePhysicsSandboxCudaSearchSession(
            sandbox, PhysicsSandboxCudaSearchSession(nullptr), configuration);
}

PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>
PromotePhysicsSandboxCudaSearchSession(
        PhysicsSandbox &sandbox,
        PhysicsSandboxCudaSearchSession &&previous,
        const PhysicsSandboxCudaSearchConfiguration &configuration) noexcept {
    try {
        const bool useTwin = configuration.twin.has_value();
        PhysicsSandboxCudaSearchSession previousSession(std::move(previous));
        // a twin session carries over; of an exact one on CUDA or HIP its device memory does
        // (closed as the new one is made); any other is closed before one is made
        const bool keepPrevious = useTwin && previousSession.impl_ && previousSession.impl_->twinExecutor;
        const bool sameBackend = !useTwin && previousSession.impl_ && sandbox.impl_ &&
                previousSession.impl_->backend == sandbox.impl_->options.backend;
        if (!keepPrevious && !sameBackend) previousSession.impl_.reset();
        if (!sandbox.impl_ || !sandbox.impl_->loaded ||
            !sandbox.impl_->session ||
            (!useTwin &&
             sandbox.impl_->options.backend != SimulationBackend::Cuda &&
             sandbox.impl_->options.backend != SimulationBackend::Hip &&
             sandbox.impl_->options.backend != SimulationBackend::Vulkan) ||
            (useTwin &&
             sandbox.impl_->options.backend != SimulationBackend::OptimizedCpu) ||
            configuration.maximumBatchSize == 0u ||
            !(configuration.launchMilliseconds >= 0.0) ||
            !std::isfinite(configuration.launchMilliseconds) ||
            configuration.modifiers.empty()) {
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(
                            PhysicsSandboxErrorCode::InvalidRequest,
                            "invalid CUDA search session request"));
        }
        const PhysicsSandbox::Impl &source = *sandbox.impl_;
        const bool useVulkan = !useTwin &&
                source.options.backend == SimulationBackend::Vulkan;
        const bool useHip = !useTwin &&
                source.options.backend == SimulationBackend::Hip;
        if (useVulkan) {
            const auto wantsPoints = [](const auto &instructions) {
                return std::any_of(instructions.begin(), instructions.end(), [](const auto &instruction) {
                    return instruction.opcode == PhysicsSandboxCudaConditionOpcode::StuntPoints;
                });
            };
            bool usesStunts = configuration.condition &&
                    (wantsPoints(configuration.condition->instructions) ||
                     std::any_of(configuration.condition->windows.begin(),
                                 configuration.condition->windows.end(),
                                 [&](const auto &window) { return wantsPoints(window.instructions); }));
            if (const auto *script = std::get_if<PhysicsSandboxCudaScriptedEvaluator>(&configuration.evaluator)) {
                usesStunts |= std::any_of(script->objectives.begin(), script->objectives.end(),
                        [&](const auto &objective) { return wantsPoints(objective.instructions); });
            }
            if (usesStunts)
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "Vulkan does not support Stunts points in search expressions"));
        }
        if (useVulkan && configuration.orderedAdmission) {
            return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                "Vulkan does not support ordered search admission"));
        }
        if (useVulkan && !configuration.mutationSegments.empty()) {
            return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                            "Vulkan does not support segmented GPU mutation"));
        }
        if (!configuration.scoringReadFields.empty()) {
            using Field = PhysicsSandboxCudaConditionValue;
            const auto supported = [](Field field) {
                switch (field) {
                case Field::Position: case Field::Velocity: case Field::LocalVelocity:
                case Field::AngularVelocity: case Field::BodyAngularVelocity: case Field::Yaw: case Field::Pitch: case Field::Roll:
                case Field::Speed: case Field::LocalSpeed:
                case Field::FreeWheeling: case Field::LateralContact: case Field::Sliding:
                case Field::Gear: case Field::Rpm: case Field::TurningRate:
                case Field::TurboType: case Field::TurboBoostFactor:
                case Field::CheckpointCount: case Field::CompletedLaps:
                case Field::Burnout: case Field::BurnoutPhase:
                    return true;
                default:
                    return field >= Field::WheelGroundContact0 && field <= Field::WheelSurface3;
                }
            };
            if (useVulkan || (useTwin && configuration.twin->debugDelegateToOptimizedCpu) ||
                configuration.scoringReadFields.size() > 64u ||
                !std::all_of(configuration.scoringReadFields.begin(),
                             configuration.scoringReadFields.end(), supported)) {
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "native scoring reads need an available engine and valid current car fields"));
            }
        }
        const std::uint32_t tickDurationMs =
                source.options.tickDurationMs;
        const PhysicsSandboxResult<PhysicsSandboxStateView> current =
                source.ReadView();
        if (!current) {
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchSession>::Failure(
                    current.Error());
        }
        const std::int64_t branchTimeMs =
                static_cast<std::int64_t>(current.Value().timeMs);
        if (configuration.earliestMutationTimeMs !=
                        branchTimeMs + tickDurationMs ||
            configuration.evaluationStartTimeMs <
                    configuration.earliestMutationTimeMs ||
            configuration.evaluationEndTimeMs <
                    configuration.evaluationStartTimeMs ||
            configuration.evaluationEndTimeMs >
                    static_cast<std::int64_t>(
                            current.Value().durationMs) ||
            configuration.evaluationStartTimeMs % tickDurationMs != 0 ||
            configuration.evaluationEndTimeMs % tickDurationMs != 0) {
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(
                            PhysicsSandboxErrorCode::InvalidRequest,
                            "CUDA search times are invalid or unaligned"));
        }

        // (the conditions' windowed rules: the runs followed to the last
        // window's end, within the simulation)
        std::int64_t simulatedEndMs = configuration.evaluationEndTimeMs;
        if (configuration.condition) {
            for (const PhysicsSandboxCudaConditionWindow &window : configuration.condition->windows) {
                const std::int64_t end = (window.toMs + tickDurationMs - 1) / tickDurationMs * tickDurationMs;
                simulatedEndMs = std::max(simulatedEndMs, std::min<std::int64_t>(
                        end, static_cast<std::int64_t>(current.Value().durationMs) / tickDurationMs * tickDurationMs));
            }
        }
        const std::uint64_t endRaceTicks =
                static_cast<std::uint64_t>(simulatedEndMs) /
                tickDurationMs;
        if (endRaceTicks >
                    std::numeric_limits<std::size_t>::max() -
                            source.prestartTicks ||
            source.cursor >
                    source.prestartTicks +
                            static_cast<std::size_t>(endRaceTicks)) {
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(
                            PhysicsSandboxErrorCode::InvalidRequest,
                            "CUDA search timeline is out of range"));
        }
        const std::size_t endCursor =
                source.prestartTicks +
                static_cast<std::size_t>(endRaceTicks);
        if (!source.controlPlan || endCursor > source.controlPlan->Size()) {
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(
                            PhysicsSandboxErrorCode::InvalidRequest,
                            "CUDA search timeline exceeds the Simulation horizon"));
        }

        if (source.inputs->Size() > kMaximumSearchInputEvents) {
            return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                            "Search baseline exceeds the 1048576-event limit; reduce input density"));
        }
        const std::vector<PhysicsSandboxInputEvent> allSourceInputs =
                source.inputs->Materialize();
        const auto lateBegin = search_limits::SearchInputBaselineEnd(
                allSourceInputs, source.simulationHorizonMs,
                configuration.mutationSegments, tickDurationMs);
        // Without a recording's finish markers that are active and yet no press:
        // they do nothing in a race, and CudaInput makes a press of any key's.
        std::vector<PhysicsSandboxInputEvent> sourceInputs;
        sourceInputs.reserve(
                static_cast<std::size_t>(lateBegin - allSourceInputs.begin()));
        std::copy_if(allSourceInputs.begin(), lateBegin,
                std::back_inserter(sourceInputs),
                [](const PhysicsSandboxInputEvent &event) {
                    return event.action != PhysicsSandboxInputAction::FinishLine ||
                           event.value.switchState !=
                                   PhysicsSandboxSwitchState::NonCanonicalActive;
                });
        std::size_t maximumEventCount = 0u;
        if (!search_limits::MaximumEventCapacity(
                    sourceInputs.size(),
                    configuration.modifiers,
                    tickDurationMs,
                    &maximumEventCount)) {
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(
                            PhysicsSandboxErrorCode::InvalidRequest,
                            "Search input pipeline exceeds the 1048576-event limit; "
                            "reduce input density, insertion counts or deformation radius/count"));
        }

        if (!configuration.mutationSegments.empty()) {
            const std::size_t segments = configuration.mutationSegments.size();
            const std::size_t perSegmentGrowth =
                    maximumEventCount - sourceInputs.size() + 6u;
            if (segments > kMaximumSearchInputEvents ||
                perSegmentGrowth > (kMaximumSearchInputEvents - sourceInputs.size()) / segments) {
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                "Segmented GPU mutation exceeds the input event limit"));
            }
            maximumEventCount = sourceInputs.size() + segments * perSegmentGrowth;
        }
        // On the heap: see FillCudaEvaluator.
        const auto internalStorage =
                std::make_unique<simulation::CudaSearchExecutorConfiguration>();
        simulation::CudaSearchExecutorConfiguration &internal = *internalStorage;
        internal.changedSegmentCount = configuration.changedSegmentCount;
        for (const auto &segment : configuration.mutationSegments) {
            internal.mutationSegments.push_back(
                    {segment.minimumTimeMs, segment.maximumTimeMs});
        }
        internal.maximumBatchSize = configuration.maximumBatchSize;
        internal.tickDurationMs = tickDurationMs;
        internal.prestartDurationMs =
                source.options.prestartDurationMs;
        internal.branchTimeMs = branchTimeMs;
        internal.evaluationStartTimeMs =
                configuration.evaluationStartTimeMs;
        internal.evaluationEndTimeMs =
                configuration.evaluationEndTimeMs;
        internal.maximumEventCount = maximumEventCount;
        internal.useLegacyMutationPipelineForTesting =
                configuration.useLegacyMutationPipelineForTesting;
        internal.captureBestState = configuration.captureBestState;
        internal.orderedAdmission = configuration.orderedAdmission;
        internal.candidatesPerBaseline = configuration.candidatesPerBaseline;
        internal.scoringReadFields.reserve(configuration.scoringReadFields.size());
        for (const auto field : configuration.scoringReadFields) {
            internal.scoringReadFields.push_back(static_cast<simulation::CudaSearchConditionValue>(field));
        }
        internal.launchMilliseconds = configuration.launchMilliseconds;
        internal.launchTicksForTesting =
                configuration.launchTicksForTesting;
        if (configuration.incumbent) {
            if (configuration.incumbent->mutationCount >
                        std::numeric_limits<std::uint32_t>::max() ||
                (configuration.incumbent->mutation &&
                 !configuration.incumbent->candidateId) ||
                configuration.incumbent->objectiveScores.size() !=
                        configuration.incumbent->metricValues.size()) {
                return PhysicsSandboxResult<
                        PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(
                                PhysicsSandboxErrorCode::InvalidRequest,
                                "invalid CUDA incumbent seed"));
            }
            simulation::CudaSearchIncumbent incumbent;
            incumbent.mutation = configuration.incumbent->mutation;
            incumbent.candidateId =
                    configuration.incumbent->candidateId.value_or(0u);
            incumbent.mutationCount = static_cast<std::uint32_t>(
                    configuration.incumbent->mutationCount);
            incumbent.evaluationTick =
                    configuration.incumbent->evaluationTick;
            incumbent.score = configuration.incumbent->score;
            incumbent.timeMs = configuration.incumbent->timeMs;
            incumbent.detail0 = configuration.incumbent->detail0;
            incumbent.detail1 = configuration.incumbent->detail1;
            incumbent.preciseFinish =
                    configuration.incumbent->preciseFinish;
            incumbent.scriptedObjectiveCount = static_cast<std::uint32_t>(
                    configuration.incumbent->objectiveScores.size());
            for (std::uint32_t i = 0u;
                 i < incumbent.scriptedObjectiveCount; ++i) {
                const double score = configuration.incumbent->objectiveScores[i], value = configuration.incumbent->metricValues[i];
                if (i < simulation::scripted_lines::Kept) {
                    incumbent.objectiveScores[i] = score;
                    incumbent.metricValues[i] = value;
                    continue;
                }
                std::uint64_t row[simulation::scripted_lines::RowWords]{};
                simulation::scripted_lines::Put(row, score);
                simulation::scripted_lines::Put(row + 1u, value);
                internal.incumbentRows.insert(internal.incumbentRows.end(), std::begin(row), std::end(row));
            }
            internal.incumbent = incumbent;
        }
        internal.baselineTicks.reserve(endCursor - source.cursor);
        for (std::size_t index = source.cursor;
             index < endCursor; ++index) {
            internal.baselineTicks.push_back(
                    simulation::FlattenCudaControlTick(
                            source.controlPlan->Tick(index)));
        }
        internal.baselineInputs.reserve(sourceInputs.size());
        for (const PhysicsSandboxInputEvent &input : sourceInputs) {
            internal.baselineInputs.push_back(CudaInput(input));
        }
        internal.modifiers.reserve(configuration.modifiers.size());
        const bool pruneRedundantAnalogInsertions = !current.Value().stuntsScore &&
                std::none_of(allSourceInputs.begin(), allSourceInputs.end(), [](const auto &event) {
                    return event.action == PhysicsSandboxInputAction::SteerLeft ||
                            event.action == PhysicsSandboxInputAction::SteerRight;
                });
        for (const PhysicsSandboxCudaModifier &modifier :
             configuration.modifiers) {
            if (const auto *insertion = std::get_if<PhysicsSandboxCudaInputInsertionModifier>(
                        &modifier)) {
                const auto shortest = insertion->steeringMinimumHoldMs;
                if (shortest < 0 ||
                    shortest % tickDurationMs != 0 ||
                    (shortest > 0 && shortest > insertion->steering.maximumHoldMs)) {
                    return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                            SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                        "invalid steering insertion hold range"));
                }
                // The checked-in Vulkan generation shader predates this hold
                // mode. Do not start a search that would ignore the minimum.
                if (useVulkan && shortest > 0 && insertion->steering.enabled) {
                    return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                            SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                        "minimum steering insertion hold is not available on Vulkan yet"));
                }
            }
            simulation::CudaSearchModifierConfiguration converted =
                    CudaModifier(modifier);
            if (pruneRedundantAnalogInsertions &&
                converted.kind == simulation::CudaSearchModifierKind::InputInsertion) {
                converted.optionFlags |= 2u;
            }
            if (const auto *smooth = std::get_if<
                        PhysicsSandboxCudaSmoothSteeringModifier>(
                        &modifier)) {
                converted.weightOffset = static_cast<std::uint32_t>(
                        internal.smoothWeights.size());
                const std::uint64_t radiusTicks =
                        static_cast<std::uint64_t>(smooth->radiusMs) /
                        tickDurationMs;
                if (radiusTicks >
                    std::numeric_limits<std::uint32_t>::max() -
                            internal.smoothWeights.size()) {
                    return PhysicsSandboxResult<
                            PhysicsSandboxCudaSearchSession>::Failure(
                            SearchError(
                                    PhysicsSandboxErrorCode::InvalidRequest,
                                    "CUDA smooth-steering weight table is too large"));
                }
                constexpr double pi = 3.14159265358979323846;
                internal.smoothWeights.reserve(
                        internal.smoothWeights.size() +
                        static_cast<std::size_t>(radiusTicks + 1u));
                for (std::uint64_t distance = 0u;
                     distance <= radiusTicks; ++distance) {
                    internal.smoothWeights.push_back(
                            smooth->radiusMs == 0
                                    ? 1.0
                                    : 0.5 *
                                              (1.0 +
                                               std::cos(
                                                       pi *
                                                       static_cast<double>(
                                                               distance *
                                                               tickDurationMs) /
                                                       static_cast<double>(
                                                               smooth->radiusMs))));
                }
            }
            internal.modifiers.push_back(converted);
        }
        // Accepted checkpoint events are reconstructed by the CUDA kernel
        // (and its generated HIP twin); the Vulkan kernels do not track them.
        if (useVulkan &&
            std::holds_alternative<PhysicsSandboxCudaCheckpointEvaluator>(
                    configuration.evaluator)) {
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                "checkpoint events are not available on Vulkan"));
        }
        if (const auto *volume = std::get_if<
                    PhysicsSandboxCudaCustomVolumeEntryEvaluator>(
                            &configuration.evaluator)) {
            if (useVulkan || volume->polygon.size() < 3u ||
                volume->polygon.size() > simulation::CudaSearchMaximumCustomVolumeVertices ||
                static_cast<std::uint32_t>(volume->plane) > 2u ||
                !std::isfinite(volume->depth) || volume->depth <= 0.0 ||
                !std::isfinite(volume->origin.x) ||
                !std::isfinite(volume->origin.y) ||
                !std::isfinite(volume->origin.z) ||
                std::any_of(volume->polygon.begin(), volume->polygon.end(),
                            [](const auto &point) {
                                return !std::isfinite(point.x) || !std::isfinite(point.y);
                            }) ||
                (volume->turned && !OrthogonalUnitAxes(volume->axes))) {
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "custom volume requires CUDA or HIP and 3 to 256 finite vertices, a valid plane, finite origin, positive depth and, turned, orthogonal unit axes"));
            }
        }
        if (const auto *scripted = std::get_if<
                    PhysicsSandboxCudaScriptedEvaluator>(
                            &configuration.evaluator)) {
            const std::size_t most = useVulkan ? simulation::CudaSearchVulkanMaximumScriptedInstructions
                                               : simulation::CudaSearchMaximumScriptedInstructions;
            // (a line beyond the 16th takes the place of an instruction: scripted_lines.h)
            std::size_t instructionCount = std::max<std::size_t>(scripted->objectives.size(), simulation::scripted_lines::Kept) -
                    simulation::scripted_lines::Kept;
            if (scripted->objectives.empty() ||
                (useVulkan && instructionCount != 0u)) {
                return PhysicsSandboxResult<
                        PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    useVulkan ? "scripted GPU target needs 1 to 16 objectives" : "scripted GPU target needs an objective"));
            }
            for (const auto &objective : scripted->objectives) {
                instructionCount += objective.instructions.size();
                if (objective.instructions.empty() ||
                    instructionCount > most ||
                    !std::isfinite(objective.target) ||
                    static_cast<std::uint32_t>(objective.kind) > 2u) {
                    return PhysicsSandboxResult<
                            PhysicsSandboxCudaSearchSession>::Failure(
                            SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                        "scripted GPU target needs valid objectives and at most " + std::to_string(most) +
                                                " total instructions (a line beyond the 16th counts as one more)"));
                }
            }
            if (configuration.incumbent &&
                (configuration.incumbent->objectiveScores.size() !=
                         scripted->objectives.size() ||
                 configuration.incumbent->metricValues.size() !=
                         scripted->objectives.size())) {
                return PhysicsSandboxResult<
                        PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "scripted GPU incumbent objective count differs"));
            }
        }
        if (const auto *gates = std::get_if<PhysicsSandboxCudaGateEntryEvaluator>(
                    &configuration.evaluator)) {
            if (useVulkan) {
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "the Gates target (gate-entry) does not run on Vulkan"));
            }
            bool finite = std::isfinite(gates->yawWeight) && std::isfinite(gates->speedWeight);
            for (const gate_entry::Gate &gate : gates->gates) {
                double numbers[gate_entry::kGateDoubles];
                std::memcpy(numbers, &gate, sizeof numbers);
                for (const double number : numbers) finite &= std::isfinite(number);
            }
            if (gates->gates.empty() || gates->gates.size() > gate_entry::kMaximumGates || !finite) {
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "a Gates target needs 1 to 32 gates of finite numbers"));
            }
        }
        if (const auto *velocity = std::get_if<PhysicsSandboxCudaVelocityEvaluator>(
                    &configuration.evaluator)) {
            if (velocity->holdTicks < 1u || velocity->holdTicks > kMaxVelocityHoldTicks ||
                !std::isfinite(velocity->holdAllowedDrop) || velocity->holdAllowedDrop < 0.0 ||
                velocity->holdAllowedDrop > 1.0) {
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "invalid sustained velocity settings"));
            }
        }
        if (const auto *pose = std::get_if<PhysicsSandboxCudaPoseEvaluator>(
                    &configuration.evaluator)) {
            using pose_secondary::Mode;
            const auto mode = pose->secondaryMode;
            if ((mode != Mode::Off && mode != Mode::Speed && mode != Mode::Time) ||
                (mode != Mode::Off && (!std::isfinite(pose->secondaryTolerance) ||
                                       pose->secondaryTolerance < 0.0))) {
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "invalid pose secondary objective"));
            }
        }
        FillCudaEvaluator(configuration.evaluator, internal.evaluator);
        // The Vulkan shaders are generated from the CUDA sources and have not
        // been regenerated for these options yet.
        if (useVulkan) {
            bool unsupported = false;
            if (const auto *velocity = std::get_if<
                        PhysicsSandboxCudaVelocityEvaluator>(
                                &configuration.evaluator)) {
                unsupported = velocity->towardsPoint || velocity->holdTicks > 1u;
            } else if (const auto *pose = std::get_if<
                               PhysicsSandboxCudaPoseEvaluator>(
                                       &configuration.evaluator)) {
                unsupported = pose->secondaryMode != pose_secondary::Mode::Off;
                for (const double weight : pose->axisWeights) {
                    unsupported |= weight != 1.0;
                }
            } else if (const auto *volume = std::get_if<
                               PhysicsSandboxCudaVolumeEntryEvaluator>(
                                       &configuration.evaluator)) {
                unsupported = volume->entrySpeed;
            }
            if (unsupported) {
                return PhysicsSandboxResult<
                        PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "this target option is not available on Vulkan yet"));
            }
        }
        if (std::holds_alternative<PhysicsSandboxCudaDistanceEvaluator>(
                    configuration.evaluator)) {
            std::string distanceError;
            if (useVulkan) {
                distanceError = "distance targets are not available on Vulkan";
            }
            if (!distanceError.empty() ||
                !FillDistanceGeometry(*source.session, source.definition,
                                      &internal.evaluator, &internal.triggerTables,
                                      &distanceError)) {
                return PhysicsSandboxResult<
                        PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    distanceError));
            }
            const auto &tables = std::get<PhysicsSandboxCudaDistanceEvaluator>(
                                         configuration.evaluator)
                                         .aroundWalls;
            if (!tables.empty()) {
                if (tables.size() != internal.evaluator.distanceTriggerCount) {
                    distanceError = "the around-walls tables do not match the target's triggers";
                }
                for (std::size_t i = 0u; i < tables.size() && distanceError.empty(); ++i) {
                    // There is no table of the ways to a trigger that moves.
                    if (internal.triggerTables.triggerMotions[i] != 0u) continue;
                    if (!tables[i]) {
                        distanceError = "an around-walls table is missing";
                        break;
                    }
                    const std::lock_guard<std::mutex> lock(tables[i]->mutex);
                    const std::vector<std::uint8_t> &bytes = tables[i]->bytes;
                    if (!experimental::around_walls::Valid(bytes.data(), bytes.size())) {
                        distanceError = "an around-walls table is not readable";
                        break;
                    }
                    // Each table starts on a 16-byte boundary.
                    internal.aroundWallsTables.resize(
                            (internal.aroundWallsTables.size() + 15u) & ~std::size_t{15u});
                    internal.triggerTables.aroundWallsOffsets[i] = internal.aroundWallsTables.size();
                    internal.aroundWallsTables.insert(internal.aroundWallsTables.end(),
                                                      bytes.begin(), bytes.end());
                }
                // Corners the search fills go back to the caller's tables.
                internal.aroundWallsFilled = [tables](std::uint32_t index,
                                                      const unsigned char *bytes) {
                    const std::lock_guard<std::mutex> lock(tables[index]->mutex);
                    std::memcpy(tables[index]->bytes.data(), bytes, tables[index]->bytes.size());
                };
                if (!distanceError.empty()) {
                    return PhysicsSandboxResult<
                            PhysicsSandboxCudaSearchSession>::Failure(
                            SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                        distanceError));
                }
            }
        }
        if (configuration.condition) {
            const PhysicsSandboxCudaConditionProgram &program = *configuration.condition;
            bool windowsFit = program.windows.size() <= simulation::CudaSearchMaximumConditionWindows;
            for (const PhysicsSandboxCudaConditionWindow &window : program.windows) {
                windowsFit &= !window.instructions.empty() && window.instructions.size() <= 2048u &&
                        window.fromMs <= window.toMs;
            }
            if ((program.instructions.empty() && program.windows.empty()) ||
                program.instructions.size() > 2048u || !windowsFit) {
                // (kept in a device allocation of its own length; ForeverTAS
                // allows 2048: a shape's distance takes ~100 per corner)
                return PhysicsSandboxResult<
                        PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(
                                PhysicsSandboxErrorCode::InvalidRequest,
                                "CUDA condition program must contain between 1 and 2048 instructions"));
            }
            if (!program.windows.empty() && useVulkan) {
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                    "always and once condition rules are not available on Vulkan"));
            }
            simulation::CudaSearchConditionConfiguration condition;
            condition.lastImprovementTimeSeconds =
                    program.lastImprovementTimeSeconds;
            condition.lastRestartTimeSeconds =
                    program.lastRestartTimeSeconds;
            const auto append = [&condition](const std::vector<PhysicsSandboxCudaConditionInstruction> &instructions) {
                for (const PhysicsSandboxCudaConditionInstruction &instruction : instructions) {
                    condition.instructions.push_back({
                            static_cast<simulation::CudaSearchConditionOpcode>(
                                    instruction.opcode),
                            static_cast<simulation::CudaSearchConditionValue>(
                                    instruction.value),
                            instruction.x,
                            instruction.y,
                            instruction.z});
                }
            };
            append(program.instructions);
            condition.plainInstructionCount = static_cast<std::uint32_t>(program.instructions.size());
            // each windowed rule's program after the plain rules
            internal.evaluator.conditionWindowCount = static_cast<std::uint32_t>(program.windows.size());
            internal.evaluator.conditionWindowsMetBefore = program.windowsMetBefore;
            // (windows end at the simulation's end, as the CPU follows them)
            const std::int64_t simulatedLastMs = static_cast<std::int64_t>(internal.baselineTicks.size()) *
                            static_cast<std::int64_t>(tickDurationMs) + internal.branchTimeMs;
            for (std::size_t index = 0u; index < program.windows.size(); ++index) {
                const PhysicsSandboxCudaConditionWindow &window = program.windows[index];
                const std::int64_t toMs = std::min(window.toMs, simulatedLastMs);
                internal.evaluator.conditionWindows[index] = {
                        window.once ? 1u : 0u, static_cast<std::uint32_t>(condition.instructions.size()),
                        static_cast<std::uint32_t>(window.instructions.size()), window.fromMs, toMs};
                internal.evaluator.conditionWindowsEndMs =
                        std::max(internal.evaluator.conditionWindowsEndMs, toMs);
                append(window.instructions);
            }
            internal.condition = std::move(condition);
        }
        {
            std::string geometryError;
            if (!FillOtherCars(source.definition, &internal.evaluator, &geometryError) ||
                !FillCarTriggerExpressions(*source.session, source.definition, &internal.evaluator,
                                           &internal.triggerTables,
                                           internal.condition ? &internal.condition->instructions : nullptr,
                                           useVulkan, &geometryError)) {
                return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                        SearchError(PhysicsSandboxErrorCode::InvalidRequest, geometryError));
            }
        }
        if (FillWheelShapes(source.definition, &internal.evaluator,
                            internal.condition ? &internal.condition->instructions : nullptr) &&
            useVulkan) {
            return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                "distances to the wheels' geometry are not available on Vulkan"));
        }
        std::string latestTicksError;
        if (!CheckTriggerZones(internal.evaluator, internal.condition ? &*internal.condition : nullptr,
                               useVulkan, tickDurationMs, &latestTicksError) ||
            !BindLatestTickReads(&internal.evaluator, internal.condition ? &*internal.condition : nullptr,
                                 useVulkan, tickDurationMs, &latestTicksError)) {
            return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(PhysicsSandboxErrorCode::InvalidRequest, latestTicksError));
        }
        if (!FillPreviousValues(&internal.evaluator,
                                internal.condition ? &internal.condition->instructions : nullptr)) {
            return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                "a search on a graphics card reads at most " +
                                        std::to_string(simulation::CudaSearchMaximumPreviousValues) +
                                        " different car.prev values (besides its position, speed and angles)"));
        }
        if (internal.evaluator.previousValueCount != 0u && useVulkan) {
            return PhysicsSandboxResult<PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(PhysicsSandboxErrorCode::InvalidRequest,
                                "car.prev values other than the position, speed and angles are not available on Vulkan"));
        }
        if (useVulkan) {
            std::copy_n(internal.evaluator.scriptedInstructions, simulation::CudaSearchVulkanMaximumScriptedInstructions,
                        internal.evaluator.vulkanScriptedInstructions);
        }

        std::string diagnostic;
        std::unique_ptr<simulation::CudaSearchExecutor> executor;
        std::unique_ptr<simulation::VulkanSearchExecutor> vulkanExecutor;
        std::unique_ptr<simulation::TwinSearchExecutor> twinExecutor;
#if FOREVERVALIDATOR_HAS_HIP
        std::unique_ptr<simulation::HipSearchExecutor> hipExecutor;
#endif
        std::vector<ReplayControlTick> baselineTicks;   // from the branch on
        if (!useTwin && !useVulkan) {
            baselineTicks.reserve(endCursor - source.cursor);
            for (std::size_t index = source.cursor; index < endCursor; ++index) {
                baselineTicks.push_back(source.controlPlan->Tick(index));
            }
        }
        if (useTwin) {
            simulation::TwinSearchExecutorSource twinSource;
            twinSource.session = source.session.get();
            const ReplaySimulationDefinition definition = source.definition;
            const auto challenge = source.challengeMetadata;
            const ReplayControlTick firstTick = source.controlPlan->Tick(0u);
            const std::uint32_t seed = source.inputMetadata.validationSeed;
            twinSource.startSession =
                    [definition, challenge, firstTick, seed](
                            ReplaySimulationSession &session) {
                        session.ConfigureReplayRace(
                                challenge.playMode.value_or(
                                        EChallengePlayMode::Race),
                                challenge.isLapRace,
                                challenge.isLapRace ? challenge.lapCount
                                                    : 1u);
                        return session.StartIncremental(
                                       definition, firstTick, seed) ==
                               ReplaySimulationRunResult::Success;
                    };
            twinSource.timeline.reserve(endCursor);
            for (std::size_t index = 0u; index < endCursor; ++index) {
                twinSource.timeline.push_back(
                        source.controlPlan->Tick(index));
            }
            twinSource.branchCursor = source.cursor;
            twinSource.validationSeed = source.inputMetadata.validationSeed;
            twinSource.options.threads = configuration.twin->threads;
            twinSource.options.policy = configuration.twin->policy;
            twinSource.options.collision = configuration.twin->collision;
            twinSource.options.debugDelegateToOptimizedCpu =
                    configuration.twin->debugDelegateToOptimizedCpu;
            twinSource.options.debugAllowUnfinishedEngine =
                    configuration.twin->debugAllowUnfinishedEngine;
            twinSource.definition =
                    std::make_shared<const ReplaySimulationDefinition>(
                            source.definition);
            twinSource.options.verifyWinners =
                    configuration.twin->verifyWinners;
            twinSource.options.gpu = configuration.twin->gpu;
            twinSource.options.branchAtFirstChange =
                    configuration.twin->branchAtFirstChange;
            twinSource.replayName = source.identity.name;
            if (keepPrevious &&
                previousSession.impl_->twinExecutor->Rebaseline(internal, twinSource, &diagnostic)) {
                twinExecutor = std::move(previousSession.impl_->twinExecutor);
            } else if (keepPrevious && diagnostic.find(simulation::kGpuReset) != std::string::npos) {
                // (the card is lost: a new session on it would go on as if nothing had been)
                previousSession.impl_.reset();
            } else {
                previousSession.impl_.reset();
                diagnostic.clear();
                twinExecutor = simulation::CreateTwinSearchExecutor(
                        std::move(internal), std::move(twinSource), &diagnostic);
            }
        } else if (useVulkan) {
            previousSession.impl_.reset();
            vulkanExecutor = source.session->CreateVulkanSearchExecutor(
                    std::move(internal), source.cursor, &diagnostic);
        } else if (useHip) {
#if FOREVERVALIDATOR_HAS_HIP
            hipExecutor = source.session->CreateHipSearchExecutor(
                    std::move(internal), source.cursor, &diagnostic,
                    previousSession.impl_ ? std::move(previousSession.impl_->hipExecutor) : nullptr,
                    std::move(baselineTicks));
#else
            diagnostic = "HIP support is not compiled into this build";
#endif
        } else {
            executor = source.session->CreateCudaSearchExecutor(
                    std::move(internal), source.cursor, &diagnostic,
                    previousSession.impl_ ? std::move(previousSession.impl_->executor) : nullptr,
                    std::move(baselineTicks));
        }
        if (!executor && !vulkanExecutor && !twinExecutor
#if FOREVERVALIDATOR_HAS_HIP
            && !hipExecutor
#endif
        ) {
            // (the card's memory held too little: a smaller batch may fit)
            const bool memory = diagnostic.rfind(simulation::kGpuMemoryShortfall, 0) == 0;
            return PhysicsSandboxResult<
                    PhysicsSandboxCudaSearchSession>::Failure(
                    SearchError(
                            memory ? PhysicsSandboxErrorCode::AllocationFailed
                                   : PhysicsSandboxErrorCode::SimulationFailed,
                            diagnostic.empty()
                                    ? (useTwin
                                       ? "twin search session creation failed"
                                       : "CUDA search session creation failed")
                                    : diagnostic));
        }
        auto impl =
                std::make_unique<PhysicsSandboxCudaSearchSession::Impl>();
        impl->executor = std::move(executor);
        impl->vulkanExecutor = std::move(vulkanExecutor);
        impl->twinExecutor = std::move(twinExecutor);
#if FOREVERVALIDATOR_HAS_HIP
        impl->hipExecutor = std::move(hipExecutor);
#endif
        impl->backend = source.options.backend;
        impl->inputs = source.inputs;
        impl->lateInputs.assign(lateBegin, allSourceInputs.end());
        impl->controlPlan = source.controlPlan;
        impl->scenarioFingerprint = source.scenarioFingerprint;
        impl->validationSeed = source.inputMetadata.validationSeed;
        impl->tickDurationMs = tickDurationMs;
        impl->prestartDurationMs = source.options.prestartDurationMs;
        impl->durationMs = source.simulationHorizonMs;
        impl->timelineMode = source.options.timelineMode;
        impl->prestartTicks = source.prestartTicks;
        impl->mapEnvironment =
                ToPublicMapEnvironment(source.route.mapEnvironment);
        impl->vehicleModel =
                ToPublicVehicleModel(source.route.vehicleModel);
        impl->playMode = ToPublicPlayMode(
                source.challengeMetadata.playMode.value_or(
                        EChallengePlayMode::Race));
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchSession>::Success(
                PhysicsSandboxCudaSearchSession(std::move(impl)));
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchSession>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::AllocationFailed,
                        "CUDA search session allocation failed"));
    } catch (...) {
        return PhysicsSandboxResult<
                PhysicsSandboxCudaSearchSession>::Failure(
                SearchError(
                        PhysicsSandboxErrorCode::UnexpectedFailure,
                        "unexpected CUDA search session creation failure"));
    }
}

std::vector<PhysicsSandboxResult<PhysicsSandboxStateView>>
AdvancePhysicsSandboxes(
        const std::vector<PhysicsSandbox *> &sandboxes,
        std::uint32_t count) noexcept {
    std::vector<PhysicsSandboxResult<PhysicsSandboxStateView>> results;
    try {
        results.reserve(sandboxes.size());
        simulation::ExecuteBatched(
                sandboxes.size(),
                [&](std::size_t index) {
                    PhysicsSandbox *sandbox = sandboxes[index];
                    if (sandbox == nullptr || !sandbox->impl_ ||
                        sandbox->Backend() != SimulationBackend::Batched) {
                        results.push_back(PhysicsSandboxResult<
                                PhysicsSandboxStateView>::Failure(
                                SandboxError(
                                        PhysicsSandboxErrorCode::InvalidRequest,
                                        "batched advance requires batched sandboxes")));
                        return;
                    }
                    results.push_back(sandbox->AdvanceTicks(count));
                });
    } catch (...) {
        results.clear();
    }
    return results;
}

forevervalidator::simulation::CudaTimelineBatchResult
cuda_test::PhysicsSandboxCudaTestAccess::RunCandidateBatch(
        PhysicsSandbox &sandbox,
        std::uint32_t candidateCount,
        std::uint32_t tickCount,
        bool mutateControls,
        bool cancellationRequested) {
    forevervalidator::simulation::CudaTimelineBatchResult result;
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session || tickCount == 0u ||
        !sandbox.impl_->controlPlan ||
        sandbox.impl_->cursor > sandbox.impl_->controlPlan->Size() ||
        tickCount >
                sandbox.impl_->controlPlan->Size() -
                        sandbox.impl_->cursor) {
        result.status = forevervalidator::simulation::
                CudaTimelineStatus::InvalidArgument;
        result.diagnostic =
                "sandbox CUDA candidate batch request is invalid";
        return result;
    }
    try {
        std::vector<ReplayControlTick> ticks =
                sandbox.impl_->controlPlan->CopyRange(
                        sandbox.impl_->cursor, tickCount);
        return sandbox.impl_->session->
                ExecuteCudaCandidateBatchForTesting(
                        ticks, candidateCount, mutateControls,
                        sandbox.impl_->cursor,
                        cancellationRequested);
    } catch (const std::bad_alloc &) {
        result.status = forevervalidator::simulation::
                CudaTimelineStatus::CapacityExceeded;
        result.diagnostic =
                "sandbox CUDA candidate batch allocation failed";
        return result;
    }
}

ReplayCudaVehiclePrefixDifferential
cuda_test::PhysicsSandboxCudaTestAccess::
        RunCandidateBatchDifferential(
                PhysicsSandbox &sandbox,
                std::uint32_t candidateCount,
                std::uint32_t tickCount,
                bool mutateControls) {
    ReplayCudaVehiclePrefixDifferential result;
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session || tickCount == 0u ||
        !sandbox.impl_->controlPlan ||
        sandbox.impl_->cursor >
                sandbox.impl_->controlPlan->Size() ||
        tickCount >
                sandbox.impl_->controlPlan->Size() -
                        sandbox.impl_->cursor) {
        result.diagnostic =
                "sandbox CUDA candidate batch differential request is invalid";
        return result;
    }
    tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        result.diagnostic =
                "deterministic execution mode is unavailable";
        return result;
    }
    try {
        std::vector<ReplayControlTick> ticks =
                sandbox.impl_->controlPlan->CopyRange(
                        sandbox.impl_->cursor, tickCount);
        result = sandbox.impl_->session->
                RunCudaCandidateBatchDifferentialForTesting(
                        ticks, candidateCount, mutateControls,
                        sandbox.impl_->cursor);
    } catch (const std::bad_alloc &) {
        result.diagnostic =
                "sandbox CUDA candidate batch differential allocation failed";
    }
    if (!scope.Restore()) {
        result.success = false;
        result.diagnostic =
                "deterministic execution restoration failed";
    }
    return result;
}

std::optional<forevervalidator::simulation::CudaSceneTransferMetrics>
cuda_test::PhysicsSandboxCudaTestAccess::SceneTransfer(
        const PhysicsSandbox &sandbox) {
    if (!sandbox.impl_ || !sandbox.impl_->session) {
        return std::nullopt;
    }
    return sandbox.impl_->session->
            CudaSceneTransferMetricsForTesting();
}

std::optional<forevervalidator::simulation::
                      CudaStaticConfigurationTransferMetrics>
cuda_test::PhysicsSandboxCudaTestAccess::ConfigurationTransfer(
        const PhysicsSandbox &sandbox) {
    if (!sandbox.impl_ || !sandbox.impl_->session) {
        return std::nullopt;
    }
    return sandbox.impl_->session->
            CudaStaticConfigurationTransferMetricsForTesting();
}

std::optional<forevervalidator::simulation::CudaCandidateState>
cuda_test::PhysicsSandboxCudaTestAccess::CaptureCandidateState(
        const PhysicsSandbox &sandbox) {
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session) {
        return std::nullopt;
    }
    const auto clone = sandbox.impl_->session->CaptureRuntimeClone();
    if (!clone) {
        return std::nullopt;
    }
    forevervalidator::simulation::CudaCandidateState result;
    if (forevervalidator::simulation::EncodeCudaCandidateState(
                *clone, sandbox.impl_->inputMetadata.validationSeed,
                sandbox.impl_->cursor, 0u, clone->randomState,
                &result) != forevervalidator::simulation::
                            CudaStateConversionResult::Success) {
        return std::nullopt;
    }
    return result;
}

std::size_t cuda_test::PhysicsSandboxCudaTestAccess::TimelineSize(
        const PhysicsSandbox &sandbox) noexcept {
    return sandbox.impl_ && sandbox.impl_->loaded
            ? sandbox.impl_->controlPlan->Size()
            : 0u;
}

std::size_t cuda_test::PhysicsSandboxCudaTestAccess::Cursor(
        const PhysicsSandbox &sandbox) noexcept {
    return sandbox.impl_ && sandbox.impl_->loaded
            ? sandbox.impl_->cursor
            : 0u;
}

std::shared_ptr<const ReplaySimulationInstanceClone>
twin_test::PhysicsSandboxTwinTestAccess::RuntimeClone(
        const PhysicsSandboxState &state) noexcept {
    return state.impl_ ? state.impl_->runtimeClone : nullptr;
}

const ReplaySimulationSession *twin_test::PhysicsSandboxTwinTestAccess::Session(
        const PhysicsSandbox &sandbox) noexcept {
    return sandbox.impl_ && sandbox.impl_->loaded ? sandbox.impl_->session.get() : nullptr;
}

const ReplaySimulationDefinition *twin_test::PhysicsSandboxTwinTestAccess::Definition(
        const PhysicsSandbox &sandbox) noexcept {
    return sandbox.impl_ && sandbox.impl_->loaded ? &sandbox.impl_->definition : nullptr;
}

std::uint32_t twin_test::PhysicsSandboxTwinTestAccess::PrestartMs(
        const PhysicsSandbox &sandbox) noexcept {
    return sandbox.impl_ ? sandbox.impl_->options.prestartDurationMs
                         : StockCountdownMs;
}

namespace {
// The control plan's tick at `cursor` (AdvanceControlPlan's choice between the replacement and the base).
const ReplayControlTick *PlanTickAt(const SandboxControlPlanStorage &plan, std::size_t cursor) noexcept {
    if (!plan.base || cursor >= plan.Size()) return nullptr;
    if (!plan.replacement.empty() && cursor >= plan.replacementBegin &&
        cursor - plan.replacementBegin < plan.replacement.size()) {
        return &plan.replacement[cursor - plan.replacementBegin];
    }
    return &plan.base->ticks[cursor];
}
}  // namespace

bool twin_test::PhysicsSandboxTwinTestAccess::NextTickControls(
        const PhysicsSandbox &sandbox, TickControls *controls) noexcept {
    if (controls == nullptr || !sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->controlPlan) {
        return false;
    }
    const ReplayControlTick *tick =
            PlanTickAt(*sandbox.impl_->controlPlan, sandbox.impl_->cursor);
    if (tick == nullptr) return false;
    *controls = TickControls{tick->controls.lowSpeedGateA,
                             tick->controls.lowSpeedGateB,
                             tick->controls.steering};
    return true;
}

bool twin_test::PhysicsSandboxTwinTestAccess::NextTick(
        const PhysicsSandbox &sandbox, ReplayControlTick *tick) noexcept {
    if (tick == nullptr || !sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->controlPlan) {
        return false;
    }
    const ReplayControlTick *planned =
            PlanTickAt(*sandbox.impl_->controlPlan, sandbox.impl_->cursor);
    if (planned == nullptr) return false;
    *tick = *planned;
    return true;
}

PhysicsSandboxResult<PhysicsSandboxStateView>
twin_test::PhysicsSandboxTwinTestAccess::AdvanceTickWithControls(
        PhysicsSandbox &sandbox, const TickControls &controls) noexcept {
    try {
        auto &impl = sandbox.impl_;
        const ReplayControlTick *planned =
                impl && impl->loaded && impl->controlPlan && impl->session
                ? PlanTickAt(*impl->controlPlan, impl->cursor)
                : nullptr;
        if (planned == nullptr) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidRequest,
                                 "invalid sandbox tick advance"));
        }
        ReplayControlTick tick = *planned;
        tick.controls.lowSpeedGateA = controls.gateA;
        tick.controls.lowSpeedGateB = controls.gateB;
        tick.controls.steering = controls.steering;
        tmnf::simulation::DeterministicExecutionScope deterministicScope;
        if (!deterministicScope.Established()) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 "deterministic execution mode is unavailable"));
        }
        const ReplaySimulationRunResult result =
                impl->session->AdvanceTicks(&tick, 1u, 0u);
        if (result != ReplaySimulationRunResult::Success ||
            !deterministicScope.Restore()) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::SimulationFailed,
                                 "sandbox tick advance failed"));
        }
        ++impl->cursor;
        return impl->ReadView();
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox advance failure"));
    }
}

bool twin_test::PhysicsSandboxTwinTestAccess::ReplaceRuntimeClone(
        PhysicsSandboxState &state,
        const ReplaySimulationInstanceClone &clone) noexcept {
    try {
        if (!state.impl_ || !state.impl_->runtimeClone) {
            return false;
        }
        auto impl = std::make_shared<PhysicsSandboxState::Impl>(*state.impl_);
        impl->runtimeClone =
                std::make_shared<const ReplaySimulationInstanceClone>(clone);
        state = PhysicsSandboxState(std::move(impl));
        return true;
    } catch (...) {
        return false;
    }
}

std::optional<OptimizedCpuStaticSceneFingerprint>
static_scene_test::PhysicsSandboxStaticSceneTestAccess::
        CaptureStaticSceneFingerprint(
                const PhysicsSandbox &sandbox) noexcept {
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session) {
        return std::nullopt;
    }
    return sandbox.impl_->session->
            CaptureOptimizedCpuStaticSceneFingerprintForTesting();
}

PhysicsSandboxResult<PhysicsSandboxStateView>
static_scene_test::PhysicsSandboxStaticSceneTestAccess::RestartAtRaceTick(
        PhysicsSandbox &sandbox,
        std::uint64_t raceTick) noexcept {
    try {
        if (!sandbox.impl_) {
            return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                    SandboxError(PhysicsSandboxErrorCode::InvalidSandbox,
                                 "sandbox is moved-from"));
        }
        return sandbox.impl_->Restart(raceTick);
    } catch (const std::bad_alloc &) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::AllocationFailed,
                             "allocation failed while restarting sandbox"));
    } catch (...) {
        return PhysicsSandboxResult<PhysicsSandboxStateView>::Failure(
                SandboxError(PhysicsSandboxErrorCode::UnexpectedFailure,
                             "unexpected sandbox restart failure"));
    }
}

ReplayCudaVehiclePrefixDifferential
cuda_test::PhysicsSandboxCudaTestAccess::RunVehiclePrefix(
        PhysicsSandbox &sandbox,
        float dt) {
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "sandbox has no loaded CUDA simulation";
        return result;
    }
    return sandbox.impl_->session->
            RunCudaVehiclePrefixDifferentialForTesting(dt);
}

ReplayCudaVehiclePrefixDifferential
cuda_test::PhysicsSandboxCudaTestAccess::RunVehicleForce(
        PhysicsSandbox &sandbox,
        float dt) {
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "sandbox has no loaded CUDA simulation";
        return result;
    }
    tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "deterministic execution mode is unavailable";
        return result;
    }
    ReplayCudaVehiclePrefixDifferential result =
            sandbox.impl_->session->
                    RunCudaVehicleForceDifferentialForTesting(dt);
    if (!scope.Restore()) {
        result.success = false;
        result.diagnostic =
                "deterministic execution restoration failed";
    }
    return result;
}

ReplayCudaVehiclePrefixDifferential
cuda_test::PhysicsSandboxCudaTestAccess::RunCollision(
        PhysicsSandbox &sandbox) {
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "sandbox has no loaded CUDA simulation";
        return result;
    }
    tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "deterministic execution mode is unavailable";
        return result;
    }
    ReplayCudaVehiclePrefixDifferential result =
            sandbox.impl_->session->
                    RunCudaCollisionDifferentialForTesting();
    if (!scope.Restore()) {
        result.success = false;
        result.diagnostic =
                "deterministic execution restoration failed";
    }
    return result;
}

ReplayCudaVehiclePrefixDifferential
cuda_test::PhysicsSandboxCudaTestAccess::RunPhysicsStep(
        PhysicsSandbox &sandbox) {
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "sandbox has no loaded CUDA simulation";
        return result;
    }
    tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "deterministic execution mode is unavailable";
        return result;
    }
    ReplayCudaVehiclePrefixDifferential result =
            sandbox.impl_->session->
                    RunCudaPhysicsStepDifferentialForTesting();
    if (!scope.Restore()) {
        result.success = false;
        result.diagnostic =
                "deterministic execution restoration failed";
    }
    return result;
}

ReplayCudaVehiclePrefixDifferential
cuda_test::PhysicsSandboxCudaTestAccess::RunCollisionSubstep(
        PhysicsSandbox &sandbox,
        float dt) {
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "sandbox has no loaded CUDA simulation";
        return result;
    }
    tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "deterministic execution mode is unavailable";
        return result;
    }
    ReplayCudaVehiclePrefixDifferential result =
            sandbox.impl_->session->
                    RunCudaCollisionSubstepDifferentialForTesting(dt);
    if (!scope.Restore()) {
        result.success = false;
        result.diagnostic =
                "deterministic execution restoration failed";
    }
    return result;
}

ReplayCudaVehiclePrefixDifferential
cuda_test::PhysicsSandboxCudaTestAccess::RunPreCollision(
        PhysicsSandbox &sandbox,
        float dt) {
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "sandbox has no loaded CUDA simulation";
        return result;
    }
    tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "deterministic execution mode is unavailable";
        return result;
    }
    ReplayCudaVehiclePrefixDifferential result =
            sandbox.impl_->session->
                    RunCudaPreCollisionDifferentialForTesting(dt);
    if (!scope.Restore()) {
        result.success = false;
        result.diagnostic =
                "deterministic execution restoration failed";
    }
    return result;
}

ReplayCudaVehiclePrefixDifferential
cuda_test::PhysicsSandboxCudaTestAccess::RunNextTimelineTick(
        PhysicsSandbox &sandbox) {
    if (!sandbox.impl_ || !sandbox.impl_->loaded ||
        !sandbox.impl_->session ||
        !sandbox.impl_->controlPlan ||
        sandbox.impl_->cursor >=
                sandbox.impl_->controlPlan->Size()) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "sandbox has no next CUDA timeline tick";
        return result;
    }
    tmnf::simulation::DeterministicExecutionScope scope;
    if (!scope.Established()) {
        ReplayCudaVehiclePrefixDifferential result;
        result.diagnostic =
                "deterministic execution mode is unavailable";
        return result;
    }
    ReplayCudaVehiclePrefixDifferential result =
            sandbox.impl_->session->
                    RunCudaTimelineTickDifferentialForTesting(
                            sandbox.impl_->controlPlan->Tick(
                                    sandbox.impl_->cursor));
    if (!scope.Restore()) {
        result.success = false;
        result.diagnostic =
                "deterministic execution restoration failed";
    }
    return result;
}

bool cuda_test::PhysicsSandboxCudaTestAccess::StageNextTimelinePrefix(
        PhysicsSandbox &sandbox) {
    return sandbox.impl_ && sandbox.impl_->loaded &&
            sandbox.impl_->session &&
            sandbox.impl_->controlPlan &&
            sandbox.impl_->cursor <
                    sandbox.impl_->controlPlan->Size() &&
            sandbox.impl_->session->
                    StageCudaTimelinePrefixForTesting(
                            sandbox.impl_->controlPlan->Tick(
                                    sandbox.impl_->cursor));
}

bool cuda_test::PhysicsSandboxCudaTestAccess::StageCollisionSubstep(
        PhysicsSandbox &sandbox,
        float dt) {
    return sandbox.impl_ && sandbox.impl_->loaded &&
            sandbox.impl_->session &&
            sandbox.impl_->session->
                    StageCollisionSubstepForTesting(dt);
}

bool cuda_test::PhysicsSandboxCudaTestAccess::StagePreCollision(
        PhysicsSandbox &sandbox,
        float dt) {
    return sandbox.impl_ && sandbox.impl_->loaded &&
            sandbox.impl_->session &&
            sandbox.impl_->session->
                    StageCudaPreCollisionForTesting(dt);
}

std::string cuda_test::PhysicsSandboxCudaTestAccess::Diagnostic(
        const PhysicsSandbox &sandbox) {
    if (!sandbox.impl_ || !sandbox.impl_->session) {
        return "sandbox has no simulation session";
    }
    return sandbox.impl_->session->CudaInitializationDiagnostic();
}

}  // namespace experimental

bool IsNormalizedAssetIdentifier(std::string_view identifier) noexcept {
    if (identifier.empty() || identifier.front() == '/' ||
        identifier.back() == '/' ||
        identifier.find('\\') != std::string_view::npos ||
        identifier.find('\0') != std::string_view::npos) {
        return false;
    }
    const bool asciiDrivePrefix = identifier.size() >= 2u &&
            ((identifier[0] >= 'A' && identifier[0] <= 'Z') ||
             (identifier[0] >= 'a' && identifier[0] <= 'z')) &&
            identifier[1] == ':';
    if (asciiDrivePrefix) {
        return false;
    }
    std::size_t start = 0u;
    while (start < identifier.size()) {
        const std::size_t end = identifier.find('/', start);
        const std::size_t count =
                (end == std::string_view::npos ? identifier.size() : end) - start;
        if (count == 0u ||
            (count == 1u && identifier[start] == '.') ||
            (count == 2u && identifier[start] == '.' &&
             identifier[start + 1u] == '.')) {
            return false;
        }
        if (end == std::string_view::npos) {
            break;
        }
        start = end + 1u;
    }
    return true;
}

AssetSource::AssetSource(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
AssetSource::AssetSource(AssetSource &&) noexcept = default;
AssetSource &AssetSource::operator=(AssetSource &&) noexcept = default;
AssetSource::~AssetSource() = default;

Result<AssetSource> CreateAssetSource(
        AssetProvider provider,
        CustomBlockProvider customBlocks,
        MapFileProvider mapFiles,
        BlockTextureCheck blockTextures) noexcept {
    try {
        if (!provider) {
            return Result<AssetSource>::Failure(MakeError(
                    ValidationErrorCategory::InvalidInput,
                    ValidationErrorCode::InvalidArgument,
                    ValidationStage::ContextCreation,
                    ValidationFailureReason::InvalidAssetProvider,
                    {},
                    "asset provider is empty"));
        }
        return Result<AssetSource>::Success(AssetSource(
                std::make_unique<AssetSource::Impl>(AssetProviders{
                        std::move(provider), std::move(customBlocks),
                        std::move(mapFiles), std::move(blockTextures)})));
    } catch (const std::bad_alloc &) {
        return Result<AssetSource>::Failure(AllocationError(
                ValidationStage::ContextCreation, {},
                "allocation failed while creating asset source"));
    } catch (...) {
        return Result<AssetSource>::Failure(MakeError(
                ValidationErrorCategory::Internal,
                ValidationErrorCode::UnexpectedFailure,
                ValidationStage::ContextCreation,
                ValidationFailureReason::UnexpectedFailure,
                {},
                "unexpected asset source creation failure"));
    }
}

ValidationContext::ValidationContext(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
ValidationContext::ValidationContext(ValidationContext &&) noexcept = default;
ValidationContext &ValidationContext::operator=(ValidationContext &&) noexcept =
        default;
ValidationContext::~ValidationContext() = default;

Result<ValidationContext> CreateValidationContext(
        AssetSource source) noexcept {
    try {
        if (source.impl_ == nullptr || !source.impl_->providers.files) {
            return Result<ValidationContext>::Failure(MakeError(
                    ValidationErrorCategory::InvalidInput,
                    ValidationErrorCode::AssetSourceUnavailable,
                    ValidationStage::ContextCreation,
                    ValidationFailureReason::InvalidAssetSource,
                    {},
                    "asset source is moved-from or invalid"));
        }
        AssetProviders providers = std::move(source.impl_->providers);
        source.impl_.reset();
        return Result<ValidationContext>::Success(ValidationContext(
                std::make_unique<ValidationContext::Impl>(
                        std::move(providers))));
    } catch (const std::bad_alloc &) {
        return Result<ValidationContext>::Failure(AllocationError(
                ValidationStage::ContextCreation, {},
                "allocation failed while creating validation context"));
    } catch (...) {
        return Result<ValidationContext>::Failure(MakeError(
                ValidationErrorCategory::Internal,
                ValidationErrorCode::UnexpectedFailure,
                ValidationStage::ContextCreation,
                ValidationFailureReason::UnexpectedFailure,
                {},
                "unexpected validation context creation failure"));
    }
}

Result<ValidationReport> ValidateReplay(
        ValidationContext &context,
        ByteView replayBytes,
        const ReplayIdentity &identity,
        const ValidationOptions &options) noexcept {
    try {
        const ValidationOptions immutableOptions = options;
        if (context.impl_ == nullptr || !context.impl_->state.provider) {
            return Result<ValidationReport>::Failure(MakeError(
                    ValidationErrorCategory::InvalidInput,
                    ValidationErrorCode::InvalidArgument,
                    ValidationStage::ContextCreation,
                    ValidationFailureReason::InvalidValidationContext,
                    identity,
                    "validation context is moved-from or invalid"));
        }
        if (!replayBytes.IsValid() || replayBytes.size == 0u ||
            identity.name.empty() || immutableOptions.requestedSamples == 0u ||
            immutableOptions.controlTickMs == 0u ||
            immutableOptions.validationPrestartMs == 0u ||
            !simulation::IsSimulationBackendSupported(
                    immutableOptions.backend)) {
            return Result<ValidationReport>::Failure(MakeError(
                    ValidationErrorCategory::InvalidInput,
                    ValidationErrorCode::InvalidArgument,
                    ValidationStage::ContextCreation,
                    ValidationFailureReason::InvalidValidationRequest,
                    identity,
                    "invalid replay validation request"));
        }
        if (immutableOptions.backend == SimulationBackend::Batched) {
            std::vector<ReplayValidationRequest> requests;
            requests.push_back({replayBytes, identity});
            Result<ReplayBatchReport> batch = ValidateReplayBatch(
                    context, requests, immutableOptions);
            if (!batch) {
                return Result<ValidationReport>::Failure(
                        std::move(batch).Error());
            }
            ReplayBatchReport report = std::move(batch).Value();
            if (report.attempts.size() != 1u) {
                return Result<ValidationReport>::Failure(MakeError(
                        ValidationErrorCategory::Internal,
                        ValidationErrorCode::UnexpectedFailure,
                        ValidationStage::ValidationEvaluation,
                        ValidationFailureReason::UnexpectedFailure,
                        identity,
                        "batched backend returned an invalid result count"));
            }
            return std::move(report.attempts.front());
        }

        tmnf::simulation::DeterministicExecutionScope deterministicScope;
        if (!deterministicScope.Established()) {
            return Result<ValidationReport>::Failure(MakeError(
                    ValidationErrorCategory::Simulation,
                    ValidationErrorCode::DeterministicExecutionUnavailable,
                    ValidationStage::SimulationStartup,
                    ValidationFailureReason::DeterministicExecutionUnavailable,
                    identity,
                    "deterministic execution mode unavailable"));
        }

        Result<ValidationReport> result = RunReplayValidation(
                context.impl_->state, replayBytes, identity,
                immutableOptions);
        if (!deterministicScope.Restore()) {
            return Result<ValidationReport>::Failure(MakeError(
                    ValidationErrorCategory::Simulation,
                    ValidationErrorCode::DeterministicExecutionUnavailable,
                    ValidationStage::SimulationStep,
                    ValidationFailureReason::DeterministicStateRestoreFailed,
                    identity,
                    "deterministic execution state could not be restored"));
        }
        return result;
    } catch (const std::bad_alloc &) {
        return Result<ValidationReport>::Failure(AllocationError(
                ValidationStage::ValidationEvaluation,
                identity,
                "allocation failed during replay validation"));
    } catch (...) {
        return Result<ValidationReport>::Failure(MakeError(
                ValidationErrorCategory::Internal,
                ValidationErrorCode::UnexpectedFailure,
                ValidationStage::ValidationEvaluation,
                ValidationFailureReason::UnexpectedFailure,
                identity,
                "unexpected replay validation failure"));
    }
}

Result<ReplayBatchReport> ValidateReplayBatch(
        ValidationContext &context,
        const std::vector<ReplayValidationRequest> &requests,
        const ValidationOptions &options) noexcept {
    try {
        if (context.impl_ == nullptr || !context.impl_->state.provider) {
            return Result<ReplayBatchReport>::Failure(MakeError(
                    ValidationErrorCategory::InvalidInput,
                    ValidationErrorCode::InvalidArgument,
                    ValidationStage::ContextCreation,
                    ValidationFailureReason::InvalidValidationContext,
                    {},
                    "validation context is moved-from or invalid"));
        }
        if (requests.empty() || options.requestedSamples == 0u ||
            options.controlTickMs == 0u ||
            options.validationPrestartMs == 0u ||
            !simulation::IsSimulationBackendSupported(options.backend)) {
            return Result<ReplayBatchReport>::Failure(MakeError(
                    ValidationErrorCategory::InvalidInput,
                    ValidationErrorCode::InvalidArgument,
                    ValidationStage::ContextCreation,
                    ValidationFailureReason::InvalidValidationRequest,
                    {},
                    "invalid replay batch request"));
        }

        ValidationOptions leafOptions = options;
        leafOptions.backend = simulation::ResolveLeafBackend(options.backend);
        ReplayBatchReport report;
        report.attempts.reserve(requests.size());
        simulation::ExecuteBatched(
                requests.size(),
                [&](std::size_t index) {
                    const ReplayValidationRequest &request = requests[index];
                    report.attempts.push_back(ValidateReplay(
                            context,
                            request.replayBytes,
                            request.identity,
                            leafOptions));
                });
        return Result<ReplayBatchReport>::Success(std::move(report));
    } catch (const std::bad_alloc &) {
        return Result<ReplayBatchReport>::Failure(AllocationError(
                ValidationStage::ValidationEvaluation,
                {},
                "allocation failed during replay batch validation"));
    } catch (...) {
        return Result<ReplayBatchReport>::Failure(MakeError(
                ValidationErrorCategory::Internal,
                ValidationErrorCode::UnexpectedFailure,
                ValidationStage::ValidationEvaluation,
                ValidationFailureReason::UnexpectedFailure,
                {},
                "unexpected replay batch validation failure"));
    }
}

#if !FOREVERVALIDATOR_HAS_HIP
void UseStrongestHipDevice() noexcept {}
#endif

}  // namespace forevervalidator
