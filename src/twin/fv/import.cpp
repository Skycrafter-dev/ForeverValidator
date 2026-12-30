// Twin FV adapter: FV runtime clone -> TwinState (import.h).
#include "import.h"

#include <cstring>
#include <map>
#include <utility>
#include <vector>

#include "src/twin/common/twin_fv_state.h"
#include "twin_api_internal.h"
#include "twin_world_packs.h"

namespace tw::fv {

namespace {

// harness state words: name -> (offset, count), in StateFields() order (A's WordIndex)
const std::map<std::string, std::pair<std::uint32_t, std::uint32_t>> &WordIndex() {
    static const std::map<std::string, std::pair<std::uint32_t, std::uint32_t>> index = [] {
        std::map<std::string, std::pair<std::uint32_t, std::uint32_t>> at;
        std::uint32_t off = 0u;
        for (const auto &f : twin_fv::StateFields()) {
            at[f.name] = {off, f.count};
            off += f.count;
        }
        return at;
    }();
    return index;
}

// The car of the map's clips that a clone has: its setup, with the body and the engine's limit that it has right now.
std::size_t CarOfClone(const TwinWorldPacks &packs, const ReplaySimulationInstanceClone &clone) {
    if (packs.clipCars.size() == 1u) return 0u;
    const auto &body = clone.runtime.body.dynaParams;
    // the car models that wait for a trigger to bring them back: as they were left
    const auto &parked = clone.runtime.vehicle.parkedSetups;
    const auto sameLeft = [&](std::size_t car) {
        if (packs.clipCarModels.empty()) return true;
        for (std::size_t model = 0u; model < packs.clipCarModelCount; ++model) {
            if (model == packs.clipCarModels[car]) continue;
            if (parked[model] >= packs.clipSetupsLeftAs.size() ||
                packs.clipCarOrigins[car].left[model] != packs.clipSetupsLeftAs[parked[model]])
                return false;
        }
        return true;
    };
    std::size_t car = 0u;
    for (; car < packs.clipCars.size(); ++car) {
        const tw::model::CarForceConsts &k = packs.clipCars[car];
        if (packs.clipCarOrigins[car].setup == clone.runtime.vehicle.raceClips.setup && k.mass == body.mass &&
            k.com[0] == body.localCenterOfMass.x && k.com[1] == body.localCenterOfMass.y &&
            k.com[2] == body.localCenterOfMass.z && k.inertiaInvBody[0] == body.bodyInertiaLike.basisX.x &&
            k.inertiaInvBody[1] == body.bodyInertiaLike.basisY.y && k.inertiaInvBody[2] == body.bodyInertiaLike.basisZ.z &&
            k.engine.rpmMax == clone.runtime.vehicle.car.engine.engineInputMax && sameLeft(car))
            break;
    }
    return car;
}

}  // namespace

void SetSolidFeedback(const tw::model::CarForceConsts &car, tw::model::TwGoldenContext *context) {
    std::memcpy(&context->fsGroundedBits, &car.fsGrounded, 4u);     // bodyAirResponse.groundedSolidFeedback1
    context->ldsGroundedBits = 0u;                                  // grounded linear damping scale is 0 (M1 TwCarPack)
    std::memcpy(&context->fsAirborneBits, &car.fsAirborne, 4u);     // airborneSolidFeedback1
    std::memcpy(&context->ldsAirborneBits, &car.ldsAirborne, 4u);   // airborneSolidFeedback0
}

bool ImportFvClone(const ReplaySimulationInstanceClone &clone, const tw::model::TwGoldenContext &context,
                   tw::model::TwinState *out, std::string *diag) {
    if (out == nullptr) return false;
    std::vector<std::uint32_t> words(twin_fv::StateWordCount());
    twin_fv::ExtractState(clone, words.data());
    const auto &index = WordIndex();
    const tw::model::TwGoldenError e = tw::model::ImportGolden(
            [&](const char *name) -> tw::model::TwGoldenWords {
                const auto it = index.find(name);
                if (it == index.end()) return {};
                return {words.data() + it->second.first, it->second.second};
            },
            context, out);
    if (e.status != tw::model::TwGoldenStatus::Ok) {
        if (diag)
            *diag = std::string("twin import: ") + tw::model::TwGoldenStatusName(e.status) + " (" + e.field + ")";
        return false;
    }
    return true;
}

bool ImportFvClone(const forevervalidator::experimental::twin::TwinWorld &world,
                   const ReplaySimulationInstanceClone &clone, tw::model::TwinState *out,
                   std::string *diag) {
    const auto &packs = world.Internal().packs;
    if (!packs) {
        if (diag) *diag = "twin import: the world has no compiled packs";
        return false;
    }
    const auto &vehicle = clone.runtime.vehicle;
    if (packs->clipCars.empty()) return ImportFvClone(clone, packs->golden, out, diag);
    const std::size_t setup = CarOfClone(*packs, clone);
    if (setup >= packs->clipCars.size()) {
        if (diag) *diag = "twin import: no such car";
        return false;
    }
    // right after a clip the body may still have the force scale and damping of the car before
    tw::model::TwGoldenContext context = packs->golden;
    std::size_t body = setup;
    SetSolidFeedback(packs->clipCars[body], &context);
    if (!ImportFvClone(clone, context, out, diag)) {
        for (body = 0u; body < packs->clipCars.size(); ++body) {
            SetSolidFeedback(packs->clipCars[body], &context);
            if (ImportFvClone(clone, context, out, nullptr)) break;
        }
        if (body == packs->clipCars.size()) return false;
    }
    RaceClipProgress progress = vehicle.raceClips;
    progress.setup = static_cast<std::uint32_t>(setup);
    // (moreSlots: one setup and no clips, the slots are there)
    if (!packs->race.moreSlots) tw::model::SetProgress(packs->clips, out->raceClips, progress);
    if (body != setup) {
        out->raceClips.oldSetup = static_cast<std::uint16_t>(body);
        out->groundedPrev = static_cast<std::uint8_t>(out->groundedPrev | tw::model::kOldFeedback);
    }
    if (vehicle.missesControls)
        out->groundedPrev = static_cast<std::uint8_t>(out->groundedPrev | tw::model::kMissesControls);
    const tw::model::CarForceConsts &car = packs->clipCars[setup];
    const auto &radius = vehicle.car.radiusSteering;
    if (vehicle.car.gearedDrive.burnoutPhase != CSceneVehicleCarBurnoutPhase_CircularDrift &&
        (radius.phase != CSceneVehicleCarRadiusSteeringPhase_Idle || (car.changes & tw::model::kCarSlipMemory) != 0u)) {
        const auto &slip = vehicle.car.slipMemory;
        std::int32_t bits = radius.phase == CSceneVehicleCarRadiusSteeringPhase_DirectInput         ? tw::model::kOlderDirect
                            : radius.phase == CSceneVehicleCarRadiusSteeringPhase_CapturedSlipAngle ? tw::model::kOlderCaptured
                                                                                                    : 0;
        if (radius.previousSteerSign != 0.0f)
            bits |= radius.previousSteerSign > 0.0f ? tw::model::kOlderRight : tw::model::kOlderLeft;
        if (slip.steeringMemorySlip) bits |= tw::model::kOlderSteerSlip;
        tw::model::SetOlderMemory(*out, bits, radius.steerAngle, slip.startTick, slip.elapsedTicks, slip.steeringMemoryTick);
    }
    const GmVec3 &pull = vehicle.gravity;
    if ((car.changes & tw::model::kCarMagnets) != 0u &&
        (pull.x != car.gravity[0] || pull.y != car.gravity[1] || pull.z != car.gravity[2])) {
        const GmVec3 &up = clone.runtime.body.writeState.rotation.basisY;
        const float strength = pull.x * pull.x + pull.y * pull.y + pull.z * pull.z;
        out->magnetPull = tw::model::PackPull({up.x, up.y, up.z}, strength < 99.99f || strength > 100.01f);
    }
    out->raceClips.raceStarted = vehicle.raceStartTimeMs.has_value() ? 1u : 0u;
    if (packs->clips.blocks != nullptr) {
        const std::uint32_t clockMs = clone.runtime.world.blockClockMs;
        const std::uint32_t ticks = tw::model::BlockTicksOf(*packs->clips.blocks, clockMs);
        if (ticks >= tw::model::kBlockTicksEnd || tw::model::BlockClockOf(*packs->clips.blocks, ticks) != clockMs) {
            if (diag) *diag = "twin import: the moving blocks' clock (" + std::to_string(clockMs) + " ms) is not one of the race's ticks";
            return false;
        }
        out->raceClips.blockTicks = ticks;
    }
    if (vehicle.raceStartTimeMs.has_value() && *vehicle.raceStartTimeMs != out->trbRouletteOriginMs) {
        if (diag) *diag = "twin import: the race start is not the roulette's origin";
        return false;
    }
    return true;
}

}  // namespace tw::fv
