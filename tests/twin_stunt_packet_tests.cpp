#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include "engine/core/binary32_math.h"
#include "simulation/backends/cuda/cuda_state_layout.h"
#include "simulation/runtime/replay_stunt_sidecar.h"
#include "twin/api/twin_api_internal.h"
#include "twin/common/twin_stunt_tick.h"
#include "twin/fv/twin_world_build.h"
#include "twin/race/tw_race.h"
#include "validation/api/physics_sandbox_twin_test_access.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace forevervalidator;
using namespace forevervalidator::experimental;
using Access = forevervalidator::experimental::twin_test::PhysicsSandboxTwinTestAccess;
namespace judge = forevervalidator::simulation::stunts;

struct GameMath {
    static float Divide(float a,float b) { return a/b; }
    static float Sqrt(float a) { return CIsqrt(a); }
    static float Atan2(float y,float x) { return CIatan2(y,x); }
};

void Check(bool ok,const char *label) {
    if (!ok) throw std::runtime_error(label);
}

template <class T>
T Require(PhysicsSandboxResult<T> result, const char *what) {
    if (!result) throw std::runtime_error(std::string(what) + ": " + result.Error().diagnostic);
    return std::move(result).Value();
}

bool SameFloat(float a,float b) {
    std::uint32_t x{},y{};
    std::memcpy(&x,&a,sizeof(x)); std::memcpy(&y,&b,sizeof(y));
    return x==y;
}

void ContactPacket() {
    tw::model::TwinState body{};
    body.quat[3]=1.0f;
    body.vel[0]=-9.0f;
    body.vel[2]=16.0f;
    body.inWater=1u;
    tw::stunts::TickInputs inputs;
    inputs.tickTimeMs=2700u;
    inputs.periodMs=10u;
    inputs.inputLastChangeTimeMs[3]=2621u;
    inputs.recordedFinish=true;
    tw::stunts::TickContacts contacts;
    contacts.wheels=2u;
    const auto flat=tw::stunts::MakeSample<GameMath>(body,contacts,inputs);
    Check(flat.tickTimeMs==2700u && flat.inputQueryTimeOffsetMs==10u &&
          flat.inputLastChangeTimeMs[3]==2621u && flat.finishRace && !flat.raceStart &&
          flat.noGroundFrictionGuard && flat.hasWheelContact && !flat.hasBodyContact &&
          flat.forwardSpeed==16.0f && flat.sideSpeed==-9.0f,"incorrect control or body sample");
    contacts.body=1u;
    contacts.bodyNormal[1]=-1.0f;
    const auto roof=tw::stunts::MakeSample<GameMath>(body,contacts,inputs);
    Check(roof.hasBodyContact && roof.bodyContactHorizontalAngle==1.0f &&
          roof.bodyContactVerticalAngle==1.0f,"wrong backwards body normal");
    contacts.bodyNormal[0]=1.0f;
    contacts.bodyNormal[1]=0.0f;
    contacts.bodyNormal[2]=1.0f;
    const auto edge=tw::stunts::MakeSample<GameMath>(body,contacts,inputs);
    Check(edge.bodyContactVerticalAngle==0.5f && edge.bodyContactHorizontalAngle==0.5f,
          "exact contact angle threshold changed");
}

void NativeTrace(const char *packs,const char *replay) {
    const auto length=std::filesystem::file_size(replay);
    Check(length>0u && length<2000000u,"replay size out of bounds");
    AssetBytes bytes(static_cast<std::size_t>(length));
    std::ifstream input(replay,std::ios::binary);
    Check(static_cast<bool>(input.read(reinterpret_cast<char *>(bytes.data()),
                                      static_cast<std::streamsize>(length))), "read replay");
    auto pack=OpenInstalledPackDirectory(packs);
    Check(static_cast<bool>(pack),"open packs");
    PhysicsSandboxOptions options;
    options.backend = SimulationBackend::OptimizedCpu;
    auto sandbox=Require(CreatePhysicsSandbox(std::move(pack).Value(),options),"create");
    auto view=Require(sandbox.LoadReplay({bytes.data(),bytes.size()},{replay}),"open");
    Check(view.mapEnvironment==MapEnvironment::Stadium && view.vehicleModel==VehicleModel::StadiumCar &&
          view.playMode==PlayMode::Stunts && view.stuntsScore && *view.stuntsScore==0u,
          "expected initially zero Stadium Stunts");
    auto captured=Require(sandbox.CaptureState(),"capture exact prefix");
    const auto clone=Access::RuntimeClone(captured);
    const auto *session=Access::Session(sandbox);
    Check(clone && session,"missing runtime");
    std::string diagnostic;
    tw::fv::TwinWorldLabel label;
    label.mapName=Require(sandbox.ReadMapName(),"read map name");
    // Internal commissioning harness only. The public Stunts timeline
    // remains gated; this tests the real native scalar physics adapter.
    const auto world=tw::fv::BuildTwinWorldFromSandbox(sandbox,TwinPolicy::FvSubsteps,
                                                      TwinCollision::Noise,label,&diagnostic);
    if (!world) throw std::runtime_error("native world: "+diagnostic);
    tw::model::TwinState state;
    if (!tw::fv::ImportSandboxState(*world,captured,&state,&diagnostic))
        throw std::runtime_error("native state: "+diagnostic);
    auto cache=twin::internal::NewCollisionCache(world->Internal());
    CTrackManiaRace samePacketOracle;
    samePacketOracle.RestoreRuntimeClone(clone->race);
    simulation::CudaRaceState scoreSeed{};
    Check(simulation::EncodeCudaRaceState(clone->race,&scoreSeed)==
          simulation::CudaStateConversionResult::Success,"seed Stunts");
    judge::CandidateSidecar sidecar;
    std::uint32_t steps=0u, air=0u, wheels=0u, bodyContacts=0u, firstPositive=0u, firstScore=0u;
    const auto end=std::min<std::uint64_t>(view.durationMs,45000u);
    while (view.timeMs<end && !view.raceCompleted) {
        Access::TickControls controls;
        Check(Access::NextTickControls(sandbox,&controls),"recorded control");
        view=Require(sandbox.AdvanceTicks(1),"advance recorded controls");
        const auto replayTick=session->CaptureRuntimeClone();
        Check(replayTick && replayTick->race.replayStuntStateAvailable,"actual control metadata");
        const auto &metadata=replayTick->race.replayStuntState;
        tw::stunts::TickInputs adapted;
        adapted.tickTimeMs=metadata.tickTimeMs;
        adapted.periodMs=metadata.inputQueryTimeOffsetMs;
        adapted.raceStart=metadata.raceStart;
        adapted.recordedFinish=metadata.finishRace;
        for (std::uint32_t i=0u;i<6u;++i) adapted.inputLastChangeTimeMs[i]=metadata.inputLastChangeTimeMs[i];
        if (!steps)
            Check(judge::Resume(sidecar,scoreSeed.stunts,scoreSeed.stuntEvents.count,
                                   adapted.tickTimeMs,adapted.periodMs),"cold chronological seed");
        const float scaled=controls.steering*static_cast<float>(tw::race::kAnalogScale);
        const auto raw=static_cast<std::int32_t>(scaled);
        Check(static_cast<float>(raw)==scaled,"exact received steering");
        auto control=tw::race::TwCtlMake(raw,controls.gateA!=0.0f,controls.gateB!=0.0f);
        if (adapted.raceStart) control |= tw::race::kCtlRaceStartReset | tw::race::kCtlBeginRace;
        tw::step::Events ev{};
        Check(twin::internal::Step(world->Internal(),state,control,&ev,cache.get())==tw::step::Status::Ok &&
              ev.ticks==1u && state.tickMs==adapted.tickTimeMs,"native scalar actual tick");
        const tw::stunts::TickContacts contacts{ev.wheelContacts,ev.bodyContacts,
                {ev.bodyNormalSum[0],ev.bodyNormalSum[1],ev.bodyNormalSum[2]},ev.respawns};
        const auto nativePacket=tw::stunts::MakeSample<GameMath>(state,contacts,adapted);
        Check(judge::Advance<GameMath>(sidecar,nativePacket,contacts.executedRespawns)==
              judge::Status::Success,"native chronology");
        for (std::uint32_t i=0u;i<contacts.executedRespawns;++i)
            samePacketOracle.ApplyReplayStuntRespawnPenalty(nativePacket.tickTimeMs);
        samePacketOracle.SetReplayStuntSimulationState(nativePacket);
        samePacketOracle.UpdateStunts();
        const auto expected=samePacketOracle.CaptureRuntimeClone();
        const auto &score=sidecar.score;
        if (expected.stuntsScore!=score.stuntsScore || expected.stuntEvents.size()!=sidecar.events.count ||
            expected.replayStuntTakeoffTick!=score.stuntTakeoffTick ||
            expected.replayStuntChain!=score.stuntChain ||
            !SameFloat(expected.replayStuntRotation.x,score.stuntRotation.x) ||
            !SameFloat(expected.replayStuntRotation.y,score.stuntRotation.y) ||
            !SameFloat(expected.replayStuntRotation.z,score.stuntRotation.z)) {
            throw std::runtime_error("native committed packet mismatch at "+std::to_string(view.timeMs));
        }
        ++steps;
        if (nativePacket.hasWheelContact) ++wheels;
        if (nativePacket.hasBodyContact) ++bodyContacts;
        if (!nativePacket.hasWheelContact && !nativePacket.hasBodyContact) ++air;
        if (!firstPositive && score.stuntsScore) {
            firstPositive=static_cast<std::uint32_t>(view.timeMs);
            firstScore=score.stuntsScore;
        }
    }
    Check(firstPositive && sidecar.events.count && steps && air && wheels && bodyContacts,
          "native fixture failed to exercise landings and earn a real score");
    std::cout << std::filesystem::path(replay).filename().string() << ": " << steps
              << " real CPU Twin committed ticks, " << wheels << " wheel-contact ticks, "
              << bodyContacts << " body-contact ticks, " << air << " airborne; first Twin "
              << firstScore << " at " << firstPositive << " ms, " << sidecar.events.count
              << " events, live " << sidecar.score.stuntsScore << " at " << view.timeMs
              << " ms, same-packet game scorer agreement\n";
}
}  // namespace

int main(int argc,char **argv) {
    if (argc!=1 && argc<3) return 2;
    try {
        ContactPacket();
        for (int i=2;i<argc;++i) NativeTrace(argv[1],argv[i]);
        std::cout << "Native Twin Stunts packet conventions passed\n";
    } catch (const std::exception &error) {
        std::cerr << "Native Twin Stunts packet: " << error.what() << '\n';
        return 1;
    }
}
