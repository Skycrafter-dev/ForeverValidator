// Generated from src/simulation/backends/cuda/cuda_race_scripts_layout.h by tools/hipify_backend.py. Do not edit.
#ifndef FOREVERVALIDATOR_HIP_RACE_SCRIPTS_LAYOUT_H
#define FOREVERVALIDATOR_HIP_RACE_SCRIPTS_LAYOUT_H

#include <cstdint>
#include <vector>

#include "engine/scripts/script_facts.h"
#include "engine/scripts/script_program.h"
#include "simulation/control/replay_control_timeline.h"

// The scripts of a TMUnlimiter 2.0 map (RaceClipPlan::scripts) on a graphics
// card. The packed configuration holds the program; every candidate has a
// piece of memory of its own beside its state.
namespace forevervalidator::simulation {

struct HipStaticConfigurationSection {
    std::uint64_t offset = 0u;
    std::uint32_t count = 0u;
    std::uint32_t stride = 0u;
};

// Where a number of the car's tuning that scripts write is in
// HipVehicleTuning, in the order of ScriptFacts::tuningOffsets.
struct HipScriptTuning {
    enum class Kind : std::uint32_t {
        Unused,  // no simulation reads it
        Word,    // at byte `place`
        Flag,    // a bool there
        Curve,   // the HipTuningCurveId `place`
    };
    Kind kind = Kind::Unused;
    std::uint32_t place = 0u;
};

struct HipPackedRaceScripts {
    // A curve that a script has written may have so many keys.
    static constexpr std::uint32_t MaximumCurveKeys = 256u;
    // So many instructions may an event take (ScriptProgram::longestEvent):
    // one that takes more would hold the card, and the screen it draws, for
    // seconds. The start of the race may be longer, the processor runs it.
    static constexpr std::uint32_t LongestEvent = 4000000u;

    std::uint32_t present = 0u;
    std::uint32_t handlesContacts = 0u;  // ScriptEvent::VehicleCollision
    std::uint32_t mainModule = 0u;
    std::uint32_t globalWords = 0u;
    std::uint32_t memoryWords = 0u;  // the most a race may use
    std::uint32_t stackWords = 0u;
    // The most keys that all curves of one setup have, 0 when scripts write no
    // curve; and how many curves they write.
    std::uint32_t keysOfSetup = 0u;
    std::uint32_t writtenCurves = 0u;
    // The most materials of a car, 0 when scripts write none.
    std::uint32_t materialCount = 0u;
    // The most shapes of a car, 0 when scripts do not change its size.
    std::uint32_t shapeCount = 0u;
    // Some blocks can be moved or lose their collision.
    std::uint32_t changesBlocks = 0u;
    // RaceScriptPlan::looksClosely
    std::uint32_t looksClosely = 0u;
    std::uint32_t frameReads = 0u;  // scripts::CarFrameReads
    scripts::ScriptFacts facts{};

    // Of ScriptImage.
    HipStaticConfigurationSection code{};
    HipStaticConfigurationSection functions{};
    HipStaticConfigurationSection lives{};
    HipStaticConfigurationSection guards{};
    HipStaticConfigurationSection variables{};
    HipStaticConfigurationSection types{};
    HipStaticConfigurationSection classes{};
    HipStaticConfigurationSection members{};
    HipStaticConfigurationSection interfaces{};
    HipStaticConfigurationSection virtualFunctions{};
    HipStaticConfigurationSection modules{};
    HipStaticConfigurationSection initialisers{};
    HipStaticConfigurationSection constants{};
    HipStaticConfigurationSection digest{};
    HipStaticConfigurationSection digestStarts{};
    // Of RaceScriptPlan and RaceClipPlan.
    HipStaticConfigurationSection groups{};
    HipStaticConfigurationSection numberOfPlacement{};
    HipStaticConfigurationSection placementOfNumber{};
    HipStaticConfigurationSection draws{};
    HipStaticConfigurationSection tunings{};  // HipScriptTuning
    HipStaticConfigurationSection ticksWithMoreFrames{};
};

// What of a candidate's scripts lasts from step to step, together with the
// used part of their memory (ReplayVehicleScripts::RuntimeClone).
struct HipRaceScriptState {
    std::uint32_t respawnCount = 0u;
    std::uint32_t stopped = 0u;
    // The memory of the candidate was too small for its scripts: what it did
    // since then means nothing, it has to run again with more.
    std::uint32_t outOfMemory = 0u;
    std::uint32_t reserved = 0u;
};

// Where a candidate's own words are. Behind what lasts comes what each launch
// makes again: the stack and the configuration of the car with the numbers
// that scripts have written.
struct HipRaceScriptPlaces {
    std::uint32_t memoryWords = 0u;  // so much memory the scripts get
    // As much again for a state to go back to, 0 where none is needed.
    std::uint32_t kept = 0u;
    std::uint32_t stack = 0u;
    std::uint32_t car = 0u;
    std::uint32_t keys = 0u;
    std::uint32_t materials = 0u;
    std::uint32_t shapes = 0u;
    // Whether the car and what follows it are those of the candidate as it is
    // (the search core keeps them from turn to turn), and RaceScriptRun::
    // setup, written and materialsWritten then.
    std::uint32_t installed = 0u;
    std::uint32_t words = 0u;  // of a candidate
    std::uint32_t stackWords = 0u;  // so much of the stack has a place

    static constexpr std::uint32_t Memory = sizeof(HipRaceScriptState) / 4u;
};

// ReplayVehicleScripts::RuntimeClone
struct HipCandidateScripts {
    std::vector<std::uint32_t> memory;
    std::uint32_t respawnCount = 0u;
    bool stopped = false;
};

// What a launch gets for the scripts of its candidates, nothing for a map
// without scripts.
struct HipRaceScriptLaunch {
    HipRaceScriptPlaces places{};
    std::uint32_t *words = nullptr;  // `places.words` for each candidate
    const ReplayScriptInputs *inputs = nullptr;  // for each tick
    // Where every candidate of a search starts: PackHipCandidateScripts.
    const std::uint32_t *start = nullptr;
};

// Between a candidate's scripts and the first of its words.
std::vector<std::uint32_t> PackHipCandidateScripts(
        const HipCandidateScripts &scripts);
HipCandidateScripts UnpackHipCandidateScripts(
        const std::vector<std::uint32_t> &words);

// `memoryWords`: at most HipPackedRaceScripts::memoryWords. stackWords: 0 for
// the whole stack.
HipRaceScriptPlaces PlaceHipRaceScripts(const HipPackedRaceScripts &packed,
                                          std::uint32_t memoryWords,
                                          bool keeps,
                                           std::uint32_t stackWords = 0u) noexcept;

}  // namespace forevervalidator::simulation

namespace forevervalidator::simulation::hip::race_scripts {

// Stands where a map with scripts has its RaceScriptRun
// (hip_race_scripts.cuh): the steps of any other map know nothing of them.
struct NoRaceScripts {
    static constexpr bool Runs = false;
};

}  // namespace forevervalidator::simulation::hip::race_scripts

#endif
