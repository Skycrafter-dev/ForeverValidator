#ifndef FOREVERVALIDATOR_PHYSICS_SANDBOX_RUNTIME_TEST_ACCESS_H
#define FOREVERVALIDATOR_PHYSICS_SANDBOX_RUNTIME_TEST_ACCESS_H

#include <memory>

#include <forevervalidator/experimental/physics_sandbox.h>

#include "simulation/runtime/replay_simulation_session.h"

namespace forevervalidator::experimental::runtime_test {

// Internal hook for the tests: reads the runtime clone inside a captured
// sandbox state, builds a state whose clone is replaced (same cursor, inputs
// and compatibility keys), and reaches a loaded sandbox's session. Not part of
// the supported public sandbox API.
struct PhysicsSandboxRuntimeTestAccess {
    static std::shared_ptr<const ReplaySimulationInstanceClone> RuntimeClone(
            const PhysicsSandboxState &state) noexcept;
    static bool ReplaceRuntimeClone(
            PhysicsSandboxState &state,
            const ReplaySimulationInstanceClone &clone) noexcept;
    // The loaded sandbox's session and simulation definition. Null when
    // nothing is loaded.
    static const ReplaySimulationSession *Session(
            const PhysicsSandbox &sandbox) noexcept;
    static const ReplaySimulationDefinition *Definition(
            const PhysicsSandbox &sandbox) noexcept;
};

}  // namespace forevervalidator::experimental::runtime_test

#endif
