#pragma once
namespace nearlist {
// Members that the core leaves behind (nobody reads them before the next forces write them, in the general way and in the present kernel too):
// the body's force and torque, the dampers' speeds, x and y of gearedDrive.localSpeed (the older cars' engine alone), slipMemory's start and
// length, and the contact normal of a wheel without a contact (the response begins a new sum with a wheel's first contact). Unkept makes them
// nothing, for comparisons.
template <typename State>
inline void Unkept(State &state) {
    state.body.current.force = {}; state.body.current.torque = {};
    state.vehicle.gearedDrive.localSpeed.x = state.vehicle.gearedDrive.localSpeed.y = 0.0f;
    state.vehicle.slipMemory.startTick = state.vehicle.slipMemory.elapsedTicks = 0u;
    for (auto &wheel : state.vehicle.wheels.values) { wheel.realTime.damperVelocity = 0.0f; if (!wheel.realTime.contactPresent) wheel.realTime.accumulatedContactNormal = {}; }
}
}  // namespace nearlist
