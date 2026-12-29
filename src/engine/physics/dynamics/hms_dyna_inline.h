#pragma once

// The small functions of CHmsDyna, inline: they run many times per substep.
// Included by hms_dyna.h.

#include "engine/physics/dynamics/hms_dyna.h"

inline float HmsDynaSubtractProducts(float a, float b, float c, float d) {
    return (a * b - c * d);
}

inline float CHmsDyna::InverseMass(void) const {
    return 1.0f / dynaParams.mass;
}

inline int CHmsDyna::UsesFullAngularDynamics(void) const {
    return dynamicType == EDynamicType_FullAngularDynamics;
}

inline int CHmsDyna::UsesAngularIntegration(void) const {
    return dynamicType != EDynamicType_LinearOnly;
}

inline int CHmsDyna::IsKinematicOrFrozen(void) const {
    return dynamicType == EDynamicType_Frozen;
}

inline void CHmsDyna::Activate(void) {
    if (!isDynamicActive) {
        isDynamicActive = true;
    }
}

inline GmVec3 CHmsDyna::WorldCenterOfMass(const CHmsStateDyna &state) const {
    GmVec3 out;
    GmIso4 stateLocation;
    stateLocation.Set(state.rotation, state.position);
    out.SetMult(dynaParams.localCenterOfMass, stateLocation);
    return out;
}

inline GmVec3 CHmsDyna::WorldCenterOfMassForAddForceAtPoint(
        const CHmsStateDyna &state) const {
    const GmVec3 *com = &dynaParams.localCenterOfMass;
    GmVec3 out = {
        (
                state.rotation.Element(GmAxis::X, GmAxis::Y) * com->y +
                state.rotation.Element(GmAxis::X, GmAxis::X) * com->x +
                state.rotation.Element(GmAxis::X, GmAxis::Z) * com->z +
                state.position.x),
        (
                state.rotation.Element(GmAxis::Y, GmAxis::Y) * com->y +
                state.rotation.Element(GmAxis::Y, GmAxis::X) * com->x +
                state.rotation.Element(GmAxis::Y, GmAxis::Z) * com->z +
                state.position.y),
        (
                state.rotation.Element(GmAxis::Z, GmAxis::Y) * com->y +
                state.rotation.Element(GmAxis::Z, GmAxis::X) * com->x +
                state.rotation.Element(GmAxis::Z, GmAxis::Z) * com->z +
                state.position.z),
    };
    return out;
}

inline void CHmsDyna::ApplyReplacement(
        const GmVec3 &replacement) {
    CHmsDyna *dyna = this;
    CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    state->position.x = (state->position.x + replacement.x);
    state->position.y = (replacement.y + state->position.y);
    state->position.z = (replacement.z + state->position.z);
}

inline void CHmsDyna::SetForce(const GmVec3 &force) {
    CHmsDyna *dyna = this;
    CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    state->force.x = (force.x);
    state->force.y = (force.y);
    state->force.z = (force.z);
}

inline void CHmsDyna::SetTorque(const GmVec3 &torque) {
    CHmsDyna *dyna = this;
    CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    state->torque.x = (torque.x);
    state->torque.y = (torque.y);
    state->torque.z = (torque.z);
}

inline void CHmsDyna::AddForce(
        const GmVec3 &force,
        const GmVec3 &point) {
    CHmsDyna *dyna = this;
    CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    // Accumulate force, then add the lever-arm torque at the application point.
    state->force.x = (force.x + state->force.x);
    state->force.y = (state->force.y + force.y);
    state->force.z = (state->force.z + force.z);

    GmVec3 center = dyna->WorldCenterOfMassForAddForceAtPoint(*state);
    const float rx = (point.x - center.x);
    const float ry = (point.y - center.y);
    const float rz = (point.z - center.z);
    const float torqueX = HmsDynaSubtractProducts(ry, force.z, rz, force.y);
    const float torqueY = HmsDynaSubtractProducts(rz, force.x, rx, force.z);
    const float torqueZ = HmsDynaSubtractProducts(rx, force.y, ry, force.x);
    state->torque.x = (state->torque.x + torqueX);
    state->torque.y = (state->torque.y + torqueY);
    state->torque.z = (state->torque.z + torqueZ);
}

inline void CHmsDyna::AddForce(const GmVec3 &force) {
    CHmsDyna *dyna = this;
    CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    state->force.x = (state->force.x + force.x);
    state->force.y = (force.y + state->force.y);
    state->force.z = (force.z + state->force.z);
}

inline void CHmsDyna::GetForce(GmVec3 &out) const {
    const CHmsDyna *dyna = this;
    const CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    out.x = (state->force.x);
    out.y = (state->force.y);
    out.z = (state->force.z);
}

inline void CHmsDyna::AddTorque(const GmVec3 &torque) {
    CHmsDyna *dyna = this;
    CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    state->torque.x = (state->torque.x + torque.x);
    state->torque.y = (torque.y + state->torque.y);
    state->torque.z = (torque.z + state->torque.z);
}

inline void CHmsDyna::GetSpeed(
        const GmVec3 &point,
        GmVec3 &out) const {
    const CHmsDyna *dyna = this;
    const CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    if (dyna->IsKinematicOrFrozen()) {
        out = GmVec3::Zero();
        return;
    }

    out.x = (state->linearSpeed.x);
    out.y = (state->linearSpeed.y);
    out.z = (state->linearSpeed.z);
    if (dyna->UsesFullAngularDynamics()) {
        GmVec3 center;
        GmIso4 stateLocation;
        stateLocation.Set(
                state->rotation,
                state->position);
        center.SetMult(dyna->dynaParams.localCenterOfMass, stateLocation);
        const float rx = (point.x - center.x);
        const float ry = (point.y - center.y);
        const float rz = (point.z - center.z);
        const float speedX = (rz * state->angularSpeed.y -
                                              state->angularSpeed.z * ry);
        const float speedY = (state->angularSpeed.z * rx -
                                              rz * state->angularSpeed.x);
        const float speedZ = (ry * state->angularSpeed.x -
                                              rx * state->angularSpeed.y);
        out.x = (out.x + speedX);
        out.y = (out.y + speedY);
        out.z = (out.z + speedZ);
    }
}

inline void CHmsDyna::GetLinearSpeed(GmVec3 &out) const {
    const CHmsDyna *dyna = this;
    const CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    out.x = (state->linearSpeed.x);
    out.y = (state->linearSpeed.y);
    out.z = (state->linearSpeed.z);
}

inline void CHmsDyna::SetLinearSpeed(const GmVec3 &speed) {
    CHmsDyna *dyna = this;
    CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    state->linearSpeed.x = (speed.x);
    state->linearSpeed.y = (speed.y);
    state->linearSpeed.z = (speed.z);
}

inline void CHmsDyna::GetAngularSpeed(GmVec3 &out) const {
    const CHmsDyna *dyna = this;
    const CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    out.x = (state->angularSpeed.x);
    out.y = (state->angularSpeed.y);
    out.z = (state->angularSpeed.z);
}

inline void CHmsDyna::SetAngularSpeed(const GmVec3 &speed) {
    CHmsDyna *dyna = this;
    CHmsDyna::CHmsStateDyna *state = &dyna->currentState;
    state->angularSpeed.x = (speed.x);
    state->angularSpeed.y = (speed.y);
    state->angularSpeed.z = (speed.z);
}

inline GmVec3 CHmsDyna::LocalDirectionToWorld(const GmVec3 &local) const {
    const CHmsDyna::CHmsStateDyna *state = &currentState;
    const GmMat3 *rot = &state->rotation;
    // dot product and rounds only the final component before AddForce/AddTorque.
    GmVec3 world = {
        (
                rot->Element(GmAxis::X, GmAxis::Y) * local.y +
                rot->Element(GmAxis::X, GmAxis::X) * local.x +
                rot->Element(GmAxis::X, GmAxis::Z) * local.z),
        (
                rot->Element(GmAxis::Y, GmAxis::X) * local.x +
                rot->Element(GmAxis::Y, GmAxis::Y) * local.y +
                rot->Element(GmAxis::Y, GmAxis::Z) * local.z),
        (
                rot->Element(GmAxis::Z, GmAxis::X) * local.x +
                rot->Element(GmAxis::Z, GmAxis::Y) * local.y +
                rot->Element(GmAxis::Z, GmAxis::Z) * local.z),
    };
    return world;
}

inline GmVec3 CHmsDyna::LocalPointToWorld(const GmVec3 &local) const {
    const CHmsDyna::CHmsStateDyna *state = &currentState;
    const GmMat3 *rot = &state->rotation;
    // position term before the single component rounds.
    GmVec3 world = {
        (
                rot->Element(GmAxis::X, GmAxis::Y) * local.y +
                rot->Element(GmAxis::X, GmAxis::X) * local.x +
                rot->Element(GmAxis::X, GmAxis::Z) * local.z +
                state->position.x),
        (
                rot->Element(GmAxis::Y, GmAxis::Y) * local.y +
                rot->Element(GmAxis::Y, GmAxis::X) * local.x +
                rot->Element(GmAxis::Y, GmAxis::Z) * local.z +
                state->position.y),
        (
                rot->Element(GmAxis::Z, GmAxis::Y) * local.y +
                rot->Element(GmAxis::Z, GmAxis::X) * local.x +
                rot->Element(GmAxis::Z, GmAxis::Z) * local.z +
                state->position.z),
    };
    return world;
}

inline void CHmsDyna::WorldDirectionToLocal(GmVec3 &world) const {
    world.MultTranspose(currentState.rotation);
}

inline void CHmsDyna::AddLocalForce(
        const GmVec3 &localForce,
        const GmVec3 &localPoint) {
    CHmsDyna *dyna = this;
    GmVec3 force = dyna->LocalDirectionToWorld(localForce);
    GmVec3 point = dyna->LocalPointToWorld(localPoint);
    dyna->AddForce(force, point);
}

inline void CHmsDyna::AddLocalForce(const GmVec3 &localForce) {
    CHmsDyna *dyna = this;
    GmVec3 force = dyna->LocalDirectionToWorld(localForce);
    dyna->AddForce(force);
}

inline void CHmsDyna::GetLocalForce(GmVec3 &out) const {
    const CHmsDyna *dyna = this;
    dyna->GetForce(out);
    dyna->WorldDirectionToLocal(out);
}

inline void CHmsDyna::AddLocalTorque(const GmVec3 &localTorque) {
    CHmsDyna *dyna = this;
    GmVec3 torque = dyna->LocalDirectionToWorld(localTorque);
    dyna->AddTorque(torque);
}

inline void CHmsDyna::GetLocalLinearSpeed(GmVec3 &out) const {
    const CHmsDyna *dyna = this;
    dyna->GetLinearSpeed(out);
    dyna->WorldDirectionToLocal(out);
}

inline void CHmsDyna::GetLocalAngularSpeed(GmVec3 &out) const {
    const CHmsDyna *dyna = this;
    dyna->GetAngularSpeed(out);
    dyna->WorldDirectionToLocal(out);
}

inline void CHmsDyna::AddReplacement(const GmVec3 &replacement) {
    CHmsDyna *dyna = this;
    dyna->Activate();
    dyna->pendingCollisionReplacements_.push_back(replacement);
}

inline void CHmsDyna::ClearCollisionReplacements(void) {
    pendingCollisionReplacements_.clear();
}
