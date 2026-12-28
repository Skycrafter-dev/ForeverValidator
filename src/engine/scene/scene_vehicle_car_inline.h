#pragma once

// The small functions of CSceneVehicleCar that every step runs, inline.
// Included by scene_vehicle_car_internal.h.

#include "engine/scene/scene_vehicle_car_internal.h"

namespace SceneVehicleCarDynamics {

inline CSceneVehicleCarImpactState
VehicleImpactSeverity(float bucket, float lowThreshold, float highThreshold,
                      CSceneVehicleCarImpactState current) {
  if (!(lowThreshold < bucket)) {
    return current;
  }
  if (highThreshold < bucket) {
    return current < CSceneVehicleCarImpactState_High
               ? CSceneVehicleCarImpactState_High
               : current;
  }
  return current == CSceneVehicleCarImpactState_None
             ? CSceneVehicleCarImpactState_Low
             : current;
}

} // namespace SceneVehicleCarDynamics

inline void CSceneVehicleCar::SSimulationWheel::ClearContactCarryStamp() {
  realTimeState.contactMaterial = EPlugSurfaceMaterialId_Concrete;
}

inline int CSceneVehicleCar::AreAllWheelsAirborne() {
  u32 wheelCount = WheelGetCount();
  for (u32 wheelIndex = 0; wheelIndex < wheelCount; wheelIndex++) {
    CSceneVehicleCar::SSimulationWheel *wheel = &WheelAt(wheelIndex);
    if (wheel->realTimeState.contactPresent) {
      return 0;
    }
  }
  return 1;
}

inline void CSceneVehicleCar::ClampEngineInput() {
  float memory = engine.engineInputMemory;
  float maxInput = engine.engineInputMax;
  float clamped = 0.0f;
  if (!(memory <= 0.0f)) {
    clamped = memory;
    if (!(maxInput > memory)) {
      clamped = maxInput;
    }
  }
  engine.engineInputMemory = clamped;
}

inline void
CSceneVehicleCar::UpdateCurrentSteering(CSceneVehicleCarTuning *tuning,
                                        float dt) {
  if (tuning->steering.slewRate <= 0.0f) {
    controls.currentSteering = controls.steeringControl;
    return;
  }

  float direction = -1.0f;
  if (controls.currentSteering - controls.steeringControl < 0.0f) {
    direction = 1.0f;
  }

  float candidate =
      tuning->steering.slewRate * direction * dt + controls.currentSteering;
  float next = candidate;
  if (controls.steeringControl <= controls.currentSteering) {
    if (controls.steeringControl > candidate) {
      next = controls.steeringControl;
    }
  } else if (controls.steeringControl < candidate) {
    next = controls.steeringControl;
  }

  controls.currentSteering = next;
}

inline void CSceneVehicleCar::UpdateGearDirection(const GmVec3 &linearSpeed) {
  const float gate = SceneVehicleCarDynamics::LowSpeedGateThreshold;
  if (gearedDrive.burnoutPhase != CSceneVehicleCarBurnoutPhase_Inactive) {
    engine.useLowSpeedGateB = false;
    return;
  }

  if (controls.lowSpeedGateB > gate &&
      linearSpeed.z < reverseGearSpeedThreshold &&
      std::fabs(linearSpeed.x) < 2.0f) {
    engine.useLowSpeedGateB = true;
  }
  if (controls.lowSpeedGateA > gate &&
      (linearSpeed.z > 0.0f || std::fabs(linearSpeed.x) > 2.0f)) {
    engine.useLowSpeedGateB = false;
  }
  if (controls.lowSpeedGateA < gate && controls.lowSpeedGateB < gate) {
    if (linearSpeed.z > 0.0f || std::fabs(linearSpeed.z) < 2.0f) {
      engine.useLowSpeedGateB = false;
    } else {
      engine.useLowSpeedGateB = true;
    }
  }
  if (linearSpeed.z > 0.0f && turbo.type != ETurboType_Inactive) {
    engine.useLowSpeedGateB = false;
  }
}

inline void CSceneVehicleCar::UpdateSlipMemory(u32 tick, int slipSeen) {
  if (slipSeen == 0) {
    return;
  }

  slipMemory.lastTick = tick;
  if (!slipMemory.active) {
    slipMemory.startTick = tick;
  }
  slipMemory.elapsedTicks = tick - slipMemory.startTick;
}

inline float CSceneVehicleCar::ComputeSlipAccelerationBlend(
    const CSceneVehicleCarTuning *tuning, u32 tick,
    float accumulatedSideForceLimit, float accumulatedRequestedSideForce) {
  if (tick != slipMemory.lastTick ||
      !(accumulatedSideForceLimit > SceneVehicleCarDynamics::ScalarEpsilon)) {
    return 1.0f;
  }

  float slip = (accumulatedRequestedSideForce - accumulatedSideForceLimit) /
               accumulatedSideForceLimit / tuning->gearedDrive.slipRatioScale;
  return 1.0f - SceneVehicleCarDynamics::ClampZeroOne(slip);
}

inline float CSceneVehicleCar::ComputeSlippingWheelDriveScale(
    const CSceneVehicleCarTuning *tuning) {
  float penalty = 1.0f;
  u32 wheelCount = WheelGetCount();
  for (u32 wheelIndex = 0; wheelIndex < wheelCount; wheelIndex++) {
    CSceneVehicleCar::SSimulationWheel *wheel = &WheelAt(wheelIndex);
    if (wheel->realTimeState.slipping) {
      penalty *= tuning->gearedDrive.perSlippingWheelAccelScale;
    }
  }
  return penalty;
}

inline void CSceneVehicleCar::MarkAllWheelsSlipping() {
  u32 wheelCount = WheelGetCount();
  for (u32 wheelIndex = 0; wheelIndex < wheelCount; wheelIndex++) {
    CSceneVehicleCar::SSimulationWheel *wheel = &WheelAt(wheelIndex);
    wheel->realTimeState.slipping = true;
  }
}

inline void
CSceneVehicleCar::UpdateLowSpeedFeedback(CSceneVehicleCarTuning *tuning,
                                         int hasAnyContact) {
  if (hasAnyContact != 0) {
    float gateTerm = -controls.lowSpeedGateB * engine.lowSpeedFeedbackGateScale;
    float frictionTerm = tuning->lowSpeedFrictionMagnitude *
                         engine.lowSpeedFeedbackFrictionScale;
    engine.lowSpeedFeedbackForce = gateTerm - frictionTerm;
  }
}

inline void
CSceneVehicleCar::KillSideSpeedForTaggedContact(CSceneVehicleCarTuning *tuning,
                                                int hasSideSpeedKillContact,
                                                GmVec3 &linearSpeed) {
  if (hasSideSpeedKillContact != 0 &&
      tuning->gearedDrive.lateralForceScale ==
          tuning->gearedDrive.lateralForceScale &&
      0.0f > tuning->gearedDrive.lateralForceScale) {
    linearSpeed.x = 0.0f;
    SetVehicleLinearSpeed(linearSpeed);
  }
}

inline void
CSceneVehicleCar::UpdateImpactStates(CSceneVehicleCarTuning *tuning) {
  contacts.frontWheelImpactState =
      SceneVehicleCarDynamics::VehicleImpactSeverity(
          contacts.frontWheelImpactBucket,
          tuning->contactResponse.wheelImpactFeedbackLowThreshold,
          tuning->contactResponse.wheelImpactFeedbackHighThreshold,
          contacts.frontWheelImpactState);
  contacts.rearWheelImpactState =
      SceneVehicleCarDynamics::VehicleImpactSeverity(
          contacts.rearWheelImpactBucket,
          tuning->contactResponse.wheelImpactFeedbackLowThreshold,
          tuning->contactResponse.wheelImpactFeedbackHighThreshold,
          contacts.rearWheelImpactState);
  contacts.bodyImpactState = SceneVehicleCarDynamics::VehicleImpactSeverity(
      contacts.bodyImpactBucket,
      tuning->contactResponse.bodyImpactFeedbackLowThreshold,
      tuning->contactResponse.bodyImpactFeedbackHighThreshold,
      contacts.bodyImpactState);

  if (contacts.peakRearWheelImpactState < contacts.rearWheelImpactState) {
    contacts.peakRearWheelImpactState = contacts.rearWheelImpactState;
    contacts.peakWheelImpactMaterial = contacts.lastWheelContactMaterial;
  }
  if (contacts.peakFrontWheelImpactState < contacts.frontWheelImpactState) {
    contacts.peakFrontWheelImpactState = contacts.frontWheelImpactState;
    contacts.peakWheelImpactMaterial = contacts.lastWheelContactMaterial;
  }
  if (contacts.peakBodyImpactState < contacts.bodyImpactState) {
    contacts.peakBodyImpactState = contacts.bodyImpactState;
    contacts.peakBodyImpactMaterial = contacts.lastBodyContactMaterial;
  }
}

inline void CSceneVehicleCar::UpdateTurbo(unsigned long tick) {
  const u32 tickValue = static_cast<u32>(tick);
  if (turbo.type != ETurboType_Inactive) {
    if (tickValue > turbo.endTick) {
      turbo.type = ETurboType_Inactive;
    }
    if (turbo.type != ETurboType_Inactive) {
      float elapsed = SceneVehicleCarDynamics::UnsignedTickDelta(
          tickValue, turbo.startTick);
      float duration = SceneVehicleCarDynamics::UnsignedTickDelta(
          turbo.endTick, turbo.startTick);
      turbo.progressRatio = elapsed / duration;
      return;
    }
  }

  turbo.progressRatio = 0.0f;
}

inline void CSceneVehicleCar::UpdateFeedbackSpringAxis(GmSpring<float> &spring,
                                                       float dt,
                                                       float savedForceAxis,
                                                       float savedImpulseAxis,
                                                       int invertDrive) {
  // signed drive, then clamp drive, value, and velocity independently.
  spring.Integrate(dt);

  float unclampedSpringDrive = invertDrive != 0
                                   ? (-savedForceAxis * dt - savedImpulseAxis)
                                   : (savedForceAxis * dt + savedImpulseAxis);
  float springDrive = SceneVehicleCarDynamics::ClampSymmetric(
      unclampedSpringDrive, feedback.springDriveLimit);
  float springDelta =
      (springDrive / feedback.springDriveLimit) * feedback.springVelocityLimit;

  spring.value = SceneVehicleCarDynamics::ClampSymmetric(
      spring.value, feedback.springValueLimit);
  spring.velocity = SceneVehicleCarDynamics::ClampSymmetric(
      (spring.velocity + springDelta), feedback.springVelocityLimit);
}

inline void CSceneVehicleCar::ClearWheelContactScratch() {
  u32 wheelCount = WheelGetCount();
  for (u32 wheelIndex = 0; wheelIndex < wheelCount; wheelIndex++) {
    CSceneVehicleCar::SSimulationWheel *wheel = &WheelAt(wheelIndex);
    wheel->realTimeState.contactPresent = false;
    wheel->realTimeState.contactNormalSampleCount = 0;
    wheel->realTimeState.latestContactPoint = SceneVehicleMath::Zero();
    wheel->realTimeState.accumulatedContactNormal = SceneVehicleMath::Zero();
    wheel->ClearContactCarryStamp();
    wheel->realTimeState.rejectedNormalContact = false;
  }
}

inline void CSceneVehicleCar::ResetPerTickContactFeedback() {
  contacts.frontWheelImpactBucket = 0.0f;
  contacts.bodyContactPresent = false;
  contacts.rearWheelImpactBucket = 0.0f;
  airControl.refreshMemory = false;
  contacts.bodyImpactBucket = 0.0f;
  contacts.lateralSlowDownContactActive = false;
}

inline void
CSceneVehicleCar::SaveAndClearAccumulatedFeedback(GmVec3 &savedForce,
                                                  GmVec3 &savedImpulse) {
  // Feedback consumes the completed force snapshot after the accumulators
  // clear.
  savedImpulse.x = forceAccumulators.impulse.x;
  savedImpulse.y = forceAccumulators.impulse.y;
  savedImpulse.z = forceAccumulators.impulse.z;
  savedForce.x = forceAccumulators.force.x;
  savedForce.y = forceAccumulators.force.y;
  savedForce.z = forceAccumulators.force.z;

  forceAccumulators.force.z = 0.0f;
  forceAccumulators.force.y = 0.0f;
  forceAccumulators.force.x = 0.0f;
  forceAccumulators.impulse.z = 0.0f;
  forceAccumulators.impulse.y = 0.0f;
  forceAccumulators.impulse.x = 0.0f;
}

inline void CSceneVehicleCar::ClampLinearSpeed(GmVec3 &linearSpeed) {
  float capSq = linearSpeedCap * linearSpeedCap;
  float speedXY = linearSpeed.y * linearSpeed.y + linearSpeed.x * linearSpeed.x;
  float speedSq = linearSpeed.z * linearSpeed.z + speedXY;
  if (capSq < speedSq &&
      capSq > SceneVehicleCarDynamics::VectorEpsilonSquared) {
    double capWide = static_cast<double>(linearSpeedCap);
    float speedLen = CIsqrt(speedSq);
    float linearSpeedCapScale = capWide / speedLen;
    linearSpeed.x = linearSpeedCapScale * linearSpeed.x;
    linearSpeed.y = linearSpeed.y * linearSpeedCapScale;
    linearSpeed.z = linearSpeedCapScale * linearSpeed.z;
    SetVehicleLinearSpeed(linearSpeed);
  }
}

inline CSceneVehicleCarTuning *CSceneVehicleCar::ActiveTuningOrNull(void) const {
  CSceneVehicleTunings *container = Tunings();
  return container != nullptr ? container->ActiveTuning() : nullptr;
}
