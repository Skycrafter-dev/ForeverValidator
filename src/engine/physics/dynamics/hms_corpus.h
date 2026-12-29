#pragma once

#include <optional>

#include "engine/core/engine_types.h"
#include "engine/core/gm_types.h"
#include "engine/physics/dynamics/scaled_corpus_location.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus_registry.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/physics/dynamics/hms_item.h"
struct CHmsItem;
struct CHmsPhysicalContact;
struct CHmsCorpus;
struct CHmsZone;
struct CPlugTree;
struct SHmsPhysicalCollision;

void Zone_UpdateWaterHeights(CHmsCorpus *corpus);

struct CHmsCorpus {
    CHmsCorpus(void);
    virtual ~CHmsCorpus(void);
    void SetItem(CHmsItem *item);
    CHmsItem *Item(void) const { return item; }
    void SetDynamics(CHmsDyna *newDyna) { dyna = newDyna; }
    CHmsDyna *Dynamics(void) const { return dyna; }
    const GmIso4 &LocalLocation(void) const { return localIso; }
    void RestoreLocalLocation(const GmIso4 &location) noexcept {
        localIso = location;
        if (dyna == nullptr && collisionManagerZone != nullptr) {
            collisionManagerZone->NoteBodiesChanged();
        }
    }
    // How long the forward axis counts for a boost. Not part of the location.
    void SetForwardLength(float length) { forwardLength_ = length; }
    float ForwardLength(void) const { return forwardLength_; }
    // Where its static surfaces go, when that is not its location.
    void SetScaledLocation(const std::optional<ScaledCorpusLocation> &scaled) {
        scaledLocation_ = scaled;
    }
    const std::optional<ScaledCorpusLocation> &ScaledLocation(void) const {
        return scaledLocation_;
    }
    void DetachFromWorld(void);
    CHmsZone *OwningZone(void) const;
    void BindCollisionManagerRegistration(
            CHmsCollisionManagerSZone &managerZone,
            CHmsCollisionManagerSGroup *managerGroup,
            CHmsCorpusId id);
    void ClearCollisionManagerRegistration(
            const CHmsCollisionManagerSZone &managerZone);
    CHmsCollisionManagerSZone *RegisteredCollisionManagerZone(void) const;
    CHmsCollisionManagerSGroup *RegisteredCollisionManagerGroup(void) const;
    void Reset(void);
    virtual const GmIso4 *GetLocation(void) const;
    // The rotation of GetLocation, without a copy.
    const GmMat3 &LocationRotation(void) const {
        return dyna != nullptr ? dyna->WriteState().rotation
                               : localIso.rotation;
    }
    void RefreshFromSolid(void);
    void SetLocation(
            const GmIso4 &location);
    void SetTranslation(
            const GmVec3 &translation);
    void RotateOf(
            const GmMat3 &rotation);
    const GmIso4 *LocationIso(void) const;
    const GmIso4 *VirtualLocationIso(void);
    CPlugTree *CollisionTree(void) const;
    int WaterGetPlaneEqInZone(GmVec4 &plane);
    CHmsCorpusId Id(void) const { return collisionManagerId; }
    int UsesLinearImpulseOnlyForSolveImpulse(void) const;
    GmIso4 LocationForSolveImpulse(void) const;
    GmVec3 CollisionPointVelocityForSolveImpulse(const GmVec3 &point) const;
    void ComputeOwnerForces(float dt);
    int IsExcludedFromInitialForcePass(void) const;
    void NotifyOwnerAfterContacts(void);
    GmIso4 LocationForCollisionResponse(void) const;
    GmVec3 TranslationForCollisionResponse(void) const;
    GmVec3 LocalImpulseNormalForCollisionResponse(
            const SHmsPhysicalCollision *collision,
            GmVec3 *beforeTranspose) const;
    GmVec3 LocalContactPointForCollisionResponse(
            const SHmsPhysicalCollision *collision,
            GmVec3 *beforeTranspose) const;
    int WantsAbsorbContactForCollisionResponse(void) const;
    int RunAbsorbContactForCollisionResponse(CHmsPhysicalContact *contact) const;
    void RunContactHandlerAndApplyReplacementForSolveImpulse(
            CHmsPhysicalContact *contact,
            GmVec3 *worldReplacement,
            GmVec3 *relativeSpeed,
            int sideAContact);
    void ApplyImpulseForSolveImpulse(
            CHmsDyna *targetDyna,
            SHmsPhysicalCollision *collision,
            GmVec3 speedAtPoint,
            float restitution,
            float materialFrictionProduct,
            int sideB);

private:
    GmIso4 localIso{};
    CHmsItem *item = nullptr;
    CHmsDyna *dyna = nullptr;
    CHmsCorpusId collisionManagerId;
    CHmsCollisionManagerSZone *collisionManagerZone = nullptr;
    CHmsCollisionManagerSGroup *collisionManagerGroup = nullptr;
    mutable GmIso4 queriedLocation{};
    CHmsZone *zone_ = nullptr;
    float forwardLength_ = 1.0f;
    std::optional<ScaledCorpusLocation> scaledLocation_;

    friend struct CHmsZone;
};

inline const GmIso4 *CHmsCorpus::LocationIso(void) const {
    if (dyna != 0) {
        queriedLocation.Set(
                dyna->CurrentState().rotation,
                dyna->CurrentState().position);
        return &queriedLocation;
    }
    return &localIso;
}

inline int CHmsCorpus::WantsAbsorbContactForCollisionResponse(void) const {
    return item != nullptr ? item->WantsAbsorbContactCallback() : 0;
}
