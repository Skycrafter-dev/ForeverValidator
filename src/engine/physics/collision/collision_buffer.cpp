// Collision contact storage and sphere-contact consolidation.

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>

#include "engine/core/cmw_nod.h"
#include "engine/physics/geometry/geometry_helpers.h"
#include "engine/physics/collision/gm_collision_buffer.h"
#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/physics/world/hms_zone.h"
#include "engine/physics/geometry/physics_tolerances.h"
#include "engine/scene/plug_solid.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/rendering/plug_tree.h"
void CHmsCollisionBuffer::Reset(u32 minimumCapacity) {
    collisions.clear();
    collisions.reserve(minimumCapacity);
}

void CHmsCollisionBuffer::Clear(void) {
    collisions.clear();
}

GmCollision &CHmsCollisionBuffer::GetCollision(unsigned long index) {
    return collisions[index];
}

GmCollision &CHmsCollisionBuffer::AddCollision(void) {
    return AddPhysicalCollision();
}

unsigned long CHmsCollisionBuffer::GetCurrentCount(void) {
    return static_cast<unsigned long>(PhysicalCollisionCount());
}

SHmsPhysicalCollision &CHmsCollisionBuffer::AddPhysicalCollision(void) {
    collisions.emplace_back();
    return collisions.back();
}

void CHmsCollisionBuffer::AddPhysicalCollision(
        const SHmsPhysicalCollision &collision) {
    collisions.push_back(collision);
}

CHmsCollisionBuffer::CHmsCollisionBuffer(void) {
    collisions.reserve(0x32u);
}

CHmsCollisionBuffer::~CHmsCollisionBuffer(void) = default;

SHmsSphereBufferContact::SHmsSphereBufferContact(void) = default;

void SHmsSphereBufferContact::MergeAndAddToCollisions(
        CHmsCollisionBuffer &target) {
    CHmsCollisionBuffer &source = *this;
    const u32 sourceCount = source.PhysicalCollisionCount();
    const u32 firstTargetCollision = target.PhysicalCollisionCount();

    u32 primaryCount = 0u;
    for (u32 sourceIndex = 0; sourceIndex < sourceCount; sourceIndex++) {
        const SHmsPhysicalCollision &collision =
                *source.PhysicalCollisionAtOrNull(sourceIndex);
        if (collision.sphereMergePrimary) {
            target.AddPhysicalCollision(collision);
            primaryCount++;
        }
    }

    for (u32 sourceIndex = 0;
         sourceIndex < sourceCount && primaryCount != sourceCount;
         sourceIndex++) {
        const SHmsPhysicalCollision &collision =
                *source.PhysicalCollisionAtOrNull(sourceIndex);
        if (collision.sphereMergePrimary) {
            continue;
        }

        u32 primaryIndex = 0u;
        for (; primaryIndex < primaryCount; primaryIndex++) {
            const SHmsPhysicalCollision &primary =
                    *target.PhysicalCollisionAtOrNull(
                            firstTargetCollision + primaryIndex);
            if (collision.extraNegated.IsNearlyEqual(primary.extraNegated) ||
                PhysicsTolerance::SphereContactNormalAlignment <
                    collision.impulseNormal.Dot(primary.impulseNormal)) {
                break;
            }
        }

        if (primaryIndex == primaryCount) {
            target.AddPhysicalCollision(collision);
        }
    }

    this->queuedForMerge = false;
    source.Clear();
}
