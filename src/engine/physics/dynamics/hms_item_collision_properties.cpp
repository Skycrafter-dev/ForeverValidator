#include "engine/physics/dynamics/hms_item.h"

constexpr u32 CHmsItemContactInterest_LocalPayloadThreshold = 1u;

u32 CHmsItem::ContactInterestForCollisionResponse(void) const {
    return static_cast<u32>(properties.contactInterest);
}

int CHmsItem::RequestsLocalContactPayloadForCollisionResponse(void) const {
    return ContactInterestForCollisionResponse() >
           CHmsItemContactInterest_LocalPayloadThreshold;
}

CHmsCollisionContactSide
CHmsItem::SHmsCollisionGroupPair::OppositeContactSideForCollisionResponse(
        CHmsCollisionContactSide side) {
    return side == CHmsCollisionContactSide_GroupA ? CHmsCollisionContactSide_GroupB
                                                   : CHmsCollisionContactSide_GroupA;
}
