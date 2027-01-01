#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_INTERFACE_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_INTERFACE_H

#include <cstdint>

#include "engine/scripts/script_facts.h"

// What TMUnlimiter 2.0.7 offers to a map's scripts, read from its code.

// X(name, declaration): "type.function(types of the parameters)". Those of
// array<T>, whose parameters have the type T, have their number instead.
#define FOREVERVALIDATOR_SCRIPT_FUNCTIONS(X) \
    X(ObjectAssign, "$obj.opAssign(int)") \
    X(TextCreate, "string.$beh0()") \
    X(TextCreateOfString, "string.$beh0(string)") \
    X(TextEnd, "string.$beh2()") \
    X(TextFind, "string.find(string)") \
    X(TextFindLast, "string.findLast(string)") \
    X(TextSliceInt, "string.slice(int)") \
    X(TextSliceIntInt, "string.slice(int,int)") \
    X(TextRemoveUint, "string.remove(uint)") \
    X(TextRemoveUintUint, "string.remove(uint,uint)") \
    X(TextAddBool, "string.opAdd(bool)") \
    X(TextAddInt8, "string.opAdd(int8)") \
    X(TextAddInt16, "string.opAdd(int16)") \
    X(TextAddInt, "string.opAdd(int)") \
    X(TextAddInt64, "string.opAdd(int64)") \
    X(TextAddUint8, "string.opAdd(uint8)") \
    X(TextAddUint16, "string.opAdd(uint16)") \
    X(TextAddUint, "string.opAdd(uint)") \
    X(TextAddUint64, "string.opAdd(uint64)") \
    X(TextAddFloat, "string.opAdd(float)") \
    X(TextAddDouble, "string.opAdd(double)") \
    X(TextAddString, "string.opAdd(string)") \
    X(TextAddAssignBool, "string.opAddAssign(bool)") \
    X(TextAddAssignInt8, "string.opAddAssign(int8)") \
    X(TextAddAssignInt16, "string.opAddAssign(int16)") \
    X(TextAddAssignInt, "string.opAddAssign(int)") \
    X(TextAddAssignInt64, "string.opAddAssign(int64)") \
    X(TextAddAssignUint8, "string.opAddAssign(uint8)") \
    X(TextAddAssignUint16, "string.opAddAssign(uint16)") \
    X(TextAddAssignUint, "string.opAddAssign(uint)") \
    X(TextAddAssignUint64, "string.opAddAssign(uint64)") \
    X(TextAddAssignFloat, "string.opAddAssign(float)") \
    X(TextAddAssignDouble, "string.opAddAssign(double)") \
    X(TextAddAssignString, "string.opAddAssign(string)") \
    X(TextAssign, "string.opAssign(string)") \
    X(TextEquals, "string.opEquals(string)") \
    X(ListCreate, "array.$beh0/1") \
    X(ListEnd, "array.$beh2/0") \
    X(ListCreateEmpty, "array.$beh0/0") \
    X(ListFill, "array.$list/2") \
    X(ListFillFrom, "array.$list/1") \
    X(ListAdd, "array.add/1") \
    X(ListRemoveAt, "array.removeAt/2") \
    X(ListIndex, "array.opIndex/1") \
    X(ListToString, "array.toString/0") \
    X(ListAssign, "array.opAssign/1") \
    X(ListInsertAt, "array.insertAt/2") \
    X(ListFind, "array.find") \
    X(Nat3Create, "Nat3.$beh0()") \
    X(Nat3CreateOfUint, "Nat3.$beh0(uint)") \
    X(Nat3CreateOfUintUintUint, "Nat3.$beh0(uint,uint,uint)") \
    X(Vec2Create, "Vec2.$beh0()") \
    X(Vec2CreateOfFloat, "Vec2.$beh0(float)") \
    X(Vec2CreateOfFloatFloat, "Vec2.$beh0(float,float)") \
    X(Vec2AddFloat, "Vec2.opAdd(float)") \
    X(Vec2SubFloat, "Vec2.opSub(float)") \
    X(Vec2MulFloat, "Vec2.opMul(float)") \
    X(Vec2DivFloat, "Vec2.opDiv(float)") \
    X(Vec2AddVec2, "Vec2.opAdd(Vec2)") \
    X(Vec2SubVec2, "Vec2.opSub(Vec2)") \
    X(Vec2MulVec2, "Vec2.opMul(Vec2)") \
    X(Vec2DivVec2, "Vec2.opDiv(Vec2)") \
    X(Vec2AddAssignFloat, "Vec2.opAddAssign(float)") \
    X(Vec2SubAssignFloat, "Vec2.opSubAssign(float)") \
    X(Vec2MulAssignFloat, "Vec2.opMulAssign(float)") \
    X(Vec2DivAssignFloat, "Vec2.opDivAssign(float)") \
    X(Vec2AddAssignVec2, "Vec2.opAddAssign(Vec2)") \
    X(Vec2SubAssignVec2, "Vec2.opSubAssign(Vec2)") \
    X(Vec2MulAssignVec2, "Vec2.opMulAssign(Vec2)") \
    X(Vec2DivAssignVec2, "Vec2.opDivAssign(Vec2)") \
    X(Vec2Equals, "Vec2.opEquals(Vec2)") \
    X(Vec2ToString, "Vec2.toString()") \
    X(Vec2Angle, "Vec2.angle(Vec2)") \
    X(Vec2Distance, "Vec2.distance(Vec2)") \
    X(Vec2Dot, "Vec2.dot(Vec2)") \
    X(Vec3Create, "Vec3.$beh0()") \
    X(Vec3CreateOfFloat, "Vec3.$beh0(float)") \
    X(Vec3CreateOfFloatFloatFloat, "Vec3.$beh0(float,float,float)") \
    X(Vec3AddFloat, "Vec3.opAdd(float)") \
    X(Vec3SubFloat, "Vec3.opSub(float)") \
    X(Vec3MulFloat, "Vec3.opMul(float)") \
    X(Vec3DivFloat, "Vec3.opDiv(float)") \
    X(Vec3AddVec3, "Vec3.opAdd(Vec3)") \
    X(Vec3SubVec3, "Vec3.opSub(Vec3)") \
    X(Vec3MulVec3, "Vec3.opMul(Vec3)") \
    X(Vec3DivVec3, "Vec3.opDiv(Vec3)") \
    X(Vec3AddAssignFloat, "Vec3.opAddAssign(float)") \
    X(Vec3SubAssignFloat, "Vec3.opSubAssign(float)") \
    X(Vec3MulAssignFloat, "Vec3.opMulAssign(float)") \
    X(Vec3DivAssignFloat, "Vec3.opDivAssign(float)") \
    X(Vec3AddAssignVec3, "Vec3.opAddAssign(Vec3)") \
    X(Vec3SubAssignVec3, "Vec3.opSubAssign(Vec3)") \
    X(Vec3MulAssignVec3, "Vec3.opMulAssign(Vec3)") \
    X(Vec3DivAssignVec3, "Vec3.opDivAssign(Vec3)") \
    X(Vec3Equals, "Vec3.opEquals(Vec3)") \
    X(Vec3ToString, "Vec3.toString()") \
    X(Vec3Angle, "Vec3.angle(Vec3)") \
    X(Vec3Distance, "Vec3.distance(Vec3)") \
    X(Vec3Dot, "Vec3.dot(Vec3)") \
    X(Vec3MultMat3, "Vec3.mult(Mat3)") \
    X(Vec3MultIso4, "Vec3.mult(Iso4)") \
    X(Mat3Create, "Mat3.$beh0()") \
    X(Mat3Transpose, "Mat3.transpose()") \
    X(Mat3Inverse, "Mat3.inverse()") \
    X(Mat3Mult, "Mat3.mult(Mat3)") \
    X(Mat3LeftMult, "Mat3.leftMult(Mat3)") \
    X(Mat3Set, "Mat3.set(Quat)") \
    X(Mat3SetRotateX, "Mat3.setRotateX(float)") \
    X(Mat3SetRotateY, "Mat3.setRotateY(float)") \
    X(Mat3SetRotateZ, "Mat3.setRotateZ(float)") \
    X(Mat3SetIdentity, "Mat3.setIdentity()") \
    X(Iso4Create, "Iso4.$beh0()") \
    X(Iso4GetUp, "Iso4.getUp(Vec3)") \
    X(Iso4GetDir, "Iso4.getDir(Vec3)") \
    X(Iso4Inverse, "Iso4.inverse()") \
    X(Iso4SetIdentity, "Iso4.setIdentity()") \
    X(Iso4Mult, "Iso4.mult(Iso4)") \
    X(Iso4SetRotateX, "Iso4.setRotateX(float)") \
    X(Iso4SetRotateY, "Iso4.setRotateY(float)") \
    X(Iso4SetRotateZ, "Iso4.setRotateZ(float)") \
    X(QuatCreate, "Quat.$beh0()") \
    X(QuatCreateOfFloatFloatFloatFloat, "Quat.$beh0(float,float,float,float)") \
    X(QuatGetYawPitchRoll, "Quat.getYawPitchRoll(float,float,float)") \
    X(QuatSetYawPitchRoll, "Quat.setYawPitchRoll(float,float,float)") \
    X(QuatMult, "Quat.mult(Quat)") \
    X(QuatSet, "Quat.set(Mat3)") \
    X(ColorCreate, "Color.$beh0()") \
    X(ColorCreateOfFloatFloatFloatFloat, "Color.$beh0(float,float,float,float)") \
    X(ColorGetHsv, "Color.getHsv()") \
    X(ColorGetHsl, "Color.getHsl()") \
    X(ColorSetHsv, "Color.setHsv(Vec3)") \
    X(ColorSetHsl, "Color.setHsl(Vec3)") \
    X(ColorSetByteRgb, "Color.setByteRgb(uint8,uint8,uint8)") \
    X(ColorSetByteRgba, "Color.setByteRgba(uint8,uint8,uint8,uint8)") \
    X(MathAbsInt, "Math.abs(int)") \
    X(MathAbsFloat, "Math.abs(float)") \
    X(MathSin, "Math.sin(float)") \
    X(MathAsin, "Math.asin(float)") \
    X(MathCos, "Math.cos(float)") \
    X(MathAcos, "Math.acos(float)") \
    X(MathTan, "Math.tan(float)") \
    X(MathAtan, "Math.atan(float)") \
    X(MathAtan2, "Math.atan2(float,float)") \
    X(MathExp, "Math.exp(float)") \
    X(MathPow, "Math.pow(float,float)") \
    X(MathSqrt, "Math.sqrt(float)") \
    X(MathLog, "Math.log(float)") \
    X(MathLog2, "Math.log2(float)") \
    X(MathLog10, "Math.log10(float)") \
    X(MathFloor, "Math.floor(float)") \
    X(MathCeil, "Math.ceil(float)") \
    X(MathRound, "Math.round(float)") \
    X(MathMinIntInt, "Math.min(int,int)") \
    X(MathMinUintUint, "Math.min(uint,uint)") \
    X(MathMinFloatFloat, "Math.min(float,float)") \
    X(MathMinDoubleDouble, "Math.min(double,double)") \
    X(MathMaxIntInt, "Math.max(int,int)") \
    X(MathMaxUintUint, "Math.max(uint,uint)") \
    X(MathMaxFloatFloat, "Math.max(float,float)") \
    X(MathMaxDoubleDouble, "Math.max(double,double)") \
    X(MathClampIntIntInt, "Math.clamp(int,int,int)") \
    X(MathClampUintUintUint, "Math.clamp(uint,uint,uint)") \
    X(MathClampFloatFloatFloat, "Math.clamp(float,float,float)") \
    X(MathClampDoubleDoubleDouble, "Math.clamp(double,double,double)") \
    X(MathIsNaN, "Math.isNaN(float)") \
    X(MathIsInfinite, "Math.isInfinite(float)") \
    X(MathRandUintUint, "Math.rand(uint,uint)") \
    X(MathRandFloatFloat, "Math.rand(float,float)") \
    X(MathDegToRad, "Math.degToRad(float)") \
    X(MathRadToDeg, "Math.radToDeg(float)") \
    X(ReadableStreamCreate, "ReadableStream.$beh0()") \
    X(ReadableStreamEnd, "ReadableStream.$beh2()") \
    X(ReadableStreamAssignReadableStream, "ReadableStream.opAssign(ReadableStream)") \
    X(ReadableStreamAssignWritableStream, "ReadableStream.opAssign(WritableStream)") \
    X(ReadableStreamSkipData, "ReadableStream.skipData(uint)") \
    X(ReadableStreamReadInt8, "ReadableStream.readInt8()") \
    X(ReadableStreamReadInt16, "ReadableStream.readInt16()") \
    X(ReadableStreamReadInt32, "ReadableStream.readInt32()") \
    X(ReadableStreamReadInt64, "ReadableStream.readInt64()") \
    X(ReadableStreamReadNat8, "ReadableStream.readNat8()") \
    X(ReadableStreamReadNat16, "ReadableStream.readNat16()") \
    X(ReadableStreamReadNat32, "ReadableStream.readNat32()") \
    X(ReadableStreamReadNat64, "ReadableStream.readNat64()") \
    X(ReadableStreamReadFloat, "ReadableStream.readFloat()") \
    X(ReadableStreamReadDouble, "ReadableStream.readDouble()") \
    X(ReadableStreamReadString, "ReadableStream.readString(string)") \
    X(ReadableStreamReadData, "ReadableStream.readData(array<uint8>,uint)") \
    X(ReadableStreamReset, "ReadableStream.reset()") \
    X(WritableStreamCreate, "WritableStream.$beh0()") \
    X(WritableStreamEnd, "WritableStream.$beh2()") \
    X(WritableStreamAssignReadableStream, "WritableStream.opAssign(ReadableStream)") \
    X(WritableStreamAssignWritableStream, "WritableStream.opAssign(WritableStream)") \
    X(WritableStreamWriteInt8, "WritableStream.writeInt8(int8)") \
    X(WritableStreamWriteInt16, "WritableStream.writeInt16(int16)") \
    X(WritableStreamWriteInt32, "WritableStream.writeInt32(int)") \
    X(WritableStreamWriteInt64, "WritableStream.writeInt64(int64)") \
    X(WritableStreamWriteNat8, "WritableStream.writeNat8(uint8)") \
    X(WritableStreamWriteNat16, "WritableStream.writeNat16(uint16)") \
    X(WritableStreamWriteNat32, "WritableStream.writeNat32(uint)") \
    X(WritableStreamWriteNat64, "WritableStream.writeNat64(uint64)") \
    X(WritableStreamWriteFloat, "WritableStream.writeFloat(float)") \
    X(WritableStreamWriteDouble, "WritableStream.writeDouble(double)") \
    X(WritableStreamWriteString, "WritableStream.writeString(string)") \
    X(WritableStreamWriteData, "WritableStream.writeData(array<uint8>)") \
    X(WritableStreamReset, "WritableStream.reset()") \
    X(GameCamValCreate, "GameCamVal.$beh0()") \
    X(GameCamValEnd, "GameCamVal.$beh2()") \
    X(FuncKeysRealNew, "FuncKeysReal.$beh3()") \
    X(FuncKeysRealAddPair, "FuncKeysReal.addPair()") \
    X(FuncKeysRealGetPair, "FuncKeysReal.getPair(uint)") \
    X(FuncKeysRealSetPair, "FuncKeysReal.setPair(uint,Vec2)") \
    X(FuncKeysRealRemovePair, "FuncKeysReal.removePair(uint)") \
    X(FuncKeysRealGetPairCount, "FuncKeysReal.getPairCount()") \
    X(FuncKeysRealAssign, "FuncKeysReal.opAssign(FuncKeysReal)") \
    X(PlugBitmapNew, "PlugBitmap.$beh3(uint,uint)") \
    X(PlugBitmapGetTexFilter, "PlugBitmap.get_texFilter()") \
    X(PlugBitmapSetTexFilter, "PlugBitmap.set_texFilter(TexFilter)") \
    X(PlugBitmapGetWidth, "PlugBitmap.getWidth()") \
    X(PlugBitmapGetHeight, "PlugBitmap.getHeight()") \
    X(PlugBitmapGetPixel, "PlugBitmap.getPixel(uint,uint)") \
    X(PlugBitmapSetPixel, "PlugBitmap.setPixel(uint,uint,Color)") \
    X(PlugBitmapSetDirty, "PlugBitmap.setDirty()") \
    X(ClipBlockGetStartTime, "MediaTrackerBlock.getStartTime()") \
    X(ClipBlockGetEndTime, "MediaTrackerBlock.getEndTime()") \
    X(ClipBlockIsVisible, "MediaTrackerBlock.isVisible()") \
    X(ClipBlockGetLocation, "MediaTrackerBlock.getLocation()") \
    X(ClipBlockReset, "MediaTrackerBlock.reset()") \
    X(ClipBlockSetLocation, "MediaTrackerBlock.setLocation(Iso4)") \
    X(ClipBlockGetType, "MediaTrackerBlock.getType()") \
    X(ClipBlockImageSetImage, "MediaTrackerBlock.image_setImage(PlugBitmap)") \
    X(ClipBlockTextGetText, "MediaTrackerBlock.text_getText()") \
    X(ClipBlockTextSetText, "MediaTrackerBlock.text_setText(string)") \
    X(ClipBlockTransitionFadeGetColor, "MediaTrackerBlock.transitionFade_getColor()") \
    X(ClipBlockTransitionFadeSetColor, "MediaTrackerBlock.transitionFade_setColor(Color)") \
    X(ClipBlockTrianglesGetVertexCount, "MediaTrackerBlock.triangles_getVertexCount()") \
    X(ClipBlockTrianglesGetVertexCoord, "MediaTrackerBlock.triangles_getVertexCoord(uint)") \
    X(ClipBlockTrianglesGetVertexNormal, "MediaTrackerBlock.triangles_getVertexNormal(uint)") \
    X(ClipBlockTrianglesGetVertexColor, "MediaTrackerBlock.triangles_getVertexColor(uint)") \
    X(ClipBlockTrianglesSetVertexCoord, "MediaTrackerBlock.triangles_setVertexCoord(uint,Vec3)") \
    X(ClipBlockTrianglesSetVertexNormal, "MediaTrackerBlock.triangles_setVertexNormal(uint,Vec3)") \
    X(ClipBlockTrianglesSetVertexColor, "MediaTrackerBlock.triangles_setVertexColor(uint,Color)") \
    X(ClipPlayerStop, "MediaTrackerClipPlayer.stop()") \
    X(ClipPlayerPlay, "MediaTrackerClipPlayer.play(MediaTrackerClip)") \
    X(ClipPlayerSetPlaySpeed, "MediaTrackerClipPlayer.setPlaySpeed(float)") \
    X(ClipPlayerIsPlaying, "MediaTrackerClipPlayer.isPlaying()") \
    X(BlockGroupGetName, "BlockGroup.get_name()") \
    X(BlockSettingsIsOffsetApplied, "BlockSettings.isOffsetApplied()") \
    X(BlockSettingsIsRotationApplied, "BlockSettings.isRotationApplied()") \
    X(BlockSettingsIsScaleApplied, "BlockSettings.isScaleApplied()") \
    X(BlockSettingsIsMotionApplied, "BlockSettings.isMotionApplied()") \
    X(BlockSettingsIsOriginOffsetApplied, "BlockSettings.isOriginOffsetApplied()") \
    X(BlockSettingsGetOffset, "BlockSettings.getOffset()") \
    X(BlockSettingsGetRotation, "BlockSettings.getRotation()") \
    X(BlockSettingsGetScale, "BlockSettings.getScale()") \
    X(BlockSettingsGetOriginOffset, "BlockSettings.getOriginOffset()") \
    X(BlockSettingsIsInBlockGroup, "BlockSettings.isInBlockGroup(BlockGroup)") \
    X(BlockSettingsIsDynamic, "BlockSettings.isDynamic()") \
    X(BlockSettingsIsInvisible, "BlockSettings.isInvisible()") \
    X(BlockSettingsIsNonCollidable, "BlockSettings.isNonCollidable()") \
    X(BlockSettingsGetSpawnPointAlterMethod, "BlockSettings.getSpawnPointAlterMethod()") \
    X(BlockSettingsGetBlockTriggerActivationMethod, "BlockSettings.getBlockTriggerActivationMethod()") \
    X(BlockSettingsGetRespawnCapability, "BlockSettings.getRespawnCapability()") \
    X(BlockSettingsGetManualSpawnPointLocation, "BlockSettings.getManualSpawnPointLocation()") \
    X(BlockSettingsGetManualSpawnPointRotation, "BlockSettings.getManualSpawnPointRotation()") \
    X(BlockStateIsVisible, "GameBlockState.isVisible()") \
    X(BlockStateIsCollidable, "GameBlockState.isCollidable()") \
    X(BlockStateGetPosition, "GameBlockState.getPosition()") \
    X(BlockStateGetRotation, "GameBlockState.getRotation()") \
    X(BlockStateCanChangeLocation, "GameBlockState.canChangeLocation()") \
    X(BlockStateSetPosition, "GameBlockState.setPosition(Vec3)") \
    X(BlockStateSetRotation, "GameBlockState.setRotation(Quat)") \
    X(BlockStateCanChangeFlags, "GameBlockState.canChangeFlags()") \
    X(BlockStateSetFlags, "GameBlockState.setFlags(FlagOption,FlagOption)") \
    X(BlockGetId, "GameBlock.get_id()") \
    X(BlockGetCollection, "GameBlock.get_collection()") \
    X(BlockGetAuthor, "GameBlock.get_author()") \
    X(BlockGetBlockState, "GameBlock.getBlockState()") \
    X(BlockGetBlockSettings, "GameBlock.get_blockSettings()") \
    X(ParameterSetGetName, "ParameterSet.get_name()") \
    X(TriggerGroupGetName, "TriggerGroup.get_name()") \
    X(ChallengeGetChallengeId, "GameChallenge.get_challengeId()") \
    X(ChallengeGetChallengeCollection, "GameChallenge.get_challengeCollection()") \
    X(ChallengeGetChallengeAuthor, "GameChallenge.get_challengeAuthor()") \
    X(ChallengeGetDecorationId, "GameChallenge.get_decorationId()") \
    X(ChallengeGetDecorationCollection, "GameChallenge.get_decorationCollection()") \
    X(ChallengeGetDecorationAuthor, "GameChallenge.get_decorationAuthor()") \
    X(ChallengeGetVehicleId, "GameChallenge.get_vehicleId()") \
    X(ChallengeGetVehicleCollection, "GameChallenge.get_vehicleCollection()") \
    X(ChallengeGetVehicleAuthor, "GameChallenge.get_vehicleAuthor()") \
    X(ChallengeGetBlockGroup, "GameChallenge.getBlockGroup(string)") \
    X(ChallengeGetParameterSet, "GameChallenge.getParameterSet(string)") \
    X(ChallengeGetTriggerGroup, "GameChallenge.getTriggerGroup(string)") \
    X(TuningGetName, "VehicleCarTuning.get_name()") \
    X(TuningGetSteerSlowDownCoef, "VehicleCarTuning.get_steerSlowDownCoef()") \
    X(TuningSetSteerSlowDownCoef, "VehicleCarTuning.set_steerSlowDownCoef(float)") \
    X(TuningGetSteerSlowDownFadeInDuration, "VehicleCarTuning.get_steerSlowDownFadeInDuration()") \
    X(TuningSetSteerSlowDownFadeInDuration, "VehicleCarTuning.set_steerSlowDownFadeInDuration(uint)") \
    X(TuningGetSteerSlowDownFadeOutDuration, "VehicleCarTuning.get_steerSlowDownFadeOutDuration()") \
    X(TuningSetSteerSlowDownFadeOutDuration, "VehicleCarTuning.set_steerSlowDownFadeOutDuration(uint)") \
    X(TuningGetMass, "VehicleCarTuning.get_mass()") \
    X(TuningSetMass, "VehicleCarTuning.set_mass(float)") \
    X(TuningGetInertiaMass, "VehicleCarTuning.get_inertiaMass()") \
    X(TuningSetInertiaMass, "VehicleCarTuning.set_inertiaMass(float)") \
    X(TuningGetInertiaHalfDiag, "VehicleCarTuning.getInertiaHalfDiag()") \
    X(TuningSetInertiaHalfDiag, "VehicleCarTuning.setInertiaHalfDiag(Vec3)") \
    X(TuningGetCmAftFore, "VehicleCarTuning.get_cmAftFore()") \
    X(TuningSetCmAftFore, "VehicleCarTuning.set_cmAftFore(float)") \
    X(TuningGetCmDownUp, "VehicleCarTuning.get_cmDownUp()") \
    X(TuningSetCmDownUp, "VehicleCarTuning.set_cmDownUp(float)") \
    X(TuningGetMaxDistPerStep, "VehicleCarTuning.get_maxDistPerStep()") \
    X(TuningSetMaxDistPerStep, "VehicleCarTuning.set_maxDistPerStep(float)") \
    X(TuningGetTireMaterial, "VehicleCarTuning.get_tireMaterial()") \
    X(TuningSetTireMaterial, "VehicleCarTuning.set_tireMaterial(PlugSurfaceMaterialId)") \
    X(TuningGetM6MaxRpm, "VehicleCarTuning.get_m6MaxRpm()") \
    X(TuningSetM6MaxRpm, "VehicleCarTuning.set_m6MaxRpm(float)") \
    X(TuningsGetTuningCount, "VehicleCarTunings.getTuningCount()") \
    X(TuningsGetCurrentTuningIndex, "VehicleCarTunings.getCurrentTuningIndex()") \
    X(TuningsGetTuningFromIndex, "VehicleCarTunings.getTuningFromIndex(uint)") \
    X(TuningsSetCurrentTuningIndex, "VehicleCarTunings.setCurrentTuningIndex(uint)") \
    X(VehicleMaterialGetMaterialId, "VehicleMaterial.get_materialId()") \
    X(VehicleCarBlock, "VehicleCar.block()") \
    X(VehicleCarUnblock, "VehicleCar.unblock()") \
    X(VehicleCarGetHmsDyna, "VehicleCar.get_hmsDyna()") \
    X(VehicleCarGetCarTunings, "VehicleCar.get_carTunings()") \
    X(VehicleCarGetCarTuningsModel, "VehicleCar.get_carTuningsModel()") \
    X(VehicleCarGetWheelCount, "VehicleCar.getWheelCount()") \
    X(VehicleCarGetWheel, "VehicleCar.getWheel(uint)") \
    X(VehicleCarGetVehicleMaterialCount, "VehicleCar.getVehicleMaterialCount()") \
    X(VehicleCarGetVehicleMaterial, "VehicleCar.getVehicleMaterial(uint)") \
    X(CheckPointTimeScoreCreate, "CheckPointTimeScore.$beh0()") \
    X(PlayerGetLogin, "TrackManiaLocalPlayer.get_login()") \
    X(PlayerGetLanguage, "TrackManiaLocalPlayer.get_language()") \
    X(PlayerTransform, "TrackManiaLocalPlayer.transform(string)") \
    X(PlayerRespawn, "TrackManiaLocalPlayer.respawn()") \
    X(PlayerGiveUp, "TrackManiaLocalPlayer.giveUp()") \
    X(PlayerTriggerWaypointBlock, "TrackManiaLocalPlayer.triggerWaypointBlock(GameBlock)") \
    X(PlayerScaleVehicle, "TrackManiaLocalPlayer.scaleVehicle(Vec3)") \
    X(PlayerSetSpawnLocRotation, "TrackManiaLocalPlayer.setSpawnLocRotation(Quat)") \
    X(PlayerSetSpawnLocPosition, "TrackManiaLocalPlayer.setSpawnLocPosition(Vec3)") \
    X(PlayerSetRespawnLocRotation, "TrackManiaLocalPlayer.setRespawnLocRotation(Quat)") \
    X(PlayerSetRespawnLocPosition, "TrackManiaLocalPlayer.setRespawnLocPosition(Vec3)") \
    X(PlayerGetVehicleCar, "TrackManiaLocalPlayer.get_vehicleCar()") \
    X(PlayerGetVehicleScale, "TrackManiaLocalPlayer.getVehicleScale()") \
    X(PlayerGetVehicleBBoxCenter, "TrackManiaLocalPlayer.getVehicleBBoxCenter()") \
    X(PlayerGetVehicleBBoxHalfDiag, "TrackManiaLocalPlayer.getVehicleBBoxHalfDiag()") \
    X(PlayerGetCurrentVehicleId, "TrackManiaLocalPlayer.getCurrentVehicleId()") \
    X(AnyPlayerGetLogin, "TrackManiaPlayer.get_login()") \
    X(AnyPlayerGetLanguage, "TrackManiaPlayer.get_language()") \
    X(AnyPlayerIsLocalPlayer, "TrackManiaPlayer.isLocalPlayer()") \
    X(AnyPlayerGetVehicleLocation, "TrackManiaPlayer.getVehicleLocation()") \
    X(AnyPlayerGetLocalPlayer, "TrackManiaPlayer.getLocalPlayer()") \
    X(PickerGameGetBlock, "PickerGame.getBlock()") \
    X(PickerGameGetPlayer, "PickerGame.getPlayer()") \
    X(PickerCustomPick, "PickerCustom.pick()") \
    X(PickerCustomGetBlock, "PickerCustom.getBlock()") \
    X(PickerCustomGetPlayer, "PickerCustom.getPlayer()") \
    X(PickerCustomGetCamVal, "PickerCustom.getCamVal()") \
    X(PickerCustomSetCamVal, "PickerCustom.setCamVal(GameCamVal)") \
    X(NetRaceGetPlayingPlayer, "TrackManiaRaceNet.getPlayingPlayer()") \
    X(NetRaceIsGameWindowFocused, "TrackManiaRaceNet.isGameWindowFocused()") \
    X(NetRaceIsGameWindowMinimized, "TrackManiaRaceNet.isGameWindowMinimized()") \
    X(NetRaceGetIsCursorVisible, "TrackManiaRaceNet.getIsCursorVisible()") \
    X(NetRaceSetIsCursorVisible, "TrackManiaRaceNet.setIsCursorVisible(bool)") \
    X(NetRaceGetCursorPos, "TrackManiaRaceNet.getCursorPos()") \
    X(NetRaceSetCursorPos, "TrackManiaRaceNet.setCursorPos(Vec2)") \
    X(NetRaceSetCursorPosX, "TrackManiaRaceNet.setCursorPosX(float)") \
    X(NetRaceSetCursorPosY, "TrackManiaRaceNet.setCursorPosY(float)") \
    X(NetRaceExecuteParameterSet, "TrackManiaRaceNet.executeParameterSet(ParameterSet)") \
    X(NetRaceGetGravityForce, "TrackManiaRaceNet.getGravityForce()") \
    X(NetRaceSetGravityForce, "TrackManiaRaceNet.setGravityForce(Vec3)") \
    X(NetRaceGetPlayerCameraPicker, "TrackManiaRaceNet.getPlayerCameraPicker()") \
    X(NetRaceGetCustomCameraPicker, "TrackManiaRaceNet.getCustomCameraPicker()") \
    X(NetRaceSendTunnelMessage, "TrackManiaRaceNet.sendTunnelMessage(WritableStream)") \
    X(RaceGetPlayingPlayer, "TrackManiaRace.getPlayingPlayer()") \
    X(RaceIsGameWindowFocused, "TrackManiaRace.isGameWindowFocused()") \
    X(RaceIsGameWindowMinimized, "TrackManiaRace.isGameWindowMinimized()") \
    X(RaceGetIsCursorVisible, "TrackManiaRace.getIsCursorVisible()") \
    X(RaceSetIsCursorVisible, "TrackManiaRace.setIsCursorVisible(bool)") \
    X(RaceGetCursorPos, "TrackManiaRace.getCursorPos()") \
    X(RaceSetCursorPos, "TrackManiaRace.setCursorPos(Vec2)") \
    X(RaceSetCursorPosX, "TrackManiaRace.setCursorPosX(float)") \
    X(RaceSetCursorPosY, "TrackManiaRace.setCursorPosY(float)") \
    X(RaceExecuteParameterSet, "TrackManiaRace.executeParameterSet(ParameterSet)") \
    X(RaceGetGravityForce, "TrackManiaRace.getGravityForce()") \
    X(RaceSetGravityForce, "TrackManiaRace.setGravityForce(Vec3)") \
    X(RaceGetPlayerCameraPicker, "TrackManiaRace.getPlayerCameraPicker()") \
    X(RaceGetCustomCameraPicker, "TrackManiaRace.getCustomCameraPicker()") \
    X(RaceIsNetworkRace, "TrackManiaRace.isNetworkRace()") \
    X(RaceGetNetworkRace, "TrackManiaRace.getNetworkRace()") \
    X(BindInputEventGetBindName, "BindInputEvent.getBindName()") \
    X(BindInputEventIsCancelable, "BindInputEvent.isCancelable()") \
    X(BindInputEventIsAnalogType, "BindInputEvent.isAnalogType()") \
    X(BindInputEventGetEnabled, "BindInputEvent.getEnabled()") \
    X(BindInputEventGetAnalog, "BindInputEvent.getAnalog()") \
    X(VehicleInputEventGetInputType, "VehicleInputEvent.getInputType()") \
    X(VehicleInputEventIsAnalogType, "VehicleInputEvent.isAnalogType()") \
    X(VehicleInputEventGetEnabled, "VehicleInputEvent.getEnabled()") \
    X(VehicleInputEventGetAnalog, "VehicleInputEvent.getAnalog()") \
    X(VehicleInputEventSetEnabled, "VehicleInputEvent.setEnabled(bool)") \
    X(VehicleInputEventSetAnalog, "VehicleInputEvent.setAnalog(float)") \
    X(PhysicalContactGetObjectContactTreeId, "PhysicalContact.getObjectContactTreeId()") \
    X(PhysicalContactGetVehicleContactTreeId, "PhysicalContact.getVehicleContactTreeId()") \
    X(PhysicalContactGetContactObjectType, "PhysicalContact.getContactObjectType()") \
    X(PhysicalContactGetVehicleContactPart, "PhysicalContact.getVehicleContactPart()") \
    X(PhysicalContactGetBlock, "PhysicalContact.getBlock()") \
    X(PhysicalContactGetPlayer, "PhysicalContact.getPlayer()") \
    X(ConsoleInfo, "Console.info(string)") \
    X(ConsoleWarn, "Console.warn(string)") \
    X(ConsoleError, "Console.error(string)")

// X(type, name, offset): where a property is in its object. The car and what
// belongs to it have the offsets of the game's version 2.11.26; where the mod
// goes through a pointer, the offset is the one behind the pointer.
#define FOREVERVALIDATOR_SCRIPT_PROPERTIES(X) \
    X("string", "length", 0u) \
    X("array", "length", 0u) \
    X("Nat3", "x", 0u) \
    X("Nat3", "y", 4u) \
    X("Nat3", "z", 8u) \
    X("Vec2", "x", 0u) \
    X("Vec2", "y", 4u) \
    X("Vec3", "x", 0u) \
    X("Vec3", "y", 4u) \
    X("Vec3", "z", 8u) \
    X("Mat3", "x", 0u) \
    X("Mat3", "y", 12u) \
    X("Mat3", "z", 24u) \
    X("Iso4", "rotation", 0u) \
    X("Iso4", "position", 36u) \
    X("Quat", "x", 4u) \
    X("Quat", "y", 8u) \
    X("Quat", "z", 12u) \
    X("Quat", "w", 0u) \
    X("Color", "r", 0u) \
    X("Color", "g", 4u) \
    X("Color", "b", 8u) \
    X("Color", "a", 12u) \
    X("ReadableStream", "size", 16u) \
    X("ReadableStream", "currentOffset", 20u) \
    X("WritableStream", "size", 16u) \
    X("WritableStream", "currentOffset", 20u) \
    X("GameCamVal", "location", 0u) \
    X("GameCamVal", "fov", 48u) \
    X("GameCamVal", "focusZ", 52u) \
    X("GameCamVal", "lensSize", 56u) \
    X("GameCamVal", "nearZ", 60u) \
    X("GameCamVal", "farZ", 64u) \
    X("GameCamVal", "speed", 68u) \
    X("GameCamVal", "field_0x50", 80u) \
    X("GameCamVal", "followedGameMobilId", 84u) \
    X("GameCamVal", "followAboveWater", 88u) \
    X("FuncKeysReal", "interpolation", 40u) \
    X("MediaTrackerTrack", "name", track_record::Name) \
    X("MediaTrackerTrack", "blocks", track_record::Blocks) \
    X("MediaTrackerClip", "tracks", clip_record::Tracks) \
    X("MediaTrackerClip", "name", clip_record::Name) \
    X("MediaTrackerClipGroup", "clips", clip_group_record::Clips) \
    X("MediaTrackerClipPlayer", "clip", clip_player::Clip) \
    X("MediaTrackerClipPlayer", "currentTime", clip_player::Time) \
    X("GameBlock", "blockType", block_record::BlockType) \
    X("GameBlock", "waypointType", block_record::WaypointType) \
    X("GameBlock", "coord", block_record::Coordinate) \
    X("GameBlock", "direction", block_record::Direction) \
    X("GameChallenge", "blocks", challenge_record::Blocks) \
    X("GameChallenge", "size", challenge_record::Size) \
    X("GameChallenge", "name", challenge_record::Name) \
    X("GameChallenge", "introClip", challenge_record::IntroClip) \
    X("GameChallenge", "globalClip", challenge_record::GlobalClip) \
    X("GameChallenge", "inGameClipGroup", challenge_record::InGameClips) \
    X("GameChallenge", "endRaceClipGroup", challenge_record::EndRaceClips) \
    X("HmsStateDyna", "rotation", 0u) \
    X("HmsStateDyna", "location", 52u) \
    X("HmsStateDyna", "linearSpeed", 64u) \
    X("HmsStateDyna", "addLinearSpeed", 76u) \
    X("HmsStateDyna", "angularSpeed", 88u) \
    X("HmsStateDyna", "force", 100u) \
    X("HmsStateDyna", "torque", 112u) \
    X("HmsStateDyna", "inverseInertiaTensor", 124u) \
    X("HmsStateDyna", "notTweakedLinearSpeed", 164u) \
    X("HmsDyna", "hasAngularVelocityLimit", 192u) \
    X("HmsDyna", "angularVelocityLimit", 196u) \
    X("HmsDyna", "previousState", 268u) \
    X("HmsDyna", "currentState", 448u) \
    X("HmsDyna", "tempState", 628u) \
    X("HmsDyna", "replacements", 816u) \
    X("HmsDyna", "hasReplacement", 828u) \
    X("VehicleCarTuning", "field_0x18", 24u) \
    X("VehicleCarTuning", "field_0x1c", 28u) \
    X("VehicleCarTuning", "field_0x20", 32u) \
    X("VehicleCarTuning", "waterSplashFromSpeed", 36u) \
    X("VehicleCarTuning", "field_0x28", 40u) \
    X("VehicleCarTuning", "maxSpeed", 44u) \
    X("VehicleCarTuning", "reverseMaxSpeed", 48u) \
    X("VehicleCarTuning", "accelCurve", 52u) \
    X("VehicleCarTuning", "field_0x38", 56u) \
    X("VehicleCarTuning", "field_0x3c", 60u) \
    X("VehicleCarTuning", "brakeBase", 64u) \
    X("VehicleCarTuning", "brakeCoef", 68u) \
    X("VehicleCarTuning", "brakeMax", 72u) \
    X("VehicleCarTuning", "brakeMaxDynamic", 76u) \
    X("VehicleCarTuning", "field_0x50", 80u) \
    X("VehicleCarTuning", "field_0x54", 84u) \
    X("VehicleCarTuning", "groundSlowDownBase", 88u) \
    X("VehicleCarTuning", "groundSlowDownCoef", 92u) \
    X("VehicleCarTuning", "limitToMaxSpeedForce", 96u) \
    X("VehicleCarTuning", "slopeSpeedGainLimit", 100u) \
    X("VehicleCarTuning", "lateralContactSlowDown", 104u) \
    X("VehicleCarTuning", "steerRadiusMin", 108u) \
    X("VehicleCarTuning", "steerRadiusCoef", 112u) \
    X("VehicleCarTuning", "steerLowSpeed", 116u) \
    X("VehicleCarTuning", "steerSlowDown", 120u) \
    X("VehicleCarTuning", "noSteerSlowDownWhenSlipping", 128u) \
    X("VehicleCarTuning", "m5KeepNoSteerSlowDownWhenSlippingDuration", 132u) \
    X("VehicleCarTuning", "steerDurationBeforeSteerSlowDown", 144u) \
    X("VehicleCarTuning", "steerSpeed", 148u) \
    X("VehicleCarTuning", "steerGroundTorque", 152u) \
    X("VehicleCarTuning", "steerGroundTorqueSlippingCoef", 156u) \
    X("VehicleCarTuning", "steerDriveTorque", 160u) \
    X("VehicleCarTuning", "sideFriction1", 164u) \
    X("VehicleCarTuning", "sideFriction2", 168u) \
    X("VehicleCarTuning", "maxSideFriction", 172u) \
    X("VehicleCarTuning", "maxSideFrictionSliding", 176u) \
    X("VehicleCarTuning", "maxSideFrictionBlendCoef", 180u) \
    X("VehicleCarTuning", "rolloverLateral", 184u) \
    X("VehicleCarTuning", "rolloverLateralFromAngle", 188u) \
    X("VehicleCarTuning", "rolloverAxial", 192u) \
    X("VehicleCarTuning", "steerAngleMax", 196u) \
    X("VehicleCarTuning", "slipAngleForceMax", 200u) \
    X("VehicleCarTuning", "slipAngleForceCoef1", 204u) \
    X("VehicleCarTuning", "slipAngleForceCoef2", 208u) \
    X("VehicleCarTuning", "lateralSlopeAdherenceMin", 212u) \
    X("VehicleCarTuning", "lateralSlopeAdherenceMax", 216u) \
    X("VehicleCarTuning", "axialSlopeAdherenceMin", 220u) \
    X("VehicleCarTuning", "axialSlopeAdherenceMax", 224u) \
    X("VehicleCarTuning", "steerMaxBlend", 228u) \
    X("VehicleCarTuning", "angularSpeedYImpulseBlend", 232u) \
    X("VehicleCarTuning", "angularSpeedImpulseScale", 236u) \
    X("VehicleCarTuning", "turboBoost", 240u) \
    X("VehicleCarTuning", "turbo2Boost", 244u) \
    X("VehicleCarTuning", "turboDuration", 248u) \
    X("VehicleCarTuning", "turbo2Duration", 252u) \
    X("VehicleCarTuning", "rubberBallElasticity", 256u) \
    X("VehicleCarTuning", "jumpImpulseVal", 260u) \
    X("VehicleCarTuning", "glidingGravityCoef", 264u) \
    X("VehicleCarTuning", "gearCount", 268u) \
    X("VehicleCarTuning", "minGear", 272u) \
    X("VehicleCarTuning", "absorbingValKi", 276u) \
    X("VehicleCarTuning", "absorbingValKa", 280u) \
    X("VehicleCarTuning", "absorbingValMin", 284u) \
    X("VehicleCarTuning", "absorbingValMax", 288u) \
    X("VehicleCarTuning", "absorbingValRest", 292u) \
    X("VehicleCarTuning", "debugAbsorbCoef", 296u) \
    X("VehicleCarTuning", "relSpeedMultCoef", 300u) \
    X("VehicleCarTuning", "angularSpeedClamp", 332u) \
    X("VehicleCarTuning", "linearSpeed2PositiveDeltaMax", 336u) \
    X("VehicleCarTuning", "linearFluidFrictionCoef", 340u) \
    X("VehicleCarTuning", "angularFluidFrictionCoef1", 344u) \
    X("VehicleCarTuning", "angularFluidFrictionCoef2", 348u) \
    X("VehicleCarTuning", "gravityCoef", 352u) \
    X("VehicleCarTuning", "gravityCoefAir", 356u) \
    X("VehicleCarTuning", "bodyFrictionCoef_Concrete", 368u) \
    X("VehicleCarTuning", "bodyFrictionCoef_Metal", 372u) \
    X("VehicleCarTuning", "bodyRestCoef_Metal", 376u) \
    X("VehicleCarTuning", "bodyRestCoef_Concrete", 380u) \
    X("VehicleCarTuning", "wheelFrictionCoef_Concrete", 384u) \
    X("VehicleCarTuning", "wheelRestCoef_Concrete", 388u) \
    X("VehicleCarTuning", "wheelFrictionCoef_Metal", 392u) \
    X("VehicleCarTuning", "wheelRestCoef_Metal", 396u) \
    X("VehicleCarTuning", "isFakeEngine", 400u) \
    X("VehicleCarTuning", "absorbTension", 404u) \
    X("VehicleCarTuning", "twistAngle", 408u) \
    X("VehicleCarTuning", "m4SteerTorqueCoef", 412u) \
    X("VehicleCarTuning", "m4LateralFrictionTorque", 416u) \
    X("VehicleCarTuning", "m4LateralFrictionSquareTorque", 420u) \
    X("VehicleCarTuning", "m4LateralFrictionForce", 424u) \
    X("VehicleCarTuning", "m4LateralFrictionSquareForce", 428u) \
    X("VehicleCarTuning", "m4LeaveSplippingSpeed", 432u) \
    X("VehicleCarTuning", "m4SteerRadiusFromSpeed", 436u) \
    X("VehicleCarTuning", "steerRadiusWhenSlippingCoef", 440u) \
    X("VehicleCarTuning", "m4MaxFrictionForceFromSpeed", 444u) \
    X("VehicleCarTuning", "maxFrictionForceWhenSlippingCoef", 448u) \
    X("VehicleCarTuning", "m4MaxFrictionTorqueFromSpeed", 452u) \
    X("VehicleCarTuning", "maxFrictionTorqueWhenSlippingCoef", 456u) \
    X("VehicleCarTuning", "m4SlipAngleSpeed", 460u) \
    X("VehicleCarTuning", "m4SteerRadiusCoefFromSlipAngle", 464u) \
    X("VehicleCarTuning", "m4AccelFromSlipAngle", 468u) \
    X("VehicleCarTuning", "field_0x1d8", 472u) \
    X("VehicleCarTuning", "m4SteerAngleWhenSlippingMax", 476u) \
    X("VehicleCarTuning", "m5SlippingAccelCurve", 480u) \
    X("VehicleCarTuning", "m5SlippingAccelCurveCoef", 484u) \
    X("VehicleCarTuning", "m5LateralContactSlowDownDuration", 488u) \
    X("VehicleCarTuning", "m5SteerCoefFromSpeed", 492u) \
    X("VehicleCarTuning", "m5SmoothInputSteerDurationFromSpeed", 496u) \
    X("VehicleCarTuning", "m5MaxAxialRolloverTorque", 500u) \
    X("VehicleCarTuning", "m5KeepSlidingAccelDurarion", 504u) \
    X("VehicleCarTuning", "m5KeepSteerSlowDownDurarion", 508u) \
    X("VehicleCarTuning", "m5AccelSlipCoefMax", 512u) \
    X("VehicleCarTuning", "waterGravity", 516u) \
    X("VehicleCarTuning", "waterReboundMinHSpeed", 520u) \
    X("VehicleCarTuning", "waterBumpMinSpeed", 524u) \
    X("VehicleCarTuning", "waterReboundFromSpeedRatio", 528u) \
    X("VehicleCarTuning", "waterBumpSlowDownFromSpeedRatio", 532u) \
    X("VehicleCarTuning", "waterFrictionFromSpeed", 536u) \
    X("VehicleCarTuning", "waterAngularFriction", 540u) \
    X("VehicleCarTuning", "waterAngularFrictionSq", 544u) \
    X("VehicleCarTuning", "modulationFromWheelCompression", 548u) \
    X("VehicleCarTuning", "m6InertialMass", 552u) \
    X("VehicleCarTuning", "m6MaxDiffBtwnPropulsionAndSpeed", 556u) \
    X("VehicleCarTuning", "accelCurveRearGear", 560u) \
    X("VehicleCarTuning", "m6ForceEpsilon", 564u) \
    X("VehicleCarTuning", "m6InertialTorqueModulationX", 568u) \
    X("VehicleCarTuning", "m6InertialTorqueModulationZ", 572u) \
    X("VehicleCarTuning", "m6BrakeModulationWhenSlipping", 576u) \
    X("VehicleCarTuning", "m6FrictionModulationWhenSlipNBrake", 580u) \
    X("VehicleCarTuning", "m6BrakeMaxRear", 584u) \
    X("VehicleCarTuning", "m6BrakeMaxDynamicRear", 588u) \
    X("VehicleCarTuning", "m6RolloverLateralFromSpeedRatio", 592u) \
    X("VehicleCarTuning", "m6MaxSpeed4Burnout", 596u) \
    X("VehicleCarTuning", "m6MinSpeed4Burnout", 600u) \
    X("VehicleCarTuning", "m6BurnoutRadius", 604u) \
    X("VehicleCarTuning", "m6BurnoutLateralSpeed", 608u) \
    X("VehicleCarTuning", "m6BurnoutLateralSpeedCoeff", 612u) \
    X("VehicleCarTuning", "m6BurnoutSteerCoeff", 616u) \
    X("VehicleCarTuning", "m6BurnoutSteerCoeff2", 620u) \
    X("VehicleCarTuning", "m6BurnoutSteerCoeff3", 624u) \
    X("VehicleCarTuning", "m6BurnoutSteerCoeff4", 628u) \
    X("VehicleCarTuning", "m6BurnoutCenterForceCoeff", 632u) \
    X("VehicleCarTuning", "m6BurnoutCenterForceCoeff2", 636u) \
    X("VehicleCarTuning", "m6BurnoutRadiusMax", 640u) \
    X("VehicleCarTuning", "m6BurnoutLateralSpeedMax", 644u) \
    X("VehicleCarTuning", "m6DonutRolloverFromSpeed", 648u) \
    X("VehicleCarTuning", "m6MaxDiffBtwGroundNormal", 652u) \
    X("VehicleCarTuning", "m6MaxPosAngle4Burnout", 656u) \
    X("VehicleCarTuning", "m6MaxNegAngle4Burnout", 660u) \
    X("VehicleCarTuning", "m6BurnoutDuration", 664u) \
    X("VehicleCarTuning", "m6BurnoutAccMod", 668u) \
    X("VehicleCarTuning", "m6BurnoutFricMod", 672u) \
    X("VehicleCarTuning", "m6BurnoutRolloverFromSpeed", 676u) \
    X("VehicleCarTuning", "m6AfterBurnoutDuration", 680u) \
    X("VehicleCarTuning", "m6AfterBurnoutAccMod", 684u) \
    X("VehicleCarTuning", "m6BurnoutSmokeIntensity", 688u) \
    X("VehicleCarTuning", "m6BurnoutSmokeVelocity", 692u) \
    X("VehicleCarTuning", "m6AfterBurnoutImpulse", 696u) \
    X("VehicleCarTuning", "m6BurnoutWheelAngularRotation", 700u) \
    X("VehicleCarTuning", "m6BrakeSmokeIntensity", 704u) \
    X("VehicleCarTuning", "gearRatio", 708u) \
    X("VehicleCarTuning", "m6maxRPM", 724u) \
    X("VehicleCarTuning", "m6minRPM", 736u) \
    X("VehicleCarTuning", "m6BurnoutRpmAcc", 748u) \
    X("VehicleCarTuning", "m6AirRpmAcc", 752u) \
    X("VehicleCarTuning", "m6AirRpmDeadening", 756u) \
    X("VehicleCarTuning", "rpmWantedOnGearUp", 760u) \
    X("VehicleCarTuning", "rpmDelta", 772u) \
    X("VehicleCarTuning", "rpmComputedOnGearDown", 784u) \
    X("VehicleCarTuning", "m6RpmLossCoefOnGearUp", 796u) \
    X("VehicleCarTuning", "m6RpmGainCoefOnGearDown", 800u) \
    X("VehicleCarTuning", "m6RpmGainOnTakeOff", 804u) \
    X("VehicleCarTuning", "m6RpmLossOnTakeOffFinished", 808u) \
    X("VehicleCarTuning", "m6SpeedLimitPositiveForTakeOffFront", 812u) \
    X("VehicleCarTuning", "m6SpeedLimitNegForTakeOffFront", 816u) \
    X("VehicleCarTuning", "m6SpeedLimitPositiveForTakeOffRear", 820u) \
    X("VehicleCarTuning", "m6SpeedLimitNegForTakeOffRear", 824u) \
    X("VehicleCarTuning", "field_0x33c", 828u) \
    X("VehicleCarTuning", "field_0x340", 832u) \
    X("VehicleCarTuning", "field_0x344", 836u) \
    X("VehicleCarTuning", "field_0x348", 840u) \
    X("VehicleCarTuning", "field_0x34c", 844u) \
    X("VehicleCarTuning", "shockModel", 848u) \
    X("VehicleCarTuning", "steerModel", 852u) \
    X("VehicleCarTuning", "field_0x358", 856u) \
    X("VehicleCarTuning", "field_0x35c", 860u) \
    X("VehicleCarTuning", "field_0x360", 864u) \
    X("VehicleCarTuning", "airControlDuration", 868u) \
    X("VehicleCarTuning", "maxAngularSpeedYAirControl", 872u) \
    X("VehicleCarTuning", "airControlZCoefFromAngularSpeed", 876u) \
    X("VehicleCarTuning", "visualSteerAngleFromSpeed", 888u) \
    X("VehicleCarTuning", "vibrationPeriodSpeedCoef", 892u) \
    X("VehicleCarTuning", "brakeHeatSpeedFromFBrake", 896u) \
    X("VehicleCarTuning", "field_0x384", 900u) \
    X("VehicleCarTuning", "soundEngineVolume", 904u) \
    X("VehicleCarTuning", "soundSkidConcreteVolume", 908u) \
    X("VehicleCarTuning", "soundSkidSandVolume", 912u) \
    X("VehicleCarTuning", "soundImpactVolume", 916u) \
    X("VehicleCarTuning", "field_0x398", 920u) \
    X("VehicleCarTuning", "field_0x39c", 924u) \
    X("VehicleCarTuning", "field_0x3a0", 928u) \
    X("VehicleCarTuning", "field_0x3a4", 932u) \
    X("VehicleCarTuning", "field_0x3a8", 936u) \
    X("RealTimeState", "damperAbsorbVal", 0u) \
    X("RealTimeState", "damperRelativeSpeed", 4u) \
    X("RealTimeState", "damperAbsorbedContact", 8u) \
    X("RealTimeState", "contactRelativeLocalDistance", 84u) \
    X("RealTimeState", "wheelRotationAngularSpeed", 108u) \
    X("RealTimeState", "hasGroundContact", 112u) \
    X("RealTimeState", "contactMaterialId", 116u) \
    X("RealTimeState", "isSliding", 120u) \
    X("RealTimeState", "relativeRotZAxis", 124u) \
    X("RealTimeState", "groundContactsCount", 140u) \
    X("RealTimeState", "wheelGroundContactSurfaceNormalSum", 144u) \
    X("RealTimeState", "wheelRotationAngle", 156u) \
    X("RealTimeState", "visualSteerAngle", 164u) \
    X("State", "damperAbsorbVal", 0u) \
    X("State", "wheelRotationAngle", 4u) \
    X("State", "wheelAngle", 8u) \
    X("State", "contactMaterialId", 12u) \
    X("State", "hasContact", 16u) \
    X("State", "isSliding", 20u) \
    X("State", "groundContactPos", 36u) \
    X("State", "hasLateralContact", 84u) \
    X("State", "lateralContactRelativeLocalDistance", 88u) \
    X("SimulationWheel", "steerable", 4u) \
    X("SimulationWheel", "radius", 8u) \
    X("SimulationWheel", "initialRestLocation", 16u) \
    X("SimulationWheel", "location", 16u) \
    X("SimulationWheel", "offsetFromVehicle", 168u) \
    X("SimulationWheel", "realTimeState", 180u) \
    X("SimulationWheel", "hasLateralContact", 348u) \
    X("SimulationWheel", "lateralContactRelativeLocalDistance", 352u) \
    X("SimulationWheel", "prevSyncWheelState", 364u) \
    X("SimulationWheel", "syncWheelState", 464u) \
    X("SimulationWheel", "prevAsyncWheelState", 564u) \
    X("SimulationWheel", "asyncWheelState", 664u) \
    X("VehicleCarState", "speedForward", 0u) \
    X("VehicleCarState", "speedSideward", 4u) \
    X("VehicleCarState", "inputSteer", 8u) \
    X("VehicleCarState", "inputGas", 12u) \
    X("VehicleCarState", "inputBrake", 16u) \
    X("VehicleCarState", "isTurbo", 20u) \
    X("VehicleCarState", "turboStrength", 24u) \
    X("VehicleCarState", "burnoutActive", 28u) \
    X("VehicleCarState", "brakeHeat", 32u) \
    X("VehicleCarState", "headPosForwards", 36u) \
    X("VehicleCarState", "headPosSideways", 40u) \
    X("VehicleCarState", "worldLocation", 52u) \
    X("VehicleCarState", "worldSpeed", 108u) \
    X("VehicleCarState", "rpm", 128u) \
    X("VehicleCarState", "hasAnyContact", 132u) \
    X("VehicleCarState", "gearboxState", 136u) \
    X("VehicleCarState", "hasAnyWheelContact", 144u) \
    X("VehicleCarState", "hasAnyBodyContact", 148u) \
    X("Engine", "maxRpm", 0u) \
    X("Engine", "engineBrakeFeedBackCoef", 12u) \
    X("Engine", "engineGroundFeedBackCoef", 16u) \
    X("Engine", "engineFrictionCoef", 20u) \
    X("Engine", "idleRPM", 24u) \
    X("Engine", "curRPM", 28u) \
    X("Engine", "engineAccelerationCoef", 32u) \
    X("Engine", "timeUntilGearChangeIsFinished", 36u) \
    X("Engine", "reverseGear", 40u) \
    X("Engine", "curGear", 44u) \
    X("VehicleMaterial", "maxSpeedCoef", 20u) \
    X("VehicleMaterial", "accelerationCoef", 24u) \
    X("VehicleMaterial", "brakeCoef", 28u) \
    X("VehicleMaterial", "grip", 32u) \
    X("VehicleMaterial", "vibrationSpeedCoef", 48u) \
    X("VehicleMaterial", "vibrationMax", 52u) \
    X("VehicleMaterial", "field_0x38", 56u) \
    X("VehicleMaterial", "field_0x3c", 60u) \
    X("VehicleMaterial", "field_0x40", 64u) \
    X("VehicleCar", "vehicleMaterialsRemap", 108u) \
    X("VehicleCar", "isUpdateAsync", 76u) \
    X("VehicleCar", "inputGas", 80u) \
    X("VehicleCar", "inputBrake", 84u) \
    X("VehicleCar", "inputSteer", 88u) \
    X("VehicleCar", "isLightTrailsSet", 116u) \
    X("VehicleCar", "isNetworked", 120u) \
    X("VehicleCar", "quality", 164u) \
    X("VehicleCar", "maxLinearSpeed", 736u) \
    X("VehicleCar", "gearboxState", 740u) \
    X("VehicleCar", "prevSyncVehicleState", 760u) \
    X("VehicleCar", "syncVehicleState", 928u) \
    X("VehicleCar", "asyncVehicleState", 1096u) \
    X("VehicleCar", "prevAsyncVehicleState", 1264u) \
    X("VehicleCar", "carEngine", 1436u) \
    X("VehicleCar", "hasAnyContact", 1492u) \
    X("VehicleCar", "hasAnyBodyContact", 1496u) \
    X("VehicleCar", "hasAnyLateralContact", 1500u) \
    X("VehicleCar", "lastHasAnyLateralContactTime", 1504u) \
    X("VehicleCar", "isUnderWater", 1508u) \
    X("VehicleCar", "waterForcesApplied", 1508u) \
    X("VehicleCar", "turningRate", 1512u) \
    X("VehicleCar", "turboBoostFactor", 1524u) \
    X("VehicleCar", "lastTurboTypeChangeTime", 1528u) \
    X("VehicleCar", "lastTurboTime", 1532u) \
    X("VehicleCar", "turboType", 1536u) \
    X("VehicleCar", "rouletteValue01", 1544u) \
    X("VehicleCar", "isFreeWheeling", 1548u) \
    X("VehicleCar", "isSliding", 1576u) \
    X("VehicleCar", "wheelContactAbsorbCounter", 1660u) \
    X("VehicleCar", "burnoutState", 1692u) \
    X("VehicleCar", "currentLocalSpeed", 1804u) \
    X("VehicleCar", "totalCentralForceAdded", 2072u) \
    X("VehicleCar", "isRubberBall", 2116u) \
    X("CheckPointTimeScore", "time", 0u) \
    X("CheckPointTimeScore", "score", 4u) \
    X("TrackManiaPlayer", "name", 20u) \
    X("TrackManiaLocalPlayer", "name", 20u) \
    X("TrackManiaPlayer", "description", 28u) \
    X("TrackManiaLocalPlayer", "description", 28u) \
    X("TrackManiaPlayer", "id", 36u) \
    X("TrackManiaLocalPlayer", "id", 36u) \
    X("TrackManiaPlayer", "lightTrailsColor", 484u) \
    X("TrackManiaLocalPlayer", "lightTrailsColor", 484u) \
    X("TrackManiaPlayer", "team", 576u) \
    X("TrackManiaLocalPlayer", "team", 576u) \
    X("TrackManiaPlayer", "prevRaceTime", 680u) \
    X("TrackManiaLocalPlayer", "prevRaceTime", 680u) \
    X("TrackManiaPlayer", "raceBestTime", 692u) \
    X("TrackManiaLocalPlayer", "raceBestTime", 692u) \
    X("TrackManiaPlayer", "lapTime", 700u) \
    X("TrackManiaLocalPlayer", "lapTime", 700u) \
    X("TrackManiaPlayer", "lapBestTime", 704u) \
    X("TrackManiaLocalPlayer", "lapBestTime", 704u) \
    X("TrackManiaPlayer", "stuntsScore", 724u) \
    X("TrackManiaLocalPlayer", "stuntsScore", 724u) \
    X("TrackManiaPlayer", "bestStuntsScore", 736u) \
    X("TrackManiaLocalPlayer", "bestStuntsScore", 736u) \
    X("TrackManiaPlayer", "curCheckpoint", 740u) \
    X("TrackManiaLocalPlayer", "curCheckpoint", 740u) \
    X("TrackManiaPlayer", "averageRank", 748u) \
    X("TrackManiaLocalPlayer", "averageRank", 748u) \
    X("TrackManiaPlayer", "currentRaceRank", 752u) \
    X("TrackManiaLocalPlayer", "currentRaceRank", 752u) \
    X("TrackManiaPlayer", "currentRoundRank", 756u) \
    X("TrackManiaLocalPlayer", "currentRoundRank", 756u) \
    X("TrackManiaPlayer", "raceState", 788u) \
    X("TrackManiaLocalPlayer", "raceState", 788u) \
    X("TrackManiaPlayer", "readyToGoNext", 792u) \
    X("TrackManiaLocalPlayer", "readyToGoNext", 792u) \
    X("TrackManiaPlayer", "tmRoundNum", 796u) \
    X("TrackManiaLocalPlayer", "tmRoundNum", 796u) \
    X("TrackManiaPlayer", "offsetFromBestAtCurrentCP", 800u) \
    X("TrackManiaLocalPlayer", "offsetFromBestAtCurrentCP", 800u) \
    X("TrackManiaPlayer", "curCheckpointCount", 820u) \
    X("TrackManiaLocalPlayer", "curCheckpointCount", 820u) \
    X("TrackManiaPlayer", "curLap", 824u) \
    X("TrackManiaLocalPlayer", "curLap", 824u) \
    X("TrackManiaPlayer", "checkpointTimeScores", 760u) \
    X("TrackManiaLocalPlayer", "checkpointTimeScores", 760u) \
    X("TrackManiaPlayer", "bestCheckpointTimeScores", 768u) \
    X("TrackManiaLocalPlayer", "bestCheckpointTimeScores", 768u) \
    X("TrackManiaPlayer", "wishSpectator", 112u) \
    X("TrackManiaLocalPlayer", "wishSpectator", 112u) \
    X("TrackManiaPlayer", "forcedSpectator", 116u) \
    X("TrackManiaLocalPlayer", "forcedSpectator", 116u) \
    X("TrackManiaPlayer", "spectatorCount", 124u) \
    X("TrackManiaLocalPlayer", "spectatorCount", 124u) \
    X("TrackManiaPlayer", "spectatorMode", 128u) \
    X("TrackManiaLocalPlayer", "spectatorMode", 128u) \
    X("TrackManiaLocalPlayer", "respawnCount", 708u) \
    X("TrackManiaLocalPlayer", "spawnLoc", 580u) \
    X("TrackManiaLocalPlayer", "respawnLoc", 628u) \
    X("TrackManiaLocalPlayer", "raceTime", 688u) \
    X("TrackManiaLocalPlayer", "raceStartTime", 684u) \
    X("TrackManiaLocalPlayer", "lapStartTime", 696u) \
    X("TrackManiaLocalPlayer", "minRespawns", 712u) \
    X("TrackManiaLocalPlayer", "nbCompleted", 716u) \
    X("TrackManiaLocalPlayer", "maxCompleted", 720u) \
    X("TrackManiaLocalPlayer", "isCurCheckpointRespawnable", 744u) \
    X("TrackManiaLocalPlayer", "currentTime", 776u) \
    X("TrackManiaLocalPlayer", "curLapCheckpointCount", 816u) \
    X("TrackManiaLocalPlayer", "raceFinished", 828u) \
    X("TrackManiaLocalPlayer", "displaySpeed", 832u) \
    X("TrackManiaLocalPlayer", "finishNotPassed", 836u) \
    X("TrackManiaLocalPlayer", "countdownTime", 916u) \
    X("PickerGame", "isPickEnabled", 344u) \
    X("PickerGame", "inputPos", 28u) \
    X("PickerGame", "pickPos", 104u) \
    X("PickerGame", "pickNormal", 128u) \
    X("PickerGame", "pickDistance", 204u) \
    X("PickerCustom", "inputPos", 28u) \
    X("PickerCustom", "pickPos", 104u) \
    X("PickerCustom", "pickNormal", 128u) \
    X("PickerCustom", "pickDistance", 204u) \
    X("TrackManiaRace", "challenge", race_record::Challenge) \
    X("TrackManiaRaceNet", "challenge", 196u) \
    X("TrackManiaRace", "inGameClipPlayer", race_record::InGameClipPlayer) \
    X("TrackManiaRaceNet", "inGameClipPlayer", 160u) \
    X("TrackManiaRace", "globalClipPlayer", race_record::GlobalClipPlayer) \
    X("TrackManiaRaceNet", "globalClipPlayer", 164u) \
    X("TrackManiaRaceNet", "players", 36u) \
    X("PhysicalContact", "materialId", contact_record::Material) \
    X("PhysicalContact", "contactSurfaceNormal", contact_record::Normal) \
    X("PhysicalContact", "contactRelativeLocalDistance", \
      contact_record::LocalDistance) \
    X("PhysicalContact", "contactRelativeLocalLinearSpeed", \
      contact_record::LocalSpeed) \
    X("PhysicalContact", "localReplacement", contact_record::Replacement) \
    X("PhysicalContact", "applyForces", contact_record::AppliesForces) \
    X("PhysicalContact", "contactMaterialId", contact_record::OtherMaterial)

// X(name, kind, bytes, whether an object of a script holds it by itself and
// not behind a pointer). Numbers that have names are here too.
#define FOREVERVALIDATOR_SCRIPT_TYPES(X) \
    X("string", Text, 8u, false) \
    X("Nat3", Plain, 12u, true) \
    X("Vec2", Plain, 8u, true) \
    X("Vec3", Plain, 12u, true) \
    X("Mat3", Plain, 36u, true) \
    X("Iso4", Plain, 48u, true) \
    X("Quat", Plain, 16u, true) \
    X("Color", Plain, 16u, true) \
    X("ReadableStream", Stream, 32u, false) \
    X("WritableStream", Stream, 32u, false) \
    X("CheckPointTimeScore", Plain, 8u, true) \
    X("array", List, 12u, false) \
    X("GameCamVal", Plain, 96u, false) \
    X("Interpolation", Plain, 4u, true) \
    X("FuncKeysReal", Object, 4u, false) \
    X("TexFilter", Plain, 4u, true) \
    X("PlugBitmap", Host, 4u, true) \
    X("Type", Plain, 4u, true) \
    X("MediaTrackerBlock", Host, 4u, true) \
    X("MediaTrackerTrack", Host, 4u, true) \
    X("MediaTrackerClip", Host, 4u, true) \
    X("MediaTrackerClipGroup", Host, 4u, true) \
    X("MediaTrackerClipPlayer", Host, 4u, true) \
    X("BlockGroup", Host, 4u, true) \
    X("SpawnPointAlterMethod", Plain, 4u, true) \
    X("BlockTriggerActivationMethod", Plain, 4u, true) \
    X("RespawnCapability", Plain, 4u, true) \
    X("BlockSettings", Host, 4u, true) \
    X("CardinalDir", Plain, 4u, true) \
    X("BlockType", Plain, 4u, true) \
    X("WaypointType", Plain, 4u, true) \
    X("FlagOption", Plain, 4u, true) \
    X("GameBlockState", Host, 4u, true) \
    X("GameBlock", Host, 4u, true) \
    X("ParameterSet", Host, 4u, true) \
    X("TriggerGroup", Host, 4u, true) \
    X("GameChallenge", Host, 4u, true) \
    X("HmsStateDyna", Host, 4u, true) \
    X("HmsDyna", Host, 4u, true) \
    X("ShockModel", Plain, 4u, true) \
    X("SteerModel", Plain, 4u, true) \
    X("PlugSurfaceMaterialId", Plain, 4u, true) \
    X("VehicleCarTuning", Host, 4u, true) \
    X("VehicleCarTunings", Host, 4u, true) \
    X("RealTimeState", Host, 4u, true) \
    X("State", Host, 4u, true) \
    X("SimulationWheel", Host, 4u, true) \
    X("GearboxState", Plain, 4u, true) \
    X("VehicleCarState", Host, 4u, true) \
    X("Engine", Host, 4u, true) \
    X("BurnoutState", Plain, 4u, true) \
    X("TurboType", Plain, 4u, true) \
    X("VehicleMaterial", Host, 4u, true) \
    X("VehicleCar", Host, 4u, true) \
    X("SpectatorMode", Plain, 4u, true) \
    X("RaceState", Plain, 4u, true) \
    X("TrackManiaLocalPlayer", Host, 4u, true) \
    X("TrackManiaPlayer", Host, 4u, true) \
    X("PickerGame", Host, 4u, true) \
    X("PickerCustom", Host, 4u, true) \
    X("TrackManiaRaceNet", Host, 4u, true) \
    X("TrackManiaRace", Host, 4u, true) \
    X("BindInputEvent", Host, 4u, true) \
    X("InputType", Plain, 4u, true) \
    X("VehicleInputEvent", Host, 4u, true) \
    X("ContactObjectType", Plain, 4u, true) \
    X("PhysicalContact", Host, 4u, true) \
    X("Console", Host, 4u, true)

namespace forevervalidator::scripts {

// What one of these gives a script that is no more than a look at something
// (ScriptHost::Answer).
enum class HostAnswer : std::uint32_t { None, Number, Object };

enum class HostFunction : std::uint32_t {
#define FV_SCRIPT_FUNCTION(name, declaration) name,
    FOREVERVALIDATOR_SCRIPT_FUNCTIONS(FV_SCRIPT_FUNCTION)
#undef FV_SCRIPT_FUNCTION
    Count,
};

}  // namespace forevervalidator::scripts

#endif
