#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include "engine/core/cmw_nod.h"
#include "engine/core/mw_id.h"
struct OptimizedCpuVehicleForceAccess;

class CFunc : public CMwNod {
public:
    CFunc(void);
    ~CFunc(void) override;
};

class CFuncKeys : public CFunc {
public:
    CFuncKeys(void);
    ~CFuncKeys(void) override;
    void GetPreviousKey(float x, unsigned long &keyIndex) const;
    void GetBoundingIndices(float x,
                            unsigned long &keyIndex,
                            unsigned long &nextKeyIndex,
                            int searchForward) const;
    int ComputeBlendCoef(float x,
                         unsigned long &keyIndex,
                         unsigned long &nextKeyIndex,
                         float &blendCoef,
                         int searchForward) const;
    virtual void RemoveKey(unsigned long index);
    virtual void Reset(void);
    virtual void AddKey(float x);
    unsigned long InsertKeyX(float x);
    virtual const CMwId *MwGetId(void) const;
    unsigned long KeyCount(void) const;
    float XAt(unsigned long index) const;
    std::uint64_t StorageRevision(void) const noexcept;
    // The number of the last change of any curve in this process.
    static std::uint64_t LatestStorageRevision(void) noexcept {
        return latestStorageRevision_.load(std::memory_order_relaxed);
    }

protected:
    friend struct OptimizedCpuVehicleForceAccess;

    void MarkStorageChanged(void) noexcept;

    std::vector<float> keyPositions;
    CMwId id;
    std::uint64_t storageRevision_ = 0u;

private:
    inline static std::atomic<std::uint64_t> latestStorageRevision_{0u};
};

class CFuncKeysReal : public CFuncKeys {
public:
    enum ERealInterp {
        Linear,
        Constant,
    };

    struct Key {
        float x = 0.0f;
        float value = 0.0f;
    };

    CFuncKeysReal(void);
    ~CFuncKeysReal(void) override;
    void GetRealAt(float x,
                   float &out,
                   unsigned long &keyIndex,
                   unsigned long &nextKeyIndex,
                   float &blendCoef,
                   ERealInterp interpolation,
                   int searchForward) const;
    void GetValue(float x, float &out, unsigned long &keyIndex) const;
    float GetValue(float x, unsigned long *keyIndex) const;
    void RemoveKey(unsigned long index) override;
    void AddKeyReal(float x, float value);
    unsigned long InsertKeyReal(float x, float value);
    void Reset(void) override;
    void AddKey(float x) override;
    float ValueAt(unsigned long index) const;
    ERealInterp Interpolation(void) const;
    void SetInterpolation(ERealInterp interpolation);
    void SetKeys(std::vector<Key> keys, ERealInterp interpolation);

private:
    friend struct OptimizedCpuVehicleForceAccess;

    std::vector<float> values;
    ERealInterp interpolationMode = Linear;
};
