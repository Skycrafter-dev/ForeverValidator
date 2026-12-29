#ifndef FOREVERVALIDATOR_CUDA_TUNING_CUH
#define FOREVERVALIDATOR_CUDA_TUNING_CUH

#include <type_traits>

#include "simulation/backends/cuda/cuda_exact_math.cuh"
#include "simulation/backends/cuda/cuda_static_configuration.h"

namespace forevervalidator::simulation::cuda::tuning {

template<typename T>
__device__ inline const T *Section(
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaStaticConfigurationSection &section) {
    const auto *base =
            reinterpret_cast<const unsigned char *>(configuration);
    return reinterpret_cast<const T *>(base + section.offset);
}

// The keys that some curves were looked up between, four bits a curve. The next
// lookup starts there: a car's speed hardly changes from one substep to the
// next. Any value is right.
struct CurveKeys {
    std::uint32_t words[2] = {0u, 0u};
};

namespace detail {

// Any curve and any input.
template <typename = void>
__device__ FOREVERVALIDATOR_GPU_RARE float EvaluateAny(
        const CudaPackedStaticConfigurationHeader *configuration,
        CudaTuningCurveId id,
        float input,
        bool forceConstant) {
    const auto *curves =
            reinterpret_cast<const CudaTuningCurve *>(
                    &configuration->tuning.curves);
    const CudaTuningCurve &curve =
            curves[static_cast<std::uint32_t>(id)];
    if (curve.keyCount == 0u) {
        return 0.0f;
    }
    const CudaTuningCurveKey *allKeys =
            Section<CudaTuningCurveKey>(
                    configuration, configuration->curveKeys);
    const CudaTuningCurveKey *keys = allKeys + curve.firstKey;
    if (curve.keyCount == 1u) {
        return keys[0].value;
    }
    constexpr float KeyEpsilon = 1.0e-5f;
    // One operation on two binary32 values is exact in binary64 before the
    // final binary32 rounding, so this preserves the former wide result.
    const auto lowerBound = [](float value) {
        return value - KeyEpsilon;
    };
    const auto upperBound = [](float value) {
        return value + KeyEpsilon;
    };
    std::uint32_t keyIndex = 0u;
    std::uint32_t nextKeyIndex = 0u;
    if (input < lowerBound(keys[0].position)) {
        keyIndex = 0u;
        nextKeyIndex = 0u;
    } else if (input >
               upperBound(keys[curve.keyCount - 1u].position)) {
        keyIndex = curve.keyCount - 1u;
        nextKeyIndex = keyIndex;
    } else if ((curve.reserved &
                CudaTuningCurvePositionsNondecreasing) != 0u &&
               !isnan(input)) {
        std::uint32_t first = 1u;
        std::uint32_t last = curve.keyCount;
        while (first < last) {
            const std::uint32_t middle =
                    first + (last - first) / 2u;
            if (input <=
                upperBound(keys[middle].position)) {
                last = middle;
            } else {
                first = middle + 1u;
            }
        }
        keyIndex = first - 1u;
        nextKeyIndex = first;
    } else {
        std::uint32_t current = 0u;
        for (std::uint32_t scanned = 0u;
             scanned <= curve.keyCount; ++scanned) {
            const std::uint32_t next =
                    current + 1u < curve.keyCount
                    ? current + 1u
                    : 0u;
            const float lower =
                    lowerBound(keys[current].position);
            const float upper =
                    upperBound(keys[next].position);
            if (!isnan(input) && !isnan(lower) &&
                !isnan(upper) && input >= lower &&
                input <= upper) {
                keyIndex = current;
                nextKeyIndex = next;
                break;
            }
            current = next;
            if (scanned == curve.keyCount) {
                keyIndex = current;
                nextKeyIndex =
                        current + 1u < curve.keyCount
                        ? current + 1u
                        : 0u;
            }
        }
    }
    float blend = 0.0f;
    if (keyIndex != nextKeyIndex) {
        const float firstPosition = keys[keyIndex].position;
        const float span =
                keys[nextKeyIndex].position - firstPosition;
        blend = fabsf(span) >= KeyEpsilon
                ? exact::Divide(input - firstPosition, span)
                : 0.0f;
    }
    if (keyIndex == nextKeyIndex || forceConstant ||
        curve.interpolation ==
                static_cast<std::uint32_t>(
                        ReplayTuningCurveInterpolation::Constant)) {
        return keys[keyIndex].value;
    }
    const float firstValue = keys[keyIndex].value;
    const float nextValue = keys[nextKeyIndex].value;
    return (1.0f - blend) * firstValue +
           blend * nextValue;
}

// Where CurveKeys holds a curve, 16 for the curves it does not hold.
__device__ constexpr std::uint32_t KeptPlace(CudaTuningCurveId id) {
    switch (id) {
    case CudaTuningCurveId::MaxSideFrictionFromSpeed: return 0u;
    case CudaTuningCurveId::SteeringDriveTorqueFromSpeed: return 1u;
    case CudaTuningCurveId::SteerSlowDownFromSpeed: return 2u;
    case CudaTuningCurveId::SuspensionDamperAbsorbModulation: return 3u;
    case CudaTuningCurveId::SlipResponseAccelFromSpeed: return 4u;
    case CudaTuningCurveId::SlipResponseSlippingAccelFromSpeed: return 5u;
    case CudaTuningCurveId::ReverseGearAccelFromSpeed: return 6u;
    case CudaTuningCurveId::BurnoutRolloverLateralFromSpeedRatio: return 7u;
    case CudaTuningCurveId::BurnoutRolloverFromSpeed: return 8u;
    case CudaTuningCurveId::LateralContactSlowDownFromSpeed: return 9u;
    case CudaTuningCurveId::RolloverLateralFromSpeed: return 10u;
    case CudaTuningCurveId::RolloverLateralCoefficientFromAngle: return 11u;
    case CudaTuningCurveId::AirControlZScale: return 12u;
    case CudaTuningCurveId::WaterFrictionFromSpeed: return 13u;
    default: return 16u;
    }
}

}  // namespace detail

__device__ inline float Evaluate(
        const CudaPackedStaticConfigurationHeader *configuration,
        CudaTuningCurveId id,
        float input,
        bool forceConstant = false,
        CurveKeys *kept = nullptr) {
#if !FOREVERVALIDATOR_GPU_KEPT_CURVES
    return detail::EvaluateAny<>(configuration, id, input, forceConstant);
#else
    const CudaTuningCurve &curve =
            reinterpret_cast<const CudaTuningCurve *>(
                    &configuration->tuning.curves)[
                    static_cast<std::uint32_t>(id)];
    const std::uint32_t count = curve.keyCount;
    const CudaTuningCurveKey *keys =
            Section<CudaTuningCurveKey>(
                    configuration, configuration->curveKeys) +
            curve.firstKey;
    if (count == 1u) {
        return keys[0].value;
    }
    if (count - 2u > 14u ||
        (curve.reserved & CudaTuningCurvePositionsNondecreasing) == 0u ||
        isnan(input)) {
        return detail::EvaluateAny<>(configuration, id, input, forceConstant);
    }
    constexpr float KeyEpsilon = 1.0e-5f;
    // The first key above the input, as EvaluateAny finds it, from where it
    // was the time before.
    const std::uint32_t place = detail::KeptPlace(id);
    const bool keeps = kept != nullptr && place < 16u;
    const std::uint32_t shift = (place & 7u) * 4u;
    std::uint32_t index = 0u;
    if (keeps) {
        index = (kept->words[place >> 3u & 1u] >> shift) & 15u;
        if (index > count - 2u) index = count - 2u;
    }
    const std::uint32_t before = index;
    CudaTuningCurveKey first = keys[index];
    CudaTuningCurveKey next = keys[index + 1u];
    bool above = false;
    while (true) {
        if (!(input <= next.position + KeyEpsilon)) {
            if (index + 2u == count) {
                above = true;
                break;
            }
            ++index;
            first = next;
            next = keys[index + 1u];
        } else if (index != 0u && input <= first.position + KeyEpsilon) {
            --index;
            next = first;
            first = keys[index];
        } else {
            break;
        }
    }
    if (keeps && index != before) {
        kept->words[place >> 3u & 1u] ^= (index ^ before) << shift;
    }
    if (above) {
        return next.value;
    }
    if ((index == 0u && input < first.position - KeyEpsilon) ||
        forceConstant ||
        curve.interpolation ==
                static_cast<std::uint32_t>(
                        ReplayTuningCurveInterpolation::Constant)) {
        return first.value;
    }
    const float span = next.position - first.position;
    const float blend = fabsf(span) >= KeyEpsilon
            ? exact::Divide(input - first.position, span)
            : 0.0f;
    return (1.0f - blend) * first.value + blend * next.value;
#endif
}

__device__ inline float SpeedInput(float speed) {
    return speed * 3.6f;
}

__device__ inline float EvaluateSpeed(
        const CudaPackedStaticConfigurationHeader *configuration,
        CudaTuningCurveId id,
        float speed,
        bool forceConstant = false,
        CurveKeys *kept = nullptr) {
    return Evaluate(
            configuration, id, SpeedInput(speed),
            forceConstant, kept);
}

__device__ inline const float *TransmissionValues(
        const CudaPackedStaticConfigurationHeader *configuration,
        CudaTransmissionArrayId id,
        std::uint32_t &count) {
    const auto *arrays =
            reinterpret_cast<const CudaTransmissionArray *>(
                    &configuration->tuning.gearedDrive.
                            transmissionArrays);
    const CudaTransmissionArray &array =
            arrays[static_cast<std::uint32_t>(id)];
    count = array.valueCount;
    return Section<float>(
                   configuration,
                   configuration->transmissionValues) +
           array.firstValue;
}

}  // namespace forevervalidator::simulation::cuda::tuning

#endif
