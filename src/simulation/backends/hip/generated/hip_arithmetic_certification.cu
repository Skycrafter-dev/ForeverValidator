// Generated from src/simulation/backends/cuda/cuda_arithmetic_certification.cu by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#include "simulation/backends/hip/generated/hip_backend.h"

#include "engine/core/binary32_math.h"
#include "simulation/backends/hip/generated/hip_exact_math.cuh"
#include "simulation/backends/hip/generated/hip_rng.cuh"

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstring>
#include <limits>
#include <vector>

namespace forevervalidator::simulation {
namespace {

enum ArithmeticOperation : std::uint32_t {
    Sqrt = 0u,
    Sin,
    Cos,
    SinCosSin,
    SinCosCos,
    Asin,
    Acos,
    Atan2,
    Exp,
    Fmod,
    FromUnsigned,
    TruncateUnsigned,
    RandomState,
    RandomNatural,
    OperationCount,
    Quotient = OperationCount,  // (only in pairs)
};

struct ArithmeticOutputs {
    std::uint32_t bits[OperationCount]{};
};

struct PairMismatch {
    std::uint32_t input = UINT32_MAX;
    std::uint32_t operation = 0u;
    std::uint32_t expected = 0u;
    std::uint32_t actual = 0u;
};

struct SquareRootMismatch {
    std::uint32_t input = UINT32_MAX;
    std::uint32_t expected = 0u;
    std::uint32_t actual = 0u;
};

__device__ std::uint32_t FloatBits(float value) {
    return __float_as_uint(value);
}

__global__ void ArithmeticKernel(
        const std::uint32_t *inputs,
        ArithmeticOutputs *outputs,
        std::uint32_t count) {
    const std::uint32_t index =
            blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const std::uint32_t bits = inputs[index];
    const float unit =
            __uint2float_rn(bits & 0x00ffffffu) /
            16777215.0f;
    const float signedUnit =
            (bits & 0x80000000u) != 0u ? -unit : unit;
    const float angle = signedUnit * 120.0f;
    const float positive = unit * 100000.0f;
    const float divisor = 0.125f + unit * 31.875f;
    ArithmeticOutputs result;
    result.bits[Sqrt] =
            FloatBits(hip::exact::Sqrt(positive));
    result.bits[Sin] = FloatBits(hip::exact::Sin(angle));
    result.bits[Cos] = FloatBits(hip::exact::Cos(angle));
    const hip::exact::SinCosResult sinCos =
            hip::exact::SinCos(angle);
    result.bits[SinCosSin] = FloatBits(sinCos.sine);
    result.bits[SinCosCos] = FloatBits(sinCos.cosine);
    result.bits[Asin] =
            FloatBits(hip::exact::Asin(signedUnit));
    result.bits[Acos] =
            FloatBits(hip::exact::Acos(signedUnit));
    result.bits[Atan2] = FloatBits(hip::exact::Atan2(
            signedUnit, 1.0f - 2.0f * unit));
    result.bits[Exp] =
            FloatBits(hip::exact::Exp(signedUnit * 100.0f));
    result.bits[Fmod] =
            FloatBits(hip::exact::Fmod(angle, divisor));
    result.bits[FromUnsigned] = FloatBits(
            hip::exact::FromUnsignedInteger(bits));
    result.bits[TruncateUnsigned] =
            hip::exact::TruncateToUint32Modulo(
                    signedUnit * 8589934592.0f);
    std::uint32_t randomState = bits;
    result.bits[RandomNatural] = hip::rng::Natural(
            randomState, bits & 0xffu,
            (bits & 0xffu) + ((bits >> 8u) & 0x3ffu));
    result.bits[RandomState] = randomState;
    outputs[index] = result;
}

__global__ void ExhaustiveSquareRootKernel(
        SquareRootMismatch *mismatch) {
    const std::uint64_t first =
            static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
            threadIdx.x;
    const std::uint64_t stride =
            static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    constexpr std::uint64_t LastNonnegative = 0x7f800000ull;
    for (std::uint64_t bits = first;
         bits <= LastNonnegative;
         bits += stride) {
        const float value =
                __uint_as_float(static_cast<std::uint32_t>(bits));
        const std::uint32_t expected = __float_as_uint(
                __double2float_rn(
                        sqrt(static_cast<double>(value))));
        const std::uint32_t actual =
                __float_as_uint(sqrtf(value));
        if (expected != actual &&
            atomicCAS(
                    &mismatch->input,
                    UINT32_MAX,
                    static_cast<std::uint32_t>(bits)) ==
                    UINT32_MAX) {
            mismatch->expected = expected;
            mismatch->actual = actual;
        }
    }
}

constexpr std::uint32_t PairPasses = 7u;
constexpr std::uint32_t PairLargest = 0x42000000u;  // 32

__device__ std::uint32_t MixOnCard(std::uint32_t value) {
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    value ^= value >> 16u;
    return value;
}

// The functions in pairs of binary32 values against the binary64 ways, for the
// binary32 values from 0 to 32 that belong to the pass, with both signs, and
// for as many quotients.
__global__ void PairFunctionsKernel(PairMismatch *mismatch,
                                    std::uint32_t pass) {
    const std::uint32_t first =
            (blockIdx.x * blockDim.x + threadIdx.x) * PairPasses + pass;
    const std::uint32_t stride = gridDim.x * blockDim.x * PairPasses;
    const auto check = [&](std::uint32_t operation, std::uint32_t input,
                           float actual, float expected) {
        if (FloatBits(actual) != FloatBits(expected) &&
            atomicCAS(&mismatch->input, UINT32_MAX, input) == UINT32_MAX) {
            mismatch->operation = operation;
            mismatch->expected = FloatBits(expected);
            mismatch->actual = FloatBits(actual);
        }
    };
    using namespace hip::exact;
    for (std::uint32_t bits = first; bits <= PairLargest; bits += stride) {
        const std::uint32_t input = bits | (MixOnCard(bits) & 0x80000000u);
        const float value = __uint_as_float(input);
        const SinCosResult wide = detail::SinCosWide<>(value);
        const SinCosResult both = SinCos(value);
        check(Sin, input, hip::exact::Sin(value), wide.sine);
        check(Cos, input, hip::exact::Cos(value), wide.cosine);
        check(SinCosSin, input, both.sine, wide.sine);
        check(SinCosCos, input, both.cosine, wide.cosine);
        if (fabsf(value) <= 1.0f) {
            check(Asin, input, hip::exact::Asin(value),
                  detail::AsinWide<>(value));
        }
        const float left = __uint_as_float(MixOnCard(input + 0x9e3779b9u));
        const float right = __uint_as_float(MixOnCard(input + 0x3c6ef372u));
        check(Quotient, input, DivideRounded(left, right),
              detail::DivideWide<>(left, right));
    }
}

std::uint32_t Bits(float value) {
    std::uint32_t result = 0u;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

std::uint32_t Mix(std::uint32_t value) {
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    value ^= value >> 16u;
    return value;
}

std::array<std::uint32_t, OperationCount> CpuOutputs(
        std::uint32_t bits) {
    const float unit =
            Binary32::FromUnsignedInteger(bits & 0x00ffffffu) /
            16777215.0f;
    const float signedUnit =
            (bits & 0x80000000u) != 0u ? -unit : unit;
    const float angle = signedUnit * 120.0f;
    const float positive = unit * 100000.0f;
    const float divisor = 0.125f + unit * 31.875f;
    std::array<std::uint32_t, OperationCount> result{};
    result[Sqrt] = Bits(CIsqrt(positive));
    result[Sin] = Bits(CIsin(angle));
    result[Cos] = Bits(CIcos(angle));
    result[SinCosSin] = result[Sin];
    result[SinCosCos] = result[Cos];
    result[Asin] = Bits(CIasin(signedUnit));
    result[Acos] = Bits(CIacos(signedUnit));
    result[Atan2] =
            Bits(CIatan2(signedUnit, 1.0f - 2.0f * unit));
    result[Exp] = Bits(CIexp(signedUnit * 100.0f));
    result[Fmod] = Bits(CIfmod(angle, divisor));
    result[FromUnsigned] =
            Bits(Binary32::FromUnsignedInteger(bits));
    result[TruncateUnsigned] =
            Binary32::TruncateToUint32Modulo(
                    signedUnit * 8589934592.0f);
    std::uint32_t randomState = bits;
    randomState = randomState * 214013u + 2531011u;
    const std::uint32_t randomValue =
            (randomState >> 16u) & 0x7fffu;
    const std::uint32_t minimum = bits & 0xffu;
    const std::uint32_t range =
            ((bits >> 8u) & 0x3ffu) + 1u;
    const float unitRandom =
            Binary32::FromUnsignedInteger(randomValue) / 32768.0f;
    const float scaledRange =
            unitRandom * Binary32::FromUnsignedInteger(range);
    result[RandomNatural] = static_cast<std::uint32_t>(
            scaledRange +
            Binary32::FromUnsignedInteger(minimum));
    result[RandomState] = randomState;
    return result;
}

}  // namespace

HipArithmeticCertification CertifyHipArithmetic(
        std::uint32_t sampleCount, bool everyValue) noexcept {
    HipArithmeticCertification result;
    if (sampleCount == 0u) {
        result.diagnostic = "HIP arithmetic sample count is zero";
        return result;
    }
    try {
        std::vector<std::uint32_t> inputs(sampleCount);
        std::vector<ArithmeticOutputs> outputs(sampleCount);
        for (std::uint32_t index = 0u; index < sampleCount; ++index) {
            inputs[index] = Mix(index + 0x9e3779b9u);
        }
        std::uint32_t *deviceInputs = nullptr;
        ArithmeticOutputs *deviceOutputs = nullptr;
        SquareRootMismatch *deviceSquareRootMismatch = nullptr;
        PairMismatch *devicePairMismatch = nullptr;
        hipError_t error = hipMalloc(
                reinterpret_cast<void **>(&deviceInputs),
                inputs.size() * sizeof(inputs[0]));
        if (error == hipSuccess) {
            error = hipMalloc(
                    reinterpret_cast<void **>(&deviceOutputs),
                    outputs.size() * sizeof(outputs[0]));
        }
        if (error == hipSuccess) {
            error = hipMalloc(
                    reinterpret_cast<void **>(
                            &deviceSquareRootMismatch),
                    sizeof(*deviceSquareRootMismatch));
        }
        if (error == hipSuccess) {
            error = hipMemset(
                    deviceSquareRootMismatch,
                    0xff,
                    sizeof(*deviceSquareRootMismatch));
        }
        if (error == hipSuccess) {
            error = hipMalloc(reinterpret_cast<void **>(&devicePairMismatch),
                               sizeof(*devicePairMismatch));
        }
        if (error == hipSuccess) {
            error = hipMemset(devicePairMismatch, 0xff,
                               sizeof(*devicePairMismatch));
        }
        if (error == hipSuccess) {
            error = hipMemcpy(
                    deviceInputs, inputs.data(),
                    inputs.size() * sizeof(inputs[0]),
                    hipMemcpyHostToDevice);
        }
        if (error == hipSuccess) {
            constexpr std::uint32_t BlockSize = 256u;
            ArithmeticKernel<<<
                    (sampleCount + BlockSize - 1u) / BlockSize,
                    BlockSize>>>(
                    deviceInputs, deviceOutputs, sampleCount);
            error = hipGetLastError();
        }
        if (error == hipSuccess) {
            ExhaustiveSquareRootKernel<<<4096u, 256u>>>(
                    deviceSquareRootMismatch);
            error = hipGetLastError();
        }
        const std::uint32_t passes = everyValue ? PairPasses : 1u;
        for (std::uint32_t pass = 0u; pass < passes && error == hipSuccess;
             ++pass) {
            PairFunctionsKernel<<<4096u, 256u>>>(devicePairMismatch, pass);
            error = hipGetLastError();
            if (error == hipSuccess) error = hipDeviceSynchronize();
        }
        if (error == hipSuccess) {
            error = hipMemcpy(
                    outputs.data(), deviceOutputs,
                    outputs.size() * sizeof(outputs[0]),
                    hipMemcpyDeviceToHost);
        }
        SquareRootMismatch squareRootMismatch;
        if (error == hipSuccess) {
            error = hipMemcpy(
                    &squareRootMismatch,
                    deviceSquareRootMismatch,
                    sizeof(squareRootMismatch),
                    hipMemcpyDeviceToHost);
        }
        PairMismatch pairMismatch;
        if (error == hipSuccess) {
            error = hipMemcpy(&pairMismatch, devicePairMismatch,
                               sizeof(pairMismatch), hipMemcpyDeviceToHost);
        }
        hipFree(devicePairMismatch);
        hipFree(deviceSquareRootMismatch);
        hipFree(deviceOutputs);
        hipFree(deviceInputs);
        if (error != hipSuccess) {
            result.diagnostic = std::string(
                    "HIP arithmetic certification failed: ") +
                    hipGetErrorString(error);
            return result;
        }
        constexpr std::uint64_t NonnegativeBinary32Values =
                0x7f800001ull;
        result.checkedValues += NonnegativeBinary32Values;
        if (squareRootMismatch.input != UINT32_MAX) {
            ++result.mismatchedValues;
            result.firstMismatchOperation = Sqrt;
            result.firstMismatchInput =
                    squareRootMismatch.input;
            result.expectedBits =
                    squareRootMismatch.expected;
            result.actualBits =
                    squareRootMismatch.actual;
        }
        result.checkedValues += static_cast<std::uint64_t>(
                PairLargest / PairPasses + 1u) * passes;
        if (pairMismatch.input != UINT32_MAX) {
            if (result.mismatchedValues == 0u) {
                result.firstMismatchOperation = pairMismatch.operation;
                result.firstMismatchInput = pairMismatch.input;
                result.expectedBits = pairMismatch.expected;
                result.actualBits = pairMismatch.actual;
            }
            ++result.mismatchedValues;
        }
        for (std::uint32_t index = 0u;
             index < sampleCount;
             ++index) {
            const auto expected = CpuOutputs(inputs[index]);
            for (std::uint32_t operation = 0u;
                 operation < OperationCount;
                 ++operation) {
                ++result.checkedValues;
                if (expected[operation] !=
                    outputs[index].bits[operation]) {
                    if (result.mismatchedValues == 0u) {
                        result.firstMismatchOperation = operation;
                        result.firstMismatchInput = inputs[index];
                        result.expectedBits = expected[operation];
                        result.actualBits =
                                outputs[index].bits[operation];
                    }
                    ++result.mismatchedValues;
                }
            }
        }
        result.passed = result.mismatchedValues == 0u;
        result.diagnostic = result.passed
                ? "HIP arithmetic certification passed"
                : "HIP arithmetic certification found bitwise mismatches";
        return result;
    } catch (...) {
        result.diagnostic =
                "HIP arithmetic certification allocation failed";
        return result;
    }
}

}  // namespace forevervalidator::simulation
