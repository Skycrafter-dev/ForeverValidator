#ifndef FOREVERVALIDATOR_CUDA_BACKEND_H
#define FOREVERVALIDATOR_CUDA_BACKEND_H

#include <forevervalidator/validation.h>

namespace forevervalidator::simulation {

struct CudaArithmeticCertification {
    bool passed = false;
    std::uint64_t checkedValues = 0u;
    std::uint64_t mismatchedValues = 0u;
    std::uint32_t firstMismatchOperation = 0u;
    std::uint32_t firstMismatchInput = 0u;
    std::uint32_t expectedBits = 0u;
    std::uint32_t actualBits = 0u;
    std::string diagnostic;
};

CudaBackendDiagnostics QueryCudaRuntimeDiagnostics() noexcept;
// The functions in pairs of binary32 values are tried with every seventh value,
// or with every one.
CudaArithmeticCertification CertifyCudaArithmetic(
        std::uint32_t sampleCount, bool everyValue = false) noexcept;

}  // namespace forevervalidator::simulation

#endif
