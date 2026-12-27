#include "simulation/backends/optimized_cpu/optimized_cpu_compiled_tuning_curve.h"

#include <cfenv>
#include <cmath>
#include <cstring>
#include <new>
#include <utility>

#include "engine/core/binary32_math.h"
#include "engine/core/func_keys_real.h"

namespace forevervalidator::simulation {
namespace {

constexpr float CurveKeyEpsilon = 1.0e-5f;

class FloatingEnvironmentRestore final {
public:
    FloatingEnvironmentRestore() noexcept
        : captured_(std::fegetenv(&environment_) == 0) {}

    ~FloatingEnvironmentRestore() {
        if (captured_) {
            std::fesetenv(&environment_);
        }
    }

    FloatingEnvironmentRestore(const FloatingEnvironmentRestore &) = delete;
    FloatingEnvironmentRestore &operator=(
            const FloatingEnvironmentRestore &) = delete;

    bool Established(void) const noexcept { return captured_; }

private:
    std::fenv_t environment_{};
    bool captured_ = false;
};

struct CompiledBound {
    float value = 0.0f;
    bool raisesInexact = false;
};

CompiledBound BuildBound(float position, bool upper) noexcept {
    std::feclearexcept(FE_ALL_EXCEPT);
    volatile double widePosition = static_cast<double>(position);
    volatile double wideEpsilon = static_cast<double>(CurveKeyEpsilon);
    volatile double source = upper
            ? widePosition + wideEpsilon
            : widePosition - wideEpsilon;
    const float value = Binary32::FromDouble(source);
    return {
            value,
            std::fetestexcept(FE_INEXACT) != 0,
    };
}

}  // namespace

bool OptimizedCpuCompiledTuningCurve::TryBuild(
        const CFuncKeysReal &curve) noexcept {
    const FloatingEnvironmentRestore floatingEnvironmentRestore;
    if (!floatingEnvironmentRestore.Established()) {
        Clear();
        return false;
    }
    try {
        OptimizedCpuCompiledTuningCurve rebuilt;
        rebuilt.source_ = &curve;
        rebuilt.sourceStorageRevision_ = curve.StorageRevision();
        rebuilt.interpolation_ =
                static_cast<unsigned>(curve.Interpolation());
        rebuilt.isConstant_ =
                curve.Interpolation() == CFuncKeysReal::Constant;
        const std::size_t count = curve.KeyCount();
        rebuilt.keyCount_ = count;
        rebuilt.positionsAreNondecreasing_ = true;
        for (std::size_t index = 0u; index < count; ++index) {
            const float position = curve.XAt(index);
            if (!std::isfinite(position)) {
                Clear();
                return false;
            }
            if (index != 0u && curve.XAt(index - 1u) > position) {
                rebuilt.positionsAreNondecreasing_ = false;
            }
        }
        if (count != 0u) {
            rebuilt.onlyValue_ = curve.ValueAt(0u);
        }
        if (count >= 2u) {
            const CompiledBound lowest = BuildBound(curve.XAt(0u), false);
            const CompiledBound highest =
                    BuildBound(curve.XAt(count - 1u), true);
            rebuilt.lowerBound_ = lowest.value;
            rebuilt.lowerClampRaisesInexact_ = lowest.raisesInexact;
            rebuilt.upperClampRaisesInexact_ =
                    lowest.raisesInexact || highest.raisesInexact;
            bool raisesInexact = rebuilt.upperClampRaisesInexact_;
            rebuilt.intervals_.resize(count - 1u);
            for (std::size_t index = 0u; index + 1u < count; ++index) {
                const CompiledBound upper =
                        BuildBound(curve.XAt(index + 1u), true);
                raisesInexact = raisesInexact ||
                        BuildBound(curve.XAt(index), false).raisesInexact ||
                        upper.raisesInexact;
                Interval &interval = rebuilt.intervals_[index];
                interval.upperBound = upper.value;
                interval.position = curve.XAt(index);
                interval.span = curve.XAt(index + 1u) - curve.XAt(index);
                interval.value = curve.ValueAt(index);
                interval.nextValue = curve.ValueAt(index + 1u);
                interval.blends =
                        std::fabs(interval.span) >= CurveKeyEpsilon;
                interval.raisesInexact = raisesInexact;
            }
            rebuilt.isSearchable_ = rebuilt.positionsAreNondecreasing_;
        }
        *this = std::move(rebuilt);
        return true;
    } catch (const std::bad_alloc &) {
        Clear();
        return false;
    }
}

void OptimizedCpuCompiledTuningCurve::Clear(void) noexcept {
    source_ = nullptr;
    intervals_.clear();
    sourceStorageRevision_ = 0u;
    lastInterval_ = 0u;
    keyCount_ = 0u;
    interpolation_ = 0u;
    lowerBound_ = 0.0f;
    onlyValue_ = 0.0f;
    isConstant_ = false;
    isSearchable_ = false;
    positionsAreNondecreasing_ = false;
    lowerClampRaisesInexact_ = false;
    upperClampRaisesInexact_ = false;
}

bool OptimizedCpuCompiledTuningCurve::IsFor(
        const CFuncKeysReal &curve) const noexcept {
    return source_ == &curve &&
           sourceStorageRevision_ == curve.StorageRevision() &&
           interpolation_ == static_cast<unsigned>(curve.Interpolation());
}

std::size_t OptimizedCpuCompiledTuningCurve::FindInterval(
        float input) const noexcept {
    std::size_t first = 0u;
    std::size_t last = intervals_.size() - 1u;
    while (first < last) {
        const std::size_t middle = first + (last - first) / 2u;
        if (input <= intervals_[middle].upperBound) {
            last = middle;
        } else {
            first = middle + 1u;
        }
    }
    return first;
}

void OptimizedCpuCompiledTuningCurve::RaiseInexactStatus(void) noexcept {
    std::feraiseexcept(FE_INEXACT);
}

float OptimizedCpuCompiledTuningCurve::ConvertSubnormal(
        double converted) noexcept {
    return Binary32::FromDouble(converted);
}

float OptimizedCpuCompiledTuningCurve::EvaluateUncommon(
        float input, bool constant) const noexcept {
    const std::uint32_t magnitude = Magnitude(input);
    const bool orderedFastInput = positionsAreNondecreasing_ &&
            (magnitude == 0u ||
             (magnitude >= SmallestNormal && magnitude < InfinityBits));
    if (source_ != nullptr && !orderedFastInput) {
        unsigned long keyIndex = 0ul;
        unsigned long nextKeyIndex = 1ul;
        float blend = 0.0f;
        float value = input;
        source_->GetRealAt(
                input,
                value,
                keyIndex,
                nextKeyIndex,
                blend,
                constant ? CFuncKeysReal::Constant : source_->Interpolation(),
                1);
        return value;
    }
    return keyCount_ == 0u ? 0.0f : onlyValue_;
}

}  // namespace forevervalidator::simulation
