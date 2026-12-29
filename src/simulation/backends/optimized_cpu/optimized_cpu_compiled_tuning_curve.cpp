#include "simulation/backends/optimized_cpu/optimized_cpu_compiled_tuning_curve.h"

#include <cfenv>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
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
        const bool isConstant =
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
            constexpr float Infinity =
                    std::numeric_limits<float>::infinity();
            // The lowest bound itself belongs to the first key.
            const float belowLowest = std::nextafter(lowest.value, -Infinity);
            bool raisesInexact =
                    lowest.raisesInexact || highest.raisesInexact;
            rebuilt.intervals_.resize(count + 1u);
            Interval &before = rebuilt.intervals_.front();
            before.above = -Infinity;
            before.upTo = belowLowest;
            before.value = curve.ValueAt(0u);
            before.raisesInexact = lowest.raisesInexact;
            Interval &after = rebuilt.intervals_.back();
            after.above = highest.value;
            after.upTo = std::numeric_limits<float>::max();
            after.value = curve.ValueAt(count - 1u);
            after.raisesInexact = raisesInexact;
            float above = belowLowest;
            for (std::size_t index = 0u; index + 1u < count; ++index) {
                const CompiledBound upper =
                        BuildBound(curve.XAt(index + 1u), true);
                raisesInexact = raisesInexact ||
                        BuildBound(curve.XAt(index), false).raisesInexact ||
                        upper.raisesInexact;
                Interval &interval = rebuilt.intervals_[index + 1u];
                interval.above = above;
                interval.upTo = upper.value;
                interval.position = curve.XAt(index);
                interval.span = curve.XAt(index + 1u) - curve.XAt(index);
                interval.value = curve.ValueAt(index);
                interval.nextValue = curve.ValueAt(index + 1u);
                interval.isFlat = isConstant ||
                        !(std::fabs(interval.span) >= CurveKeyEpsilon);
                if (interval.isFlat && !isConstant) {
                    const float blend = 0.0f;
                    interval.value = (1.0f - blend) * interval.value +
                                     blend * interval.nextValue;
                }
                interval.raisesInexact = raisesInexact;
                above = upper.value;
            }
            rebuilt.isSearchable_ = rebuilt.positionsAreNondecreasing_;
        } else if (count == 1u) {
            // A single key holds everywhere.
            Interval &everywhere = rebuilt.current_;
            everywhere.above = -std::numeric_limits<float>::infinity();
            everywhere.upTo = std::numeric_limits<float>::max();
            everywhere.value = rebuilt.onlyValue_;
        }
        rebuilt.isNeverNegative_ = rebuilt.HasNoNegativeValue();
        *this = std::move(rebuilt);
        return true;
    } catch (const std::bad_alloc &) {
        Clear();
        return false;
    }
}

void OptimizedCpuCompiledTuningCurve::Clear(void) noexcept {
    current_ = {};
    source_ = nullptr;
    intervals_.clear();
    sourceStorageRevision_ = 0u;
    keyCount_ = 0u;
    interpolation_ = 0u;
    onlyValue_ = 0.0f;
    isSearchable_ = false;
    positionsAreNondecreasing_ = false;
    isNeverNegative_ = false;
}

bool OptimizedCpuCompiledTuningCurve::IsFor(
        const CFuncKeysReal &curve) const noexcept {
    return source_ == &curve &&
           sourceStorageRevision_ == curve.StorageRevision() &&
           interpolation_ == static_cast<unsigned>(curve.Interpolation());
}

float OptimizedCpuCompiledTuningCurve::EvaluateElsewhere(
        float input) const noexcept {
    const std::uint32_t magnitude = Magnitude(input);
    if (!isSearchable_ ||
        (magnitude != 0u &&
         (magnitude < SmallestNormal || magnitude >= InfinityBits))) {
        return EvaluateUncommon(input);
    }
    // Every other input belongs to one interval.
    std::size_t first = 0u;
    std::size_t last = intervals_.size() - 1u;
    while (first < last) {
        const std::size_t middle = first + (last - first) / 2u;
        if (input <= intervals_[middle].upTo) {
            last = middle;
        } else {
            first = middle + 1u;
        }
    }
    current_ = intervals_[first];
    return Evaluate(input);
}

float OptimizedCpuCompiledTuningCurve::Evaluate(
        float input, Piece &piece) const noexcept {
    const float result = Evaluate(input);
    if (!(input > current_.above) || !(input <= current_.upTo)) {
        piece = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
        return result;
    }
    piece = {current_.above, current_.upTo,  current_.position,
             current_.span,  current_.value, current_.nextValue};
    if (current_.isFlat) {
        // Whatever the input, b is zero and the value stays.
        piece.position = -std::numeric_limits<float>::max();
        piece.span = std::numeric_limits<float>::infinity();
        piece.nextValue = -0.0f;
    }
    return result;
}

bool OptimizedCpuCompiledTuningCurve::HasNoNegativeValue(void) const noexcept {
    const auto isPlain = [](float value) {
        return std::isfinite(value) && !(value == 0.0f && std::signbit(value));
    };
    if (!isSearchable_) {
        return keyCount_ == 1u && isPlain(onlyValue_) && onlyValue_ >= 0.0f;
    }
    for (const Interval &interval : intervals_) {
        if (!isPlain(interval.value) || !isPlain(interval.nextValue)) {
            return false;
        }
        if (interval.upTo < 0.0f) {
            continue;
        }
        if (interval.isFlat) {
            if (!(interval.value >= 0.0f)) {
                return false;
            }
            continue;
        }
        // On a line the ends tell it, which lie a little beyond the keys.
        const float start = interval.above < 0.0f ? 0.0f : interval.above;
        for (const float input : {start, interval.upTo}) {
            const float blend = (input - interval.position) / interval.span;
            if (!((1.0f - blend) * interval.value +
                          blend * interval.nextValue >= 0.0f)) {
                return false;
            }
        }
    }
    return true;
}

void OptimizedCpuCompiledTuningCurve::RaiseInexactStatus(void) noexcept {
    std::feraiseexcept(FE_INEXACT);
}

float OptimizedCpuCompiledTuningCurve::ConvertSubnormal(
        double converted) noexcept {
    return Binary32::FromDouble(converted);
}

float OptimizedCpuCompiledTuningCurve::EvaluateUncommon(
        float input) const noexcept {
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
                source_->Interpolation(),
                1);
        return value;
    }
    return keyCount_ == 0u ? 0.0f : onlyValue_;
}

}  // namespace forevervalidator::simulation
