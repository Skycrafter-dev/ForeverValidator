// Host ownership and validation for the immutable reference view. Only
// points/arcs and the exit direction need uploading for device judging.
#ifndef FOREVERVALIDATOR_EXPERIMENTAL_NATIVE_SEARCH_PATH_REFERENCE_H
#define FOREVERVALIDATOR_EXPERIMENTAL_NATIVE_SEARCH_PATH_REFERENCE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <forevervalidator/experimental/native_search_path.h>

namespace forevervalidator::experimental::search_path {

class PreparedReference {
public:
    using Point = std::array<double, 3>;
    PreparedReference(const std::vector<Point> &points, std::int64_t startMs,
                      std::uint32_t tickMs)
        : startMs_(startMs), tickMs_(tickMs) {
        if (startMs < 0 || startMs > INT32_MAX || tickMs == 0u ||
            tickMs > 1000u || points.size() < 2u || points.size() > kMaxPoints) {
            throw std::invalid_argument("The reference needs a finite, consecutive and bounded path.");
        }
        // Validate the original sample extent independently of idle-tail
        // removal: a stationary tail cannot be used to fake a lead.
        sampledThroughMs_ = startMs + static_cast<std::int64_t>(points.size() - 1u) * tickMs;
        points_.reserve(points.size());
        for (const Point &point : points) {
            const Position p{point[0], point[1], point[2]};
            if (!PositionIsValid(p)) {
                throw std::invalid_argument("The reference needs a finite, consecutive and bounded path.");
            }
            points_.push_back(p);
        }
        while (points_.size() > 2u &&
               LengthSquared(Sub(points_.back(), points_[points_.size() - 2u])) <= kTiny*kTiny) {
            points_.pop_back();
        }
        arcs_.resize(points_.size());
        for (std::size_t i = 1u; i < points_.size(); ++i) {
            const auto v = Sub(points_[i], points_[i - 1u]);
            const auto length = ::sqrt(LengthSquared(v));
            arcs_[i] = arcs_[i - 1u] + length;
            if (length > kTiny) exit_ = {v.x/length, v.y/length, v.z/length};
        }
        if (Length() < 0.01) {
            throw std::invalid_argument("The reference car does not move within this path window.");
        }
    }

    std::int64_t StartMs() const { return startMs_; }
    std::int64_t SampledThroughMs() const { return sampledThroughMs_; }
    std::uint32_t TickMs() const { return tickMs_; }
    std::size_t Ticks() const { return points_.size() - 1u; }
    double Length() const { return arcs_.back(); }
    Reference View() const {
        return {points_.data(), arcs_.data(), exit_, static_cast<std::uint32_t>(points_.size())};
    }

private:
    std::vector<Position> points_;
    std::vector<double> arcs_;
    Position exit_{};
    std::int64_t startMs_ = 0;
    std::int64_t sampledThroughMs_ = 0;
    std::uint32_t tickMs_ = 0u;
};

}  // namespace forevervalidator::experimental::search_path

#endif
