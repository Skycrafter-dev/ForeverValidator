#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_GEOMETRY_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_GEOMETRY_H

#include "engine/scripts/script_math.h"

// The game's functions for places and colours, as scripts call them: every
// step rounds to a float, in the order of the game.
namespace forevervalidator::scripts::geometry {

struct Vector {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

// The lines of a rotation one after the other.
struct Matrix {
    float m[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
};

struct Quaternion {
    float w = 1.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

FV_SCRIPT_HD inline float Dot(float ax, float ay, float bx, float by) {
    const float x = ax * bx;
    const float y = ay * by;
    return y + x;
}

FV_SCRIPT_HD inline float Length(float x, float y) {
    const float square = x * x + y * y;
    return math::Sqrt(square);
}

// The mod gives atan2 its arguments in this order.
FV_SCRIPT_HD inline float Angle(float ax, float ay, float bx, float by) {
    const float along = bx * ax + by * ay;
    const float across = by * ax - ay * bx;
    return math::Atan2(along, across);
}

FV_SCRIPT_HD inline float Dot(const Vector &a, const Vector &b) {
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}

FV_SCRIPT_HD inline float Distance(const Vector &a, const Vector &b) {
    const Vector apart{a.x - b.x, a.y - b.y, a.z - b.z};
    return math::Sqrt(Dot(apart, apart));
}

FV_SCRIPT_HD inline float Angle(const Vector &a, const Vector &b) {
    const float squares = Dot(a, a) * Dot(b, b);
    return math::Acos(Dot(a, b) / math::Sqrt(squares));
}

FV_SCRIPT_HD inline Vector Turn(const Matrix &by, const Vector &v) {
    const float *m = by.m;
    return {(m[0] * v.x + m[1] * v.y) + m[2] * v.z,
            (m[3] * v.x + m[4] * v.y) + m[5] * v.z,
            (m[6] * v.x + m[7] * v.y) + m[8] * v.z};
}

FV_SCRIPT_HD inline Vector Move(const Matrix &turn, const Vector &place,
                                const Vector &v) {
    const Vector turned = Turn(turn, v);
    return {turned.x + place.x, turned.y + place.y, turned.z + place.z};
}

FV_SCRIPT_HD inline Matrix Product(const Matrix &left, const Matrix &right) {
    Matrix result;
    for (int line = 0; line < 9; line += 3) {
        for (int column = 0; column < 3; ++column) {
            result.m[line + column] =
                    (left.m[line] * right.m[column] +
                     left.m[line + 1] * right.m[3 + column]) +
                    left.m[line + 2] * right.m[6 + column];
        }
    }
    return result;
}

FV_SCRIPT_HD inline Matrix Transposed(const Matrix &value) {
    Matrix result;
    for (int index = 0; index < 9; ++index) {
        result.m[index] = value.m[index % 3 * 3 + index / 3];
    }
    return result;
}

FV_SCRIPT_HD inline bool Invert(Matrix *value) {
    float *m = value->m;
    const float parts[9] = {
            m[8] * m[4] - m[5] * m[7], m[2] * m[7] - m[1] * m[8],
            m[1] * m[5] - m[2] * m[4], m[6] * m[5] - m[3] * m[8],
            m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
            m[3] * m[7] - m[6] * m[4], m[1] * m[6] - m[0] * m[7],
            m[0] * m[4] - m[1] * m[3],
    };
    const float size =
            (m[0] * parts[0] + m[3] * parts[1]) + m[6] * parts[2];
    if (size == 0.0f) return false;
    const float inverse = 1.0f / size;
    for (int index = 0; index < 9; ++index) m[index] = parts[index] * inverse;
    return true;
}

// Turns around the axis X, Y or Z (0 to 2).
FV_SCRIPT_HD inline Matrix Rotated(const Matrix &value, int axis,
                                   float angle) {
    const float sine = math::Sin(angle);
    const float cosine = math::Cos(angle);
    // The two lines that change; `second` gets the sine of `first`.
    const int first = axis == 0 ? 3 : axis == 1 ? 6 : 0;
    const int second = axis == 0 ? 6 : axis == 1 ? 0 : 3;
    Matrix result = value;
    for (int column = 0; column < 3; ++column) {
        const float one = value.m[first + column];
        const float other = value.m[second + column];
        result.m[first + column] = other * -sine + one * cosine;
        result.m[second + column] = other * cosine + one * sine;
    }
    return result;
}

FV_SCRIPT_HD inline Matrix MatrixOf(const Quaternion &q) {
    const float x2 = q.x * 2.0f;
    const float y2 = q.y * 2.0f;
    const float z2 = q.z * 2.0f;
    const float wx = q.w * x2;
    const float wy = q.w * y2;
    const float wz = q.w * z2;
    const float xx = q.x * x2;
    const float xy = q.x * y2;
    const float xz = q.x * z2;
    const float yy = q.y * y2;
    const float yz = q.y * z2;
    const float zz = q.z * z2;
    Matrix result;
    result.m[0] = (1.0f - yy) - zz;
    result.m[1] = xy - wz;
    result.m[2] = xz + wy;
    result.m[3] = xy + wz;
    result.m[4] = (1.0f - xx) - zz;
    result.m[5] = yz - wx;
    result.m[6] = xz - wy;
    result.m[7] = yz + wx;
    result.m[8] = (1.0f - xx) - yy;
    return result;
}

FV_SCRIPT_HD inline Quaternion QuaternionOf(const Matrix &value) {
    const float *m = value.m;
    const float trace = (m[0] + m[4]) + m[8];
    if (trace > 0.0f) {
        const float root = math::Sqrt(trace + 1.0f);
        const float scale = 0.5f / root;
        return {root * 0.5f, (m[7] - m[5]) * scale, (m[2] - m[6]) * scale,
                (m[3] - m[1]) * scale};
    }
    int i = m[0] < m[4] ? 1 : 0;
    if (m[i * 4] < m[8]) i = 2;
    const int j = (i + 1) % 3;
    const int k = (j + 1) % 3;
    const float root =
            math::Sqrt((m[i * 4] - (m[k * 4] + m[j * 4])) + 1.0f);
    const float scale = 0.5f / root;
    float parts[3] = {};
    parts[i] = root * 0.5f;
    parts[j] = (m[i * 3 + j] + m[j * 3 + i]) * scale;
    parts[k] = (m[i * 3 + k] + m[k * 3 + i]) * scale;
    return {(m[k * 3 + j] - m[j * 3 + k]) * scale, parts[0], parts[1],
            parts[2]};
}

// First `b`, then `a`, as rotations.
FV_SCRIPT_HD inline Quaternion Product(const Quaternion &a,
                                       const Quaternion &b) {
    return {b.w * a.w - ((a.y * b.y + a.x * b.x) + a.z * b.z),
            ((a.x * b.w + a.w * b.x) + b.z * a.y) - b.y * a.z,
            ((a.y * b.w + b.y * a.w) + a.z * b.x) - b.z * a.x,
            ((b.z * a.w + a.z * b.w) + b.y * a.x) - a.y * b.x};
}

// The game gives the negative of the usual one, which is the same rotation.
FV_SCRIPT_HD inline Quaternion OfYawPitchRoll(float yaw, float pitch,
                                              float roll) {
    const float sinYaw = math::Sin(yaw * 0.5f);
    const float cosYaw = math::Cos(yaw * 0.5f);
    const float sinRoll = math::Sin(roll * 0.5f);
    const float cosRoll = math::Cos(roll * 0.5f);
    const float sinPitch = math::Sin(pitch * 0.5f);
    const float cosPitch = math::Cos(pitch * 0.5f);
    const float sines = sinRoll * sinYaw;
    const float cosines = cosRoll * cosYaw;
    const float rolled = sinRoll * cosYaw;
    const float yawed = cosRoll * sinYaw;
    return {sines * sinPitch - cosines * cosPitch,
            -sines * cosPitch - cosines * sinPitch,
            -rolled * sinPitch - yawed * cosPitch,
            yawed * sinPitch - rolled * cosPitch};
}

FV_SCRIPT_HD inline Vector YawPitchRoll(const Quaternion &q) {
    constexpr float close = 1e-5f;
    constexpr float quarter = 1.5707963705062866f;
    const float half = q.z * q.w + q.y * q.x;
    const float above = half - 0.5f;
    if (math::Magnitude(static_cast<double>(above)) <
                static_cast<double>(close) ||
        !math::IsNegative(static_cast<double>(above))) {
        return {math::Atan2(q.x, q.w) * -2.0f, 0.0f, quarter};
    }
    const float below = half + 0.5f;
    if (math::Magnitude(static_cast<double>(below)) <
                static_cast<double>(close) ||
        math::IsNegative(static_cast<double>(below))) {
        const float turn = math::Atan2(q.x, q.w);
        return {turn + turn, 0.0f, -quarter};
    }
    const float zz = q.z * q.z;
    const float yawSine = (q.w * q.y - q.z * q.x) * 2.0f;
    const float yawCosine = 1.0f - (q.y * q.y + zz) * 2.0f;
    const float pitchSine = (q.w * q.x - q.z * q.y) * 2.0f;
    const float pitchCosine = 1.0f - (q.x * q.x + zz) * 2.0f;
    return {math::Atan2(yawSine, yawCosine),
            math::Atan2(pitchSine, pitchCosine),
            math::GameAsin(half + half)};
}

// ---- Colours, all of 0 to 1 -----------------------------------------------

namespace detail {

inline constexpr float ColourClose = 1e-5f;

FV_SCRIPT_HD inline bool Near(float a, float b) {
    return math::Magnitude(static_cast<double>(a - b)) <
           static_cast<double>(ColourClose);
}

FV_SCRIPT_HD inline float Hue(const Vector &rgb, float most, float span) {
    float hue = Near(rgb.x, most)   ? (rgb.y - rgb.z) / span
                : Near(rgb.y, most) ? (rgb.z - rgb.x) / span + 2.0f
                                    : (rgb.x - rgb.y) / span + 4.0f;
    hue = hue / 6.0f;
    return hue < 0.0f ? hue + 1.0f : hue;
}

FV_SCRIPT_HD inline float Part(float low, float high, float hue) {
    if (hue > 1.0f) {
        hue = hue - 1.0f;
    } else if (hue < 0.0f) {
        hue = hue + 1.0f;
    }
    constexpr double third = 2.0 / 3.0;
    if (static_cast<double>(hue) < 1.0 / 6.0) {
        return (high - low) * hue * 6.0f + low;
    }
    if (hue < 0.5f) return high;
    if (static_cast<double>(hue) < third) {
        return (high - low) *
                       static_cast<float>(third - static_cast<double>(hue)) *
                       6.0f +
               low;
    }
    return low;
}

}  // namespace detail

FV_SCRIPT_HD inline Vector HueSaturationValue(const Vector &rgb) {
    const float most0 = rgb.x > rgb.y ? rgb.x : rgb.y;
    const float most = most0 > rgb.z ? most0 : rgb.z;
    const float least0 = rgb.x < rgb.y ? rgb.x : rgb.y;
    const float least = least0 < rgb.z ? least0 : rgb.z;
    const float span = most - least;
    const float saturation =
            detail::Near(most, 0.0f) ? 0.0f : span / most;
    return {detail::Near(span, 0.0f) ? 0.0f : detail::Hue(rgb, most, span),
            saturation, most};
}

FV_SCRIPT_HD inline Vector HueSaturationLightness(const Vector &rgb) {
    const float most0 = rgb.x > rgb.y ? rgb.x : rgb.y;
    const float most = most0 > rgb.z ? most0 : rgb.z;
    const float least0 = rgb.x < rgb.y ? rgb.x : rgb.y;
    const float least = least0 < rgb.z ? least0 : rgb.z;
    const float span = most - least;
    const float sum = most + least;
    const float lightness = sum * 0.5f;
    if (detail::Near(span, 0.0f)) return {0.0f, 0.0f, lightness};
    return {detail::Hue(rgb, most, span),
            lightness > 0.5f ? span / (2.0f - sum) : span / sum, lightness};
}

FV_SCRIPT_HD inline Vector OfHueSaturationValue(const Vector &hsv) {
    const float value = hsv.z;
    if (detail::Near(hsv.y, 0.0f)) return {value, value, value};
    const float hue = detail::Near(hsv.x, 1.0f) ? 0.0f : hsv.x * 6.0f;
    const float whole = static_cast<float>(
            math::Floor(static_cast<double>(hue)));
    const float rest = hue - whole;
    const float low = (1.0f - hsv.y) * value;
    const float falling = (1.0f - hsv.y * rest) * value;
    const float rising = (1.0f - (1.0f - rest) * hsv.y) * value;
    switch (math::ToInt32(static_cast<double>(whole))) {
    case 0: return {value, rising, low};
    case 1: return {falling, value, low};
    case 2: return {low, value, rising};
    case 3: return {low, falling, value};
    case 4: return {rising, low, value};
    default: return {value, low, falling};
    }
}

FV_SCRIPT_HD inline Vector OfHueSaturationLightness(const Vector &hsl) {
    const float lightness = hsl.z;
    if (detail::Near(hsl.y, 0.0f)) return {lightness, lightness, lightness};
    const float high = lightness < 0.5f
                               ? (hsl.y + 1.0f) * lightness
                               : (hsl.y + lightness) - hsl.y * lightness;
    const float low = (lightness + lightness) - high;
    const float third = 1.0f / 3.0f;
    return {detail::Part(low, high, hsl.x + third),
            detail::Part(low, high, hsl.x),
            detail::Part(low, high, hsl.x - third)};
}

}  // namespace forevervalidator::scripts::geometry

#endif
