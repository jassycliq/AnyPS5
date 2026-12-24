#include "TexelAddressing.hpp"
#include "FloatArithmetic.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdlib>

namespace ShaderReference {

namespace {

constexpr std::int64_t FarPosition = std::int64_t{1} << 46;

std::int64_t floorDivide(std::int64_t value, std::int64_t divisor) { return value / divisor - (value % divisor < 0 ? 1 : 0); }

std::int64_t folded(std::int64_t texel) { return texel < 0 ? -1 - texel : texel; }

bool mirrorsOnce(AxisClamp clamp) { return clamp == AxisClamp::MirrorOnceTexel || clamp == AxisClamp::MirrorOnceHalfBorder || clamp == AxisClamp::MirrorOnceBorder; }

bool stopsHalfway(AxisClamp clamp) { return clamp == AxisClamp::ClampHalfBorder || clamp == AxisClamp::MirrorOnceHalfBorder; }

std::int32_t clampedTexel(std::int64_t texel, std::int64_t size, AxisClamp clamp, bool linear) {
    if (clamp == AxisClamp::Wrap) return static_cast<std::int32_t>(texel - floorDivide(texel, size) * size);
    if (clamp == AxisClamp::Mirror) {
        const auto phase = texel - floorDivide(texel, 2 * size) * 2 * size;
        return static_cast<std::int32_t>(phase < size ? phase : 2 * size - 1 - phase);
    }
    if (mirrorsOnce(clamp)) texel = folded(texel);
    const bool toEdge = clamp == AxisClamp::ClampTexel || clamp == AxisClamp::MirrorOnceTexel || (stopsHalfway(clamp) && !linear);
    if (toEdge) return static_cast<std::int32_t>(std::clamp<std::int64_t>(texel, 0, size - 1));
    return texel < 0 || texel >= size ? BorderTexel : static_cast<std::int32_t>(texel);
}

using Direction = std::array<std::int64_t, 3>;

Direction directionOf(std::uint32_t face, std::int64_t s, std::int64_t t, std::int64_t major) {
    switch (face) {
    case 0: return {major, -t, -s};
    case 1: return {-major, -t, s};
    case 2: return {s, major, t};
    case 3: return {s, -major, -t};
    case 4: return {s, -t, major};
    default: return {-s, -t, -major};
    }
}

}

bool Repeats(AxisClamp clamp) { return clamp == AxisClamp::Wrap || clamp == AxisClamp::Mirror; }

AxisClamp WithoutRepeat(AxisClamp clamp) {
    if (clamp == AxisClamp::Wrap) return AxisClamp::ClampTexel;
    return clamp == AxisClamp::Mirror ? AxisClamp::MirrorOnceTexel : clamp;
}

std::int64_t SubtexelPosition(std::uint32_t coordinate, std::uint32_t scale, bool truncates, bool repeats) {
    if (IsNan<Single>(coordinate) || (repeats && IsInfinite<Single>(coordinate))) return 0;
    const auto value = Expand<Single>(coordinate);
    if (value.exponent > 0) return repeats ? 0 : value.negative ? -FarPosition : FarPosition;
    const auto position = static_cast<std::int64_t>(RoundShift(value.significand * scale * static_cast<std::uint64_t>(Subtexels), -value.exponent, truncates ? Rounding::TowardNegative : Rounding::NearestEven, value.negative));
    return value.negative ? -position : position;
}

AxisTexels UnclampedTexels(std::int64_t position, bool linear) {
    const auto start = linear ? position - Subtexels / 2 : position;
    const auto texel = floorDivide(start, Subtexels);
    const auto low = static_cast<std::int32_t>(std::clamp<std::int64_t>(texel, -(1 << 30), 1 << 30));
    return {{low, low + 1}, linear ? static_cast<std::uint32_t>(start - texel * Subtexels) : 0u};
}

AxisTexels ClampedTexels(std::int64_t position, std::uint32_t size, AxisClamp clamp, bool linear) {
    const auto end = static_cast<std::int64_t>(size) * Subtexels;
    if (stopsHalfway(clamp) && linear) position = std::clamp(position, clamp == AxisClamp::ClampHalfBorder ? std::int64_t{0} : -end, end);
    const auto start = linear ? position - Subtexels / 2 : position;
    const auto texel = floorDivide(start, Subtexels);
    return {{clampedTexel(texel, size, clamp, linear), clampedTexel(texel + 1, size, clamp, linear)}, linear ? static_cast<std::uint32_t>(start - texel * Subtexels) : 0u};
}

FaceTexel AcrossFaceEdge(std::uint32_t face, std::int32_t x, std::int32_t y, std::uint32_t size) {
    const auto edge = static_cast<std::int64_t>(size);
    const auto direction = directionOf(face, 2 * std::int64_t{x} + 1 - edge, 2 * std::int64_t{y} + 1 - edge, edge);
    std::size_t axis = 0;
    for (std::size_t other = 1; other < direction.size(); ++other) {
        if (std::llabs(direction[other]) > std::llabs(direction[axis])) axis = other;
    }
    const auto major = std::llabs(direction[axis]);
    const auto next = static_cast<std::uint32_t>(axis * 2u + (direction[axis] < 0 ? 1u : 0u));
    std::int64_t s = 0;
    std::int64_t t = 0;
    switch (next) {
    case 0: s = -direction[2]; t = -direction[1]; break;
    case 1: s = direction[2]; t = -direction[1]; break;
    case 2: s = direction[0]; t = direction[2]; break;
    case 3: s = direction[0]; t = -direction[2]; break;
    case 4: s = direction[0]; t = -direction[1]; break;
    default: s = -direction[0]; t = -direction[1]; break;
    }
    const auto texelAt = [&](std::int64_t value) { return static_cast<std::uint32_t>(std::clamp<std::int64_t>((value + major) * edge / (2 * major), 0, edge - 1)); };
    return {next, texelAt(s), texelAt(t)};
}

}
