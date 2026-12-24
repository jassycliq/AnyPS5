#ifndef CORE_SHADER_RECOMPILER_IMAGEOVERWRITE_HPP
#define CORE_SHADER_RECOMPILER_IMAGEOVERWRITE_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <utility>

namespace ShaderRecompiler {

inline constexpr std::uint32_t NoOverwriteRegister = 0xffffffffu;

struct ImageOverwriteAxis {
    std::uint32_t groupAxis = 0;
    std::uint32_t tile = 0;
    std::uint32_t offsetRegister = NoOverwriteRegister;
    std::uint32_t boundRegister = NoOverwriteRegister;
    std::uint32_t boundImmediate = 0;
    std::uint32_t maxLane = 0;
    bool operator==(const ImageOverwriteAxis& other) const = default;
};

struct ImageOverwriteRange {
    std::uint32_t groupAxis = 0;
    std::uint32_t scale = 0;
    std::int32_t minLane = 0;
    std::int32_t maxLane = 0;
    std::uint32_t bits = 0;
    bool operator==(const ImageOverwriteRange& other) const = default;
};

struct ImageOverwrite {
    bool proved = false;
    std::uint32_t fullGroups = 0;
    std::array<ImageOverwriteAxis, 2> axes{};
    std::array<ImageOverwriteRange, 4> ranges{};
    bool operator==(const ImageOverwrite& other) const = default;
};

struct ImageOverwriteDispatch {
    std::array<std::uint32_t, 3> groups{};
    std::array<std::uint32_t, 3> partialThreads{};
    std::array<std::uint32_t, 16> userData{};
    std::uint32_t userCount = 0;
};

[[nodiscard]] inline bool ImageOverwriteCovers(const ImageOverwrite& proof, const ImageOverwriteDispatch& dispatch, std::uint32_t width, std::uint32_t height) {
    if (!proof.proved) return false;
    for (std::uint32_t axis = 0; axis < 3; ++axis) {
        if (dispatch.groups[axis] == 0u) return false;
        if ((proof.fullGroups & (1u << axis)) != 0u && dispatch.partialThreads[axis] != 0u) return false;
    }
    for (const auto& range : proof.ranges) {
        if (range.bits == 0u) continue;
        if (range.groupAxis >= 3u || range.minLane < 0 || dispatch.groups[range.groupAxis] == 0u) return false;
        const auto largest = std::uint64_t{range.scale} * (dispatch.groups[range.groupAxis] - 1u) + static_cast<std::uint64_t>(std::max(range.maxLane, 0));
        if (largest >= (std::uint64_t{1} << range.bits)) return false;
    }
    const std::array<std::uint32_t, 2> extent{width, height};
    for (std::size_t index = 0; index < proof.axes.size(); ++index) {
        const auto& axis = proof.axes[index];
        if (axis.groupAxis >= 3u || axis.tile == 0u) return false;
        if (axis.offsetRegister != NoOverwriteRegister && (axis.offsetRegister >= dispatch.userCount || axis.offsetRegister >= dispatch.userData.size() || dispatch.userData[axis.offsetRegister] != 0u)) return false;
        if (axis.boundRegister != NoOverwriteRegister && (axis.boundRegister >= dispatch.userCount || axis.boundRegister >= dispatch.userData.size())) return false;
        const auto groups = std::uint64_t{dispatch.groups[axis.groupAxis]};
        if (std::uint64_t{axis.tile} * groups + axis.maxLane >= (std::uint64_t{1} << 31u)) return false;
        auto covered = std::uint64_t{axis.tile} * groups;
        if (axis.boundRegister != NoOverwriteRegister) covered = std::min<std::uint64_t>(covered, dispatch.userData[axis.boundRegister]);
        if (axis.boundImmediate != 0u) covered = std::min<std::uint64_t>(covered, axis.boundImmediate);
        if (covered < extent[index]) return false;
    }
    return true;
}


// Where a compute program's stores and atomics through one buffer V# can land, proved from the IR:
// every write's index and byte offset (offset + soffset + the instruction offset) is affine in the
// workgroup ID plus at most one user-data register each, with per-lane terms bounded by the lane
// extremes. A term covers the writes that share its group coefficients and registers; `endLane`
// is one past the last byte the widest of them writes. `ranges` are the same truncation guards
// ImageOverwrite carries.
struct BufferStoreForm {
    std::array<std::int64_t, 3> group{};
    std::uint32_t uniform = NoOverwriteRegister;
    std::int64_t minLane = 0;
    std::int64_t endLane = 0;
    bool operator==(const BufferStoreForm& other) const = default;
};

struct BufferStoreTerm {
    BufferStoreForm index;
    BufferStoreForm byte;
    bool operator==(const BufferStoreTerm& other) const = default;
};

struct BufferStoreBound {
    bool proved = false;
    std::uint32_t termCount = 0;
    std::array<BufferStoreTerm, 4> terms{};
    std::array<ImageOverwriteRange, 4> ranges{};
    bool operator==(const BufferStoreBound& other) const = default;
};

// The byte range, relative to the V#'s base, that a direct dispatch's writes through the V# stay
// in: only for a linear V# (no swizzle) without ADD_TID, whose `stride` is word 1's stride field.
// Nothing when a guard fails or a term's addresses could wrap past 32 bits.
[[nodiscard]] inline std::optional<std::pair<std::uint64_t, std::uint64_t>> BufferStoreRange(const BufferStoreBound& proof, const ImageOverwriteDispatch& dispatch, std::uint32_t stride) {
    if (!proof.proved || proof.termCount == 0u || proof.termCount > proof.terms.size()) return std::nullopt;
    for (std::uint32_t axis = 0; axis < 3; ++axis) {
        if (dispatch.groups[axis] == 0u) return std::nullopt;
    }
    for (const auto& range : proof.ranges) {
        if (range.bits == 0u) continue;
        if (range.groupAxis >= 3u || range.minLane < 0 || range.bits >= 32u) return std::nullopt;
        const auto largest = std::uint64_t{range.scale} * (dispatch.groups[range.groupAxis] - 1u) + static_cast<std::uint64_t>(std::max(range.maxLane, 0));
        if (largest >= (std::uint64_t{1} << range.bits)) return std::nullopt;
    }
    constexpr std::int64_t Limit = std::int64_t{1} << 40;
    const auto span = [&](const BufferStoreForm& form, std::int64_t& low, std::int64_t& high) {
        if (form.minLane < -Limit || form.endLane > Limit || form.minLane > form.endLane) return false;
        low = form.minLane;
        high = form.endLane;
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
            const auto coefficient = form.group[axis];
            const auto last = static_cast<std::int64_t>(dispatch.groups[axis] - 1u);
            if (coefficient == 0 || last == 0) continue;
            if (coefficient > Limit || coefficient < -Limit || (coefficient < 0 ? -coefficient : coefficient) > Limit / last) return false;
            (coefficient > 0 ? high : low) += coefficient * last;
        }
        if (form.uniform != NoOverwriteRegister) {
            if (form.uniform >= dispatch.userCount || form.uniform >= dispatch.userData.size()) return false;
            low += dispatch.userData[form.uniform];
            high += dispatch.userData[form.uniform];
        }
        return true;
    };
    std::uint64_t begin = ~std::uint64_t{0};
    std::uint64_t end = 0;
    for (std::uint32_t index = 0; index < proof.termCount; ++index) {
        const auto& term = proof.terms[index];
        std::int64_t indexLow = 0;
        std::int64_t indexHigh = 0;
        std::int64_t byteLow = 0;
        std::int64_t byteEnd = 0;
        // The index form's endLane is its largest value (an index has no width).
        if (!span(term.index, indexLow, indexHigh) || !span(term.byte, byteLow, byteEnd)) return std::nullopt;
        const auto low = indexLow * static_cast<std::int64_t>(stride) + byteLow;
        const auto high = indexHigh * static_cast<std::int64_t>(stride) + byteEnd;
        // The shader adds in 32 bits: the bound holds only while no address can wrap.
        if (low < 0 || high > (std::int64_t{1} << 32) || high <= low) return std::nullopt;
        begin = std::min(begin, static_cast<std::uint64_t>(low));
        end = std::max(end, static_cast<std::uint64_t>(high));
    }
    return std::pair{begin, end};
}

}

#endif
