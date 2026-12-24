#ifndef CORE_SHADER_REFERENCE_SRC_TEXELADDRESSING_HPP
#define CORE_SHADER_REFERENCE_SRC_TEXELADDRESSING_HPP

#include "ImageDescriptor.hpp"
#include <array>
#include <cstdint>

namespace ShaderReference {

inline constexpr std::int32_t BorderTexel = -1;
inline constexpr std::int64_t Subtexels = 256;

struct AxisTexels {
    std::array<std::int32_t, 2> texels{};
    std::uint32_t secondWeight = 0;

    [[nodiscard]] std::uint32_t Weight(std::uint32_t index) const { return index == 0 ? static_cast<std::uint32_t>(Subtexels) - secondWeight : secondWeight; }
};

struct FaceTexel {
    std::uint32_t face = 0;
    std::uint32_t x = 0;
    std::uint32_t y = 0;
};

[[nodiscard]] bool Repeats(AxisClamp clamp);
[[nodiscard]] AxisClamp WithoutRepeat(AxisClamp clamp);
[[nodiscard]] std::int64_t SubtexelPosition(std::uint32_t coordinate, std::uint32_t scale, bool truncates, bool repeats);
[[nodiscard]] AxisTexels UnclampedTexels(std::int64_t position, bool linear);
[[nodiscard]] AxisTexels ClampedTexels(std::int64_t position, std::uint32_t size, AxisClamp clamp, bool linear);
[[nodiscard]] FaceTexel AcrossFaceEdge(std::uint32_t face, std::int32_t x, std::int32_t y, std::uint32_t size);

}

#endif
