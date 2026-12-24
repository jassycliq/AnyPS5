#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSTARGETS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSTARGETS_HPP

#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace AgcDriver {

enum class ChannelKind : std::uint8_t { Unorm, Snorm, Uint, Sint, Srgb, Float };

struct TexelFormat {
    std::string name;
    std::uint32_t bytes = 0;
    ChannelKind kind = ChannelKind::Uint;
    std::vector<std::uint8_t> channelBits;
};

struct TargetSurface {
    std::string name;
    TexelFormat format;
    std::uint32_t componentSwap = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint64_t address = 0;
    Graphics::ColorTargetLayout layout;

    std::uint64_t End() const { return address + layout.Bytes(); }
};

struct TargetMetadata {
    std::string name;
    std::uint64_t address = 0;
    std::uint64_t bytes = 0;
};

struct BoundTargets {
    std::vector<TargetSurface> surfaces;
    std::vector<TargetMetadata> metadata;
    std::vector<std::string> skipped;
};

std::function<std::array<float, 4>(const std::byte* texel)> TexelDecoder(const TexelFormat& format);
BoundTargets DecodeTargets(std::span<const std::pair<std::uint32_t, std::uint32_t>> registers);

inline constexpr std::array<std::uint64_t, 5> StepLimits{1, 4, 16, 256, 65536};
using StepCounts = std::array<std::uint64_t, StepLimits.size() + 1>;

struct TexelDifference {
    std::uint64_t texels = 0;
    std::uint64_t different = 0;
    std::uint64_t notNumbers = 0;
    std::uint64_t mostSteps = 0;
    StepCounts steps{};
    double mostValue = 0.0;
    double rootMeanSquare = 0.0;
    std::array<std::uint32_t, 4> bounds{};
};

struct SurfacePreview {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::byte> pixels;
};

TexelDifference CompareSurface(const TargetSurface& surface, std::span<const std::byte> reference, std::span<const std::byte> tested, SurfacePreview* preview);

struct WordReading {
    std::string_view name;
    StepCounts steps{};
};

struct WordDifference {
    std::uint64_t bytes = 0;
    std::uint64_t differentBytes = 0;
    std::uint64_t differentWords = 0;
    std::array<WordReading, 3> readings{WordReading{"f32"}, WordReading{"f16"}, WordReading{"u8"}};
};

void CompareWords(std::span<const std::byte> reference, std::span<const std::byte> tested, WordDifference& difference);

}

#endif
