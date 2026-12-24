#ifndef CORE_SHADER_REFERENCE_SRC_IMAGEDESCRIPTOR_HPP
#define CORE_SHADER_REFERENCE_SRC_IMAGEDESCRIPTOR_HPP

#include <array>
#include <cstdint>

namespace ShaderReference {

enum class ImageKind : std::uint8_t {
    Null = 0,
    ReservedNull = 1,
    Line = 8,
    Plane = 9,
    Volume = 10,
    Cube = 11,
    LineArray = 12,
    PlaneArray = 13,
    PlaneSamples = 14,
    PlaneSamplesArray = 15
};

using ImageWords = std::array<std::uint32_t, 8>;
using SamplerWords = std::array<std::uint32_t, 4>;

struct ImageDescriptor {
    std::uint64_t base = 0;
    std::uint32_t format = 0;
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    std::uint32_t lastSlice = 0;
    std::uint32_t firstSlice = 0;
    std::uint32_t firstLevel = 0;
    std::uint32_t lastLevel = 0;
    std::uint32_t chainLevels = 1;
    std::uint32_t samplesLog2 = 0;
    std::uint32_t swizzleMode = 0;
    std::uint32_t selects = 0;
    std::uint32_t smallestLod = 0;
    ImageKind kind = ImageKind::Null;
    bool compressed = false;

    [[nodiscard]] bool HasSamples() const { return kind == ImageKind::PlaneSamples || kind == ImageKind::PlaneSamplesArray; }
    [[nodiscard]] bool HasSlices() const { return kind >= ImageKind::Cube && kind != ImageKind::PlaneSamples; }
    [[nodiscard]] bool IsLine() const { return kind == ImageKind::Line || kind == ImageKind::LineArray; }
};

enum class AxisClamp : std::uint8_t { Wrap, Mirror, ClampTexel, MirrorOnceTexel, ClampHalfBorder, MirrorOnceHalfBorder, ClampBorder, MirrorOnceBorder };

enum class MipFilter : std::uint8_t { None, Point, Linear };

enum class BorderKind : std::uint8_t { TransparentBlack, OpaqueBlack, OpaqueWhite, Table };

struct SamplerDescriptor {
    std::array<AxisClamp, 3> clamps{};
    std::uint32_t anisotropyLog2 = 0;
    std::uint32_t compareFunction = 0;
    std::uint32_t smallestLod = 0;
    std::uint32_t largestLod = 0;
    std::int32_t lodBias = 0;
    std::uint32_t magnifyFilter = 0;
    std::uint32_t minifyFilter = 0;
    std::uint32_t depthFilter = 0;
    std::uint32_t reduction = 0;
    std::uint32_t borderIndex = 0;
    MipFilter mipFilter = MipFilter::None;
    BorderKind border = BorderKind::TransparentBlack;
    bool unnormalized = false;
    bool truncates = false;
    bool faceEdgesClamp = false;
    bool forceDegamma = false;
};

[[nodiscard]] ImageDescriptor DecodeImageDescriptor(const ImageWords& words);
[[nodiscard]] SamplerDescriptor DecodeSamplerDescriptor(const SamplerWords& words);

}

#endif
