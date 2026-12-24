#include "ImageDescriptor.hpp"
#include <algorithm>
#include <cstddef>

namespace ShaderReference {

namespace {

template <std::size_t Count> std::uint32_t field(const std::array<std::uint32_t, Count>& words, std::uint32_t word, std::uint32_t first, std::uint32_t width) {
    return (words[word] >> first) & ((1u << width) - 1u);
}

}

ImageDescriptor DecodeImageDescriptor(const ImageWords& words) {
    ImageDescriptor image;
    image.kind = static_cast<ImageKind>(field(words, 3, 28, 4));
    image.base = (static_cast<std::uint64_t>(words[0]) | (static_cast<std::uint64_t>(field(words, 1, 0, 8)) << 32u)) << 8u;
    image.smallestLod = field(words, 1, 8, 12);
    image.format = field(words, 1, 20, 9);
    image.width = (field(words, 1, 30, 2) | (field(words, 2, 0, 12) << 2u)) + 1u;
    image.height = field(words, 2, 14, 14) + 1u;
    image.selects = field(words, 3, 0, 12);
    image.firstLevel = field(words, 3, 12, 4);
    image.lastLevel = field(words, 3, 16, 4);
    image.swizzleMode = field(words, 3, 20, 5);
    image.lastSlice = field(words, 4, 0, 13);
    image.firstSlice = field(words, 4, 16, 13);
    image.chainLevels = field(words, 5, 4, 4) + 1u;
    image.compressed = field(words, 6, 21, 1) != 0;
    if (!image.HasSamples()) return image;
    image.samplesLog2 = image.lastLevel;
    image.firstLevel = 0;
    image.lastLevel = 0;
    image.chainLevels = 1;
    return image;
}

SamplerDescriptor DecodeSamplerDescriptor(const SamplerWords& words) {
    SamplerDescriptor sampler;
    for (std::uint32_t axis = 0; axis < 3u; ++axis) sampler.clamps[axis] = static_cast<AxisClamp>(field(words, 0, axis * 3u, 3));
    const auto ratio = field(words, 0, 9, 3);
    sampler.anisotropyLog2 = ratio > 4u ? 0u : ratio;
    sampler.compareFunction = field(words, 0, 12, 3);
    sampler.unnormalized = field(words, 0, 15, 1) != 0;
    sampler.forceDegamma = field(words, 0, 20, 1) != 0;
    sampler.truncates = field(words, 0, 27, 1) != 0;
    sampler.faceEdgesClamp = field(words, 0, 28, 1) != 0;
    sampler.reduction = field(words, 0, 29, 2);
    sampler.smallestLod = field(words, 1, 0, 12);
    sampler.largestLod = field(words, 1, 12, 12);
    sampler.lodBias = static_cast<std::int32_t>(field(words, 2, 0, 14) << 18u) >> 18;
    sampler.magnifyFilter = field(words, 2, 20, 2);
    sampler.minifyFilter = field(words, 2, 22, 2);
    sampler.depthFilter = field(words, 2, 24, 2);
    sampler.mipFilter = static_cast<MipFilter>(std::min(field(words, 2, 26, 2), 2u));
    sampler.borderIndex = field(words, 3, 0, 12);
    sampler.border = static_cast<BorderKind>(field(words, 3, 30, 2));
    return sampler;
}

}
