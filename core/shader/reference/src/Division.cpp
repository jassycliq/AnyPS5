#include "Division.hpp"
#include <algorithm>

namespace ShaderReference {

namespace {

constexpr std::array<std::uint32_t, 40> TwoOverPi{
    0xa2f9836e, 0x4e441529, 0xfc2757d1, 0xf534ddc0, 0xdb629599, 0x3c439041, 0xfe5163ab, 0xdebbc561,
    0xb7246e3a, 0x424dd2e0, 0x06492eea, 0x09d1921c, 0xfe1deb1c, 0xb129a73e, 0xe88235f5, 0x2ebb4484,
    0xe99c7026, 0xb45f7e41, 0x3991d639, 0x835339f4, 0x9c845f8b, 0xbdf9283b, 0x1ff897ff, 0xde05980f,
    0xef2f118b, 0x5a0a6d1f, 0x6d367ecf, 0x27cb09b7, 0x4f463f66, 0x9e5fea2d, 0x7527bac7, 0xebe5f17b,
    0x3d0739f7, 0x8a5292ea, 0x6bfb5fb1, 0x1f8d5d08, 0x56033046, 0x00000000, 0x00000000, 0x00000000,
};
constexpr std::uint32_t SegmentBits = 53;
constexpr std::uint32_t LastBit = 1201;
constexpr int FirstSkippedExponent = 1077;
constexpr int FirstLargeExponent = 1968;
constexpr int LargeScale = 128;

}

std::uint64_t TwoOverPiSegment(std::uint64_t value, std::uint32_t segment, const FloatControls& controls) {
    const int exponent = ExponentField<Double>(value);
    const auto skipped = static_cast<std::uint32_t>(std::max(exponent - FirstSkippedExponent, 0));
    const auto first = std::min((segment & 31u) * SegmentBits + skipped, LastBit);
    std::uint64_t bits = 0;
    for (std::uint32_t bit = first; bit < first + SegmentBits; ++bit) bits = (bits << 1u) | ((TwoOverPi[bit / 32u] >> (31u - bit % 32u)) & 1u);
    return Round<Double>(Real<std::uint64_t>{false, (exponent >= FirstLargeExponent ? LargeScale : 0) - static_cast<int>(first + SegmentBits), bits}, controls);
}

}
