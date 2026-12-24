// Copyright (C) 2014 Intel Corporation
// SPDX-License-Identifier: MIT
#include "BlockCompression.hpp"
#include <algorithm>
#include <bit>
#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

namespace ShaderReference {

namespace {

constexpr std::uint32_t BlockTexels = 16;

constexpr std::array<std::uint16_t, 64> TwoSubsets{
    0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80, 0xc800, 0xffec, 0xfe80, 0xe800,
    0xffe8, 0xff00, 0xfff0, 0xf000, 0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce,
    0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0, 0x718e, 0x399c, 0xaaaa, 0xf0f0, 0x5a5a, 0x33cc,
    0x3c3c, 0x55aa, 0x9696, 0xa55a, 0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660,
    0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c, 0x9336, 0x9cc6, 0x817e, 0xe718,
    0xccf0, 0x0fcc, 0x7744, 0xee22
};

constexpr std::array<std::uint32_t, 64> ThreeSubsets{
    0xaa685050, 0x6a5a5040, 0x5a5a4200, 0x5450a0a8, 0xa5a50000, 0xa0a05050, 0x5555a0a0, 0x5a5a5050,
    0xaa550000, 0xaa555500, 0xaaaa5500, 0x90909090, 0x94949494, 0xa4a4a4a4, 0xa9a59450, 0x2a0a4250,
    0xa5945040, 0x0a425054, 0xa5a5a500, 0x55a0a0a0, 0xa8a85454, 0x6a6a4040, 0xa4a45000, 0x1a1a0500,
    0x0050a4a4, 0xaaa59090, 0x14696914, 0x69691400, 0xa08585a0, 0xaa821414, 0x50a4a450, 0x6a5a0200,
    0xa9a58000, 0x5090a0a8, 0xa8a09050, 0x24242424, 0x00aa5500, 0x24924924, 0x24499224, 0x50a50a50,
    0x500aa550, 0xaaaa4444, 0x66660000, 0xa5a0a5a0, 0x50a050a0, 0x69286928, 0x44aaaa44, 0x66666600,
    0xaa444444, 0x54a854a8, 0x95809580, 0x96969600, 0xa85454a8, 0x80959580, 0xaa141414, 0x96960000,
    0xaaaa1414, 0xa05050a0, 0xa0a5a5a0, 0x96000000, 0x40804080, 0xa9a8a9a8, 0xaaaaaa44, 0x2a4a5254
};

constexpr std::array<std::uint8_t, 64> SecondOfTwoAnchor{
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
    15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6,
    6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15
};

constexpr std::array<std::uint8_t, 64> SecondOfThreeAnchor{
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3,
    3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15,
    8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15,
    3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3
};

constexpr std::array<std::uint8_t, 64> ThirdOfThreeAnchor{
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8,
    15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8,
    15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8,
    15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8
};

struct FloatMode {
    std::uint8_t code;
    bool transformed;
    bool partitioned;
    std::uint8_t endpointBits;
    std::array<std::uint8_t, 3> deltaBits;
    std::string_view fields;
};

constexpr auto FloatModes = std::to_array<FloatMode>({
    {0, true, true, 10, {5, 5, 5}, "g2[4] b2[4] b3[4] r0[0:9] g0[0:9] b0[0:9] r1[0:4] g3[4] g2[0:3] g1[0:4] b3[0] g3[0:3] b1[0:4] b3[1] b2[0:3] r2[0:4] b3[2] r3[0:4] b3[3]"},
    {1, true, true, 7, {6, 6, 6}, "g2[5] g3[4] g3[5] r0[0:6] b3[0] b3[1] b2[4] g0[0:6] b2[5] b3[2] g2[4] b0[0:6] b3[3] b3[5] b3[4] r1[0:5] g2[0:3] g1[0:5] g3[0:3] b1[0:5] b2[0:3] r2[0:5] r3[0:5]"},
    {2, true, true, 11, {5, 4, 4}, "r0[0:9] g0[0:9] b0[0:9] r1[0:4] r0[10] g2[0:3] g1[0:3] g0[10] b3[0] g3[0:3] b1[0:3] b0[10] b3[1] b2[0:3] r2[0:4] b3[2] r3[0:4] b3[3]"},
    {3, false, false, 10, {10, 10, 10}, "r0[0:9] g0[0:9] b0[0:9] r1[0:9] g1[0:9] b1[0:9]"},
    {6, true, true, 11, {4, 5, 4}, "r0[0:9] g0[0:9] b0[0:9] r1[0:3] r0[10] g3[4] g2[0:3] g1[0:4] g0[10] g3[0:3] b1[0:3] b0[10] b3[1] b2[0:3] r2[0:3] b3[0] b3[2] r3[0:3] g2[4] b3[3]"},
    {7, true, false, 11, {9, 9, 9}, "r0[0:9] g0[0:9] b0[0:9] r1[0:8] r0[10] g1[0:8] g0[10] b1[0:8] b0[10]"},
    {10, true, true, 11, {4, 4, 5}, "r0[0:9] g0[0:9] b0[0:9] r1[0:3] r0[10] b2[4] g2[0:3] g1[0:3] g0[10] b3[0] g3[0:3] b1[0:4] b0[10] b2[0:3] r2[0:3] b3[1] b3[2] r3[0:3] b3[4] b3[3]"},
    {11, true, false, 12, {8, 8, 8}, "r0[0:9] g0[0:9] b0[0:9] r1[0:7] r0[11:10] g1[0:7] g0[11:10] b1[0:7] b0[11:10]"},
    {14, true, true, 9, {5, 5, 5}, "r0[0:8] b2[4] g0[0:8] g2[4] b0[0:8] b3[4] r1[0:4] g3[4] g2[0:3] g1[0:4] b3[0] g3[0:3] b1[0:4] b3[1] b2[0:3] r2[0:4] b3[2] r3[0:4] b3[3]"},
    {15, true, false, 16, {4, 4, 4}, "r0[0:9] g0[0:9] b0[0:9] r1[0:3] r0[15:10] g1[0:3] g0[15:10] b1[0:3] b0[15:10]"},
    {18, true, true, 8, {6, 5, 5}, "r0[0:7] g3[4] b2[4] g0[0:7] b3[2] g2[4] b0[0:7] b3[3] b3[4] r1[0:5] g2[0:3] g1[0:4] b3[0] g3[0:3] b1[0:4] b3[1] b2[0:3] r2[0:5] r3[0:5]"},
    {22, true, true, 8, {5, 6, 5}, "r0[0:7] b3[0] b2[4] g0[0:7] g2[5] g2[4] b0[0:7] g3[5] b3[4] r1[0:4] g3[4] g2[0:3] g1[0:5] g3[0:3] b1[0:4] b3[1] b2[0:3] r2[0:4] b3[2] r3[0:4] b3[3]"},
    {26, true, true, 8, {5, 5, 6}, "r0[0:7] b3[1] b2[4] g0[0:7] b2[5] g2[4] b0[0:7] b3[5] b3[4] r1[0:4] g3[4] g2[0:3] g1[0:4] b3[0] g3[0:3] b1[0:5] b2[0:3] r2[0:4] b3[2] r3[0:4] b3[3]"},
    {30, false, true, 6, {6, 6, 6}, "r0[0:5] g3[4] b3[0] b3[1] b2[4] g0[0:5] g2[5] b2[5] b3[2] g2[4] b0[0:5] g3[5] b3[3] b3[5] b3[4] r1[0:5] g2[0:3] g1[0:5] g3[0:3] b1[0:5] b2[0:3] r2[0:5] r3[0:5]"},
});

struct ColorMode {
    std::uint8_t subsets;
    std::uint8_t partitionBits;
    std::uint8_t rotationBits;
    std::uint8_t selectionBits;
    std::uint8_t colorBits;
    std::uint8_t alphaBits;
    bool ownLowBits;
    bool sharedLowBits;
    std::uint8_t indexBits;
    std::uint8_t secondIndexBits;
};

constexpr std::array<ColorMode, 8> ColorModes{{
    {3, 4, 0, 0, 4, 0, true, false, 3, 0},
    {2, 6, 0, 0, 6, 0, false, true, 3, 0},
    {3, 6, 0, 0, 5, 0, false, false, 2, 0},
    {2, 6, 0, 0, 7, 0, true, false, 2, 0},
    {1, 0, 2, 1, 5, 6, false, false, 2, 3},
    {1, 0, 2, 0, 7, 8, false, false, 2, 2},
    {1, 0, 0, 0, 7, 7, true, false, 4, 0},
    {2, 6, 0, 0, 5, 5, true, false, 2, 0},
}};

class BlockBits {
public:
    explicit BlockBits(const ElementWords& words) : low(words[0] | (static_cast<std::uint64_t>(words[1]) << 32u)), high(words[2] | (static_cast<std::uint64_t>(words[3]) << 32u)) {}

    [[nodiscard]] std::uint32_t At(std::uint32_t first, std::uint32_t count) const {
        const auto bits = first >= 64u ? high >> (first - 64u) : first == 0 ? low : (low >> first) | (high << (64u - first));
        return static_cast<std::uint32_t>(bits & ((1ull << count) - 1u));
    }

    [[nodiscard]] std::uint32_t Take(std::uint32_t count) {
        const auto bits = At(next, count);
        next += count;
        return bits;
    }

    [[nodiscard]] std::uint32_t Next() const { return next; }

private:
    std::uint64_t low;
    std::uint64_t high;
    std::uint32_t next = 0;
};

std::int32_t interpolate(std::int32_t first, std::int32_t second, std::uint32_t index, std::uint32_t indexBits) {
    constexpr std::array<std::int32_t, 4> twoBits{0, 21, 43, 64};
    constexpr std::array<std::int32_t, 8> threeBits{0, 9, 18, 27, 37, 46, 55, 64};
    constexpr std::array<std::int32_t, 16> fourBits{0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    const auto weight = indexBits == 2u ? twoBits[index] : indexBits == 3u ? threeBits[index] : fourBits[index];
    return ((64 - weight) * first + weight * second + 32) >> 6;
}

struct SubsetTexel {
    std::uint32_t subset = 0;
    std::uint32_t anchorsBefore = 0;
    bool anchor = false;
};

SubsetTexel subsetTexel(std::uint32_t subsets, std::uint32_t partition, std::uint32_t texel) {
    SubsetTexel place;
    const auto meet = [&](std::uint32_t anchor) {
        if (texel == anchor) place.anchor = true;
        if (texel > anchor) ++place.anchorsBefore;
    };
    meet(0);
    if (subsets == 2u) {
        place.subset = (TwoSubsets[partition] >> texel) & 1u;
        meet(SecondOfTwoAnchor[partition]);
    } else if (subsets == 3u) {
        place.subset = (ThreeSubsets[partition] >> (2u * texel)) & 3u;
        meet(SecondOfThreeAnchor[partition]);
        meet(ThirdOfThreeAnchor[partition]);
    }
    return place;
}

std::uint32_t indexAt(const BlockBits& bits, std::uint32_t first, std::uint32_t width, std::uint32_t texel, const SubsetTexel& place) {
    return bits.At(first + width * texel - place.anchorsBefore, width - (place.anchor ? 1u : 0u));
}

std::array<std::int32_t, 3> expandColor(std::uint32_t packed) {
    const auto red = packed >> 11u;
    const auto green = (packed >> 5u) & 0x3fu;
    const auto blue = packed & 0x1fu;
    return {static_cast<std::int32_t>((red << 3u) | (red >> 2u)), static_cast<std::int32_t>((green << 2u) | (green >> 4u)), static_cast<std::int32_t>((blue << 3u) | (blue >> 2u))};
}

BlockTexel decodeColors(std::uint32_t endpoints, std::uint32_t indices, std::uint32_t texel, bool mayBeTransparent) {
    BlockTexel result;
    result.ones = {255, 255, 255, 255};
    result.values[3] = 255;
    const auto first = endpoints & 0xffffu;
    const auto second = endpoints >> 16u;
    const auto low = expandColor(first);
    const auto high = expandColor(second);
    const auto index = (indices >> (2u * texel)) & 3u;
    const bool fourColors = !mayBeTransparent || first > second;
    if (!fourColors && index == 3u) return {{0, 0, 0, 0}, result.ones, false};
    for (std::size_t channel = 0; channel < 3u; ++channel) {
        const auto a = low[channel];
        const auto b = high[channel];
        if (index < 2u) result.values[channel] = index == 0 ? a : b;
        else if (!fourColors) result.values[channel] = (a + b + 1) >> 1;
        else result.values[channel] = index == 2u ? (43 * a + 21 * b + 32) >> 6 : (21 * a + 43 * b + 32) >> 6;
    }
    return result;
}

void decodeRamp(BlockTexel& result, std::size_t channel, bool isSigned, std::uint32_t low, std::uint32_t high, std::uint32_t texel) {
    const auto one = isSigned ? 127 : 255;
    const auto endpoint = [&](std::uint32_t bits) { return isSigned ? static_cast<std::int32_t>(static_cast<std::int8_t>(bits & 0xffu)) : static_cast<std::int32_t>(bits & 0xffu); };
    const auto rawFirst = endpoint(low);
    const auto rawSecond = endpoint(low >> 8u);
    const auto first = std::max(rawFirst, -127);
    const auto second = std::max(rawSecond, -127);
    const auto indices = (low >> 16u) | (static_cast<std::uint64_t>(high) << 16u);
    const auto index = static_cast<std::int32_t>((indices >> (3u * texel)) & 7u);
    const auto steps = rawFirst > rawSecond ? 7 : 5;
    result.ones[channel] = static_cast<std::uint32_t>(one);
    if (index < 2) {
        result.values[channel] = index == 0 ? first : second;
    } else if (index > steps) {
        result.values[channel] = index == 7 ? one : isSigned ? -one : 0;
    } else {
        result.values[channel] = first * (steps + 1 - index) + second * (index - 1);
        result.ones[channel] = static_cast<std::uint32_t>(one * steps);
        result.interpolatesAlpha = true;
    }
}

BlockTexel decodeUnsignedNormal(const ElementWords& block, std::uint32_t texel) {
    BlockTexel result;
    result.ones = {255, 255, 255, 255};
    BlockBits bits(block);
    const auto code = static_cast<std::uint32_t>(std::countr_zero(block[0] | 0x100u));
    if (code >= ColorModes.size()) return result;
    const auto& mode = ColorModes[code];
    static_cast<void>(bits.Take(code + 1u));
    const auto partition = bits.Take(mode.partitionBits);
    const auto rotation = bits.Take(mode.rotationBits);
    const auto selection = bits.Take(mode.selectionBits);
    std::array<std::array<std::uint32_t, 4>, 6> endpoints{};
    const std::uint32_t endpointCount = mode.subsets * 2u;
    const std::size_t channels = mode.alphaBits != 0 ? 4u : 3u;
    for (std::size_t channel = 0; channel < channels; ++channel) {
        for (std::uint32_t endpoint = 0; endpoint < endpointCount; ++endpoint) endpoints[endpoint][channel] = bits.Take(channel == 3u ? mode.alphaBits : mode.colorBits);
    }
    std::uint32_t lowBit = 0;
    for (std::uint32_t endpoint = 0; endpoint < endpointCount; ++endpoint) {
        const bool lengthened = mode.ownLowBits || mode.sharedLowBits;
        if (mode.ownLowBits || (mode.sharedLowBits && endpoint % 2u == 0)) lowBit = bits.Take(1);
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const auto width = (channel == 3u ? mode.alphaBits : mode.colorBits) + (lengthened ? 1u : 0u);
            const auto value = lengthened ? (endpoints[endpoint][channel] << 1u) | lowBit : endpoints[endpoint][channel];
            endpoints[endpoint][channel] = ((value << (8u - width)) | (value >> (2u * width - 8u))) & 0xffu;
        }
        if (channels == 3u) endpoints[endpoint][3] = 255;
    }
    const auto place = subsetTexel(mode.subsets, partition, texel);
    const auto firstIndex = indexAt(bits, bits.Next(), mode.indexBits, texel, place);
    const auto secondStart = bits.Next() + BlockTexels * mode.indexBits - mode.subsets;
    const auto secondIndex = mode.secondIndexBits != 0 ? indexAt(bits, secondStart, mode.secondIndexBits, texel, place) : 0u;
    for (std::size_t channel = 0; channel < 4u; ++channel) {
        const bool second = mode.secondIndexBits != 0 && (channel == 3u) != (selection != 0);
        result.values[channel] = interpolate(static_cast<std::int32_t>(endpoints[place.subset * 2u][channel]), static_cast<std::int32_t>(endpoints[place.subset * 2u + 1u][channel]), second ? secondIndex : firstIndex, second ? mode.secondIndexBits : mode.indexBits);
    }
    if (rotation != 0) std::swap(result.values[rotation - 1u], result.values[3]);
    return result;
}

struct FloatField {
    std::uint32_t endpoint;
    std::uint32_t channel;
    std::uint32_t first;
    std::uint32_t last;
};

std::vector<FloatField> parseFields(std::string_view text) {
    std::vector<FloatField> fields;
    std::size_t at = 0;
    const auto number = [&] {
        std::uint32_t value = 0;
        for (; at < text.size() && text[at] >= '0' && text[at] <= '9'; ++at) value = value * 10u + static_cast<std::uint32_t>(text[at] - '0');
        return value;
    };
    while (at < text.size()) {
        FloatField field{};
        field.channel = text[at] == 'r' ? 0u : text[at] == 'g' ? 1u : 2u;
        ++at;
        field.endpoint = number();
        ++at;
        field.first = number();
        field.last = field.first;
        if (text[at] == ':') {
            ++at;
            field.last = number();
        }
        at += 2;
        fields.push_back(field);
    }
    return fields;
}

std::int32_t signExtend(std::uint32_t value, std::uint32_t width) { return static_cast<std::int32_t>(value << (32u - width)) >> (32u - width); }

std::int32_t unquantize(std::uint32_t value, std::uint32_t width, bool isSigned) {
    if (!isSigned) {
        if (width >= 15u || value == 0) return static_cast<std::int32_t>(value);
        return value == (1u << width) - 1u ? 0xffff : static_cast<std::int32_t>(((value << 15u) + 0x4000u) >> (width - 1u));
    }
    const auto number = signExtend(value, width);
    if (width >= 16u || number == 0) return number;
    const auto magnitude = static_cast<std::uint32_t>(number < 0 ? -number : number);
    const auto scaled = magnitude >= (1u << (width - 1u)) - 1u ? 0x7fff : static_cast<std::int32_t>(((magnitude << 15u) + 0x4000u) >> (width - 1u));
    return number < 0 ? -scaled : scaled;
}

BlockTexel decodeFloat(const ElementWords& block, bool isSigned, std::uint32_t texel) {
    static const auto layouts = [] {
        std::array<std::vector<FloatField>, FloatModes.size()> parsed;
        for (std::size_t index = 0; index < parsed.size(); ++index) parsed[index] = parseFields(FloatModes[index].fields);
        return parsed;
    }();
    BlockBits bits(block);
    const auto code = bits.At(0, 2) < 2u ? bits.Take(2) : bits.Take(5);
    const auto found = std::find_if(FloatModes.begin(), FloatModes.end(), [&](const FloatMode& mode) { return mode.code == code; });
    if (found == FloatModes.end()) return {};
    const auto& mode = *found;
    std::array<std::array<std::uint32_t, 3>, 4> endpoints{};
    for (const auto& field : layouts[static_cast<std::size_t>(found - FloatModes.begin())]) {
        const bool reversed = field.last < field.first;
        const auto count = (reversed ? field.first - field.last : field.last - field.first) + 1u;
        for (std::uint32_t index = 0; index < count; ++index) endpoints[field.endpoint][field.channel] |= bits.Take(1) << (reversed ? field.first - index : field.first + index);
    }
    const auto partition = bits.Take(mode.partitioned ? 5u : 0u);
    const auto place = subsetTexel(mode.partitioned ? 2u : 1u, partition, texel);
    const auto indexBits = mode.partitioned ? 3u : 4u;
    const auto index = indexAt(bits, bits.Next(), indexBits, texel, place);
    const auto mask = (1u << mode.endpointBits) - 1u;
    BlockTexel result;
    for (std::size_t channel = 0; channel < 3u; ++channel) {
        const auto endpoint = [&](std::uint32_t number) {
            auto value = endpoints[number][channel];
            if (mode.transformed && number != 0) value = (endpoints[0][channel] + static_cast<std::uint32_t>(signExtend(value, mode.deltaBits[channel]))) & mask;
            return unquantize(value, mode.endpointBits, isSigned);
        };
        const auto value = interpolate(endpoint(place.subset * 2u), endpoint(place.subset * 2u + 1u), index, indexBits);
        if (isSigned) result.values[channel] = value < 0 ? (-value * 31 / 32) | 0x8000 : value * 31 / 32;
        else result.values[channel] = value * 31 / 64;
    }
    return result;
}

}

BlockTexel DecodeBlockTexel(BlockCode code, bool isSigned, const ElementWords& block, std::uint32_t texel) {
    switch (code) {
    case BlockCode::Bc1: return decodeColors(block[0], block[1], texel, true);
    case BlockCode::Bc2: {
        auto result = decodeColors(block[2], block[3], texel, false);
        result.values[3] = static_cast<std::int32_t>((block[texel / 8u] >> (4u * (texel % 8u))) & 0xfu);
        result.ones[3] = 15;
        return result;
    }
    case BlockCode::Bc3: {
        auto result = decodeColors(block[2], block[3], texel, false);
        decodeRamp(result, 3, false, block[0], block[1], texel);
        return result;
    }
    case BlockCode::Bc4: {
        BlockTexel result;
        decodeRamp(result, 0, isSigned, block[0], block[1], texel);
        return result;
    }
    case BlockCode::Bc5: {
        BlockTexel result;
        decodeRamp(result, 0, isSigned, block[0], block[1], texel);
        decodeRamp(result, 1, isSigned, block[2], block[3], texel);
        return result;
    }
    case BlockCode::Bc6: return decodeFloat(block, isSigned, texel);
    case BlockCode::Bc7: return decodeUnsignedNormal(block, texel);
    case BlockCode::None: break;
    }
    return {};
}

}
