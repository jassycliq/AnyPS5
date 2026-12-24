#include "TexelFormat.hpp"
#include "FloatArithmetic.hpp"
#include <array>
#include <bit>
#include <cmath>

namespace ShaderReference {

namespace {

constexpr std::uint32_t ExtraMantissaBits = 16;
constexpr std::uint32_t ColorChannels = 3;

TexelFormat fieldsFormat(NumberKind kind, std::array<std::uint8_t, 4> widths, bool gammaColors = false) {
    TexelFormat format;
    format.fields.kind = kind;
    format.fields.widths = widths;
    std::uint32_t bits = 0;
    for (const auto width : widths) {
        bits += width;
        if (width == 0) continue;
        ++format.fields.components;
        format.fields.packed = format.fields.packed || width != widths[0];
    }
    format.fields.bytes = static_cast<std::uint8_t>(bits / 8u);
    format.gammaColors = gammaColors;
    return format;
}

TexelFormat blockFormat(BlockCode block, NumberKind kind, std::uint8_t components, bool signedBlock = false, bool gammaColors = false) {
    TexelFormat format;
    format.fields.kind = kind;
    format.fields.components = components;
    format.fields.bytes = block == BlockCode::Bc1 || block == BlockCode::Bc4 ? 8 : 16;
    format.coding = TexelCoding::Block;
    format.block = block;
    format.signedBlock = signedBlock;
    format.gammaColors = gammaColors;
    return format;
}

TexelFormat codedFormat(TexelCoding coding, std::uint8_t components) {
    TexelFormat format;
    format.fields.kind = NumberKind::Float;
    format.fields.components = components;
    format.fields.bytes = 4;
    format.coding = coding;
    return format;
}

const std::array<std::uint32_t, 256>& linearColors() {
    static const auto colors = [] {
        std::array<std::uint32_t, 256> table{};
        for (std::uint32_t code = 0; code < table.size(); ++code) {
            const auto encoded = code / 255.0;
            const auto linear = encoded <= 0.04045 ? encoded / 12.92 : std::pow((encoded + 0.055) / 1.055, 2.4);
            const auto bits = std::bit_cast<std::uint32_t>(static_cast<float>(linear));
            table[code] = RoundShift<std::uint32_t>(bits, ExtraMantissaBits, Rounding::NearestEven, false) << ExtraMantissaBits;
        }
        return table;
    }();
    return colors;
}

std::uint32_t singleOr(std::uint32_t bits, bool half) { return half ? Convert<Half, Single>(bits, {}, {}) : bits; }

std::uint32_t fraction(bool negative, std::uint32_t value, std::uint32_t one, bool half) { return half ? Quotient<Half>(negative, value, one) : Quotient<Single>(negative, value, one); }

std::uint32_t scaledInteger(std::uint32_t value, int exponent) { return Round<Single>(Real<std::uint64_t>{false, exponent, value}, {}); }

ElementWords decodeSmallFloat(std::uint32_t word, bool half) {
    ElementWords channels{};
    for (std::uint32_t channel = 0; channel < ColorChannels; ++channel) {
        const auto field = (word >> (10u * channel)) & 0x3ffu;
        const auto exponent = static_cast<int>(field >> 6u);
        const auto mantissa = field & 0x3fu;
        channels[channel] = singleOr(exponent == 0 ? scaledInteger(mantissa, -12) : scaledInteger(mantissa | 0x40u, exponent - 13), half);
    }
    channels[3] = fraction(false, word >> 30u, 3, half);
    return channels;
}

ElementWords decodeSharedExponent(std::uint32_t word, bool half) {
    ElementWords channels{};
    for (std::uint32_t channel = 0; channel < ColorChannels; ++channel) channels[channel] = singleOr(scaledInteger((word >> (9u * channel)) & 0x1ffu, static_cast<int>(word >> 27u) - 24), half);
    return channels;
}

DecodedTexel decodeBlock(const TexelFormat& format, const ElementWords& element, std::uint32_t texel, bool half) {
    const auto source = DecodeBlockTexel(format.block, format.signedBlock, element, texel);
    DecodedTexel result;
    result.assumed = source.interpolatesAlpha;
    for (std::uint32_t channel = 0; channel < format.fields.components; ++channel) {
        const auto value = source.values[channel];
        if (format.block == BlockCode::Bc6) result.channels[channel] = half ? static_cast<std::uint32_t>(value) : Convert<Single, Half>(static_cast<std::uint32_t>(value), {}, {});
        else if (format.gammaColors && channel < ColorChannels) result.channels[channel] = singleOr(linearColors()[static_cast<std::size_t>(value)], half);
        else result.channels[channel] = fraction(value < 0, static_cast<std::uint32_t>(value < 0 ? -value : value), source.ones[channel], half);
    }
    return result;
}

}

std::optional<TexelFormat> ImageTexelFormat(std::uint32_t code) {
    constexpr auto normal = NumberKind::UnsignedNormal;
    constexpr auto signedNormal = NumberKind::SignedNormal;
    if (const auto fields = BufferElementFormat(code)) return TexelFormat{*fields};
    switch (code) {
    case 128: return fieldsFormat(normal, {8, 0, 0, 0}, true);
    case 129: return fieldsFormat(normal, {8, 8, 0, 0}, true);
    case 130: return fieldsFormat(normal, {8, 8, 8, 8}, true);
    case 131: return codedFormat(TexelCoding::SmallFloat, 4);
    case 132: return codedFormat(TexelCoding::SharedExponent, 3);
    case 133: return fieldsFormat(normal, {5, 6, 5, 0});
    case 134: return fieldsFormat(normal, {5, 5, 5, 1});
    case 135: return fieldsFormat(normal, {1, 5, 5, 5});
    case 136: return fieldsFormat(normal, {4, 4, 4, 4});
    case 137: return fieldsFormat(normal, {4, 4, 0, 0});
    case 141: return fieldsFormat(normal, {24, 8, 0, 0});
    case 169: return blockFormat(BlockCode::Bc1, normal, 4);
    case 170: return blockFormat(BlockCode::Bc1, normal, 4, false, true);
    case 171: return blockFormat(BlockCode::Bc2, normal, 4);
    case 172: return blockFormat(BlockCode::Bc2, normal, 4, false, true);
    case 173: return blockFormat(BlockCode::Bc3, normal, 4);
    case 174: return blockFormat(BlockCode::Bc3, normal, 4, false, true);
    case 175: return blockFormat(BlockCode::Bc4, normal, 1);
    case 176: return blockFormat(BlockCode::Bc4, signedNormal, 1, true);
    case 177: return blockFormat(BlockCode::Bc5, normal, 2);
    case 178: return blockFormat(BlockCode::Bc5, signedNormal, 2, true);
    case 179: return blockFormat(BlockCode::Bc6, NumberKind::Float, 3);
    case 180: return blockFormat(BlockCode::Bc6, NumberKind::Float, 3, true);
    case 181: return blockFormat(BlockCode::Bc7, normal, 4);
    case 182: return blockFormat(BlockCode::Bc7, normal, 4, false, true);
    default: return std::nullopt;
    }
}

TexelFormat WithGammaColors(TexelFormat format) {
    const auto& widths = format.fields.widths;
    const bool bytes = format.coding == TexelCoding::Fields && widths[0] == 8u && !format.fields.packed;
    const bool colorBlock = format.block == BlockCode::Bc1 || format.block == BlockCode::Bc2 || format.block == BlockCode::Bc3 || format.block == BlockCode::Bc7;
    if (bytes) format.fields.kind = NumberKind::UnsignedNormal;
    format.gammaColors = format.gammaColors || bytes || colorBlock;
    return format;
}

DecodedTexel DecodeTexel(const TexelFormat& format, const ElementWords& element, std::uint32_t texel, bool half) {
    switch (format.coding) {
    case TexelCoding::SmallFloat: return {decodeSmallFloat(element[0], half), false};
    case TexelCoding::SharedExponent: return {decodeSharedExponent(element[0], half), false};
    case TexelCoding::Block: return decodeBlock(format, element, texel, half);
    case TexelCoding::Fields: break;
    }
    DecodedTexel result;
    const auto fields = SplitElement(format.fields, element);
    for (std::uint32_t channel = 0; channel < format.fields.components; ++channel) {
        const bool color = format.gammaColors && channel < ColorChannels;
        result.channels[channel] = color ? singleOr(linearColors()[fields[channel]], half) : DecodeField(format.fields, channel, fields[channel], half);
    }
    return result;
}

}
