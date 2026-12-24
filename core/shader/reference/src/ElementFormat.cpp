#include "ElementFormat.hpp"
#include "FloatArithmetic.hpp"
#include <algorithm>
#include <bit>

namespace ShaderReference {

namespace {

constexpr std::uint32_t FirstComponentSelect = 4;

struct FormatFamily {
    std::uint8_t first;
    std::uint8_t components;
    std::array<std::uint8_t, 4> widths;
    bool wideOnly;
    bool hasFloat;
};

constexpr std::array<FormatFamily, 15> Families{{
    {1, 1, {8, 0, 0, 0}, false, false},
    {7, 1, {16, 0, 0, 0}, false, true},
    {14, 2, {8, 8, 0, 0}, false, false},
    {20, 1, {32, 0, 0, 0}, true, true},
    {23, 2, {16, 16, 0, 0}, false, true},
    {30, 3, {11, 11, 10, 0}, false, true},
    {37, 3, {10, 11, 11, 0}, false, true},
    {44, 4, {2, 10, 10, 10}, false, false},
    {50, 4, {10, 10, 10, 2}, false, false},
    {56, 4, {8, 8, 8, 8}, false, false},
    {62, 2, {32, 32, 0, 0}, true, true},
    {65, 4, {16, 16, 16, 16}, false, true},
    {72, 3, {32, 32, 32, 0}, true, true},
    {75, 4, {32, 32, 32, 32}, true, true},
    {78, 0, {0, 0, 0, 0}, false, false},
}};

std::uint32_t lowBits(std::uint32_t width) { return width >= 32u ? 0xffffffffu : (1u << width) - 1u; }

std::int32_t extend(std::uint32_t field, std::uint32_t width) { return static_cast<std::int32_t>(field << (32u - width)) >> (32u - width); }

template <typename F> std::uint32_t quotient(bool negative, std::uint32_t value, std::uint32_t largest) {
    if (value == 0) return 0;
    const auto scaled = static_cast<std::uint64_t>(value) << 40u;
    return Round<F>(Real<std::uint64_t>{negative, -41, ((scaled / largest) << 1u) | (scaled % largest != 0 ? 1u : 0u)}, {});
}

template <typename F> std::uint32_t decodeNumber(NumberKind kind, std::uint32_t field, std::uint32_t width) {
    FloatControls controls;
    controls.saturateOverflow = true;
    const bool isSigned = kind == NumberKind::SignedNormal || kind == NumberKind::SignedScaled;
    const auto value = isSigned ? extend(field, width) : 0;
    const bool negative = value < 0;
    const auto magnitude = isSigned ? static_cast<std::uint32_t>(negative ? -static_cast<std::int64_t>(value) : value) : field;
    if (kind == NumberKind::UnsignedScaled || kind == NumberKind::SignedScaled) return FromInteger<F>(negative, magnitude, controls);
    const auto largest = lowBits(isSigned ? width - 1u : width);
    return quotient<F>(negative, std::min(magnitude, largest), largest);
}

std::uint32_t halfBits(std::uint32_t field, std::uint32_t width) { return width == 16u ? field : field << (width == 11u ? 4u : 5u); }

std::uint32_t narrowFloat(std::uint32_t bits, std::uint32_t width) {
    const auto fractionBits = width == 16u ? 10u : width - 5u;
    const auto infinity = 0x1fu << fractionBits;
    const bool negative = IsNegative<Single>(bits);
    const auto sign = width == 16u && negative ? 0x8000u : 0u;
    if (IsNan<Single>(bits)) return sign | infinity | std::max((bits & FractionMask<Single>) >> (23u - fractionBits), 1u);
    if (negative && width != 16u) return 0;
    if (IsInfinite<Single>(bits)) return sign | infinity;
    FloatControls controls;
    controls.rounding = Rounding::TowardZero;
    const auto half = Convert<Half, Single>(Magnitude<Single>(bits), {}, controls);
    return sign | (half >> (10u - fractionBits));
}

std::uint32_t normalField(std::uint32_t bits, std::uint32_t largest) {
    const auto magnitude = Magnitude<Single>(bits);
    if (magnitude >= One<Single>) return largest;
    const auto value = Expand<Single>(magnitude);
    const auto product = value.significand * largest;
    const auto shift = std::min(-value.exponent, 63);
    return static_cast<std::uint32_t>((product + (1ull << (shift - 1))) >> shift);
}

std::uint32_t widen(std::uint32_t half) { return Convert<Single, Half>(half, {}, {}); }

}

std::optional<ElementFormat> BufferElementFormat(std::uint32_t code) {
    if (code == 0 || code >= Families.back().first) return std::nullopt;
    const auto next = std::upper_bound(Families.begin(), Families.end(), code, [](std::uint32_t value, const FormatFamily& family) { return value < family.first; });
    const auto& family = *(next - 1);
    const auto index = code - family.first;
    ElementFormat format;
    format.kind = static_cast<NumberKind>(family.wideOnly ? index + 4u : index);
    format.components = family.components;
    format.widths = family.widths;
    format.packed = std::any_of(family.widths.begin(), family.widths.begin() + family.components, [&](std::uint8_t width) { return width != family.widths[0]; });
    std::uint32_t bits = 0;
    for (const auto width : family.widths) bits += width;
    format.bytes = static_cast<std::uint8_t>(bits / 8u);
    return format;
}

ElementWords SplitElement(const ElementFormat& format, const ElementWords& memory) {
    ElementWords fields{};
    std::uint32_t bit = 0;
    for (std::uint32_t component = 0; component < format.components; ++component) {
        const std::uint32_t width = format.widths[component];
        fields[component] = (memory[bit / 32u] >> (bit % 32u)) & lowBits(width);
        bit += width;
    }
    return fields;
}

ElementWords JoinElement(const ElementFormat& format, const ElementWords& fields) {
    ElementWords memory{};
    std::uint32_t bit = 0;
    for (std::uint32_t component = 0; component < format.components; ++component) {
        const std::uint32_t width = format.widths[component];
        memory[bit / 32u] |= (fields[component] & lowBits(width)) << (bit % 32u);
        bit += width;
    }
    return memory;
}

std::uint32_t DecodeField(const ElementFormat& format, std::uint32_t component, std::uint32_t field, bool half) {
    const std::uint32_t width = format.widths[component];
    switch (format.kind) {
    case NumberKind::UnsignedInteger: return half ? std::min(field, 0xffffu) : field;
    case NumberKind::SignedInteger: {
        const auto value = extend(field, width);
        return half ? static_cast<std::uint32_t>(std::clamp(value, -0x8000, 0x7fff)) & 0xffffu : static_cast<std::uint32_t>(value);
    }
    case NumberKind::Float:
        if (width == 32u) return half ? narrowFloat(field, 16u) : field;
        return half ? halfBits(field, width) : widen(halfBits(field, width));
    default: return half ? decodeNumber<Half>(format.kind, field, width) : decodeNumber<Single>(format.kind, field, width);
    }
}

std::uint32_t EncodeField(const ElementFormat& format, std::uint32_t component, std::uint32_t value, bool half) {
    const std::uint32_t width = format.widths[component];
    switch (format.kind) {
    case NumberKind::UnsignedInteger: return std::min(half ? value & 0xffffu : value, lowBits(width));
    case NumberKind::SignedInteger: {
        const auto number = static_cast<std::int64_t>(half ? static_cast<std::int16_t>(value) : static_cast<std::int32_t>(value));
        const auto largest = static_cast<std::int64_t>(lowBits(width - 1u));
        return static_cast<std::uint32_t>(std::clamp(number, -largest - 1, largest)) & lowBits(width);
    }
    case NumberKind::Float:
        if (width == 32u) return half ? widen(value & 0xffffu) : value;
        if (width == 16u && half) return value & 0xffffu;
        return narrowFloat(half ? widen(value & 0xffffu) : value, width);
    default: break;
    }
    const auto bits = half ? widen(value & 0xffffu) : value;
    const bool isSigned = format.kind == NumberKind::SignedNormal || format.kind == NumberKind::SignedScaled;
    if (IsNan<Single>(bits) || (IsNegative<Single>(bits) && !isSigned)) return 0;
    const auto field = normalField(bits, lowBits(isSigned ? width - 1u : width));
    return (IsNegative<Single>(bits) ? 0u - field : field) & lowBits(width);
}

ElementWords SelectStoredComponents(const ElementFormat& format, std::uint32_t selects, const ElementWords& data, bool half) {
    const auto select = [&](std::uint32_t index) { return (selects >> (index * 3u)) & 7u; };
    const auto names = [&](std::uint32_t index) { return select(index) >= FirstComponentSelect; };
    const auto chosen = [&](std::uint32_t index, bool reversed) {
        const auto value = select(index);
        if (value < FirstComponentSelect) return format.Constant(value & 1u, half);
        return data[reversed ? 7u - value : value - FirstComponentSelect];
    };
    const bool firstIsX = select(0) == FirstComponentSelect;
    if (format.components == 1u) return {firstIsX ? data[0] : data[3], 0, 0, 0};
    if (format.components == 2u) {
        const bool pair = names(1) && !names(2);
        if (firstIsX) return {data[0], pair ? data[1] : data[3], 0, 0};
        if (pair) return {data[1], data[0], 0, 0};
        return names(2) ? ElementWords{data[3], data[0], 0, 0} : ElementWords{data[0], data[3], 0, 0};
    }
    if (format.components == 3u) return data;
    const bool own = select(1) == FirstComponentSelect + 1u;
    ElementWords result{};
    for (std::uint32_t component = 0; component < 4u; ++component) result[component] = own ? chosen(component, false) : chosen(3u - component, true);
    return result;
}

}
