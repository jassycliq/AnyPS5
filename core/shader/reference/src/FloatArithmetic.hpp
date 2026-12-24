#ifndef CORE_SHADER_REFERENCE_SRC_FLOATARITHMETIC_HPP
#define CORE_SHADER_REFERENCE_SRC_FLOATARITHMETIC_HPP

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <utility>

namespace ShaderReference {

enum class Rounding : std::uint8_t { NearestEven, TowardPositive, TowardNegative, TowardZero };

enum class Tininess : std::uint8_t { BeforeSubnormalRounding, AfterSubnormalRounding };

struct Half {
    using Word = std::uint32_t;
    using Wide = std::uint64_t;
    static constexpr int Width = 16;
    static constexpr int Precision = 11;
    static constexpr int Bias = 15;
};

struct Single {
    using Word = std::uint32_t;
    using Wide = std::uint64_t;
    static constexpr int Width = 32;
    static constexpr int Precision = 24;
    static constexpr int Bias = 127;
};

struct Double {
    using Word = std::uint64_t;
    using Wide = unsigned __int128;
    static constexpr int Width = 64;
    static constexpr int Precision = 53;
    static constexpr int Bias = 1023;
};

struct FloatControls {
    Rounding rounding = Rounding::NearestEven;
    bool keepInputs = true;
    bool keepResults = true;
    bool ieee = false;
    bool saturateOverflow = false;
};

template <typename F> inline constexpr typename F::Word SignBit = typename F::Word{1} << (F::Width - 1);
template <typename F> inline constexpr typename F::Word HiddenBit = typename F::Word{1} << (F::Precision - 1);
template <typename F> inline constexpr typename F::Word FractionMask = HiddenBit<F> - 1;
template <typename F> inline constexpr typename F::Word QuietBit = HiddenBit<F> >> 1;
template <typename F> inline constexpr typename F::Word Infinity = SignBit<F> - HiddenBit<F>;
template <typename F> inline constexpr typename F::Word LargestFinite = Infinity<F> - 1;
template <typename F> inline constexpr typename F::Word DefaultNan = SignBit<F> | Infinity<F> | QuietBit<F>;
template <typename F> inline constexpr typename F::Word One = static_cast<typename F::Word>(F::Bias) << (F::Precision - 1);

template <typename F> constexpr typename F::Word Magnitude(typename F::Word bits) { return bits & (SignBit<F> - 1); }
template <typename F> constexpr bool IsNegative(typename F::Word bits) { return (bits & SignBit<F>) != 0; }
template <typename F> constexpr bool IsNan(typename F::Word bits) { return Magnitude<F>(bits) > Infinity<F>; }
template <typename F> constexpr bool IsSignalingNan(typename F::Word bits) { return IsNan<F>(bits) && (bits & QuietBit<F>) == 0; }
template <typename F> constexpr bool IsInfinite(typename F::Word bits) { return Magnitude<F>(bits) == Infinity<F>; }
template <typename F> constexpr bool IsZero(typename F::Word bits) { return Magnitude<F>(bits) == 0; }
template <typename F> constexpr bool IsDenormal(typename F::Word bits) { return Magnitude<F>(bits) != 0 && Magnitude<F>(bits) < HiddenBit<F>; }

template <typename Wide> struct Real {
    bool negative = false;
    int exponent = 0;
    Wide significand = 0;
};

constexpr int TopBit(std::uint64_t value) { return std::bit_width(value) - 1; }

constexpr int TopBit(unsigned __int128 value) {
    const auto high = static_cast<std::uint64_t>(value >> 64);
    return high != 0 ? 64 + TopBit(high) : TopBit(static_cast<std::uint64_t>(value));
}

template <typename Wide> inline constexpr int WideBits = static_cast<int>(sizeof(Wide) * CHAR_BIT);

template <typename Wide> constexpr Wide ShiftRightSticky(Wide value, int count) {
    if (count <= 0) return value;
    if (count >= WideBits<Wide>) return value != 0 ? 1 : 0;
    const Wide lost = value & ((Wide{1} << count) - 1);
    return (value >> count) | (lost != 0 ? 1 : 0);
}

template <typename Wide> constexpr Wide RoundShift(Wide value, int count, Rounding rounding, bool negative) {
    if (count <= 0) return value << -count;
    if (count > WideBits<Wide> - 1) {
        value = ShiftRightSticky(value, count - WideBits<Wide> + 1);
        count = WideBits<Wide> - 1;
    }
    const Wide kept = value >> count;
    const Wide remainder = value & ((Wide{1} << count) - 1);
    if (remainder == 0) return kept;
    switch (rounding) {
    case Rounding::NearestEven: {
        const Wide half = Wide{1} << (count - 1);
        return kept + (remainder > half || (remainder == half && (kept & 1) != 0) ? 1 : 0);
    }
    case Rounding::TowardPositive: return kept + (negative ? 0 : 1);
    case Rounding::TowardNegative: return kept + (negative ? 1 : 0);
    case Rounding::TowardZero: return kept;
    }
    return kept;
}

template <typename F> constexpr Real<typename F::Wide> Expand(typename F::Word bits) {
    const auto fraction = bits & FractionMask<F>;
    const auto field = static_cast<int>(Magnitude<F>(bits) >> (F::Precision - 1));
    constexpr int offset = F::Bias + F::Precision - 1;
    if (field == 0) return {IsNegative<F>(bits), 1 - offset, fraction};
    return {IsNegative<F>(bits), field - offset, fraction | HiddenBit<F>};
}

template <typename F> constexpr typename F::Word OverflowResult(bool negative, const FloatControls& controls) {
    const auto sign = negative ? SignBit<F> : typename F::Word{0};
    const bool towardZero = controls.rounding == Rounding::TowardZero || (controls.rounding == Rounding::TowardPositive && negative) || (controls.rounding == Rounding::TowardNegative && !negative);
    return sign | (towardZero || controls.saturateOverflow ? LargestFinite<F> : Infinity<F>);
}

template <typename F, typename Wide> constexpr typename F::Word Round(const Real<Wide>& value, const FloatControls& controls, Tininess tininess = Tininess::BeforeSubnormalRounding) {
    using Word = typename F::Word;
    const Word sign = value.negative ? SignBit<F> : 0;
    if (value.significand == 0) return sign;
    constexpr int smallest = 1 - F::Bias;
    constexpr Wide limit = Wide{1} << F::Precision;
    const int top = TopBit(value.significand);
    const int drop = top + 1 - F::Precision;
    int exponent = value.exponent + top;
    if (exponent < smallest) {
        if (!controls.keepResults && tininess == Tininess::BeforeSubnormalRounding) {
            if (exponent != smallest - 1 || RoundShift(value.significand, drop, controls.rounding, value.negative) != limit) return sign;
        }
        const auto rounded = static_cast<Word>(RoundShift(value.significand, drop + smallest - exponent, controls.rounding, value.negative));
        return !controls.keepResults && rounded < HiddenBit<F> ? sign : sign | rounded;
    }
    auto rounded = RoundShift(value.significand, drop, controls.rounding, value.negative);
    if (rounded == limit) {
        rounded >>= 1;
        ++exponent;
    }
    if (exponent > F::Bias) return OverflowResult<F>(value.negative, controls);
    return sign | ((static_cast<Word>(exponent + F::Bias - 1) << (F::Precision - 1)) + static_cast<Word>(rounded));
}

template <typename Wide> constexpr Real<Wide> Normalize(Real<Wide> value) {
    const int shift = WideBits<Wide> - 2 - TopBit(value.significand);
    return {value.negative, value.exponent - shift, shift < 0 ? ShiftRightSticky(value.significand, -shift) : value.significand << shift};
}

template <typename Wide> constexpr Real<Wide> Sum(Real<Wide> first, Real<Wide> second, Rounding rounding) {
    if (first.significand == 0 && second.significand == 0) return {first.negative == second.negative ? first.negative : rounding == Rounding::TowardNegative, 0, 0};
    if (first.significand == 0) return second;
    if (second.significand == 0) return first;
    first = Normalize(first);
    second = Normalize(second);
    if (first.exponent < second.exponent || (first.exponent == second.exponent && first.significand < second.significand)) std::swap(first, second);
    second.significand = ShiftRightSticky(second.significand, first.exponent - second.exponent);
    first.significand = first.negative == second.negative ? first.significand + second.significand : first.significand - second.significand;
    if (first.significand == 0) return {rounding == Rounding::TowardNegative, 0, 0};
    return first;
}

template <typename Wide> constexpr Real<Wide> Product(const Real<Wide>& first, const Real<Wide>& second) {
    return {first.negative != second.negative, first.exponent + second.exponent, first.significand * second.significand};
}

template <typename F> constexpr typename F::Word FlushInput(typename F::Word bits, const FloatControls& controls) {
    return !controls.keepInputs && IsDenormal<F>(bits) ? bits & SignBit<F> : bits;
}

template <typename F> constexpr typename F::Word FlushResult(typename F::Word bits, const FloatControls& controls) {
    return !controls.keepResults && IsDenormal<F>(bits) ? bits & SignBit<F> : bits;
}

template <typename F> constexpr typename F::Word NanResult(typename F::Word bits, const FloatControls& controls) {
    return controls.ieee ? bits | QuietBit<F> : bits;
}

template <typename F> constexpr typename F::Word Add(typename F::Word first, typename F::Word second, const FloatControls& controls) {
    first = FlushInput<F>(first, controls);
    second = FlushInput<F>(second, controls);
    if (IsNan<F>(first)) return NanResult<F>(first, controls);
    if (IsNan<F>(second)) return NanResult<F>(second, controls);
    if (IsInfinite<F>(first)) return IsInfinite<F>(second) && first != second ? DefaultNan<F> : first;
    if (IsInfinite<F>(second)) return second;
    return Round<F>(Sum(Expand<F>(first), Expand<F>(second), controls.rounding), controls);
}

template <typename F> constexpr typename F::Word Multiply(typename F::Word first, typename F::Word second, const FloatControls& controls) {
    first = FlushInput<F>(first, controls);
    second = FlushInput<F>(second, controls);
    if (IsNan<F>(first)) return NanResult<F>(first, controls);
    if (IsNan<F>(second)) return NanResult<F>(second, controls);
    if (IsInfinite<F>(first) || IsInfinite<F>(second)) {
        if (IsZero<F>(first) || IsZero<F>(second)) return DefaultNan<F>;
        return ((first ^ second) & SignBit<F>) | Infinity<F>;
    }
    return Round<F>(Product(Expand<F>(first), Expand<F>(second)), controls);
}

template <typename F> constexpr typename F::Word MultiplyLegacy(typename F::Word first, typename F::Word second, const FloatControls& controls) {
    if (IsZero<F>(FlushInput<F>(first, controls)) || IsZero<F>(FlushInput<F>(second, controls))) return 0;
    return Multiply<F>(first, second, controls);
}

template <typename F> constexpr typename F::Word FusedMultiplyAdd(typename F::Word first, typename F::Word second, typename F::Word addend, const FloatControls& controls, Tininess tininess, int step = 0) {
    first = FlushInput<F>(first, controls);
    second = FlushInput<F>(second, controls);
    addend = FlushInput<F>(addend, controls);
    if (IsNan<F>(first)) return NanResult<F>(first, controls);
    if (IsNan<F>(second)) return NanResult<F>(second, controls);
    const bool infinite = IsInfinite<F>(first) || IsInfinite<F>(second);
    if (infinite && (IsZero<F>(first) || IsZero<F>(second))) return DefaultNan<F>;
    if (IsNan<F>(addend)) return NanResult<F>(addend, controls);
    if (infinite) {
        const auto product = ((first ^ second) & SignBit<F>) | Infinity<F>;
        return IsInfinite<F>(addend) && addend != product ? DefaultNan<F> : product;
    }
    if (IsInfinite<F>(addend)) return addend;
    auto sum = Sum(Product(Expand<F>(first), Expand<F>(second)), Expand<F>(addend), controls.rounding);
    sum.exponent += step;
    return Round<F>(sum, controls, IsZero<F>(addend) ? Tininess::BeforeSubnormalRounding : tininess);
}

template <typename F> constexpr typename F::Word MultiplyThenAdd(typename F::Word first, typename F::Word second, typename F::Word addend, bool legacy, FloatControls controls) {
    controls.keepInputs = false;
    controls.keepResults = false;
    first = FlushInput<F>(first, controls);
    second = FlushInput<F>(second, controls);
    const bool zero = legacy && (IsZero<F>(first) || IsZero<F>(second));
    if (!zero && IsNan<F>(first)) return NanResult<F>(first, controls);
    if (!zero && IsNan<F>(second)) return NanResult<F>(second, controls);
    const auto product = zero ? typename F::Word{0} : Multiply<F>(first, second, controls);
    return IsNan<F>(product) ? product : Add<F>(product, addend, controls);
}

template <typename F> constexpr typename F::Word Minimum(typename F::Word first, typename F::Word second, const FloatControls& controls) {
    first = FlushInput<F>(first, controls);
    second = FlushInput<F>(second, controls);
    if (controls.ieee && IsSignalingNan<F>(first)) return first | QuietBit<F>;
    if (controls.ieee && IsSignalingNan<F>(second)) return second | QuietBit<F>;
    if (IsNan<F>(second)) return first;
    if (IsNan<F>(first)) return second;
    if (IsNegative<F>(first) != IsNegative<F>(second)) return IsNegative<F>(first) ? first : second;
    return (Magnitude<F>(first) < Magnitude<F>(second)) != IsNegative<F>(first) ? first : second;
}

template <typename F> constexpr typename F::Word Maximum(typename F::Word first, typename F::Word second, const FloatControls& controls) {
    first = FlushInput<F>(first, controls);
    second = FlushInput<F>(second, controls);
    if (controls.ieee && IsSignalingNan<F>(first)) return first | QuietBit<F>;
    if (controls.ieee && IsSignalingNan<F>(second)) return second | QuietBit<F>;
    if (IsNan<F>(second)) return first;
    if (IsNan<F>(first)) return second;
    if (IsNegative<F>(first) != IsNegative<F>(second)) return IsNegative<F>(first) ? second : first;
    return (Magnitude<F>(first) > Magnitude<F>(second)) != IsNegative<F>(first) ? first : second;
}

enum class Order : std::uint8_t { Less, Equal, Greater, Unordered };

template <typename F> constexpr Order Compare(typename F::Word first, typename F::Word second, const FloatControls& controls) {
    first = FlushInput<F>(first, controls);
    second = FlushInput<F>(second, controls);
    if (IsNan<F>(first) || IsNan<F>(second)) return Order::Unordered;
    if (first == second || (IsZero<F>(first) && IsZero<F>(second))) return Order::Equal;
    if (IsNegative<F>(first) != IsNegative<F>(second)) return IsNegative<F>(first) ? Order::Less : Order::Greater;
    return (Magnitude<F>(first) < Magnitude<F>(second)) != IsNegative<F>(first) ? Order::Less : Order::Greater;
}

template <typename F> constexpr typename F::Word RoundToIntegral(typename F::Word bits, Rounding rounding, const FloatControls& controls) {
    bits = FlushInput<F>(bits, controls);
    if (IsNan<F>(bits)) return NanResult<F>(bits, controls);
    const auto value = Expand<F>(bits);
    if (IsInfinite<F>(bits) || value.exponent >= 0 || value.significand == 0) return bits;
    const auto integral = RoundShift(value.significand, -value.exponent, rounding, value.negative);
    return Round<F>(Real<typename F::Wide>{value.negative, 0, integral}, controls);
}

template <typename F> constexpr typename F::Word Fraction(typename F::Word bits, const FloatControls& controls) {
    bits = FlushInput<F>(bits, controls);
    if (IsNan<F>(bits)) return NanResult<F>(bits, controls);
    if (IsInfinite<F>(bits)) return DefaultNan<F>;
    const auto floor = RoundToIntegral<F>(bits, Rounding::TowardNegative, controls);
    const auto fraction = Add<F>(bits, floor ^ SignBit<F>, controls);
    if (IsZero<F>(fraction)) return 0;
    return fraction == One<F> ? One<F> - 1 : fraction;
}

template <typename F> constexpr typename F::Word Scale(typename F::Word bits, std::int32_t exponent, const FloatControls& controls) {
    bits = FlushInput<F>(bits, controls);
    if (IsNan<F>(bits)) return NanResult<F>(bits, controls);
    if (IsInfinite<F>(bits)) return bits;
    auto value = Expand<F>(bits);
    value.exponent += std::clamp(exponent, -8192, 8192);
    return Round<F>(value, controls);
}

template <typename F> constexpr typename F::Word SignificandOf(typename F::Word bits, const FloatControls& controls) {
    bits = FlushInput<F>(bits, controls);
    if (IsNan<F>(bits)) return NanResult<F>(bits, controls);
    if (IsInfinite<F>(bits) || IsZero<F>(bits)) return bits;
    auto value = Expand<F>(bits);
    value.exponent = -1 - TopBit(value.significand);
    return Round<F>(value, controls);
}

template <typename F> constexpr std::int32_t ExponentOf(typename F::Word bits, const FloatControls& controls) {
    bits = FlushInput<F>(bits, controls);
    if (IsNan<F>(bits) || IsInfinite<F>(bits) || IsZero<F>(bits)) return 0;
    const auto value = Expand<F>(bits);
    return value.exponent + TopBit(value.significand) + 1;
}

template <typename To, typename From> constexpr typename To::Word Convert(typename From::Word bits, const FloatControls& source, const FloatControls& result, Tininess tininess = Tininess::BeforeSubnormalRounding) {
    bits = FlushInput<From>(bits, source);
    if (IsNan<From>(bits)) {
        const auto fraction = static_cast<std::uint64_t>(bits & FractionMask<From>);
        constexpr int shift = To::Precision - From::Precision;
        const auto moved = shift >= 0 ? fraction << (shift >= 0 ? shift : 0) : fraction >> (shift >= 0 ? 0 : -shift);
        return (IsNegative<From>(bits) ? SignBit<To> : 0) | Infinity<To> | static_cast<typename To::Word>(moved) | (shift < 0 || result.ieee ? QuietBit<To> : 0);
    }
    if (IsInfinite<From>(bits)) return (IsNegative<From>(bits) ? SignBit<To> : 0) | Infinity<To>;
    return Round<To>(Expand<From>(bits), result, tininess);
}

template <typename F> constexpr typename F::Word FromInteger(bool negative, std::uint64_t magnitude, const FloatControls& controls) {
    return Round<F>(Real<std::uint64_t>{negative && magnitude != 0, 0, magnitude}, controls);
}

template <typename F> constexpr typename F::Word Quotient(bool negative, std::uint32_t value, std::uint32_t divisor) {
    if (value == 0) return 0;
    const int shift = 62 - TopBit(std::uint64_t{value});
    const auto scaled = static_cast<std::uint64_t>(value) << shift;
    return Round<F>(Real<std::uint64_t>{negative, -shift - 1, ((scaled / divisor) << 1u) | (scaled % divisor != 0 ? 1u : 0u)}, {});
}

template <typename F> constexpr std::int64_t ToInteger(typename F::Word bits, Rounding rounding, std::int64_t smallest, std::int64_t largest, const FloatControls& controls) {
    bits = FlushInput<F>(bits, controls);
    if (IsNan<F>(bits)) return 0;
    if (IsInfinite<F>(bits)) return IsNegative<F>(bits) ? smallest : largest;
    const auto value = Expand<F>(bits);
    if (value.significand == 0) return 0;
    if (value.exponent + TopBit(value.significand) > 40) return value.negative ? smallest : largest;
    const auto magnitude = static_cast<std::int64_t>(RoundShift(value.significand, -value.exponent, rounding, value.negative));
    return std::clamp(value.negative ? -magnitude : magnitude, smallest, largest);
}

}

#endif
