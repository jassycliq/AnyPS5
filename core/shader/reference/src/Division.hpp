#ifndef CORE_SHADER_REFERENCE_SRC_DIVISION_HPP
#define CORE_SHADER_REFERENCE_SRC_DIVISION_HPP

#include "FloatArithmetic.hpp"
#include <array>

namespace ShaderReference {

template <typename F> struct DivisionRange;

template <> struct DivisionRange<Half> {
    static constexpr int SmallestQuotient = -64;
};

template <> struct DivisionRange<Single> {
    static constexpr int Step = 64;
    static constexpr int FarApart = 96;
    static constexpr int HugeDenominator = 253;
    static constexpr int TinyNumerator = 24;
    static constexpr int SmallestScalable = 0;
    static constexpr int SmallestQuotient = -150;
};

template <> struct DivisionRange<Double> {
    static constexpr int Step = 128;
    static constexpr int FarApart = 768;
    static constexpr int HugeDenominator = 2045;
    static constexpr int TinyNumerator = 53;
    static constexpr int SmallestScalable = 117;
    static constexpr int SmallestQuotient = -1075;
};

template <typename F> constexpr int ExponentField(typename F::Word bits) { return static_cast<int>(Magnitude<F>(bits) >> (F::Precision - 1)); }

template <typename F> struct ScaledOperand {
    typename F::Word value = 0;
    bool rescale = false;
};

template <typename F> constexpr ScaledOperand<F> DivideScale(typename F::Word value, typename F::Word denominator, typename F::Word numerator, const FloatControls& controls) {
    using Range = DivisionRange<F>;
    value = FlushInput<F>(value, controls);
    denominator = FlushInput<F>(denominator, controls);
    numerator = FlushInput<F>(numerator, controls);
    const int below = ExponentField<F>(denominator);
    const int above = ExponentField<F>(numerator);
    const bool nearLargest = above - below >= Range::FarApart;
    const bool nearSmallest = above - below <= -Range::FarApart;
    const bool scalesDenominator = value == denominator;
    const bool rescale = nearLargest || (below != 0 && nearSmallest);
    if (IsZero<F>(denominator) || IsZero<F>(numerator)) return {DefaultNan<F>, rescale};
    int step = 0;
    if (nearLargest) step = scalesDenominator ? Range::Step : 0;
    else if (below == 0) step = Range::Step;
    else if (below >= Range::HugeDenominator) step = !nearSmallest || scalesDenominator ? -Range::Step : 0;
    else if (nearSmallest) step = scalesDenominator ? 0 : Range::Step;
    else if (above <= Range::TinyNumerator) step = Range::Step;
    if (step == 0 || IsNan<F>(value)) return {FlushResult<F>(value, controls), rescale};
    if (step < 0 && !IsZero<F>(value) && ExponentField<F>(value) < Range::SmallestScalable) return {OverflowResult<F>(IsNegative<F>(value), controls), rescale};
    return {Scale<F>(value, step, controls), rescale};
}

template <typename F> constexpr typename F::Word DivideFuse(typename F::Word first, typename F::Word second, typename F::Word addend, bool rescale, FloatControls controls) {
    controls.keepInputs = true;
    const int step = !rescale ? 0 : ExponentField<F>(addend) > F::Bias ? DivisionRange<F>::Step : -DivisionRange<F>::Step;
    return FusedMultiplyAdd<F>(first, second, addend, controls, Tininess::BeforeSubnormalRounding, step);
}

template <typename F> constexpr typename F::Word DivideFixup(typename F::Word quotient, typename F::Word denominator, typename F::Word numerator, const FloatControls& controls) {
    denominator = FlushInput<F>(denominator, controls);
    numerator = FlushInput<F>(numerator, controls);
    if (IsNan<F>(numerator)) return NanResult<F>(numerator, controls);
    if (IsNan<F>(denominator)) return NanResult<F>(denominator, controls);
    const bool negative = IsNegative<F>(numerator) != IsNegative<F>(denominator);
    const auto sign = negative ? SignBit<F> : typename F::Word{0};
    if ((IsZero<F>(numerator) && IsZero<F>(denominator)) || (IsInfinite<F>(numerator) && IsInfinite<F>(denominator))) return DefaultNan<F>;
    if (IsZero<F>(denominator) || IsInfinite<F>(numerator)) return sign | Infinity<F>;
    if (IsInfinite<F>(denominator) || IsZero<F>(numerator)) return sign;
    if (ExponentField<F>(numerator) - ExponentField<F>(denominator) < DivisionRange<F>::SmallestQuotient) return Round<F>(Real<std::uint64_t>{negative, -4 * F::Bias, 1}, controls);
    if (IsNan<F>(quotient) || IsInfinite<F>(quotient)) return OverflowResult<F>(negative, controls);
    return sign | Magnitude<F>(quotient);
}

[[nodiscard]] std::uint64_t TwoOverPiSegment(std::uint64_t value, std::uint32_t segment, const FloatControls& controls);

}

#endif
