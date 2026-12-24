#include "ApproximateMath.hpp"

namespace ShaderReference {

namespace {

std::uint32_t evaluateSingle(Approximation function, std::uint32_t bits) {
    switch (function) {
    case Approximation::Reciprocal: return HardwareReciprocal32(bits);
    case Approximation::ReciprocalSquareRoot: return HardwareRootReciprocal32(bits);
    case Approximation::SquareRoot: return HardwareRoot32(bits);
    case Approximation::Exponential: return HardwareExponential32(bits);
    case Approximation::Logarithm: return HardwareLogarithm32(bits);
    case Approximation::Sine: return HardwareSine32(bits, false);
    case Approximation::Cosine: return HardwareSine32(bits, true);
    }
    return bits;
}

std::uint32_t evaluateHalf(Approximation function, std::uint32_t bits, FloatControls controls) {
    constexpr std::uint32_t exponentialTie = 0x11c5u;
    const FloatControls exact;
    controls.rounding = Rounding::NearestEven;
    if (function == Approximation::Exponential && bits == exponentialTie) controls.rounding = Rounding::TowardPositive;
    const auto result = evaluateSingle(function, Convert<Single, Half>(bits, exact, exact));
    if (controls.saturateOverflow && IsInfinite<Single>(result)) return (IsNegative<Single>(result) ? SignBit<Half> : 0u) | LargestFinite<Half>;
    return Convert<Half, Single>(result, exact, controls, Tininess::AfterSubnormalRounding);
}

std::uint64_t evaluateDouble(Approximation function, std::uint64_t bits) {
    switch (function) {
    case Approximation::Reciprocal: return HardwareReciprocal64(bits);
    case Approximation::ReciprocalSquareRoot: return HardwareRootReciprocal64(bits);
    default: return HardwareRoot64(bits);
    }
}

}

template <typename F> typename F::Word Approximate(Approximation function, typename F::Word bits, FloatControls controls) {
    const bool periodic = function == Approximation::Sine || function == Approximation::Cosine;
    if constexpr (F::Width == 32) {
        controls.keepInputs = controls.keepInputs && periodic;
        controls.keepResults = controls.keepResults && periodic;
    }
    bits = FlushInput<F>(bits, controls);
    if (IsNan<F>(bits)) return NanResult<F>(bits, controls);
    const bool negative = IsNegative<F>(bits);
    const bool zero = IsZero<F>(bits);
    const auto sign = bits & SignBit<F>;
    const auto infinity = controls.saturateOverflow ? LargestFinite<F> : Infinity<F>;
    switch (function) {
    case Approximation::Reciprocal:
        if (zero) return sign | infinity;
        if (IsInfinite<F>(bits)) return sign;
        break;
    case Approximation::ReciprocalSquareRoot:
        if (zero) return sign | infinity;
        if (negative) return DefaultNan<F>;
        if (IsInfinite<F>(bits)) return 0;
        break;
    case Approximation::SquareRoot:
        if (zero) return bits;
        if (negative) return DefaultNan<F>;
        if (IsInfinite<F>(bits)) return bits;
        break;
    case Approximation::Exponential:
        if (IsInfinite<F>(bits)) return negative ? 0 : bits;
        break;
    case Approximation::Logarithm:
        if (zero) return SignBit<F> | infinity;
        if (negative) return DefaultNan<F>;
        if (IsInfinite<F>(bits)) return bits;
        break;
    case Approximation::Sine:
    case Approximation::Cosine:
        if (IsInfinite<F>(bits)) return DefaultNan<F>;
        if (zero) return function == Approximation::Sine ? bits : One<F>;
        break;
    }
    if constexpr (F::Width == 16) return evaluateHalf(function, bits, controls);
    else if constexpr (F::Width == 32) return FlushResult<F>(evaluateSingle(function, bits), controls);
    else return FlushResult<F>(evaluateDouble(function, bits), controls);
}

template Half::Word Approximate<Half>(Approximation, Half::Word, FloatControls);
template Single::Word Approximate<Single>(Approximation, Single::Word, FloatControls);
template Double::Word Approximate<Double>(Approximation, Double::Word, FloatControls);

}
