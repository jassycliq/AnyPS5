#ifndef CORE_SHADER_REFERENCE_SRC_WEIGHTEDSUM_HPP
#define CORE_SHADER_REFERENCE_SRC_WEIGHTEDSUM_HPP

#include "FloatArithmetic.hpp"
#include <bit>
#include <cstdint>

namespace ShaderReference {

class WeightedSum {
public:
    void Add(std::uint32_t single, std::uint64_t weight) {
        if (weight == 0) return;
        single = FlushInput<Single>(single, Flushing);
        notNumber = notNumber || IsNan<Single>(single);
        if (IsInfinite<Single>(single)) (IsNegative<Single>(single) ? hasNegativeInfinity : hasPositiveInfinity) = true;
        const auto value = Expand<Single>(single);
        const Real<Wide> term{value.negative, value.exponent, static_cast<Wide>(value.significand) * weight};
        sum = empty ? term : Sum(sum, term, Rounding::NearestEven);
        empty = false;
    }

    template <typename F> [[nodiscard]] typename F::Word Mean(std::uint64_t totalWeight, Rounding rounding) const {
        if (notNumber || (hasPositiveInfinity && hasNegativeInfinity)) return DefaultNan<F>;
        if (hasPositiveInfinity || hasNegativeInfinity) return (hasNegativeInfinity ? SignBit<F> : 0u) | Infinity<F>;
        auto mean = sum;
        const int shift = std::countr_zero(totalWeight);
        const Wide divisor = totalWeight >> shift;
        mean.exponent -= shift;
        if (divisor != 1 && mean.significand != 0) {
            mean = Normalize(mean);
            mean.significand = (mean.significand / divisor << 1u) | (mean.significand % divisor != 0 ? 1u : 0u);
            --mean.exponent;
        }
        FloatControls controls;
        controls.rounding = rounding;
        controls.keepResults = F::Width == Half::Width;
        controls.saturateOverflow = rounding == Rounding::TowardZero;
        return Round<F>(mean, controls);
    }

private:
    using Wide = Double::Wide;

    static constexpr FloatControls Flushing{Rounding::NearestEven, false, false, false, false};

    Real<Wide> sum;
    bool empty = true;
    bool notNumber = false;
    bool hasPositiveInfinity = false;
    bool hasNegativeInfinity = false;
};

}

#endif
