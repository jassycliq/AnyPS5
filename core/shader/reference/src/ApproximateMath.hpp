#ifndef CORE_SHADER_REFERENCE_SRC_APPROXIMATEMATH_HPP
#define CORE_SHADER_REFERENCE_SRC_APPROXIMATEMATH_HPP

#include "FloatArithmetic.hpp"

namespace ShaderReference {

enum class Approximation : std::uint8_t { Reciprocal, ReciprocalSquareRoot, SquareRoot, Exponential, Logarithm, Sine, Cosine };

[[nodiscard]] std::uint32_t HardwareReciprocal32(std::uint32_t bits);
[[nodiscard]] std::uint32_t HardwareRootReciprocal32(std::uint32_t bits);
[[nodiscard]] std::uint32_t HardwareRoot32(std::uint32_t bits);
[[nodiscard]] std::uint32_t HardwareExponential32(std::uint32_t bits);
[[nodiscard]] std::uint32_t HardwareLogarithm32(std::uint32_t bits);
[[nodiscard]] std::uint32_t HardwareSine32(std::uint32_t bits, bool cosine);
[[nodiscard]] std::uint64_t HardwareReciprocal64(std::uint64_t bits);
[[nodiscard]] std::uint64_t HardwareRootReciprocal64(std::uint64_t bits);
[[nodiscard]] std::uint64_t HardwareRoot64(std::uint64_t bits);

template <typename F> [[nodiscard]] typename F::Word Approximate(Approximation function, typename F::Word bits, FloatControls controls);

}

#endif
