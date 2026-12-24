#ifndef CORE_SHADER_REFERENCE_SRC_ATOMICS_HPP
#define CORE_SHADER_REFERENCE_SRC_ATOMICS_HPP

#include "FloatArithmetic.hpp"
#include <array>
#include <optional>
#include <type_traits>

namespace ShaderReference {

enum class AtomicFunction : std::uint8_t {
    Swap,
    CompareSwap,
    Add,
    Subtract,
    ReverseSubtract,
    ClampedSubtract,
    SignedMinimum,
    UnsignedMinimum,
    SignedMaximum,
    UnsignedMaximum,
    And,
    Or,
    Xor,
    Increment,
    Decrement,
    MaskedOr,
    Wrap,
    FloatCompareSwap,
    FloatMinimum,
    FloatMaximum,
    FloatAdd
};

constexpr std::optional<AtomicFunction> MemoryAtomicFunction(std::uint32_t index) {
    constexpr std::array<AtomicFunction, 17> functions{
        AtomicFunction::Swap, AtomicFunction::CompareSwap, AtomicFunction::Add, AtomicFunction::Subtract, AtomicFunction::ClampedSubtract, AtomicFunction::SignedMinimum,
        AtomicFunction::UnsignedMinimum, AtomicFunction::SignedMaximum, AtomicFunction::UnsignedMaximum, AtomicFunction::And, AtomicFunction::Or, AtomicFunction::Xor,
        AtomicFunction::Increment, AtomicFunction::Decrement, AtomicFunction::FloatCompareSwap, AtomicFunction::FloatMinimum, AtomicFunction::FloatMaximum,
    };
    if (index >= functions.size()) return std::nullopt;
    return functions[index];
}

template <typename Word> struct AtomicOperands {
    Word old = 0;
    Word data = 0;
    Word second = 0;
};

template <typename F> constexpr typename F::Word AtomicFloatLimit(typename F::Word old, typename F::Word data, bool larger, const FloatControls& controls) {
    old = FlushInput<F>(old, controls);
    data = FlushInput<F>(data, controls);
    if (IsSignalingNan<F>(data)) return data | QuietBit<F>;
    if (IsSignalingNan<F>(old)) return old | QuietBit<F>;
    if (IsNan<F>(old)) return data;
    if (IsNan<F>(data)) return old;
    const FloatControls exact;
    return larger ? Maximum<F>(old, data, exact) : Minimum<F>(old, data, exact);
}

template <typename F> constexpr typename F::Word AtomicFloatSum(typename F::Word old, typename F::Word data, FloatControls controls) {
    controls.rounding = Rounding::NearestEven;
    controls.ieee = true;
    return Add<F>(data, old, controls);
}

template <typename Word> constexpr Word ApplyAtomic(AtomicFunction function, const AtomicOperands<Word>& operands, const FloatControls& controls) {
    using Signed = std::make_signed_t<Word>;
    using Format = std::conditional_t<sizeof(Word) == 8, Double, Single>;
    const auto old = operands.old;
    const auto data = operands.data;
    const auto second = operands.second;
    switch (function) {
    case AtomicFunction::Swap: return data;
    case AtomicFunction::CompareSwap: return old == second ? data : old;
    case AtomicFunction::Add: return old + data;
    case AtomicFunction::Subtract: return old - data;
    case AtomicFunction::ReverseSubtract: return data - old;
    case AtomicFunction::ClampedSubtract: return old >= data ? old - data : 0;
    case AtomicFunction::SignedMinimum: return static_cast<Signed>(old) < static_cast<Signed>(data) ? old : data;
    case AtomicFunction::UnsignedMinimum: return old < data ? old : data;
    case AtomicFunction::SignedMaximum: return static_cast<Signed>(old) > static_cast<Signed>(data) ? old : data;
    case AtomicFunction::UnsignedMaximum: return old > data ? old : data;
    case AtomicFunction::And: return old & data;
    case AtomicFunction::Or: return old | data;
    case AtomicFunction::Xor: return old ^ data;
    case AtomicFunction::Increment: return old >= data ? 0 : old + 1;
    case AtomicFunction::Decrement: return old == 0 || old > data ? data : old - 1;
    case AtomicFunction::MaskedOr: return (old & ~data) | second;
    case AtomicFunction::Wrap: return old >= data ? old - data : old + second;
    case AtomicFunction::FloatCompareSwap: return Compare<Format>(old, second, controls) == Order::Equal ? data : old;
    case AtomicFunction::FloatMinimum: return AtomicFloatLimit<Format>(old, data, false, controls);
    case AtomicFunction::FloatMaximum: return AtomicFloatLimit<Format>(old, data, true, controls);
    case AtomicFunction::FloatAdd: return AtomicFloatSum<Format>(old, data, controls);
    }
    return old;
}

}

#endif
