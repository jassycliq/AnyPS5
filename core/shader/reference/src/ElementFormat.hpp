#ifndef CORE_SHADER_REFERENCE_SRC_ELEMENTFORMAT_HPP
#define CORE_SHADER_REFERENCE_SRC_ELEMENTFORMAT_HPP

#include <array>
#include <cstdint>
#include <optional>

namespace ShaderReference {

enum class NumberKind : std::uint8_t { UnsignedNormal, SignedNormal, UnsignedScaled, SignedScaled, UnsignedInteger, SignedInteger, Float };

struct ElementFormat {
    NumberKind kind = NumberKind::UnsignedInteger;
    std::uint8_t components = 0;
    std::uint8_t bytes = 0;
    std::array<std::uint8_t, 4> widths{};
    bool packed = false;

    [[nodiscard]] bool Integer() const { return kind == NumberKind::UnsignedInteger || kind == NumberKind::SignedInteger; }
    [[nodiscard]] std::uint32_t Constant(std::uint32_t select, bool half) const {
        if (select == 0) return 0;
        return Integer() ? 1u : half ? 0x3c00u : 0x3f800000u;
    }
};

using ElementWords = std::array<std::uint32_t, 4>;

[[nodiscard]] std::optional<ElementFormat> BufferElementFormat(std::uint32_t code);
[[nodiscard]] ElementWords SplitElement(const ElementFormat& format, const ElementWords& memory);
[[nodiscard]] ElementWords JoinElement(const ElementFormat& format, const ElementWords& fields);
[[nodiscard]] std::uint32_t DecodeField(const ElementFormat& format, std::uint32_t component, std::uint32_t field, bool half);
[[nodiscard]] std::uint32_t EncodeField(const ElementFormat& format, std::uint32_t component, std::uint32_t value, bool half);
[[nodiscard]] ElementWords SelectStoredComponents(const ElementFormat& format, std::uint32_t selects, const ElementWords& data, bool half);

}

#endif
