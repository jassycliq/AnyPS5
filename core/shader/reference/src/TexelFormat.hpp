#ifndef CORE_SHADER_REFERENCE_SRC_TEXELFORMAT_HPP
#define CORE_SHADER_REFERENCE_SRC_TEXELFORMAT_HPP

#include "BlockCompression.hpp"
#include "ElementFormat.hpp"
#include <cstdint>
#include <optional>

namespace ShaderReference {

enum class TexelCoding : std::uint8_t { Fields, SmallFloat, SharedExponent, Block };

struct TexelFormat {
    ElementFormat fields;
    TexelCoding coding = TexelCoding::Fields;
    BlockCode block = BlockCode::None;
    bool signedBlock = false;
    bool gammaColors = false;

    [[nodiscard]] std::uint32_t BlockEdge() const { return block == BlockCode::None ? 1u : 4u; }
    [[nodiscard]] bool Integer() const { return fields.Integer(); }
    [[nodiscard]] bool WideFloat() const { return fields.kind == NumberKind::Float && fields.widths[0] == 32u; }
    [[nodiscard]] bool Writable() const { return coding == TexelCoding::Fields && !gammaColors; }
    [[nodiscard]] bool IgnoresStores() const { return fields.bytes == 12u || (fields.components == 2u && fields.bytes == 1u); }
};

struct DecodedTexel {
    ElementWords channels{};
    bool assumed = false;
};

[[nodiscard]] std::optional<TexelFormat> ImageTexelFormat(std::uint32_t code);
[[nodiscard]] TexelFormat WithGammaColors(TexelFormat format);
[[nodiscard]] DecodedTexel DecodeTexel(const TexelFormat& format, const ElementWords& element, std::uint32_t texel, bool half);

}

#endif
