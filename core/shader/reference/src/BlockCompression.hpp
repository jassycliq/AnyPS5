#ifndef CORE_SHADER_REFERENCE_SRC_BLOCKCOMPRESSION_HPP
#define CORE_SHADER_REFERENCE_SRC_BLOCKCOMPRESSION_HPP

#include "ElementFormat.hpp"
#include <array>
#include <cstdint>

namespace ShaderReference {

enum class BlockCode : std::uint8_t { None, Bc1, Bc2, Bc3, Bc4, Bc5, Bc6, Bc7 };

struct BlockTexel {
    std::array<std::int32_t, 4> values{};
    std::array<std::uint32_t, 4> ones{};
    bool interpolatesAlpha = false;
};

[[nodiscard]] BlockTexel DecodeBlockTexel(BlockCode code, bool isSigned, const ElementWords& block, std::uint32_t texel);

}

#endif
