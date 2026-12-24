#ifndef CORE_SHADER_REFERENCE_SRC_SWIZZLEEQUATION_HPP
#define CORE_SHADER_REFERENCE_SRC_SWIZZLEEQUATION_HPP

#include <array>
#include <cstdint>

namespace ShaderReference {

struct SwizzleEquation {
    std::uint32_t blockBytesLog2 = 0;
    std::uint32_t blockWidthLog2 = 0;
    std::uint32_t blockHeightLog2 = 0;
    std::uint32_t blockDepthLog2 = 0;
    std::array<std::uint16_t, 256> columns{};
    std::array<std::uint16_t, 1024> rows{};
    std::array<std::uint16_t, 128> slices{};
    std::array<std::uint16_t, 8> samples{};

    [[nodiscard]] std::uint32_t Offset(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t sample) const {
        return static_cast<std::uint32_t>(columns[x % columns.size()] ^ rows[y % rows.size()] ^ slices[z % slices.size()] ^ samples[sample % samples.size()]);
    }
};

[[nodiscard]] const SwizzleEquation* FindSwizzleEquation(bool volume, std::uint32_t mode, std::uint32_t elementBytesLog2, std::uint32_t samplesLog2);

}

#endif
