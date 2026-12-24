#ifndef CORE_SHADER_REFERENCE_SRC_SURFACELAYOUT_HPP
#define CORE_SHADER_REFERENCE_SRC_SURFACELAYOUT_HPP

#include "SwizzleEquation.hpp"
#include <array>
#include <cstdint>

namespace ShaderReference {

struct SurfaceShape {
    std::uint32_t swizzleMode = 0;
    bool volume = false;
    std::uint32_t elementBytes = 4;
    std::uint32_t samplesLog2 = 0;
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    std::uint32_t levels = 1;
    std::uint32_t linearPitch = 0;
};

class SurfaceLayout {
public:
    static constexpr std::uint32_t MaxLevels = 16;

    SurfaceLayout() = default;
    explicit SurfaceLayout(const SurfaceShape& shape);

    [[nodiscard]] bool Known() const { return linear || equation != nullptr; }
    [[nodiscard]] bool TailHolds(std::uint32_t level) const { return level >= firstInTail && level < endOfTail; }
    [[nodiscard]] std::uint64_t SliceBytes() const { return sliceBytes; }
    [[nodiscard]] std::uint64_t Address(std::uint64_t base, std::uint32_t level, std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t sample) const;

private:
    struct Level {
        std::uint64_t offset = 0;
        std::uint64_t pitch = 0;
        std::uint32_t tailX = 0;
        std::uint32_t tailY = 0;
    };

    void placeRows(const SurfaceShape& shape);
    void placeBlocks(const SurfaceShape& shape);
    void placeTail(std::uint32_t capacity);

    std::uint32_t elementBytes = 1;
    bool linear = false;
    std::uint64_t swizzleMask = 0;
    const SwizzleEquation* equation = nullptr;
    std::uint64_t sliceBytes = 0;
    std::uint32_t firstInTail = MaxLevels;
    std::uint32_t endOfTail = 0;
    std::array<Level, MaxLevels> levels{};
};

}

#endif
