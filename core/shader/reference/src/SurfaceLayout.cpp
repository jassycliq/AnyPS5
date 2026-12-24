#include "SurfaceLayout.hpp"
#include <algorithm>
#include <bit>

namespace ShaderReference {

namespace {

constexpr std::uint32_t RowAlignment = 256;
constexpr std::uint32_t SmallestBlockLog2 = 8;
constexpr std::uint32_t FirstXorMode = 16;
constexpr std::uint32_t DepthSwizzle = 0;

struct Extent {
    std::uint32_t width;
    std::uint32_t height;
};

constexpr std::array<Extent, 5> SmallBlocks{{{16, 16}, {16, 8}, {8, 8}, {8, 4}, {4, 4}}};
constexpr std::array<Extent, 5> SmallThickBlocks{{{8, 4}, {4, 4}, {4, 4}, {4, 2}, {2, 2}}};

std::uint32_t shiftUp(std::uint32_t value, std::uint32_t shift) { return static_cast<std::uint32_t>((static_cast<std::uint64_t>(value) + (1ull << shift) - 1u) >> shift); }

Extent levelExtent(const SurfaceShape& shape, std::uint32_t level) { return {shiftUp(std::max(shape.width, 1u), level), shiftUp(std::max(shape.height, 1u), level)}; }

Extent tailLimit(const SwizzleEquation& equation, std::uint32_t mode, std::uint32_t elementBytesLog2) {
    Extent limit{1u << equation.blockWidthLog2, 1u << equation.blockHeightLog2};
    if (equation.blockDepthLog2 != 0 && equation.blockBytesLog2 % 3u == 0) {
        limit.height /= 2u;
        return limit;
    }
    limit.width /= 2u;
    if (mode % 4u == DepthSwizzle) {
        limit.width /= elementBytesLog2 < 2u ? 2u : 1u;
        limit.height /= elementBytesLog2 < 1u ? 2u : 1u;
    }
    return limit;
}

std::uint32_t tailCapacity(const SwizzleEquation& equation) {
    const auto thick = equation.blockDepthLog2 != 0 ? (equation.blockBytesLog2 - SmallestBlockLog2) / 3u : 0u;
    const auto size = equation.blockBytesLog2 - thick;
    return size <= 11u ? 1u + (1u << (size - 9u)) : size - 4u;
}

std::uint32_t everySecondBit(std::uint32_t value) {
    std::uint32_t result = 0;
    for (std::uint32_t bit = 0; bit < 16u; ++bit) result |= ((value >> (2u * bit)) & 1u) << bit;
    return result;
}

}

SurfaceLayout::SurfaceLayout(const SurfaceShape& shape) : elementBytes(shape.elementBytes), linear(shape.swizzleMode == 0) {
    if (linear) {
        placeRows(shape);
        return;
    }
    if (!std::has_single_bit(elementBytes)) return;
    equation = FindSwizzleEquation(shape.volume, shape.swizzleMode, static_cast<std::uint32_t>(std::countr_zero(elementBytes)), shape.samplesLog2);
    if (equation == nullptr) return;
    if (shape.swizzleMode >= FirstXorMode) swizzleMask = (1ull << equation->blockBytesLog2) - 1u;
    placeBlocks(shape);
}

void SurfaceLayout::placeRows(const SurfaceShape& shape) {
    for (auto level = shape.levels; level-- > 0;) {
        const auto extent = levelExtent(shape, level);
        const auto width = shape.levels == 1u ? std::max(extent.width, shape.linearPitch) : extent.width;
        const auto pitch = (static_cast<std::uint64_t>(width) * elementBytes + RowAlignment - 1u) / RowAlignment * RowAlignment;
        levels[level] = {sliceBytes, pitch, 0, 0};
        sliceBytes += pitch * extent.height;
    }
}

void SurfaceLayout::placeBlocks(const SurfaceShape& shape) {
    auto separate = shape.levels;
    if (shape.levels > 1u && equation->blockBytesLog2 > SmallestBlockLog2) {
        const auto limit = tailLimit(*equation, shape.swizzleMode, static_cast<std::uint32_t>(std::countr_zero(elementBytes)));
        const auto capacity = tailCapacity(*equation);
        const auto fits = [&](std::uint32_t level) {
            const auto extent = levelExtent(shape, level);
            return extent.width <= limit.width && extent.height <= limit.height && shape.levels - level <= capacity;
        };
        separate = 0;
        while (separate < shape.levels && !fits(separate)) ++separate;
        if (separate < shape.levels) {
            firstInTail = separate;
            endOfTail = std::min(separate + capacity, MaxLevels);
            placeTail(capacity);
            sliceBytes = 1ull << equation->blockBytesLog2;
        }
    }
    for (auto level = separate; level-- > 0;) {
        const auto extent = levelExtent(shape, level);
        const auto across = shiftUp(extent.width, equation->blockWidthLog2);
        levels[level] = {sliceBytes, across, 0, 0};
        sliceBytes += static_cast<std::uint64_t>(across) * shiftUp(extent.height, equation->blockHeightLog2) << equation->blockBytesLog2;
    }
}

void SurfaceLayout::placeTail(std::uint32_t capacity) {
    const auto& small = (equation->blockDepthLog2 != 0 ? SmallThickBlocks : SmallBlocks)[static_cast<std::size_t>(std::countr_zero(elementBytes))];
    for (auto level = firstInTail; level < endOfTail; ++level) {
        const auto slot = capacity - 1u - (level - firstInTail);
        const auto blocks = slot > 6u ? 1u << (slot - 4u) : slot;
        levels[level] = {0, 0, everySecondBit(blocks >> 1u) * small.width, everySecondBit(blocks) * small.height};
    }
}

std::uint64_t SurfaceLayout::Address(std::uint64_t base, std::uint32_t level, std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t sample) const {
    const auto& place = levels[level];
    if (linear) return base + z * sliceBytes + place.offset + y * place.pitch + static_cast<std::uint64_t>(x) * elementBytes;
    const auto block = (y >> equation->blockHeightLog2) * place.pitch + (x >> equation->blockWidthLog2);
    const auto within = equation->Offset(x + place.tailX, y + place.tailY, z, sample);
    return (base & ~swizzleMask) + (z >> equation->blockDepthLog2) * sliceBytes + place.offset + (block << equation->blockBytesLog2) + (within ^ (base & swizzleMask));
}

}
