#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_SURFACESUMMARY_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_SURFACESUMMARY_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace AgcDriver {

using ReadMemory = std::function<std::optional<std::vector<std::byte>>(std::uint64_t address, std::size_t bytes)>;

struct SurfaceTexel {
    std::uint64_t address = 0;
    std::uint32_t texel = 0;
};

struct SampledSurface {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t slices = 0;
    std::uint32_t elementBytes = 0;
    std::uint32_t channels = 0;
    std::function<std::optional<SurfaceTexel>(std::uint32_t x, std::uint32_t y, std::uint32_t slice)> find;
    std::function<std::array<float, 4>(const std::byte* element, std::uint32_t texel)> decode;
};

struct SurfaceSummary {
    static constexpr std::uint32_t Columns = 32;
    static constexpr std::uint32_t Rows = 18;
    static constexpr std::uint32_t Cells = Columns * Rows;

    std::uint32_t slices = 0;
    std::uint32_t channels = 0;
    std::vector<float> cells;
    std::array<double, 4> mean{};
    double zeros = 0.0;
    double notNumbers = 0.0;
    std::uint64_t blocks = 0;
    std::uint64_t flatBlocks = 0;

    float Cell(std::uint32_t slice, std::uint32_t cell, std::uint32_t channel) const { return cells[(static_cast<std::size_t>(slice) * Cells + cell) * channels + channel]; }
};

struct WordSummary {
    std::uint64_t words = 0;
    std::uint64_t zeros = 0;
    std::uint64_t notNumbers = 0;

    void Add(std::span<const std::byte> bytes);
};

struct Finding {
    std::string_view name;
    bool inSecond = false;
    double share = 0.0;
};

struct SurfaceDetail {
    std::uint32_t samplesPerCellSide = 4;
    std::uint32_t mostSlices = 8;
};

struct ViewDifference {
    double share = 0.0;
    double brighterInSecond = 0.0;
    std::array<double, 4> box{};
    std::array<std::array<double, 4>, 2> means{};
};

struct WordsApart {
    std::uint64_t words = 0;
    std::uint64_t changed = 0;
    std::uint64_t apart = 0;

    void Add(std::span<const std::byte> first, std::span<const std::byte> second, float ratio);
};

struct BufferPiece {
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

std::optional<std::vector<std::array<float, 4>>> ReadGrid(const SampledSurface& surface, std::uint32_t columns, std::uint32_t rows, const ReadMemory& read);
std::optional<SurfaceSummary> SummarizeSurface(const SampledSurface& surface, const ReadMemory& read, const SurfaceDetail& detail = {});
std::vector<BufferPiece> PiecesOf(std::uint64_t bytes);
std::optional<WordSummary> SummarizeWords(std::uint64_t address, std::uint64_t bytes, const ReadMemory& read);
std::vector<Finding> CompareSummaries(const SurfaceSummary& first, const SurfaceSummary& second);
std::vector<Finding> CompareSummaries(const WordSummary& first, const WordSummary& second);
ViewDifference CompareViews(const SurfaceSummary& first, const SurfaceSummary& second, float ratio);

}

#endif
