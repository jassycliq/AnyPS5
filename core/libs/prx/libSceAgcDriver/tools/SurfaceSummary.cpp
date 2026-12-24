#include "SurfaceSummary.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace AgcDriver {

namespace {

constexpr std::uint64_t BlockBytes = 64u * 1024u;
constexpr std::uint64_t MostRunBytes = 64u * 1024u * 1024u;

constexpr std::uint64_t WholeBufferBytes = 1024u * 1024u;
constexpr std::uint64_t BufferPieceBytes = 4096;
constexpr std::uint64_t BufferPieces = 256;

constexpr double LeastFilledShare = 0.01;
constexpr double LeastNotNumberShare = 0.001;
constexpr double LeastNotNumberWords = 0.01;
constexpr double LeastZeroWordsApart = 0.5;
constexpr float DarkerBy = 8.0f;
constexpr double LitShareOfMean = 1.0 / 32.0;
constexpr double LeastDarkShare = 0.05;
constexpr double LeastFlatShareApart = 0.05;
constexpr std::uint64_t LeastFlatBlocksApart = 4;
constexpr float LeastFloat = 0x1p-20f;
constexpr float MostFloat = 0x1p40f;

struct Sample {
    std::uint64_t address;
    std::uint32_t texel;
    std::uint32_t at;
};

struct Grid {
    std::uint32_t columns;
    std::uint32_t rows;
    std::uint32_t slices;
};

std::uint32_t centerOf(std::uint32_t part, std::uint32_t parts, std::uint32_t size) {
    return static_cast<std::uint32_t>((2ull * part + 1u) * size / (2ull * parts));
}

std::vector<Sample> samplesOf(const SampledSurface& surface, const Grid& grid) {
    std::vector<Sample> samples;
    samples.reserve(static_cast<std::size_t>(grid.slices) * grid.rows * grid.columns);
    for (std::uint32_t slice = 0; slice < grid.slices; ++slice) {
        for (std::uint32_t row = 0; row < grid.rows; ++row) {
            for (std::uint32_t column = 0; column < grid.columns; ++column) {
                const auto place = surface.find(centerOf(column, grid.columns, surface.width), centerOf(row, grid.rows, surface.height), centerOf(slice, grid.slices, surface.slices));
                if (place) samples.push_back({place->address, place->texel, (slice * grid.rows + row) * grid.columns + column});
            }
        }
    }
    std::ranges::sort(samples, {}, &Sample::address);
    return samples;
}

template <class Blocks, class Texel>
bool readSamples(const SampledSurface& surface, const std::vector<Sample>& samples, const ReadMemory& read, const Blocks& blocks, const Texel& texel) {
    for (std::size_t first = 0; first < samples.size();) {
        const auto begin = samples[first].address / BlockBytes * BlockBytes;
        auto last = first + 1;
        while (last < samples.size() && samples[last].address / BlockBytes <= samples[last - 1].address / BlockBytes + 1u && samples[last].address - begin < MostRunBytes) ++last;
        auto address = begin;
        auto bytes = read(begin, static_cast<std::size_t>((samples[last - 1].address / BlockBytes + 1u) * BlockBytes - begin));
        if (bytes) {
            blocks(std::span<const std::byte>(*bytes));
        } else {
            address = samples[first].address;
            bytes = read(address, static_cast<std::size_t>(samples[last - 1].address + surface.elementBytes - address));
        }
        if (!bytes) return false;
        for (; first < last; ++first) texel(samples[first].at, surface.decode(bytes->data() + (samples[first].address - address), samples[first].texel));
    }
    return !samples.empty();
}

std::uint32_t cellOf(std::uint32_t sample, std::uint32_t samplesPerCellSide) {
    const auto columns = SurfaceSummary::Columns * samplesPerCellSide;
    return sample / columns / samplesPerCellSide * SurfaceSummary::Columns + sample % columns / samplesPerCellSide;
}

struct CellSums {
    explicit CellSums(const SampledSurface& surface, std::uint32_t slices) : channels(surface.channels), sums(static_cast<std::size_t>(slices) * SurfaceSummary::Cells * channels), counts(sums.size()) {}

    void Add(std::uint32_t cell, const std::array<float, 4>& texel) {
        bool zero = true, number = true;
        for (std::uint32_t channel = 0; channel < channels; ++channel) {
            zero = zero && texel[channel] == 0.0f;
            if (!std::isfinite(texel[channel])) {
                number = false;
                continue;
            }
            const auto at = static_cast<std::size_t>(cell) * channels + channel;
            sums[at] += std::abs(static_cast<double>(texel[channel]));
            ++counts[at];
        }
        ++samples;
        zeros += zero ? 1 : 0;
        notNumbers += number ? 0 : 1;
    }

    std::uint32_t channels;
    std::vector<double> sums;
    std::vector<std::uint32_t> counts;
    std::uint64_t samples = 0;
    std::uint64_t zeros = 0;
    std::uint64_t notNumbers = 0;
};

void countFlatBlocks(std::span<const std::byte> bytes, std::uint32_t elementBytes, SurfaceSummary& summary) {
    for (std::size_t at = 0; at + BlockBytes <= bytes.size(); at += BlockBytes) {
        ++summary.blocks;
        summary.flatBlocks += std::memcmp(bytes.data() + at, bytes.data() + at + elementBytes, BlockBytes - elementBytes) == 0 ? 1 : 0;
    }
}

float leastAround(const SurfaceSummary& summary, std::uint32_t slice, std::uint32_t cell, std::uint32_t channel) {
    const auto row = cell / SurfaceSummary::Columns;
    const auto column = cell % SurfaceSummary::Columns;
    auto least = std::numeric_limits<float>::max();
    for (auto y = row - std::min(row, 1u); y <= std::min(row + 1u, SurfaceSummary::Rows - 1u); ++y) {
        for (auto x = column - std::min(column, 1u); x <= std::min(column + 1u, SurfaceSummary::Columns - 1u); ++x) least = std::min(least, summary.Cell(slice, y * SurfaceSummary::Columns + x, channel));
    }
    return least;
}

double darkShare(const SurfaceSummary& lit, const SurfaceSummary& dark) {
    std::uint64_t most = 0;
    for (std::uint32_t channel = 0; channel < std::min(lit.channels, dark.channels); ++channel) {
        std::uint64_t cells = 0;
        for (std::uint32_t slice = 0; slice < lit.slices; ++slice) {
            for (std::uint32_t cell = 0; cell < SurfaceSummary::Cells; ++cell) {
                const auto least = leastAround(lit, slice, cell, channel);
                cells += dark.Cell(slice, cell, channel) * DarkerBy < least && lit.Cell(slice, cell, channel) > lit.mean[channel] * LitShareOfMean ? 1 : 0;
            }
        }
        most = std::max(most, cells);
    }
    return static_cast<double>(most) / (static_cast<double>(lit.slices) * SurfaceSummary::Cells);
}

template <class Summary, class Judge>
void judgeBoth(const Summary& first, const Summary& second, std::string_view name, const Judge& judge, std::vector<Finding>& findings) {
    if (const auto share = judge(first, second); share > 0.0) findings.push_back({name, false, share});
    if (const auto share = judge(second, first); share > 0.0) findings.push_back({name, true, share});
}

double shareOf(std::uint64_t part, std::uint64_t whole) {
    return whole == 0 ? 0.0 : static_cast<double>(part) / static_cast<double>(whole);
}

bool likeFloat(float value) {
    const auto size = std::abs(value);
    return size == 0.0f || (size >= LeastFloat && size <= MostFloat);
}

}

void WordSummary::Add(std::span<const std::byte> bytes) {
    for (std::size_t at = 0; at + sizeof(std::uint32_t) <= bytes.size(); at += sizeof(std::uint32_t)) {
        std::uint32_t word = 0;
        std::memcpy(&word, bytes.data() + at, sizeof(word));
        ++words;
        zeros += word == 0 ? 1 : 0;
        notNumbers += (word & 0x7fffffffu) > 0x7f800000u && word != 0xffffffffu ? 1 : 0;
    }
}

void WordsApart::Add(std::span<const std::byte> first, std::span<const std::byte> second, float ratio) {
    for (std::size_t at = 0; at + sizeof(float) <= std::min(first.size(), second.size()); at += sizeof(float)) {
        ++words;
        if (std::memcmp(first.data() + at, second.data() + at, sizeof(float)) == 0) continue;
        ++changed;
        std::array<float, 2> values{};
        std::memcpy(&values[0], first.data() + at, sizeof(float));
        std::memcpy(&values[1], second.data() + at, sizeof(float));
        const auto least = std::min(std::abs(values[0]), std::abs(values[1]));
        const auto most = std::max(std::abs(values[0]), std::abs(values[1]));
        apart += likeFloat(values[0]) && likeFloat(values[1]) && most >= ratio * least && most != 0.0f ? 1 : 0;
    }
}

std::optional<std::vector<std::array<float, 4>>> ReadGrid(const SampledSurface& surface, std::uint32_t columns, std::uint32_t rows, const ReadMemory& read) {
    std::vector<std::array<float, 4>> texels(static_cast<std::size_t>(columns) * rows);
    const bool complete = readSamples(surface, samplesOf(surface, {columns, rows, 1}), read, [](std::span<const std::byte>) {}, [&](std::uint32_t at, const std::array<float, 4>& texel) { texels[at] = texel; });
    return complete ? std::optional(std::move(texels)) : std::nullopt;
}

std::optional<SurfaceSummary> SummarizeSurface(const SampledSurface& surface, const ReadMemory& read, const SurfaceDetail& detail) {
    SurfaceSummary summary;
    summary.slices = std::min(surface.slices, detail.mostSlices);
    summary.channels = surface.channels;
    CellSums sums(surface, summary.slices);
    const auto side = detail.samplesPerCellSide;
    const auto samples = samplesOf(surface, {SurfaceSummary::Columns * side, SurfaceSummary::Rows * side, summary.slices});
    if (!readSamples(surface, samples, read, [&](std::span<const std::byte> bytes) { countFlatBlocks(bytes, surface.elementBytes, summary); }, [&](std::uint32_t at, const std::array<float, 4>& texel) { sums.Add(cellOf(at, side), texel); })) return std::nullopt;
    summary.cells.resize(sums.sums.size());
    std::array<double, 4> totals{};
    for (std::size_t at = 0; at < sums.sums.size(); ++at) {
        const auto mean = sums.counts[at] == 0 ? 0.0 : sums.sums[at] / sums.counts[at];
        summary.cells[at] = static_cast<float>(mean);
        totals[at % summary.channels] += mean;
    }
    for (std::uint32_t channel = 0; channel < summary.channels; ++channel) summary.mean[channel] = totals[channel] / (static_cast<double>(summary.slices) * SurfaceSummary::Cells);
    summary.zeros = shareOf(sums.zeros, sums.samples);
    summary.notNumbers = shareOf(sums.notNumbers, sums.samples);
    return summary;
}

std::vector<BufferPiece> PiecesOf(std::uint64_t bytes) {
    if (bytes <= WholeBufferBytes) return {{0, bytes}};
    std::vector<BufferPiece> pieces;
    for (std::uint64_t piece = 0; piece < BufferPieces; ++piece) pieces.push_back({(bytes - BufferPieceBytes) * piece / (BufferPieces - 1u) / sizeof(std::uint32_t) * sizeof(std::uint32_t), BufferPieceBytes});
    return pieces;
}

std::optional<WordSummary> SummarizeWords(std::uint64_t address, std::uint64_t bytes, const ReadMemory& read) {
    WordSummary summary;
    for (const auto& piece : PiecesOf(bytes)) {
        const auto data = read(address + piece.offset, static_cast<std::size_t>(piece.bytes));
        if (!data) return std::nullopt;
        summary.Add(*data);
    }
    return summary;
}

std::vector<Finding> CompareSummaries(const SurfaceSummary& first, const SurfaceSummary& second) {
    std::vector<Finding> findings;
    judgeBoth(first, second, "empty", [](const SurfaceSummary& empty, const SurfaceSummary& filled) { return empty.zeros == 1.0 && 1.0 - filled.zeros >= LeastFilledShare ? 1.0 - filled.zeros : 0.0; }, findings);
    if (!findings.empty()) return findings;
    judgeBoth(first, second, "not_numbers", [](const SurfaceSummary& broken, const SurfaceSummary& whole) { return broken.notNumbers >= LeastNotNumberShare && whole.notNumbers == 0.0 ? broken.notNumbers : 0.0; }, findings);
    if (first.slices == second.slices) {
        judgeBoth(first, second, "dark", [](const SurfaceSummary& dark, const SurfaceSummary& lit) {
            const auto share = darkShare(lit, dark);
            return share >= LeastDarkShare ? share : 0.0;
        }, findings);
    }
    judgeBoth(first, second, "flat", [](const SurfaceSummary& flat, const SurfaceSummary& other) {
        const auto apart = shareOf(flat.flatBlocks, flat.blocks) - shareOf(other.flatBlocks, other.blocks);
        return other.blocks != 0 && apart >= LeastFlatShareApart && flat.flatBlocks >= other.flatBlocks + LeastFlatBlocksApart ? apart : 0.0;
    }, findings);
    return findings;
}

std::vector<Finding> CompareSummaries(const WordSummary& first, const WordSummary& second) {
    std::vector<Finding> findings;
    judgeBoth(first, second, "empty", [](const WordSummary& empty, const WordSummary& filled) { return empty.zeros == empty.words && empty.words != 0 && filled.zeros < filled.words ? shareOf(filled.words - filled.zeros, filled.words) : 0.0; }, findings);
    if (!findings.empty()) return findings;
    judgeBoth(first, second, "zeros", [](const WordSummary& sparse, const WordSummary& filled) {
        const auto apart = shareOf(sparse.zeros, sparse.words) - shareOf(filled.zeros, filled.words);
        return apart >= LeastZeroWordsApart ? apart : 0.0;
    }, findings);
    judgeBoth(first, second, "not_numbers", [](const WordSummary& broken, const WordSummary& whole) {
        const auto share = shareOf(broken.notNumbers, broken.words);
        return share >= LeastNotNumberWords && whole.notNumbers == 0 ? share : 0.0;
    }, findings);
    return findings;
}

ViewDifference CompareViews(const SurfaceSummary& first, const SurfaceSummary& second, float ratio) {
    ViewDifference difference;
    const auto slices = std::min(first.slices, second.slices);
    const auto channels = std::min(first.channels, second.channels);
    std::uint64_t cells = 0, brighter = 0;
    std::array<std::uint32_t, 4> box{SurfaceSummary::Columns, SurfaceSummary::Rows, 0, 0};
    for (std::uint32_t slice = 0; slice < slices; ++slice) {
        for (std::uint32_t cell = 0; cell < SurfaceSummary::Cells; ++cell) {
            bool darker = false, lighter = false;
            for (std::uint32_t channel = 0; channel < channels; ++channel) {
                const auto floor = static_cast<float>(std::max(first.mean[channel], second.mean[channel]) * LitShareOfMean);
                const auto before = std::max(first.Cell(slice, cell, channel), floor);
                const auto after = std::max(second.Cell(slice, cell, channel), floor);
                darker = darker || before > ratio * after;
                lighter = lighter || after > ratio * before;
            }
            if (!darker && !lighter) continue;
            ++cells;
            brighter += lighter ? 1 : 0;
            const auto column = cell % SurfaceSummary::Columns;
            const auto row = cell / SurfaceSummary::Columns;
            box = {std::min(box[0], column), std::min(box[1], row), std::max(box[2], column + 1u), std::max(box[3], row + 1u)};
            for (std::uint32_t channel = 0; channel < channels; ++channel) {
                difference.means[0][channel] += first.Cell(slice, cell, channel);
                difference.means[1][channel] += second.Cell(slice, cell, channel);
            }
        }
    }
    if (cells == 0) return difference;
    difference.share = shareOf(cells, static_cast<std::uint64_t>(slices) * SurfaceSummary::Cells);
    difference.brighterInSecond = shareOf(brighter, cells);
    for (std::size_t side = 0; side < box.size(); ++side) difference.box[side] = static_cast<double>(box[side]) / (side % 2u == 0 ? SurfaceSummary::Columns : SurfaceSummary::Rows);
    for (auto& mean : difference.means) std::ranges::transform(mean, mean.begin(), [&](double sum) { return sum / static_cast<double>(cells); });
    return difference;
}

}
