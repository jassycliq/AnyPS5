#include "CaptureSide.hpp"
#include "ShaderReference/ImageReader.hpp"
#include <algorithm>
#include <bit>
#include <limits>
#include <utility>

namespace AgcDriver {

namespace {

constexpr std::uint64_t PageBytes = 4096;
constexpr std::uint64_t WriterBlockBytes = 64u * 1024u;
constexpr std::size_t MostPages = 256;

std::string keyOf(const SlotSource& source) {
    std::string key;
    if (const auto* const words = std::get_if<ImageWords>(&source)) {
        for (const auto word : *words) key += std::to_string(word) + ",";
    } else if (const auto* const target = std::get_if<TargetSurface>(&source)) {
        key = target->format.name + "," + std::to_string(target->address) + "," + std::to_string(target->width) + "," + std::to_string(target->height) + "," + std::to_string(target->layout.Bytes());
    }
    return key;
}

SampledSurface texelsOf(const TargetSurface& target) {
    SampledSurface texels{target.width, target.height, 1, target.format.bytes, static_cast<std::uint32_t>(target.format.channelBits.size()), {}, {}};
    texels.find = [axes = target.layout.AxisOffsets(), address = target.address](std::uint32_t x, std::uint32_t y, std::uint32_t) { return std::optional(SurfaceTexel{address + axes.Offset(x, y), 0}); };
    texels.decode = [decode = TexelDecoder(target.format), whole = target.format.kind == ChannelKind::Uint || target.format.kind == ChannelKind::Sint](const std::byte* element, std::uint32_t) {
        auto values = decode(element);
        if (whole) std::ranges::transform(values, values.begin(), [](float value) { return value == 0.0f ? 0.0f : 1.0f; });
        return values;
    };
    return texels;
}

SampledSurface texelsOf(std::shared_ptr<const ShaderReference::ImageReader> image) {
    const auto level = image->LargestLevel();
    const auto extent = image->Extent(level);
    SampledSurface texels{extent.width, extent.height, extent.slices, image->ElementBytes(), image->Components(), {}, {}};
    texels.find = [image, level](std::uint32_t x, std::uint32_t y, std::uint32_t slice) {
        const auto element = image->Find(level, x, y, slice);
        return element ? std::optional(SurfaceTexel{element->address, element->texel}) : std::nullopt;
    };
    texels.decode = [image](const std::byte* element, std::uint32_t texel) {
        const auto words = image->Decode(element, texel);
        std::array<float, 4> values{};
        for (std::uint32_t channel = 0; channel < image->Components(); ++channel) values[channel] = !image->Integer() ? std::bit_cast<float>(words[channel]) : words[channel] == 0 ? 0.0f : 1.0f;
        return values;
    };
    return texels;
}

std::pair<std::uint64_t, std::uint64_t> spanOf(const SampledSurface& texels) {
    constexpr std::uint32_t Steps = 16;
    auto begin = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t end = 0;
    const auto at = [](std::uint32_t step, std::uint32_t size) { return static_cast<std::uint32_t>(static_cast<std::uint64_t>(size - 1u) * step / Steps); };
    for (std::uint32_t slice = 0; slice <= Steps; ++slice) {
        for (std::uint32_t row = 0; row <= Steps; ++row) {
            for (std::uint32_t column = 0; column <= Steps; ++column) {
                const auto place = texels.find(at(column, texels.width), at(row, texels.height), at(slice, texels.slices));
                if (!place) continue;
                begin = std::min(begin, place->address);
                end = std::max(end, place->address + texels.elementBytes);
            }
        }
        if (texels.slices == 1) break;
    }
    if (begin >= end) return {0, 0};
    const auto unit = end - begin > WriterBlockBytes ? WriterBlockBytes : PageBytes;
    return {begin / unit * unit, (end + unit - 1u) / unit * unit};
}

}

CaptureSide::CaptureSide(const std::filesystem::path& recordDirectory, const std::filesystem::path& captureDirectory) : record(recordDirectory), inputs(recordDirectory / "inputs.jsonl"), capture(captureDirectory), memory(capture, recordDirectory) {
    for (const auto& pass : record.Passes()) {
        for (const auto& page : pass.pages) {
            auto& entries = writers[page.address / WriterBlockBytes];
            if (entries.empty() || entries.back() != pass.index) entries.push_back(static_cast<std::uint32_t>(pass.index));
        }
    }
}

ReadMemory CaptureSide::readerAt(std::uint64_t group) {
    return [this, group](std::uint64_t address, std::size_t bytes) -> std::optional<std::vector<std::byte>> {
        if (memory.Held(address, bytes) < bytes) return std::nullopt;
        return memory.Read(group, address, bytes);
    };
}

std::optional<std::size_t> CaptureSide::writerOf(std::uint64_t address, std::uint64_t bytes, std::size_t entries) const {
    std::optional<std::size_t> last;
    if (bytes == 0) return last;
    for (auto block = address / WriterBlockBytes; block <= (address + bytes - 1u) / WriterBlockBytes; ++block) {
        const auto found = writers.find(block);
        if (found == writers.end()) continue;
        const auto next = std::ranges::lower_bound(found->second, entries, {}, [](std::uint32_t entry) { return static_cast<std::size_t>(entry); });
        if (next != found->second.begin()) last = std::max(last, std::optional<std::size_t>(*std::prev(next)));
    }
    return last;
}

CaptureSide::KnownSurface* CaptureSide::surfaceOf(const SlotSource& source) {
    const auto key = keyOf(source);
    if (key.empty()) return nullptr;
    const auto [found, added] = surfaces.try_emplace(key);
    auto& known = found->second;
    if (!added) return &known;
    if (const auto* const target = std::get_if<TargetSurface>(&source)) {
        known.shape.format = target->format.name;
        known.texels = texelsOf(*target);
    } else {
        const auto image = std::make_shared<const ShaderReference::ImageReader>(std::get<ImageWords>(source));
        known.shape.null = image->State() == ShaderReference::ImageState::Null;
        known.shape.format = "format " + std::to_string((std::get<ImageWords>(source)[1] >> 20u) & 0x1ffu);
        if (image->State() == ShaderReference::ImageState::Ready) known.texels = texelsOf(image);
    }
    known.shape.size = {known.texels.width, known.texels.height, known.texels.slices};
    if (known.texels.find) std::tie(known.begin, known.end) = spanOf(known.texels);
    known.shape.address = known.begin;
    known.shape.bytes = known.end - known.begin;
    return &known;
}

MemoryPiece CaptureSide::extentOf(const SlotSource& source) {
    if (const auto* const piece = std::get_if<MemoryPiece>(&source)) return *piece;
    const auto* const known = surfaceOf(source);
    return known == nullptr ? MemoryPiece{} : MemoryPiece{known->begin, known->end - known->begin};
}

bool CaptureSide::Changes(const RecordedPass& pass, const SlotSource& source) {
    if (const auto* const pages = std::get_if<PageList>(&source)) return !pages->empty();
    const auto extent = extentOf(source);
    const auto first = std::ranges::lower_bound(pass.pages, extent.address / PageBytes * PageBytes, {}, &RecordedPage::address);
    return first != pass.pages.end() && first->address < extent.address + extent.bytes;
}

PageList CaptureSide::OtherPages(const RecordedPass& pass, const std::vector<SlotSource>& known) {
    PageList pages;
    for (const auto& page : pass.pages) pages.push_back(page.address);
    for (const auto& source : known) {
        const auto extent = extentOf(source);
        const auto first = std::ranges::lower_bound(pages, extent.address / PageBytes * PageBytes);
        pages.erase(first, std::lower_bound(first, pages.end(), extent.address + extent.bytes));
    }
    return pages;
}

SlotState CaptureSide::stateOf(const MemoryPiece& piece, const Moment& moment) {
    SlotState state;
    state.address = piece.address;
    state.null = piece.address == 0 || piece.bytes == 0;
    if (state.null) return state;
    state.bytes = memory.Held(piece.address, piece.bytes);
    if (state.bytes == 0) return state;
    state.writer = writerOf(piece.address, state.bytes, moment.entries);
    auto& summary = pieces[{piece.address, state.bytes, state.writer}];
    if (summary == nullptr) {
        if (auto words = SummarizeWords(piece.address, state.bytes, readerAt(moment.group))) summary = std::make_shared<const WordSummary>(*words);
    }
    state.words = summary;
    return state;
}

SlotState CaptureSide::stateOf(const PageList& pages, const Moment& moment) {
    SlotState state;
    state.null = pages.empty();
    if (state.null) return state;
    state.address = pages.front();
    state.bytes = pages.size() * PageBytes;
    WordSummary words;
    const auto shown = std::min(pages.size(), MostPages);
    for (std::size_t index = 0; index < shown; ++index) {
        const auto page = pages[index * pages.size() / shown];
        const auto bytes = static_cast<std::size_t>(memory.Held(page, page / PageBytes * PageBytes + PageBytes - page));
        words.Add(memory.Read(moment.group, page, bytes));
    }
    state.words = std::make_shared<const WordSummary>(words);
    return state;
}

SlotState CaptureSide::State(const SlotSource& source, const Moment& moment) {
    if (const auto* const piece = std::get_if<MemoryPiece>(&source)) return stateOf(*piece, moment);
    if (const auto* const pages = std::get_if<PageList>(&source)) return stateOf(*pages, moment);
    auto& known = *surfaceOf(source);
    auto state = known.shape;
    if (!known.texels.find) return state;
    state.writer = writerOf(known.begin, known.end - known.begin, moment.entries);
    const auto [found, added] = known.summaries.try_emplace(state.writer);
    if (added) {
        if (auto summary = SummarizeSurface(known.texels, readerAt(moment.group))) found->second = std::make_shared<const SurfaceSummary>(std::move(*summary));
    }
    state.surface = found->second;
    return state;
}

std::optional<std::vector<std::array<float, 4>>> CaptureSide::Picture(const SlotSource& source, const Moment& moment, std::uint32_t columns, std::uint32_t rows) {
    const auto* const known = surfaceOf(source);
    if (known == nullptr || !known->texels.find) return std::nullopt;
    return ReadGrid(known->texels, columns, rows, readerAt(moment.group));
}

}
