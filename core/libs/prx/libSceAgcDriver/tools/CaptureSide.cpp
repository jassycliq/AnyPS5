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

std::string KeyOf(const SlotSource& source) {
    std::string key;
    if (const auto* const words = std::get_if<ImageWords>(&source)) {
        for (const auto word : *words) key += std::to_string(word) + ",";
    } else if (const auto* const target = std::get_if<TargetSurface>(&source)) {
        key = target->format.name + "," + std::to_string(target->address) + "," + std::to_string(target->width) + "," + std::to_string(target->height) + "," + std::to_string(target->layout.Bytes());
    } else if (const auto* const piece = std::get_if<MemoryPiece>(&source)) {
        key = std::to_string(piece->address) + "+" + std::to_string(piece->bytes);
    } else {
        for (const auto page : std::get<PageList>(source)) key += std::to_string(page) + ";";
    }
    return key;
}

Recording::Recording(const std::filesystem::path& record, const std::filesystem::path& captureDirectory) : directory(record), passes(record), inputs(record / "inputs.jsonl"), capture(captureDirectory) {
    for (const auto& pass : passes.Passes()) {
        for (const auto& page : pass.pages) {
            auto& entries = writers[page.address / WriterBlockBytes];
            if (entries.empty() || entries.back() != pass.index) entries.push_back(static_cast<std::uint32_t>(pass.index));
        }
    }
}

CaptureSide::CaptureSide(std::shared_ptr<const Recording> source, const std::filesystem::path& content, const SurfaceDetail& detail) : recording(std::move(source)), holdsPasses(content == recording->directory), memory(recording->capture, content), detail(detail) {}

ReadMemory CaptureSide::ReaderAt(std::uint64_t group) {
    return [this, group](std::uint64_t address, std::size_t bytes) -> std::optional<std::vector<std::byte>> {
        if (memory.Held(address, bytes) < bytes) return std::nullopt;
        return memory.Read(group, address, bytes);
    };
}

std::optional<std::size_t> CaptureSide::Writer(const MemoryPiece& piece, std::size_t entries) {
    std::optional<std::size_t> last;
    if (piece.bytes == 0) return last;
    for (auto block = piece.address / WriterBlockBytes; block <= (piece.address + piece.bytes - 1u) / WriterBlockBytes; ++block) {
        const auto found = recording->writers.find(block);
        if (found == recording->writers.end()) continue;
        const auto begin = std::max(piece.address, block * WriterBlockBytes);
        const MemoryPiece part{begin, std::min(piece.address + piece.bytes, (block + 1u) * WriterBlockBytes) - begin};
        for (auto next = std::ranges::lower_bound(found->second, entries, {}, [](std::uint32_t entry) { return static_cast<std::size_t>(entry); }); next != found->second.begin();) {
            const std::size_t entry = *--next;
            if (last && entry <= *last) break;
            if (ChangesBytes(recording->passes.Passes()[entry], part)) last = entry;
        }
    }
    return last;
}

CaptureSide::KnownSurface* CaptureSide::surfaceOf(const SlotSource& source) {
    if (!std::holds_alternative<ImageWords>(source) && !std::holds_alternative<TargetSurface>(source)) return nullptr;
    const auto [found, added] = surfaces.try_emplace(KeyOf(source));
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

MemoryPiece CaptureSide::Extent(const SlotSource& source) {
    if (const auto* const piece = std::get_if<MemoryPiece>(&source)) return *piece;
    const auto* const known = surfaceOf(source);
    return known == nullptr ? MemoryPiece{} : MemoryPiece{known->begin, known->end - known->begin};
}

bool CaptureSide::ChangesPages(const RecordedPass& pass, const MemoryPiece& piece) {
    const auto first = std::ranges::lower_bound(pass.pages, piece.address / PageBytes * PageBytes, {}, &RecordedPage::address);
    return first != pass.pages.end() && first->address < piece.address + piece.bytes;
}

bool CaptureSide::ChangesBytes(const RecordedPass& pass, const MemoryPiece& piece) {
    const auto end = piece.address + piece.bytes;
    const auto first = std::ranges::lower_bound(pass.pages, piece.address / PageBytes * PageBytes, {}, &RecordedPage::address);
    const auto last = std::ranges::lower_bound(first, pass.pages.end(), end, {}, &RecordedPage::address);
    const auto partOf = [&](const RecordedPage& page) {
        const auto begin = std::max(piece.address, page.address);
        return MemoryPiece{begin, std::min(end, page.address + PageBytes) - begin};
    };
    if (first == last) return false;
    if (!holdsPasses || !pass.contentBefore || !pass.contentAfter || std::any_of(first, last, [&](const RecordedPage& page) { return partOf(page).bytes == PageBytes; })) return true;
    return std::any_of(first, last, [&](const RecordedPage& page) {
        const auto part = partOf(page);
        const auto [known, added] = partChanges.try_emplace({part.address, part.bytes, pass.index}, false);
        if (added) known->second = memory.Read(*pass.contentBefore, part.address, part.bytes) != memory.Read(*pass.contentAfter, part.address, part.bytes);
        return known->second;
    });
}

bool CaptureSide::Changes(const RecordedPass& pass, const SlotSource& source) {
    if (const auto* const pages = std::get_if<PageList>(&source)) return !pages->empty();
    return ChangesBytes(pass, Extent(source));
}

PageList CaptureSide::OtherPages(const RecordedPass& pass, const std::vector<SlotSource>& known) {
    PageList pages;
    for (const auto& page : pass.pages) pages.push_back(page.address);
    for (const auto& source : known) {
        const auto extent = Extent(source);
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
    state.writer = Writer({piece.address, state.bytes}, moment.entries);
    auto& summary = pieces[{piece.address, state.bytes, state.writer}];
    if (summary == nullptr) {
        if (auto words = SummarizeWords(piece.address, state.bytes, ReaderAt(moment.group))) summary = std::make_shared<const WordSummary>(*words);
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

SlotState CaptureSide::Shape(const SlotSource& source) {
    if (const auto* const known = surfaceOf(source)) return known->shape;
    SlotState state;
    if (const auto* const pages = std::get_if<PageList>(&source)) {
        state.address = pages->empty() ? 0 : pages->front();
        state.bytes = pages->size() * PageBytes;
    } else {
        const auto& piece = std::get<MemoryPiece>(source);
        state.address = piece.address;
        state.bytes = piece.bytes;
    }
    state.null = state.address == 0 || state.bytes == 0;
    return state;
}

SlotState CaptureSide::State(const SlotSource& source, const Moment& moment) {
    if (const auto* const piece = std::get_if<MemoryPiece>(&source)) return stateOf(*piece, moment);
    if (const auto* const pages = std::get_if<PageList>(&source)) return stateOf(*pages, moment);
    auto& known = *surfaceOf(source);
    auto state = known.shape;
    if (!known.texels.find) return state;
    state.writer = Writer({known.begin, known.end - known.begin}, moment.entries);
    const auto [found, added] = known.summaries.try_emplace(state.writer);
    if (added) {
        if (auto summary = SummarizeSurface(known.texels, ReaderAt(moment.group), detail)) found->second = std::make_shared<const SurfaceSummary>(std::move(*summary));
    }
    state.surface = found->second;
    return state;
}

std::pair<TexelState, std::optional<SurfaceTexel>> CaptureSide::locate(const KnownSurface& known, const Place& place) {
    const auto at = [](double share, std::uint32_t size) { return std::min(static_cast<std::uint32_t>(share * size), size - 1u); };
    TexelState state;
    state.at = {at(place.x, known.texels.width), at(place.y, known.texels.height)};
    state.channels = known.texels.channels;
    const auto found = known.texels.find(state.at[0], state.at[1], 0);
    if (found) state.address = found->address;
    return {state, found};
}

std::optional<std::uint64_t> CaptureSide::TexelAddress(const SlotSource& source, const Place& place) {
    const auto* const known = surfaceOf(source);
    if (known == nullptr || !known->texels.find) return std::nullopt;
    const auto found = locate(*known, place).second;
    return found ? std::optional(found->address) : std::nullopt;
}

std::optional<TexelState> CaptureSide::Texel(const SlotSource& source, const Moment& moment, const Place& place) {
    const auto* const known = surfaceOf(source);
    if (known == nullptr || !known->texels.find) return std::nullopt;
    auto [state, found] = locate(*known, place);
    if (!found) return std::nullopt;
    auto bits = ReaderAt(moment.group)(found->address, known->texels.elementBytes);
    if (!bits) return std::nullopt;
    state.values = known->texels.decode(bits->data(), found->texel);
    state.bits = std::move(*bits);
    return state;
}

std::optional<std::vector<std::array<float, 4>>> CaptureSide::Picture(const SlotSource& source, const Moment& moment, std::uint32_t columns, std::uint32_t rows) {
    const auto* const known = surfaceOf(source);
    if (known == nullptr || !known->texels.find) return std::nullopt;
    return ReadGrid(known->texels, columns, rows, ReaderAt(moment.group));
}

}
