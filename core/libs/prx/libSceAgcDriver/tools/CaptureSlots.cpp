#include "CaptureSlots.hpp"
#include <algorithm>
#include <tuple>
#include <utility>

namespace AgcDriver {

namespace {

constexpr double SizeRatio = 8.0;

double areaOf(const SlotState& state) {
    return static_cast<double>(state.size[0]) * state.size[1] * state.size[2];
}

bool farApart(double first, double second) {
    return std::max(first, second) >= SizeRatio * std::min(first, second);
}

MemoryPiece extentOf(const BoundBuffer& buffer) {
    const auto& words = buffer.words;
    const auto address = words[0] | (static_cast<std::uint64_t>(words[1] & 0xffffu) << 32u);
    const auto stride = (words[1] >> 16u) & 0x3fffu;
    std::uint64_t bytes = static_cast<std::uint64_t>(words[2]) * std::max(stride, 1u);
    if (buffer.access.written || buffer.access.atomic) return {address, bytes};
    const bool open = address != 0 && stride == 0 && (words[3] >> 30u) == 0 && ((words[3] >> 28u) & 3u) == 2u && (words[1] >> 31u) == 0;
    if (open) bytes = std::max<std::uint64_t>(bytes, buffer.readExtent);
    if (buffer.readBound != 0) bytes = std::min<std::uint64_t>(bytes, (buffer.readBound + 3ull) / 4u * 4u);
    return {address, bytes};
}

MemoryPiece extentOf(const IndexRange& index) {
    return {index.address, static_cast<std::uint64_t>(index.count) * index.size};
}

MemoryPiece extentOf(const IndirectRecords& records) {
    const auto count = records.countAddress ? 1u : std::max(records.count, 1u);
    return {records.address, static_cast<std::uint64_t>(count - 1u) * records.stride + records.recordBytes};
}

std::string keyOf(const SlotSource& source) {
    std::string key;
    if (const auto* const words = std::get_if<ImageWords>(&source)) {
        for (const auto word : *words) key += std::to_string(word) + ",";
    } else if (const auto* const piece = std::get_if<MemoryPiece>(&source)) {
        key = std::to_string(piece->address) + "+" + std::to_string(piece->bytes);
    } else if (const auto* const target = std::get_if<TargetSurface>(&source)) {
        key = target->name + std::to_string(target->address);
    }
    return key;
}

}

std::vector<Finding> CompareStates(const Slot& slot, const SlotState& first, const SlotState& second) {
    if (first.null != second.null) return {{"null", second.null, 1.0}};
    const bool surfaces = first.surface != nullptr && second.surface != nullptr;
    if (!surfaces && (first.words == nullptr || second.words == nullptr)) return {};
    auto findings = surfaces ? CompareSummaries(*first.surface, *second.surface) : CompareSummaries(*first.words, *second.words);
    if (!slot.sameThing) {
        std::erase_if(findings, [](const Finding& finding) { return finding.name == "dark" || finding.name == "flat"; });
        return findings;
    }
    const auto firstSize = surfaces ? areaOf(first) : static_cast<double>(first.bytes);
    const auto secondSize = surfaces ? areaOf(second) : static_cast<double>(second.bytes);
    if (first.format != second.format) findings.push_back({"format", true, 1.0});
    if (farApart(firstSize, secondSize)) findings.push_back({"size", secondSize < firstSize, 1.0});
    return findings;
}

void SlotCollector::add(std::string name, SlotSource first, SlotSource second, bool sameThing) {
    if (known.insert(keyOf(first) + "|" + keyOf(second)).second) slots.push_back({std::move(name), {std::move(first), std::move(second)}, sameThing});
}

void SlotCollector::Targets(const std::vector<TargetSurface>& first, const std::vector<TargetSurface>& second) {
    for (const auto& surface : first) {
        const auto other = std::ranges::find(second, surface.name, &TargetSurface::name);
        if (other != second.end()) add(surface.name, surface, *other);
    }
}

void SlotCollector::Work(const RecordedWork& first, const RecordedWork& second) {
    for (std::size_t set = 0; set < std::min(first.sets.size(), second.sets.size()); ++set) addSets(*first.sets[set], *second.sets[set]);
    if (outputs) return;
    if (first.index && second.index) add("indices", extentOf(*first.index), extentOf(*second.index));
    if (first.indirect && second.indirect) add("arguments", extentOf(*first.indirect), extentOf(*second.indirect));
}

void SlotCollector::addSets(const BindingSet& first, const BindingSet& second) {
    const auto wanted = [&](const ElementAccess& access) { return access.atomic || (outputs ? access.written : access.read); };
    for (std::size_t element = 0; element < std::min(first.images.size(), second.images.size()); ++element) {
        if (wanted(first.images[element].access)) add(first.stage + " image " + std::to_string(element), first.images[element].words, second.images[element].words);
    }
    for (std::size_t element = 0; element < std::min(first.buffers.size(), second.buffers.size()); ++element) {
        if (wanted(first.buffers[element].access)) add(first.stage + " buffer " + std::to_string(element), extentOf(first.buffers[element]), extentOf(second.buffers[element]));
    }
    if (outputs) return;
    for (std::size_t element = 0; element < std::min(first.vertices.size(), second.vertices.size()); ++element) {
        const auto& vertices = first.vertices[element];
        add("vertices " + std::to_string(vertices.location), extentOf(BoundBuffer{vertices.words, {true}, 0, 0}), extentOf(BoundBuffer{second.vertices[element].words, {true}, 0, 0}));
    }
    addRegistered(first, second);
}

void SlotCollector::addRegistered(const BindingSet& first, const BindingSet& second) {
    const auto shapeOf = [](const ImageWords& words) { return std::tuple(words[1] >> 20u, words[2], words[3] >> 28u); };
    std::vector<bool> taken(second.registered.size());
    for (std::size_t element = 0; element < first.registered.size(); ++element) {
        for (std::size_t other = 0; other < second.registered.size(); ++other) {
            if (taken[other] || shapeOf(first.registered[element].words) != shapeOf(second.registered[other].words)) continue;
            taken[other] = true;
            add(first.stage + " table image " + std::to_string(element), first.registered[element].words, second.registered[other].words, false);
            break;
        }
    }
}

}
