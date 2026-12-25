#include "PassRecord.hpp"
#include "JsonText.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace AgcDriver {

namespace {

constexpr std::size_t PageWords = 3;

std::vector<std::uint64_t> readPages(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) throw std::runtime_error("pass record: cannot open " + path.string());
    const auto bytes = static_cast<std::size_t>(file.tellg());
    if (bytes % (PageWords * sizeof(std::uint64_t)) != 0) throw std::runtime_error("pass record: " + path.string() + " is cut short");
    std::vector<std::uint64_t> words(bytes / sizeof(std::uint64_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(bytes));
    if (!file.good()) throw std::runtime_error("pass record: cannot read " + path.string());
    return words;
}

std::uint64_t numberOr(const JsonValue& entry, std::string_view name, std::uint64_t missing) {
    const auto* const found = entry.Find(name);
    return found == nullptr ? missing : found->Number();
}

std::optional<std::uint64_t> numberIn(const JsonValue& entry, std::string_view name) {
    const auto* const found = entry.Find(name);
    return found == nullptr ? std::nullopt : std::optional(found->Number());
}

MemoryRuns runsOf(const JsonValue& list) {
    MemoryRuns runs;
    for (const auto& run : list.Items()) runs.emplace_back(run.Items().at(0).Number(), run.Items().at(1).Number());
    return runs;
}

}

PassRecord::PassRecord(const std::filesystem::path& directory) {
    const auto pageWords = readPages(directory / "pages.bin");
    std::ifstream file(directory / "passes.jsonl");
    if (!file.is_open()) throw std::runtime_error("pass record: cannot open " + (directory / "passes.jsonl").string());
    std::size_t number = 0;
    for (std::string line; std::getline(file, line);) {
        ++number;
        try {
            read(line, pageWords);
        } catch (const std::exception& error) {
            throw std::runtime_error("pass record: " + (directory / "passes.jsonl").string() + " line " + std::to_string(number) + ": " + error.what());
        }
    }
    if (startDigest.empty() || endDigest.empty()) throw std::runtime_error("pass record: " + directory.string() + " has no start or no end line; its replay did not finish");
}

void PassRecord::read(std::string_view line, std::span<const std::uint64_t> pageWords) {
    const auto entry = JsonValue::Parse(line);
    const auto& kind = entry.At("kind").Text();
    if (kind == "start") {
        if (entry.At("version").Number() != Version) throw std::runtime_error("the record has another format version");
        startDigest = entry.At("digest").Text();
        passSize = entry.At("size").Text();
        frameLimit = numberIn(entry, "pass_frames");
        if (const auto* const from = entry.Find("reference")) steppedFrom = from->Text();
        return;
    }
    if (kind == "end") {
        endDigest = entry.At("digest").Text();
        return;
    }
    RecordedPass pass;
    pass.index = passes.size();
    pass.id = entry.At("pass").Text();
    pass.kind = kind;
    pass.frame = entry.At("frame").Number();
    pass.work = numberOr(entry, "work", 0);
    pass.skipped = numberOr(entry, "skipped", 0);
    pass.empty = numberOr(entry, "empty", 0);
    pass.indirect = entry.Find("arguments") != nullptr;
    if (const auto* const programs = entry.Find("programs")) {
        for (const auto& program : programs->Items()) {
            const auto* const hash = program.Find("hash");
            pass.programs.push_back(program.At("stage").Text() + ":" + (hash == nullptr ? "unregistered" : hash->Text()));
        }
    }
    if (const auto* const targets = entry.Find("targets")) {
        for (const auto& target : targets->Items()) pass.targets.emplace_back(static_cast<std::uint32_t>(target.Items().at(0).Number()), static_cast<std::uint32_t>(target.Items().at(1).Number()));
    }
    if (const auto* const stores = entry.Find("stores")) pass.stores = runsOf(*stores);
    if (const auto* const owned = entry.Find("gpu_only")) pass.gpuOnly = std::make_shared<const MemoryRuns>(runsOf(*owned));
    else if (!passes.empty()) pass.gpuOnly = passes.back().gpuOnly;
    if (const auto* const groups = entry.Find("groups")) {
        auto& counts = pass.groups.emplace();
        for (std::size_t axis = 0; axis < counts.size(); ++axis) counts[axis] = static_cast<std::uint32_t>(groups->Items().at(axis).Number());
    }
    pass.contentBefore = numberIn(entry, "content_before");
    pass.contentAfter = numberIn(entry, "content_after");
    pass.contentDiffering = numberIn(entry, "content_differing");
    if (const auto* const runs = entry.Find("out_of_step")) pass.outOfStep = runsOf(*runs);
    const auto first = entry.At("pages_at").Number();
    const auto count = entry.At("pages").Number();
    const auto listed = pageWords.size() / PageWords;
    if (first > listed || count > listed - first) throw std::runtime_error("the entry lists pages past the end of pages.bin");
    pass.pages.reserve(static_cast<std::size_t>(count));
    for (auto index = static_cast<std::size_t>(first); index < first + count; ++index) {
        const auto words = pageWords.subspan(PageWords * index, PageWords);
        pass.pages.push_back({words[0], words[1], words[2]});
        histories[words[0]].push_back({pass.index, words[1], words[2]});
    }
    std::ranges::sort(pass.pages, {}, &RecordedPage::address);
    byId.emplace(pass.id, passes.size());
    passes.push_back(std::move(pass));
}

const RecordedPass* PassRecord::Find(const std::string& id) const {
    const auto found = byId.find(id);
    return found == byId.end() ? nullptr : &passes[found->second];
}

std::optional<std::uint64_t> PassRecord::DigestBefore(const RecordedPass& pass, std::uint64_t page) const {
    const auto found = histories.find(page);
    if (found == histories.end()) return std::nullopt;
    const auto next = std::ranges::lower_bound(found->second, pass.index, {}, &Change::pass);
    return next != found->second.end() ? next->before : found->second.back().after;
}

std::optional<std::uint64_t> PassRecord::DigestAtStart(std::uint64_t page) const {
    const auto found = histories.find(page);
    return found == histories.end() ? std::nullopt : std::optional(found->second.front().before);
}

RecordedMemory::RecordedMemory(const FrameCaptureReader& capture, const std::filesystem::path& record) : captured(capture), content(record / "content"), cache(content) {
    for (const auto& chunk : content.Chunks()) {
        if (chunk.kind != FrameMemoryKind::Delta || chunk.bytes == 0) continue;
        for (auto region = chunk.address / RegionBytes; region <= (chunk.address + chunk.bytes - 1) / RegionBytes; ++region) regions[region].push_back(&chunk);
    }
}

std::vector<std::byte> RecordedMemory::Read(std::uint64_t group, std::uint64_t address, std::size_t bytes) {
    std::vector<std::byte> result(bytes);
    for (std::size_t at = 0; at < bytes;) {
        const auto part = static_cast<std::size_t>(std::min<std::uint64_t>(bytes - at, RegionBytes - (address + at) % RegionBytes));
        fill(group, address + at, std::span(result).subspan(at, part));
        at += part;
    }
    return result;
}

void RecordedMemory::fill(std::uint64_t group, std::uint64_t address, std::span<std::byte> destination) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> missing{{address, address + destination.size()}};
    if (const auto found = regions.find(address / RegionBytes); found != regions.end()) {
        const auto& chunks = found->second;
        for (auto next = std::ranges::upper_bound(chunks, group, {}, &FrameMemoryChunk::group); next != chunks.begin() && !missing.empty();) {
            const auto& chunk = **--next;
            const auto chunkEnd = chunk.address + chunk.bytes;
            if (std::ranges::none_of(missing, [&](const auto& run) { return chunk.address < run.second && run.first < chunkEnd; })) continue;
            const auto& data = cache.Load(chunk);
            std::vector<std::pair<std::uint64_t, std::uint64_t>> left;
            for (const auto& [first, last] : missing) {
                const auto begin = std::max(first, chunk.address);
                const auto end = std::min(last, chunkEnd);
                if (begin >= end) {
                    left.emplace_back(first, last);
                    continue;
                }
                std::memcpy(destination.data() + (begin - address), data.data() + (begin - chunk.address), static_cast<std::size_t>(end - begin));
                if (first < begin) left.emplace_back(first, begin);
                if (end < last) left.emplace_back(end, last);
            }
            missing = std::move(left);
        }
    }
    for (const auto& [first, last] : missing) {
        const auto data = captured.Read(first, last - first);
        if (!data) throw std::runtime_error("pass record: the capture does not hold the memory at " + std::to_string(first));
        std::memcpy(destination.data() + (first - address), data->data(), data->size());
    }
}

void RecordedMemory::Overlay(std::uint64_t group, std::uint64_t address, std::span<std::byte> bytes) {
    const auto last = address + bytes.size();
    for (auto region = address / RegionBytes; region <= (last - 1) / RegionBytes; ++region) {
        const auto found = regions.find(region);
        if (found == regions.end()) continue;
        for (const auto* const chunk : found->second) {
            const auto begin = std::max(address, chunk->address);
            const auto end = std::min(last, chunk->address + chunk->bytes);
            if (chunk->group != group || begin >= end) continue;
            std::memcpy(bytes.data() + (begin - address), cache.Load(*chunk).data() + (begin - chunk->address), static_cast<std::size_t>(end - begin));
        }
    }
}

}
