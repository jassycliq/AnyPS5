#include "MemoryCensus.hpp"
#include "CapturedMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/VideoOutput.hpp"
#include <algorithm>
#include <cstring>
#include <deque>
#include <iterator>

namespace AgcDriverTools {

using AgcDriver::FrameCall;
using AgcDriver::FrameCallKind;
using AgcDriver::FrameCaptureReader;
using AgcDriver::FrameMemoryChunk;
using AgcDriver::FrameMemoryKind;

namespace {

constexpr std::uint64_t MaximumPackets = 1u << 24u;
constexpr std::uint32_t EopReleaseWords = 8;
constexpr std::uint32_t EopReleaseOpcode = 0x49;
constexpr std::uint32_t IndirectBufferWords = 4;
constexpr std::uint32_t ConditionalIndirectBufferWords = 14;
constexpr std::uint32_t IndirectBufferOpcode = 0x3f;
constexpr std::uint32_t IndirectBufferChain = 1u << 20u;
constexpr std::uint32_t RewindOpcode = 0x59;

class CommandWalk {
public:
    CommandWalk(std::size_t submit, const FrameCall& call) : submit(submit), buffers{{call.address, call.size}} {}

    std::uint64_t PassFlips(const std::set<std::uint32_t>& tokens, CapturedPages& memory);
    bool Finished() const { return buffers.empty(); }
    std::size_t Submit() const { return submit; }

private:
    struct Buffer {
        std::uint64_t address;
        std::uint64_t words;
    };

    std::size_t submit;
    std::vector<Buffer> buffers;
    std::uint64_t packets = 0;
};

std::uint64_t CommandWalk::PassFlips(const std::set<std::uint32_t>& tokens, CapturedPages& memory) {
    std::uint64_t flips = 0;
    while (!buffers.empty()) {
        const auto [address, left] = buffers.back();
        if (left == 0) {
            buffers.pop_back();
            continue;
        }
        const auto word = [&](std::uint64_t index) { return memory.Word(address + index * sizeof(std::uint32_t)); };
        const auto header = word(0);
        const auto count = header ? AgcDriver::Pm4::PacketWords(*header) : 0;
        const bool filler = header && AgcDriver::Pm4::FillerPacket(*header);
        if (!header || count > left || (!filler && (*header >> 30u) != 3u) || ++packets > MaximumPackets) {
            buffers.clear();
            break;
        }
        const auto opcode = filler ? 0u : (*header >> 8u) & 0xffu;
        if (opcode == RewindOpcode && (word(1).value_or(0) & AgcDriver::Pm4::RewindValid) == 0) break;
        if (*header == AgcDriver::FlipPacketHeader) ++flips;
        if (opcode == EopReleaseOpcode && count == EopReleaseWords) flips += tokens.contains(word(7).value_or(0)) ? 1 : 0;
        buffers.back() = {address + count * sizeof(std::uint32_t), left - count};
        if (opcode != IndirectBufferOpcode || (count != IndirectBufferWords && count != ConditionalIndirectBufferWords)) continue;
        const std::uint64_t target = count == IndirectBufferWords ? 1 : 8;
        const auto low = word(target).value_or(0) & ~3u;
        const auto high = word(target + 1).value_or(0) & 0xffffu;
        const auto size = word(target + 2).value_or(0);
        if (count == IndirectBufferWords && (size & IndirectBufferChain) != 0) buffers.pop_back();
        buffers.push_back({(static_cast<std::uint64_t>(high) << 32u) | low, size & (IndirectBufferChain - 1)});
    }
    return flips;
}

std::vector<CensusRange> censusRanges(const FrameCaptureReader& reader, std::uint64_t depthPlanes) {
    std::vector<CensusRange> ranges;
    bool deltas = false;
    for (const auto& chunk : reader.Chunks()) {
        deltas = deltas || (chunk.kind == FrameMemoryKind::Delta && chunk.group != depthPlanes);
        if (chunk.kind == FrameMemoryKind::Range) ranges.push_back({chunk.address, chunk.bytes, 0, chunk.rangeKind, chunk.protection, chunk.access, deltas});
    }
    std::ranges::sort(ranges, {}, &CensusRange::address);
    for (const auto& chunk : reader.Chunks()) {
        if (chunk.kind != FrameMemoryKind::Snapshot) continue;
        const auto end = chunk.address + chunk.bytes;
        auto range = std::ranges::upper_bound(ranges, chunk.address, {}, &CensusRange::address);
        if (range != ranges.begin()) --range;
        for (; range != ranges.end() && range->address < end; ++range) {
            const auto first = std::max(chunk.address, range->address);
            const auto last = std::min(end, range->address + range->bytes);
            if (first < last) range->storedBytes += last - first;
        }
    }
    return ranges;
}

}

CapturedPages::CapturedPages(const FrameCaptureReader& reader) : reader(reader) {
    for (const auto& chunk : reader.Chunks()) {
        if (chunk.kind == FrameMemoryKind::Snapshot) snapshots.push_back(&chunk);
    }
    std::ranges::sort(snapshots, {}, &FrameMemoryChunk::address);
}

const std::vector<std::byte>& CapturedPages::load(const FrameMemoryChunk& chunk) {
    if (cached != &chunk) {
        data = reader.Read(chunk);
        cached = &chunk;
    }
    return data;
}

CapturedPages::Content& CapturedPages::page(std::uint64_t address, bool& known) {
    const auto [found, inserted] = pages.try_emplace(address);
    known = !inserted;
    if (!inserted) return found->second;
    found->second.fill(std::byte{0});
    const auto end = address + CensusPageBytes;
    auto snapshot = std::ranges::upper_bound(snapshots, address, {}, &FrameMemoryChunk::address);
    if (snapshot != snapshots.begin()) --snapshot;
    for (; snapshot != snapshots.end() && (*snapshot)->address < end; ++snapshot) {
        const auto& chunk = **snapshot;
        const auto first = std::max(address, chunk.address);
        const auto last = std::min(end, chunk.address + chunk.bytes);
        if (first >= last) continue;
        std::memcpy(found->second.data() + (first - address), load(chunk).data() + (first - chunk.address), static_cast<std::size_t>(last - first));
        known = true;
    }
    return found->second;
}

CensusPage CapturedPages::Store(std::uint64_t address, std::span<const std::byte> bytes, bool late, Content* before) {
    bool known = false;
    const auto offset = static_cast<std::size_t>(address % CensusPageBytes);
    auto& content = page(address - offset, known);
    if (before != nullptr) *before = content;
    CensusPage result;
    result.bytes = static_cast<std::uint32_t>(bytes.size());
    result.fresh = late && !known;
    for (std::size_t at = 0; at < bytes.size();) {
        const auto line = std::min(CensusLineBytes - (offset + at) % CensusLineBytes, bytes.size() - at);
        const auto* const held = content.data() + offset + at;
        const auto* const stored = bytes.data() + at;
        if (std::memcmp(held, stored, line) != 0) {
            std::uint32_t changed = 0;
            for (std::size_t index = 0; index < line; ++index) changed += held[index] != stored[index] ? 1u : 0u;
            result.changedBytes += changed;
            ++result.changedLines;
            result.lines |= std::uint64_t{1} << ((offset + at) / CensusLineBytes);
        }
        at += line;
    }
    std::memcpy(content.data() + offset, bytes.data(), bytes.size());
    return result;
}

std::optional<std::uint32_t> CapturedPages::Word(std::uint64_t address) {
    const auto offset = static_cast<std::size_t>(address % CensusPageBytes);
    if (offset > CensusPageBytes - sizeof(std::uint32_t)) return std::nullopt;
    if (const auto found = pages.find(address - offset); found != pages.end()) {
        std::uint32_t value = 0;
        std::memcpy(&value, found->second.data() + offset, sizeof(value));
        return value;
    }
    auto snapshot = std::ranges::upper_bound(snapshots, address, {}, &FrameMemoryChunk::address);
    if (snapshot == snapshots.begin()) return std::nullopt;
    const auto& chunk = **std::prev(snapshot);
    if (address - chunk.address > chunk.bytes || chunk.bytes - (address - chunk.address) < sizeof(std::uint32_t)) return std::nullopt;
    std::uint32_t value = 0;
    std::memcpy(&value, load(chunk).data() + (address - chunk.address), sizeof(value));
    return value;
}

MemoryCensus TakeMemoryCensus(const FrameCaptureReader& reader, const CensusObserver& changed) {
    MemoryCensus census;
    const auto depthPlanes = AgcDriver::DepthPlaneGroup(reader);
    census.ranges = censusRanges(reader, depthPlanes);
    CapturedPages memory(reader);
    std::map<std::uint64_t, std::vector<const FrameMemoryChunk*>> groups;
    for (const auto& chunk : reader.Chunks()) {
        if (chunk.kind == FrameMemoryKind::Delta) groups[chunk.group].push_back(&chunk);
    }
    const auto late = [&](std::uint64_t address) {
        const auto next = std::ranges::upper_bound(census.ranges, address, {}, &CensusRange::address);
        if (next == census.ranges.begin()) return false;
        const auto& range = *std::prev(next);
        return range.late && address - range.address < range.bytes;
    };
    const auto eachPage = [&](std::uint64_t group, const auto& visit) {
        const auto found = groups.find(group);
        if (found == groups.end()) return;
        for (const auto* chunk : found->second) {
            const auto bytes = reader.Read(*chunk);
            for (std::size_t at = 0; at < bytes.size();) {
                const auto address = chunk->address + at;
                const auto count = std::min(CensusPageBytes - static_cast<std::size_t>(address % CensusPageBytes), bytes.size() - at);
                visit(address, std::span(bytes).subspan(at, count));
                at += count;
            }
        }
    };
    if (depthPlanes != 0) eachPage(depthPlanes, [&](std::uint64_t address, std::span<const std::byte> bytes) { memory.Store(address, bytes, false); });
    std::set<std::uint32_t> tokens;
    std::deque<CommandWalk> walks;
    const auto endFrames = [&](std::uint64_t count, std::uint64_t timeNs) {
        census.frames += count;
        census.frameTimes.insert(census.frameTimes.end(), count, timeNs);
    };
    const auto passFlips = [&](std::uint64_t timeNs) {
        while (!walks.empty()) {
            auto& walk = walks.front();
            const auto flips = walk.PassFlips(tokens, memory);
            if (flips != 0) census.submits[walk.Submit()].flip = true;
            endFrames(flips, timeNs);
            if (!walk.Finished()) return;
            walks.pop_front();
        }
    };
    CapturedPages::Content before;
    bool window = false;
    for (const auto& call : reader.Calls()) {
        if (call.kind == FrameCallKind::ReserveEopFlip) tokens.insert(static_cast<std::uint32_t>(call.values.at(4)));
        if (call.kind == FrameCallKind::FrameStart) {
            window = true;
            census.frameTimes.assign(1, call.timeNs);
        }
        if (!window) continue;
        if (call.kind == FrameCallKind::Memory) {
            if (depthPlanes != 0 && call.values.at(0) == depthPlanes) continue;
            CensusWrites writes{call.values.at(0), call.ordinal, census.frames, call.accepted, call.completed, call.timeNs, call.values.size() < 2 ? 0 : call.values[1], {}};
            eachPage(writes.group, [&](std::uint64_t address, std::span<const std::byte> bytes) {
                const auto stored = memory.Store(address, bytes, late(address), changed ? &before : nullptr);
                const auto first = address - address % CensusPageBytes;
                auto& page = writes.pages[first];
                page.bytes += stored.bytes;
                page.changedBytes += stored.changedBytes;
                page.changedLines += stored.changedLines;
                page.lines |= stored.lines;
                page.fresh = page.fresh || stored.fresh;
                if (changed && stored.lines != 0) changed(writes.frame, first, stored.lines, before, memory.Page(first));
            });
            census.writes.push_back(std::move(writes));
            passFlips(call.timeNs);
            continue;
        }
        if (call.kind != FrameCallKind::Submit && call.kind != FrameCallKind::Flip) continue;
        const bool flip = call.kind == FrameCallKind::Flip;
        census.submits.push_back({call.ordinal, census.frames, call.address, call.size, call.accepted, call.completed, call.timeNs, call.queue, flip});
        if (flip) endFrames(1, call.timeNs);
        if (flip || call.queue != 0) continue;
        walks.emplace_back(census.submits.size() - 1, call);
        passFlips(call.timeNs);
    }
    census.unfinishedSubmits = walks.size();
    return census;
}

}
