#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_CAPTUREDMEMORY_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_CAPTUREDMEMORY_HPP

#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace AgcDriver {

inline std::uint64_t ContentHash(const std::byte* bytes, std::size_t size) {
    std::uint64_t hash = 0xcbf29ce484222325ull;
    for (std::size_t index = 0; index < size; ++index) {
        hash ^= std::to_integer<std::uint64_t>(bytes[index]);
        hash *= 0x100000001b3ull;
    }
    return hash;
}

class CapturedMemory {
public:
    explicit CapturedMemory(const FrameCaptureReader& reader) : reader(reader) {
        for (const auto& chunk : reader.Chunks()) {
            if (chunk.kind == FrameMemoryKind::Snapshot) snapshots.push_back(&chunk);
            else if (chunk.kind == FrameMemoryKind::Range) ranges.push_back(&chunk);
        }
        const auto byAddress = [](const FrameMemoryChunk* a, const FrameMemoryChunk* b) { return a->address < b->address; };
        std::sort(snapshots.begin(), snapshots.end(), byAddress);
        std::sort(ranges.begin(), ranges.end(), byAddress);
    }

    std::optional<std::vector<std::byte>> Read(std::uint64_t address, std::uint64_t bytes) {
        if (bytes > std::numeric_limits<std::size_t>::max() || bytes > std::numeric_limits<std::uint64_t>::max() - address) return std::nullopt;
        std::vector<std::byte> result(static_cast<std::size_t>(bytes));
        for (auto at = address; at < address + bytes;) {
            const auto* range = covering(ranges, at);
            if (range == nullptr) return std::nullopt;
            const auto* snapshot = covering(snapshots, at);
            auto end = std::min(address + bytes, range->address + range->bytes);
            if (snapshot != nullptr) {
                end = std::min(end, snapshot->address + snapshot->bytes);
                const auto& data = load(*snapshot);
                std::memcpy(result.data() + (at - address), data.data() + (at - snapshot->address), static_cast<std::size_t>(end - at));
            } else {
                const auto next = std::upper_bound(snapshots.begin(), snapshots.end(), at, [](std::uint64_t value, const FrameMemoryChunk* chunk) { return value < chunk->address; });
                if (next != snapshots.end()) end = std::min(end, (*next)->address);
            }
            at = end;
        }
        for (const auto* delta : deltas) {
            const auto begin = std::max(address, delta->address);
            const auto end = std::min(address + bytes, delta->address + delta->bytes);
            if (begin >= end) continue;
            const auto data = reader.Read(*delta);
            std::memcpy(result.data() + (begin - address), data.data() + (begin - delta->address), static_cast<std::size_t>(end - begin));
        }
        return result;
    }

    std::uint64_t Held(std::uint64_t address, std::uint64_t bytes) const {
        auto at = address;
        while (at - address < bytes) {
            const auto* range = covering(ranges, at);
            if (range == nullptr) break;
            at = range->address + range->bytes;
        }
        return std::min(at - address, bytes);
    }

    void Apply(std::span<const FrameMemoryChunk* const> chunks) {
        deltas.insert(deltas.end(), chunks.begin(), chunks.end());
    }

private:
    static const FrameMemoryChunk* covering(const std::vector<const FrameMemoryChunk*>& chunks, std::uint64_t address) {
        const auto next = std::upper_bound(chunks.begin(), chunks.end(), address, [](std::uint64_t value, const FrameMemoryChunk* chunk) { return value < chunk->address; });
        if (next == chunks.begin()) return nullptr;
        const auto* chunk = *std::prev(next);
        return address < chunk->address + chunk->bytes ? chunk : nullptr;
    }

    const std::vector<std::byte>& load(const FrameMemoryChunk& chunk) {
        if (cached != &chunk) {
            data = reader.Read(chunk);
            cached = &chunk;
        }
        return data;
    }

    const FrameCaptureReader& reader;
    std::vector<const FrameMemoryChunk*> snapshots;
    std::vector<const FrameMemoryChunk*> ranges;
    std::vector<const FrameMemoryChunk*> deltas;
    const FrameMemoryChunk* cached = nullptr;
    std::vector<std::byte> data;
};

}

#endif
