#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSRECORD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSRECORD_HPP

#include "CapturedMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace AgcDriver {

using MemoryRuns = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

struct RecordedPage {
    std::uint64_t address = 0;
    std::uint64_t before = 0;
    std::uint64_t after = 0;
};

struct RecordedPass {
    std::size_t index = 0;
    std::string id;
    std::string kind;
    std::uint64_t frame = 0;
    std::uint64_t work = 0;
    std::uint64_t skipped = 0;
    std::uint64_t empty = 0;
    bool indirect = false;
    std::vector<std::string> programs;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> targets;
    MemoryRuns stores;
    std::shared_ptr<const MemoryRuns> gpuOnly;
    std::optional<std::array<std::uint32_t, 3>> groups;
    std::optional<std::uint64_t> contentBefore;
    std::optional<std::uint64_t> contentAfter;
    std::optional<std::uint64_t> contentDiffering;
    MemoryRuns outOfStep;
    std::vector<RecordedPage> pages;
};

class PassRecord {
public:
    static constexpr std::uint64_t Version = 1;

    explicit PassRecord(const std::filesystem::path& directory);

    const std::vector<RecordedPass>& Passes() const { return passes; }
    const RecordedPass* Find(const std::string& id) const;
    std::optional<std::uint64_t> DigestBefore(const RecordedPass& pass, std::uint64_t page) const;
    std::optional<std::uint64_t> DigestAtStart(std::uint64_t page) const;
    const std::string& StartDigest() const { return startDigest; }
    const std::string& EndDigest() const { return endDigest; }
    const std::string& PassSize() const { return passSize; }
    std::optional<std::uint64_t> FrameLimit() const { return frameLimit; }
    const std::string& SteppedFrom() const { return steppedFrom; }

private:
    struct Change {
        std::size_t pass;
        std::uint64_t before;
        std::uint64_t after;
    };

    void read(std::string_view line, std::span<const std::uint64_t> pageWords);

    std::vector<RecordedPass> passes;
    std::unordered_map<std::string, std::size_t> byId;
    std::unordered_map<std::uint64_t, std::vector<Change>> histories;
    std::string startDigest;
    std::string endDigest;
    std::string passSize;
    std::optional<std::uint64_t> frameLimit;
    std::string steppedFrom;
};

class RecordedMemory {
public:
    RecordedMemory(const FrameCaptureReader& capture, const std::filesystem::path& record);

    void ApplyDepthPlanes() { captured.ApplyDepthPlanes(); }
    std::uint64_t Held(std::uint64_t address, std::uint64_t bytes) const { return captured.Held(address, bytes); }
    std::vector<std::byte> Read(std::uint64_t group, std::uint64_t address, std::size_t bytes);
    void Overlay(std::uint64_t group, std::uint64_t address, std::span<std::byte> bytes);

private:
    static constexpr std::uint64_t RegionBytes = 16u * 1024u * 1024u;

    void fill(std::uint64_t group, std::uint64_t address, std::span<std::byte> destination);

    CapturedMemory captured;
    FrameCaptureReader content;
    ChunkCache cache;
    std::unordered_map<std::uint64_t, std::vector<const FrameMemoryChunk*>> regions;
};

}

#endif
