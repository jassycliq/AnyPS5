#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_MEMORYCENSUS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_MEMORYCENSUS_HPP

#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <unordered_map>
#include <vector>

namespace AgcDriverTools {

inline constexpr std::size_t CensusPageBytes = 4096;
inline constexpr std::size_t CensusLineBytes = 64;

struct CensusRange {
    std::uint64_t address = 0;
    std::uint64_t bytes = 0;
    std::uint64_t storedBytes = 0;
    AgcDriver::FrameRangeKind kind = AgcDriver::FrameRangeKind::Watched;
    std::uint32_t protection = 0;
    std::uint32_t access = 0;
    bool late = false;
};

struct CensusPage {
    std::uint32_t bytes = 0;
    std::uint32_t changedBytes = 0;
    std::uint32_t changedLines = 0;
    std::uint64_t lines = 0;
    bool fresh = false;
};

static_assert(CensusPageBytes / CensusLineBytes == 64);

struct CensusWrites {
    std::uint64_t group = 0;
    std::uint64_t ordinal = 0;
    std::uint64_t frame = 0;
    std::uint64_t accepted = 0;
    std::uint64_t completed = 0;
    std::uint64_t timeNs = 0;
    std::uint64_t waits = 0;
    std::map<std::uint64_t, CensusPage> pages;
};

struct CensusSubmit {
    std::uint64_t ordinal = 0;
    std::uint64_t frame = 0;
    std::uint64_t address = 0;
    std::uint64_t dwords = 0;
    std::uint64_t accepted = 0;
    std::uint64_t completed = 0;
    std::uint64_t timeNs = 0;
    std::uint32_t queue = 0;
    bool flip = false;
};

struct MemoryCensus {
    std::vector<CensusRange> ranges;
    std::vector<CensusWrites> writes;
    std::vector<CensusSubmit> submits;
    std::vector<std::uint64_t> frameTimes;
    std::uint64_t frames = 0;
    std::uint64_t unfinishedSubmits = 0;
};

class CapturedPages {
public:
    using Content = std::array<std::byte, CensusPageBytes>;

    explicit CapturedPages(const AgcDriver::FrameCaptureReader& reader);

    CensusPage Store(std::uint64_t address, std::span<const std::byte> bytes, bool late, Content* before = nullptr);
    std::optional<std::uint32_t> Word(std::uint64_t address);
    const Content& Page(std::uint64_t address) const { return pages.at(address); }

private:
    Content& page(std::uint64_t address, bool& known);
    const std::vector<std::byte>& load(const AgcDriver::FrameMemoryChunk& chunk);

    const AgcDriver::FrameCaptureReader& reader;
    std::vector<const AgcDriver::FrameMemoryChunk*> snapshots;
    std::unordered_map<std::uint64_t, Content> pages;
    const AgcDriver::FrameMemoryChunk* cached = nullptr;
    std::vector<std::byte> data;
};

using CensusObserver = std::function<void(std::uint64_t frame, std::uint64_t page, std::uint64_t lines, const CapturedPages::Content& before, const CapturedPages::Content& after)>;

MemoryCensus TakeMemoryCensus(const AgcDriver::FrameCaptureReader& reader, const CensusObserver& changed = {});

}

#endif
