#pragma once

// Helpers for the [import-heat] profile lines (APS5_PROFILE_DRAW): which host imports are used directly and which
// only through address spaces, the working set of copies a refused import causes, and the import budget's headroom.
// Kept free of driver state so the arithmetic can be tested on its own.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace ImportHeat {

// Granularity of the per-import record of which parts were used directly.
constexpr std::uint64_t ChunkBytes = 2ull << 20u;

// The profile windows are 10 s; six of them make the 60 s horizon.
constexpr std::size_t Windows = 6;

// Bytes covered by the union of half-open [begin, end) spans, which may overlap and come in any order.
inline std::uint64_t UnionBytes(std::vector<std::pair<std::uint64_t, std::uint64_t>> spans) {
    std::sort(spans.begin(), spans.end());
    std::uint64_t total = 0;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    bool open = false;
    for (const auto& [from, to] : spans) {
        if (to <= from) continue;
        if (open && from <= end) {
            end = std::max(end, to);
            continue;
        }
        if (open) total += end - begin;
        begin = from;
        end = to;
        open = true;
    }
    if (open) total += end - begin;
    return total;
}

// Copy counts of one span over the last six windows. Window indices start at 1 and only grow; a count for a
// window more than five behind the newest is dropped.
struct WindowCounts {
    std::array<std::uint32_t, Windows> counts{};
    std::uint64_t newest = 0;

    void Add(std::uint64_t window, std::uint32_t count = 1) {
        if (window == 0 || count == 0) return;
        if (newest == 0 || window >= newest + Windows) {
            counts = {};
            newest = window;
        } else if (window > newest) {
            for (auto clear = newest + 1; clear <= window; ++clear) counts[clear % Windows] = 0;
            newest = window;
        } else if (newest - window >= Windows) {
            return;
        }
        counts[window % Windows] += count;
    }

    // Counts in the `span` windows ending at `now` (now - span, now].
    std::uint64_t Sum(std::uint64_t now, std::uint64_t span) const {
        if (newest == 0 || span == 0) return 0;
        std::uint64_t total = 0;
        const auto oldestKept = newest >= Windows ? newest - Windows + 1 : 1;
        const auto from = std::max(oldestKept, now >= span ? now - span + 1 : 1);
        for (auto window = from; window <= std::min(now, newest); ++window) total += counts[window % Windows];
        return total;
    }

    bool Seen(std::uint64_t now, std::uint64_t span) const { return Sum(now, span) != 0; }
};

struct Sizes {
    std::uint64_t count = 0;
    std::uint64_t total = 0;
    std::uint64_t largest = 0;
    std::uint64_t median = 0;
};

// Count, sum, largest and median (the upper middle element) of a set of sizes.
inline Sizes SizesOf(std::vector<std::uint64_t> sizes) {
    Sizes out;
    out.count = sizes.size();
    if (sizes.empty()) return out;
    for (const auto size : sizes) {
        out.total += size;
        out.largest = std::max(out.largest, size);
    }
    const auto middle = sizes.begin() + static_cast<std::ptrdiff_t>(sizes.size() / 2);
    std::nth_element(sizes.begin(), middle, sizes.end());
    out.median = *middle;
    return out;
}

// Marks the chunks of an import (based at `base`, `bytes` long) that [begin, end) touches with `stamp`.
inline void StampChunks(std::vector<std::uint64_t>& chunks, std::uint64_t base, std::uint64_t bytes, std::uint64_t begin, std::uint64_t end, std::uint64_t stamp) {
    if (bytes == 0) return;
    const auto count = static_cast<std::size_t>((bytes + ChunkBytes - 1) / ChunkBytes);
    if (chunks.size() != count) chunks.assign(count, 0);
    begin = std::max(begin, base);
    end = std::min(end, base + bytes);
    if (end <= begin) return;
    const auto first = static_cast<std::size_t>((begin - base) / ChunkBytes);
    const auto last = static_cast<std::size_t>((end - 1 - base) / ChunkBytes);
    for (auto chunk = first; chunk <= last; ++chunk) chunks[chunk] = std::max(chunks[chunk], stamp);
}

// Bytes of an import whose chunks were not stamped after `floor` (the last chunk may be short).
inline std::uint64_t ColdChunkBytes(const std::vector<std::uint64_t>& chunks, std::uint64_t bytes, std::uint64_t floor) {
    if (chunks.empty()) return bytes;
    std::uint64_t cold = 0;
    for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
        if (chunks[chunk] > floor) continue;
        const auto from = static_cast<std::uint64_t>(chunk) * ChunkBytes;
        cold += std::min(ChunkBytes, bytes - std::min(bytes, from));
    }
    return cold;
}

// Granularity of the refused working set: a region a build needed is widened to whole 64 KiB pages, so a ring buffer
// or a per-draw slice that slides inside one refused import lands on a bounded set of pages.
constexpr std::uint64_t PageBytes = 64ull << 10u;

inline std::pair<std::uint64_t, std::uint64_t> PageSpan(std::uint64_t begin, std::uint64_t end) {
    const auto first = begin / PageBytes * PageBytes;
    const auto last = end <= begin ? first + PageBytes : (end + PageBytes - 1) / PageBytes * PageBytes;
    return {first, last};
}

// The needs of one refused run (the import the driver refused, at `base`, `bytes` long) over the last six windows:
// every need counts once for the run and once for each page it covers. Memory is 32 bytes per 64 KiB of the run.
struct RunHeat {
    std::uint64_t bytes = 0;
    WindowCounts needs;
    std::vector<WindowCounts> pages;

    void Add(std::uint64_t base, std::uint64_t runBytes, std::uint64_t begin, std::uint64_t end, std::uint64_t window, std::uint32_t count) {
        if (runBytes == 0 || count == 0) return;
        const auto pageCount = static_cast<std::size_t>((runBytes + PageBytes - 1) / PageBytes);
        if (bytes != runBytes || pages.size() != pageCount) {
            bytes = runBytes;
            needs = {};
            pages.assign(pageCount, WindowCounts{});
        }
        needs.Add(window, count);
        begin = std::max(begin, base);
        end = std::min(end, base + runBytes);
        if (end <= begin) return;
        const auto first = static_cast<std::size_t>((begin - base) / PageBytes);
        const auto last = static_cast<std::size_t>((end - 1 - base) / PageBytes);
        for (auto page = first; page <= last; ++page) pages[page].Add(window, count);
    }
};

struct RunHeatTotals {
    std::uint64_t bytes10 = 0;
    std::uint64_t bytes60 = 0;
    std::uint64_t hotPageBytes = 0;
    std::uint64_t oncePageBytes = 0;
    Sizes runs60;
    Sizes hotRuns;
};

// Sums the runs at `window`: unique bytes of pages needed in the last 10 s and 60 s, pages needed `gate` times or
// more in 60 s and pages needed once, every run needed in 60 s and the runs needed `gate` times or more in 60 s
// (by run, so needs at sliding offsets add up). Bytes are unions, so overlapping runs count once. Drops runs with
// no need in 60 s.
inline RunHeatTotals SumRuns(std::map<std::uint64_t, RunHeat>& runs, std::uint64_t window, std::uint64_t gate) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pages10;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pages60;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> hotPages;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> oncePages;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> runSpans;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> hotRunSpans;
    std::vector<std::uint64_t> runSizes;
    std::vector<std::uint64_t> hotRunSizes;
    for (auto it = runs.begin(); it != runs.end();) {
        const auto base = it->first;
        const auto& run = it->second;
        const auto needed = run.needs.Sum(window, Windows);
        if (needed == 0) {
            it = runs.erase(it);
            continue;
        }
        runSpans.emplace_back(base, base + run.bytes);
        runSizes.push_back(run.bytes);
        if (needed >= gate) {
            hotRunSpans.emplace_back(base, base + run.bytes);
            hotRunSizes.push_back(run.bytes);
        }
        for (std::size_t page = 0; page < run.pages.size(); ++page) {
            const auto in60 = run.pages[page].Sum(window, Windows);
            if (in60 == 0) continue;
            const auto from = base + static_cast<std::uint64_t>(page) * PageBytes;
            const std::pair span{from, std::min(from + PageBytes, base + run.bytes)};
            pages60.push_back(span);
            if (run.pages[page].Seen(window, 1)) pages10.push_back(span);
            if (in60 >= gate) hotPages.push_back(span);
            else if (in60 == 1) oncePages.push_back(span);
        }
        ++it;
    }
    RunHeatTotals out;
    out.bytes10 = UnionBytes(std::move(pages10));
    out.bytes60 = UnionBytes(std::move(pages60));
    out.hotPageBytes = UnionBytes(std::move(hotPages));
    out.oncePageBytes = UnionBytes(std::move(oncePages));
    out.runs60 = SizesOf(std::move(runSizes));
    out.runs60.total = UnionBytes(std::move(runSpans));
    out.hotRuns = SizesOf(std::move(hotRunSizes));
    out.hotRuns.total = UnionBytes(std::move(hotRunSpans));
    return out;
}

// Hot reserve: the top `reserve` bytes of the host import budget take only refused runs builds keep needing. Normal
// imports stop at budget - reserve; a promoted run may fill up to the whole budget. A single watermark, so whenever
// pinned falls below the normal line the top reopens for the next promoted runs. Never more than a quarter of it.
inline std::uint64_t HotReserve(std::uint64_t budget, std::uint64_t reserve) {
    return std::min(reserve, budget / 4);
}

// Needs of one remembered refusal: at most one per `gap` ns, so the sub-ranges one build binds inside the same run
// count once. A need more than `span` ns after the first starts the count again. Need returns true on the `gate`th
// need inside `span` and restarts the count, so a run whose promotion failed needs `gate` more before the next try.
struct HotNeeds {
    std::uint64_t count = 0;
    std::uint64_t first = 0;
    std::uint64_t last = 0;

    bool Need(std::uint64_t now, std::uint64_t gap, std::uint64_t span, std::uint64_t gate) {
        if (count != 0 && now - last < gap) return false;
        if (count == 0 || now - first > span) {
            count = 0;
            first = now;
        }
        last = now;
        if (++count < gate) return false;
        count = 0;
        return true;
    }
};

}
