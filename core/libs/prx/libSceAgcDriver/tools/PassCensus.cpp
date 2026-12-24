#include "CaptureSlots.hpp"
#include "ComparisonReport.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace {

using AgcDriver::CaptureSide;
using AgcDriver::FrameMemoryKind;
using AgcDriver::FrameRangeAccess;
using AgcDriver::MemoryPiece;
using AgcDriver::RecordedPass;
using AgcDriver::RecordedWork;
using AgcDriver::Recording;
using AgcDriver::SlotCollector;

constexpr std::uint64_t PageBytes = 4096;
constexpr std::array<std::uint64_t, 2> UnitSizes{4096, 65536};
constexpr std::array<std::uint64_t, 6> GroupLimits{1, 8, 64, 512, 4096, 32768};
constexpr std::uint64_t LargeBufferBytes = 16u * 1024u * 1024u;

struct Options {
    std::filesystem::path record;
    std::filesystem::path capture;
};

int usage() {
    std::fprintf(stderr, "usage: agc_pass_census <record> --capture <directory>\n"
                         "Counts, for each frame of a pass record made with --pass-content all, the draws and dispatches and the memory they reach.\n");
    return 2;
}

std::optional<Options> parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--capture" && index + 1 < argc) options.capture = argv[++index];
        else if (argument.starts_with("-") || !options.record.empty()) return std::nullopt;
        else options.record = argument;
    }
    if (options.record.empty() || options.capture.empty()) return std::nullopt;
    return options;
}

class Extents {
public:
    void Add(std::uint64_t begin, std::uint64_t end) {
        if (begin >= end) return;
        if (!spans.empty() && spans.back().first <= begin && begin <= spans.back().second) spans.back().second = std::max(spans.back().second, end);
        else spans.emplace_back(begin, end);
    }

    void Add(const MemoryPiece& piece) { Add(piece.address, piece.address + piece.bytes); }
    void Add(const Extents& other) { spans.insert(spans.end(), other.spans.begin(), other.spans.end()); }

    Extents In(std::uint64_t unit) const {
        auto sorted = spans;
        for (auto& [begin, end] : sorted) {
            begin = begin / unit * unit;
            end = (end + unit - 1) / unit * unit;
        }
        std::ranges::sort(sorted);
        Extents merged;
        for (const auto& [begin, end] : sorted) merged.Add(begin, end);
        return merged;
    }

    Extents Common(const Extents& other) const {
        Extents common;
        auto next = other.spans.begin();
        for (const auto& [begin, end] : spans) {
            while (next != other.spans.end() && next->second <= begin) ++next;
            for (auto at = next; at != other.spans.end() && at->first < end; ++at) common.Add(std::max(begin, at->first), std::min(end, at->second));
        }
        return common;
    }

    std::uint64_t Bytes() const {
        std::uint64_t bytes = 0;
        for (const auto& [begin, end] : spans) bytes += end - begin;
        return bytes;
    }

private:
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
};

struct Memory {
    Extents read;
    Extents readClosely;
    Extents bound;
    Extents changed;
    Extents stored;

    void Add(const Memory& other) {
        read.Add(other.read);
        readClosely.Add(other.readClosely);
        bound.Add(other.bound);
        changed.Add(other.changed);
        stored.Add(other.stored);
    }
};

struct Work {
    std::uint64_t passes = 0;
    std::uint64_t draws = 0;
    std::uint64_t indexed = 0;
    std::uint64_t instanced = 0;
    std::uint64_t indirectDraws = 0;
    std::uint64_t dispatches = 0;
    std::uint64_t indirectDispatches = 0;
    std::uint64_t empty = 0;
    std::uint64_t skipped = 0;
    std::uint64_t targetChanges = 0;
    std::uint64_t kindChanges = 0;
    std::uint64_t throughPointers = 0;
    std::uint64_t groups = 0;
    std::array<std::uint64_t, GroupLimits.size() + 1> dispatchesUpTo{};
    std::set<std::string> programs;
};

class PassCensus {
public:
    explicit PassCensus(const Options& options) : recording(std::make_shared<const Recording>(options.record, options.capture)), side(recording, options.record) {
        for (const auto& chunk : recording->capture.Chunks()) {
            if (chunk.kind != FrameMemoryKind::Range || (chunk.access & FrameRangeAccess::Gpu) == 0) continue;
            visible.Add(chunk.address, chunk.address + chunk.bytes);
            if ((chunk.access & FrameRangeAccess::Readable) != 0) readable.Add(chunk.address, chunk.address + chunk.bytes);
        }
    }

    void Run() {
        for (const auto& pass : recording->passes.Passes()) {
            auto& memory = memories[pass.frame];
            if (pass.kind == "cpu") {
                for (const auto& page : pass.pages) memory.stored.Add(page.address, page.address + PageBytes);
                continue;
            }
            for (const auto& page : pass.pages) memory.changed.Add(page.address, page.address + PageBytes);
            count(pass, works[pass.frame]);
            reach(pass, memory);
        }
        if (works.empty()) throw std::runtime_error("the record holds no pass");
        for (const auto& [frame, work] : works) print(std::to_string(frame), work);
        Memory all;
        for (const auto& [frame, memory] : memories) all.Add(memory);
        for (const auto& [frame, memory] : memories) print(std::to_string(frame), memory, all.stored);
        if (memories.size() > 1) print("null", all, all.stored);
    }

private:
    void count(const RecordedPass& pass, Work& work) {
        ++work.passes;
        work.empty += pass.empty;
        work.skipped += pass.skipped;
        work.programs.insert(pass.programs.begin(), pass.programs.end());
        const auto queue = pass.id.substr(0, pass.id.find('.'));
        if (pass.kind == "draw" || pass.kind == "dispatch") {
            auto& last = lastKind[queue];
            work.kindChanges += !last.empty() && last != pass.kind ? 1u : 0u;
            last = pass.kind;
        }
        for (const auto& drawn : recording->inputs.Of(pass.id)) {
            work.indexed += drawn.index ? 1u : 0u;
            work.instanced += drawn.draw && drawn.draw->instances > 1 ? 1u : 0u;
            work.indirectDraws += drawn.indirect ? 1u : 0u;
            work.throughPointers += std::ranges::any_of(drawn.sets, [](const auto* set) { return set->raw.read || set->raw.written; }) ? 1u : 0u;
        }
        if (pass.kind == "draw") {
            work.draws += pass.work;
            auto& targets = lastTargets[queue];
            work.targetChanges += targets != pass.targets ? 1u : 0u;
            targets = pass.targets;
        }
        if (pass.kind != "dispatch") return;
        work.dispatches += pass.work;
        work.indirectDispatches += pass.indirect ? pass.work : 0u;
        if (!pass.groups) return;
        const auto groups = static_cast<std::uint64_t>((*pass.groups)[0]) * (*pass.groups)[1] * (*pass.groups)[2];
        work.groups += groups;
        ++work.dispatchesUpTo[static_cast<std::size_t>(std::ranges::lower_bound(GroupLimits, groups) - GroupLimits.begin())];
    }

    void reach(const RecordedPass& pass, Memory& memory) {
        SlotCollector inputs(false);
        SlotCollector outputs(true);
        for (const auto& work : recording->inputs.Of(pass.id)) {
            inputs.Work(work, work);
            outputs.Work(work, work);
            for (const auto& [address, bytes] : work.walked) {
                memory.read.Add(address, address + bytes);
                memory.readClosely.Add(address, address + bytes);
            }
        }
        for (const auto& slot : inputs.Take()) {
            const auto extent = side.Extent(slot.sources[0]);
            memory.read.Add(extent);
            if (!std::holds_alternative<MemoryPiece>(slot.sources[0]) || extent.bytes < LargeBufferBytes) memory.readClosely.Add(extent);
        }
        for (const auto& slot : outputs.Take()) memory.bound.Add(side.Extent(slot.sources[0]));
        const auto targets = AgcDriver::DecodeTargets(pass.targets);
        for (const auto& surface : targets.surfaces) memory.bound.Add(surface.address, surface.End());
        for (const auto& metadata : targets.metadata) memory.bound.Add(metadata.address, metadata.address + metadata.bytes);
    }

    static void print(const std::string& frame, const Work& work) {
        std::string sizes;
        for (std::size_t limit = 0; limit < work.dispatchesUpTo.size(); ++limit) {
            sizes += (limit == 0 ? "[" : ",[") + (limit < GroupLimits.size() ? std::to_string(GroupLimits[limit]) : "null") + "," + std::to_string(work.dispatchesUpTo[limit]) + "]";
        }
        std::printf("{\"kind\":\"work\",\"frame\":%s,\"passes\":%llu,\"programs\":%zu,\"draws\":%llu,\"indexed\":%llu,\"instanced\":%llu,\"indirect_draws\":%llu,\"dispatches\":%llu,\"indirect_dispatches\":%llu,\"groups\":%llu,\"dispatches_up_to\":[%s],\"empty\":%llu,\"skipped\":%llu,\"target_changes\":%llu,\"kind_changes\":%llu,\"through_pointers\":%llu}\n",
                    frame.c_str(), number(work.passes), work.programs.size(), number(work.draws), number(work.indexed), number(work.instanced), number(work.indirectDraws), number(work.dispatches), number(work.indirectDispatches), number(work.groups), sizes.c_str(), number(work.empty), number(work.skipped),
                    number(work.targetChanges), number(work.kindChanges), number(work.throughPointers));
    }

    void print(const std::string& frame, const Memory& memory, const Extents& everStored) const {
        for (const auto unit : UnitSizes) {
            const auto held = visible.In(unit);
            const auto read = memory.read.In(unit).Common(held);
            const auto closely = memory.readClosely.In(unit).Common(held);
            const auto bound = memory.bound.In(unit).Common(held);
            const auto changed = memory.changed.In(unit);
            const auto stored = memory.stored.In(unit);
            Extents reached = read;
            reached.Add(bound);
            reached.Add(changed);
            const auto touched = reached.In(unit);
            std::printf("{\"kind\":\"memory\",\"frame\":%s,\"unit_bytes\":%llu,\"gpu_visible\":%llu,\"touched\":%llu,\"read\":%llu,\"read_only_as_large_buffers\":%llu,\"bound_for_stores\":%llu,\"changed_by_gpu\":%llu,\"changed_by_cpu\":%llu,\"cpu_to_gpu\":%llu,\"gpu_only\":%llu,\"gpu_to_cpu_at_most\":%llu}\n", frame.c_str(), number(unit),
                        number(held.Bytes()), number(touched.Bytes()), number(read.Bytes()), number(read.Bytes() - closely.Bytes()), number(bound.Bytes()), number(changed.Bytes()), number(stored.Bytes()), number(stored.Common(read).Bytes()), number(touched.Bytes() - touched.Common(everStored.In(unit)).Bytes()),
                        number(changed.Common(readable.In(unit)).Bytes()));
        }
    }

    static unsigned long long number(std::uint64_t value) { return value; }

    std::shared_ptr<const Recording> recording;
    CaptureSide side;
    Extents visible;
    Extents readable;
    std::map<std::uint64_t, Work> works;
    std::map<std::uint64_t, Memory> memories;
    std::map<std::string, std::string> lastKind;
    std::map<std::string, std::vector<std::pair<std::uint32_t, std::uint32_t>>> lastTargets;
};

}

int main(int argc, char** argv) {
    const auto options = parse(argc, argv);
    if (!options) return usage();
    try {
        PassCensus(*options).Run();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_pass_census: %s\n", error.what());
    }
    return 2;
}
