#include "CaptureSlots.hpp"
#include "CapturedMemory.hpp"
#include "CommandBuffers.hpp"
#include "ComparisonReport.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4Opcodes.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace {

using AgcDriver::CaptureSide;
using AgcDriver::ImageWords;
using AgcDriver::JsonCounts;
using AgcDriver::JsonPrograms;
using AgcDriver::JsonQuoted;
using AgcDriver::JsonReal;
using AgcDriver::MemoryPiece;
using AgcDriver::PageList;
using AgcDriver::RecordedPass;
using AgcDriver::RecordedWork;
using AgcDriver::Recording;
using AgcDriver::SlotCollector;
using AgcDriver::SlotSource;
using AgcDriver::SlotState;
using AgcDriver::TargetSurface;

constexpr AgcDriver::SurfaceDetail CoarseDetail{2, 8};
constexpr std::uint64_t PageBytes = 4096;
constexpr std::uint64_t LargeViewBytes = 16u * 1024u * 1024u;
constexpr std::uint64_t RunGapBytes = 64u * 1024u;
constexpr std::uint64_t LeastPacketStore = 64;
constexpr std::uint64_t SmallPictureBytes = 64u * 1024u;
constexpr std::uint64_t SeldomPictureBytes = 1024u * 1024u;
constexpr std::uint64_t EndOfPair = 8;
constexpr std::uint64_t CounterReady = 1ull << 63u;

struct Options {
    std::filesystem::path record;
    std::filesystem::path capture;
    std::optional<std::uint64_t> frame;
    bool all = false;
};

int usage() {
    std::fprintf(stderr, "usage: agc_unread_results <record> --capture <directory> [--frame <n>] [--all]\n"
                         "  lists what the passes of a record computed and no later pass reads, with the way the driver hands it to\n"
                         "  the title, and the results the title asks for by packet\n"
                         "  <record>     made with agc_frame_replay --passes <directory> --pass-content all\n"
                         "  --capture    the capture the record replayed\n"
                         "  --frame <n>  only results written last between flip n and the next one\n"
                         "  --all        lists the results that later passes read as well\n");
    return 2;
}

std::optional<Options> parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        const bool more = index + 1 < argc;
        if (argument == "--capture" && more) options.capture = argv[++index];
        else if (argument == "--all") options.all = true;
        else if (argument == "--frame" && more) {
            const std::string_view value = argv[++index];
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), options.frame.emplace());
            if (error != std::errc{} || end != value.data() + value.size()) return std::nullopt;
        } else if (argument.starts_with("-") || !options.record.empty()) return std::nullopt;
        else options.record = argument;
    }
    if (options.record.empty() || options.capture.empty()) return std::nullopt;
    return options;
}

bool overlap(const MemoryPiece& first, const MemoryPiece& second) {
    return first.address < second.address + second.bytes && second.address < first.address + first.bytes;
}

std::vector<MemoryPiece> runsOf(const std::vector<std::uint64_t>& pages) {
    std::vector<MemoryPiece> runs;
    for (const auto page : pages) {
        if (!runs.empty() && page < runs.back().address + runs.back().bytes + RunGapBytes) runs.back().bytes = page + PageBytes - runs.back().address;
        else runs.push_back({page, PageBytes});
    }
    return runs;
}

struct Output {
    std::string name;
    SlotSource source;
    MemoryPiece piece;
    bool atomic = false;
};

struct Reads {
    std::optional<std::size_t> first;
    std::optional<std::size_t> last;
    std::optional<std::size_t> lastUpdate;
};

struct Result {
    Output output;
    std::size_t first = 0;
    std::size_t last = 0;
    std::uint64_t passes = 0;
    std::uint64_t changedPages = 0;
    std::set<std::string> programs;
};

enum class Use { StaysUnread, OnlyEarlier, OnlyUpdated, OnlyLargeView, OnlyCopied, Read };

std::string_view nameOf(Use use) {
    switch (use) {
    case Use::StaysUnread: return "never";
    case Use::OnlyEarlier: return "only_before";
    case Use::OnlyUpdated: return "only_updated";
    case Use::OnlyLargeView: return "only_in_large_view";
    case Use::OnlyCopied: return "only_copied";
    case Use::Read: return "read";
    }
    return "never";
}

enum class HandOver { StaysOnCard, IfSeldomWritten, AtLabel, InPlace };

std::string_view nameOf(HandOver way) {
    switch (way) {
    case HandOver::StaysOnCard: return "stays_on_card";
    case HandOver::IfSeldomWritten: return "at_label_if_seldom_written";
    case HandOver::AtLabel: return "at_label";
    case HandOver::InPlace: return "in_place";
    }
    return "in_place";
}

HandOver handOverOf(const Output& output) {
    bool linear = false;
    if (const auto* const words = std::get_if<ImageWords>(&output.source)) linear = ((*words)[3] >> 20u & 0x1fu) == 0;
    else if (const auto* const target = std::get_if<TargetSurface>(&output.source)) {
        if (target->name == "depth" || target->name == "stencil") return HandOver::StaysOnCard;
        linear = target->layout.Alignment() <= 256;
    } else return HandOver::InPlace;
    if (linear || output.piece.bytes <= SmallPictureBytes) return HandOver::AtLabel;
    return output.piece.bytes <= SeldomPictureBytes ? HandOver::IfSeldomWritten : HandOver::StaysOnCard;
}

struct SampleCount {
    std::uint64_t samples = 0;
    std::uint32_t ready = 0;
};

SampleCount sampleCountAt(std::uint64_t begin, const AgcDriver::ReadMemory& read) {
    SampleCount count;
    const auto bytes = read(begin, static_cast<std::size_t>(AgcDriver::Pm4::SampleDumpBlocks * AgcDriver::Pm4::SampleDumpStride));
    if (!bytes) return count;
    std::array<std::uint64_t, 2 * AgcDriver::Pm4::SampleDumpBlocks> values{};
    std::memcpy(values.data(), bytes->data(), sizeof(values));
    for (std::size_t block = 0; block < AgcDriver::Pm4::SampleDumpBlocks; ++block) {
        if ((values[2 * block] & values[2 * block + 1] & CounterReady) == 0) continue;
        count.ready |= 1u << block;
        count.samples += values[2 * block + 1] - values[2 * block];
    }
    return count;
}

struct PacketResults {
    std::uint64_t submissions = 0;
    std::map<std::string, std::uint64_t> counts;
    std::vector<MemoryPiece> copied;
    std::map<std::uint64_t, std::uint64_t> drawsBefore;
    std::map<std::uint64_t, std::uint64_t> drawsCounted;
    std::map<std::uint64_t, SampleCount> capturedCounts;
    std::set<std::uint64_t> tested;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> levelReports;
};

class PacketReader {
public:
    explicit PacketReader(const AgcDriver::FrameCaptureReader& capture) : capture(capture), memory(capture) {
        for (const auto& chunk : capture.Chunks()) {
            if (chunk.kind == AgcDriver::FrameMemoryKind::Delta) changes[chunk.group].push_back(&chunk);
        }
    }

    PacketResults Read() {
        for (const auto& call : capture.Calls()) {
            if (call.kind == AgcDriver::FrameCallKind::Memory) {
                if (const auto found = changes.find(call.values.at(0)); found != changes.end()) memory.Apply(found->second);
            } else if (call.kind == AgcDriver::FrameCallKind::Submit) walk(call);
        }
        for (const auto& [begin, counted] : results.drawsCounted) results.capturedCounts.emplace(begin, sampleCountAt(begin, [this](std::uint64_t address, std::size_t bytes) { return memory.Read(address, bytes); }));
        return std::move(results);
    }

private:
    void walk(const AgcDriver::FrameCall& call) {
        ++results.submissions;
        const auto problem = AgcDriver::WalkCommands(call.address, call.size, [this](std::uint64_t address, std::size_t bytes) { return memory.Read(address, bytes); }, [this](std::span<const std::uint32_t> packet, const AgcDriver::CommandPlace&) { note(packet); });
        if (!problem.empty()) ++results.counts[std::string(problem)];
    }

    void note(std::span<const std::uint32_t> packet) {
        const auto opcode = (packet[0] >> 8u) & 0xffu;
        const auto addressAt = [&](std::size_t word) { return packet[word] | (static_cast<std::uint64_t>(packet[word + 1]) << 32u); };
        const auto known = std::ranges::find(AgcDriver::Pm4::Opcodes, opcode, &AgcDriver::Pm4::Opcode::value);
        ++results.counts[known == std::end(AgcDriver::Pm4::Opcodes) ? "opcode " + std::to_string(opcode) : std::string(known->name)];
        if (opcode == 0x50 && packet.size() == 7) {
            const auto selector = (packet[1] >> 29u) & 3u;
            const auto bytes = AgcDriver::Pm4::DmaBytes(packet);
            if ((selector == 0 || selector == 3) && bytes != 0) results.copied.push_back({addressAt(2), bytes});
        } else if (opcode == 0x20 && packet.size() == 4) {
            if (((packet[1] >> 16u) & 7u) == 1u) results.tested.insert(addressAt(2));
        } else if (opcode == 0x8e && packet.size() == 5) {
            ++results.levelReports[{addressAt(2), packet[1]}];
        } else if (AgcDriver::Pm4::SampleDump(packet) && packet.size() == 4) noteCounter(AgcDriver::Pm4::SampleDumpAddress(packet));
        else if (AgcDriver::Pm4::DrawOpcode(opcode)) ++draws;
    }

    void noteCounter(std::uint64_t address) {
        if (const auto begin = results.drawsBefore.find(address - EndOfPair); address % (2 * EndOfPair) != 0 && begin != results.drawsBefore.end()) results.drawsCounted[begin->first] += draws - begin->second;
        results.drawsBefore[address] = draws;
    }

    const AgcDriver::FrameCaptureReader& capture;
    AgcDriver::CapturedMemory memory;
    std::map<std::uint64_t, std::vector<const AgcDriver::FrameMemoryChunk*>> changes;
    PacketResults results;
    std::uint64_t draws = 0;
};

class UnreadResults {
public:
    explicit UnreadResults(const Options& options) : options(options), recording(std::make_shared<const Recording>(options.record, options.capture)), side(recording, options.record, CoarseDetail), packets(PacketReader(recording->capture).Read()) {}

    void Run() {
        for (const auto& pass : recording->passes.Passes()) {
            if (pass.kind == "cpu" || pass.kind == "replay") continue;
            if (!pass.contentAfter) throw std::runtime_error(options.record.string() + " holds no content; make it with --pass-content all");
            ++passes;
            visit(pass);
            lastPass = &pass;
        }
        if (lastPass == nullptr) throw std::runtime_error(options.record.string() + " holds no pass");
        arrangeReads();
        printResults();
        printPackets();
    }

private:
    void visit(const RecordedPass& pass) {
        const auto outputs = outputsOf(pass);
        const auto updates = [&](const MemoryPiece& piece) { return std::ranges::any_of(outputs, [&](const Output& output) { return overlap(output.piece, piece); }); };
        SlotCollector collector(false);
        bool pointers = false;
        for (const auto& work : recording->inputs.Of(pass.id)) {
            collector.Work(work, work);
            for (const auto& [address, bytes] : work.walked) noteRead({address, bytes}, pass, false);
            pointers = pointers || std::ranges::any_of(work.sets, [](const auto* set) { return set->raw.read; });
        }
        throughPointers += pointers ? 1u : 0u;
        for (const auto& slot : collector.Take()) {
            const auto piece = side.Extent(slot.sources[0]);
            noteRead(piece, pass, updates(piece));
        }
        for (const auto& output : outputs) noteResult(output, pass);
    }

    void noteRead(const MemoryPiece& piece, const RecordedPass& pass, bool update) {
        if (piece.address == 0 || piece.bytes == 0) return;
        auto& read = reads[{piece.address, piece.bytes}];
        if (update) read.lastUpdate = pass.index;
        else {
            if (!read.first) read.first = pass.index;
            read.last = pass.index;
        }
    }

    void noteResult(const Output& output, const RecordedPass& pass) {
        const auto [found, added] = results.try_emplace(AgcDriver::KeyOf(output.source));
        auto& result = found->second;
        if (added) {
            result.output = output;
            result.first = pass.index;
        }
        result.last = pass.index;
        result.output.atomic = result.output.atomic || output.atomic;
        result.programs.insert(pass.programs.begin(), pass.programs.end());
        result.changedPages += changedPages(pass, output.piece).size();
        ++result.passes;
    }

    static std::vector<std::uint64_t> changedPages(const RecordedPass& pass, const MemoryPiece& piece) {
        std::vector<std::uint64_t> pages;
        for (auto page = std::ranges::lower_bound(pass.pages, piece.address / PageBytes * PageBytes, {}, &AgcDriver::RecordedPage::address); page != pass.pages.end() && page->address < piece.address + piece.bytes; ++page) pages.push_back(page->address);
        return pages;
    }

    std::vector<Output> outputsOf(const RecordedPass& pass) {
        std::vector<Output> outputs;
        std::vector<SlotSource> known;
        const auto add = [&](const std::string& name, const SlotSource& source, bool atomic) {
            const auto piece = side.Extent(source);
            if (piece.address == 0 || piece.bytes == 0) return;
            known.push_back(source);
            if (!std::holds_alternative<MemoryPiece>(source) || piece.bytes < LargeViewBytes) {
                outputs.push_back({name, source, piece, atomic});
                return;
            }
            for (const auto& run : runsOf(changedPages(pass, piece))) outputs.push_back({name + " in part", run, run, atomic});
        };
        SlotCollector collector(true);
        std::set<std::string> atomics;
        for (const auto& work : recording->inputs.Of(pass.id)) {
            collector.Work(work, work);
            for (const auto* const set : work.sets) {
                for (std::size_t element = 0; element < set->images.size(); ++element) {
                    if (set->images[element].access.atomic) atomics.insert(set->stage + " image " + std::to_string(element));
                }
                for (std::size_t element = 0; element < set->buffers.size(); ++element) {
                    if (set->buffers[element].access.atomic) atomics.insert(set->stage + " buffer " + std::to_string(element));
                }
            }
        }
        for (const auto& slot : collector.Take()) add(slot.name, slot.sources[0], atomics.contains(slot.name));
        const auto targets = AgcDriver::DecodeTargets(pass.targets);
        for (const auto& surface : targets.surfaces) add(surface.name, surface, false);
        for (const auto& metadata : targets.metadata) known.emplace_back(MemoryPiece{metadata.address, metadata.bytes});
        for (const auto& [address, bytes] : pass.stores) {
            if (bytes >= LeastPacketStore) add("packet store", MemoryPiece{address, bytes}, false);
            else known.emplace_back(MemoryPiece{address, bytes});
        }
        for (const auto& run : runsOf(side.OtherPages(pass, known))) outputs.push_back({"other pages", run, run, false});
        return outputs;
    }

    void arrangeReads() {
        for (const auto& [piece, read] : reads) {
            (piece.second >= LargeViewBytes ? largeReads : closeReads).push_back({MemoryPiece{piece.first, piece.second}, read});
        }
        longestCloseRead = 0;
        for (const auto& [piece, read] : closeReads) longestCloseRead = std::max(longestCloseRead, piece.bytes);
    }

    Use useOf(const Result& result) const {
        const auto& piece = result.output.piece;
        bool earlier = false;
        bool updated = false;
        const auto begin = piece.address > longestCloseRead ? piece.address - longestCloseRead : 0;
        for (auto read = std::ranges::lower_bound(closeReads, begin, {}, [](const auto& entry) { return entry.first.address; }); read != closeReads.end() && read->first.address < piece.address + piece.bytes; ++read) {
            if (!overlap(read->first, piece)) continue;
            if (read->second.last && *read->second.last > result.first) return Use::Read;
            earlier = earlier || read->second.first;
            updated = updated || (read->second.lastUpdate && *read->second.lastUpdate > result.first);
        }
        if (std::ranges::any_of(packets.copied, [&](const MemoryPiece& copied) { return overlap(copied, piece); })) return Use::OnlyCopied;
        if (std::ranges::any_of(largeReads, [&](const auto& read) { return overlap(read.first, piece) && read.second.last && *read.second.last > result.first; })) return Use::OnlyLargeView;
        return updated ? Use::OnlyUpdated : earlier ? Use::OnlyEarlier : Use::StaysUnread;
    }

    std::string contentOf(const Result& result) {
        const auto state = side.State(result.output.source, CaptureSide::After(recording->passes.Passes()[result.last]));
        std::string text;
        if (!state.format.empty()) text = ",\"size\":" + JsonCounts({state.size[0], state.size[1], state.size[2]}) + ",\"format\":" + JsonQuoted(state.format);
        if (state.surface != nullptr) return text + ",\"zeros\":" + JsonReal(state.surface->zeros);
        if (state.words != nullptr && state.words->words != 0) return text + ",\"zeros\":" + JsonReal(static_cast<double>(state.words->zeros) / static_cast<double>(state.words->words));
        return text + ",\"zeros\":null";
    }

    void printResults() {
        struct Listed {
            const Result* result;
            Use use;
            HandOver way;
        };
        std::vector<Listed> listed;
        std::map<std::pair<std::string_view, std::string_view>, std::uint64_t> totals;
        const auto& all = recording->passes.Passes();
        for (const auto& [key, result] : results) {
            if (options.frame && all[result.last].frame != *options.frame) continue;
            const Listed entry{&result, useOf(result), handOverOf(result.output)};
            ++totals[{nameOf(entry.use), nameOf(entry.way)}];
            if (options.all || entry.use != Use::Read) listed.push_back(entry);
        }
        std::ranges::sort(listed, [](const Listed& first, const Listed& second) {
            const auto orderOf = [](const Listed& entry) { return std::tuple(entry.use, entry.way, std::numeric_limits<std::uint64_t>::max() - entry.result->output.piece.bytes, entry.result->output.piece.address, entry.result->output.name); };
            return orderOf(first) < orderOf(second);
        });
        for (const auto& [result, use, way] : listed) {
            const auto& output = result->output;
            std::printf("{\"kind\":\"result\",\"read\":\"%s\",\"hand_over\":\"%s\",\"name\":%s,\"address\":%llu,\"bytes\":%llu%s,\"atomic\":%s,\"changed_pages\":%llu,\"passes\":%llu,\"does\":%s,\"frame\":%llu,\"first_pass\":%s,\"last_pass\":%s,%s}\n",
                        std::string(nameOf(use)).c_str(), std::string(nameOf(way)).c_str(), JsonQuoted(output.name).c_str(), number(output.piece.address), number(output.piece.bytes), contentOf(*result).c_str(), output.atomic ? "true" : "false",
                        number(result->changedPages), number(result->passes), JsonQuoted(all[result->last].kind).c_str(), number(all[result->last].frame), JsonQuoted(all[result->first].id).c_str(), JsonQuoted(all[result->last].id).c_str(), JsonPrograms(result->programs).c_str());
        }
        for (const auto& [names, count] : totals) std::printf("{\"kind\":\"total\",\"read\":\"%s\",\"hand_over\":\"%s\",\"results\":%llu}\n", std::string(names.first).c_str(), std::string(names.second).c_str(), number(count));
        std::printf("{\"kind\":\"passes\",\"passes\":%llu,\"reading_through_pointers\":%llu}\n", number(passes), number(throughPointers));
    }

    void printPackets() {
        std::string counts;
        for (const auto& [name, count] : packets.counts) counts += (counts.empty() ? "" : ",") + JsonQuoted(name) + ":" + std::to_string(count);
        std::printf("{\"kind\":\"packets\",\"submissions\":%llu,\"counts\":{%s}}\n", number(packets.submissions), counts.c_str());
        const auto& all = recording->passes.Passes();
        for (const auto& [buffer, count] : packets.levelReports) {
            const auto writer = side.Writer({buffer.first, buffer.second}, all.size());
            std::printf("{\"kind\":\"level_report\",\"address\":%llu,\"bytes\":%llu,\"packets\":%llu,\"written_by\":%s}\n", number(buffer.first), number(buffer.second), number(count), writer ? JsonQuoted(all[*writer].id).c_str() : "null");
        }
        printCounters();
    }

    void printCounters() {
        std::uint64_t passed = 0;
        std::uint64_t unready = 0;
        std::uint64_t testedPairs = 0;
        const auto read = side.ReaderAt(*lastPass->contentAfter);
        for (const auto& [begin, draws] : packets.drawsCounted) {
            const bool tested = packets.tested.contains(begin);
            testedPairs += tested ? 1u : 0u;
            const auto count = sampleCountAt(begin, read);
            const auto& captured = packets.capturedCounts.at(begin);
            unready += count.ready == 0 ? 1u : 0u;
            passed += count.samples != 0 ? 1u : 0u;
            std::printf("{\"kind\":\"sample_count\",\"address\":%llu,\"draws\":%llu,\"samples\":%llu,\"ready_blocks\":%u,\"captured_samples\":%llu,\"captured_ready_blocks\":%u,\"tested_by_the_card\":%s}\n", number(begin), number(draws), number(count.samples), count.ready, number(captured.samples), captured.ready, tested ? "true" : "false");
        }
        if (!packets.drawsBefore.empty()) std::printf("{\"kind\":\"sample_counts\",\"places\":%zu,\"pairs\":%zu,\"with_samples\":%llu,\"not_ready\":%llu,\"tested_by_the_card\":%llu}\n", packets.drawsBefore.size(), packets.drawsCounted.size(), number(passed), number(unready), number(testedPairs));
    }

    static unsigned long long number(std::uint64_t value) { return value; }

    const Options& options;
    std::shared_ptr<const Recording> recording;
    CaptureSide side;
    PacketResults packets;
    const RecordedPass* lastPass = nullptr;
    std::uint64_t passes = 0;
    std::uint64_t throughPointers = 0;
    std::unordered_map<std::string, Result> results;
    std::map<std::pair<std::uint64_t, std::uint64_t>, Reads> reads;
    std::vector<std::pair<MemoryPiece, Reads>> closeReads;
    std::vector<std::pair<MemoryPiece, Reads>> largeReads;
    std::uint64_t longestCloseRead = 0;
};

}

int main(int argc, char** argv) {
    const auto options = parse(argc, argv);
    if (!options) return usage();
    try {
        UnreadResults(*options).Run();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_unread_results: %s\n", error.what());
    }
    return 2;
}
