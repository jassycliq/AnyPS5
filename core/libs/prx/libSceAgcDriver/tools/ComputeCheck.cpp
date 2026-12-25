#include "CaptureSlots.hpp"
#include "ComparisonReport.hpp"
#include "RecordedDispatches.hpp"
#include "ShaderReference/ComputeInterpreter.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace {

using AgcDriver::CaptureSide;
using AgcDriver::JsonCounts;
using AgcDriver::JsonList;
using AgcDriver::JsonQuoted;
using AgcDriver::MemoryPiece;
using AgcDriver::MemoryRuns;
using AgcDriver::ReadMemory;
using AgcDriver::RecordedDispatches;
using AgcDriver::RecordedPass;
using AgcDriver::Recording;
using AgcDriver::SlotCollector;
using ShaderReference::ComputeDispatch;
using ShaderReference::ExecutionReport;
using ShaderReference::GuestPageBytes;
using ShaderReference::StopReason;

constexpr std::uint64_t BlockBytes = 64u * 1024u;
constexpr std::size_t WordsPerPage = GuestPageBytes / sizeof(std::uint32_t);
constexpr std::size_t MostRemembered = 1u << 20u;
constexpr std::size_t MostJobs = 4;
constexpr std::uint32_t MostParts = 64;
constexpr std::uint64_t Patience = 4;
constexpr std::int64_t CloseSingles = 1 << 11;
constexpr std::int64_t CloseHalves = 2;

struct Options {
    std::filesystem::path record;
    std::filesystem::path capture;
    std::set<std::string> passes;
    std::vector<std::string> programs;
    std::optional<std::uint64_t> frame;
    std::uint64_t most = 50'000'000;
    std::uint64_t groups = 64;
    std::uint64_t perProgram = 0;
    std::uint64_t jobs = std::clamp<std::uint64_t>(std::thread::hardware_concurrency(), 1, MostJobs);
    bool all = false;
};

int usage() {
    std::fprintf(stderr, "usage: agc_compute_check <record> --capture <directory> [--frame <n>] [--pass <id>[,<id>]] [--program <hash>[,<hash>]] [--per-program <n>] [--most <n>] [--groups <n>] [--jobs <n>] [--all]\n"
                         "  runs the dispatches of a record in the reference interpreter, from the memory each of them found, and\n"
                         "  compares what they store with what the pass stored\n"
                         "  <record>     made with agc_frame_replay --passes <directory> --pass-content all\n"
                         "  --capture    the capture the record replayed\n"
                         "  --frame      only the passes between flip n and the next one\n"
                         "  --pass       only these passes\n"
                         "  --program    only programs whose hash starts like this\n"
                         "  --per-program <n>  at most n dispatches of each program, spread over the record\n"
                         "  --most <n>   samples groups of a dispatch that needs more wave instructions than this (50000000)\n"
                         "  --groups <n> how many groups it samples (64)\n"
                         "  --jobs <n>   threads (as many as the processor has, at most 4)\n"
                         "  --all        lists the dispatches that agree as well\n");
    return 2;
}

bool readNumber(std::string_view text, std::uint64_t& value) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}

std::vector<std::string> partsOf(std::string_view text) {
    std::vector<std::string> parts;
    while (!text.empty()) {
        const auto end = std::min(text.find(','), text.size());
        if (end != 0) parts.emplace_back(text.substr(0, end));
        text.remove_prefix(std::min(end + 1, text.size()));
    }
    return parts;
}

std::optional<Options> parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        const bool more = index + 1 < argc;
        if (argument == "--all") options.all = true;
        else if (argument == "--capture" && more) options.capture = argv[++index];
        else if (argument == "--program" && more) options.programs = partsOf(argv[++index]);
        else if (argument == "--pass" && more) {
            for (auto& pass : partsOf(argv[++index])) options.passes.insert(std::move(pass));
        } else if (argument == "--frame" && more) {
            if (!readNumber(argv[++index], options.frame.emplace())) return std::nullopt;
        } else if (argument == "--most" && more) {
            if (!readNumber(argv[++index], options.most) || options.most == 0) return std::nullopt;
        } else if (argument == "--groups" && more) {
            if (!readNumber(argv[++index], options.groups) || options.groups == 0) return std::nullopt;
        } else if (argument == "--per-program" && more) {
            if (!readNumber(argv[++index], options.perProgram) || options.perProgram == 0) return std::nullopt;
        } else if (argument == "--jobs" && more) {
            if (!readNumber(argv[++index], options.jobs) || options.jobs == 0) return std::nullopt;
        } else if (argument.starts_with("-") || !options.record.empty()) return std::nullopt;
        else options.record = argument;
    }
    if (options.record.empty() || options.capture.empty()) return std::nullopt;
    return options;
}

class PassMemory final : public ShaderReference::GuestMemory {
public:
    using Page = std::array<std::byte, GuestPageBytes>;

    explicit PassMemory(ReadMemory read) : read(std::move(read)) {}

    const std::byte* ReadablePage(std::uint64_t address) override {
        const auto* const page = pageAt(address);
        return page == nullptr ? nullptr : page->now.data();
    }

    std::byte* WritablePage(std::uint64_t address) override {
        auto* const page = pageAt(address);
        if (page == nullptr) return nullptr;
        if (page->before == nullptr) {
            page->before = std::make_unique<Page>(page->now);
            written.insert(address);
        }
        return page->now.data();
    }

    const std::byte* PageBefore(std::uint64_t address) {
        const auto* const page = pageAt(address);
        if (page == nullptr) return nullptr;
        return page->before == nullptr ? page->now.data() : page->before->data();
    }

    const std::set<std::uint64_t>& Written() const { return written; }

    void Restore() {
        for (const auto address : written) {
            auto& page = *pages.at(address);
            page.now = *page.before;
            page.before.reset();
        }
        written.clear();
    }

private:
    struct Entry {
        Page now;
        std::unique_ptr<Page> before;
    };

    Entry* pageAt(std::uint64_t address) {
        const auto [found, added] = pages.try_emplace(address);
        if (added) load(address);
        return pages.at(address).get();
    }

    void load(std::uint64_t address) {
        const auto block = address / BlockBytes * BlockBytes;
        if (const auto bytes = read(block, BlockBytes)) {
            for (std::uint64_t offset = 0; offset < BlockBytes; offset += GuestPageBytes) keep(block + offset, bytes->data() + offset);
        } else if (const auto page = read(address, GuestPageBytes)) keep(address, page->data());
    }

    void keep(std::uint64_t address, const std::byte* bytes) {
        auto& entry = pages[address];
        if (entry != nullptr) return;
        entry = std::make_unique<Entry>();
        std::memcpy(entry->now.data(), bytes, GuestPageBytes);
    }

    ReadMemory read;
    std::unordered_map<std::uint64_t, std::unique_ptr<Entry>> pages;
    std::set<std::uint64_t> written;
};

std::int64_t orderOf(std::uint32_t bits, std::uint32_t width) {
    const auto magnitude = static_cast<std::int64_t>(bits & ((1u << (width - 1u)) - 1u));
    return (bits >> (width - 1u) & 1u) != 0 ? -magnitude : magnitude;
}

bool normal(std::uint32_t bits, std::uint32_t mantissa, std::uint32_t exponent) {
    const auto value = bits >> mantissa & ((1u << exponent) - 1u);
    return value != 0 && value != (1u << exponent) - 1u;
}

bool closeSingles(std::uint32_t first, std::uint32_t second) {
    return normal(first, 23, 8) && normal(second, 23, 8) && std::abs(orderOf(first, 32) - orderOf(second, 32)) <= CloseSingles;
}

bool closeHalves(std::uint32_t first, std::uint32_t second) {
    for (const auto shift : {0u, 16u}) {
        const auto one = first >> shift & 0xffffu;
        const auto other = second >> shift & 0xffffu;
        if (one != other && !(normal(one, 10, 5) && normal(other, 10, 5) && std::abs(orderOf(one, 16) - orderOf(other, 16)) <= CloseHalves)) return false;
    }
    return true;
}

bool closeFields(std::uint32_t first, std::uint32_t second, std::span<const std::uint32_t> widths) {
    std::uint32_t shift = 0;
    for (const auto width : widths) {
        const auto mask = (1u << width) - 1u;
        if (std::abs(static_cast<std::int64_t>(first >> shift & mask) - static_cast<std::int64_t>(second >> shift & mask)) > 1) return false;
        shift += width;
    }
    return true;
}

bool close(std::uint32_t first, std::uint32_t second, bool texels) {
    static constexpr std::array<std::uint32_t, 4> Bytes{8, 8, 8, 8};
    static constexpr std::array<std::uint32_t, 4> Tens{10, 10, 10, 2};
    static constexpr std::array<std::uint32_t, 3> Elevens{11, 11, 10};
    static constexpr std::array<std::uint32_t, 2> Halves{16, 16};
    if (closeSingles(first, second) || closeHalves(first, second)) return true;
    return texels && (closeFields(first, second, Bytes) || closeFields(first, second, Tens) || closeFields(first, second, Elevens) || closeFields(first, second, Halves));
}

struct NamedPiece {
    std::string name;
    MemoryPiece piece;
    bool texels = false;
};

struct Difference {
    std::uint64_t address = 0;
    std::uint32_t before = 0;
    std::uint32_t interpreter = 0;
    std::uint32_t card = 0;
};

struct Comparison {
    std::uint64_t words = 0;
    std::uint64_t equal = 0;
    std::uint64_t close = 0;
    std::uint64_t different = 0;
    std::optional<Difference> first;
    std::map<std::string, std::uint64_t> places;
    std::vector<std::uint32_t> interpreter;
    std::vector<std::uint32_t> card;
};

struct Execution {
    ExecutionReport report;
    std::uint64_t groups = 0;
    std::uint64_t all = 0;
    std::array<std::uint32_t, 3> last{};
};

struct Outcome {
    std::string program;
    std::string verdict;
    std::string line;
};

class ComputeCheck {
public:
    explicit ComputeCheck(const Options& options) : options(options), recording(std::make_shared<const Recording>(options.record, options.capture)), dispatches(options.record / "packets.jsonl", recording->passes) {}

    bool Run() {
        choose();
        if (chosen.empty()) throw std::runtime_error(options.record.string() + " holds no such dispatch");
        outcomes.resize(chosen.size());
        std::vector<std::exception_ptr> failures(static_cast<std::size_t>(std::min<std::uint64_t>(options.jobs, chosen.size())));
        {
            std::vector<std::jthread> threads;
            for (auto& failure : failures) {
                threads.emplace_back([this, &failure] {
                    try {
                        work();
                    } catch (...) {
                        failure = std::current_exception();
                        next.store(chosen.size());
                    }
                });
            }
        }
        for (const auto& failure : failures) {
            if (failure) std::rethrow_exception(failure);
        }
        return summarize();
    }

private:
    bool wanted(const RecordedPass& pass) const {
        if (pass.kind != "dispatch" || pass.skipped != 0) return false;
        if (options.frame && pass.frame != *options.frame) return false;
        if (!options.passes.empty() && !options.passes.contains(pass.id)) return false;
        if (options.programs.empty()) return true;
        const auto hash = hashOf(pass);
        return std::ranges::any_of(options.programs, [&](const std::string& program) { return hash.starts_with(program); });
    }

    void choose() {
        std::map<std::string, std::vector<const RecordedPass*>> programs;
        for (const auto& pass : recording->passes.Passes()) {
            if (wanted(pass)) programs[hashOf(pass)].push_back(&pass);
        }
        for (const auto& [program, passes] : programs) {
            const auto count = options.perProgram == 0 ? passes.size() : std::min<std::size_t>(options.perProgram, passes.size());
            for (std::size_t pick = 0; pick < count; ++pick) chosen.push_back(passes[(2 * pick + 1) * passes.size() / (2 * count)]);
        }
        std::ranges::sort(chosen, {}, [](const RecordedPass* pass) { return pass->index; });
    }

    static std::string hashOf(const RecordedPass& pass) {
        if (pass.programs.empty()) return "none";
        return pass.programs.front().substr(pass.programs.front().find(':') + 1);
    }

    void work() {
        CaptureSide side(recording, options.record);
        for (auto index = next.fetch_add(1); index < chosen.size(); index = next.fetch_add(1)) {
            auto outcome = check(side, *chosen[index]);
            std::lock_guard lock(printing);
            outcomes[index] = std::move(outcome);
            for (; printed < outcomes.size() && outcomes[printed]; ++printed) {
                if (options.all || outcomes[printed]->verdict != "agrees") std::printf("%s\n", outcomes[printed]->line.c_str());
            }
            std::fflush(stdout);
        }
    }

    Outcome check(CaptureSide& side, const RecordedPass& pass) const {
        if (!pass.contentBefore || !pass.contentAfter) throw std::runtime_error(options.record.string() + " holds no content; make it with --pass-content all");
        Outcome outcome{hashOf(pass), {}, "{\"kind\":\"dispatch\",\"pass\":" + JsonQuoted(pass.id) + ",\"program\":" + JsonQuoted(hashOf(pass))};
        const auto* const dispatch = dispatches.Of(pass.id);
        if (dispatch == nullptr) {
            outcome.verdict = "unknown";
            outcome.line += ",\"verdict\":\"unknown\"}";
            return outcome;
        }
        PassMemory memory(side.ReaderAt(*pass.contentBefore));
        const auto execution = execute(*dispatch, memory);
        Comparison comparison;
        if (execution.report.stop == StopReason::Completed) comparison = compare(side, pass, memory, execution.groups == execution.all);
        outcome.verdict = verdictOf(execution, comparison);
        if (outcome.verdict == "differs" && execution.groups != execution.all && usesAtomics(pass)) outcome.verdict = "unsettled";
        outcome.line += describe(pass, *dispatch, execution, comparison, outcome.verdict, readsUnstored(side, pass));
        return outcome;
    }

    Execution execute(const ComputeDispatch& dispatch, PassMemory& memory) const {
        Execution execution;
        execution.all = static_cast<std::uint64_t>(dispatch.groupCount[0]) * dispatch.groupCount[1] * dispatch.groupCount[2];
        if (execution.all == 0) return execution;
        auto probe = execution;
        if (!run(probe, dispatch, groupAt(dispatch, execution.all / 2), {1, 1, 1}, memory) || execution.all == 1) return probe;
        memory.Restore();
        const auto cost = std::max<std::uint64_t>(probe.report.instructions, 1);
        if (cost <= options.most / execution.all) {
            const std::size_t axis = dispatch.groupCount[2] > 1 ? 2 : dispatch.groupCount[1] > 1 ? 1 : 0;
            const auto count = dispatch.groupCount[axis];
            const auto step = (count + MostParts - 1u) / MostParts;
            for (std::uint32_t begin = 0; begin < count && execution.report.instructions <= Patience * options.most; begin += step) {
                std::array<std::uint32_t, 3> first{};
                auto groups = dispatch.groupCount;
                first[axis] = begin;
                groups[axis] = std::min(step, count - begin);
                if (!run(execution, dispatch, first, groups, memory)) break;
            }
            return execution;
        }
        const auto samples = std::clamp<std::uint64_t>(options.most / cost, 1, std::min(options.groups, execution.all));
        for (std::uint64_t sample = 0; sample < samples; ++sample) {
            if (!run(execution, dispatch, groupAt(dispatch, (2 * sample + 1) * execution.all / (2 * samples)), {1, 1, 1}, memory)) break;
        }
        return execution;
    }

    static std::array<std::uint32_t, 3> groupAt(const ComputeDispatch& dispatch, std::uint64_t index) {
        const auto& count = dispatch.groupCount;
        return {static_cast<std::uint32_t>(index % count[0]), static_cast<std::uint32_t>(index / count[0] % count[1]), static_cast<std::uint32_t>(index / count[0] / count[1])};
    }

    bool run(Execution& execution, const ComputeDispatch& dispatch, const std::array<std::uint32_t, 3>& first, const std::array<std::uint32_t, 3>& groups, PassMemory& memory) const {
        auto part = dispatch;
        for (std::size_t axis = 0; axis < first.size(); ++axis) {
            if (first[axis] + groups[axis] != dispatch.groupCount[axis]) part.partialThreads[axis] = 0;
            part.firstGroup[axis] += first[axis];
            part.groupCount[axis] = groups[axis];
        }
        add(execution.report, ShaderReference::RunCompute(part, memory, {options.most}));
        execution.groups += static_cast<std::uint64_t>(groups[0]) * groups[1] * groups[2];
        execution.last = first;
        return execution.report.stop == StopReason::Completed;
    }

    static void add(ExecutionReport& total, const ExecutionReport& part) {
        total.stop = part.stop;
        total.stopDetail = part.stopDetail;
        total.stopAddress = part.stopAddress;
        total.instructions += part.instructions;
        total.approximateResults += part.approximateResults;
        if (total.faults.empty()) total.faults = part.faults;
        total.faultCount += part.faultCount;
        for (std::size_t rule = 0; rule < total.unmeasured.size(); ++rule) {
            if (total.unmeasured[rule].count == 0) total.unmeasured[rule].firstInstructionAddress = part.unmeasured[rule].firstInstructionAddress;
            total.unmeasured[rule].count += part.unmeasured[rule].count;
        }
    }

    std::vector<NamedPiece> slotsOf(CaptureSide& side, const RecordedPass& pass, bool outputs) const {
        SlotCollector collector(outputs);
        for (const auto& recorded : recording->inputs.Of(pass.id)) collector.Work(recorded, recorded);
        std::vector<NamedPiece> pieces;
        for (const auto& slot : collector.Take()) pieces.push_back({slot.name, side.Extent(slot.sources[0]), !std::holds_alternative<MemoryPiece>(slot.sources[0])});
        return pieces;
    }

    bool usesAtomics(const RecordedPass& pass) const {
        const auto atomic = [](const auto& element) { return element.access.atomic; };
        return std::ranges::any_of(recording->inputs.Of(pass.id), [&](const auto& work) { return std::ranges::any_of(work.sets, [&](const auto* set) { return set->raw.atomic || std::ranges::any_of(set->buffers, atomic) || std::ranges::any_of(set->images, atomic); }); });
    }

    bool readsUnstored(CaptureSide& side, const RecordedPass& pass) const {
        if (pass.gpuOnly == nullptr || pass.gpuOnly->empty()) return false;
        return std::ranges::any_of(slotsOf(side, pass, false), [&](const NamedPiece& input) {
            const auto run = std::ranges::upper_bound(*pass.gpuOnly, input.piece.address, {}, &MemoryRuns::value_type::second);
            return run != pass.gpuOnly->end() && run->first < input.piece.address + input.piece.bytes;
        });
    }

    static MemoryRuns ignoredBy(const RecordedPass& pass) {
        MemoryRuns runs;
        for (const auto& [address, bytes] : pass.stores) runs.emplace_back(address, address + bytes);
        if (pass.gpuOnly != nullptr) runs.insert(runs.end(), pass.gpuOnly->begin(), pass.gpuOnly->end());
        std::ranges::sort(runs);
        return runs;
    }

    Comparison compare(CaptureSide& side, const RecordedPass& pass, PassMemory& memory, bool whole) const {
        Comparison result;
        const auto outputs = slotsOf(side, pass, true);
        const auto ignored = ignoredBy(pass);
        const auto after = side.ReaderAt(*pass.contentAfter);
        auto pages = memory.Written();
        if (whole) {
            for (const auto& page : pass.pages) pages.insert(page.address);
        }
        for (const auto page : pages) {
            const auto stored = after(page, GuestPageBytes);
            const auto* const mine = memory.ReadablePage(page);
            const auto* const old = memory.PageBefore(page);
            if (!stored || mine == nullptr) continue;
            const auto skips = std::ranges::any_of(ignored, [&](const auto& run) { return run.first < page + GuestPageBytes && page < run.second; });
            for (std::size_t word = 0; word < WordsPerPage; ++word) {
                const auto offset = word * sizeof(std::uint32_t);
                Difference at{page + offset};
                std::memcpy(&at.before, old + offset, sizeof(at.before));
                std::memcpy(&at.interpreter, mine + offset, sizeof(at.interpreter));
                std::memcpy(&at.card, stored->data() + offset, sizeof(at.card));
                if (at.interpreter == at.before && (!whole || at.card == at.before)) continue;
                if (skips && std::ranges::any_of(ignored, [&](const auto& run) { return run.first < at.address + sizeof(std::uint32_t) && at.address < run.second; })) continue;
                note(result, at, outputs);
            }
        }
        return result;
    }

    static void note(Comparison& result, const Difference& at, const std::vector<NamedPiece>& outputs) {
        ++result.words;
        if (at.interpreter == at.card) {
            ++result.equal;
            return;
        }
        const auto slot = std::ranges::find_if(outputs, [&](const NamedPiece& output) { return output.piece.address <= at.address && at.address < output.piece.address + output.piece.bytes; });
        if (close(at.interpreter, at.card, slot != outputs.end() && slot->texels)) {
            ++result.close;
            return;
        }
        ++result.different;
        ++result.places[slot == outputs.end() ? "elsewhere" : slot->name];
        if (!result.first) result.first = at;
        if (result.interpreter.size() < MostRemembered) {
            result.interpreter.push_back(at.interpreter);
            result.card.push_back(at.card);
        }
    }

    static std::string verdictOf(const Execution& execution, Comparison& comparison) {
        if (execution.report.stop != StopReason::Completed) return "stopped";
        if (comparison.different == 0) return comparison.close == 0 ? "agrees" : "close";
        if (comparison.different <= MostRemembered) {
            std::ranges::sort(comparison.interpreter);
            std::ranges::sort(comparison.card);
            if (comparison.interpreter == comparison.card) return "reordered";
        }
        return "differs";
    }

    static std::string describe(const RecordedPass& pass, const ComputeDispatch& dispatch, const Execution& execution, const Comparison& comparison, const std::string& verdict, bool unstored) {
        const auto& report = execution.report;
        std::string text = ",\"verdict\":" + JsonQuoted(verdict) + ",\"frame\":" + std::to_string(pass.frame) + ",\"groups\":" + JsonCounts({dispatch.groupCount[0], dispatch.groupCount[1], dispatch.groupCount[2]}) + ",\"groups_run\":" + std::to_string(execution.groups);
        text += ",\"wave_instructions\":" + std::to_string(report.instructions) + ",\"changed_words\":" + std::to_string(comparison.words) + ",\"equal\":" + std::to_string(comparison.equal) + ",\"close\":" + std::to_string(comparison.close) + ",\"different\":" + std::to_string(comparison.different);
        if (comparison.first) {
            const auto& first = *comparison.first;
            text += ",\"first\":{\"address\":" + std::to_string(first.address) + ",\"before\":" + std::to_string(first.before) + ",\"interpreter\":" + std::to_string(first.interpreter) + ",\"card\":" + std::to_string(first.card) + "},\"places\":{";
            std::string places;
            for (const auto& [name, count] : comparison.places) places += (places.empty() ? "" : ",") + JsonQuoted(name) + ":" + std::to_string(count);
            text += places + "}";
        }
        if (report.stop != StopReason::Completed) text += ",\"stop\":" + JsonQuoted(report.stopDetail) + ",\"stop_offset\":" + std::to_string(report.stopAddress - dispatch.programAddress) + ",\"stop_group\":" + JsonCounts({execution.last[0], execution.last[1], execution.last[2]});
        if (report.faultCount != 0) text += ",\"outside_memory\":" + std::to_string(report.faultCount);
        if (unstored) text += ",\"reads_what_only_the_card_held\":true";
        std::vector<std::string> rules;
        for (std::size_t rule = 0; rule < report.unmeasured.size(); ++rule) {
            if (report.unmeasured[rule].count != 0) rules.emplace_back(ShaderReference::NameOf(static_cast<ShaderReference::UnmeasuredRule>(rule)));
        }
        if (!rules.empty()) text += ",\"unmeasured_rules\":" + JsonList(rules, JsonQuoted);
        return text + "}";
    }

    bool summarize() const {
        std::map<std::string, std::map<std::string, std::uint64_t>> programs;
        std::map<std::string, std::uint64_t> totals;
        for (const auto& outcome : outcomes) {
            ++programs[outcome->program][outcome->verdict];
            ++totals[outcome->verdict];
        }
        const auto listOf = [](const std::map<std::string, std::uint64_t>& counts) {
            std::string text;
            for (const auto& [verdict, count] : counts) text += "," + JsonQuoted(verdict) + ":" + std::to_string(count);
            return text;
        };
        for (const auto& [program, counts] : programs) std::printf("{\"kind\":\"program\",\"program\":%s%s}\n", JsonQuoted(program).c_str(), listOf(counts).c_str());
        std::printf("{\"kind\":\"checked\",\"dispatches\":%zu%s}\n", outcomes.size(), listOf(totals).c_str());
        return std::ranges::all_of(totals, [](const auto& total) { return total.first == "agrees" || total.first == "close" || total.first == "reordered"; });
    }

    const Options& options;
    std::shared_ptr<const Recording> recording;
    RecordedDispatches dispatches;
    std::vector<const RecordedPass*> chosen;
    std::vector<std::optional<Outcome>> outcomes;
    std::atomic<std::size_t> next{0};
    std::mutex printing;
    std::size_t printed = 0;
};

}

int main(int argc, char** argv) {
    const auto options = parse(argc, argv);
    if (!options) return usage();
    try {
        return ComputeCheck(*options).Run() ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_compute_check: %s\n", error.what());
    }
    return 2;
}
