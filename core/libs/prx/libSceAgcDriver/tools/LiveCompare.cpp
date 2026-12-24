#include "CaptureSlots.hpp"
#include "ComparisonReport.hpp"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <exception>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace {

using AgcDriver::CaptureSide;
using AgcDriver::Finding;
using AgcDriver::JsonCounts;
using AgcDriver::JsonList;
using AgcDriver::JsonPrograms;
using AgcDriver::JsonQuoted;
using AgcDriver::JsonReal;
using AgcDriver::JsonState;
using AgcDriver::MemoryPiece;
using AgcDriver::Moment;
using AgcDriver::PageList;
using AgcDriver::RecordedPass;
using AgcDriver::Recording;
using AgcDriver::Slot;
using AgcDriver::SlotCollector;
using AgcDriver::SlotSource;
using AgcDriver::SlotState;

template <class Value>
using Both = std::array<Value, 2>;

constexpr Both<const char*> SideNames{"live", "replay"};
constexpr std::string_view OtherMemory = "other memory";
constexpr AgcDriver::SurfaceDetail ResultDetail{12, 32};
constexpr AgcDriver::SurfaceDetail ReadDetail{2, 4};
constexpr std::uint64_t PageBytes = 4096;
constexpr std::size_t MostPages = 256;
constexpr std::size_t ListedReads = 48;
constexpr std::size_t ListedPasses = 32;
constexpr std::size_t ResultsPerNote = 100;
constexpr double LeastKept = 0.5;
constexpr double LeastCells = 0.02;
constexpr double LeastWordsApart = 0.1;

struct Options {
    std::filesystem::path record;
    std::filesystem::path capture;
    std::filesystem::path after;
    std::filesystem::path images;
    std::optional<std::uint64_t> frame;
    float ratio = 2.0f;
    std::size_t limit = 40;
    bool all = false;
};

int usage() {
    std::fprintf(stderr, "usage: agc_live_compare <record> --capture <directory> [--after <record>] [--frame <n>] [--ratio <number>]\n"
                         "       [--images <directory>] [--limit <n>] [--all]\n"
                         "  compares the memory that the title's own last frame left in a capture with the memory that the replayed frame\n"
                         "  leaves, result by result, and prints one JSON line for each result that differs although nothing it was made\n"
                         "  from does, in the order of the passes, then a summary; exits 1 when a result differs\n"
                         "  <record>     made with agc_frame_replay --until <call> --passes <directory>; the call is one less than the\n"
                         "               ordinal of the second frame's first submission (--submits lists them)\n"
                         "  --capture    the capture the record replayed\n"
                         "  --after      takes the memory after the replay from this record, made with the same --until and\n"
                         "               --pass-size replay --pass-content all; otherwise <record> needs --pass-content all\n"
                         "  --frame <n>  compares the memory before and after the passes between flip n and the next one\n"
                         "  --ratio <r>  how many times brighter a part of a surface must be to differ (2)\n"
                         "  --images     writes the listed surfaces as <pass>-<result>.bmp, the live one on the left\n"
                         "  --limit <n>  lists the first n results (40)\n"
                         "  --all        lists every result, those that differ because of an earlier one in full and the others in short\n");
    return 2;
}

template <class Value>
bool readNumber(const std::string& text, Value& value) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}

std::optional<Options> parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        const bool more = index + 1 < argc;
        if (argument == "--all") options.all = true;
        else if (argument == "--capture" && more) options.capture = argv[++index];
        else if (argument == "--after" && more) options.after = argv[++index];
        else if (argument == "--images" && more) options.images = argv[++index];
        else if (argument == "--frame" && more) {
            if (!readNumber(argv[++index], options.frame.emplace())) return std::nullopt;
        } else if (argument == "--ratio" && more) {
            if (!readNumber(argv[++index], options.ratio) || !(options.ratio > 1.0f)) return std::nullopt;
        } else if (argument == "--limit" && more) {
            if (!readNumber(argv[++index], options.limit)) return std::nullopt;
        } else if (argument.starts_with("-") || !options.record.empty()) return std::nullopt;
        else options.record = argument;
    }
    if (options.record.empty() || options.capture.empty() || (!options.after.empty() && options.frame)) return std::nullopt;
    return options;
}

enum class Verdict : std::uint8_t { Alike, Differs, Overwritten, Unread };

constexpr std::array<const char*, 4> VerdictNames{"alike", "differs", "overwritten", "unread"};

struct ByIndex {
    bool operator()(const RecordedPass* left, const RecordedPass* right) const { return left->index < right->index; }
};

struct Result {
    std::string name;
    SlotSource source;
    std::vector<const RecordedPass*> writers;
    MemoryPiece extent;
    double kept = 1.0;
    Verdict verdict = Verdict::Alike;
    Both<SlotState> states;
    std::vector<Finding> findings;
    AgcDriver::ViewDifference view;
    AgcDriver::WordsApart words;
};

enum class Origin : std::uint8_t { Differs, Behind, Gone, Cpu, Older, Alike };

constexpr std::array<const char*, 6> OriginNames{"differs", "behind", "gone", "cpu", "older", "alike"};

struct Thing {
    SlotSource source;
    MemoryPiece extent;
};

struct Read {
    const std::string* name = nullptr;
    const Thing* thing = nullptr;
    std::optional<std::size_t> writer;
    Origin origin = Origin::Older;
};

struct ShownRead {
    Read read;
    const RecordedPass* pass = nullptr;
    SlotState state;
    bool empty = false;
};

struct Trace {
    std::set<const RecordedPass*, ByIndex> gone;
    std::vector<ShownRead> reads;
    std::array<std::size_t, OriginNames.size()> origins{};
    std::size_t empty = 0;
};

class Comparison {
public:
    explicit Comparison(const Options& options) : options(options), recording(std::make_shared<const Recording>(options.record, options.capture)) {
        const auto& content = options.after.empty() ? options.record : options.after;
        for (auto& side : sides) side = std::make_unique<CaptureSide>(recording, content, ResultDetail);
        sides[0]->ApplyDepthPlanes();
        stepped = std::ranges::all_of(recording->passes.Passes(), [](const RecordedPass& pass) { return pass.kind == "cpu" || (pass.contentBefore && pass.contentAfter); });
        readings = std::make_unique<CaptureSide>(recording, stepped ? options.record : content, ReadDetail);
        if (!options.images.empty()) std::filesystem::create_directories(options.images);
    }

    bool Run() {
        selectPasses();
        collectResults();
        std::size_t compared = 0;
        for (auto& result : results) {
            if (compared++ % ResultsPerNote == 0) std::fprintf(stderr, "agc_live_compare: compared %zu of %zu results\n", compared - 1, results.size());
            compare(result);
        }
        findPassesBehind();
        std::size_t listed = 0, notListed = 0, introduced = 0, inherited = 0;
        std::string first;
        for (const auto& result : results) {
            ++verdicts[static_cast<std::size_t>(result.verdict)];
            if (result.verdict != Verdict::Differs) {
                if (options.all) printShort(result);
                continue;
            }
            const bool inherits = std::ranges::any_of(result.writers, [&](const RecordedPass* writer) { return inheriting.contains(writer->index); });
            ++(inherits ? inherited : introduced);
            if (inherits && !options.all) continue;
            if (!inherits && first.empty()) first = result.writers.back()->id;
            if (listed == options.limit) {
                ++notListed;
                continue;
            }
            ++listed;
            print(result, inherits);
        }
        printUnrecorded();
        const auto count = [&](Verdict verdict) { return verdicts[static_cast<std::size_t>(verdict)]; };
        std::printf("{\"kind\":\"summary\",\"passes\":%zu,\"results\":%zu,\"alike\":%zu,\"introduces\":%zu,\"inherits\":%zu,\"overwritten\":%zu,\"unread\":%zu,\"not_listed\":%zu,\"first\":%s}\n", passes.size(), results.size(), count(Verdict::Alike), introduced, inherited, count(Verdict::Overwritten), count(Verdict::Unread), notListed, JsonQuoted(first).c_str());
        std::fflush(stdout);
        return count(Verdict::Differs) == 0;
    }

private:
    void selectPasses() {
        const auto& entries = recording->passes.Passes();
        for (const auto& pass : entries) {
            if (options.frame && pass.frame != *options.frame) continue;
            firstEntry = std::min(firstEntry, pass.index);
            for (const auto& page : pass.pages) lastWriters[page.address] = pass.index;
            if (pass.kind != "cpu") passes.push_back(&pass);
        }
        if (passes.empty()) throw std::runtime_error(options.record.string() + " holds no such pass");
        if (!options.after.empty()) {
            const AgcDriver::PassRecord whole(options.after);
            const auto replay = std::ranges::find(whole.Passes(), "replay", &RecordedPass::kind);
            if (replay == whole.Passes().end() || !replay->contentAfter) throw std::runtime_error(options.after.string() + " is not a record made with --pass-size replay --pass-content all");
            moments = {Moment{0, 0}, Moment{entries.size(), *replay->contentAfter}};
            return;
        }
        if (!passes.front()->contentBefore || !passes.back()->contentAfter) throw std::runtime_error(options.record.string() + " holds no content; make it with --pass-content all or name a record with --after");
        const bool fromSnapshot = options.frame.value_or(0) == 0;
        moments = {Moment{fromSnapshot ? 0 : passes.front()->index, fromSnapshot ? 0 : *passes.front()->contentBefore}, Moment{passes.back()->index + 1, *passes.back()->contentAfter}};
    }

    void collectResults() {
        std::unordered_map<std::string, std::size_t> known;
        for (const auto* const pass : passes) {
            SlotCollector collector(true);
            if (pass->kind == "draw") {
                const auto targets = AgcDriver::DecodeTargets(pass->targets);
                collector.Targets(targets.surfaces, targets.surfaces);
                verdicts[static_cast<std::size_t>(Verdict::Unread)] += targets.skipped.size();
            }
            for (const auto& work : recording->inputs.Of(pass->id)) collector.Work(work, work);
            std::vector<SlotSource> sources;
            for (auto& slot : collector.Take()) {
                sources.push_back(slot.sources[0]);
                if (!sides[0]->Changes(*pass, slot.sources[0])) continue;
                const auto [found, added] = known.try_emplace(AgcDriver::KeyOf(slot.sources[0]), results.size());
                if (added) results.push_back({std::move(slot.name), slot.sources[0], {}, sides[0]->Extent(slot.sources[0])});
                results[found->second].writers.push_back(pass);
            }
            auto others = sides[0]->OtherPages(*pass, sources);
            std::erase_if(others, [&](std::uint64_t page) { return lastWriters.at(page) != pass->index; });
            if (!others.empty()) results.push_back({std::string(OtherMemory), std::move(others), {pass}, {}});
        }
        std::ranges::stable_sort(results, {}, [](const Result& result) { return result.writers.back()->index; });
        for (std::size_t index = 0; index < results.size(); ++index) {
            for (const auto* const writer : results[index].writers) writtenBy[writer->index].push_back(index);
        }
    }

    double keptShare(const Result& result) const {
        std::map<std::uint64_t, bool> kept;
        for (const auto* const writer : result.writers) {
            const auto end = result.extent.address + result.extent.bytes;
            for (auto page = std::ranges::lower_bound(writer->pages, result.extent.address / PageBytes * PageBytes, {}, &AgcDriver::RecordedPage::address); page != writer->pages.end() && page->address < end; ++page) {
                auto& last = kept[page->address];
                last = last || lastWriters.at(page->address) == writer->index;
            }
        }
        const auto count = std::ranges::count_if(kept, [](const auto& page) { return page.second; });
        return kept.empty() ? 0.0 : static_cast<double>(count) / static_cast<double>(kept.size());
    }

    void compare(Result& result) {
        if (!std::holds_alternative<PageList>(result.source)) result.kept = keptShare(result);
        if (result.kept < LeastKept) {
            result.verdict = Verdict::Overwritten;
            return;
        }
        auto second = std::async(std::launch::async, [&] { return sides[1]->State(result.source, moments[1]); });
        result.states[0] = sides[0]->State(result.source, moments[0]);
        result.states[1] = second.get();
        const auto& [live, replay] = result.states;
        if (live.surface != nullptr && replay.surface != nullptr) {
            result.findings = AgcDriver::CompareSummaries(*live.surface, *replay.surface);
            result.view = AgcDriver::CompareViews(*live.surface, *replay.surface, options.ratio);
        } else if (live.words != nullptr && replay.words != nullptr) {
            result.findings = AgcDriver::CompareSummaries(*live.words, *replay.words);
            compareWords(result);
        } else {
            result.verdict = Verdict::Unread;
            return;
        }
        const bool apart = result.view.share >= LeastCells || static_cast<double>(result.words.apart) > LeastWordsApart * static_cast<double>(result.words.words);
        result.verdict = apart || !result.findings.empty() ? Verdict::Differs : Verdict::Alike;
    }

    void compareWords(Result& result) {
        const Both<AgcDriver::ReadMemory> readers{sides[0]->ReaderAt(moments[0].group), sides[1]->ReaderAt(moments[1].group)};
        const auto add = [&](std::uint64_t address, std::uint64_t bytes) {
            const auto first = readers[0](address, static_cast<std::size_t>(bytes));
            const auto second = readers[1](address, static_cast<std::size_t>(bytes));
            if (first && second) result.words.Add(*first, *second, options.ratio);
        };
        if (const auto* const pages = std::get_if<PageList>(&result.source)) {
            const auto shown = std::min(pages->size(), MostPages);
            for (std::size_t index = 0; index < shown; ++index) add((*pages)[index * pages->size() / shown], PageBytes);
            return;
        }
        for (const auto& piece : AgcDriver::PiecesOf(result.states[0].bytes)) add(result.states[0].address + piece.offset, piece.bytes);
    }

    std::vector<const Result*> madeBy(const RecordedPass& writer, const MemoryPiece& extent) const {
        std::vector<const Result*> made;
        const auto found = writtenBy.find(writer.index);
        if (found == writtenBy.end()) return made;
        const auto end = extent.address + extent.bytes;
        for (const auto index : found->second) {
            const auto& result = results[index];
            if (const auto* const pages = std::get_if<PageList>(&result.source)) {
                const auto page = std::ranges::lower_bound(*pages, extent.address / PageBytes * PageBytes);
                if (page != pages->end() && *page < end) made.push_back(&result);
                continue;
            }
            const auto first = std::max(extent.address, result.extent.address);
            const auto last = std::min(end, result.extent.address + result.extent.bytes);
            if (first < last && CaptureSide::ChangesPages(writer, {first, last - first})) made.push_back(&result);
        }
        return made;
    }

    std::vector<const RecordedPass*> makersOf(const Read& read) const {
        const auto& writer = recording->passes.Passes()[*read.writer];
        std::vector<const RecordedPass*> makers{&writer};
        for (const auto* const result : madeBy(writer, read.thing->extent)) {
            for (const auto* const other : result->writers) {
                if (other->index < writer.index) makers.push_back(other);
            }
        }
        return makers;
    }

    Origin originOf(const Read& read) const {
        if (!read.writer || *read.writer < firstEntry) return Origin::Older;
        const auto& writer = recording->passes.Passes()[*read.writer];
        if (writer.kind == "cpu") return Origin::Cpu;
        const auto made = madeBy(writer, read.thing->extent);
        const auto stays = [&](const Result* result, Verdict verdict) { return result->verdict == verdict && result->writers.back() == &writer; };
        if (std::ranges::any_of(made, [&](const Result* result) { return stays(result, Verdict::Differs); })) return Origin::Differs;
        if (!made.empty() && std::ranges::all_of(made, [&](const Result* result) { return stays(result, Verdict::Alike); })) return Origin::Alike;
        return std::ranges::any_of(makersOf(read), [&](const RecordedPass* maker) { return behind.contains(maker->index); }) ? Origin::Behind : Origin::Gone;
    }

    const Thing& thingOf(const SlotSource& source) {
        const auto [found, added] = things.try_emplace(AgcDriver::KeyOf(source));
        if (added) found->second = {source, readings->Extent(source)};
        return found->second;
    }

    std::vector<Read> readsOf(const RecordedPass& pass) {
        SlotCollector collector(false);
        for (const auto& work : recording->inputs.Of(pass.id)) collector.Work(work, work);
        std::vector<Read> reads;
        for (auto& slot : collector.Take()) {
            const auto& thing = thingOf(slot.sources[0]);
            Read read{&*names.insert(std::move(slot.name)).first, &thing, readings->Writer(thing.extent, pass.index)};
            read.origin = originOf(read);
            reads.push_back(read);
        }
        return reads;
    }

    void findPassesBehind() {
        for (const auto* const pass : passes) {
            const auto found = writtenBy.find(pass->index);
            const bool differs = found != writtenBy.end() && std::ranges::any_of(found->second, [&](std::size_t index) { return results[index].verdict == Verdict::Differs && results[index].writers.back() == pass; });
            const auto& known = reads[pass->index] = readsOf(*pass);
            if (std::ranges::any_of(known, [](const Read& read) { return read.origin == Origin::Differs || read.origin == Origin::Behind; })) inheriting.insert(pass->index);
            if (differs || inheriting.contains(pass->index)) behind.insert(pass->index);
        }
    }

    ShownRead show(const Read& read, const RecordedPass& pass) {
        ShownRead shown{read, &pass, {}, false};
        if (stepped || read.origin == Origin::Older) {
            shown.state = readings->State(read.thing->source, stepped ? CaptureSide::Before(pass) : Moment{});
            shown.empty = (shown.state.surface != nullptr && shown.state.surface->zeros == 1.0) || (shown.state.words != nullptr && shown.state.words->zeros == shown.state.words->words);
        } else {
            shown.state = readings->Shape(read.thing->source);
        }
        return shown;
    }

    Trace trace(const Result& result, bool throughGone) {
        Trace trace;
        std::set<std::pair<const Thing*, std::optional<std::size_t>>> known;
        std::vector<const RecordedPass*> open(result.writers.rbegin(), result.writers.rend());
        std::set<std::size_t> visited;
        for (const auto* const writer : result.writers) visited.insert(writer->index);
        for (std::size_t next = 0; next < open.size(); ++next) {
            const auto& pass = *open[next];
            for (const auto& read : reads.at(pass.index)) {
                if (!known.emplace(read.thing, read.writer).second) continue;
                ++trace.origins[static_cast<std::size_t>(read.origin)];
                trace.reads.push_back(show(read, pass));
                trace.empty += trace.reads.back().empty ? 1 : 0;
                if (!throughGone || read.origin != Origin::Gone) continue;
                for (const auto* const maker : makersOf(read)) {
                    if (!visited.insert(maker->index).second) continue;
                    trace.gone.insert(maker);
                    open.push_back(maker);
                }
            }
        }
        std::ranges::stable_sort(trace.reads, {}, [](const ShownRead& shown) { return shown.read.origin > Origin::Behind && shown.empty ? std::pair(Origin::Behind, true) : std::pair(shown.read.origin, false); });
        return trace;
    }

    std::string describe(const ShownRead& shown, const RecordedPass& last) const {
        const auto& read = shown.read;
        std::string text = "{\"name\":" + JsonQuoted(*read.name) + ",\"is\":\"" + OriginNames[static_cast<std::size_t>(read.origin)] + "\"";
        if (shown.pass != &last) text += ",\"in\":" + JsonQuoted(shown.pass->id);
        text += ",\"written_by\":" + (read.writer ? JsonQuoted(recording->passes.Passes()[*read.writer].id) : "null");
        if (shown.empty) text += ",\"empty\":true";
        return text + ",\"holds\":" + JsonState(shown.state) + "}";
    }

    static std::string describe(const Finding& finding) {
        return "{\"is\":" + JsonQuoted(finding.name) + ",\"in\":\"" + SideNames[finding.inSecond ? 1 : 0] + "\",\"share\":" + JsonReal(finding.share) + "}";
    }

    static std::string describe(const Result& result, std::string_view role) {
        const auto& last = *result.writers.back();
        std::set<std::string> programs;
        std::uint64_t work = 0, skipped = 0;
        for (const auto* const writer : result.writers) {
            programs.insert(writer->programs.begin(), writer->programs.end());
            work += writer->work;
            skipped += writer->skipped;
        }
        return "{\"kind\":\"result\",\"pass\":" + JsonQuoted(last.id) + ",\"name\":" + JsonQuoted(result.name) + ",\"role\":" + JsonQuoted(role) + ",\"does\":" + JsonQuoted(last.kind) +
               ",\"writers\":" + std::to_string(result.writers.size()) + ",\"first_writer\":" + JsonQuoted(result.writers.front()->id) + ",\"work\":" + std::to_string(work) + ",\"skipped\":" + std::to_string(skipped) + "," + JsonPrograms(programs) + ",\"kept\":" + JsonReal(result.kept);
    }

    void printShort(const Result& result) {
        const bool compared = result.verdict == Verdict::Alike;
        std::printf("%s,\"live\":%s,\"replay\":%s}\n", describe(result, VerdictNames[static_cast<std::size_t>(result.verdict)]).c_str(), JsonState(compared ? result.states[0] : sides[0]->Shape(result.source)).c_str(), JsonState(compared ? result.states[1] : SlotState{.null = true}).c_str());
    }

    void print(const Result& result, bool inherits) {
        const auto& last = *result.writers.back();
        auto line = describe(result, inherits ? "inherits" : "introduces");
        if (result.states[0].surface != nullptr) {
            const auto shown = [&](const std::array<double, 4>& means) { return JsonList(std::span(means).first(result.states[0].surface->channels), JsonReal); };
            line += ",\"share\":" + JsonReal(result.view.share) + ",\"brighter_in_replay\":" + JsonReal(result.view.brighterInSecond) + ",\"box\":" + JsonList(result.view.box, JsonReal) + ",\"mean_there\":{\"live\":" + shown(result.view.means[0]) + ",\"replay\":" + shown(result.view.means[1]) + "}";
        } else {
            line += ",\"words\":" + JsonCounts({result.words.words, result.words.changed, result.words.apart});
        }
        line += ",\"findings\":" + JsonList(result.findings, [](const Finding& finding) { return describe(finding); }) + ",\"live\":" + JsonState(result.states[0]) + ",\"replay\":" + JsonState(result.states[1]);
        const auto traced = trace(result, !inherits);
        line += ",\"gone\":" + listPasses(traced.gone) + ",\"read_count\":{";
        for (std::size_t origin = 0; origin < OriginNames.size(); ++origin) line += JsonQuoted(OriginNames[origin]) + ":" + std::to_string(traced.origins[origin]) + ",";
        line += "\"empty\":" + std::to_string(traced.empty) + "},\"reads\":" + JsonList(std::span(traced.reads).first(std::min(traced.reads.size(), ListedReads)), [&](const ShownRead& shown) { return describe(shown, last); });
        if (const auto picture = pictureOf(result); !picture.empty()) line += ",\"image\":" + JsonQuoted(picture);
        std::printf("%s}\n", line.c_str());
        std::fflush(stdout);
    }

    template <class List>
    static std::string listPasses(const List& list) {
        const std::vector<const RecordedPass*> all(list.begin(), list.end());
        return "{\"count\":" + std::to_string(all.size()) + ",\"last\":" + JsonList(std::span(all).last(std::min(all.size(), ListedPasses)), [](const RecordedPass* pass) { return JsonQuoted(pass->id); }) + "}";
    }

    void printUnrecorded() {
        for (const auto& chunk : recording->capture.Chunks()) {
            if (!chunk.UnreadAtStart()) continue;
            const auto end = chunk.address + chunk.bytes;
            const auto overlaps = [&](std::uint64_t address, std::uint64_t bytes) { return address < end && chunk.address < address + bytes; };
            std::set<std::string> names;
            std::vector<const RecordedPass*> readers;
            std::size_t pointers = 0;
            for (const auto* const pass : passes) {
                const auto works = recording->inputs.Of(pass->id);
                SlotCollector collector(false);
                bool reads = false, raw = false;
                for (const auto& work : works) {
                    collector.Work(work, work);
                    raw = raw || std::ranges::any_of(work.sets, [](const AgcDriver::BindingSet* set) { return set->raw.read || set->raw.atomic; });
                    if (std::ranges::none_of(work.walked, [&](const auto& walked) { return overlaps(walked.first, walked.second); })) continue;
                    names.insert("descriptors");
                    reads = true;
                }
                for (const auto& slot : collector.Take()) {
                    const auto extent = readings->Extent(slot.sources[0]);
                    if (!overlaps(extent.address, extent.bytes)) continue;
                    names.insert(slot.name);
                    reads = true;
                }
                if (reads) readers.push_back(pass);
                pointers += raw ? 1 : 0;
            }
            std::printf("{\"kind\":\"unrecorded\",\"address\":%llu,\"bytes\":%llu,\"read_as\":%s,\"readers\":%s,\"first_reader\":%s,\"passes_with_raw_pointers\":%zu}\n", static_cast<unsigned long long>(chunk.address), static_cast<unsigned long long>(chunk.bytes),
                        JsonList(names, JsonQuoted).c_str(), listPasses(readers).c_str(), readers.empty() ? "null" : JsonQuoted(readers.front()->id).c_str(), pointers);
        }
    }

    std::string pictureOf(const Result& result) {
        if (options.images.empty() || result.states[0].surface == nullptr) return {};
        const auto size = AgcDriver::PictureSize(result.states[0]);
        Both<AgcDriver::GridTexels> texels;
        for (std::size_t side = 0; side < sides.size(); ++side) {
            auto picture = sides[side]->Picture(result.source, moments[side], size.columns, size.rows);
            if (!picture) return {};
            texels[side] = std::move(*picture);
        }
        auto name = result.writers.back()->id + "-" + result.name + ".bmp";
        std::ranges::replace(name, ' ', '-');
        AgcDriver::WriteSideBySide(options.images / name, size, result.states[0].surface->channels, texels);
        return name;
    }

    const Options& options;
    std::shared_ptr<const Recording> recording;
    Both<std::unique_ptr<CaptureSide>> sides;
    std::unique_ptr<CaptureSide> readings;
    bool stepped = false;
    Both<Moment> moments;
    std::vector<const RecordedPass*> passes;
    std::size_t firstEntry = std::numeric_limits<std::size_t>::max();
    std::unordered_map<std::uint64_t, std::size_t> lastWriters;
    std::vector<Result> results;
    std::unordered_map<std::size_t, std::vector<std::size_t>> writtenBy;
    std::unordered_map<std::string, Thing> things;
    std::unordered_set<std::string> names;
    std::unordered_map<std::size_t, std::vector<Read>> reads;
    std::set<std::size_t> inheriting;
    std::set<std::size_t> behind;
    std::array<std::size_t, 4> verdicts{};
};

}

int main(int argc, char** argv) {
    const auto options = parse(argc, argv);
    if (!options) return usage();
    try {
        return Comparison(*options).Run() ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_live_compare: %s\n", error.what());
    }
    return 2;
}
