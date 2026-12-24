#include "CaptureSlots.hpp"
#include "ComparisonReport.hpp"
#include "FrameAlignment.hpp"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <exception>
#include <future>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace {

using AgcDriver::AlignedPair;
using AgcDriver::CaptureSide;
using AgcDriver::ComparedSlot;
using AgcDriver::Finding;
using AgcDriver::JsonCounts;
using AgcDriver::JsonList;
using AgcDriver::JsonPrograms;
using AgcDriver::JsonQuoted;
using AgcDriver::JsonReal;
using AgcDriver::JsonState;
using AgcDriver::Moment;
using AgcDriver::RecordedPass;
using AgcDriver::RecordedSubmission;
using AgcDriver::RecordedWork;
using AgcDriver::Slot;
using AgcDriver::SlotCollector;
using AgcDriver::SlotSource;
using AgcDriver::SlotState;

template <class Value>
using Both = std::array<Value, 2>;

constexpr Both<const char*> SideNames{"a", "b"};
constexpr std::string_view OtherMemory = "other memory";
constexpr std::size_t ListedReads = 32;
constexpr std::size_t PassesPerNote = 200;

struct Options {
    Both<std::filesystem::path> records;
    Both<std::filesystem::path> captures;
    Both<std::uint64_t> frames{};
    std::filesystem::path images;
    std::size_t limit = 20;
    bool all = false;
};

int usage() {
    std::fprintf(stderr, "usage: agc_frame_compare <record a> <record b> --capture-a <directory> --capture-b <directory>\n"
                         "       [--frame-a <n>] [--frame-b <n>] [--images <directory>] [--limit <n>] [--all]\n"
                         "  compares a frame of two captures, made in different runs of one title, and prints one JSON line for each pass\n"
                         "  whose results differ in kind (empty, dark, flat, not a number) while no pass before it handed it the difference,\n"
                         "  then the passes that only one frame has, then a summary; exits 1 when a pass differs\n"
                         "  <record>     made of each capture with agc_frame_replay --passes <directory> --pass-content all\n"
                         "  --capture-*  the capture each record replayed\n"
                         "  --frame-*    the frame of each record (0)\n"
                         "  --images     writes the differing results of the listed passes as <pass a>-<result>.bmp, a beside b\n"
                         "  --limit <n>  lists the first n passes (20)\n"
                         "  --all        also lists the passes that only read what an earlier one made different\n");
    return 2;
}

template <class Value>
bool readNumber(const std::string& text, Value& value) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}

std::optional<Options> parse(int argc, char** argv) {
    Options options;
    std::size_t records = 0;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        const bool more = index + 1 < argc;
        if (argument == "--all") options.all = true;
        else if (argument == "--capture-a" && more) options.captures[0] = argv[++index];
        else if (argument == "--capture-b" && more) options.captures[1] = argv[++index];
        else if (argument == "--images" && more) options.images = argv[++index];
        else if (argument == "--frame-a" && more) {
            if (!readNumber(argv[++index], options.frames[0])) return std::nullopt;
        } else if (argument == "--frame-b" && more) {
            if (!readNumber(argv[++index], options.frames[1])) return std::nullopt;
        } else if (argument == "--limit" && more) {
            if (!readNumber(argv[++index], options.limit)) return std::nullopt;
        } else if (argument.starts_with("-") || records == options.records.size()) return std::nullopt;
        else options.records[records++] = argument;
    }
    if (records != options.records.size() || options.captures[0].empty() || options.captures[1].empty()) return std::nullopt;
    return options;
}

std::string describe(const Finding& finding) {
    return "{\"is\":" + JsonQuoted(finding.name) + ",\"in\":\"" + SideNames[finding.inSecond ? 1 : 0] + "\",\"share\":" + JsonReal(finding.share) + "}";
}

struct PassPair {
    Both<const RecordedPass*> passes;
    std::vector<AlignedPair> work;
};

struct DifferingPass {
    const PassPair* pair;
    std::vector<ComparedSlot> results;
};

enum class Origin : std::uint8_t { Before, Cpu, Alike, Differing, Unmatched };

enum class Role : std::uint8_t { Introduces, Outside, OtherPass, Inherits };

constexpr std::array<const char*, 4> RoleNames{"introduces", "outside", "other_pass", "inherits"};

class Comparison {
public:
    explicit Comparison(const Options& options) : options(options) {
        auto second = std::async(std::launch::async, [&] { return std::make_unique<CaptureSide>(options.records[1], options.captures[1]); });
        sides[0] = std::make_unique<CaptureSide>(options.records[0], options.captures[0]);
        sides[1] = second.get();
        if (!options.images.empty()) std::filesystem::create_directories(options.images);
    }

    bool Run() {
        align();
        std::vector<DifferingPass> differ;
        for (const auto& pair : pairs) {
            if (compared++ % PassesPerNote == 0) std::fprintf(stderr, "agc_frame_compare: compared %zu of %zu passes, %zu differ\n", compared - 1, pairs.size(), differ.size());
            auto results = findingsOf(outputsOf(pair), momentsOf(pair, CaptureSide::After), true);
            if (results.empty()) continue;
            for (std::size_t side = 0; side < sides.size(); ++side) differing[side].insert(pair.passes[side]->index);
            differ.push_back({&pair, std::move(results)});
        }
        std::size_t listed = 0, notListed = 0;
        std::string first;
        for (const auto& pass : differ) {
            if (listed == options.limit) {
                ++notListed;
                continue;
            }
            const auto [role, reads] = trace(pass);
            ++roles[static_cast<std::size_t>(role)];
            if (role != Role::Inherits && first.empty()) first = pass.pair->passes[0]->id;
            if (role == Role::Inherits && !options.all) continue;
            ++listed;
            print(pass, role, reads);
        }
        for (std::size_t side = 0; side < sides.size(); ++side) {
            for (const auto& submission : submissions[side]) printUnmatched(side, submission);
        }
        std::string counted;
        for (std::size_t role = 0; role < roles.size(); ++role) counted += ",\"" + std::string(RoleNames[role]) + "\":" + std::to_string(roles[role]);
        std::printf("{\"kind\":\"summary\",\"compared\":%zu,\"alike\":%zu%s,\"not_listed\":%zu,\"only_in\":%s,\"results\":%zu,\"unread\":%zu,\"first\":%s}\n", pairs.size(), pairs.size() - differ.size(), counted.c_str(), notListed, JsonCounts({unmatched[0], unmatched[1]}).c_str(), resultCount, unreadCount, JsonQuoted(first).c_str());
        std::fflush(stdout);
        return differ.empty();
    }

private:
    static Both<Moment> momentsOf(const PassPair& pair, Moment (*at)(const RecordedPass&)) { return {at(*pair.passes[0]), at(*pair.passes[1])}; }

    void align() {
        for (std::size_t side = 0; side < sides.size(); ++side) {
            submissions[side] = AgcDriver::SubmissionsOf(sides[side]->Record(), options.frames[side]);
            if (submissions[side].empty()) throw std::runtime_error("record " + std::string(SideNames[side]) + " holds no pass of frame " + std::to_string(options.frames[side]));
        }
        const auto aligned = AgcDriver::AlignFrames(submissions[0], sides[0]->Inputs(), submissions[1], sides[1]->Inputs());
        for (const auto& submission : aligned) {
            for (const auto& [left, right] : submission.passes) addPair({submission.first->passes[left], submission.second->passes[right]});
        }
        std::ranges::sort(pairs, {}, [](const PassPair& pair) { return pair.passes[0]->index; });
        const auto text = JsonList(aligned, [](const AgcDriver::AlignedSubmission& submission) {
            return "{\"a\":" + JsonQuoted(submission.first->id) + ",\"b\":" + JsonQuoted(submission.second->id) + ",\"passes\":" + JsonCounts({submission.first->passes.size(), submission.second->passes.size(), submission.passes.size()}) + ",\"likeness\":" + JsonReal(submission.likeness) + "}";
        });
        std::printf("{\"kind\":\"alignment\",\"submissions\":%s,\"only_in\":%s}\n", text.c_str(), JsonCounts({submissions[0].size() - aligned.size(), submissions[1].size() - aligned.size()}).c_str());
    }

    void addPair(const Both<const RecordedPass*>& passes) {
        for (std::size_t side = 0; side < sides.size(); ++side) {
            if (!passes[side]->contentBefore || !passes[side]->contentAfter) throw std::runtime_error("pass " + passes[side]->id + " of record " + SideNames[side] + " has no content; make the record with --pass-content all");
            matched[side].insert(passes[side]->index);
        }
        pairs.push_back({passes, AgcDriver::AlignWork(sides[0]->Inputs().Of(passes[0]->id), sides[1]->Inputs().Of(passes[1]->id))});
    }

    std::vector<Slot> outputsOf(const PassPair& pair) {
        SlotCollector collector(true);
        if (pair.passes[0]->kind == "draw") {
            const Both<AgcDriver::BoundTargets> targets{AgcDriver::DecodeTargets(pair.passes[0]->targets), AgcDriver::DecodeTargets(pair.passes[1]->targets)};
            collector.Targets(targets[0].surfaces, targets[1].surfaces);
            resultCount += targets[0].skipped.size();
            unreadCount += targets[0].skipped.size();
        }
        collect(pair, collector);
        auto slots = collector.Take();
        Both<AgcDriver::PageList> others;
        for (std::size_t side = 0; side < sides.size(); ++side) {
            std::vector<SlotSource> known;
            for (const auto& slot : slots) known.push_back(slot.sources[side]);
            others[side] = sides[side]->OtherPages(*pair.passes[side], known);
        }
        std::erase_if(slots, [&](const Slot& slot) { return !sides[0]->Changes(*pair.passes[0], slot.sources[0]) && !sides[1]->Changes(*pair.passes[1], slot.sources[1]); });
        if (!others[0].empty() && !others[1].empty()) slots.push_back({std::string(OtherMemory), {std::move(others[0]), std::move(others[1])}});
        return slots;
    }

    void collect(const PassPair& pair, SlotCollector& collector) const {
        eachWork(pair, [&](const RecordedWork& first, const RecordedWork& second) { collector.Work(first, second); });
    }

    template <class Visit>
    void eachWork(const PassPair& pair, const Visit& visit) const {
        const auto first = sides[0]->Inputs().Of(pair.passes[0]->id);
        const auto second = sides[1]->Inputs().Of(pair.passes[1]->id);
        for (const auto& [left, right] : pair.work) visit(first[left], second[right]);
    }

    std::vector<ComparedSlot> findingsOf(const std::vector<Slot>& slots, const Both<Moment>& moments, bool results) {
        std::vector<ComparedSlot> found;
        for (const auto& slot : slots) {
            auto second = std::async(std::launch::async, [&] { return sides[1]->State(slot.sources[1], moments[1]); });
            Both<SlotState> states{sides[0]->State(slot.sources[0], moments[0]), second.get()};
            resultCount += results ? 1 : 0;
            unreadCount += results && (states[0].Unread() || states[1].Unread()) ? 1 : 0;
            auto findings = AgcDriver::CompareStates(slot, states[0], states[1]);
            if (!findings.empty()) found.push_back({slot, std::move(states), std::move(findings)});
        }
        return found;
    }

    Origin originOf(std::size_t side, const SlotState& state) const {
        if (!state.writer) return Origin::Before;
        const auto& writer = sides[side]->Record().Passes()[*state.writer];
        if (writer.frame != options.frames[side]) return Origin::Before;
        if (writer.kind == "cpu") return Origin::Cpu;
        if (differing[side].contains(writer.index)) return Origin::Differing;
        return matched[side].contains(writer.index) ? Origin::Alike : Origin::Unmatched;
    }

    Role roleOf(const std::vector<ComparedSlot>& reads) const {
        std::set<Origin> origins;
        for (const auto& read : reads) {
            for (std::size_t side = 0; side < sides.size(); ++side) origins.insert(originOf(side, read.states[side]));
        }
        if (origins.contains(Origin::Differing)) return Role::Inherits;
        if (origins.contains(Origin::Unmatched)) return Role::OtherPass;
        return origins.empty() || origins.contains(Origin::Alike) ? Role::Introduces : Role::Outside;
    }

    std::pair<Role, std::vector<ComparedSlot>> trace(const DifferingPass& pass) {
        const auto before = momentsOf(*pass.pair, CaptureSide::Before);
        std::vector<Slot> earlier;
        for (const auto& result : pass.results) {
            if (result.slot.name == OtherMemory) continue;
            earlier.push_back(result.slot);
            earlier.back().name += " before";
        }
        auto reads = findingsOf(earlier, before, false);
        if (roleOf(reads) == Role::Inherits && !options.all) return {Role::Inherits, std::move(reads)};
        SlotCollector collector(false);
        collect(*pass.pair, collector);
        auto bound = findingsOf(collector.Take(), before, false);
        std::ranges::move(bound, std::back_inserter(reads));
        const auto role = roleOf(reads);
        return {role, std::move(reads)};
    }

    std::string describeOrigin(std::size_t side, const SlotState& state) const {
        const auto origin = originOf(side, state);
        if (origin == Origin::Before) return "null";
        constexpr std::array<const char*, 5> Names{"before", "cpu", "alike", "differs", "unmatched"};
        return "{\"pass\":" + JsonQuoted(sides[side]->Record().Passes()[*state.writer].id) + ",\"is\":\"" + Names[static_cast<std::size_t>(origin)] + "\"}";
    }

    std::string describe(const ComparedSlot& compared, bool read) const {
        std::string text = "{\"name\":" + JsonQuoted(compared.slot.name) + ",\"findings\":" + JsonList(compared.findings, [](const Finding& finding) { return ::describe(finding); }) + ",\"a\":" + JsonState(compared.states[0]) + ",\"b\":" + JsonState(compared.states[1]);
        if (read) text += ",\"written_by\":[" + describeOrigin(0, compared.states[0]) + "," + describeOrigin(1, compared.states[1]) + "]";
        return text + "}";
    }

    std::string describeConstants(const PassPair& pair) const {
        std::uint64_t words = 0;
        Both<std::uint64_t> zeros{}, notNumbers{}, tables{}, nullImages{};
        const auto notNumber = [](std::uint32_t word) { return (word & 0x7fffffffu) > 0x7f800000u && word != 0xffffffffu; };
        eachWork(pair, [&](const RecordedWork& first, const RecordedWork& second) {
            for (std::size_t index = 0; index < std::min(first.sets.size(), second.sets.size()); ++index) {
                const Both<const AgcDriver::BindingSet*> sets{first.sets[index], second.sets[index]};
                for (std::size_t word = 0; word < std::min(sets[0]->constants.size(), sets[1]->constants.size()); ++word) {
                    const Both<std::uint32_t> values{sets[0]->constants[word], sets[1]->constants[word]};
                    ++words;
                    for (std::size_t side = 0; side < sides.size(); ++side) {
                        zeros[side] += values[side] == 0 && values[1 - side] != 0 ? 1 : 0;
                        notNumbers[side] += notNumber(values[side]) && !notNumber(values[1 - side]) ? 1 : 0;
                    }
                }
                for (std::size_t side = 0; side < sides.size(); ++side) {
                    for (const auto& table : sets[side]->tables) {
                        const auto* const images = sides[side]->Inputs().Images(table);
                        if (images == nullptr) continue;
                        tables[side] += images->size();
                        nullImages[side] += static_cast<std::uint64_t>(std::ranges::count_if(*images, [](const auto& image) { return image[0] == 0 && (image[1] & 0xffu) == 0; }));
                    }
                }
            }
        });
        return "\"constants\":{\"words\":" + std::to_string(words) + ",\"zero_only_in\":" + JsonCounts({zeros[0], zeros[1]}) + ",\"not_number_only_in\":" + JsonCounts({notNumbers[0], notNumbers[1]}) + "},\"table_images\":" + JsonCounts({tables[0], tables[1]}) + ",\"null_table_images\":" + JsonCounts({nullImages[0], nullImages[1]});
    }

    std::string describeUnmatchedWork(const PassPair& pair) const {
        std::string text;
        for (std::size_t side = 0; side < sides.size(); ++side) {
            const auto work = sides[side]->Inputs().Of(pair.passes[side]->id);
            std::vector<bool> known(work.size());
            for (const auto& both : pair.work) known[side == 0 ? both.first : both.second] = true;
            std::set<std::string> programs;
            std::size_t count = 0;
            for (std::size_t index = 0; index < work.size(); ++index) {
                if (known[index]) continue;
                ++count;
                for (const auto& [stage, hash] : work[index].programs) programs.insert(stage + ":" + hash);
            }
            if (count != 0) text += ",\"work_only_in_" + std::string(SideNames[side]) + "\":{\"work\":" + std::to_string(count) + "," + JsonPrograms(programs) + "}";
        }
        return text;
    }

    void print(const DifferingPass& pass, Role role, const std::vector<ComparedSlot>& reads) {
        const auto& pair = *pass.pair;
        const auto& [first, second] = pair.passes;
        std::string line = "{\"kind\":\"pass\",\"a\":" + JsonQuoted(first->id) + ",\"b\":" + JsonQuoted(second->id) + ",\"does\":" + JsonQuoted(first->kind) + ",\"role\":" + JsonQuoted(RoleNames[static_cast<std::size_t>(role)]);
        line += ",\"work\":" + JsonCounts({first->work, second->work}) + ",\"skipped\":" + JsonCounts({first->skipped, second->skipped}) + ",\"changed_pages\":" + JsonCounts({first->pages.size(), second->pages.size()}) + "," + JsonPrograms({first->programs.begin(), first->programs.end()}) + describeUnmatchedWork(pair);
        line += ",\"results\":" + JsonList(pass.results, [&](const ComparedSlot& compared) { return describe(compared, false); }) + ",\"read_count\":" + std::to_string(reads.size()) + ",\"reads\":" + JsonList(std::span(reads).first(std::min(reads.size(), ListedReads)), [&](const ComparedSlot& compared) { return describe(compared, true); }) + "," + describeConstants(pair);
        if (!options.images.empty()) line += ",\"images\":" + JsonList(picturesOf(pass), JsonQuoted);
        std::printf("%s}\n", line.c_str());
        std::fflush(stdout);
    }

    void printUnmatched(std::size_t side, const RecordedSubmission& submission) {
        for (auto pass = submission.passes.begin(); pass != submission.passes.end();) {
            const auto known = [&](const RecordedPass* candidate) { return matched[side].contains(candidate->index); };
            const auto begin = std::find_if_not(pass, submission.passes.end(), known);
            pass = std::find_if(begin, submission.passes.end(), known);
            if (begin == pass) continue;
            std::map<std::string, std::uint64_t> kinds;
            std::set<std::string> programs;
            for (auto each = begin; each != pass; ++each) {
                ++kinds[(*each)->kind];
                programs.insert((*each)->programs.begin(), (*each)->programs.end());
            }
            unmatched[side] += static_cast<std::size_t>(pass - begin);
            std::string counted;
            for (const auto& [kind, count] : kinds) counted += (counted.empty() ? "" : ",") + JsonQuoted(kind) + ":" + std::to_string(count);
            std::printf("{\"kind\":\"unmatched\",\"only_in\":\"%s\",\"passes\":%td,\"first\":%s,\"last\":%s,\"kinds\":{%s},%s}\n", SideNames[side], pass - begin, JsonQuoted((*begin)->id).c_str(), JsonQuoted((*std::prev(pass))->id).c_str(), counted.c_str(), JsonPrograms(programs).c_str());
        }
    }

    std::vector<std::string> picturesOf(const DifferingPass& pass) {
        std::vector<std::string> names;
        for (const auto& result : pass.results) {
            if (result.states[0].surface == nullptr || result.states[1].surface == nullptr) continue;
            auto name = pass.pair->passes[0]->id + "-" + result.slot.name + ".bmp";
            std::ranges::replace(name, ' ', '-');
            if (writePicture(*pass.pair, result, options.images / name)) names.push_back(std::move(name));
        }
        return names;
    }

    bool writePicture(const PassPair& pair, const ComparedSlot& result, const std::filesystem::path& path) {
        const auto size = AgcDriver::PictureSize(result.states[0]);
        const auto moments = momentsOf(pair, CaptureSide::After);
        Both<AgcDriver::GridTexels> texels;
        for (std::size_t side = 0; side < sides.size(); ++side) {
            auto picture = sides[side]->Picture(result.slot.sources[side], moments[side], size.columns, size.rows);
            if (!picture) return false;
            texels[side] = std::move(*picture);
        }
        AgcDriver::WriteSideBySide(path, size, std::min(result.states[0].surface->channels, result.states[1].surface->channels), texels);
        return true;
    }

    const Options& options;
    Both<std::unique_ptr<CaptureSide>> sides;
    Both<std::vector<RecordedSubmission>> submissions;
    std::vector<PassPair> pairs;
    Both<std::set<std::size_t>> matched;
    Both<std::set<std::size_t>> differing;
    Both<std::size_t> unmatched{};
    std::array<std::size_t, RoleNames.size()> roles{};
    std::size_t compared = 0;
    std::size_t resultCount = 0;
    std::size_t unreadCount = 0;
};

}

int main(int argc, char** argv) {
    const auto options = parse(argc, argv);
    if (!options) return usage();
    try {
        return Comparison(*options).Run() ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_frame_compare: %s\n", error.what());
    }
    return 2;
}
