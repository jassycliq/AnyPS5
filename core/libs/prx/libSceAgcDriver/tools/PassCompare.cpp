#include "PassRecord.hpp"
#include "PassTargets.hpp"
#include "prx/libSceAgcDriver/Execution/include/FrameDumpIo.hpp"
#include "prx/libSceAgcDriver/Execution/include/PageDigest.hpp"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using AgcDriver::BoundTargets;
using AgcDriver::PassRecord;
using AgcDriver::RecordedMemory;
using AgcDriver::RecordedPass;
using AgcDriver::SurfacePreview;
using AgcDriver::TargetSurface;
using AgcDriver::WordDifference;

constexpr std::uint64_t PageBytes = AgcDriver::GuestMemory::DigestPageBytes;

struct Options {
    std::filesystem::path reference;
    std::filesystem::path tested;
    std::filesystem::path capture;
    std::filesystem::path images;
    std::size_t limit = 20;
};

struct Verdict {
    std::vector<std::uint64_t> introduced;
    std::uint64_t inherited = 0;
    std::uint64_t unwritten = 0;
    std::uint64_t unexpected = 0;
};

struct PassTargets {
    const RecordedPass* pass;
    BoundTargets bound;
};

int usage() {
    std::fprintf(stderr, "usage: agc_pass_compare <reference record> <tested record> [--capture <directory>] [--images <directory>] [--limit <n>]\n"
                         "  compares two records that agc_frame_replay --gpu-passes made of one capture and prints one JSON line for each pass that\n"
                         "  left other memory than in the reference record, then a summary; exits 1 when a pass differs\n"
                         "  --capture   the capture both records replayed; with records that hold the pass's content, compares the texels of\n"
                         "              the targets and the words of the other pages\n"
                         "  --images    writes each differing target as <pass>-<target>.bmp: reference, tested and their difference\n"
                         "  --limit <n> details the first n differing passes (20)\n");
    return 2;
}

std::vector<std::filesystem::path> commandLine(int argc, char** argv) {
    std::vector<std::filesystem::path> arguments;
    for (int index = 1; index < argc; ++index) arguments.emplace_back(argv[index]);
    return arguments;
}

std::optional<Options> parse(const std::vector<std::filesystem::path>& arguments) {
    Options options;
    for (std::size_t index = 0; index < arguments.size(); ++index) {
        const auto argument = arguments[index].string();
        const bool more = index + 1 < arguments.size();
        if (argument == "--capture" && more) options.capture = arguments[++index];
        else if (argument == "--images" && more) options.images = arguments[++index];
        else if (argument == "--limit" && more) {
            const auto value = arguments[++index].string();
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), options.limit);
            if (error != std::errc{} || end != value.data() + value.size()) return std::nullopt;
        } else if (argument.starts_with("-")) return std::nullopt;
        else if (options.reference.empty()) options.reference = arguments[index];
        else if (options.tested.empty()) options.tested = arguments[index];
        else return std::nullopt;
    }
    if (options.tested.empty() || (!options.images.empty() && options.capture.empty())) return std::nullopt;
    return options;
}

template <typename TValues>
std::string listOf(const TValues& values) {
    std::string text = "[";
    for (const auto value : values) text += (text.size() == 1 ? "" : ",") + std::to_string(value);
    return text + "]";
}

std::string jsonText(std::string_view text) {
    std::string result = "\"";
    for (const auto letter : text) {
        if (letter == '"' || letter == '\\') result += '\\';
        result += letter;
    }
    return result + "\"";
}

std::string realNumber(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return text;
}

std::uint64_t digestBefore(const PassRecord& record, const RecordedPass& pass, const PassRecord& other, std::uint64_t page) {
    const auto known = record.DigestBefore(pass, page);
    return known ? *known : other.DigestAtStart(page).value();
}

std::string hexadecimal(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%llx", static_cast<unsigned long long>(value));
    return text;
}

Verdict judge(const PassRecord& reference, const RecordedPass& expected, const PassRecord& tested, const RecordedPass& found) {
    Verdict verdict;
    auto left = expected.pages.begin();
    auto right = found.pages.begin();
    while (left != expected.pages.end() || right != found.pages.end()) {
        const bool written = right != found.pages.end() && (left == expected.pages.end() || right->address <= left->address);
        const bool wanted = left != expected.pages.end() && (right == found.pages.end() || left->address <= right->address);
        const auto address = wanted ? left->address : right->address;
        const auto wantedBefore = wanted ? left->before : digestBefore(reference, expected, tested, address);
        const auto foundBefore = written ? right->before : !tested.SteppedFrom().empty() ? wantedBefore : digestBefore(tested, found, reference, address);
        const auto wantedAfter = wanted ? left->after : wantedBefore;
        const auto foundAfter = written ? right->after : foundBefore;
        left += wanted ? 1 : 0;
        right += written ? 1 : 0;
        if (wantedAfter == foundAfter) continue;
        const bool outOfStep = std::ranges::any_of(found.outOfStep, [&](const auto& run) { return address >= run.first && address - run.first < run.second; });
        if (wantedBefore != foundBefore || outOfStep) {
            ++verdict.inherited;
            continue;
        }
        verdict.introduced.push_back(address);
        verdict.unwritten += written ? 0 : 1;
        verdict.unexpected += wanted ? 0 : 1;
    }
    return verdict;
}

class Detail {
public:
    Detail(const Options& options, const PassRecord& reference, bool stepped) : images(options.images), stepped(stepped), capture(options.capture), expected(capture, options.reference), found(capture, options.tested) {
        if (!images.empty()) std::filesystem::create_directories(images);
        for (const auto& pass : reference.Passes()) {
            if (!pass.targets.empty()) targets.push_back({&pass, AgcDriver::DecodeTargets(pass.targets)});
        }
    }

    std::string Describe(const RecordedPass& wanted, const RecordedPass& tested, std::vector<std::uint64_t> left) {
        std::string surfaces, metadata, skipped;
        for (const auto* const known : byDistance(wanted)) {
            const auto borrowed = known->pass == &wanted ? std::string() : known->pass->id;
            for (const auto& surface : known->bound.surfaces) {
                if (take(left, surface.address, surface.End(), true).empty()) continue;
                if (expected.Held(surface.address, surface.layout.Bytes()) < surface.layout.Bytes()) {
                    append(skipped, jsonText(surface.name + ": the capture does not hold all of it"));
                    continue;
                }
                static_cast<void>(take(left, surface.address, surface.End(), false));
                append(surfaces, compare(wanted, tested, surface, borrowed));
            }
            for (const auto& data : known->bound.metadata) {
                const auto pages = take(left, data.address, data.address + data.bytes, false);
                if (!pages.empty()) append(metadata, words(wanted, tested, pages, data.name, borrowed));
            }
            if (borrowed.empty()) {
                for (const auto& reason : known->bound.skipped) append(skipped, jsonText(reason));
            }
        }
        std::string text = ",\"surfaces\":[" + surfaces + "]";
        if (!metadata.empty()) text += ",\"metadata\":[" + metadata + "]";
        if (!skipped.empty()) text += ",\"not_decoded\":[" + skipped + "]";
        if (!left.empty()) text += ",\"other_memory\":" + words(wanted, tested, left, {}, {});
        return text;
    }

private:
    static void append(std::string& list, const std::string& item) {
        list += (list.empty() ? "" : ",") + item;
    }

    static std::vector<std::uint64_t> take(std::vector<std::uint64_t>& pages, std::uint64_t begin, std::uint64_t end, bool keep) {
        const auto first = std::ranges::lower_bound(pages, begin & ~(PageBytes - 1u));
        const auto last = std::lower_bound(first, pages.end(), end);
        std::vector<std::uint64_t> taken(first, last);
        if (!keep) pages.erase(first, last);
        return taken;
    }

    std::vector<const PassTargets*> byDistance(const RecordedPass& pass) const {
        std::vector<const PassTargets*> result;
        for (const auto& known : targets) result.push_back(&known);
        std::ranges::stable_sort(result, {}, [&](const PassTargets* known) { return known->pass->index > pass.index ? known->pass->index - pass.index : pass.index - known->pass->index; });
        return result;
    }

    std::vector<std::byte> expectedBytes(const RecordedPass& wanted, std::uint64_t address, std::size_t bytes) { return expected.Read(*wanted.contentAfter, address, bytes); }

    std::vector<std::byte> foundBytes(const RecordedPass& wanted, const RecordedPass& tested, std::uint64_t address, std::size_t bytes) {
        if (!stepped) return found.Read(*tested.contentAfter, address, bytes);
        auto result = expectedBytes(wanted, address, bytes);
        if (tested.contentDiffering) found.Overlay(*tested.contentDiffering, address, result);
        return result;
    }

    std::string compare(const RecordedPass& wanted, const RecordedPass& tested, const TargetSurface& surface, const std::string& borrowed) {
        const auto bytes = surface.layout.Bytes();
        SurfacePreview preview;
        const auto difference = AgcDriver::CompareSurface(surface, expectedBytes(wanted, surface.address, bytes), foundBytes(wanted, tested, surface.address, bytes), images.empty() ? nullptr : &preview);
        std::string text = "{\"name\":" + jsonText(surface.name) + (borrowed.empty() ? "" : ",\"bound_by\":" + jsonText(borrowed)) + ",\"address\":" + std::to_string(surface.address) + ",\"width\":" + std::to_string(surface.width) + ",\"height\":" + std::to_string(surface.height) + ",\"format\":" + jsonText(surface.format.name);
        text += ",\"different_texels\":" + std::to_string(difference.different) + ",\"share\":" + realNumber(static_cast<double>(difference.different) / static_cast<double>(difference.texels)) + ",\"steps\":" + listOf(difference.steps) + ",\"most_steps\":" + std::to_string(difference.mostSteps);
        text += ",\"most_difference\":" + realNumber(difference.mostValue) + ",\"rms\":" + realNumber(difference.rootMeanSquare) + ",\"not_numbers\":" + std::to_string(difference.notNumbers) + ",\"bounds\":" + listOf(difference.bounds);
        if (!images.empty()) text += ",\"image\":" + jsonText(write(wanted.id + "-" + surface.name + "-" + hexadecimal(surface.address) + ".bmp", preview));
        return text + "}";
    }

    std::string write(const std::string& name, const SurfacePreview& preview) const {
        const auto path = images / name;
        std::FILE* const file = std::fopen(path.string().c_str(), "wb");
        const auto failure = file != nullptr ? AgcDriver::WriteBmpAndClose_nid_no_patch(file, preview.width, preview.height, preview.pixels) : AgcDriver::FrameDumpIoFailure{"open", errno};
        if (failure) throw std::runtime_error("cannot write " + path.string() + ": " + failure.operation + " failed");
        return name;
    }

    std::string words(const RecordedPass& wanted, const RecordedPass& tested, const std::vector<std::uint64_t>& pages, const std::string& name, const std::string& borrowed) {
        WordDifference difference;
        std::size_t runs = 0;
        for (std::size_t first = 0; first < pages.size(); ++runs) {
            auto last = first + 1;
            while (last < pages.size() && pages[last] == (pages[last - 1] & ~(PageBytes - 1u)) + PageBytes) ++last;
            const auto begin = pages[first];
            const auto bytes = static_cast<std::size_t>(expected.Held(begin, (pages[last - 1] & ~(PageBytes - 1u)) + PageBytes - begin));
            AgcDriver::CompareWords(expectedBytes(wanted, begin, bytes), foundBytes(wanted, tested, begin, bytes), difference);
            first = last;
        }
        std::string text = "{";
        if (!name.empty()) text += "\"name\":" + jsonText(name) + (borrowed.empty() ? "" : ",\"bound_by\":" + jsonText(borrowed)) + ",";
        text += "\"first_page\":" + std::to_string(pages.front()) + ",\"runs\":" + std::to_string(runs) + ",\"pages\":" + std::to_string(pages.size()) + ",\"bytes\":" + std::to_string(difference.bytes) + ",\"different_bytes\":" + std::to_string(difference.differentBytes) + ",\"different_words\":" + std::to_string(difference.differentWords) + ",\"steps\":{";
        for (const auto& reading : difference.readings) text += (text.ends_with('{') ? "" : ",") + jsonText(reading.name) + ":" + listOf(reading.steps);
        return text + "}}";
    }

    std::filesystem::path images;
    bool stepped;
    AgcDriver::FrameCaptureReader capture;
    RecordedMemory expected;
    RecordedMemory found;
    std::vector<PassTargets> targets;
};

std::string firstOutOfOrder(const PassRecord& reference, const PassRecord& tested) {
    const auto [left, right] = std::ranges::mismatch(reference.Passes(), tested.Passes(), {}, &RecordedPass::id, &RecordedPass::id);
    return left != reference.Passes().end() ? left->id : right != tested.Passes().end() ? right->id : std::string();
}

int run(const Options& options) {
    const PassRecord reference(options.reference);
    const PassRecord tested(options.tested);
    if (reference.StartDigest() != tested.StartDigest()) throw std::runtime_error("the records start from different memory; they must replay one capture");
    if (reference.PassSize() != tested.PassSize()) throw std::runtime_error("the records have different pass sizes");
    const bool stepped = !tested.SteppedFrom().empty();
    if (stepped && tested.SteppedFrom() != reference.EndDigest()) throw std::runtime_error("the tested record was stepped from another reference");
    std::unique_ptr<Detail> detail;
    std::size_t compared = 0, differing = 0, introducing = 0, missing = 0;
    std::uint64_t introducedPages = 0, inheritedPages = 0;
    std::string first, unrecorded, contentNames;
    for (const auto& expected : reference.Passes()) {
        if (expected.kind == "cpu") continue;
        const auto* const found = tested.Find(expected.id);
        if (found == nullptr) {
            if (missing++ == 0) unrecorded = expected.id;
            continue;
        }
        ++compared;
        const auto verdict = judge(reference, expected, tested, *found);
        introducedPages += verdict.introduced.size();
        inheritedPages += verdict.inherited;
        if (verdict.introduced.empty() && verdict.inherited == 0) continue;
        ++differing;
        if (verdict.introduced.empty()) continue;
        if (introducing++ == 0) first = expected.id;
        if (introducing > options.limit) continue;
        contentNames += (contentNames.empty() ? "" : ",") + expected.id;
        std::string line = "{\"pass\":" + jsonText(expected.id) + ",\"kind\":" + jsonText(expected.kind) + ",\"frame\":" + std::to_string(expected.frame) + ",\"work\":" + std::to_string(expected.work) + ",\"skipped\":" + std::to_string(expected.skipped) + ",\"tested_skipped\":" + std::to_string(found->skipped);
        line += ",\"pages\":" + std::to_string(expected.pages.size()) + ",\"introduced\":" + std::to_string(verdict.introduced.size()) + ",\"unwritten\":" + std::to_string(verdict.unwritten) + ",\"unexpected\":" + std::to_string(verdict.unexpected) + ",\"inherited\":" + std::to_string(verdict.inherited) + ",\"programs\":[";
        for (const auto& program : expected.programs) line += (line.ends_with('[') ? "" : ",") + jsonText(program);
        line += "]";
        if (!options.capture.empty() && expected.contentAfter && (stepped || found->contentAfter)) {
            if (detail == nullptr) detail = std::make_unique<Detail>(options, reference, stepped);
            line += detail->Describe(expected, *found, verdict.introduced);
        }
        std::printf("%s}\n", line.c_str());
    }
    std::size_t added = 0;
    for (const auto& found : tested.Passes()) {
        if (found.kind != "cpu" && reference.Find(found.id) == nullptr && added++ == 0 && unrecorded.empty()) unrecorded = found.id;
    }
    const bool same = differing == 0 && missing == 0 && added == 0;
    std::printf("{\"kind\":\"summary\",\"passes\":%zu,\"same\":%zu,\"introducing\":%zu,\"only_inheriting\":%zu,\"introduced_pages\":%llu,\"inherited_pages\":%llu,\"only_in_reference\":%zu,\"only_in_tested\":%zu,\"first\":%s,\"first_unmatched\":%s,\"first_out_of_order\":%s,\"content\":%s,\"same_final_memory\":%s}\n", compared, compared - differing, introducing,
                differing - introducing, static_cast<unsigned long long>(introducedPages), static_cast<unsigned long long>(inheritedPages), missing, added, jsonText(first).c_str(), jsonText(unrecorded).c_str(), jsonText(firstOutOfOrder(reference, tested)).c_str(), jsonText(contentNames).c_str(), reference.EndDigest() == tested.EndDigest() ? "true" : "false");
    std::fflush(stdout);
    return same ? 0 : 1;
}

}

int main(int argc, char** argv) {
    const auto options = parse(commandLine(argc, argv));
    if (!options) return usage();
    try {
        return run(*options);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_pass_compare: %s\n", error.what());
    }
    return 2;
}
