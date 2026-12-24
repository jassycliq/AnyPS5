#include "FrameAlignment.hpp"
#include "PassTargets.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <iterator>
#include <map>
#include <stdexcept>
#include <tuple>

namespace AgcDriver {

namespace {

constexpr std::int64_t SamePrograms = 8;
constexpr std::int64_t SameSize = 4;
constexpr std::int64_t SameBindings = 2;
constexpr std::int64_t SameKind = 1;
constexpr std::int64_t FlipScore = 16;
constexpr double LeastLikeness = 0.1;

using Bindings = std::vector<std::array<std::uint32_t, 4>>;

struct PassShape {
    std::string_view kind;
    std::vector<std::string> programs;
    std::string size;
    Bindings bindings;
};

std::array<std::uint32_t, 4> bindingOf(const std::array<std::uint32_t, 8>& image) {
    return {(image[1] >> 20u) & 0x1ffu, image[1] >> 30u, image[2] & 0x0fffffffu, image[3] >> 28u};
}

Bindings bindingsOf(const RecordedWork& work) {
    Bindings result;
    for (const auto* const set : work.sets) {
        result.push_back({static_cast<std::uint32_t>(set->buffers.size()), static_cast<std::uint32_t>(set->images.size()), static_cast<std::uint32_t>(set->tables.size()), 0});
        for (const auto& image : set->images) result.push_back(bindingOf(image.words));
    }
    return result;
}

std::string targetsOf(const RecordedPass& pass) {
    std::string text;
    const auto bound = DecodeTargets(pass.targets);
    for (const auto& surface : bound.surfaces) text += surface.name + " " + surface.format.name + " " + std::to_string(surface.width) + "x" + std::to_string(surface.height) + ";";
    for (const auto& reason : bound.skipped) text += reason + ";";
    return text;
}

std::string groupsOf(const RecordedPass& pass) {
    return pass.groups ? std::to_string((*pass.groups)[0]) + "x" + std::to_string((*pass.groups)[1]) + "x" + std::to_string((*pass.groups)[2]) : std::string();
}

PassShape shapeOf(const RecordedPass& pass, const PassInputs& inputs) {
    PassShape shape{pass.kind, pass.programs, pass.kind == "draw" ? targetsOf(pass) : groupsOf(pass), {}};
    std::ranges::sort(shape.programs);
    const auto work = inputs.Of(pass.id);
    if (pass.kind == "dispatch" && !work.empty()) shape.bindings = bindingsOf(work.front());
    return shape;
}

std::vector<PassShape> shapesOf(const RecordedSubmission& submission, const PassInputs& inputs) {
    std::vector<PassShape> shapes;
    for (const auto* const pass : submission.passes) shapes.push_back(shapeOf(*pass, inputs));
    return shapes;
}

std::int64_t scoreOf(const PassShape& first, const PassShape& second) {
    if (first.kind != second.kind) return 0;
    if (first.kind == "flip") return FlipScore;
    if (first.kind != "draw" && first.kind != "dispatch") return SameKind;
    std::vector<std::string> shared;
    std::ranges::set_intersection(first.programs, second.programs, std::back_inserter(shared));
    const auto most = std::max(first.programs.size(), second.programs.size());
    if (shared.empty() && most != 0) return 0;
    const auto programs = most == 0 ? 1 : std::max<std::int64_t>(1, SamePrograms * static_cast<std::int64_t>(shared.size()) / static_cast<std::int64_t>(most));
    return programs + (first.size == second.size ? SameSize : 0) + (first.kind == "dispatch" && first.bindings == second.bindings ? SameBindings : 0);
}

std::map<std::string, std::uint64_t> itemsOf(const RecordedSubmission& submission) {
    std::map<std::string, std::uint64_t> items;
    for (const auto* const pass : submission.passes) {
        ++items[pass->kind];
        for (const auto& program : pass->programs) ++items[program];
    }
    return items;
}

double likenessOf(const std::map<std::string, std::uint64_t>& first, const std::map<std::string, std::uint64_t>& second) {
    std::uint64_t shared = 0, all = 0;
    for (const auto& [name, count] : first) {
        const auto found = second.find(name);
        shared += found == second.end() ? 0 : 2u * std::min(count, found->second);
        all += count;
    }
    for (const auto& [name, count] : second) all += count;
    return all == 0 ? 1.0 : static_cast<double>(shared) / static_cast<double>(all);
}

}

std::vector<RecordedSubmission> SubmissionsOf(const PassRecord& record, std::uint64_t frame) {
    std::vector<RecordedSubmission> submissions;
    std::map<std::string, std::size_t> known;
    for (const auto& pass : record.Passes()) {
        if (pass.kind == "cpu" || pass.frame != frame) continue;
        const auto id = pass.id.substr(0, pass.id.rfind('.'));
        const auto [found, added] = known.try_emplace(id, submissions.size());
        if (added) {
            auto& submission = submissions.emplace_back();
            submission.id = id;
            if (std::from_chars(id.data(), id.data() + id.size(), submission.queue).ec != std::errc{}) throw std::runtime_error("pass record: the pass " + pass.id + " names no queue; compare records whose pass size is draw or targets");
        }
        submissions[found->second].passes.push_back(&pass);
    }
    return submissions;
}

std::vector<AlignedSubmission> AlignFrames(const std::vector<RecordedSubmission>& first, const PassInputs& firstInputs, const std::vector<RecordedSubmission>& second, const PassInputs& secondInputs) {
    struct Candidate {
        double likeness;
        std::size_t apart;
        AlignedPair pair;
    };
    std::vector<std::map<std::string, std::uint64_t>> firstItems, secondItems;
    for (const auto& submission : first) firstItems.push_back(itemsOf(submission));
    for (const auto& submission : second) secondItems.push_back(itemsOf(submission));
    std::vector<Candidate> candidates;
    for (std::size_t left = 0; left < first.size(); ++left) {
        for (std::size_t right = 0; right < second.size(); ++right) {
            if ((first[left].queue == 0) != (second[right].queue == 0)) continue;
            const auto likeness = likenessOf(firstItems[left], secondItems[right]);
            if (likeness >= LeastLikeness) candidates.push_back({likeness, left > right ? left - right : right - left, {left, right}});
        }
    }
    std::ranges::stable_sort(candidates, [](const Candidate& one, const Candidate& other) { return std::tuple(-one.likeness, one.apart) < std::tuple(-other.likeness, other.apart); });
    std::vector<bool> firstTaken(first.size()), secondTaken(second.size());
    std::vector<AlignedSubmission> result;
    for (const auto& candidate : candidates) {
        const auto [left, right] = candidate.pair;
        if (firstTaken[left] || secondTaken[right]) continue;
        firstTaken[left] = secondTaken[right] = true;
        const auto firstShapes = shapesOf(first[left], firstInputs);
        const auto secondShapes = shapesOf(second[right], secondInputs);
        result.push_back({&first[left], &second[right], candidate.likeness, AlignSequences(firstShapes.size(), secondShapes.size(), [&](std::size_t one, std::size_t other) { return scoreOf(firstShapes[one], secondShapes[other]); })});
    }
    std::ranges::sort(result, {}, [](const AlignedSubmission& submission) { return submission.first; });
    return result;
}

std::vector<AlignedPair> AlignWork(std::span<const RecordedWork> first, std::span<const RecordedWork> second) {
    return AlignSequences(first.size(), second.size(), [&](std::size_t left, std::size_t right) -> std::int64_t {
        const auto& one = first[left];
        const auto& other = second[right];
        if (one.programs != other.programs) return 0;
        const bool sameAmounts = one.draw.has_value() == other.draw.has_value() && (!one.draw || (one.draw->count == other.draw->count && one.draw->instances == other.draw->instances));
        return SamePrograms + (sameAmounts ? SameSize : 0);
    });
}

}
