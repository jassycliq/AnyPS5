#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_FRAMEALIGNMENT_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_FRAMEALIGNMENT_HPP

#include "PassInputs.hpp"
#include "PassRecord.hpp"
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace AgcDriver {

using AlignedPair = std::pair<std::size_t, std::size_t>;

template <class Score>
std::vector<AlignedPair> AlignSequences(std::size_t first, std::size_t second, const Score& score) {
    enum Step : std::uint8_t { Both, SkipFirst, SkipSecond };
    std::vector<std::uint8_t> steps(first * second);
    std::vector<std::int64_t> below(second + 1), here(second + 1);
    for (auto left = first; left-- > 0;) {
        here[second] = 0;
        for (auto right = second; right-- > 0;) {
            const auto gained = score(left, right);
            auto best = below[right];
            auto step = SkipFirst;
            if (here[right + 1] > best) {
                best = here[right + 1];
                step = SkipSecond;
            }
            if (gained > 0 && gained + below[right + 1] >= best) {
                best = gained + below[right + 1];
                step = Both;
            }
            here[right] = best;
            steps[left * second + right] = step;
        }
        std::swap(here, below);
    }
    std::vector<AlignedPair> pairs;
    for (std::size_t left = 0, right = 0; left < first && right < second;) {
        const auto step = steps[left * second + right];
        if (step == Both) pairs.emplace_back(left, right);
        left += step != SkipSecond ? 1 : 0;
        right += step != SkipFirst ? 1 : 0;
    }
    return pairs;
}

struct RecordedSubmission {
    std::string id;
    std::uint32_t queue = 0;
    std::vector<const RecordedPass*> passes;
};

struct AlignedSubmission {
    const RecordedSubmission* first = nullptr;
    const RecordedSubmission* second = nullptr;
    double likeness = 0.0;
    std::vector<AlignedPair> passes;
};

std::vector<RecordedSubmission> SubmissionsOf(const PassRecord& record, std::uint64_t frame);
std::vector<AlignedSubmission> AlignFrames(const std::vector<RecordedSubmission>& first, const PassInputs& firstInputs, const std::vector<RecordedSubmission>& second, const PassInputs& secondInputs);
std::vector<AlignedPair> AlignWork(std::span<const RecordedWork> first, std::span<const RecordedWork> second);

}

#endif
