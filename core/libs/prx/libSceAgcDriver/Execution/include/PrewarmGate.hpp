#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_PREWARMGATE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_PREWARMGATE_HPP

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace AgcDriver {

struct PrewarmGate {
    std::uint64_t reserveBytes = std::uint64_t{2048} << 20u;
    std::uint64_t giantBytes = std::uint64_t{1536} << 20u;
    std::uint64_t smallBytes = std::uint64_t{256} << 20u;
    std::uint64_t giantWords = 500000u;
    std::uint64_t giantBaseBytes = 0;
    std::uint64_t giantBytesPerMillionWords = 0;
    bool alwaysOne = false;

    [[nodiscard]] bool Giant(std::uint64_t words) const { return words > giantWords; }

    [[nodiscard]] std::uint64_t Estimate(std::uint64_t words) const {
        if (!Giant(words)) return smallBytes;
        return std::max(giantBytes, giantBaseBytes + giantBytesPerMillionWords * (words / 1000u) / 1000u);
    }

    [[nodiscard]] bool Admits(std::uint64_t words, std::uint64_t available, std::uint64_t reserved, bool atUseCompiling, std::size_t running, std::uint64_t commitAvailable = 0) const {
        if (alwaysOne && running == 0u) return true;
        const auto needed = reserveBytes + Estimate(words) * (atUseCompiling && Giant(words) ? 2u : 1u);
        const auto fits = [&](std::uint64_t free) { return free == 0u || (free > reserved && free - reserved >= needed); };
        return fits(available) && fits(commitAvailable);
    }

    [[nodiscard]] std::optional<std::size_t> Select(std::span<const std::uint64_t> words, std::uint64_t available, std::uint64_t reserved, bool atUseCompiling, std::size_t running, std::uint64_t commitAvailable = 0) const {
        for (std::size_t index = 0; index < words.size(); ++index) {
            if (Admits(words[index], available, reserved, atUseCompiling, running, commitAvailable)) return index;
        }
        return std::nullopt;
    }
};

struct RunningReservation {
    std::uint64_t id = 0;
    std::uint64_t estimate = 0;
    std::chrono::steady_clock::time_point admitted{};
    std::uint64_t privateAtAdmission = 0;
};

[[nodiscard]] inline std::uint64_t OutstandingReservation(std::span<const RunningReservation> running, std::uint64_t privateNow, std::chrono::steady_clock::time_point now, std::chrono::steady_clock::duration recent) {
    if (running.empty()) return 0;
    std::uint64_t reserved = 0;
    std::uint64_t fresh = 0;
    const RunningReservation* oldest = &running.front();
    for (const auto& job : running) {
        reserved += job.estimate;
        if (job.admitted < oldest->admitted) oldest = &job;
        if (now - job.admitted < recent) fresh += job.estimate;
    }
    const auto grown = privateNow > oldest->privateAtAdmission ? privateNow - oldest->privateAtAdmission : 0u;
    return std::max(reserved > grown ? reserved - grown : 0u, fresh);
}

[[nodiscard]] constexpr std::uint32_t PrecompileWorkersFor(std::uint32_t hardwareThreads) {
    return std::clamp<std::uint32_t>(hardwareThreads / 4u * 3u + hardwareThreads % 4u * 3u / 4u, 1u, 64u);
}

}

#endif
