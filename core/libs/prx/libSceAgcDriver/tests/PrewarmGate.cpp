#include "prx/libSceAgcDriver/Execution/include/PrewarmGate.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

void Check(bool condition, const char* reason) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", reason);
    std::exit(1);
}

constexpr std::uint64_t MiB = std::uint64_t{1} << 20u;

}

int main() {
    AgcDriver::PrewarmGate gate;
    gate.reserveBytes = 2048u * MiB;
    gate.giantBytes = 1536u * MiB;
    gate.smallBytes = 256u * MiB;
    gate.giantWords = 500000u;
    constexpr std::uint64_t Giant = 900000u;
    constexpr std::uint64_t Small = 40000u;
    Check(gate.Estimate(Giant) == 1536u * MiB && gate.Estimate(Small) == 256u * MiB && gate.Estimate(500000u) == 256u * MiB, "the estimate does not split at the giant word count");
    Check(gate.Admits(Small, (2048u + 256u) * MiB, 0u, false, 0u) && !gate.Admits(Small, (2048u + 256u) * MiB - 1u, 0u, false, 0u), "a small job is not admitted exactly at the reserve plus its estimate");
    Check(gate.Admits(Giant, (2048u + 1536u) * MiB, 0u, false, 0u) && !gate.Admits(Giant, (2048u + 1536u) * MiB - 1u, 0u, false, 0u), "a giant is not admitted exactly at the reserve plus its estimate");
    Check(!gate.Admits(Giant, (2048u + 1536u) * MiB, 0u, true, 0u) && gate.Admits(Giant, (2048u + 2u * 1536u) * MiB, 0u, true, 0u), "a giant is not held to twice its estimate while a compile is waited for at use");
    Check(gate.Admits(Small, (2048u + 256u) * MiB, 0u, true, 0u), "a small job is held to twice its estimate while a compile is waited for at use");
    Check(!gate.Admits(Small, (2048u + 256u + 1536u) * MiB - 1u, 1536u * MiB, false, 1u) && gate.Admits(Small, (2048u + 256u + 1536u) * MiB, 1536u * MiB, false, 1u), "a running job's reservation is not taken from the free memory");
    Check(!gate.Admits(Small, 100u * MiB, 200u * MiB, false, 1u), "a job was admitted while the reservations exceed the free memory");
    Check(gate.Admits(Giant, 0u, 4096u * MiB, true, 3u), "unknown free memory held a job back");
    const std::array<std::uint64_t, 3> words{Giant, Small, Giant};
    Check(gate.Select(words, (2048u + 1024u) * MiB, 0u, false, 0u) == std::optional<std::size_t>(1u), "a gated giant held back the small job behind it");
    Check(gate.Select(words, (2048u + 1536u) * MiB, 0u, false, 0u) == std::optional<std::size_t>(0u), "the first admitted job in order was not taken");
    Check(!gate.Select(words, 1024u * MiB, 0u, false, 0u).has_value(), "a job was taken below the reserve");
    gate.alwaysOne = true;
    Check(gate.Select(words, 1024u * MiB, 0u, false, 0u) == std::optional<std::size_t>(0u) && !gate.Select(words, 1024u * MiB, 1536u * MiB, false, 1u).has_value(), "with one job always admitted, the first job was not taken while nothing runs, or a second was taken");
    Check(AgcDriver::PrecompileWorkersFor(0u) == 1u && AgcDriver::PrecompileWorkersFor(1u) == 1u && AgcDriver::PrecompileWorkersFor(2u) == 1u, "a machine with fewer than two hardware threads, or an unknown count, did not get one precompile worker");
    Check(AgcDriver::PrecompileWorkersFor(4u) == 3u && AgcDriver::PrecompileWorkersFor(8u) == 6u && AgcDriver::PrecompileWorkersFor(16u) == 12u && AgcDriver::PrecompileWorkersFor(6u) == 4u, "the precompile default is not three quarters of the hardware threads");
    Check(AgcDriver::PrecompileWorkersFor(128u) == 64u && AgcDriver::PrecompileWorkersFor(0xffffffffu) == 64u, "the precompile default is not capped at the 64 workers --workers accepts");
    AgcDriver::PrewarmGate sized;
    sized.giantBytes = 1536u * MiB;
    sized.smallBytes = 256u * MiB;
    sized.giantWords = 500000u;
    sized.giantBaseBytes = 820u * MiB;
    sized.giantBytesPerMillionWords = 1045u * MiB;
    Check(sized.Estimate(Small) == 256u * MiB && sized.Estimate(600000u) == 1536u * MiB, "a small module, or a giant whose word-sized estimate is below the giant floor, did not get its fixed estimate");
    Check(sized.Estimate(1200000u) == 820u * MiB + 1254u * MiB && sized.Estimate(1800000u) == 820u * MiB + 1881u * MiB, "a large giant's estimate does not grow with its words");
    AgcDriver::PrewarmGate committed;
    committed.reserveBytes = 2048u * MiB;
    committed.smallBytes = 256u * MiB;
    Check(committed.Admits(Small, 8192u * MiB, 0u, false, 1u, (2048u + 256u) * MiB) && !committed.Admits(Small, 8192u * MiB, 0u, false, 1u, (2048u + 256u) * MiB - 1u), "a job was not held to the commit headroom as well as the free memory");
    Check(!committed.Admits(Small, 8192u * MiB, 1024u * MiB, false, 1u, (2048u + 256u + 1023u) * MiB) && committed.Admits(Small, 8192u * MiB, 1024u * MiB, false, 1u, (2048u + 256u + 1024u) * MiB), "the running jobs' reservations were not taken from the commit headroom");
    Check(committed.Admits(Small, 8192u * MiB, 0u, false, 1u, 0u), "an unknown commit headroom held a job back");
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::time_point{} + std::chrono::hours(1);
    const auto recent = std::chrono::seconds(10);
    const std::array<AgcDriver::RunningReservation, 0> none{};
    Check(AgcDriver::OutstandingReservation(none, 4096u * MiB, start, recent) == 0u, "no running job still reserved memory");
    const std::array<AgcDriver::RunningReservation, 2> settled{{{1u, 1536u * MiB, start, 1000u * MiB}, {2u, 1536u * MiB, start + std::chrono::seconds(5), 1500u * MiB}}};
    const auto later = start + std::chrono::seconds(60);
    Check(AgcDriver::OutstandingReservation(settled, 1000u * MiB, later, recent) == 3072u * MiB, "running jobs that have not grown did not keep their whole reservations");
    Check(AgcDriver::OutstandingReservation(settled, 3000u * MiB, later, recent) == 1072u * MiB, "growth was not measured from the oldest running job's admission");
    Check(AgcDriver::OutstandingReservation(settled, 9000u * MiB, later, recent) == 0u, "jobs that grew past their reservations still reserved memory");
    Check(AgcDriver::OutstandingReservation(settled, 9000u * MiB, start + std::chrono::seconds(12), recent) == 1536u * MiB, "a job admitted in the last 10 s did not keep its whole estimate");
    Check(AgcDriver::OutstandingReservation(settled, 500u * MiB, later, recent) == 3072u * MiB, "a process that shrank below the oldest job's sample released reservations");
    std::puts("prewarm gate: reserve and estimates, the at-use doubling for giants, reservations, unknown memory, order, the precompile worker default, word-sized giant estimates, commit headroom and outstanding reservations");
    return 0;
}
