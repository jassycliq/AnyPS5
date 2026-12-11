#include "prx/libSceAgcDriver/Execution/include/HostStall.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libkernel/Time/include/Time.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

using AgcDriver::Graphics::RuntimeSwitch;
namespace RuntimeSwitches = AgcDriver::Graphics::RuntimeSwitches;
using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

namespace {

void Require(bool condition, const std::string& message) {
    if (condition) return;
    std::fprintf(stderr, "%s\n", message.c_str());
    std::exit(1);
}

KernelSleepHoldCounts Counts() {
    KernelSleepHoldCounts counts{};
    KernelSleepHoldCounts_nid_no_patch(&counts);
    return counts;
}

struct Result {
    KernelSleepHoldCounts before{};
    KernelSleepHoldCounts after{};
    long long sleptMs = -1;
    std::uint64_t stalls() const { return after.stalls - before.stalls; }
    std::uint64_t held() const { return after.held - before.held; }
    double heldMs() const { return static_cast<double>(after.heldNanos - before.heldNanos) / 1e6; }
};

// A guest sleep of 500 ms on another thread while this (guest-blocking) thread keeps a driver stall scope
// open for 900 ms. The scope closes before the join, so a held sleep can end.
Result SleepThroughAStall() {
    Result result;
    result.before = Counts();
    std::atomic<bool> started{false};
    std::atomic<long long> slept{-1};
    std::thread sleeper;
    {
        AgcDriver::HostStall::Scope stall;
        sleeper = std::thread([&] {
            started.store(true);
            const auto start = Clock::now();
            sceKernelUsleep_nid_postfix(500000);
            slept.store(std::chrono::duration_cast<milliseconds>(Clock::now() - start).count());
        });
        while (!started.load()) std::this_thread::yield();
        std::this_thread::sleep_for(milliseconds(900));
    }
    sleeper.join();
    // Let the stall chain (250 ms after a stall of 20 ms or more) lapse before the next case.
    std::this_thread::sleep_for(milliseconds(400));
    result.after = Counts();
    result.sleptMs = slept.load();
    return result;
}

void RequireHeld(const Result& result, const char* when) {
    Require(result.after.enabled == 1, std::string(when) + ": the sleep hold is off for the run");
    Require(result.stalls() == 1, std::string(when) + ": the stall scope did not report one host stall");
    Require(result.held() == 1 && result.heldMs() >= 300.0, std::string(when) + ": the long sleep was not held past its deadline and counted (" + std::to_string(result.held()) + " held, " + std::to_string(result.heldMs()) + " ms)");
    Require(result.sleptMs >= 850, std::string(when) + ": the held sleep returned after " + std::to_string(result.sleptMs) + " ms, before the stall closed");
}

}

int main() {
    Require(std::getenv("APS5_NO_SLEEP_HOLD") == nullptr, "run without APS5_NO_SLEEP_HOLD");
    AgcDriver::HostStall::MarkGuestBlockingThread();

    RequireHeld(SleepThroughAStall(), "switch clear");

    RuntimeSwitches::Assign(RuntimeSwitch::NoSleepHold, true);
    const auto off = SleepThroughAStall();
    Require(off.stalls() == 0, "a stall scope reported a host stall while APS5_NO_SLEEP_HOLD was set");
    Require(off.held() == 0 && off.sleptMs >= 490 && off.sleptMs < 800, "a long sleep was held while APS5_NO_SLEEP_HOLD was set (" + std::to_string(off.sleptMs) + " ms)");

    RuntimeSwitches::Assign(RuntimeSwitch::NoSleepHold, false);
    RequireHeld(SleepThroughAStall(), "switch cleared again");

    std::puts("sleep hold switch: held with the switch clear, not held while it was set");
    return 0;
}
