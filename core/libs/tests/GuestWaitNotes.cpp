#include "prx/libkernel/include/Api.hpp"
#include "prx/libkernel/Pthread/include/Mutex.hpp"
#include "prx/libkernel/Pthread/include/WaitNotes.hpp"
#include "SceTypes.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

static constexpr int SCE_OK = 0;
static constexpr std::uint32_t EVF_ATTR_FIFO_MULTI = 0x21;
static constexpr std::uint32_t EVF_WAITMODE_OR = 0x02;

struct Shared {
    PthreadMutex mutex = nullptr;
    KernelEventFlag flag = nullptr;
    PthreadSem sem = nullptr;
    std::atomic<bool> locked{false};
    std::atomic<bool> spinning{false};
    std::atomic<bool> stop{false};
};

static void Require(bool value, const char* what, const std::string& report = {}) {
    if (value) return;
    std::fprintf(stderr, "%s\n%s", what, report.c_str());
    std::abort();
}

static void* APS5_VABI Render(void* arg) {
    auto& shared = *static_cast<Shared*>(arg);
    Require(scePthreadMutexLock(&shared.mutex) == SCE_OK, "render lock");
    shared.locked.store(true);
    std::uint64_t pattern = 0;
    Require(sceKernelWaitEventFlag(shared.flag, 0x4, EVF_WAITMODE_OR, &pattern, nullptr) == SCE_OK, "render wait");
    Require(scePthreadMutexUnlock(&shared.mutex) == SCE_OK, "render unlock");
    return nullptr;
}

static void* APS5_VABI Submit(void* arg) {
    auto& shared = *static_cast<Shared*>(arg);
    LibkernelNoteGuestCall_nid_no_patch("sceAgcDriverSubmitDcb");
    LibkernelNoteGuestCall_nid_no_patch("sceVideoOutSubmitFlip");
    Require(scePthreadMutexLock(&shared.mutex) == SCE_OK, "submit lock");
    Require(scePthreadMutexUnlock(&shared.mutex) == SCE_OK, "submit unlock");
    return nullptr;
}

static void* APS5_VABI Flip(void* arg) {
    auto& shared = *static_cast<Shared*>(arg);
    Require(scePthreadSemWait(&shared.sem) == SCE_OK, "flip wait");
    return nullptr;
}

static void* APS5_VABI Spin(void* arg) {
    auto& shared = *static_cast<Shared*>(arg);
    shared.spinning.store(true);
    while (!shared.stop.load(std::memory_order_relaxed)) {
    }
    return nullptr;
}

static bool Contains(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}

static bool DescribeAddress(std::uint64_t, std::uint64_t value, char* out, std::size_t capacity) noexcept {
    std::snprintf(out, capacity, "fake label holding 0x%llx", static_cast<unsigned long long>(value));
    return true;
}

static void DescribeState(char* out, std::size_t capacity) noexcept {
    std::snprintf(out, capacity, "fake driver state");
}

static void OtherState(char* out, std::size_t capacity) noexcept {
    std::snprintf(out, capacity, "other driver state");
}

static std::string ReportWhenBlocked() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::string report;
    for (;;) {
        report = WaitNotes::Report("test");
        if (Contains(report, "'render': in sceKernelWaitEventFlag") && Contains(report, "'submit': in scePthreadMutexLock") && Contains(report, "'flip': in scePthreadSemWait")) return report;
        Require(std::chrono::steady_clock::now() < deadline, "both threads were not noted as blocked", report);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

int main() {
    Shared shared;
    Require(scePthreadMutexInit(&shared.mutex, nullptr, "submit lock") == SCE_OK, "mutex init");
    Require(sceKernelCreateEventFlag(&shared.flag, "frame ready", EVF_ATTR_FIFO_MULTI, 0, nullptr) == SCE_OK, "flag create");
    Require(scePthreadSemInit(&shared.sem, 0, 0, "flip sem") == SCE_OK, "sem init");
    Pthread render = nullptr;
    Pthread submit = nullptr;
    Pthread flip = nullptr;
    Pthread spin = nullptr;
    Require(scePthreadCreate(&render, nullptr, Render, &shared, "render") == SCE_OK, "render create");
    while (!shared.locked.load()) std::this_thread::yield();
    Require(scePthreadCreate(&submit, nullptr, Submit, &shared, "submit") == SCE_OK, "submit create");
    Require(scePthreadCreate(&flip, nullptr, Flip, &shared, "flip") == SCE_OK, "flip create");
    Require(scePthreadCreate(&spin, nullptr, Spin, &shared, "spin") == SCE_OK, "spin create");
    while (!shared.spinning.load()) std::this_thread::yield();

    LibkernelRegisterWaitDescribers_nid_no_patch(DescribeAddress, DescribeState);
    auto report = ReportWhenBlocked();
    Require(Contains(report, "\n[guest waits] driver: fake driver state\n"), "driver state line", report);
    Require(Contains(report, "[guest waits] test: "), "report header", report);
    Require(Contains(report, "(0x4): event flag 'frame ready' holds 0x0"), "event flag described", report);
    Require(Contains(report, "1 waiter(s); never signaled"), "unsignaled flag", report);
    Require(Contains(report, ": mutex 'submit lock'; held by thread "), "mutex owner", report);
    Require(Contains(report, "'render'; called from "), "owner named", report);
    Require(Contains(report, "recent driver calls, oldest first: sceAgcDriverSubmitDcb "), "driver calls", report);
    Require(Contains(report, ", sceVideoOutSubmitFlip "), "driver call order", report);
    Require(Contains(report, ": POSIX semaphore count 0, 1 waiter(s); never signaled"), "semaphore described", report);
    Require(Contains(report, "'spin': in no noted wait"), "running thread", report);
#ifdef _WIN32
    Require(Contains(report, "'spin': in no noted wait; sampled at "), "running thread sampled", report);
    Require(Contains(report, "[guest waits]   registers: rax 0x") && Contains(report, " r15 0x") && Contains(report, " rip 0x"), "running thread registers", report);
    Require(Contains(report, "[guest waits]   8 bytes at each register that points at readable memory:") && Contains(report, " [rsp] 0x"), "memory at registers", report);
    Require(Contains(report, "[guest waits]   [rsp] 0x") && Contains(report, ": fake label holding 0x"), "register address described", report);
#else
    Require(!Contains(report, "registers: "), "no registers without sampling", report);
#endif

    Require(sceKernelSetEventFlag(shared.flag, 0x1) == SCE_OK, "set unrelated bit");
    report = ReportWhenBlocked();
    Require(Contains(report, "holds 0x1 (wanted bits in parentheses), 1 waiter(s); last signaled by a host thread "), "host signal noted", report);

    Require(sceKernelSetEventFlag(shared.flag, 0x4) == SCE_OK, "set wanted bit");
    Require(scePthreadSemPost(&shared.sem) == SCE_OK, "sem post");
    shared.stop.store(true);
    Require(scePthreadJoin(flip, nullptr) == SCE_OK, "flip join");
    Require(scePthreadJoin(spin, nullptr) == SCE_OK, "spin join");
    Require(scePthreadJoin(render, nullptr) == SCE_OK, "render join");
    Require(scePthreadJoin(submit, nullptr) == SCE_OK, "submit join");
    LibkernelUnregisterWaitDescribers_nid_no_patch(DescribeAddress, OtherState);
    report = WaitNotes::Report("after");
    Require(!Contains(report, "'render'"), "ended threads are not listed", report);
    Require(Contains(report, "[guest waits] driver: fake driver state"), "another state describer cannot unregister this one", report);
    LibkernelUnregisterWaitDescribers_nid_no_patch(DescribeAddress, DescribeState);
    report = WaitNotes::Report("after");
    Require(!Contains(report, "driver: "), "unregistered describers are not called", report);
    Require(sceKernelDeleteEventFlag(shared.flag) == SCE_OK, "flag delete");
    Require(scePthreadMutexDestroy(&shared.mutex) == SCE_OK, "mutex destroy");
    Require(scePthreadSemDestroy(&shared.sem) == SCE_OK, "sem destroy");
    return 0;
}
