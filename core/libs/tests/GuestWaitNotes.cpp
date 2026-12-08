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
    std::atomic<bool> locked{false};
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

static bool Contains(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}

static std::string ReportWhenBlocked() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::string report;
    for (;;) {
        report = WaitNotes::Report("test");
        if (Contains(report, "'render': in sceKernelWaitEventFlag") && Contains(report, "'submit': in scePthreadMutexLock")) return report;
        Require(std::chrono::steady_clock::now() < deadline, "both threads were not noted as blocked", report);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

int main() {
    Shared shared;
    Require(scePthreadMutexInit(&shared.mutex, nullptr, "submit lock") == SCE_OK, "mutex init");
    Require(sceKernelCreateEventFlag(&shared.flag, "frame ready", EVF_ATTR_FIFO_MULTI, 0, nullptr) == SCE_OK, "flag create");
    Pthread render = nullptr;
    Pthread submit = nullptr;
    Require(scePthreadCreate(&render, nullptr, Render, &shared, "render") == SCE_OK, "render create");
    while (!shared.locked.load()) std::this_thread::yield();
    Require(scePthreadCreate(&submit, nullptr, Submit, &shared, "submit") == SCE_OK, "submit create");

    auto report = ReportWhenBlocked();
    Require(Contains(report, "[guest waits] test: "), "report header", report);
    Require(Contains(report, "(0x4): event flag 'frame ready' holds 0x0"), "event flag described", report);
    Require(Contains(report, "1 waiter(s); never signaled"), "unsignaled flag", report);
    Require(Contains(report, ": mutex 'submit lock'; held by thread "), "mutex owner", report);
    Require(Contains(report, "'render'; called from "), "owner named", report);
    Require(Contains(report, "recent driver calls, oldest first: sceAgcDriverSubmitDcb "), "driver calls", report);
    Require(Contains(report, ", sceVideoOutSubmitFlip "), "driver call order", report);

    Require(sceKernelSetEventFlag(shared.flag, 0x1) == SCE_OK, "set unrelated bit");
    report = ReportWhenBlocked();
    Require(Contains(report, "holds 0x1 (wanted bits in parentheses), 1 waiter(s); last signaled by a host thread "), "host signal noted", report);

    Require(sceKernelSetEventFlag(shared.flag, 0x4) == SCE_OK, "set wanted bit");
    Require(scePthreadJoin(render, nullptr) == SCE_OK, "render join");
    Require(scePthreadJoin(submit, nullptr) == SCE_OK, "submit join");
    report = WaitNotes::Report("after");
    Require(!Contains(report, "'render'"), "ended threads are not listed", report);
    Require(sceKernelDeleteEventFlag(shared.flag) == SCE_OK, "flag delete");
    Require(scePthreadMutexDestroy(&shared.mutex) == SCE_OK, "mutex destroy");
    return 0;
}
