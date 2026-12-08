#include "prx/libkernel/Pthread/include/WaitNotes.hpp"
#include "prx/libkernel/Pthread/include/Pthread.hpp"
#include "prx/libkernel/Time/include/TimedWait.hpp"
#include "prx/libc/include/FailureReport.hpp"
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace WaitNotes {

namespace {

void store(Note& note, const NoteView& view) noexcept {
    note.object.store(view.object, std::memory_order_relaxed);
    note.describe.store(view.describe, std::memory_order_relaxed);
    note.caller.store(view.caller, std::memory_order_relaxed);
    note.sinceNanos.store(view.sinceNanos, std::memory_order_relaxed);
    note.detail.store(view.detail, std::memory_order_relaxed);
    note.api.store(view.api, std::memory_order_release);
}

void append(std::string& out, const char* format, ...) {
    char line[512];
    va_list arguments;
    va_start(arguments, format);
    const int written = std::vsnprintf(line, sizeof(line), format, arguments);
    va_end(arguments);
    if (written > 0) out.append(line, std::min<std::size_t>(static_cast<std::size_t>(written), sizeof(line) - 1));
}

std::string place(std::uintptr_t address) {
    char text[320];
#ifdef _WIN32
    HMODULE module = nullptr;
    if (address != 0 && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCSTR>(address), &module) && module != nullptr) {
        char path[MAX_PATH] = "";
        const DWORD length = GetModuleFileNameA(module, path, sizeof(path));
        const char* base = path;
        for (DWORD index = 0; index < length; ++index) {
            if (path[index] == '\\' || path[index] == '/') base = path + index + 1;
        }
        std::snprintf(text, sizeof(text), "%s+0x%llx", base, static_cast<unsigned long long>(address - reinterpret_cast<std::uintptr_t>(module)));
        return text;
    }
#else
    Dl_info info{};
    if (address != 0 && dladdr(reinterpret_cast<void*>(address), &info) != 0 && info.dli_fname != nullptr) {
        const char* base = std::strrchr(info.dli_fname, '/');
        std::snprintf(text, sizeof(text), "%s+0x%llx", base != nullptr ? base + 1 : info.dli_fname, static_cast<unsigned long long>(address - reinterpret_cast<std::uintptr_t>(info.dli_fbase)));
        return text;
    }
#endif
    std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(address));
    return text;
}

const ThreadView* find(const std::vector<ThreadView>& threads, const void* note) {
    for (const auto& thread : threads) {
        if (thread.address == note) return &thread;
    }
    return nullptr;
}

const ThreadView* find(const std::vector<ThreadView>& threads, std::thread::id id) {
    for (const auto& thread : threads) {
        if (thread.threadId == id) return &thread;
    }
    return nullptr;
}

double millisecondsSince(std::uint64_t now, std::uint64_t then) {
    return now > then ? static_cast<double>(now - then) / 1e6 : 0.0;
}

void reportFailure() noexcept {
    LibkernelReportGuestWaits_nid_no_patch("failure report");
}

struct Registration {
    Registration() { LibcRegisterFailureReport_nid_no_patch(reportFailure); }
    ~Registration() { LibcUnregisterFailureReport_nid_no_patch(reportFailure); }
};

const Registration registration;

}

NoteView Read(const Note& note) noexcept {
    NoteView view;
    view.api = note.api.load(std::memory_order_acquire);
    view.object = note.object.load(std::memory_order_relaxed);
    view.describe = note.describe.load(std::memory_order_relaxed);
    view.caller = note.caller.load(std::memory_order_relaxed);
    view.sinceNanos = note.sinceNanos.load(std::memory_order_relaxed);
    view.detail = note.detail.load(std::memory_order_relaxed);
    view.lastApi = note.lastApi.load(std::memory_order_acquire);
    view.lastCaller = note.lastCaller.load(std::memory_order_relaxed);
    view.lastEndNanos = note.lastEndNanos.load(std::memory_order_relaxed);
    const auto next = note.nextCall.load(std::memory_order_acquire);
    for (std::size_t index = 0; index < RecentCalls; ++index) {
        const auto slot = (next + index) % RecentCalls;
        view.calls[index] = note.calls[slot].load(std::memory_order_relaxed);
        view.callNanos[index] = note.callNanos[slot].load(std::memory_order_relaxed);
    }
    return view;
}

Scope::Scope(const char* api, const void* object, Describe describe, const void* caller, std::uint64_t detail) noexcept : note(CurrentGuestWaitNote()) {
    if (note == nullptr) return;
    outer.api = note->api.load(std::memory_order_relaxed);
    outer.object = note->object.load(std::memory_order_relaxed);
    outer.describe = note->describe.load(std::memory_order_relaxed);
    outer.caller = note->caller.load(std::memory_order_relaxed);
    outer.sinceNanos = note->sinceNanos.load(std::memory_order_relaxed);
    outer.detail = note->detail.load(std::memory_order_relaxed);
    NoteView inner;
    inner.api = api;
    inner.object = object;
    inner.describe = describe;
    inner.caller = reinterpret_cast<std::uintptr_t>(caller);
    inner.sinceNanos = TimedWait::NowNanos();
    inner.detail = detail;
    store(*note, inner);
}

Scope::~Scope() {
    if (note == nullptr) return;
    if (outer.api == nullptr) {
        note->lastCaller.store(note->caller.load(std::memory_order_relaxed), std::memory_order_relaxed);
        note->lastEndNanos.store(TimedWait::NowNanos(), std::memory_order_relaxed);
        note->lastApi.store(note->api.load(std::memory_order_relaxed), std::memory_order_release);
    }
    store(*note, outer);
}

void Signal(LastSignal& signal) noexcept {
    signal.nanos.store(TimedWait::NowNanos(), std::memory_order_relaxed);
    signal.by.store(CurrentGuestWaitNote(), std::memory_order_release);
}

std::string Report(const char* reason) {
    bool complete = false;
    const auto threads = SnapshotGuestWaitNotes(complete);
    const auto now = TimedWait::NowNanos();
    std::string out;
    if (!complete) {
        append(out, "[guest waits] %s: the guest thread registry stayed locked for 200 ms; no threads listed\n", reason);
        return out;
    }
    append(out, "[guest waits] %s: %zu guest thread(s)\n", reason, threads.size());
    for (const auto& thread : threads) {
        const auto& note = thread.note;
        append(out, "[guest waits] thread %lld '%s': ", static_cast<long long>(thread.tid), thread.name.c_str());
        if (note.api == nullptr) {
            out += "in no noted wait";
            if (note.lastApi != nullptr) append(out, "; its last noted wait, %s from %s, ended %.1f ms ago", note.lastApi, place(note.lastCaller).c_str(), millisecondsSince(now, note.lastEndNanos));
            out += "\n";
        } else {
            append(out, "in %s for %.1f ms", note.api, millisecondsSince(now, note.sinceNanos));
            if (note.object != nullptr) append(out, " on %p", note.object);
            if (note.detail != 0) append(out, " (0x%llx)", static_cast<unsigned long long>(note.detail));
            if (note.describe != nullptr && note.object != nullptr) {
                Described described;
                note.describe(note.object, described);
                if (described.text[0] != 0) append(out, ": %s", described.text);
                if (described.owner != std::thread::id{}) {
                    const auto* owner = find(threads, described.owner);
                    if (owner != nullptr) append(out, "; held by thread %lld '%s'", static_cast<long long>(owner->tid), owner->name.c_str());
                    else out += "; held by a thread that is not a guest thread";
                }
                if (described.signal != nullptr) {
                    const auto* by = described.signal->by.load(std::memory_order_acquire);
                    const auto at = described.signal->nanos.load(std::memory_order_relaxed);
                    const auto* signaler = by != nullptr ? find(threads, by) : nullptr;
                    if (at == 0) out += "; never signaled";
                    else if (by == nullptr) append(out, "; last signaled by a host thread %.1f ms ago", millisecondsSince(now, at));
                    else if (signaler != nullptr) append(out, "; last signaled by thread %lld '%s' %.1f ms ago", static_cast<long long>(signaler->tid), signaler->name.c_str(), millisecondsSince(now, at));
                    else append(out, "; last signaled %.1f ms ago by a thread that has ended", millisecondsSince(now, at));
                }
            }
            append(out, "; called from %s\n", place(note.caller).c_str());
        }
        std::string calls;
        for (std::size_t index = 0; index < RecentCalls; ++index) {
            if (note.calls[index] == nullptr) continue;
            append(calls, "%s%s %.1f ms ago", calls.empty() ? "" : ", ", note.calls[index], millisecondsSince(now, note.callNanos[index]));
        }
        if (!calls.empty()) append(out, "[guest waits]   recent driver calls, oldest first: %s\n", calls.c_str());
    }
    return out;
}

}

extern "C" void LibkernelNoteGuestCall_nid_no_patch(const char* api) noexcept {
    auto* note = CurrentGuestWaitNote();
    if (note == nullptr) return;
    const auto slot = note->nextCall.load(std::memory_order_relaxed) % WaitNotes::RecentCalls;
    note->calls[slot].store(api, std::memory_order_relaxed);
    note->callNanos[slot].store(TimedWait::NowNanos(), std::memory_order_relaxed);
    note->nextCall.store(static_cast<std::uint32_t>(slot + 1), std::memory_order_release);
}

extern "C" void LibkernelReportGuestWaits_nid_no_patch(const char* reason) noexcept {
    try {
        const auto text = WaitNotes::Report(reason);
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
    } catch (...) {
        static constexpr char failed[] = "[guest waits] report failed\n";
        std::fwrite(failed, 1, sizeof(failed) - 1, stderr);
    }
}
