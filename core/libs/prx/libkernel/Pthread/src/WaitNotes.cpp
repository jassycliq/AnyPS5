#include "prx/libkernel/Pthread/include/WaitNotes.hpp"
#include "prx/libkernel/Pthread/include/Pthread.hpp"
#include "prx/libkernel/Time/include/TimedWait.hpp"
#include "prx/libc/include/FailureReport.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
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

class Line {
public:
    Line(Sink sink, void* context) noexcept : sink(sink), context(context) {}

    void Add(const char* format, ...) noexcept {
        if (length >= sizeof(text) - 2) return;
        va_list arguments;
        va_start(arguments, format);
        const int added = std::vsnprintf(text + length, sizeof(text) - 1 - length, format, arguments);
        va_end(arguments);
        if (added > 0) length = std::min(length + static_cast<std::size_t>(added), sizeof(text) - 2);
    }

    void AddMilliseconds(std::uint64_t now, std::uint64_t then) noexcept {
        const auto tenths = now > then ? (now - then) / 100000u : 0u;
        Add("%llu.%llu ms", static_cast<unsigned long long>(tenths / 10), static_cast<unsigned long long>(tenths % 10));
    }

    void AddPlace(std::uintptr_t address) noexcept {
#ifdef _WIN32
        HMODULE module = nullptr;
        if (address != 0 && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCSTR>(address), &module) && module != nullptr) {
            char path[MAX_PATH] = "";
            const DWORD written = GetModuleFileNameA(module, path, sizeof(path));
            const char* base = path;
            for (DWORD index = 0; index < written; ++index) {
                if (path[index] == '\\' || path[index] == '/') base = path + index + 1;
            }
            Add("%s+0x%llx", base, static_cast<unsigned long long>(address - reinterpret_cast<std::uintptr_t>(module)));
            return;
        }
#else
        Dl_info info{};
        if (address != 0 && dladdr(reinterpret_cast<void*>(address), &info) != 0 && info.dli_fname != nullptr) {
            const char* base = std::strrchr(info.dli_fname, '/');
            Add("%s+0x%llx", base != nullptr ? base + 1 : info.dli_fname, static_cast<unsigned long long>(address - reinterpret_cast<std::uintptr_t>(info.dli_fbase)));
            return;
        }
#endif
        Add("0x%llx", static_cast<unsigned long long>(address));
    }

    void Write() noexcept {
        text[length] = '\n';
        sink(text, length + 1, context);
        length = 0;
    }

private:
    Sink sink;
    void* context;
    char text[1024];
    std::size_t length = 0;
};

const ThreadView* find(std::span<const ThreadView> threads, const void* note) noexcept {
    for (const auto& thread : threads) {
        if (thread.address == note) return &thread;
    }
    return nullptr;
}

const ThreadView* find(std::span<const ThreadView> threads, std::thread::id id) noexcept {
    for (const auto& thread : threads) {
        if (thread.threadId == id) return &thread;
    }
    return nullptr;
}

void describeWait(Line& line, std::span<const ThreadView> threads, const NoteView& note, std::uint64_t now) noexcept {
    line.Add("in %s for ", note.api);
    line.AddMilliseconds(now, note.sinceNanos);
    if (note.object != nullptr) line.Add(" on %p", note.object);
    if (note.detail != 0) line.Add(" (0x%llx)", static_cast<unsigned long long>(note.detail));
    if (note.describe != nullptr && note.object != nullptr) {
        Described described;
        note.describe(note.object, described);
        if (described.text[0] != 0) line.Add(": %s", described.text);
        if (described.owner != std::thread::id{}) {
            const auto* owner = find(threads, described.owner);
            if (owner != nullptr) line.Add("; held by thread %lld '%s'", static_cast<long long>(owner->tid), owner->name);
            else line.Add("; held by a thread that is not a guest thread");
        }
        if (described.signal != nullptr) {
            const auto* by = described.signal->by.load(std::memory_order_acquire);
            const auto at = described.signal->nanos.load(std::memory_order_relaxed);
            const auto* signaler = by != nullptr ? find(threads, by) : nullptr;
            if (at == 0) {
                line.Add("; never signaled");
            } else {
                if (by == nullptr) line.Add("; last signaled by a host thread ");
                else if (signaler != nullptr) line.Add("; last signaled by thread %lld '%s' ", static_cast<long long>(signaler->tid), signaler->name);
                else line.Add("; last signaled by a thread that has ended ");
                line.AddMilliseconds(now, at);
                line.Add(" ago");
            }
        }
    }
    line.Add("; called from ");
    line.AddPlace(note.caller);
}

void describeRunning(Line& line, const ThreadView& thread, std::uint64_t now) noexcept {
    const auto& note = thread.note;
    line.Add("in no noted wait");
    if (note.lastApi != nullptr) {
        line.Add("; its last noted wait, %s from ", note.lastApi);
        line.AddPlace(note.lastCaller);
        line.Add(", ended ");
        line.AddMilliseconds(now, note.lastEndNanos);
        line.Add(" ago");
    }
    if (thread.pcCount == 0) return;
    std::array<bool, PcSamples> counted{};
    line.Add("; sampled at ");
    for (std::size_t index = 0; index < thread.pcCount; ++index) {
        if (counted[index]) continue;
        std::size_t hits = 0;
        for (std::size_t other = index; other < thread.pcCount; ++other) {
            if (thread.pcs[other] != thread.pcs[index]) continue;
            counted[other] = true;
            ++hits;
        }
        if (index != 0) line.Add(", ");
        line.AddPlace(thread.pcs[index]);
        line.Add(" x%zu", hits);
    }
}

std::atomic<AddressDescriber> addressDescriber{nullptr};
std::atomic<StateDescriber> stateDescriber{nullptr};

void describeRegisters(Line& line, const ThreadView& thread) noexcept {
    line.Add("[guest waits]   registers:");
    for (std::size_t index = 0; index < Registers; ++index) line.Add(" %s 0x%llx", RegisterNames[index], static_cast<unsigned long long>(thread.registers[index]));
    line.Write();
    if (thread.pointedRead == 0) {
        line.Add("[guest waits]   no register points at readable memory");
        line.Write();
        return;
    }
    line.Add("[guest waits]   8 bytes at each register that points at readable memory:");
    for (std::size_t index = 0; index < Registers; ++index) {
        if ((thread.pointedRead & (1u << index)) != 0) line.Add(" [%s] 0x%llx", RegisterNames[index], static_cast<unsigned long long>(thread.pointed[index]));
    }
    line.Write();
    const auto describer = addressDescriber.load(std::memory_order_acquire);
    if (describer == nullptr) return;
    bool described = false;
    for (std::size_t index = 0; index < Registers; ++index) {
        if ((thread.pointedRead & (1u << index)) == 0) continue;
        bool repeated = false;
        for (std::size_t earlier = 0; earlier < index && !repeated; ++earlier) repeated = (thread.pointedRead & (1u << earlier)) != 0 && thread.registers[earlier] == thread.registers[index];
        if (repeated) continue;
        char text[640] = "";
        if (!describer(thread.registers[index], thread.pointed[index], text, sizeof(text))) continue;
        line.Add("[guest waits]   [%s] 0x%llx: %s", RegisterNames[index], static_cast<unsigned long long>(thread.registers[index]), text);
        line.Write();
        described = true;
    }
    if (!described) {
        line.Add("[guest waits]   no register points at an address in the driver's label write history");
        line.Write();
    }
}

void writeStderr(const char* text, std::size_t length, void*) {
#ifdef _WIN32
    const HANDLE handle = GetStdHandle(STD_ERROR_HANDLE);
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE) return;
    DWORD written = 0;
    WriteFile(handle, text, static_cast<DWORD>(length), &written, nullptr);
#else
    while (length != 0) {
        const auto written = ::write(2, text, length);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return;
        text += written;
        length -= static_cast<std::size_t>(written);
    }
#endif
}

void appendString(const char* text, std::size_t length, void* context) {
    static_cast<std::string*>(context)->append(text, length);
}

void reportFailure() noexcept {
    LibkernelReportGuestWaits_nid_no_patch("failure report");
}

struct Registration {
    Registration() {
        PrepareGuestWaitNotes();
        LibcRegisterFailureReport_nid_no_patch(reportFailure);
    }
    ~Registration() { LibcUnregisterFailureReport_nid_no_patch(reportFailure); }
};

const Registration registration;

std::atomic<bool> reporting{false};
ThreadView reportThreads[MaxThreads];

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

void Name(Note& note, const char* name, std::size_t length) noexcept {
    std::array<std::uint64_t, NameWords> words{};
    std::memcpy(words.data(), name, std::min(length, sizeof(words)));
    for (std::size_t index = 0; index < NameWords; ++index) note.name[index].store(words[index], std::memory_order_relaxed);
}

void ReadName(const Note& note, char* out, std::size_t capacity) noexcept {
    if (capacity == 0) return;
    std::array<std::uint64_t, NameWords> words{};
    for (std::size_t index = 0; index < NameWords; ++index) words[index] = note.name[index].load(std::memory_order_relaxed);
    const auto length = std::min(capacity - 1, sizeof(words));
    std::memcpy(out, words.data(), length);
    out[length] = '\0';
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

void Report(const char* reason, Sink sink, void* context) noexcept {
    Line line(sink, context);
    if (reporting.exchange(true, std::memory_order_acquire)) {
        line.Add("[guest waits] %s: another report is being written", reason);
        line.Write();
        return;
    }
    bool complete = false;
    const auto count = SnapshotGuestWaitNotes(reportThreads, complete);
    const std::span<const ThreadView> threads(reportThreads, count);
    const auto now = TimedWait::NowNanos();
    if (!complete && count == 0) {
        line.Add("[guest waits] %s: the guest thread registry stayed locked for 200 ms; no threads listed", reason);
        line.Write();
        reporting.store(false, std::memory_order_release);
        return;
    }
    line.Add("[guest waits] %s: %zu guest thread(s)%s", reason, count, complete ? "" : ", list cut short");
    line.Write();
    for (const auto& thread : threads) {
        const auto& note = thread.note;
        line.Add("[guest waits] thread %lld '%s': ", static_cast<long long>(thread.tid), thread.name);
        if (note.api == nullptr) describeRunning(line, thread, now);
        else describeWait(line, threads, note, now);
        line.Write();
        if (thread.returnCount != 0) {
            line.Add("[guest waits]   return addresses on its stack, innermost first: ");
            for (std::size_t index = 0; index < thread.returnCount; ++index) {
                if (index != 0) line.Add(", ");
                line.AddPlace(thread.returns[index]);
            }
            line.Write();
        }
        if (thread.registersRead) describeRegisters(line, thread);
        bool calls = false;
        for (std::size_t index = 0; index < RecentCalls; ++index) {
            if (note.calls[index] == nullptr) continue;
            line.Add("%s%s ", calls ? ", " : "[guest waits]   recent driver calls, oldest first: ", note.calls[index]);
            line.AddMilliseconds(now, note.callNanos[index]);
            line.Add(" ago");
            calls = true;
        }
        if (calls) line.Write();
    }
    if (const auto describer = stateDescriber.load(std::memory_order_acquire)) {
        char text[768] = "";
        describer(text, sizeof(text));
        if (text[0] != 0) {
            line.Add("[guest waits] driver: %s", text);
            line.Write();
        }
    }
    reporting.store(false, std::memory_order_release);
}

std::string Report(const char* reason) {
    std::string out;
    Report(reason, appendString, &out);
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
    WaitNotes::Report(reason, WaitNotes::writeStderr, nullptr);
}

extern "C" void LibkernelRegisterWaitDescribers_nid_no_patch(WaitNotes::AddressDescriber address, WaitNotes::StateDescriber state) noexcept {
    WaitNotes::addressDescriber.store(address, std::memory_order_release);
    WaitNotes::stateDescriber.store(state, std::memory_order_release);
}

extern "C" void LibkernelUnregisterWaitDescribers_nid_no_patch(WaitNotes::AddressDescriber address, WaitNotes::StateDescriber state) noexcept {
    WaitNotes::addressDescriber.compare_exchange_strong(address, nullptr, std::memory_order_acq_rel);
    WaitNotes::stateDescriber.compare_exchange_strong(state, nullptr, std::memory_order_acq_rel);
}
