#ifndef CORE_LIBS_PRX_LIBKERNEL_PTHREAD_INCLUDE_WAITNOTES_HPP
#define CORE_LIBS_PRX_LIBKERNEL_PTHREAD_INCLUDE_WAITNOTES_HPP

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>

namespace WaitNotes {

struct LastSignal {
    std::atomic<const void*> by{nullptr};
    std::atomic<std::uint64_t> nanos{0};
};

struct Described {
    char text[192] = "";
    std::thread::id owner{};
    const LastSignal* signal = nullptr;
};

using Describe = void (*)(const void* object, Described& out);

constexpr std::size_t RecentCalls = 8;

struct Note {
    std::atomic<const char*> api{nullptr};
    std::atomic<const void*> object{nullptr};
    std::atomic<Describe> describe{nullptr};
    std::atomic<std::uintptr_t> caller{0};
    std::atomic<std::uint64_t> sinceNanos{0};
    std::atomic<std::uint64_t> detail{0};
    std::atomic<const char*> lastApi{nullptr};
    std::atomic<std::uintptr_t> lastCaller{0};
    std::atomic<std::uint64_t> lastEndNanos{0};
    std::array<std::atomic<const char*>, RecentCalls> calls{};
    std::array<std::atomic<std::uint64_t>, RecentCalls> callNanos{};
    std::atomic<std::uint32_t> nextCall{0};
};

struct NoteView {
    const char* api = nullptr;
    const void* object = nullptr;
    Describe describe = nullptr;
    std::uintptr_t caller = 0;
    std::uint64_t sinceNanos = 0;
    std::uint64_t detail = 0;
    const char* lastApi = nullptr;
    std::uintptr_t lastCaller = 0;
    std::uint64_t lastEndNanos = 0;
    std::array<const char*, RecentCalls> calls{};
    std::array<std::uint64_t, RecentCalls> callNanos{};
};

struct ThreadView {
    std::int64_t tid = 0;
    std::string name;
    std::thread::id threadId{};
    const Note* address = nullptr;
    NoteView note;
};

class Scope {
public:
    Scope(const char* api, const void* object, Describe describe, const void* caller, std::uint64_t detail = 0) noexcept;
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Note* note;
    NoteView outer;
};

NoteView Read(const Note& note) noexcept;
void Signal(LastSignal& signal) noexcept;
std::string Report(const char* reason);

}

extern "C" void LibkernelNoteGuestCall_nid_no_patch(const char* api) noexcept;
extern "C" void LibkernelReportGuestWaits_nid_no_patch(const char* reason) noexcept;

#endif
