#ifndef CORE_LIBS_PRX_LIBKERNEL_PTHREAD_INCLUDE_WAITNOTES_HPP
#define CORE_LIBS_PRX_LIBKERNEL_PTHREAD_INCLUDE_WAITNOTES_HPP

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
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
constexpr std::size_t NameWords = 4;
constexpr std::size_t PcSamples = 8;
constexpr std::size_t StackReturns = 10;
constexpr std::size_t MaxThreads = 512;
constexpr std::size_t Registers = 17;
inline constexpr const char* RegisterNames[Registers] = {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "rip"};

using AddressDescriber = bool (*)(std::uint64_t address, std::uint64_t value, char* out, std::size_t capacity) noexcept;
using StateDescriber = void (*)(char* out, std::size_t capacity) noexcept;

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
    std::array<std::atomic<std::uint64_t>, NameWords> name{};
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
    char name[NameWords * sizeof(std::uint64_t) + 1] = "";
    std::thread::id threadId{};
    const Note* address = nullptr;
    NoteView note;
    std::array<std::uintptr_t, PcSamples> pcs{};
    std::size_t pcCount = 0;
    std::array<std::uintptr_t, StackReturns> returns{};
    std::size_t returnCount = 0;
    bool registersRead = false;
    std::array<std::uint64_t, Registers> registers{};
    std::array<std::uint64_t, Registers> pointed{};
    std::uint32_t pointedRead = 0;
};

using Sink = void (*)(const char* text, std::size_t length, void* context);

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
void Name(Note& note, const char* name, std::size_t length) noexcept;
void ReadName(const Note& note, char* out, std::size_t capacity) noexcept;
void Signal(LastSignal& signal) noexcept;
void Report(const char* reason, Sink sink, void* context) noexcept;
std::string Report(const char* reason);

}

extern "C" void LibkernelNoteGuestCall_nid_no_patch(const char* api) noexcept;
extern "C" void LibkernelReportGuestWaits_nid_no_patch(const char* reason) noexcept;
extern "C" void LibkernelRegisterWaitDescribers_nid_no_patch(WaitNotes::AddressDescriber address, WaitNotes::StateDescriber state) noexcept;
extern "C" void LibkernelUnregisterWaitDescribers_nid_no_patch(WaitNotes::AddressDescriber address, WaitNotes::StateDescriber state) noexcept;

#endif
