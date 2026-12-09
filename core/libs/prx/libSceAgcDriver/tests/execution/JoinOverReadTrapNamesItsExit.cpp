#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "VulkanTestDevice.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace {

using namespace AgcDriver::Graphics;
namespace Memory = AgcDriver::GuestMemory;

#if defined(__linux__)
constexpr std::size_t Piece = 65536;
constexpr std::size_t Low = std::size_t{16} << 20u;
constexpr std::size_t Bytes = std::size_t{64} << 20u;

void ResolveUnderTheGpuMutex(std::uintptr_t, std::uintptr_t) {
    const std::lock_guard lock(Memory::GpuMutex());
}

class StderrCapture {
public:
    StderrCapture() {
        std::fflush(stderr);
        file = std::tmpfile();
        if (file == nullptr) throw std::runtime_error("cannot open a temporary file for stderr");
        saved = dup(fileno(stderr));
        dup2(fileno(file), fileno(stderr));
    }

    std::string Finish() {
        std::fflush(stderr);
        dup2(saved, fileno(stderr));
        close(saved);
        std::rewind(file);
        std::string text;
        char buffer[4096];
        for (std::size_t read = 0; (read = std::fread(buffer, 1, sizeof(buffer), file)) != 0;) text.append(buffer, read);
        std::fclose(file);
        std::fwrite(text.data(), 1, text.size(), stderr);
        return text;
    }

private:
    std::FILE* file = nullptr;
    int saved = -1;
};

int JoinOverReadTrapNamesItsExit() {
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    if (!GuestWriteWatch::GuestWriteWatchSetReadTrapResolver_nid_postfix(&ResolveUnderTheGpuMutex)) {
        std::cout << "skipped, the host lacks the userfaultfd write watch read traps need\n";
        return VulkanTestSkipped;
    }
    GuestWriteWatch::GuestWriteWatchSetReadTrapBypass_nid_postfix(&LabelTrapBypassed);
    auto context = device->graphicsContext();
    if (context.hostImportAlignment == 0) {
        std::cout << "skipped, the device has no host imports\n";
        return VulkanTestSkipped;
    }
    context.hostImportAlignment = Piece;
    SetImportWatch(context, ImportWatch::Unwatch);
    SetHostImportWindow(std::uint64_t{8} << 20u);
    void* block = ::operator new(Bytes, std::align_val_t{Piece});
    std::memset(block, 0x5a, Bytes);
    const auto first = reinterpret_cast<std::uintptr_t>(block);
    auto* high = static_cast<std::byte*>(block) + Low;
    GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, Bytes);
    {
        auto* mutation = GuestAllocations::GuestAllocationsBegin_nid_postfix();
        GuestAllocations::GuestAllocationsAdd_nid_postfix(mutation, block, Low, true, false, true);
        GuestAllocations::GuestAllocationsAdd_nid_postfix(mutation, high, Bytes - Low, true, false, true);
        GuestAllocations::GuestAllocationsEnd_nid_postfix(mutation);
    }
    const auto page = static_cast<std::size_t>(::getpagesize());
    const auto trap = first + Bytes / 2;
    if (!GuestWriteWatch::GuestWriteWatchTrapReads_nid_postfix(trap, page)) throw std::runtime_error("a page of the second allocation was not trapped");
    const auto straddle = first + Low - 64;
    std::string text;
    bool trappedJoin = false;
    {
        StderrCapture capture;
        {
            const std::lock_guard gpu(Memory::GpuMutex());
            trappedJoin = HostImportJoinedFor(context, straddle, 128) != nullptr;
        }
        text = capture.Finish();
    }
    GuestWriteWatch::GuestWriteWatchReleaseReads_nid_postfix(trap, page);
    bool joined = false;
    {
        const std::lock_guard gpu(Memory::GpuMutex());
        joined = HostImportJoinedFor(context, straddle, 128) != nullptr;
    }
    ClearHostImports(context.device);
    {
        auto* mutation = GuestAllocations::GuestAllocationsBegin_nid_postfix();
        GuestAllocations::GuestAllocationsRemove_nid_postfix(mutation, block);
        GuestAllocations::GuestAllocationsRemove_nid_postfix(mutation, high);
        GuestAllocations::GuestAllocationsEnd_nid_postfix(mutation);
    }
    GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(block, Bytes);
    SetHostImportWindow(0);
    ::operator delete(block, std::align_val_t{Piece});
    if (trappedJoin) throw std::runtime_error("a join over a read-trapped page was made");
    char expected[160];
    std::snprintf(expected, sizeof(expected), "host import of 0x%llx+0x%llx (64 MiB, a join across allocations, by join) not made: read traps over its pages", static_cast<unsigned long long>(first), static_cast<unsigned long long>(Bytes));
    if (text.find(expected) == std::string::npos) throw std::runtime_error("a join refused over a read trap printed no line naming that exit");
    if (!joined) throw std::runtime_error("the join was not made once the read trap was gone");
    std::cout << "a join refused over a read trap named that exit, and was made once the trap was gone\n";
    return 0;
}
#endif

}

int main() {
    try {
#if defined(__linux__)
        return JoinOverReadTrapNamesItsExit();
#else
        std::cout << "skipped, the read traps this test sets are the Linux ones\n";
        return 77;
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
