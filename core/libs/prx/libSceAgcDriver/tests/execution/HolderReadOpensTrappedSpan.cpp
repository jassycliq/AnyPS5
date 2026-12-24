#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

constexpr int Skipped = 77;

void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

#if defined(__linux__)
constexpr std::size_t Pages = 64;

std::atomic<unsigned> resolves{0};

void ResolveUnderTheGpuMutex(std::uintptr_t, std::uintptr_t) {
    const std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    resolves.fetch_add(1, std::memory_order_acq_rel);
}

int HolderReadOpensTheTrappedSpanAtOnce() {
    if (!GuestWriteWatch::GuestWriteWatchSetReadTrapResolver_nid_postfix(&ResolveUnderTheGpuMutex)) {
        std::cout << "skipped, the host lacks the userfaultfd write watch read traps need\n";
        return Skipped;
    }
    GuestWriteWatch::GuestWriteWatchSetReadTrapBypass_nid_postfix(&AgcDriver::Graphics::LabelTrapBypassed);
    const auto page = static_cast<std::size_t>(::getpagesize());
    const auto bytes = Pages * page;
    void* mapped = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    Require(mapped != MAP_FAILED, "cannot map the test range");
    auto* base = static_cast<std::uint8_t*>(mapped);
    for (std::size_t index = 0; index < bytes; ++index) base[index] = static_cast<std::uint8_t>(index * 13u + index / page);
    const std::vector<std::uint8_t> expected(base, base + bytes);
    GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(base, bytes);
    const auto begin = reinterpret_cast<std::uintptr_t>(base);
    Require(GuestWriteWatch::GuestWriteWatchCovers_nid_postfix(begin, bytes), "the test range is not watched");
    for (std::size_t index = 0; index < Pages; index += 2) Require(GuestWriteWatch::GuestWriteWatchTrapReads_nid_postfix(begin + index * page, page), "a page of the test range was not trapped");
    std::uint64_t faultsBefore = 0;
    std::uint64_t spanBefore = 0;
    GuestWriteWatch::GuestWriteWatchReadTrapOpens_nid_postfix(&faultsBefore, &spanBefore);
    std::vector<std::byte> copy(bytes);
    std::atomic<bool> read{false};
    std::thread holder([&] {
        const std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        AgcDriver::GuestMemory::Read(begin, std::span<std::byte>(copy));
        read.store(true, std::memory_order_release);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!read.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!read.load(std::memory_order_acquire)) {
        std::cerr << "a GPU mutex holder's read of read-trapped pages did not finish within 20 s\n";
        std::_Exit(1);
    }
    holder.join();
    std::uint64_t faultsAfter = 0;
    std::uint64_t spanAfter = 0;
    GuestWriteWatch::GuestWriteWatchReadTrapOpens_nid_postfix(&faultsAfter, &spanAfter);
    for (std::size_t index = 0; index < Pages; index += 2) GuestWriteWatch::GuestWriteWatchReleaseReads_nid_postfix(begin + index * page, page);
    Require(std::memcmp(copy.data(), expected.data(), bytes) == 0, "the GPU mutex holder's read did not see the bytes under the traps");
    Require(faultsAfter == faultsBefore, "the GPU mutex holder's read still opened trapped pages one fault at a time");
    Require(spanAfter - spanBefore == Pages / 2, "the GPU mutex holder's read did not open every trapped page of its span in one pass");
    Require(resolves.load(std::memory_order_acquire) == 0u, "a page the GPU mutex holder read was resolved instead of read through the bypass");
    GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(base, bytes);
    ::munmap(base, bytes);
    std::cout << "holder read opened " << spanAfter - spanBefore << " trapped pages in one pass\n";
    return 0;
}
#endif

}

int main() {
    try {
#if defined(__linux__)
        return HolderReadOpensTheTrappedSpanAtOnce();
#else
        std::cout << "skipped, the label read trap bypass this test drives is the Linux one\n";
        return Skipped;
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
