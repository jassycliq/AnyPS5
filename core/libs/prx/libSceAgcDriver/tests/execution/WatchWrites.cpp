#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/WriteWatch.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "prx/libc/include/Shutdown.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#include "ExecutionHelpers.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using AgcDriver::Graphics::ColorTargetLayout;
using AgcDriver::Graphics::ColorTileMode;
using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::Recorder;
using ShaderRecompiler::ShaderStage;
namespace WriteWatch = AgcDriver::Graphics::WriteWatch;

constexpr std::uint64_t WatchedAddress = 0x7a0000u;
constexpr std::uint64_t WriterAddress = 0x7b0000u;
constexpr std::uint64_t CopyProgramAddress = 0x7c0000u;
constexpr std::uint64_t StampedAddress = 0x7d0000u;
constexpr std::uint64_t VertexAddress = 0x7c8000u;
constexpr std::uint64_t PixelAddress = 0x7e0000u;
constexpr std::uint64_t OtherPixelAddress = 0x7e8000u;
constexpr std::uint32_t WatchedValue = 0xa1a2a3a4u;
constexpr std::uint32_t WriterValue = 0xb1b2b3b4u;
constexpr std::uint32_t LabelValue = 0xc1c2c3c4u;
constexpr std::size_t Unit = 65536;
constexpr std::size_t InPlaceOffset = 0;
constexpr std::uint32_t InPlaceBytes = 8192;
constexpr std::size_t StagedOffset = 32768;
constexpr std::uint32_t StagedBytes = 32768;
constexpr std::size_t LabelOffset = 0x1000;
constexpr std::size_t CopyOffset = 0x1800;
constexpr std::size_t CopySourceOffset = 0x4000;
constexpr std::size_t CopyBytes = 64;
constexpr std::size_t FillOffset = 0x1c00;
constexpr std::size_t FillBytes = 0x100;
constexpr std::size_t PacketOffset = 0x1e00;
constexpr std::size_t GuestLabelOffset = 0x1f00;
constexpr std::size_t GuestStoreOffset = 0x100;
constexpr std::size_t PixelOutputOffset = 0x100;
constexpr std::uint32_t PixelStoredBytes = 8;
constexpr std::uint32_t TargetWidth = 64;
constexpr std::uint32_t TargetHeight = 32;
constexpr std::size_t DmaBytes = 0x20000;
constexpr std::size_t DmaWatchedOffset = 0x1000;
constexpr std::size_t DmaWatchedBytes = 0x1000;

alignas(256) constexpr std::array<std::uint32_t, 8> WatchedCode{
    0x7e000280, 0x7e0202ff, WatchedValue, 0xe0701004, 0x80000100, 0xe0701008, 0x80000100, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 8> WriterCode{
    0x7e000280, 0x7e0202ff, WriterValue, 0xe0701004, 0x80000100, 0xe0701008, 0x80000100, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 25> MarkerLoopCode{
    0x7e000280, 0xbe840380, 0xe0305000, 0x80000100, 0xbf8c3f70, 0x7d840280, 0xbf86000b, 0x80048104,
    0xbf0aff04, 0x40000u, 0xbf85fff7, 0x7e020283, 0x7e040204, 0xe0701004, 0x80000100, 0xe0701008,
    0x80000200, 0xbf810000, 0x7e020282, 0x7e040204, 0xe0701004, 0x80000100, 0xe0701008, 0x80000200,
    0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 6> VertexCode{
    0xe0382000, 0x80000005, 0xbf8c3f70, 0xf80008cf, 0x03020100, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 9> PixelStoreCode{
    0x7e020280, 0x7e0402f2, 0x7e0602f2, 0xe0741000, 0x80000201, 0x7e0e02f2, 0xf800180f, 0x07070707, 0xbf810000,
};

constexpr std::array<std::array<float, 4>, 3> Triangle{{
    {-1.0f, -1.0f, 0.5f, 1.0f}, {3.0f, -1.0f, 0.5f, 1.0f}, {-1.0f, 3.0f, 0.5f, 1.0f}
}};

const ColorTargetLayout TargetLayout(TargetWidth, TargetHeight, ColorTileMode::RenderTarget, 4);

alignas(256) std::array<std::uint32_t, 4> Words{};

// Carried shadows are kept only over a region whose guest views the write watch (Linux) or the
// guest arena (Windows) can list; elsewhere the region is copied back each time instead.
bool GuestViewsListed(std::uint64_t address, std::size_t bytes) {
    std::array<std::uintptr_t, 64> ranges{};
    std::size_t count = 0;
    std::uint64_t stamp = 0;
#ifdef _WIN32
    return GuestArena::GuestArenaAliasRanges_nid_no_patch(static_cast<std::uintptr_t>(address), bytes, ranges.data(), ranges.size() / 2, &count, &stamp) && count != 0;
#else
    return GuestWriteWatch::GuestWriteWatchAliasRanges_nid_postfix(static_cast<std::uintptr_t>(address), bytes, ranges.data(), ranges.size() / 2, &count, &stamp) && count != 0;
#endif
}

class Block {
public:
    explicit Block(std::size_t bytes = Unit) : size((bytes + Unit - 1) / Unit * Unit) {
#ifdef _WIN32
        data = static_cast<std::byte*>(GuestArena::GuestArenaAllocate_nid_postfix(size, Unit));
        Require(data != nullptr, "watch writes: cannot reserve guest arena memory");
        GuestArena::GuestArenaCommit_nid_postfix(data, size, PAGE_READWRITE, size);
#else
        void* raw = mmap(nullptr, size + Unit, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        Require(raw != MAP_FAILED, "watch writes: cannot map guest memory");
        const auto begin = reinterpret_cast<std::uintptr_t>(raw);
        const auto aligned = (begin + Unit - 1) & ~(static_cast<std::uintptr_t>(Unit) - 1);
        if (aligned != begin) munmap(raw, aligned - begin);
        if (aligned + size != begin + size + Unit) munmap(reinterpret_cast<void*>(aligned + size), begin + Unit - aligned);
        data = reinterpret_cast<std::byte*>(aligned);
        GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(data, size);
#endif
        std::fill_n(data, size, std::byte{0});
        GuestAllocations::Mutation().Add(data, size, true, true, true);
    }
    ~Block() {
        GuestAllocations::Mutation().Remove(data);
#ifdef _WIN32
        GuestArena::GuestArenaReset_nid_postfix(data, size);
        GuestArena::GuestArenaRelease_nid_postfix(data, size);
#else
        munmap(data, size);
        GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(data, size);
#endif
    }
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;
    std::byte* Pointer(std::size_t offset) const { return data + offset; }
    std::uint64_t Address(std::size_t offset) const { return reinterpret_cast<std::uintptr_t>(data + offset); }
    std::uint32_t Word(std::size_t offset) const {
        std::uint32_t value = 0;
        std::memcpy(&value, data + offset, sizeof(value));
        return value;
    }

private:
    std::size_t size;
    std::byte* data = nullptr;
};

ShaderRecompiler::RecompileResult Compile(const AgcDriver::VulkanDevice& device, std::uint64_t address, std::span<const std::uint32_t> code, const void* buffer, std::uint32_t bytes) {
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{address, std::as_bytes(code)}}};
    const auto descriptor = BufferDescriptor(buffer, bytes);
    const std::vector<std::uint32_t> userData(descriptor.begin(), descriptor.end());
    const ShaderRecompiler::ShaderComputeStageInfo compute{{32, 1, 1}, 0, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, address, code, 0, {}},
        {32, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

std::uint64_t OpenSerial() {
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr, "watch writes: no active recorder");
    return recorder->OpenSerial();
}

std::uint64_t Dispatch(AgcDriver::VulkanDevice& device, std::uint64_t address, std::span<const std::uint32_t> code, const void* buffer, std::uint32_t bytes) {
    const auto result = Compile(device, address, code, buffer, bytes);
    const auto batch = OpenSerial();
    device.Dispatch(result, 1, 1, 1, {}, address);
    return batch;
}

std::string HexText(std::uint64_t value) {
    char text[24];
    std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(value));
    return text;
}

std::string Watched(std::uint64_t begin, std::uint64_t bytes, std::uint64_t program, std::uint64_t batch, std::uint32_t element) {
    return "[watch] " + HexText(begin) + "+" + HexText(bytes) + " watched by program " + HexText(program) + " (batch " + std::to_string(batch) + ", token 0, element " + std::to_string(element) + ") written by ";
}

std::string Range(std::uint64_t begin, std::uint64_t bytes, std::uint64_t batch) {
    return " range " + HexText(begin) + "+" + HexText(bytes) + " batch " + (batch != 0 ? std::to_string(batch) : std::string("-"));
}

struct Expectations {
    std::vector<std::string> lines;
    void Add(std::string line) { lines.push_back(std::move(line)); }
};

void RequireLines(const Expectations& expected) {
    const auto printed = WriteWatch::Lines();
    for (const auto& line : expected.lines) {
        if (std::find(printed.begin(), printed.end(), line) != printed.end()) continue;
        std::fprintf(stderr, "watch writes: missing line:\n%s\nprinted lines:\n", line.c_str());
        for (const auto& seen : printed) std::fprintf(stderr, "%s\n", seen.c_str());
        Require(false, "watch writes: an expected [watch] line was not printed");
    }
}

std::uint64_t Fnv(std::span<const std::byte> bytes) {
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto byte : bytes) {
        hash ^= std::to_integer<std::uint64_t>(byte);
        hash *= 1099511628211ull;
    }
    return hash;
}

std::string LabelRoute(int reason) {
    static constexpr std::array<const char*, 8> routes{"on the GPU", "by the CPU at once, nothing is recorded", "by the CPU after a drain, behind a listed copied writer", "by the CPU, no host import (after a drain, or at once for a GPU-clock COPY_DATA)", "by the CPU after a drain, not storable on the GPU", "by the CPU at the reap of its batch, behind its completions (over a copied writer's range also recorded on the GPU first)", "by the CPU", "by the CPU after a sync, no host import"};
    return routes[static_cast<std::size_t>(reason) < routes.size() ? static_cast<std::size_t>(reason) : 6];
}

int Paths(AgcDriver::VulkanDevice& device) {
    const bool watching = WriteWatch::Listed(WatchedAddress);
    const char* setting = std::getenv("APS5_WATCH_WRITES_PROGRAMS");
    Require(WriteWatch::Enabled() == (setting != nullptr && std::string_view(setting).find_first_not_of(" \t") != std::string_view::npos), "watch writes: Enabled() does not follow APS5_WATCH_WRITES_PROGRAMS");
    Block block;
    Expectations expected;
    std::string outcome;

    const auto inPlace = block.Address(InPlaceOffset);
    const auto watchedInPlace = Dispatch(device, WatchedAddress, WatchedCode, block.Pointer(InPlaceOffset), InPlaceBytes);
    const auto writerInPlace = Dispatch(device, WriterAddress, WriterCode, block.Pointer(InPlaceOffset), InPlaceBytes);
    device.WaitIdle();
    Require(block.Word(InPlaceOffset + 4) == WriterValue && block.Word(InPlaceOffset + 8) == WriterValue, "watch writes: the writer's in-place stores did not land after the watched program's");
    const auto inPlaceHead = Watched(inPlace, InPlaceBytes, WatchedAddress, watchedInPlace, 0);
    expected.Add(inPlaceHead + "GPU write note of dispatch program 0x7a0000 element 0 (self)" + Range(inPlace, InPlaceBytes, watchedInPlace));
    expected.Add(inPlaceHead + "GPU write note of dispatch program 0x7b0000 element 0" + Range(inPlace, InPlaceBytes, writerInPlace));

    const auto staged = block.Address(StagedOffset);
    const auto watchedStaged = Dispatch(device, WatchedAddress, WatchedCode, block.Pointer(StagedOffset), StagedBytes);
    const auto writerStaged = Dispatch(device, WriterAddress, WriterCode, block.Pointer(StagedOffset), StagedBytes);
    device.WaitIdle();
    Require(block.Word(StagedOffset + 4) == WriterValue && block.Word(StagedOffset + 8) == WriterValue, "watch writes: the writer's staged stores did not land after the watched program's");
    const auto stagedHead = Watched(staged, StagedBytes, WatchedAddress, watchedStaged, 0);
    expected.Add(stagedHead + "staged copy-back, changed bytes of dispatch program 0x7a0000 (self)" + Range(staged, StagedBytes, watchedStaged));
    expected.Add(stagedHead + "GPU write note of dispatch program 0x7b0000 element 0" + Range(staged, StagedBytes, writerStaged));
    expected.Add(stagedHead + "staged copy-back, changed bytes of dispatch program 0x7b0000" + Range(staged, StagedBytes, writerStaged));
    if (GuestViewsListed(staged, StagedBytes)) {
        expected.Add(stagedHead + "carried-shadow publish (the device shadow of the region is kept for the next copy-in) of dispatch program 0x7a0000 (self)" + Range(staged, StagedBytes, watchedStaged));
        expected.Add(stagedHead + "carried-shadow publish (the device shadow of the region is kept for the next copy-in) of dispatch program 0x7b0000" + Range(staged, StagedBytes, writerStaged));
    } else {
        std::puts("watch writes: the staged region's guest views cannot be listed here, so no carried-shadow publish is expected");
    }

    Words = {0u, 0u, 0u, 0u};
    const auto words = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(Words.data()));
    const auto watchedCopy = Dispatch(device, WatchedAddress, WatchedCode, Words.data(), sizeof(Words));
    device.WaitIdle();
    const auto writerCopy = Dispatch(device, WriterAddress, WriterCode, Words.data(), sizeof(Words));
    device.WaitIdle();
    Require(Words[1] == WriterValue && Words[2] == WriterValue && Words[0] == 0u && Words[3] == 0u, "watch writes: the CPU write-backs of the copied element did not leave the writer's stores");
    const auto copyHead = Watched(words, sizeof(Words), WatchedAddress, watchedCopy, 0);
    const auto landed = [](std::uint64_t batch) { return ", 8 bytes changed, 8 of them in the watched range, landed on the CPU in a batch completion with batches through " + std::to_string(batch) + " submitted and through " + std::to_string(batch) + " completed, after the watching batch completed"; };
    expected.Add(copyHead + "CPU write-back (CPU copy, changed bytes, keeping guest changes) of dispatch program 0x7a0000 (self)" + landed(watchedCopy) + Range(words, sizeof(Words), watchedCopy));
    expected.Add(copyHead + "CPU write-back (CPU copy, changed bytes, keeping guest changes) of dispatch program 0x7b0000" + landed(writerCopy) + Range(words, sizeof(Words), writerCopy));

    const auto labelled = Dispatch(device, WriterAddress, WriterCode, block.Pointer(InPlaceOffset), InPlaceBytes);
    int labelReason = 0;
    std::uint64_t labelBatch = 0;
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        std::array<std::byte, 4> bytes{};
        std::memcpy(bytes.data(), &LabelValue, sizeof(LabelValue));
        labelReason = device.WriteLabelOnGpu(block.Address(LabelOffset), bytes, 77, 0, false);
        labelBatch = Recorder::Active()->OpenSerial();
        if (labelReason >= 1 && labelReason <= 4) {
            if (labelReason != 1) device.WaitIdle();
            AgcDriver::GuestMemory::Write(block.Address(LabelOffset), bytes, 4);
        }
    }
    device.WaitIdle();
    Require(block.Word(LabelOffset) == LabelValue, "watch writes: the label did not land");
    const auto writerHead = Watched(inPlace, InPlaceBytes, WatchedAddress, watchedInPlace, 0);
    expected.Add(writerHead + "label store (" + LabelRoute(labelReason) + "), queue 0x0, stamp 77" + Range(block.Address(LabelOffset), 4, labelBatch));
    Require(labelled != 0, "watch writes: no batch for the dispatch before the label");

    for (std::size_t at = 0; at < CopyBytes; ++at) *block.Pointer(CopySourceOffset + at) = static_cast<std::byte>(0x40 + at);
    std::array<int, 2> copyPaths{};
    std::array<std::uint64_t, 2> copyBatches{};
    for (std::size_t pass = 0; pass < 2; ++pass) {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        copyBatches[pass] = Recorder::Active()->OpenSerial();
        const auto copied = device.CopyBuffer(block.Address(CopyOffset + pass * CopyBytes), block.Address(CopySourceOffset), CopyBytes, std::size_t{1} << 20u, std::size_t{1} << 30u, 0, pass == 0 ? CopyProgramAddress : 0, 0, [](std::span<const std::byte>, std::uint64_t) {});
        copyPaths[pass] = copied.path;
    }
    device.WaitIdle();
    for (std::size_t pass = 0; pass < 2; ++pass) {
        Require(copyPaths[pass] == 0 || copyPaths[pass] == 1, "watch writes: the copy took path " + std::to_string(copyPaths[pass]) + ", neither the CPU nor the GPU copy");
        Require(std::memcmp(block.Pointer(CopyOffset + pass * CopyBytes), block.Pointer(CopySourceOffset), CopyBytes) == 0, "watch writes: the copy did not land");
        const std::string route = copyPaths[pass] == 0 ? "CPU copy" : "GPU copy";
        expected.Add(writerHead + (pass == 0 ? "copy HLE (" + route + ") program 0x7c0000" : "DMA_DATA copy (" + route + ")") + " from " + HexText(block.Address(CopySourceOffset)) + Range(block.Address(CopyOffset + pass * CopyBytes), CopyBytes, copyBatches[pass]));
    }

    bool filled = false;
    std::uint64_t fillBatch = 0;
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        fillBatch = Recorder::Active()->OpenSerial();
        const std::array<std::uint32_t, 4> pattern{0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
        filled = device.FillBuffer(block.Address(FillOffset), FillBytes, pattern);
    }
    device.WaitIdle();
    Require(filled && block.Word(FillOffset) == 0x11111111u && block.Word(FillOffset + 12) == 0x44444444u, "watch writes: the GPU fill did not land");
    expected.Add(writerHead + "buffer fill (on the GPU), pattern 11111111 22222222 33333333 44444444" + Range(block.Address(FillOffset), FillBytes, fillBatch));

    AgcDriver::QueueState queue;
    const auto packetAddress = block.Address(PacketOffset);
    const std::vector<std::uint32_t> writeData{0xc0043700u, 0x100u, static_cast<std::uint32_t>(packetAddress), static_cast<std::uint32_t>(packetAddress >> 32u), 0xe1e2e3e4u, 0xf1f2f3f4u};
    const auto packetBatch = OpenSerial();
    AgcDriver::Pm4::Validate(writeData, 0);
    AgcDriver::Pm4::Execute(writeData, queue);
    Require(block.Word(PacketOffset) == 0xe1e2e3e4u && block.Word(PacketOffset + 4) == 0xf1f2f3f4u, "watch writes: the WRITE_DATA executed on the CPU did not land");
    expected.Add(writerHead + "packet executed on the CPU (WRITE_DATA)" + Range(packetAddress, 8, packetBatch));
    const auto guestLabelBatch = OpenSerial();
    AgcDriverStoreGuestLabel_nid_postfix(reinterpret_cast<std::uint64_t*>(block.Pointer(GuestLabelOffset)), 0x0123456789abcdefull);
    Require(block.Word(GuestLabelOffset) == 0x89abcdefu && block.Word(GuestLabelOffset + 4) == 0x01234567u, "watch writes: the guest label store did not land");
    expected.Add(writerHead + "guest label store (by the CPU through AgcDriverStoreGuestLabel)" + Range(block.Address(GuestLabelOffset), 8, guestLabelBatch));

    const bool writeWatched = AgcDriver::GuestMemory::CollectWritesUncached(inPlace, InPlaceBytes) != 0;
    const std::uint32_t guestValue = 0xd1d2d3d4u;
    std::memcpy(block.Pointer(GuestStoreOffset), &guestValue, sizeof(guestValue));
    const auto rewatched = Dispatch(device, WatchedAddress, WatchedCode, block.Pointer(InPlaceOffset), InPlaceBytes);
    device.WaitIdle();
    Require(block.Word(GuestStoreOffset) == guestValue && block.Word(InPlaceOffset + 4) == WatchedValue, "watch writes: the guest store or the watched program's stores were lost");
    if (writeWatched) expected.Add(writerHead + "guest CPU store (write watch), found when program 0x7a0000 watched the range again" + Range(inPlace, InPlaceBytes, rewatched));
    else std::puts("watch writes: the guest CPU store path is not checked, the test block is not write-watched");

    std::uint64_t digest = 14695981039346656037ull;
    for (std::size_t at = 0; at < Unit; ++at) digest = (digest ^ std::to_integer<std::uint64_t>(*block.Pointer(at))) * 1099511628211ull;
    for (const auto word : Words) digest = (digest ^ word) * 1099511628211ull;
    std::printf("watch writes outcome: label reason %d, copy paths %d %d, fill %d, memory digest 0x%016llx\n", labelReason, copyPaths[0], copyPaths[1], filled ? 1 : 0, static_cast<unsigned long long>(digest));

    const auto printed = WriteWatch::Lines();
    for (const auto& line : printed) std::printf("printed: %s\n", line.c_str());
    if (!watching) {
        Require(printed.empty(), "watch writes: [watch] lines were printed although the watched program is not listed or the switch is unset");
        std::puts("watch writes unwatched tests passed");
        return 0;
    }
    if (WriteWatch::Listed(WriterAddress)) {
        std::puts("watch writes paths: the writer is listed too, so its writes watch the ranges again; the exact lines are checked with the watched program listed alone");
        return 0;
    }
    RequireLines(expected);
    WriteWatch::PrintSummary();
    const auto summary = WriteWatch::Lines().back();
    Require(summary.starts_with("[watch] summary: ") && summary.find(" writes into watched ranges since the last summary (") != std::string::npos, "watch writes: no summary line");
    std::puts("watch writes paths tests passed");
    return 0;
}

std::uint64_t Draw(AgcDriver::VulkanDevice& device, std::uint64_t pixelAddress, const Block& target, const Block& vertices, std::uint64_t output) {
    const auto spirv = device.Target();
    std::vector<std::uint32_t> vertexUserData(4, 0u);
    const auto vertexAddress = vertices.Address(0);
    const std::array<std::uint32_t, 4> vertexBuffer{static_cast<std::uint32_t>(vertexAddress), static_cast<std::uint32_t>((vertexAddress >> 32u) & 0xffffu) | (16u << 16u), static_cast<std::uint32_t>(Triangle.size()), 0x01016facu};
    std::copy(vertexBuffer.begin(), vertexBuffer.end(), vertexUserData.begin());
    const std::array<ShaderRecompiler::MemoryRegion, 1> vertexMemory{{{VertexAddress, std::as_bytes(std::span(VertexCode))}}};
    ShaderRecompiler::RecompileRequest vertex{
        {ShaderStage::Vertex, VertexAddress, VertexCode, 0, {}},
        {64, 0, vertexUserData, std::nullopt, std::nullopt, ShaderRecompiler::ShaderVertexStageInfo{}, vertexMemory},
        spirv,
        {0, 0, 0, 64}
    };
    vertex.useCache = false;
    const auto vertexResult = ShaderRecompiler::Recompile(vertex);
    const auto vertexPush = static_cast<std::uint32_t>(vertexResult.pushConstants.size());
    ShaderRecompiler::ShaderPixelStageInfo pixel{};
    pixel.inputAddr = ShaderRecompiler::PixelInputBit(ShaderRecompiler::PixelInput::PositionX) | ShaderRecompiler::PixelInputBit(ShaderRecompiler::PixelInput::PositionY);
    pixel.posX = true;
    pixel.posY = true;
    pixel.targetOutputMode[0] = 9;
    pixel.targetExportMapping.fill(0xe4u);
    std::vector<std::uint32_t> pixelUserData(4, 0u);
    const std::array<std::uint32_t, 4> descriptor{static_cast<std::uint32_t>(output), static_cast<std::uint32_t>((output >> 32u) & 0xffffu), PixelStoredBytes, 0x31016facu};
    std::copy(descriptor.begin(), descriptor.end(), pixelUserData.begin());
    const std::array<ShaderRecompiler::MemoryRegion, 1> pixelMemory{{{pixelAddress, std::as_bytes(std::span(PixelStoreCode))}}};
    ShaderRecompiler::RecompileRequest fragment{
        {ShaderStage::Fragment, pixelAddress, PixelStoreCode, 0, {}},
        {64, 0, pixelUserData, std::nullopt, pixel, std::nullopt, pixelMemory},
        spirv,
        PixelPushLayout(vertexPush, spirv)
    };
    fragment.useCache = false;
    const auto pixelResult = ShaderRecompiler::Recompile(fragment);
    const std::array<AgcDriver::Graphics::CompiledShader, 2> shaders{{
        {ShaderStage::Vertex, &vertexResult, 0, nullptr, VertexAddress},
        {ShaderStage::Fragment, &pixelResult, PixelPushOffset(vertexPush, spirv), nullptr, pixelAddress}
    }};
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    const auto batch = Recorder::Active()->OpenSerial();
    AgcDriver::Graphics::State state{};
    state.stages = {AgcDriver::Graphics::ShaderPath::Vertex, 0u, 64u, 64u, std::nullopt, std::nullopt};
    state.color = {target.Address(0), {TargetWidth, TargetHeight}, VK_FORMAT_R8G8B8A8_UNORM, TargetLayout.Bytes(), 0xe4u, ColorTileMode::RenderTarget};
    state.colors = {state.color};
    state.hasColorTarget = true;
    state.renderExtent = {TargetWidth, TargetHeight};
    state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    state.viewport = {0, static_cast<float>(TargetHeight), static_cast<float>(TargetWidth), -static_cast<float>(TargetHeight), 0, 1};
    state.negativeOneToOne = false;
    state.scissor = {{0, 0}, {TargetWidth, TargetHeight}};
    state.cullMode = VK_CULL_MODE_NONE;
    state.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    state.blend.colorWriteMask = 15;
    state.blends = {state.blend};
    state.blendConstants = {};
    const AgcDriver::Pm4::DrawParameters draw{0, static_cast<std::uint32_t>(Triangle.size()), 0, 1, 0, false};
    device.Draw(state, draw, shaders);
    return batch;
}

int Draws(AgcDriver::VulkanDevice& device) {
    const bool synchronous = std::getenv("APS5_SYNC_DRAWS") != nullptr;
    const bool watching = WriteWatch::Listed(PixelAddress);
    const Block target(TargetLayout.Bytes());
    const Block vertices;
    const Block output;
    std::memcpy(vertices.Pointer(0), Triangle.data(), sizeof(Triangle));
    const auto stored = output.Address(PixelOutputOffset);
    const auto listed = Draw(device, PixelAddress, target, vertices, stored);
    device.WaitIdle();
    Require(output.Word(PixelOutputOffset) == 0x3f800000u && output.Word(PixelOutputOffset + 4) == 0x3f800000u, "watch writes draws: the listed program's draw did not store");
    std::fill_n(output.Pointer(PixelOutputOffset), PixelStoredBytes, std::byte{0});
    const auto other = Draw(device, OtherPixelAddress, target, vertices, stored);
    device.WaitIdle();
    Require(output.Word(PixelOutputOffset) == 0x3f800000u && output.Word(PixelOutputOffset + 4) == 0x3f800000u, "watch writes draws: the other program's draw did not store");
    std::printf("watch writes draws outcome: %s draws, stored 0x%08x 0x%08x\n", synchronous ? "synchronous" : "recorded", output.Word(PixelOutputOffset), output.Word(PixelOutputOffset + 4));
    const auto printed = WriteWatch::Lines();
    for (const auto& line : printed) std::printf("printed: %s\n", line.c_str());
    if (!watching) {
        Require(printed.empty(), "watch writes draws: [watch] lines were printed although no drawn program is listed or the switch is unset");
        std::puts("watch writes draws unwatched tests passed");
        return 0;
    }
    const std::string kind = synchronous ? "synchronous draw" : "draw";
    const auto head = Watched(stored, PixelStoredBytes, PixelAddress, synchronous ? 0 : listed, 1);
    Expectations expected;
    expected.Add(head + "GPU write note of " + kind + " program 0x7e0000 element 1 (self)" + Range(stored, PixelStoredBytes, synchronous ? 0 : listed));
    expected.Add(head + "GPU write note of " + kind + " program 0x7e8000 element 1" + Range(stored, PixelStoredBytes, synchronous ? 0 : other));
    RequireLines(expected);
    std::puts("watch writes draws tests passed");
    return 0;
}

int GuestStore(AgcDriver::VulkanDevice& device) {
    Require(WriteWatch::Listed(WatchedAddress), "watch writes guest store: the watched program is not listed in APS5_WATCH_WRITES_PROGRAMS");
    Block block;
    const auto range = block.Address(InPlaceOffset);
    Require(AgcDriver::GuestMemory::CollectWritesUncached(range, InPlaceBytes) != 0, "watch writes guest store: the test block is not write-watched");
    const auto first = Dispatch(device, WatchedAddress, WatchedCode, block.Pointer(InPlaceOffset), InPlaceBytes);
    device.WaitIdle();
    Require(AgcDriver::GuestMemory::Watched(range, InPlaceBytes), "watch writes guest store: the element was imported, so the write watch no longer covers it (run with APS5_NO_HOST_IMPORT)");
    const auto quiet = Dispatch(device, WatchedAddress, WatchedCode, block.Pointer(InPlaceOffset), InPlaceBytes);
    device.WaitIdle();
    const auto guestLines = [] {
        const auto lines = WriteWatch::Lines();
        return std::count_if(lines.begin(), lines.end(), [](const std::string& line) { return line.find(" written by guest CPU store ") != std::string::npos; });
    };
    Require(guestLines() == 0, "watch writes guest store: the driver's own write-back of the watched program was reported as a guest CPU store");
    const std::uint32_t guestValue = 0xd1d2d3d4u;
    std::memcpy(block.Pointer(GuestStoreOffset), &guestValue, sizeof(guestValue));
    const auto stored = Dispatch(device, WatchedAddress, WatchedCode, block.Pointer(InPlaceOffset), InPlaceBytes);
    device.WaitIdle();
    Require(block.Word(GuestStoreOffset) == guestValue && block.Word(InPlaceOffset + 4) == WatchedValue, "watch writes guest store: the guest store or the watched program's stores were lost");
    for (const auto& line : WriteWatch::Lines()) std::printf("printed: %s\n", line.c_str());
    Expectations expected;
    expected.Add(Watched(range, InPlaceBytes, WatchedAddress, quiet, 0) + "guest CPU store (write watch), found when program 0x7a0000 watched the range again" + Range(range, InPlaceBytes, stored));
    RequireLines(expected);
    Require(guestLines() == 1 && first < quiet, "watch writes guest store: one guest store was reported more than once");
    std::puts("watch writes guest store tests passed");
    return 0;
}

int Stamps(AgcDriver::VulkanDevice& device) {
    Require(WriteWatch::Listed(StampedAddress), "watch writes stamps: the stamped program is not listed in APS5_WATCH_WRITES_PROGRAMS");
    const auto result = Compile(device, StampedAddress, MarkerLoopCode, Words.data(), sizeof(Words));
    Require(result.loopGuarded, "watch writes stamps: the stamped program is not listed in APS5_LOOP_GUARD_PROGRAMS");
    const char* window = std::getenv("APS5_WATCH_WRITES_STAMP_WINDOW");
    std::size_t offset = 0;
    std::size_t bytes = sizeof(Words);
    if (window != nullptr) Require(std::sscanf(window, "%zx+%zx", &offset, &bytes) == 2 && offset < sizeof(Words), "watch writes stamps: the test reads APS5_WATCH_WRITES_STAMP_WINDOW as <hex offset>+<hex bytes> inside the 16 stamped bytes");
    bytes = std::min(bytes, sizeof(Words) - offset);
    const auto words = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(Words.data()));
    const auto expect = [&](std::uint64_t batch, std::uint64_t hash) {
        char over[64];
        if (window != nullptr) std::snprintf(over, sizeof(over), "the 0x%zx bytes at +0x%zx", bytes, offset);
        else std::snprintf(over, sizeof(over), "the first 0x%zx bytes", bytes);
        char text[320];
        std::snprintf(text, sizeof(text), "[watch] stamp 0x%llx+0x10 program 0x7d0000 (batch %llu, token 0, element 0): fnv1a64 0x%016llx over %s as the dispatch left them", static_cast<unsigned long long>(words), static_cast<unsigned long long>(batch), static_cast<unsigned long long>(hash), over);
        return std::string(text);
    };
    const std::array<std::array<std::uint32_t, 4>, 3> inputs{{{1u, 0u, 0u, 0x55u}, {1u, 0u, 0u, 0x55u}, {1u, 0u, 0u, 0x66u}}};
    Expectations expected;
    std::optional<std::uint64_t> last;
    std::ptrdiff_t changes = 0;
    for (const auto& input : inputs) {
        Words = input;
        const auto batch = Dispatch(device, StampedAddress, MarkerLoopCode, Words.data(), sizeof(Words));
        device.WaitIdle();
        const std::array<std::uint32_t, 4> left{input[0], 2u, 0u, input[3]};
        Require(Words == left, "watch writes stamps: the stamped program did not leave the expected words");
        const auto hash = Fnv(std::as_bytes(std::span(left)).subspan(offset, bytes));
        if (last == hash) continue;
        expected.Add(expect(batch, hash));
        last = hash;
        ++changes;
    }
    const auto printed = WriteWatch::Lines();
    for (const auto& line : printed) std::printf("printed: %s\n", line.c_str());
    RequireLines(expected);
    const auto stamps = std::count_if(printed.begin(), printed.end(), [](const std::string& line) { return line.starts_with("[watch] stamp 0x"); });
    Require(stamps == changes, "watch writes stamps: " + std::to_string(stamps) + " stamp lines for " + std::to_string(changes) + " changes of the stamped bytes");
    std::puts("watch writes stamps tests passed");
    return 0;
}

std::array<std::uint32_t, 7> DmaCopy(std::uint64_t source, std::uint64_t destination, std::uint32_t bytes) {
    return {0xc0055000u, 0u, static_cast<std::uint32_t>(source), static_cast<std::uint32_t>(source >> 32u), static_cast<std::uint32_t>(destination), static_cast<std::uint32_t>(destination >> 32u), bytes};
}

int Dma(bool withDevice) {
    const bool enabled = WriteWatch::Enabled();
    if (withDevice) {
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        AgcDriverWaitForPipelineJournal_nid_postfix();
    }
    alignas(256) static std::array<std::uint8_t, DmaBytes> source{};
    alignas(256) static std::array<std::uint8_t, DmaBytes> destination{};
    for (std::size_t at = 0; at < DmaBytes; ++at) source[at] = static_cast<std::uint8_t>(at * 7u + 3u);
    const auto from = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(source.data()));
    const auto to = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(destination.data()));
    if (enabled) WriteWatch::Watch(to + DmaWatchedOffset, to + DmaWatchedOffset + DmaWatchedBytes, WriteWatch::Kind::Element, {WatchedAddress, 5, 9, 3});
    const auto packet = DmaCopy(from, to, static_cast<std::uint32_t>(DmaBytes));
    std::uint64_t batch = 0;
    if (withDevice) {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        auto* recorder = Recorder::Active();
        Require(recorder != nullptr, "watch writes dma: the driver's device has no active recorder");
        batch = recorder->OpenSerial();
    }
    std::vector<std::uint32_t> words(packet.begin(), packet.end());
    Packet submission{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&submission) == 0, "watch writes dma: the submission failed");
    AgcDriverWaitIdle_nid_postfix();
    Require(source == destination, "watch writes dma: the DMA_DATA copy did not land");
    std::printf("watch writes dma outcome: digest 0x%016llx\n", static_cast<unsigned long long>(Fnv(std::as_bytes(std::span(destination)))));
    const auto printed = WriteWatch::Lines();
    for (const auto& line : printed) std::printf("printed: %s\n", line.c_str());
    LibcRunShutdown_nid_postfix();
    if (!enabled) {
        Require(printed.empty(), "watch writes dma: [watch] lines were printed with the switch unset");
        std::puts("watch writes dma unset tests passed");
        return 0;
    }
    const auto head = "[watch] " + HexText(to + DmaWatchedOffset) + "+" + HexText(DmaWatchedBytes) + " watched by program 0x7a0000 (batch 5, token 9, element 3) written by packet store (by the CPU ";
    Expectations expected;
    expected.Add(head + (withDevice ? "after a device wait, over the 64 KiB GPU store limit)" : "without a device)") + ", packet DMA_DATA on queue 0x0" + Range(to, DmaBytes, batch));
    RequireLines(expected);
    std::puts("watch writes dma tests passed");
    return 0;
}

int Table() {
    Require(WriteWatch::Enabled() && WriteWatch::Listed(0x1a0000u) && WriteWatch::Listed(0x1b0000u) && !WriteWatch::Listed(0x1c0000u) && !WriteWatch::Listed(0), "watch writes table: the program list was not parsed with its blanks and 0x prefix");
    Expectations expected;
    const auto lines = [] { return WriteWatch::Lines().size(); };
    WriteWatch::Watch(0x10000, 0x11000, WriteWatch::Kind::Element, {0x1a0000u, 5, 7, 2});
    Require(WriteWatch::Watches(0x10fff, 0x11000) && !WriteWatch::Watches(0x11000, 0x12000) && !WriteWatch::Watches(0xf000, 0x10000), "watch writes table: the overlap test is off at the range ends");
    const WriteWatch::Write foreign{"GPU write note", nullptr, "dispatch", 0x1c0000u, 0, 0x10800, 0x10900, 6};
    WriteWatch::Report(foreign);
    expected.Add("[watch] 0x10000+0x1000 watched by program 0x1a0000 (batch 5, token 7, element 2) written by GPU write note of dispatch program 0x1c0000 element 0 range 0x10800+0x100 batch 6");
    RequireLines(expected);
    const auto once = lines();
    WriteWatch::Report({"GPU write note", nullptr, "dispatch", 0x1c0000u, 0, 0x10000, 0x10100, 9});
    Require(lines() == once, "watch writes table: a second write with the same writer signature into the same watched range printed another line");
    WriteWatch::Report({"GPU write note", nullptr, "dispatch", 0x1a0000u, 1, 0x10f00, 0x11100, 10});
    expected.Add("[watch] 0x10000+0x1000 watched by program 0x1a0000 (batch 5, token 7, element 2) written by GPU write note of dispatch program 0x1a0000 element 1 (self) range 0x10f00+0x200 batch 10");
    WriteWatch::Report({"label store", "on the GPU", nullptr, 0, -1, 0x11000, 0x11004, 11});
    WriteWatch::Report({"label store", "on the GPU", nullptr, 0, -1, 0xfffc, 0x10000, 11});
    Require(lines() == once + 1, "watch writes table: a write next to the watched range was reported");
    WriteWatch::Watch(0x10000, 0x11000, WriteWatch::Kind::Element, {0x1b0000u, 12, 0, 1});
    WriteWatch::Report({"label store", "on the GPU", nullptr, 0, -1, 0x10ffc, 0x11000, 13}, [](const WriteWatch::Watcher& watcher) { return ", watcher batch " + std::to_string(watcher.batch) + ", watched " + std::to_string(watcher.end - watcher.begin) + " bytes"; });
    expected.Add("[watch] 0x10000+0x1000 watched by program 0x1b0000 (batch 12, token 0, element 1) written by label store (on the GPU), watcher batch 12, watched 4096 bytes range 0x10ffc+0x4 batch 13");
    const auto beforeStores = lines();
    WriteWatch::ReportStore(AgcDriver::Graphics::StoreHistory::Path::PacketOnCpu, "packet executed on the CPU", "WRITE_DATA", 0x11000, 4);
    WriteWatch::ReportStore(AgcDriver::Graphics::StoreHistory::Path::PacketOnCpu, "packet executed on the CPU", "WRITE_DATA", 0xfffc, 4);
    Require(lines() == beforeStores, "watch writes table: a CPU store next to the watched range was reported");
    WriteWatch::ReportStore(AgcDriver::Graphics::StoreHistory::Path::PacketOnCpu, "packet executed on the CPU", "WRITE_DATA", 0x10800, 4);
    expected.Add("[watch] 0x10000+0x1000 watched by program 0x1b0000 (batch 12, token 0, element 1) written by packet executed on the CPU (WRITE_DATA) range 0x10800+0x4 batch -");
    RequireLines(expected);
    const std::array<std::byte, 8> original{};
    std::array<std::byte, 8> current{};
    current[1] = std::byte{1};
    current[5] = std::byte{1};
    current[6] = std::byte{1};
    Require(WriteWatch::ChangedText(0x1000, current, original, {0, 0, 0, 0, 0x1004, 0x1007}) == ", 3 bytes changed, 2 of them in the watched range", "watch writes table: the changed bytes inside the watched range are miscounted");
    Require(WriteWatch::ChangedText(0x1000, current, original, {0, 0, 0, 0, 0xff0, 0x1002}) == ", 3 bytes changed, 1 of them in the watched range", "watch writes table: the changed bytes of a watched range that begins before the write are miscounted");
    Require(WriteWatch::ChangedText(0x1000, current, original, {0, 0, 0, 0, 0x1008, 0x1010}) == ", 3 bytes changed, 0 of them in the watched range", "watch writes table: changed bytes outside the watched range are counted in it");
    WriteWatch::Watch(0x10800, 0x10900, WriteWatch::Kind::Element, {0x1a0000u, 14, 3, 0});
    WriteWatch::Watch(0x20000, 0x30000, WriteWatch::Kind::Space, {0x1b0000u, 15, 0, 0});
    Require(!WriteWatch::Watches(0x11000, 0x11004) && !WriteWatch::Watches(0x1fff0, 0x20000) && WriteWatch::Watches(0x1fff0, 0x20001), "watch writes table: the overlap test is off at the end of a range that is not the highest watched one");
    WriteWatch::Report({"buffer fill", "on the GPU", "dispatch", 0x1d0000u, -1, 0x108f0, 0x20010, 16});
    expected.Add("[watch] 0x10000+0x1000 watched by program 0x1b0000 (batch 12, token 0, element 1) written by buffer fill (on the GPU) of dispatch program 0x1d0000 range 0x108f0+0xf720 batch 16");
    expected.Add("[watch] 0x10800+0x100 watched by program 0x1a0000 (batch 14, token 3, element 0) written by buffer fill (on the GPU) of dispatch program 0x1d0000 range 0x108f0+0xf720 batch 16");
    expected.Add("[watch] 0x20000+0x10000 watched by program 0x1b0000 (batch 15, token 0, address space) written by buffer fill (on the GPU) of dispatch program 0x1d0000 range 0x108f0+0xf720 batch 16");
    RequireLines(expected);
    for (std::uint64_t index = 0; index < WriteWatch::MaxElementRanges; ++index) {
        const auto begin = 0x100000000ull + index * 0x1000;
        WriteWatch::Watch(begin, begin + 0x100, WriteWatch::Kind::Element, {0x1a0000u, 20, 0, 0});
    }
    const auto beforeEvicted = lines();
    WriteWatch::Report({"label store", "by the CPU", nullptr, 0, -1, 0x10000, 0x10900, 21});
    Require(lines() == beforeEvicted, "watch writes table: a write into ranges evicted by newer ones was reported");
    WriteWatch::Report({"label store", "by the CPU", nullptr, 0, -1, 0x20000, 0x20004, 21});
    expected.Add("[watch] 0x20000+0x10000 watched by program 0x1b0000 (batch 15, token 0, address space) written by label store (by the CPU) range 0x20000+0x4 batch 21");
    WriteWatch::Report({"label store", "by the CPU", nullptr, 0, -1, 0x100000000ull + (WriteWatch::MaxElementRanges - 1) * 0x1000, 0x100000000ull + (WriteWatch::MaxElementRanges - 1) * 0x1000 + 4, 22});
    expected.Add("[watch] 0x100fff000+0x100 watched by program 0x1a0000 (batch 20, token 0, element 0) written by label store (by the CPU) range 0x100fff000+0x4 batch 22");
    RequireLines(expected);
    WriteWatch::PrintSummary();
    expected.Add("[watch] summary: 10 writes into watched ranges since the last summary (9 lines printed, 1 repeats of a printed writer, 0 past the line cap); 4096 element ranges and 1 address-space ranges watched, 2 evicted so far");
    RequireLines(expected);
    for (std::uint64_t index = 0; index < WriteWatch::MaxLines + 16; ++index) WriteWatch::Report({"label store", "by the CPU", nullptr, index + 1, -1, 0x100000000ull, 0x100000004ull, 23});
    const auto all = WriteWatch::Lines();
    const auto writes = std::count_if(all.begin(), all.end(), [](const std::string& line) { return line.find(" written by ") != std::string::npos; });
    const auto caps = std::count_if(all.begin(), all.end(), [](const std::string& line) { return line.starts_with("[watch] line cap reached: "); });
    Require(writes == static_cast<std::ptrdiff_t>(WriteWatch::MaxLines) && caps == 1, "watch writes table: " + std::to_string(writes) + " write lines and " + std::to_string(caps) + " cap lines, expected " + std::to_string(WriteWatch::MaxLines) + " and 1");
    const std::array<std::byte, 4> stamped{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    WriteWatch::Stamp({0x1a0000u, 30, 0, 0}, 0x40000, 0x100, stamped);
    char stampLine[256];
    std::snprintf(stampLine, sizeof(stampLine), "[watch] stamp 0x40000+0x100 program 0x1a0000 (batch 30, token 0, element 0): fnv1a64 0x%016llx over the first 0x4 bytes as the dispatch left them", static_cast<unsigned long long>(Fnv(stamped)));
    expected.Add(stampLine);
    RequireLines(expected);
    std::puts("watch writes table tests passed");
    return 0;
}

int Parse() {
    try {
        WriteWatch::CheckSettings();
    } catch (const std::exception& error) {
        std::printf("rejected: %s\n", error.what());
        return 0;
    }
    std::puts("watch writes parse: the value was accepted");
    return 1;
}

int ParseDevice() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
    } catch (const std::exception& error) {
        std::printf("rejected at device creation: %s\n", error.what());
        return 0;
    }
    std::puts("watch writes parse: the device was created with the value");
    return 1;
}

}

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "";
        if (mode == "--table") return Table();
        if (mode == "--parse") return Parse();
        if (mode == "--parse-device") return ParseDevice();
        if (mode == "--dma") return Dma(true);
        if (mode == "--dma-without-device") return Dma(false);
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (mode == "--stamps") return Stamps(*device);
        if (mode == "--guest-store") return GuestStore(*device);
        if (mode == "--draws") return Draws(*device);
        return Paths(*device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
