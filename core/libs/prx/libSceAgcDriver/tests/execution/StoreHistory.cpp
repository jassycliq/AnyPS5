#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BdaResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/StoreHistory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/UnitShadow.hpp"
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
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::Recorder;
namespace WriteWatch = AgcDriver::Graphics::WriteWatch;
namespace History = AgcDriver::Graphics::StoreHistory;
using History::Path;

constexpr std::uint64_t WatchedAddress = 0x7a0000u;
constexpr std::uint64_t WriterAddress = 0x7b0000u;
constexpr std::uint64_t CopyProgramAddress = 0x7c0000u;
constexpr std::uint64_t GuardedAddress = 0x5b0000u;
constexpr std::uint64_t OverwriteAddress = 0x5b1000u;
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
constexpr std::uint64_t Everything = 0x7fffffffffffull;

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

alignas(256) std::array<std::uint32_t, 4> Words{};

constexpr std::uint32_t ImageWidth = 256;
constexpr std::uint32_t ImageHeight = 128;
constexpr std::size_t ImageBytes = std::size_t{ImageWidth} * ImageHeight * 4u;
constexpr std::uint32_t ImageStored = 0x11111111u;
constexpr std::uint32_t Format32UInt = 20;
constexpr std::uint32_t Type2D = 9;
constexpr std::uint32_t Standard256B = 1u;
constexpr std::size_t ShadowUnitBytes = 0x10000u;
constexpr std::uint32_t SlabWord = 0x5ad0beefu;
constexpr std::uint8_t HostByte = 0x6b;
constexpr std::size_t StorageBlockBytes = std::size_t{1} << 20u;

constexpr std::uint32_t GlobalStored = 0x22222222u;
alignas(256) constexpr std::array<std::uint32_t, 7> StoreGlobalCode{0x7e000208u, 0x7e020209u, 0x7e0402ffu, GlobalStored, 0xdc708100u, 0x007d0200u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 11> StoreImageCode{0x7e000280u, 0x7e020280u, 0x7e0402ffu, ImageStored, 0xf0200108u, 0x00010200u, 0x7e0202ffu, 0x00000064u, 0xf0200108u, 0x00010200u, 0xbf810000u};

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
        Require(data != nullptr, "store history: cannot reserve guest arena memory");
        GuestArena::GuestArenaCommit_nid_postfix(data, size, PAGE_READWRITE, size);
#else
        void* raw = mmap(nullptr, size + Unit, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        Require(raw != MAP_FAILED, "store history: cannot map guest memory");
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

std::vector<std::uint32_t> ImageUserData(std::uint64_t base, std::uint32_t tileMode) {
    std::vector<std::uint32_t> userData(12, 0u);
    userData[4] = static_cast<std::uint32_t>(base >> 8u);
    userData[5] = static_cast<std::uint32_t>((base >> 40u) & 0xffu) | (Format32UInt << 20u) | (((ImageWidth - 1u) & 3u) << 30u);
    userData[6] = ((ImageWidth - 1u) >> 2u) | ((ImageHeight - 1u) << 14u);
    userData[7] = 0xfacu | (tileMode << 20u) | (Type2D << 28u);
    return userData;
}

void DispatchWave(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, const std::vector<std::uint32_t>& userData) {
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{64u, 1u, 1u}, 0u, {false, false, false}, false, 1u};
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {64u, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    device.Dispatch(ShaderRecompiler::Recompile(request), 1u, 1u, 1u, {}, reinterpret_cast<std::uintptr_t>(code.data()));
}

void StoreImage(AgcDriver::VulkanDevice& device, std::uint64_t image, std::uint32_t tileMode) {
    DispatchWave(device, StoreImageCode, ImageUserData(image, tileMode));
}

std::uint64_t OpenSerial() {
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr, "store history: no active recorder");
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

std::uint64_t AddressOf(const void* pointer) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

History::Found Over(std::uint64_t begin, std::uint64_t end, std::size_t newest = History::StoreSlots, std::size_t reach = History::StoreSlots) {
    const std::array<History::Query, 1> query{{{begin, end, newest, reach}}};
    return History::Collect(query)[0];
}

const History::Store* Find(const std::vector<History::Store>& stores, const std::function<bool(const History::Store&)>& match) {
    const auto found = std::find_if(stores.rbegin(), stores.rend(), match);
    return found == stores.rend() ? nullptr : &*found;
}

void Dump(const std::vector<History::Store>& stores) {
    const auto now = History::Now();
    for (const auto& store : stores) std::printf("entry: %s\n", History::StoreLine(store, now).c_str());
}

std::string Mismatch(const History::Store* store, Path path, std::uint8_t flags, std::uint64_t begin, std::uint64_t end, std::uint64_t program, std::uint64_t batch, std::uint32_t aux, const std::string& what) {
    if (store == nullptr) return "store history: no entry for " + what;
    if (store->path == path && store->flags == flags && store->begin == begin && store->end == end && store->program == program && store->batch == batch && store->aux == aux) return {};
    return "store history: the entry for " + what + " is " + History::StoreLine(*store, History::Now());
}

void RequireStore(const History::Store* store, Path path, std::uint8_t flags, std::uint64_t begin, std::uint64_t end, std::uint64_t program, std::uint64_t batch, std::uint32_t aux, const std::string& what) {
    const auto message = Mismatch(store, path, flags, begin, end, program, batch, aux, what);
    Require(message.empty(), message);
}

struct Failures {
    std::vector<std::string> messages;
    void Add(const std::string& message) {
        if (message.empty()) return;
        std::fprintf(stderr, "%s\n", message.c_str());
        messages.push_back(message);
    }
    void Check(bool passed, const std::string& message) { Add(passed ? std::string() : message); }
    void Finish(const std::string& what) const { Require(messages.empty(), what + ": " + std::to_string(messages.size()) + " checks failed, the first: " + (messages.empty() ? std::string() : messages.front())); }
};

bool Ascending(const std::vector<History::Store>& stores) {
    for (std::size_t index = 1; index < stores.size(); ++index) {
        if (stores[index - 1].ticket >= stores[index].ticket) return false;
    }
    return true;
}

std::size_t Count(const std::string& text, std::string_view needle) {
    std::size_t count = 0;
    for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++count;
    return count;
}

std::string Section(const std::string& text, std::string_view from, std::string_view to) {
    const auto begin = text.find(from);
    Require(begin != std::string::npos, "store history: the trip text has no section " + std::string(from));
    const auto end = to.empty() ? std::string::npos : text.find(to, begin + from.size());
    return text.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
}

int Table() {
    Require(History::Enabled() && !WriteWatch::Enabled() && WriteWatch::Tracking(), "store history table: the switch did not enable the history alone");
    Require(!History::SummaryEnabled(), "store history table: the summary is on without APS5_STORE_HISTORY_SUMMARY");
    const auto& ranges = History::Configured();
    Require(ranges.size() == 2 && ranges[0] == std::pair<std::uint64_t, std::uint64_t>{0x10000, 0x11000} && ranges[1] == std::pair<std::uint64_t, std::uint64_t>{0x20000, 0x20100}, "store history table: the ranges were not parsed with their blanks and 0x prefix");
    Require(History::Intersects(0x10fff, 0x11000) && !History::Intersects(0x11000, 0x12000) && !History::Intersects(0xf000, 0x10000) && History::Intersects(0x200ff, 0x20100) && !History::Intersects(0x20100, 0x30000) && !History::Intersects(0x10800, 0x10800), "store history table: the intersection test is off at the range ends");
    Require(History::StoresRecorded() == 0 && History::WaitsRecorded() == 0, "store history table: entries before any store");

    WriteWatch::Report({"GPU write note", nullptr, "dispatch", 0x1c0000u, 3, 0x10800, 0x10900, 6, Path::GpuWriteNote, 0, 4});
    WriteWatch::Report({"GPU address-store reach", nullptr, "dispatch", 0x1c0000u, -1, 0x0, 0x40000, 6, Path::GpuWriteNote, History::Reach});
    WriteWatch::Report({"staged copy-back, changed bytes", nullptr, "dispatch", 0x1c0000u, -1, 0x10800, 0x10900, 7, Path::StagedCopyBackChanged, History::Changed});
    WriteWatch::Report({"staged copy-back, whole range", "unaligned", "dispatch", 0x1c0000u, -1, 0x10800, 0x10900, 7, Path::StagedCopyBackWhole, History::Whole});
    WriteWatch::Report({"CPU write-back", "CPU copy, changed bytes, keeping guest changes", "dispatch", 0x1c0000u, -1, 0x10800, 0x10900, 6, Path::CpuWriteBackCopy, History::Cpu | History::Changed});
    WriteWatch::Report({"label store", "on the GPU", nullptr, 0, -1, 0x10ffc, 0x11000, 8, Path::LabelStore, 0, 0});
    WriteWatch::Report({"label store", "by the CPU at once, nothing is recorded", nullptr, 0, -1, 0x10ffc, 0x11000, 8, Path::LabelStore, History::Cpu, 1});
    WriteWatch::Report({"DMA_DATA copy", "GPU copy", nullptr, 0, -1, 0x20000, 0x20040, 9, Path::DmaCopy, 0, 1});
    WriteWatch::Report({"copy HLE", "CPU copy", nullptr, 0x1e0000u, -1, 0x20000, 0x20040, 9, Path::CopyHle, History::Cpu, 0});
    WriteWatch::Report({"buffer fill", "on the GPU", "dispatch", 0x1d0000u, -1, 0x108f0, 0x20010, 10, Path::BufferFill});
    History::Note(Path::RecordStore, 0, 0x10ffc, 0x11000, 0, 11);
    {
        const WriteWatch::OriginScope scope({"dispatch", 0x1f0000u, 12});
        WriteWatch::ReportStore(Path::PacketOnCpu, "packet executed on the CPU", "WRITE_DATA", 0x10800, 4);
        WriteWatch::NoteStore(Path::PacketStore, 0x20000, 8, 2);
    }
    WriteWatch::Report({"label store", "on the GPU", nullptr, 0, -1, 0x30000, 0x30004, 13, Path::LabelStore});
    WriteWatch::ReportStore(Path::PacketOnCpu, "packet executed on the CPU", "WRITE_DATA", 0x11000, 4);
    WriteWatch::Report({"label store", "on the GPU", nullptr, 0, -1, 0x10000, 0x10004, 13});
    Require(History::StoresRecorded() == 12 && History::ReachRecorded() == 1, "store history table: " + std::to_string(History::StoresRecorded()) + " entries and " + std::to_string(History::ReachRecorded()) + " reach entries for 12 stores and 1 address-store reach over the ranges");

    const auto first = Over(0x10000, 0x11000);
    const auto second = Over(0x20000, 0x20100);
    Dump(first.stores);
    Dump(first.reach);
    Dump(second.stores);
    Require(first.total == 9 && first.stores.size() == 9 && first.reachTotal == 1 && first.reach.size() == 1 && second.total == 4 && second.stores.size() == 4 && second.reachTotal == 1, "store history table: the stores intersecting each range are miscounted");
    Require(Ascending(first.stores) && Ascending(second.stores), "store history table: entries are not oldest first");
    const auto& a = first.stores;
    RequireStore(&a[0], Path::GpuWriteNote, 0, 0x10800, 0x10900, 0x1c0000u, 6, 4, "the exact write note of a dispatch");
    RequireStore(&first.reach[0], Path::GpuWriteNote, History::Reach, 0x0, 0x40000, 0x1c0000u, 6, 0, "the address-store reach of a dispatch");
    RequireStore(&a[1], Path::StagedCopyBackChanged, History::Changed, 0x10800, 0x10900, 0x1c0000u, 7, 0, "a changed-bytes staged copy-back");
    RequireStore(&a[2], Path::StagedCopyBackWhole, History::Whole, 0x10800, 0x10900, 0x1c0000u, 7, 0, "a whole-range staged copy-back");
    RequireStore(&a[3], Path::CpuWriteBackCopy, History::Cpu | History::Changed, 0x10800, 0x10900, 0x1c0000u, 6, 0, "a CPU write-back");
    RequireStore(&a[4], Path::LabelStore, 0, 0x10ffc, 0x11000, 0, 8, 0, "a label stored on the GPU");
    RequireStore(&a[5], Path::LabelStore, History::Cpu, 0x10ffc, 0x11000, 0, 8, 1, "a label stored by the CPU");
    RequireStore(&a[6], Path::BufferFill, 0, 0x108f0, 0x20010, 0x1d0000u, 10, 0, "a fill over both ranges");
    RequireStore(&a[7], Path::RecordStore, 0, 0x10ffc, 0x11000, 0, 11, 0, "a recorded store");
    RequireStore(&a[8], Path::PacketOnCpu, History::Cpu, 0x10800, 0x10804, 0x1f0000u, 0, 0, "a packet executed on the CPU");
    const auto& b = second.stores;
    RequireStore(&b[0], Path::DmaCopy, 0, 0x20000, 0x20040, 0, 9, 1, "a DMA_DATA copy on the GPU");
    RequireStore(&b[1], Path::CopyHle, History::Cpu, 0x20000, 0x20040, 0x1e0000u, 9, 0, "a copy HLE on the CPU");
    RequireStore(&b[2], Path::BufferFill, 0, 0x108f0, 0x20010, 0x1d0000u, 10, 0, "the fill over both ranges");
    RequireStore(&b[3], Path::PacketStore, History::Cpu, 0x20000, 0x20008, 0x1f0000u, 0, 2, "a packet store");
    Require(a[0].queue == 0xffffu && a[0].submission == 0, "store history table: a store made outside a packet names a queue or a submission");
    const auto line = History::StoreLine(a[0], a[0].ns);
    Require(line == "#0 +0.000 ms GPU write note on the GPU 0x10800+0x100 program 0x1c0000 element 3 batch 6 queue - submission -, no recorder", "store history table: the write note prints as " + line);
    Require(a[0].submitted == History::UnknownSerial && a[0].completed == History::UnknownSerial && (a[0].flags & History::Completion) == 0, "store history table: a store made without a recorder names submitted or completed batches");
    Require(History::StoreLine(first.reach[0], first.reach[0].ns).starts_with("#r0 +0.000 ms GPU write note on the GPU, reach 0x0+0x40000 "), "store history table: a reach entry does not print from its own ring");
    History::Store landed = a[3];
    landed.submitted = 9;
    landed.completed = 7;
    landed.flags |= History::Completion;
    landed.queue = 0xffffu;
    Require(History::StoreLine(landed, landed.ns).ends_with(" batch 6 queue - submission -, batches through 9 submitted and 7 completed, in a batch completion"), "store history table: a CPU store landed in a completion prints as " + History::StoreLine(landed, landed.ns));
    Require(History::StoreLine(b[3], b[3].ns).find(" packet store by the CPU 0x20000+0x8 program 0x1f0000 route by the CPU after a drain, behind a listed copied writer batch - ") != std::string::npos, "store history table: a packet store made by a label route does not name it: " + History::StoreLine(b[3], b[3].ns));
    Require(History::StoreLine(a[5], a[5].ns).find("label store by the CPU 0x10ffc+0x4 program 0x0 route by the CPU at once batch 8") != std::string::npos, "store history table: the CPU label line does not name its route");

    AgcDriver::GuestMemory::SetCurrentPacket(0x37, 2);
    History::SetSubmission(77);
    WriteWatch::ReportStore(Path::PacketOnCpu, "packet executed on the CPU", "WRITE_DATA", 0x20080, 4);
    AgcDriver::GuestMemory::SetCurrentPacket(AgcDriver::GuestMemory::NoPacket, 0);
    History::SetSubmission(0);
    const auto packet = Over(0x20080, 0x20084);
    Require(packet.stores.size() == 1 && packet.stores[0].queue == 2 && packet.stores[0].submission == 77, "store history table: a store made while executing a packet does not name its queue and submission");

    for (std::uint64_t index = 0; index < 600; ++index) {
        History::Note(Path::GpuWriteNote, 0, 0x10000 + (index % 16) * 0x10, 0x10010 + (index % 16) * 0x10, 0x2a0000u, 1000 + index);
        if (index % 6 == 0) History::Note(Path::GpuWriteNote, History::Reach, 0x0, 0x100000, 0x2b0000u, 1000 + index);
    }
    for (std::uint64_t index = 0; index < 50; ++index) History::Note(Path::LabelStore, History::Cpu, 0x20000 + index * 4, 0x20004 + index * 4, 0, 2000 + index, 1);
    const std::array<History::Query, 3> queries{{{0x10000, 0x11000, History::TripStores, History::TripReach}, {0x20000, 0x20100, History::TripStores, History::TripReach}, {0x30000, 0x30010, History::TripStores, History::TripReach}}};
    const auto found = History::Collect(queries);
    Require(found[0].total == 609 && found[0].stores.size() == History::TripStores && found[0].reachTotal == 101 && found[0].reach.size() == History::TripReach, "store history table: the newest stores of a busy range are miscounted");
    Require(found[0].stores.front().batch == 1088 && found[0].stores.back().batch == 1599 && Ascending(found[0].stores) && found[0].reach.back().batch == 1594 && Ascending(found[0].reach), "store history table: the newest 512 stores of a range are not the newest, oldest first");
    Require(found[1].total == 55 && found[1].stores.size() == 55 && std::ranges::all_of(found[1].stores, [](const History::Store& store) { return store.begin < 0x20100 && 0x20000 < store.end; }), "store history table: the second range lists stores that do not intersect it");
    Require(found[2].total == 0 && found[2].stores.empty() && found[2].reachTotal == 101, "store history table: a range outside the switch lists stores, or misses the reach entries that cover it");

    const std::array<std::pair<std::uint64_t, std::uint64_t>, 3> elements{{{0x10000, 0x11000}, {0x20000, 0x20100}, {0x30000, 0x30010}}};
    const auto trip = History::TripText(elements, 0x2a0000u, 1600, History::Now());
    std::printf("%s\n", trip.substr(0, 4000).c_str());
    Require(trip.starts_with("[store history] loop guard trip of program 0x2a0000 batch 1600: stores AnyPS5 made over its 3 elements, from 663 recorded over 0x10000+0x1000,0x20000+0x100 (the newest 663 kept) and 101 address-store reach entries (the newest 101 kept)\n"), "store history table: the trip head is wrong");
    const auto elementZero = Section(trip, "[store history] element 0 ", "[store history] element 1 ");
    const auto elementOne = Section(trip, "[store history] element 1 ", "[store history] element 2 ");
    Require(elementZero.starts_with("[store history] element 0 0x10000+0x1000: 609 stores (the newest 512, oldest first), 101 address-store reach entries (the newest 64 after them)\n"), "store history table: the busy element's head is wrong");
    Require(Count(elementZero, "\n[store history]   #") == History::TripStores + History::TripReach, "store history table: the busy element printed " + std::to_string(Count(elementZero, "\n[store history]   #")) + " entries");
    Require(Count(elementOne, "\n[store history]   #") == 55 + History::TripReach && elementOne.find("0x10800+") == std::string::npos, "store history table: the second element printed stores of the first");
    Require(trip.find("[store history] element 2 0x30000+0x10: outside the APS5_STORE_HISTORY ranges\n") != std::string::npos, "store history table: an element outside the switch is not named as such");
    Require(trip.find("[store history] waits and labels of batches 9..2049: 0 ") != std::string::npos, "store history table: the wait span of the printed stores is wrong");
    std::vector<std::pair<std::uint64_t, std::uint64_t>> many(40, {0x30000, 0x30010});
    const auto capped = History::TripText(many, 0x2a0000u, 1600, History::Now());
    Require(Count(capped, ": outside the APS5_STORE_HISTORY ranges") == History::TripElements && capped.find("[store history] 8 more elements not shown\n") != std::string::npos, "store history table: the elements of one trip are not bounded");

    for (int kind = 0; kind < static_cast<int>(History::WaitKind::Label); ++kind) History::NoteWait(static_cast<History::WaitKind>(kind), 1, kind == static_cast<int>(History::WaitKind::LateTrusted) ? 2u : 0xffffu, 0x40000 + 0x10 * static_cast<std::uint64_t>(kind), 4, 5, 5, kind == static_cast<int>(History::WaitKind::LateTrusted) ? 9 : 0, 0);
    const std::array<std::byte, 4> labelBytes{std::byte{0x78}, std::byte{0x56}, std::byte{0x34}, std::byte{0x12}};
    History::NoteLabel(5, 1, 0x50000, labelBytes, 0, 31);
    for (int index = 0; index < 1100; ++index) History::NoteWait(History::WaitKind::Satisfied, 0, 0xffffu, 0x60000, 4, 1, 1, 0, History::Landing);
    const auto waits = History::Waits(0, std::numeric_limits<std::uint64_t>::max(), History::TripWaits, History::TripNotableWaits);
    Require(waits.total == 1110 && waits.newest.size() == History::TripWaits && waits.notable.size() == 4, "store history table: the waits are miscounted: " + std::to_string(waits.total) + " total, " + std::to_string(waits.notable.size()) + " notable");
    Require(waits.counts[static_cast<std::size_t>(History::WaitKind::Satisfied)] == 1101 && waits.counts[static_cast<std::size_t>(History::WaitKind::Label)] == 1 && waits.counts[static_cast<std::size_t>(History::WaitKind::HeldAtSubmit)] == 1, "store history table: the waits are miscounted by kind");
    Require(waits.notable[0].kind == History::WaitKind::StoreOrdered && waits.notable[1].kind == History::WaitKind::LateTrusted && waits.notable[2].kind == History::WaitKind::HeldAtSubmit && waits.notable[3].kind == History::WaitKind::Timeout, "store history table: the older notable waits are not store-ordered, late-trusted, held-at-submit and timeout, oldest first");
    const auto late = History::WaitLine(waits.notable[1], waits.notable[1].ns);
    Require(late.find("+0.000 ms wait late-trusted pass, queue 0x1 on 0x40040+0x4 ref 0x5 value 0x5 writer queue 0x2 batch - stamp 9") != std::string::npos, "store history table: a late-trusted wait prints as " + late);
    const auto all = History::Waits(0, std::numeric_limits<std::uint64_t>::max(), 2000, 0);
    const auto label = std::find_if(all.newest.begin(), all.newest.end(), [](const History::Wait& wait) { return wait.kind == History::WaitKind::Label; });
    Require(label != all.newest.end() && History::WaitLine(*label, label->ns).find("label by the CPU at the reap of its batch, behind its completions, queue 0x1 at 0x50000+0x4 value 0x12345678 batch - stamp 31") != std::string::npos, "store history table: the label outcome prints wrong");
    Require(History::WaitLine(all.newest.back(), all.newest.back().ns).find("wait satisfied at entry, queue 0x0 on 0x60000+0x4 ref 0x1 value 0x1 (landing)") != std::string::npos, "store history table: a landing wait prints wrong");

    Require(trip.find("[store summary]") == std::string::npos && History::PrintTrip(std::span(elements).subspan(2), 0x2a0000u, 1600).find("[store summary]") == std::string::npos, "store history table: a trip printed the summary without APS5_STORE_HISTORY_SUMMARY");
    std::size_t printed = 1;
    for (unsigned trips = 1; trips < History::MaxTrips + 2; ++trips) printed += History::PrintTrip(std::span(elements).subspan(2), 0x2a0000u, 1600).empty() ? 0 : 1;
    Require(printed == History::MaxTrips, "store history table: " + std::to_string(printed) + " trips printed, expected the bound of " + std::to_string(History::MaxTrips));

    const auto before = History::StoresRecorded();
    for (std::uint64_t index = 0; index < History::StoreSlots + 1000; ++index) History::Note(Path::DmaCopy, 0, 0x20000, 0x20010, 0, index);
    Require(History::StoresRecorded() == before + History::StoreSlots + 1000, "store history table: the ring lost a ticket");
    const auto wrapped = Over(0x20000, 0x20100, History::StoreSlots, 0);
    Require(wrapped.total == History::StoreSlots && wrapped.stores.size() == History::StoreSlots && wrapped.stores.front().batch == 1000 && wrapped.stores.back().batch == History::StoreSlots + 999 && Ascending(wrapped.stores), "store history table: the wrapped ring does not hold the newest entries, oldest first");
    Require(wrapped.stores.front().ticket == before + 1000 && wrapped.stores.back().ticket == before + History::StoreSlots + 999, "store history table: the wrapped ring's tickets are not contiguous");
    History::Note(Path::CopyHle, History::Cpu, 0x10040, 0x10080, 0x3c0000u, 4242);
    const auto reachBefore = History::ReachRecorded();
    for (std::uint64_t index = 0; index < History::ReachSlots + 10; ++index) History::Note(Path::GpuWriteNote, History::Reach, 0x0, 0x100000, 0x3d0000u, index);
    Require(History::ReachRecorded() == reachBefore + History::ReachSlots + 10, "store history table: the reach ring lost a ticket");
    const auto flooded = Over(0x10040, 0x10080);
    Require(flooded.reachTotal == History::ReachSlots && flooded.reach.size() == History::ReachSlots && flooded.reach.back().batch == History::ReachSlots + 9 && Ascending(flooded.reach), "store history table: the reach ring does not hold its newest entries, oldest first");
    Require(!flooded.stores.empty() && flooded.stores.back().path == Path::CopyHle && flooded.stores.back().batch == 4242, "store history table: address-store reach entries pushed a store out of the history");
    std::puts("store history table tests passed");
    return 0;
}

int Unset() {
    Require(!History::Enabled() && !History::SummaryEnabled() && !WriteWatch::Tracking() && History::Configured().empty(), "store history unset: the history is on without the switch");
    WriteWatch::Report({"GPU write note", nullptr, "dispatch", 0x1c0000u, 3, 0x10800, 0x10900, 6, Path::GpuWriteNote, 0, 4});
    WriteWatch::ReportStore(Path::PacketOnCpu, "packet executed on the CPU", "WRITE_DATA", 0x10800, 4);
    WriteWatch::NoteStore(Path::PacketStore, 0x20000, 8, 2);
    History::Note(Path::RecordStore, 0, 0x10ffc, 0x11000, 0, 11);
    History::NoteWait(History::WaitKind::Satisfied, 0, 0xffffu, 0x60000, 4, 1, 1, 0, 0);
    const std::array<std::byte, 4> bytes{};
    History::NoteLabel(0, 0, 0x60000, bytes, 1, 1);
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> element{{{0x10000, 0x11000}}};
    Require(History::StoresRecorded() == 0 && History::WaitsRecorded() == 0 && History::TripText(element, 1, 1, History::Now()).empty() && History::PrintTrip(element, 1, 1).empty() && Over(0, Everything).total == 0, "store history unset: entries were recorded or printed without the switch");
    std::puts("store history unset tests passed");
    return 0;
}

int Parse() {
    try {
        History::CheckSettings();
    } catch (const std::exception& error) {
        std::printf("rejected: %s\n", error.what());
        return 0;
    }
    std::puts("store history parse: the value was accepted");
    return 1;
}

double PerEvent(std::uint64_t events, const std::function<void()>& run) {
    const auto begin = std::chrono::steady_clock::now();
    run();
    const auto elapsed = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - begin).count();
    return elapsed / static_cast<double>(events);
}

int Bench() {
    constexpr std::uint64_t Events = 2000000;
    const bool enabled = History::Enabled();
    const bool summarized = History::SummaryEnabled();
    volatile std::uint64_t sink = 0;
    History::Note(Path::GpuWriteNote, 0, 0x10000, 0x10010, 0x1c0000u, 0);
    const auto inside = PerEvent(Events, [&] {
        for (std::uint64_t index = 0; index < Events; ++index) History::Note(Path::GpuWriteNote, 0, 0x10000 + (index & 0xff0), 0x10010 + (index & 0xff0), 0x1c0000u, index);
    });
    const auto outside = PerEvent(Events, [&] {
        for (std::uint64_t index = 0; index < Events; ++index) History::Note(Path::GpuWriteNote, 0, 0x90000 + (index & 0xff0), 0x90010 + (index & 0xff0), 0x1c0000u, index);
    });
    const auto report = PerEvent(Events, [&] {
        for (std::uint64_t index = 0; index < Events; ++index) WriteWatch::Report({"GPU write note", nullptr, "dispatch", 0x1c0000u, 0, 0x10000 + (index & 0xff0), 0x10010 + (index & 0xff0), index, Path::GpuWriteNote, 0, 1});
    });
    const auto store = PerEvent(Events, [&] {
        for (std::uint64_t index = 0; index < Events; ++index) WriteWatch::ReportStore(Path::PacketOnCpu, "packet executed on the CPU", "WRITE_DATA", 0x10000 + (index & 0xff0), 4);
    });
    const auto wait = PerEvent(Events, [&] {
        for (std::uint64_t index = 0; index < Events; ++index) History::NoteWait(History::WaitKind::Satisfied, 0, 0xffffu, 0x60000, 4, 1, index, 0, 0);
    });
    static constexpr unsigned Threads = 4;
    const auto contended = PerEvent(Events, [&] {
        std::vector<std::thread> threads;
        for (unsigned thread = 0; thread < Threads; ++thread) {
            threads.emplace_back([thread] {
                for (std::uint64_t index = 0; index < Events / Threads; ++index) History::Note(Path::GpuWriteNote, 0, 0x10000 + (index & 0xff0), 0x10010 + (index & 0xff0), 0x1c0000u + thread, index);
            });
        }
        for (auto& thread : threads) thread.join();
    });
    sink = History::StoresRecorded();
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> elements(History::TripElements, {0x10000, 0x11000});
    std::size_t tripBytes = 0;
    const auto tripMs = PerEvent(1, [&] { tripBytes = History::TripText(elements, 0x1c0000u, Events, History::Now()).size(); }) / 1e6;
    std::printf("store history bench (%s): note inside a range %.1f ns, note outside the ranges %.1f ns, WriteWatch::Report inside %.1f ns, WriteWatch::ReportStore inside %.1f ns, wait or label %.1f ns, note from %u threads %.1f ns per event; %llu stores recorded; the trip text of %zu elements over the full ring took %.1f ms for %zu bytes\n", enabled ? (summarized ? "APS5_STORE_HISTORY and APS5_STORE_HISTORY_SUMMARY set" : "APS5_STORE_HISTORY set") : "switch unset", inside, outside, report, store, wait, Threads, contended, static_cast<unsigned long long>(sink), elements.size(), tripMs, tripBytes);
    Require(enabled == (History::StoresRecorded() != 0), "store history bench: the switch and the recorded stores disagree");
    if (summarized) {
        constexpr std::uint64_t Distinct = 1000000;
        const auto fresh = PerEvent(Distinct, [&] {
            for (std::uint64_t index = 0; index < Distinct; ++index) History::Note(Path::GpuWriteNote, 0, 0x10000 + (index & 0xfff), 0x10001 + (index & 0xfff) + (index >> 12u), 0x1d0000u, index);
        });
        const auto again = PerEvent(Distinct, [&] {
            for (std::uint64_t index = 0; index < Distinct; ++index) History::Note(Path::GpuWriteNote, 0, 0x10000 + (index & 0xfff), 0x10001 + (index & 0xfff) + (index >> 12u), 0x1d0000u, index);
        });
        std::size_t summaryBytes = 0;
        const auto summaryMs = PerEvent(1, [&] { summaryBytes = History::SummaryText(History::Summaries(), History::ReachSummaries(), elements, 0x1c0000u, Events, History::Now()).size(); }) / 1e6;
        std::printf("store summary bench: a store of a new record %.1f ns, the same %llu stores again %.1f ns; %llu records kept, %llu evicted; the summary text of %zu elements over them took %.1f ms for %zu bytes\n", fresh, static_cast<unsigned long long>(Distinct), again, static_cast<unsigned long long>(History::Summaries().Kept()), static_cast<unsigned long long>(History::Summaries().Evicted()), elements.size(), summaryMs, summaryBytes);
        Require(History::Summaries().Kept() >= Distinct, "store summary bench: the distinct stores were not kept as records");
    }
    std::puts("store history bench passed");
    return 0;
}

int Paths(AgcDriver::VulkanDevice& device) {
    Require(History::Enabled() && History::Intersects(0x10000, 0x10010), "store history paths: the test needs APS5_STORE_HISTORY over the whole user address space");
    Block block;
    const auto inPlace = block.Address(InPlaceOffset);
    const auto watchedInPlace = Dispatch(device, WatchedAddress, WatchedCode, block.Pointer(InPlaceOffset), InPlaceBytes);
    device.WaitIdle();
    Require(block.Word(InPlaceOffset + 4) == WatchedValue, "store history paths: the in-place stores did not land");

    const auto staged = block.Address(StagedOffset);
    static_cast<void>(Dispatch(device, WatchedAddress, WatchedCode, block.Pointer(StagedOffset), StagedBytes));
    const auto writerStaged = Dispatch(device, WriterAddress, WriterCode, block.Pointer(StagedOffset), StagedBytes);
    device.WaitIdle();
    Require(block.Word(StagedOffset + 4) == WriterValue, "store history paths: the staged stores did not land");

    Words = {0u, 0u, 0u, 0u};
    const auto words = AddressOf(Words.data());
    const auto writerCopy = Dispatch(device, WriterAddress, WriterCode, Words.data(), sizeof(Words));
    device.WaitIdle();
    Require(Words[1] == WriterValue && Words[2] == WriterValue, "store history paths: the CPU write-back did not land");

    static_cast<void>(Dispatch(device, WriterAddress, WriterCode, block.Pointer(InPlaceOffset), InPlaceBytes));
    int labelReason = 0;
    std::uint64_t labelBatch = 0;
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        std::array<std::byte, 4> bytes{};
        std::memcpy(bytes.data(), &LabelValue, sizeof(LabelValue));
        labelBatch = Recorder::Active()->OpenSerial();
        labelReason = device.WriteLabelOnGpu(block.Address(LabelOffset), bytes, 77, 0, false);
        if (labelReason >= 1 && labelReason <= 4) {
            if (labelReason != 1) device.WaitIdle();
            AgcDriver::GuestMemory::Write(block.Address(LabelOffset), bytes, 4);
        }
    }
    device.WaitIdle();
    Require(block.Word(LabelOffset) == LabelValue, "store history paths: the label did not land");

    for (std::size_t at = 0; at < CopyBytes; ++at) *block.Pointer(CopySourceOffset + at) = static_cast<std::byte>(0x40 + at);
    std::array<int, 2> copyPaths{};
    std::array<std::uint64_t, 2> copyBatches{};
    for (std::size_t pass = 0; pass < 2; ++pass) {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        copyBatches[pass] = Recorder::Active()->OpenSerial();
        copyPaths[pass] = device.CopyBuffer(block.Address(CopyOffset + pass * CopyBytes), block.Address(CopySourceOffset), CopyBytes, pass == 0 ? std::size_t{1} << 20u : 0, std::size_t{1} << 30u, 0, pass == 0 ? CopyProgramAddress : 0, 0, [](std::span<const std::byte>, std::uint64_t) {}).path;
    }
    device.WaitIdle();

    bool filled = false;
    std::uint64_t fillBatch = 0;
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        fillBatch = Recorder::Active()->OpenSerial();
        const std::array<std::uint32_t, 4> pattern{0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
        filled = device.FillBuffer(block.Address(FillOffset), FillBytes, pattern);
    }
    device.WaitIdle();

    AgcDriver::QueueState queue;
    const auto packetAddress = block.Address(PacketOffset);
    const std::vector<std::uint32_t> writeData{0xc0043700u, 0x100u, static_cast<std::uint32_t>(packetAddress), static_cast<std::uint32_t>(packetAddress >> 32u), 0xe1e2e3e4u, 0xf1f2f3f4u};
    AgcDriver::Pm4::Validate(writeData, 0);
    AgcDriver::Pm4::Execute(writeData, queue);
    AgcDriverStoreGuestLabel_nid_postfix(reinterpret_cast<std::uint64_t*>(block.Pointer(GuestLabelOffset)), 0x0123456789abcdefull);
    Require(block.Word(PacketOffset) == 0xe1e2e3e4u && block.Word(GuestLabelOffset) == 0x89abcdefu, "store history paths: the CPU stores did not land");

    const auto entries = Over(block.Address(0), block.Address(Unit));
    const auto copied = Over(words, words + sizeof(Words));
    Dump(entries.stores);
    Dump(copied.stores);
    Failures failures;
    failures.Check(entries.reachTotal == 0, "store history paths: a dispatch without address-based stores recorded an address-store reach");
    failures.Add(Mismatch(Find(entries.stores, [&](const History::Store& store) { return store.path == Path::GpuWriteNote && store.program == WatchedAddress && store.begin == inPlace; }), Path::GpuWriteNote, 0, inPlace, inPlace + InPlaceBytes, WatchedAddress, watchedInPlace, 1, "the in-place dispatch's write note (its exact element range)"));
    const auto* stagedBack = Find(entries.stores, [&](const History::Store& store) { return (store.path == Path::StagedCopyBackChanged || store.path == Path::StagedCopyBackWhole) && store.program == WriterAddress; });
    failures.Check(stagedBack != nullptr && stagedBack->begin == staged && stagedBack->end == staged + StagedBytes && stagedBack->batch == writerStaged, "store history paths: no staged copy-back of the writer over its element");
    failures.Check(stagedBack != nullptr && stagedBack->flags == (stagedBack->path == Path::StagedCopyBackWhole ? History::Whole : History::Changed), "store history paths: the staged copy-back's flags do not say whether it stored the whole range or the changed bytes");
    if (GuestViewsListed(staged, StagedBytes)) failures.Check(Find(entries.stores, [&](const History::Store& store) { return store.path == Path::CarriedShadowPublish && store.begin == staged; }) != nullptr, "store history paths: no carried-shadow publish of the staged region");
    else std::puts("store history paths: the staged region's guest views cannot be listed here, so no carried-shadow publish is expected");
    const auto* writtenBack = Find(copied.stores, [&](const History::Store& store) { return store.path == Path::CpuWriteBackCopy; });
    failures.Add(Mismatch(writtenBack, Path::CpuWriteBackCopy, History::Cpu | History::Changed | History::Completion, words, words + sizeof(Words), WriterAddress, writerCopy, 0, "the CPU write-back of a copied element, landed in its batch's completion"));
    failures.Check(writtenBack != nullptr && writtenBack->completed != History::UnknownSerial && writtenBack->completed >= writerCopy && writtenBack->submitted >= writtenBack->completed && writtenBack->queue == 0xffffu && writtenBack->submission == 0, "store history paths: the CPU write-back does not name the batches submitted and completed when it landed, or names the reaping thread's packet");
    const auto* writerNote = Find(copied.stores, [&](const History::Store& store) { return store.path == Path::GpuWriteNote && store.program == WriterAddress; });
    failures.Check(writerNote != nullptr && writerNote->submitted == writerCopy - 1 && writerNote->completed <= writerNote->submitted && (writerNote->flags & History::Completion) == 0, "store history paths: the GPU write note does not name the batches submitted and completed when it was recorded");
    failures.Check(writtenBack != nullptr && writerNote != nullptr && writerNote->completed < writerCopy && writtenBack->completed >= writerNote->batch, "store history paths: the serials do not order the CPU write-back after its writer's GPU batch");
    const auto labelAddress = block.Address(LabelOffset);
    const auto* labelEntry = Find(entries.stores, [&](const History::Store& store) { return store.path == Path::LabelStore; });
    if (labelReason == 0) failures.Add(Mismatch(labelEntry, Path::LabelStore, 0, labelAddress, labelAddress + 4, 0, labelBatch, 0, "the label store on the GPU"));
    else failures.Check(labelEntry == nullptr, "store history paths: the decision to store a label by the CPU was recorded as a store");
    if (labelReason == 0) failures.Add(Mismatch(Find(entries.stores, [&](const History::Store& store) { return store.path == Path::RecordStore; }), Path::RecordStore, 0, labelAddress, labelAddress + 4, 0, labelBatch, 0, "the label's recorded GPU store"));
    const auto labels = History::Waits(0, std::numeric_limits<std::uint64_t>::max(), History::WaitSlots, 0);
    failures.Check(std::ranges::any_of(labels.newest, [&](const History::Wait& wait) { return wait.kind == History::WaitKind::Label && wait.address == labelAddress && wait.writer == static_cast<std::uint32_t>(labelReason) && wait.value == LabelValue && wait.stamp == 77; }), "store history paths: the label's route is not in the wait and label ring");
    for (std::size_t pass = 0; pass < 2; ++pass) {
        const auto destination = block.Address(CopyOffset + pass * CopyBytes);
        if (copyPaths[pass] != 0 && copyPaths[pass] != 1 && copyPaths[pass] != 3) continue;
        failures.Add(Mismatch(Find(entries.stores, [&](const History::Store& store) { return (store.path == Path::CopyHle || store.path == Path::DmaCopy) && store.begin == destination; }), pass == 0 ? Path::CopyHle : Path::DmaCopy, copyPaths[pass] == 0 ? std::uint8_t{History::Cpu} : std::uint8_t{0}, destination, destination + CopyBytes, pass == 0 ? CopyProgramAddress : 0, copyBatches[pass], static_cast<std::uint32_t>(copyPaths[pass]), pass == 0 ? "the copy HLE" : "the DMA_DATA copy"));
    }
    if (filled) failures.Add(Mismatch(Find(entries.stores, [&](const History::Store& store) { return store.path == Path::BufferFill; }), Path::BufferFill, 0, block.Address(FillOffset), block.Address(FillOffset) + FillBytes, 0, fillBatch, 0, "the GPU fill"));
    const auto* executed = Find(entries.stores, [&](const History::Store& store) { return store.path == Path::PacketOnCpu; });
    failures.Check(executed != nullptr && executed->flags == History::Cpu && executed->begin == packetAddress && executed->end == packetAddress + 8, "store history paths: no entry for the WRITE_DATA executed on the CPU");
    const auto* guestLabel = Find(entries.stores, [&](const History::Store& store) { return store.path == Path::GuestLabelStore; });
    failures.Check(guestLabel != nullptr && guestLabel->flags == History::Cpu && guestLabel->begin == block.Address(GuestLabelOffset) && guestLabel->end == block.Address(GuestLabelOffset) + 8, "store history paths: no entry for the guest label store");
    failures.Finish("store history paths");
    Require(WriteWatch::Lines().empty(), "store history paths: [watch] lines were printed without APS5_WATCH_WRITES_PROGRAMS");
    std::printf("store history paths: label reason %d, copy paths %d %d, fill %d, staged copy-back %s, %llu stores and %llu waits or labels recorded\n", labelReason, copyPaths[0], copyPaths[1], filled ? 1 : 0, stagedBack == nullptr ? "none" : stagedBack->path == Path::StagedCopyBackWhole ? "whole" : "changed", static_cast<unsigned long long>(History::StoresRecorded()), static_cast<unsigned long long>(History::WaitsRecorded()));
    if (labelReason != 0 || !filled || copyPaths[0] != 0 || copyPaths[1] != 1) std::printf("store history paths: not checked on this device: %s%s%s%s\n", labelReason != 0 ? "the label's GPU store and its recorded store; " : "", !filled ? "the GPU fill; " : "", copyPaths[0] != 0 ? "the copy HLE by the CPU; " : "", copyPaths[1] != 1 ? "the DMA_DATA copy on the GPU; " : "");
    std::puts("store history paths tests passed");
    return 0;
}

std::uint64_t ShadowAndPublishOnCpu(const AgcDriver::Graphics::Context& context, std::uint64_t unit, bool writeBeforeReap) {
    using namespace AgcDriver::Graphics;
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    const auto* import = ExistingHostImportFor(context, unit, ShadowUnitBytes);
    Require(import != nullptr, "store history storage: the guest block has no host import after the write-back");
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr, "store history storage: no active recorder");
    AgcDriver::GuestMemory::CollectWritesUncached(unit, ShadowUnitBytes);
    const auto destination = ShadowDestinationFor(context, *import, unit, unit + ShadowUnitBytes);
    Require(destination.has_value(), "store history storage: the import has no unit shadow for the unit");
    const auto commands = recorder->Commands();
    recorder->Keep(destination->slab);
    context.Function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(commands, destination->buffer, destination->offset, ShadowUnitBytes, SlabWord);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    recorder->MarkCovered(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    const ShadowedRange range{unit, unit + ShadowUnitBytes, destination->slab};
    MarkShadowed(*import, std::span(&range, 1), AgcDriver::GuestMemory::TrackerGeneration());
    const auto batch = recorder->OpenSerial();
    {
        const PublishOnCpuScope onCpu;
        Require(PublishShadow(unit, ShadowUnitBytes, PublishScope::Whole, PublishReason::Address) == 1, "store history storage: the publish selected no unit");
    }
    if (writeBeforeReap) std::memset(reinterpret_cast<void*>(static_cast<std::uintptr_t>(unit)), HostByte, 64);
    recorder->Sync();
    return batch;
}

std::size_t CountPath(const std::vector<History::Store>& stores, Path path) {
    return static_cast<std::size_t>(std::count_if(stores.begin(), stores.end(), [&](const History::Store& store) { return store.path == path; }));
}

int Storage(AgcDriver::VulkanDevice& device) {
    using namespace AgcDriver::Graphics;
    Require(History::Enabled(), "store history storage: the test needs APS5_STORE_HISTORY");
    Failures failures;
    std::vector<std::string> unchecked;
    Block roundTrip(StorageBlockBytes);
    const auto image = roundTrip.Address(0);
    if (!AgcDriver::GuestMemory::Watched(image, ImageBytes)) {
        unchecked.push_back("the CPU round trip of an idle store (the guest block is not write-watched)");
    } else {
        StoreImage(device, image, 0u);
        {
            std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
            StorageTexture::FlushAllPending("idle");
        }
        device.WaitIdle();
        Require(roundTrip.Word(0) == ImageStored && roundTrip.Word(100u * ImageWidth * 4u) == ImageStored, "store history storage: the image's results did not reach guest memory");
        const auto entries = Over(image, image + ImageBytes);
        Dump(entries.stores);
        const auto* cpu = Find(entries.stores, [](const History::Store& store) { return store.path == Path::ImageStoreBack && (store.flags & History::Cpu) != 0; });
        failures.Check(cpu != nullptr && cpu->flags == (History::Cpu | History::Changed) && cpu->begin >= image && cpu->end <= image + ImageBytes && cpu->begin < cpu->end, "store history storage: the CPU round trip of the idle store into guest memory was not recorded as a CPU image store-back of changed bytes");
        failures.Check(cpu != nullptr && cpu->completed != History::UnknownSerial && cpu->submitted >= cpu->completed, "store history storage: the CPU image store-back does not name the batches submitted and completed when it landed");
    }
    if (!UnitShadowEnabled()) {
        unchecked.push_back("the CPU publish of a unit shadow (unit shadows are off)");
    } else {
        Block shadowed(StorageBlockBytes);
        StoreImage(device, shadowed.Address(0), Standard256B);
        Require(StorageTexture::FlushPending(shadowed.Address(0), ImageBytes, nullptr, "test", PublishScope::None), "store history storage: the image's store left no results pending");
        if (!AnyShadowedOverlaps(shadowed.Address(0), ShadowUnitBytes)) {
            unchecked.push_back("the CPU publish of a unit shadow (the write-back did not retile into a unit shadow)");
        } else {
            device.WaitIdle();
            const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(device);
            const auto stored = shadowed.Address(4u * ShadowUnitBytes);
            const auto storedBatch = ShadowAndPublishOnCpu(context, stored, false);
            device.WaitIdle();
            Require(shadowed.Word(4u * ShadowUnitBytes) == SlabWord && shadowed.Word(5u * ShadowUnitBytes - 4u) == SlabWord, "store history storage: the CPU publish did not store the unit");
            const auto landed = Over(stored, stored + ShadowUnitBytes);
            Dump(landed.stores);
            failures.Check(CountPath(landed.stores, Path::UnitShadowPublish) == 1, "store history storage: the CPU publish of one unit is not one entry: " + std::to_string(CountPath(landed.stores, Path::UnitShadowPublish)));
            failures.Add(Mismatch(Find(landed.stores, [](const History::Store& store) { return store.path == Path::UnitShadowPublish; }), Path::UnitShadowPublish, History::Cpu | History::Whole | History::Completion, stored, stored + ShadowUnitBytes, 0, storedBatch, 0, "the unit stored by the CPU publish at the reap of its batch"));
            const auto* publish = Find(landed.stores, [](const History::Store& store) { return store.path == Path::UnitShadowPublish; });
            failures.Check(publish != nullptr && publish->completed != History::UnknownSerial && publish->completed >= storedBatch, "store history storage: the CPU publish's entry does not show its batch completed when it landed");
            const auto dropped = shadowed.Address(5u * ShadowUnitBytes);
            static_cast<void>(ShadowAndPublishOnCpu(context, dropped, true));
            device.WaitIdle();
            const bool keptHostBytes = *shadowed.Pointer(5u * ShadowUnitBytes) == std::byte{HostByte};
            const auto stale = Over(dropped, dropped + ShadowUnitBytes);
            Dump(stale.stores);
            if (keptHostBytes) failures.Check(CountPath(stale.stores, Path::UnitShadowPublish) == 0, "store history storage: a unit the CPU publish dropped as stale was recorded as stored");
            else failures.Check(CountPath(stale.stores, Path::UnitShadowPublish) == 1, "store history storage: a unit the CPU publish stored over a CPU write was not recorded");
            std::printf("store history storage: the publish over a CPU write %s the unit\n", keptHostBytes ? "dropped" : "stored");
        }
    }
    Block addressed(StorageBlockBytes);
    const auto base = addressed.Address(0x3000);
    const auto target = base + 0x100u;
    std::vector<std::uint32_t> globalUserData(10, 0u);
    globalUserData[8] = static_cast<std::uint32_t>(base);
    globalUserData[9] = static_cast<std::uint32_t>(base >> 32u);
    const auto globalBatch = OpenSerial();
    DispatchWave(device, StoreGlobalCode, globalUserData);
    device.WaitIdle();
    Require(addressed.Word(0x3100) == GlobalStored, "store history storage: the store through an address did not land");
    const auto program = AddressOf(StoreGlobalCode.data());
    const auto through = Over(target, target + 4);
    Dump(through.stores);
    Dump(through.reach);
    failures.Check(std::ranges::any_of(through.reach, [&](const History::Store& store) { return store.path == Path::GpuWriteNote && store.flags == History::Reach && store.program == program && store.batch == globalBatch && store.begin <= target && target + 4 <= store.end; }), "store history storage: the address-based dispatch's reach over the stored word was not recorded as a reach entry");
    failures.Check(std::ranges::any_of(through.stores, [&](const History::Store& store) { return store.path == Path::GpuAddressStores && store.flags == History::Completion && store.program == program && store.batch == globalBatch && store.begin <= target && target + 4 <= store.end && store.end - store.begin <= 0x10000; }), "store history storage: the page the address-based dispatch stored to was not recorded when its batch completed");
    failures.Check(std::ranges::none_of(through.stores, [](const History::Store& store) { return (store.flags & History::Reach) != 0; }), "store history storage: a reach entry was listed with the stores");
    failures.Finish("store history storage");
    for (const auto& what : unchecked) std::printf("store history storage: not checked on this device: %s\n", what.c_str());
    std::puts("store history storage tests passed");
    return 0;
}

std::string ReadText(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

int Trip(AgcDriver::VulkanDevice& device) {
    const char* directorySetting = std::getenv("APS5_LOOP_GUARD_DUMP_DIR");
    Require(History::Enabled() && directorySetting != nullptr && *directorySetting != '\0', "store history trip: the test needs APS5_STORE_HISTORY and APS5_LOOP_GUARD_DUMP_DIR");
    const std::filesystem::path directory(directorySetting);
    std::error_code removed;
    std::filesystem::remove_all(directory, removed);
    Block other;
    const auto words = AddressOf(Words.data());
    Words = {0u, 0u, 0u, 0u};
    const auto overwrite = Dispatch(device, OverwriteAddress, WriterCode, Words.data(), sizeof(Words));
    device.WaitIdle();
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        const std::array<std::uint32_t, 4> pattern{1u, 2u, 3u, 4u};
        static_cast<void>(device.FillBuffer(other.Address(0), 0x100, pattern));
    }
    device.WaitIdle();
    Words = {0u, 0u, 0u, 0u};
    const auto guarded = Compile(device, GuardedAddress, MarkerLoopCode, Words.data(), sizeof(Words));
    Require(guarded.loopGuarded, "store history trip: the guarded program is not listed in APS5_LOOP_GUARD_PROGRAMS");
    const auto batch = OpenSerial();
    device.Dispatch(guarded, 1, 1, 1, {}, GuardedAddress);
    device.WaitIdle();
    Require(AgcDriver::Graphics::LoopGuardTripped(), "store history trip: the guarded program did not trip the loop guard");
    std::vector<std::filesystem::path> indexes;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (entry.path().extension() == ".txt") indexes.push_back(entry.path());
    }
    Require(indexes.size() == 1, "store history trip: " + std::to_string(indexes.size()) + " dump indexes after one trip");
    const auto index = ReadText(indexes.front());
    std::printf("loop guard dump index:\n%s", index.c_str());
    const auto head = "[store history] loop guard trip of program " + HexText(GuardedAddress) + " batch " + std::to_string(batch) + ": stores AnyPS5 made over its 1 elements, from ";
    Require(index.find(head) != std::string::npos, "store history trip: the dump index has no store history of the trip");
    const auto element = Section(index, "[store history] element 0 " + HexText(words) + "+0x10: ", "[store history] waits and labels of batches ");
    Require(element.find(" GPU write note on the GPU " + HexText(words) + "+0x10 program " + HexText(OverwriteAddress) + " element 0 batch " + std::to_string(overwrite) + " ") != std::string::npos, "store history trip: the earlier writer's write note is not listed for the tripping element");
    Require(element.find(" CPU write-back, CPU copy by the CPU, changed bytes " + HexText(words) + "+0x10 program " + HexText(OverwriteAddress) + " ") != std::string::npos, "store history trip: the earlier writer's CPU write-back is not listed for the tripping element");
    Require(element.find(" GPU write note on the GPU " + HexText(words) + "+0x10 program " + HexText(GuardedAddress) + " element 0 batch " + std::to_string(batch) + " ") != std::string::npos, "store history trip: the tripping dispatch's own write note is not listed");
    Require(element.find(HexText(other.Address(0)) + "+0x100") == std::string::npos, "store history trip: a store that does not intersect the element is listed for it");
    Require(index.find("[store history] waits and labels of batches " + std::to_string(overwrite) + "..") != std::string::npos, "store history trip: the waits are not those of the batches the listed stores span");
    if (!History::SummaryEnabled()) {
        Require(index.find("[store summary]") == std::string::npos, "store history trip: the dump index has a summary without APS5_STORE_HISTORY_SUMMARY");
    } else {
        const auto tripText = " (trip-" + std::to_string(batch - overwrite) + ")";
        Require(index.find("[store summary] loop guard trip of program " + HexText(GuardedAddress) + " batch " + std::to_string(batch) + ": ") != std::string::npos, "store history trip: the dump index has no store summary of the trip");
        const auto summary = Section(index, "[store summary] element 0 " + HexText(words) + "+0x10: ", "[store summary]   address-store reach records");
        Require(summary.find("[store summary]   other writer " + HexText(OverwriteAddress) + ": ") != std::string::npos && summary.find("[store summary]   tripping program " + HexText(GuardedAddress) + ": ") != std::string::npos, "store history trip: the summary does not sum the earlier writer apart from the tripping program");
        Require(summary.find("[store summary]     other writer " + HexText(OverwriteAddress) + ": GPU write note on the GPU " + HexText(words) + "+0x10 element 0: 1 store, first ") != std::string::npos && summary.find(" batch " + std::to_string(overwrite) + tripText + " ") != std::string::npos, "store history trip: the earlier writer's write note is not summarized with its batch relative to the trip");
        Require(summary.find("[store summary]     other writer " + HexText(OverwriteAddress) + ": CPU write-back, CPU copy by the CPU, changed bytes") != std::string::npos, "store history trip: the earlier writer's CPU write-back is not summarized");
        Require(summary.find("[store summary]     tripping program " + HexText(GuardedAddress) + ": GPU write note on the GPU " + HexText(words) + "+0x10 element 0: 1 store, first ") != std::string::npos, "store history trip: the tripping dispatch's own write note is not summarized");
        Require(summary.find(HexText(other.Address(0)) + "+0x100") == std::string::npos, "store history trip: a store that does not intersect the element is summarized for it");
    }
    std::puts("store history trip tests passed");
    return 0;
}

int Waits() {
    Require(History::Enabled(), "store history waits: the test needs APS5_STORE_HISTORY");
    alignas(8) static std::atomic<std::uint32_t> ready{1};
    alignas(8) static std::atomic<std::uint32_t> held{0};
    const auto wait = [](const std::atomic<std::uint32_t>& label, std::uint32_t value) {
        const auto address = AddressOf(&label);
        return std::vector<std::uint32_t>{0xc0053c00u, 0x13u, static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u), value, 0xffffffffu, 0x19u};
    };
    auto satisfied = wait(ready, 1);
    Packet first{satisfied.data(), static_cast<std::uint32_t>(satisfied.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&first) == 0, "store history waits: the first submission failed");
    AgcDriverWaitIdle_nid_postfix();
    auto blocked = wait(held, 1);
    Packet second{blocked.data(), static_cast<std::uint32_t>(blocked.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&second) == 0, "store history waits: the second submission failed");
    const auto reached = [] {
        std::array<AgcDriver::AwaitedWait, 16> waits{};
        const auto count = AgcDriverAwaitedWaits_nid_postfix(waits.data(), waits.size());
        return std::ranges::any_of(std::span(waits.data(), count), [](const AgcDriver::AwaitedWait& awaited) { return awaited.address == AddressOf(&held); });
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!reached() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Require(reached(), "store history waits: the queue did not block on the held label");
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    held.store(1, std::memory_order_release);
    AgcDriverWaitIdle_nid_postfix();
    alignas(8) static std::array<std::uint32_t, 4> labels{};
    const auto low = [](const void* at) { return static_cast<std::uint32_t>(AddressOf(at)); };
    const auto high = [](const void* at) { return static_cast<std::uint32_t>(AddressOf(at) >> 32u); };
    const std::array<std::vector<std::uint32_t>, 3> stores{{
        {0xc0064900u, 0x514u, (1u << 29u) | (2u << 24u), low(&labels[0]), high(&labels[0]), 0x1001u, 0u, 0u},
        {0xc0064900u, 0x514u, 1u << 29u, low(&labels[1]), high(&labels[1]), 0x1002u, 0u, 0u},
        {0xc0055000u, 2u << 29u, 0x1003u, 0u, low(&labels[2]), high(&labels[2]), 4u},
    }};
    for (const auto& words : stores) {
        auto copy = words;
        Packet packet{copy.data(), static_cast<std::uint32_t>(copy.size()), 0, {}};
        Require(sceAgcDriverSubmitDcb(&packet) == 0, "store history waits: a label submission failed");
        AgcDriverWaitIdle_nid_postfix();
    }
    Require(labels[0] == 0x1001u && labels[1] == 0x1002u && labels[2] == 0x1003u, "store history waits: the labels did not land");
    LibcRunShutdown_nid_postfix();
    const auto span = History::Waits(0, std::numeric_limits<std::uint64_t>::max(), History::WaitSlots, 0);
    const auto now = History::Now();
    for (const auto& entry : span.newest) std::printf("wait: %s\n", History::WaitLine(entry, now).c_str());
    const auto has = [&](History::WaitKind kind, const void* label, std::uint64_t value) {
        return std::ranges::any_of(span.newest, [&](const History::Wait& entry) { return entry.kind == kind && entry.address == AddressOf(label) && entry.bytes == 4 && entry.reference == 1 && entry.value == value && entry.queue == 0; });
    };
    Failures failures;
    failures.Check(has(History::WaitKind::Satisfied, &ready, 1), "store history waits: the wait satisfied at entry was not recorded");
    failures.Check(has(History::WaitKind::Timeout, &held, 0), "store history waits: the wait's timeout was not recorded");
    failures.Check(has(History::WaitKind::Polled, &held, 1), "store history waits: the wait satisfied after polling was not recorded");
    const auto labelNames = std::array<const char*, 3>{"RELEASE_MEM with an interrupt", "RELEASE_MEM", "DMA_DATA data"};
    for (std::size_t index = 0; index < 3; ++index) {
        const auto address = AddressOf(&labels[index]);
        const auto found = Over(address, address + 4);
        for (const auto& store : found.stores) std::printf("label %zu: %s\n", index, History::StoreLine(store, now).c_str());
        const auto route = std::find_if(span.newest.begin(), span.newest.end(), [&](const History::Wait& entry) { return entry.kind == History::WaitKind::Label && entry.address == address; });
        const std::uint32_t reason = route == span.newest.end() ? 4u : route->writer;
        std::printf("label %zu (%s): route %u%s\n", index, labelNames[index], reason, route == span.newest.end() ? ", without a device" : "");
        const auto stored = [&](const History::Store& store) { return store.begin == address && store.end == address + 4; };
        if (reason == 0) {
            failures.Check(std::ranges::any_of(found.stores, [&](const History::Store& store) { return stored(store) && store.path == Path::LabelStore && store.flags == 0; }), std::string("store history waits: the ") + labelNames[index] + " label stored on the GPU was not recorded");
        } else if (reason != 5) {
            const auto byTheCpu = std::ranges::count_if(found.stores, [&](const History::Store& store) { return stored(store) && store.flags == History::Cpu && ((store.path == Path::LabelStore && store.aux == reason) || (index == 2 && store.path == Path::PacketStore)); });
            failures.Check(byTheCpu == 1 && std::ranges::none_of(found.stores, [&](const History::Store& store) { return store.path == Path::LabelStore && store.aux != reason; }), std::string("store history waits: the ") + labelNames[index] + " label stored by the CPU was not recorded once, with its route");
        }
    }
    failures.Finish("store history waits");
    std::puts("store history waits tests passed");
    return 0;
}

constexpr std::int64_t SummaryNow = 1000000000000ll;
constexpr std::int64_t Millisecond = 1000000ll;

History::Store StoreAt(std::int64_t ns, std::uint64_t begin, std::uint64_t end, std::uint64_t program, std::uint64_t batch, Path path = Path::GpuWriteNote, std::uint8_t flags = 0, std::uint32_t aux = 0) {
    History::Store store;
    store.ns = ns;
    store.begin = begin;
    store.end = end;
    store.program = program;
    store.batch = batch;
    store.submission = batch + 1000;
    store.submitted = batch - 1;
    store.completed = batch - 2;
    store.queue = static_cast<std::uint32_t>(batch & 0xffu);
    store.path = path;
    store.flags = flags;
    store.aux = aux;
    return store;
}

std::vector<History::Summary> All(const History::SummaryTable& table) {
    std::vector<History::Summary> all;
    table.Visit([&](const History::Summary& summary) { all.push_back(summary); });
    std::sort(all.begin(), all.end(), [](const History::Summary& a, const History::Summary& b) { return std::tie(a.begin, a.end, a.program, a.path, a.flags, a.aux) < std::tie(b.begin, b.end, b.program, b.path, b.flags, b.aux); });
    return all;
}

const History::Summary* FindSummary(const std::vector<History::Summary>& all, std::uint64_t begin, std::uint64_t end, std::uint64_t program, Path path = Path::GpuWriteNote, std::uint8_t flags = 0, std::uint32_t aux = 0) {
    const auto found = std::find_if(all.begin(), all.end(), [&](const History::Summary& summary) { return summary.begin == begin && summary.end == end && summary.program == program && summary.path == path && summary.flags == flags && summary.aux == aux; });
    return found == all.end() ? nullptr : &*found;
}

std::uint64_t Stores(const std::vector<History::Summary>& all) {
    std::uint64_t stores = 0;
    for (const auto& summary : all) stores += summary.count;
    return stores;
}

std::vector<std::string> Lines(const std::string& text, std::string_view prefix) {
    std::vector<std::string> lines;
    std::size_t at = 0;
    while (at < text.size()) {
        const auto end = text.find('\n', at);
        const auto line = text.substr(at, end == std::string::npos ? std::string::npos : end - at);
        if (line.starts_with(prefix)) lines.push_back(line);
        if (end == std::string::npos) break;
        at = end + 1;
    }
    return lines;
}

double LastMs(const std::string& line) {
    const auto at = line.find("; last ");
    Require(at != std::string::npos, "store summary: a record line has no last store: " + line);
    return std::strtod(line.c_str() + at + 7, nullptr);
}

void Coalescing(Failures& failures) {
    failures.Check(History::Summaries().Capacity() == History::SummaryRecords && History::SummaryRecords == 4194304u && History::ReachSummaries().Capacity() == 4096u, "store summary: the tables do not hold 4194304 records and 4096 reach records");
    failures.Check(History::Summaries().Kept() == 0 && History::ReachSummaries().Kept() == 0, "store summary: records before any store");
    AgcDriver::GuestMemory::SetCurrentPacket(0x37, 2);
    History::SetSubmission(70);
    History::Note(Path::GpuWriteNote, 0, 0x10800, 0x10900, 0x1c0000u, 5, 4);
    AgcDriver::GuestMemory::SetCurrentPacket(AgcDriver::GuestMemory::NoPacket, 0);
    History::SetSubmission(0);
    History::Note(Path::GpuWriteNote, 0, 0x10800, 0x10900, 0x1c0000u, 6, 4);
    AgcDriver::GuestMemory::SetCurrentPacket(0x37, 3);
    History::SetSubmission(71);
    History::Note(Path::GpuWriteNote, 0, 0x10800, 0x10900, 0x1c0000u, 7, 4);
    AgcDriver::GuestMemory::SetCurrentPacket(AgcDriver::GuestMemory::NoPacket, 0);
    History::SetSubmission(0);
    History::Note(Path::GpuWriteNote, 0, 0x10800, 0x10900, 0x1d0000u, 8, 4);
    History::Note(Path::GpuWriteNote, 0, 0x10800, 0x10900, 0x1c0000u, 9, 5);
    History::Note(Path::StagedCopyBackChanged, History::Changed, 0x10800, 0x10900, 0x1c0000u, 9);
    History::Note(Path::GpuWriteNote, History::Cpu, 0x10800, 0x10900, 0x1c0000u, 9, 4);
    History::Note(Path::GpuWriteNote, 0, 0x10800, 0x10a00, 0x1c0000u, 9, 4);
    History::Note(Path::GpuWriteNote, 0, 0x10700, 0x10900, 0x1c0000u, 9, 4);
    History::Note(Path::GpuWriteNote, History::Reach, 0x0, 0x100000, 0x2b0000u, 9);
    History::Note(Path::GpuWriteNote, History::Reach, 0x0, 0x100000, 0x2b0000u, 10);
    History::Note(Path::GpuWriteNote, 0, 0x90000, 0x90010, 0x1c0000u, 9, 4);
    WriteWatch::Report({"label store", "on the GPU", nullptr, 0, -1, 0x10ffc, 0x11000, 8, Path::LabelStore, 0, 0});
    WriteWatch::Report({"label store", "on the GPU", nullptr, 0, -1, 0x10ffc, 0x11000, 11, Path::LabelStore, 0, 0});
    const auto all = All(History::Summaries());
    const auto reach = All(History::ReachSummaries());
    const auto now = History::Now();
    for (const auto& summary : all) std::printf("record: %s\n", History::SummaryLine(summary, 0x2a0000u, 10, now).c_str());
    for (const auto& summary : reach) std::printf("reach record: %s\n", History::SummaryLine(summary, 0x2a0000u, 10, now).c_str());
    failures.Check(History::StoresRecorded() == 11 && History::ReachRecorded() == 2, "store summary: the ring did not record the 11 stores and 2 reach entries");
    failures.Check(History::Summaries().Kept() == 8 && all.size() == 8 && Stores(all) == 11 && History::Summaries().Evicted() == 0, "store summary: 11 stores over the ranges made " + std::to_string(all.size()) + " records of " + std::to_string(Stores(all)) + " stores, expected 8 of 11");
    failures.Check(History::ReachSummaries().Kept() == 1 && reach.size() == 1 && reach[0].count == 2 && reach[0].first.batch == 9 && reach[0].last.batch == 10 && reach[0].flags == History::Reach && !FindSummary(all, 0x0, 0x100000, 0x2b0000u, Path::GpuWriteNote, History::Reach), "store summary: the reach entries were not coalesced into their own table");
    const auto* coalesced = FindSummary(all, 0x10800, 0x10900, 0x1c0000u, Path::GpuWriteNote, 0, 4);
    failures.Check(coalesced != nullptr && coalesced->count == 3 && coalesced->first.batch == 5 && coalesced->last.batch == 7, "store summary: three stores of one range, path, program and element were not coalesced with their first and last batches");
    if (coalesced != nullptr) {
        failures.Check(coalesced->first.queue == 2 && coalesced->first.submission == 70 && coalesced->last.queue == 3 && coalesced->last.submission == 71 && coalesced->first.ns != 0 && coalesced->first.ns <= coalesced->last.ns && coalesced->first.submitted == History::UnknownSerial && coalesced->last.completed == History::UnknownSerial, "store summary: the first and last stores do not keep their own queue, submission, time and serials");
        const auto self = History::SummaryLine(*coalesced, 0x1c0000u, 10, coalesced->last.ns);
        failures.Check(self.starts_with("tripping program 0x1c0000: GPU write note on the GPU 0x10800+0x100 element 3: 3 stores, first ") && self.find(" ms batch 5 (trip-5) queue 0x2 submission 70, no recorder; last +0.000 ms batch 7 (trip-3) queue 0x3 submission 71, no recorder") != std::string::npos, "store summary: the coalesced record prints as " + self);
        const auto other = History::SummaryLine(*coalesced, 0x2a0000u, 10, coalesced->last.ns);
        failures.Check(other.starts_with("other writer 0x1c0000: GPU write note on the GPU 0x10800+0x100 element 3: 3 stores, first "), "store summary: a record of another program prints as " + other);
    }
    failures.Check(FindSummary(all, 0x10800, 0x10900, 0x1d0000u, Path::GpuWriteNote, 0, 4) != nullptr, "store summary: another writer program shares a record");
    failures.Check(FindSummary(all, 0x10800, 0x10900, 0x1c0000u, Path::GpuWriteNote, 0, 5) != nullptr, "store summary: another element shares a record");
    failures.Check(FindSummary(all, 0x10800, 0x10900, 0x1c0000u, Path::StagedCopyBackChanged, History::Changed, 0) != nullptr, "store summary: another path shares a record");
    failures.Check(FindSummary(all, 0x10800, 0x10900, 0x1c0000u, Path::GpuWriteNote, History::Cpu, 4) != nullptr, "store summary: a CPU store shares a GPU store's record");
    failures.Check(FindSummary(all, 0x10800, 0x10a00, 0x1c0000u, Path::GpuWriteNote, 0, 4) != nullptr && FindSummary(all, 0x10700, 0x10900, 0x1c0000u, Path::GpuWriteNote, 0, 4) != nullptr, "store summary: another range shares a record");
    const auto* label = FindSummary(all, 0x10ffc, 0x11000, 0, Path::LabelStore, 0, 0);
    failures.Check(label != nullptr && label->count == 2 && label->first.batch == 8 && label->last.batch == 11, "store summary: the reported label stores were not coalesced");
    failures.Check(std::ranges::none_of(all, [](const History::Summary& summary) { return summary.begin >= 0x90000; }), "store summary: a store outside the ranges has a record");
}

void Eviction(Failures& failures) {
    History::SummaryTable one(1);
    failures.Check(one.Capacity() == History::SummaryWays && one.Kept() == 0 && one.Evicted() == 0 && one.NewestEvicted() == 0, "store summary: a table of one set does not hold 8 records");
    for (std::uint64_t index = 0; index < 8; ++index) one.Add(StoreAt(100 + static_cast<std::int64_t>(index), 0x1000 * index, 0x1000 * index + 0x10, 0x1, index + 1));
    one.Add(StoreAt(200, 0x0, 0x10, 0x1, 50));
    one.Add(StoreAt(300, 0x9000, 0x9010, 0x1, 60));
    auto all = All(one);
    const auto* refreshed = FindSummary(all, 0x0, 0x10, 0x1);
    failures.Check(one.Kept() == 8 && one.Evicted() == 1 && one.EvictedStores() == 1 && one.NewestEvicted() == 101, "store summary: a ninth record did not evict exactly the least recently updated one (" + std::to_string(one.Evicted()) + " evicted, the newest at " + std::to_string(one.NewestEvicted()) + ")");
    failures.Check(refreshed != nullptr && refreshed->count == 2 && refreshed->first.batch == 1 && refreshed->last.batch == 50 && !FindSummary(all, 0x1000, 0x1010, 0x1) && FindSummary(all, 0x9000, 0x9010, 0x1) != nullptr, "store summary: the evicted record is not the least recently updated one");
    for (std::uint64_t index = 0; index < 100; ++index) {
        one.Add(StoreAt(1000 + 2 * static_cast<std::int64_t>(index), 0x9000, 0x9010, 0x1, 100 + index));
        one.Add(StoreAt(1001 + 2 * static_cast<std::int64_t>(index), 0x100000 + index * 0x10, 0x100010 + index * 0x10, 0x2, 100 + index));
    }
    all = All(one);
    const auto* hot = FindSummary(all, 0x9000, 0x9010, 0x1);
    failures.Check(one.Kept() == 8 && all.size() == 8 && one.Evicted() == 101 && Stores(all) + one.EvictedStores() == 210 && one.NewestEvicted() == 1001 + 2 * 92, "store summary: the bounded table miscounts its records or evictions (" + std::to_string(all.size()) + " kept, " + std::to_string(one.Evicted()) + " evicted, " + std::to_string(Stores(all) + one.EvictedStores()) + " stores)");
    failures.Check(hot != nullptr && hot->count == 101 && hot->last.batch == 199, "store summary: a record updated before every insertion was evicted");
    for (std::uint64_t index = 93; index < 100; ++index) failures.Check(FindSummary(all, 0x100000 + index * 0x10, 0x100010 + index * 0x10, 0x2) != nullptr, "store summary: the newest record " + std::to_string(index) + " was evicted");
    History::SummaryTable four(4);
    for (std::uint64_t index = 0; index < 1000; ++index) four.Add(StoreAt(static_cast<std::int64_t>(index) + 1, index * 0x10, index * 0x10 + 4, 0x3, index));
    failures.Check(four.Capacity() == 32 && four.Kept() == 32 && four.Kept() + four.Evicted() == 1000 && Stores(All(four)) + four.EvictedStores() == 1000, "store summary: a table of 4 sets does not keep 32 records and count the rest as evicted");
    History::SummaryTable shared(4096);
    constexpr unsigned Threads = 4;
    constexpr std::uint64_t PerThread = 100000;
    std::vector<std::thread> threads;
    for (unsigned thread = 0; thread < Threads; ++thread) {
        threads.emplace_back([&shared, thread] {
            for (std::uint64_t index = 0; index < PerThread; ++index) shared.Add(StoreAt(static_cast<std::int64_t>(index) + 1, (index % 1000) * 0x10, (index % 1000) * 0x10 + 4, 0x4, thread + 1));
        });
    }
    for (auto& thread : threads) thread.join();
    const auto counted = All(shared);
    failures.Check(shared.Kept() == 1000 && counted.size() == 1000 && Stores(counted) == Threads * PerThread && shared.Evicted() == 0, "store summary: 4 threads adding 400000 stores of 1000 ranges made " + std::to_string(counted.size()) + " records of " + std::to_string(Stores(counted)) + " stores");
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> element{{{0x0, 0x10}}};
    History::SummaryTable none(1);
    const auto text = History::SummaryText(one, none, element, 0x1, 300, SummaryNow);
    failures.Check(text.find("coalesced into 8 records (at most 8 in 1 set of 8, 101 records of 102 stores evicted, the newest of them last stored ") != std::string::npos, "store summary: the trip head does not name the evictions: " + text.substr(0, 400));
}

void Printing(Failures& failures) {
    constexpr std::uint64_t Tripping = 0x2a0000u;
    constexpr std::uint64_t TripBatch = 100;
    const auto at = [](std::int64_t ms) { return SummaryNow - ms * Millisecond; };
    History::SummaryTable table(64);
    History::SummaryTable reach(8);
    table.Add(StoreAt(at(20), 0x10400, 0x10500, Tripping, 98, Path::GpuWriteNote, 0, 1));
    table.Add(StoreAt(at(90), 0x10600, 0x10700, 0x1b0000u, 50, Path::BufferFill));
    table.Add(StoreAt(at(70), 0x10600, 0x10700, 0x1b0000u, 70, Path::BufferFill));
    table.Add(StoreAt(at(5), 0x10600, 0x10700, 0x1b0000u, 90, Path::BufferFill));
    table.Add(StoreAt(at(60), 0x10000, 0x11000, 0x1c0000u, 60, Path::CpuWriteBackCopy, History::Cpu | History::Changed));
    table.Add(StoreAt(at(40), 0x107f0, 0x10900, 0x1d0000u, 80, Path::DmaCopy));
    table.Add(StoreAt(at(35), 0x10800, 0x10900, 0x1e0000u, 85, Path::CopyHle));
    table.Add(StoreAt(at(36), 0x10300, 0x10400, 0x1f0000u, 86, Path::CopyHle));
    table.Add(StoreAt(at(10), 0x10400, 0x10800, Tripping, 99, Path::GpuWriteNote, 0, 2));
    table.Add(StoreAt(at(50), 0x20000, 0x20040, 0x1b0000u, 75, Path::DmaCopy));
    reach.Add(StoreAt(at(16), 0x0, 0x100000, 0x3d0000u, 94, Path::GpuWriteNote, History::Reach));
    reach.Add(StoreAt(at(15), 0x0, 0x100000, 0x3d0000u, 95, Path::GpuWriteNote, History::Reach));
    reach.Add(StoreAt(at(14), 0x200000, 0x300000, 0x3e0000u, 96, Path::GpuWriteNote, History::Reach));
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 4> elements{{{0x10400, 0x10800}, {0x10400, 0x10800}, {0x20000, 0x20100}, {0x30000, 0x30010}}};
    const auto text = History::SummaryText(table, reach, elements, Tripping, TripBatch, SummaryNow);
    std::printf("%s", text.c_str());
    const auto expect = [&](const std::string& wanted, const std::string& what) { failures.Check(text.find(wanted) != std::string::npos, "store summary: " + what + " is missing: " + wanted); };
    failures.Check(text.starts_with("[store summary] loop guard trip of program 0x2a0000 batch 100: 10 stores AnyPS5 made over 0x10000+0x1000,0x20000+0x100 coalesced into 8 records (at most 512 in 64 sets of 8, none evicted) and 3 address-store reach entries into 2 records (at most 64 in 8 sets of 8, none evicted); per element, every record whose range intersects it\n"), "store summary: the trip head is wrong");
    const auto zero = Section(text, "[store summary] element 0 ", "[store summary] element 1 ");
    failures.Check(zero.starts_with("[store summary] element 0 0x10400+0x400: 5 records of 7 stores intersect it, 3 inside it and 2 extending outside it, by 4 writers, 3 of them other than the tripping program 0x2a0000 (the newest 3 by last store, oldest first)\n"), "store summary: the element head is wrong: " + zero.substr(0, 300));
    const auto writers = Lines(zero, "[store summary]   other writer ");
    failures.Check(writers.size() == 3 && writers[0].starts_with("[store summary]   other writer 0x1c0000: ") && writers[1].starts_with("[store summary]   other writer 0x1d0000: ") && writers[2] == "[store summary]   other writer 0x1b0000: 1 record, 3 stores, first -90.000 ms batch 50 (trip-50), last -5.000 ms batch 90 (trip-10)", "store summary: the other writers are not listed oldest first with their first and last batches relative to the trip");
    failures.Check(zero.find("[store summary]   tripping program 0x2a0000: 2 records, 2 stores, first -20.000 ms batch 98 (trip-2), last -10.000 ms batch 99 (trip-1)\n") != std::string::npos, "store summary: the tripping program's own writes are not summed apart");
    const auto inside = Section(zero, "[store summary]   inside the element: ", "[store summary]   extending outside the element: ");
    const auto outside = Section(zero, "[store summary]   extending outside the element: ", "");
    const auto insideLines = Lines(inside, "[store summary]     ");
    failures.Check(inside.starts_with("[store summary]   inside the element: 3 records of 5 stores, the newest 3 by last store, oldest first\n") && insideLines.size() == 3, "store summary: the records inside the element are miscounted");
    failures.Check(insideLines.size() == 3 && insideLines[0].starts_with("[store summary]     tripping program 0x2a0000: GPU write note on the GPU 0x10400+0x100 element 0: 1 store, first -20.000 ms") && insideLines[1].starts_with("[store summary]     tripping program 0x2a0000: GPU write note on the GPU 0x10400+0x400 element 1: 1 store, first -10.000 ms") && insideLines[2] == "[store summary]     other writer 0x1b0000: buffer fill on the GPU 0x10600+0x100: 3 stores, first -90.000 ms batch 50 (trip-50) queue 0x32 submission 1050, batches through 49 submitted and 48 completed; last -5.000 ms batch 90 (trip-10) queue 0x5a submission 1090, batches through 89 submitted and 88 completed", "store summary: the records inside the element are not printed oldest first by last store");
    const auto outsideLines = Lines(outside, "[store summary]     ");
    failures.Check(outside.starts_with("[store summary]   extending outside the element: 2 records of 2 stores, the newest 2 by last store, oldest first\n") && outsideLines.size() == 2, "store summary: the records extending outside the element are miscounted");
    failures.Check(outsideLines.size() == 2 && outsideLines[0].starts_with("[store summary]     other writer 0x1c0000: CPU write-back, CPU copy by the CPU, changed bytes 0x10000+0x1000: 1 store, first -60.000 ms batch 60 (trip-40) ") && outsideLines[0].ends_with(", extends 0x400 before and 0x800 after the element") && outsideLines[1].starts_with("[store summary]     other writer 0x1d0000: DMA_DATA copy on the GPU 0x107f0+0x110: 1 store, first -40.000 ms") && outsideLines[1].ends_with(", extends 0x0 before and 0x100 after the element"), "store summary: a larger or neighbouring range is not listed as extending outside the element");
    failures.Check(text.find("0x1e0000") == std::string::npos && text.find("0x1f0000") == std::string::npos, "store summary: a range that only touches the element's ends is listed");
    expect("[store summary] element 1 0x10400+0x400: the range of element 0, as above\n", "the repeated element");
    const auto two = Section(text, "[store summary] element 2 ", "[store summary] element 3 ");
    failures.Check(two.starts_with("[store summary] element 2 0x20000+0x100: 1 record of 1 store intersect it, 1 inside it and 0 extending outside it, by 1 writer, 1 of them other than the tripping program 0x2a0000 (the newest 1 by last store, oldest first)\n") && Lines(two, "[store summary]     ").size() == 1 && two.find("0x10600") == std::string::npos, "store summary: the second element lists records of the first: " + two);
    expect("[store summary] element 3 0x30000+0x10: outside the APS5_STORE_HISTORY ranges\n", "the element outside the ranges");
    const auto reached = Section(text, "[store summary]   address-store reach records intersecting the elements: ", "");
    failures.Check(reached.starts_with("[store summary]   address-store reach records intersecting the elements: 1 record of 2 stores, the newest 1 by last store, oldest first\n[store summary]     other writer 0x3d0000: GPU write note on the GPU, reach 0x0+0x100000: 2 stores, first -16.000 ms batch 94 (trip-6) ") && reached.find("0x3e0000") == std::string::npos, "store summary: the reach records are not listed apart: " + reached);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> many(40, {0x30000, 0x30010});
    const auto capped = History::SummaryText(table, reach, many, Tripping, TripBatch, SummaryNow);
    failures.Check(Count(capped, ": outside the APS5_STORE_HISTORY ranges") == History::TripElements && capped.find("[store summary] 8 more elements not shown\n") != std::string::npos, "store summary: the elements of one trip are not bounded");
}

void Ordering(Failures& failures) {
    constexpr std::uint64_t Records = 2100;
    History::SummaryTable table(32768);
    History::SummaryTable reach(1);
    for (std::uint64_t index = 0; index < Records; ++index) {
        const auto age = static_cast<std::int64_t>((index * 7919u) % Records);
        const auto begin = 0x10000 + (index % 0x800);
        table.Add(StoreAt(SummaryNow - (age + 1) * Millisecond, begin, begin + 1 + index / 0x800, 0x1b0000u, static_cast<std::uint64_t>(age) + 1, Path::BufferFill));
    }
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> element{{{0x10000, 0x11000}}};
    const auto text = History::SummaryText(table, reach, element, 0x2a0000u, 5000, SummaryNow);
    const auto lines = Lines(text, "[store summary]     ");
    failures.Check(text.find("[store summary]   inside the element: 2100 records of 2100 stores, the newest 2048 by last store, oldest first; not printed: 52 records of 52 stores, the newest of them last stored -2049.000 ms batch 2049 (trip-2951)\n") != std::string::npos, "store summary: the bound on one element's records and the count of the rest are wrong: " + Lines(text, "[store summary]   inside").front());
    failures.Check(lines.size() == History::TripSummaryRecords, "store summary: " + std::to_string(lines.size()) + " records printed for one element, expected the bound of 2048");
    bool ascending = !lines.empty() && LastMs(lines.front()) == -2048.0 && LastMs(lines.back()) == -1.0;
    for (std::size_t index = 1; ascending && index < lines.size(); ++index) ascending = LastMs(lines[index - 1]) < LastMs(lines[index]);
    failures.Check(ascending, "store summary: the printed records are not the newest by last store, oldest first");
    const auto busyText = [&reach](const std::vector<std::uint64_t>& counts, std::uint64_t outside) {
        History::SummaryTable busy(32768);
        std::vector<std::pair<std::uint64_t, std::uint64_t>> elements;
        for (std::uint64_t element = 0; element < counts.size(); ++element) {
            const auto base = 0x10000 + element * (outside != 0 ? 0x400 : 0x200);
            elements.emplace_back(base, base + 0x200);
            for (std::uint64_t index = 0; index < counts[element]; ++index) busy.Add(StoreAt(SummaryNow - static_cast<std::int64_t>(index + 1) * Millisecond, base + (index % 0x100), base + 1 + (index % 0x100) + index / 0x100, 0x1b0000u, index + 1, Path::BufferFill));
            for (std::uint64_t index = 0; index < outside; ++index) busy.Add(StoreAt(SummaryNow - static_cast<std::int64_t>(index + 1) * Millisecond, base + 0x100 + (index % 0x100), base + 0x201 + index / 0x100, 0x1b0000u, index + 1, Path::BufferFill));
        }
        return History::SummaryText(busy, reach, elements, 0x2a0000u, 5000, SummaryNow);
    };
    const auto printedBy = [](const std::string& text, std::size_t elements) {
        std::vector<std::size_t> printed;
        for (std::size_t element = 0; element < elements; ++element) {
            const auto from = "[store summary] element " + std::to_string(element) + " ";
            const auto to = element + 1 < elements ? "[store summary] element " + std::to_string(element + 1) + " " : std::string("[store summary]   address-store reach records");
            printed.push_back(Lines(Section(text, from, to), "[store summary]     ").size());
        }
        return printed;
    };
    const auto even = busyText({Records, Records, Records, Records, Records}, 0);
    const auto evenPrinted = printedBy(even, 5);
    failures.Check(Lines(even, "[store summary]     ").size() == History::TripSummaryLines, "store summary: one trip printed " + std::to_string(Lines(even, "[store summary]     ").size()) + " record lines, expected the bound of 8192");
    failures.Check(evenPrinted == std::vector<std::size_t>{1638, 1638, 1638, 1639, 1639}, "store summary: five elements of 2100 records did not share the trip's 8192 record lines evenly: " + std::to_string(evenPrinted[0]) + ", " + std::to_string(evenPrinted[1]) + ", " + std::to_string(evenPrinted[2]) + ", " + std::to_string(evenPrinted[3]) + ", " + std::to_string(evenPrinted[4]));
    failures.Check(Count(even, "this element's share of the trip's 8192 record lines is 1638\n") == 3 && even.find("[store summary]   inside the element: 2100 records of 2100 stores, the newest 1639 by last store, oldest first; not printed: 461 records of 461 stores, the newest of them last stored -1640.000 ms batch 1640 (trip-3360), this element's share of the trip's 8192 record lines is 1639\n") != std::string::npos, "store summary: the record lines past an element's share are not counted");
    const auto uneven = busyText({Records, Records, 100, Records, Records}, 0);
    const auto unevenPrinted = printedBy(uneven, 5);
    failures.Check(unevenPrinted == std::vector<std::size_t>{2023, 2023, 100, 2023, 2023} && Lines(uneven, "[store summary]     ").size() == History::TripSummaryLines, "store summary: the lines a small element leaves are not shared by the others: " + std::to_string(unevenPrinted[0]) + ", " + std::to_string(unevenPrinted[1]) + ", " + std::to_string(unevenPrinted[2]) + ", " + std::to_string(unevenPrinted[3]) + ", " + std::to_string(unevenPrinted[4]));
    failures.Check(uneven.find("[store summary]   inside the element: 100 records of 100 stores, the newest 100 by last store, oldest first\n") != std::string::npos && Count(uneven, "the newest 2023 by last store, oldest first; not printed: 77 records of 77 stores, the newest of them last stored -2024.000 ms batch 2024 (trip-2976), this element's share of the trip's 8192 record lines is 2023\n") == 4, "store summary: the shares of an uneven trip are not printed");
    const auto mixed = busyText({Records, Records, Records}, Records);
    const auto mixedPrinted = printedBy(mixed, 3);
    failures.Check(mixedPrinted == std::vector<std::size_t>{2730, 2731, 2731} && Lines(mixed, "[store summary]     ").size() == History::TripSummaryLines, "store summary: the records inside and extending outside an element do not share its lines: " + std::to_string(mixedPrinted[0]) + ", " + std::to_string(mixedPrinted[1]) + ", " + std::to_string(mixedPrinted[2]));
    failures.Check(Count(mixed, "[store summary]   extending outside the element: 2100 records of 2100 stores, the newest 682 by last store, oldest first; not printed: 1418 records of 1418 stores, the newest of them last stored -683.000 ms batch 683 (trip-4317), this element's share of the trip's 8192 record lines is 2730\n") == 1 && Count(mixed, "this element's share of the trip's 8192 record lines is 2731\n") == 2, "store summary: the records extending outside an element past its share are not counted");
}

void OutOfOrder(Failures& failures) {
    History::SummaryTable table(1);
    table.Add(StoreAt(200, 0x10000, 0x10010, 0x1, 2));
    table.Add(StoreAt(100, 0x10000, 0x10010, 0x1, 1));
    table.Add(StoreAt(150, 0x10000, 0x10010, 0x1, 3));
    auto all = All(table);
    failures.Check(all.size() == 1 && all[0].count == 3 && all[0].first.ns == 100 && all[0].first.batch == 1 && all[0].first.queue == 1 && all[0].first.submission == 1001 && all[0].first.submitted == 0 && all[0].last.ns == 200 && all[0].last.batch == 2 && all[0].last.queue == 2 && all[0].last.submission == 1002, "store summary: stores that took the set's lock out of time order did not keep the earliest as first and the latest as last");
    table.Add(StoreAt(200, 0x10000, 0x10010, 0x1, 4));
    table.Add(StoreAt(300, 0x10000, 0x10010, 0x1, 5));
    table.Add(StoreAt(250, 0x10000, 0x10010, 0x1, 6));
    all = All(table);
    failures.Check(all.size() == 1 && all[0].count == 6 && all[0].first.batch == 1 && all[0].first.queue == 1 && all[0].last.ns == 300 && all[0].last.batch == 5 && all[0].last.queue == 5, "store summary: a later store did not replace the last one, or an older one did");
}

void Chunks(Failures& failures) {
    constexpr std::uint64_t Keys = 80000;
    History::SummaryTable table(16384);
    std::int64_t ns = 0;
    std::uint64_t total = 0;
    for (std::uint64_t key = 0; key < Keys; ++key) {
        for (std::uint64_t store = 0; store <= key % 5; ++store) {
            table.Add(StoreAt(++ns, key * 0x100, key * 0x100 + 0x10 + key % 16, 0x5 + key % 3, key + 1, Path::BufferFill));
            ++total;
        }
    }
    std::vector<bool> seen(Keys, false);
    std::uint64_t visited = 0;
    std::uint64_t stores = 0;
    std::uint64_t wrong = 0;
    table.Visit([&](const History::Summary& summary) {
        ++visited;
        stores += summary.count;
        const auto key = summary.begin / 0x100;
        if (key >= Keys || summary.begin != key * 0x100 || seen[key]) {
            ++wrong;
            return;
        }
        seen[key] = true;
        if (summary.end != key * 0x100 + 0x10 + key % 16 || summary.program != 0x5 + key % 3 || summary.path != Path::BufferFill || summary.count != key % 5 + 1 || summary.first.batch != key + 1 || summary.last.batch != key + 1 || summary.last.ns - summary.first.ns != static_cast<std::int64_t>(key % 5)) ++wrong;
    });
    failures.Check(table.Capacity() == 131072 && table.Kept() > 65536 && visited == table.Kept() && table.Kept() + table.Evicted() == Keys && stores + table.EvictedStores() == total && wrong == 0, "store summary: a table past its first chunk of 65536 records kept " + std::to_string(table.Kept()) + " records, visited " + std::to_string(visited) + " of " + std::to_string(stores) + " stores with " + std::to_string(wrong) + " wrong, " + std::to_string(table.Evicted()) + " evicted of " + std::to_string(table.EvictedStores()) + " stores, of " + std::to_string(total));
}

int Summarize() {
    Require(History::Enabled() && History::SummaryEnabled(), "store summary: the test needs APS5_STORE_HISTORY and APS5_STORE_HISTORY_SUMMARY");
    Failures failures;
    Coalescing(failures);
    Eviction(failures);
    Printing(failures);
    Ordering(failures);
    OutOfOrder(failures);
    Chunks(failures);
    failures.Finish("store summary");
    std::puts("store summary tests passed");
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "";
        if (mode == "--table") return Table();
        if (mode == "--summary") return Summarize();
        if (mode == "--parse") return Parse();
        if (mode == "--bench") return Bench();
        if (mode == "--waits") return Waits();
        if (mode == "--unset" || mode.empty()) return Unset();
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (mode == "--trip") return Trip(*device);
        if (mode == "--storage") return Storage(*device);
        return Paths(*device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
