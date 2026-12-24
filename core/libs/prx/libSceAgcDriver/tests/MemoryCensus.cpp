#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/VideoOutput.hpp"
#include "prx/libSceAgcDriver/tools/MemoryCensus.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

namespace {

using AgcDriver::FrameCall;
using AgcDriver::FrameCallKind;
using AgcDriver::FrameRangeAccess;
using AgcDriver::FrameRangeKind;

constexpr std::uint64_t Data = 0x100000;
constexpr std::uint64_t Commands = 0x200000;
constexpr std::uint64_t Late = 0x300000;
constexpr std::uint32_t Token = 0x1234;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::fprintf(stderr, "FAILED: %s\n", message.c_str());
        std::exit(1);
    }
}

std::vector<std::byte> bytesOf(const std::vector<std::uint32_t>& words) {
    std::vector<std::byte> bytes(words.size() * sizeof(std::uint32_t));
    std::memcpy(bytes.data(), words.data(), bytes.size());
    return bytes;
}

FrameCall call(FrameCallKind kind, std::uint64_t ordinal, std::vector<std::uint64_t> values = {}) {
    FrameCall result;
    result.kind = kind;
    result.ordinal = ordinal;
    result.values = std::move(values);
    return result;
}

FrameCall submit(std::uint64_t ordinal, std::uint32_t queue, std::uint64_t address, std::uint64_t dwords) {
    auto result = call(FrameCallKind::Submit, ordinal);
    result.queue = queue;
    result.address = address;
    result.size = dwords;
    return result;
}

void writeCapture(const std::filesystem::path& path) {
    constexpr auto Cpu = FrameRangeAccess::Readable | FrameRangeAccess::Writable;
    AgcDriver::FrameCaptureWriter writer(path);
    writer.WriteRange(Data, 0x20000, FrameRangeKind::Watched, 4, Cpu | FrameRangeAccess::Gpu);
    writer.WriteSnapshot(Data, std::vector<std::byte>(0x10000, std::byte{0x31}));
    writer.WriteRange(Commands, 0x10000, FrameRangeKind::Watched, 4, Cpu | FrameRangeAccess::Gpu);
    const std::vector<std::uint32_t> flipping{0xc0001000u, 0u, 0xc0064900u, 0u, 2u << 24u, 0u, 0u, 0u, 0u, Token};
    const std::vector<std::uint32_t> releasing{0xc0064900u, 0u, 2u << 24u, 0u, 0u, 0u, 0u, Token + 1};
    auto commands = bytesOf(flipping);
    commands.resize(0x100, std::byte{0});
    const auto tail = bytesOf(releasing);
    commands.insert(commands.end(), tail.begin(), tail.end());
    writer.WriteSnapshot(Commands, commands);

    writer.WriteCall(call(FrameCallKind::FrameStart, 1, {5}));
    writer.WriteCall(call(FrameCallKind::ReserveEopFlip, 2, {1, 0, 1, 0, Token}));

    writer.WriteCall(call(FrameCallKind::Memory, 3, {1, 2, Data, Commands}));
    std::vector<std::byte> changed(0x2000, std::byte{0x31});
    changed[0] = std::byte{0x32};
    changed[63] = std::byte{0x32};
    changed[64] = std::byte{0x32};
    writer.WriteDelta(1, 0, Data + 0x1000, changed);
    writer.WriteCall(submit(4, 0, Commands + 0x100, releasing.size()));
    writer.WriteCall(submit(5, 0, Commands, flipping.size()));

    writer.WriteCall(call(FrameCallKind::Memory, 6, {2, 0}));
    writer.WriteRange(Late, 0x1000, FrameRangeKind::Watched, 4, Cpu | FrameRangeAccess::Gpu | FrameRangeAccess::GpuWritable);
    std::vector<std::byte> fresh(0x1000, std::byte{0});
    fresh[128] = std::byte{1};
    writer.WriteDelta(2, 0, Late, fresh);
    writer.WriteDelta(2, 0, Data + 0x1ff0, std::vector<std::byte>(0x20, std::byte{0x40}));
    writer.WriteDelta(2, 0, Data + 0x10000, std::vector<std::byte>(0x1000, std::byte{0x07}));
    writer.WriteCall(submit(7, 3, Commands, flipping.size()));
    auto flip = call(FrameCallKind::Flip, 8, {1, 0, 1, 0});
    flip.cpuFlip = true;
    writer.WriteCall(flip);

    writer.WriteCall(call(FrameCallKind::Memory, 9, {3, 0}));
    fresh[128] = std::byte{2};
    writer.WriteDelta(3, 0, Late, fresh);
    writer.WriteCall(call(FrameCallKind::End, 10));
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\"}\n");
}

void testCensus(const std::filesystem::path& root) {
    const auto path = root / "capture";
    writeCapture(path);
    const AgcDriver::FrameCaptureReader reader(path);
    const auto census = AgcDriverTools::TakeMemoryCensus(reader);

    check(census.frames == 2, "expected two frames, got " + std::to_string(census.frames));
    check(census.ranges.size() == 3, "a captured range is missing from the census");
    check(census.ranges[0].storedBytes == 0x10000 && census.ranges[1].storedBytes == 0x100 + 32, "the snapshot bytes of a range are wrong");
    check(!census.ranges[0].late && !census.ranges[1].late && census.ranges[2].late, "only the range written after the first delta is late");
    check(census.ranges[2].access == (FrameRangeAccess::Readable | FrameRangeAccess::Writable | FrameRangeAccess::Gpu | FrameRangeAccess::GpuWritable), "a range lost its access flags");

    check(census.submits.size() == 4, "expected four submits and flips");
    check(!census.submits[0].flip && census.submits[1].flip && !census.submits[2].flip && census.submits[3].flip, "a flip was attributed to the wrong submit");
    check(census.submits[1].frame == 0 && census.submits[2].frame == 1, "a frame does not end after the submit that flips");

    check(census.writes.size() == 3, "expected three groups of CPU writes");
    const auto& first = census.writes[0];
    check(first.frame == 0 && first.waits == 2 && first.pages.size() == 2, "the first group of writes is wrong");
    const auto& touched = first.pages.at(Data + 0x1000);
    check(touched.bytes == 0x1000 && touched.changedBytes == 3 && touched.changedLines == 2 && !touched.fresh, "changed bytes and lines are miscounted");
    const auto& same = first.pages.at(Data + 0x2000);
    check(same.bytes == 0x1000 && same.changedBytes == 0 && same.changedLines == 0, "a page written with its old content counts as changed");

    const auto& second = census.writes[1];
    check(second.frame == 1 && second.pages.size() == 4, "the second group of writes is wrong");
    check(second.pages.at(Data + 0x1000).changedBytes == 0x10 && second.pages.at(Data + 0x2000).changedBytes == 0x10, "a write across a page boundary was not split");
    check(second.pages.at(Data + 0x10000).changedBytes == 0x1000 && !second.pages.at(Data + 0x10000).fresh, "a zero page of an existing range is not new memory");
    check(second.pages.at(Late).fresh && second.pages.at(Late).changedBytes == 1, "the first content of a late range must be marked as new memory");

    const auto& third = census.writes[2];
    check(third.frame == 2 && !third.pages.at(Late).fresh && third.pages.at(Late).changedBytes == 1, "a later write to a late range is an ordinary write");
}

constexpr std::uint64_t Chained = 0x210000;
constexpr std::uint64_t Called = 0x220000;
constexpr std::uint64_t Tail = 0x230000;

std::vector<std::uint32_t> jump(std::uint64_t target, std::size_t words, bool chain) {
    return {0xc0023f00u, static_cast<std::uint32_t>(target), static_cast<std::uint32_t>(target >> 32u), static_cast<std::uint32_t>(words) | (chain ? 1u << 20u : 0u)};
}

std::vector<std::uint32_t> joined(const std::vector<std::vector<std::uint32_t>>& packets) {
    std::vector<std::uint32_t> words;
    for (const auto& packet : packets) words.insert(words.end(), packet.begin(), packet.end());
    return words;
}

void testChainedFlips(const std::filesystem::path& root) {
    constexpr auto Access = FrameRangeAccess::Readable | FrameRangeAccess::Writable | FrameRangeAccess::Gpu;
    const std::vector<std::uint32_t> nothing{0xc0001000u, 0u};
    const std::vector<std::uint32_t> filler{0x80000000u};
    const std::vector<std::uint32_t> flip{AgcDriver::FlipPacketHeader, 1u, 0u, 1u, 0u, 0u};
    const auto rewind = [](bool released) { return std::vector<std::uint32_t>{0xc0005900u, released ? AgcDriver::Pm4::RewindValid : 0u}; };
    const auto called = joined({nothing, filler, nothing});
    const auto tail = joined({nothing, flip});
    const auto parked = [&](bool released) { return joined({nothing, jump(Called, called.size(), false), rewind(released), jump(released ? Tail : 0, released ? tail.size() : 0, true)}); };
    const auto first = joined({nothing, jump(Chained, parked(false).size(), true)});
    const auto second = joined({jump(Tail, tail.size(), false), flip});

    const auto path = root / "chained";
    AgcDriver::FrameCaptureWriter writer(path);
    writer.WriteRange(Commands, 0x40000, FrameRangeKind::Watched, 4, Access);
    auto commands = bytesOf(first);
    commands.resize(0x100, std::byte{0});
    const auto following = bytesOf(second);
    commands.insert(commands.end(), following.begin(), following.end());
    writer.WriteSnapshot(Commands, commands);
    writer.WriteSnapshot(Chained, bytesOf(parked(false)));
    writer.WriteSnapshot(Called, bytesOf(called));
    writer.WriteCall(call(FrameCallKind::FrameStart, 1, {5}));
    writer.WriteCall(submit(2, 0, Commands, first.size()));
    writer.WriteCall(submit(3, 0, Commands + 0x100, second.size()));
    writer.WriteCall(call(FrameCallKind::Memory, 4, {1, 0}));
    writer.WriteDelta(1, 0, Data, std::vector<std::byte>(16, std::byte{1}));
    writer.WriteCall(call(FrameCallKind::Memory, 5, {2, 0}));
    writer.WriteDelta(2, 0, Tail, bytesOf(tail));
    writer.WriteDelta(2, 0, Chained, bytesOf(parked(true)));
    writer.WriteCall(call(FrameCallKind::Memory, 6, {3, 0}));
    writer.WriteDelta(3, 0, Data, std::vector<std::byte>(16, std::byte{2}));
    writer.WriteDelta(3, 0, Chained, bytesOf(parked(false)));
    writer.WriteCall(submit(7, 0, Commands, first.size()));
    writer.WriteCall(call(FrameCallKind::End, 8));
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\"}\n");

    const auto census = AgcDriverTools::TakeMemoryCensus(AgcDriver::FrameCaptureReader(path));
    check(census.frames == 3, "expected three flips behind chained and called buffers, got " + std::to_string(census.frames));
    check(census.submits.size() == 3 && census.submits[0].flip && census.submits[1].flip && !census.submits[2].flip, "a flip behind a chain was attributed to the wrong submit");
    check(census.unfinishedSubmits == 1, "a submit that waits at a REWIND to the end of the capture is not counted as unfinished");
    check(census.writes.size() == 3 && census.writes[0].frame == 0 && census.writes[1].frame == 0 && census.writes[2].frame == 3, "a frame does not end with the writes that released its flip");
    check(census.submits[2].frame == 3, "the submit after the flips is not in the next frame");
}

}

int main() {
    const auto root = std::filesystem::temp_directory_path() / ("agc_memory_census_" + std::to_string(getpid()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    testCensus(root);
    testChainedFlips(root);
    std::filesystem::remove_all(root);
    std::printf("agc memory census: ok\n");
    return 0;
}
