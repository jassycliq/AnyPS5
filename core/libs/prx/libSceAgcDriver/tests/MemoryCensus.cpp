#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/VideoOutput.hpp"
#include "prx/libSceAgcDriver/tools/CaptureClocks.hpp"
#include "prx/libSceAgcDriver/tools/MemoryCensus.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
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
    check(touched.bytes == 0x1000 && touched.changedBytes == 3 && touched.changedLines == 2 && touched.lines == 3 && !touched.fresh, "changed bytes and lines are miscounted");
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

void testDepthPlanes(const std::filesystem::path& root) {
    constexpr auto Access = FrameRangeAccess::Readable | FrameRangeAccess::Writable | FrameRangeAccess::Gpu;
    const auto path = root / "depth";
    AgcDriver::FrameCaptureWriter writer(path);
    const std::vector<std::byte> plane(0x2000, std::byte{0x77});
    writer.WriteDelta(1, 0, Data, plane);
    writer.WriteRange(Data, 0x20000, FrameRangeKind::Watched, 4, Access);
    writer.WriteCall(call(FrameCallKind::FrameStart, 1, {5}));
    writer.WriteCall(call(FrameCallKind::Memory, 2, {1, 0}));
    writer.WriteCall(call(FrameCallKind::Memory, 3, {2, 0}));
    auto written = plane;
    written[0x1004] = std::byte{0x78};
    writer.WriteDelta(2, 0, Data, written);
    writer.WriteCall(call(FrameCallKind::End, 4));
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\",\"depth_plane_group\":1}\n");
    const auto census = AgcDriverTools::TakeMemoryCensus(AgcDriver::FrameCaptureReader(path));
    check(census.ranges.size() == 1 && !census.ranges[0].late, "a range recorded after the depth planes counts as late");
    check(census.writes.size() == 1 && census.writes[0].group == 2, "the depth planes that only the host held count as CPU writes");
    const auto& pages = census.writes[0].pages;
    check(pages.at(Data).changedBytes == 0 && pages.at(Data + 0x1000).changedBytes == 1, "a CPU write is not compared with the depth planes that the capture starts from");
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

constexpr std::uint64_t Constants = 0x400000;
constexpr std::uint64_t ConstantBytes = 0x4000;
constexpr std::uint64_t ClockFrames = 9;
constexpr double FrameSeconds[ClockFrames] = {4.7, 5.2, 4.8, 6.8, 6.1, 5.4, 4.5, 5.0, 5.9};

template <typename Value>
void put(std::vector<std::byte>& page, std::size_t offset, Value value) {
    std::memcpy(page.data() + offset, &value, sizeof(value));
}

void writeClockCapture(const std::filesystem::path& path, const std::string& header) {
    constexpr auto Access = FrameRangeAccess::Readable | FrameRangeAccess::Writable | FrameRangeAccess::Gpu;
    AgcDriver::FrameCaptureWriter writer(path);
    writer.WriteRange(Constants, ConstantBytes, FrameRangeKind::Watched, 4, Access);
    double begin = 100;
    std::vector<std::byte> page(ConstantBytes, std::byte{0});
    put(page, 0, static_cast<float>(begin + 460.25));
    put(page, 0x2200, 57.0f);
    writer.WriteSnapshot(Constants, page);
    auto start = call(FrameCallKind::FrameStart, 1, {5});
    start.timeNs = static_cast<std::uint64_t>(begin * 1e9);
    writer.WriteCall(start);
    std::uint64_t ordinal = 1;
    for (std::uint64_t frame = 0; frame < ClockFrames; ++frame) {
        const auto count = static_cast<double>(frame + 1);
        for (std::size_t copy = 0; copy < 20; ++copy) put(page, copy * 0x40, static_cast<float>(begin + 500.25));
        for (std::size_t copy = 0; copy < 10; ++copy) put(page, 0x1000 + copy * 0x40, static_cast<float>(40 + count / 30));
        put(page, 0x2000, static_cast<std::uint32_t>(3000 + frame));
        put(page, 0x2008, static_cast<std::uint64_t>((begin + 7) * 1e9));
        put(page, 0x2010 + (frame % 2) * 0x40, begin * 1000);
        put(page, 0x2100, static_cast<float>(1000 - count));
        put(page, 0x2140, static_cast<float>(1 + count * count * count));
        put(page, 0x2200, static_cast<float>(begin + (frame == 0 ? -40 : 3)));
        for (std::size_t copy = 0; copy < 30; ++copy) put(page, 0x3000 + ((frame * 7 + copy) % 60) * 0x40, static_cast<float>(begin + 0.125));
        writer.WriteCall(call(FrameCallKind::Memory, ++ordinal, {frame + 1, 0}));
        writer.WriteDelta(frame + 1, 0, Constants, page);
        begin += FrameSeconds[frame];
        auto flip = call(FrameCallKind::Flip, ++ordinal, {1, 0, 1, 0});
        flip.timeNs = static_cast<std::uint64_t>(begin * 1e9);
        flip.cpuFlip = true;
        writer.WriteCall(flip);
    }
    writer.WriteCall(call(FrameCallKind::End, ++ordinal));
    writer.Finish(header);
}

void testClocks(const std::filesystem::path& root) {
    using AgcDriverTools::ClockFormat;
    using AgcDriverTools::ClockPace;
    const auto path = root / "clocks";
    writeClockCapture(path, "{\"magic\":\"aps5-frame-capture 1\"}\n");
    const auto found = AgcDriverTools::FindCaptureClocks(AgcDriver::FrameCaptureReader(path));
    check(!found.guestTime && found.seconds.size() == ClockFrames + 1 && std::abs(found.seconds.back() - 48.4) < 1e-3, "the frame times of the capture are wrong");
    const auto at = [&](std::uint64_t address, ClockFormat format) -> const AgcDriverTools::CaptureClock& {
        const auto clock = std::ranges::find_if(found.clocks, [&](const auto& entry) { return entry.address == address && entry.format == format; });
        check(clock != found.clocks.end(), "no clock found at " + std::to_string(address - Constants));
        return *clock;
    };
    const auto& seconds = at(Constants, ClockFormat::Float32);
    check(seconds.pace == ClockPace::Timed && seconds.copies == 20 && seconds.lag == 0 && std::abs(seconds.rate - 1) < 1e-3, "a value that follows the frame times was not recognised");
    check(seconds.readings.size() == ClockFrames && std::abs(seconds.readings.front().value - 600.25) < 1e-3, "the readings of a clock are wrong");
    check(seconds.before && std::abs(*seconds.before - 560.25) < 1e-3 && seconds.skipped == 0, "the value a clock had in the snapshot is wrong");
    const auto& jumped = at(Constants + 0x2200, ClockFormat::Float32);
    check(jumped.pace == ClockPace::Timed && jumped.skipped == 1 && jumped.before == 57.0 && jumped.readings.size() == ClockFrames, "a clock that jumped after its first reading was not recognised");
    const auto& limited = at(Constants + 0x1000, ClockFormat::Float32);
    check(limited.pace == ClockPace::Steady && limited.copies == 10 && std::abs(limited.rate - 1.0 / 30) < 1e-4, "a value that grows by the same step every frame was not recognised");
    const auto& counter = at(Constants + 0x2000, ClockFormat::Unsigned32);
    check(counter.pace == ClockPace::Steady && counter.rate == 1, "a frame counter was not recognised");
    const auto& nanos = at(Constants + 0x2008, ClockFormat::Unsigned64);
    check(nanos.pace == ClockPace::Timed && std::abs(nanos.rate / 1e9 - 1) < 1e-3, "a nanosecond clock was not recognised");
    const auto& doubled = at(Constants + 0x2010, ClockFormat::Float64);
    check(doubled.pace == ClockPace::Timed && doubled.readings.size() == 5 && std::abs(doubled.rate - 1000) < 1, "a clock written to every second frame's copy was not recognised");
    check(at(Constants + 0x2140, ClockFormat::Float32).pace == ClockPace::Uneven, "a value that grows by itself was taken for a clock");
    check(std::ranges::none_of(found.clocks, [](const auto& clock) { return clock.address == Constants + 0x2100; }), "a falling value was taken for a clock");

    check(found.signatures.size() == ClockFrames + 1 && found.signatures[3].values.size() == 3, "a frame does not list the values that only it wrote in many places");
    const auto& [moving, movingCopies] = found.signatures[3].values.front();
    check(movingCopies == 30 && std::abs(moving - 114.825f) < 1e-3f, "the value written to other places every frame was not found");
    const auto& [fixed, fixedCopies] = found.signatures[3].values.back();
    check(fixedCopies == 10 && std::abs(fixed - (40 + 4.0f / 30)) < 1e-3f, "the values of a frame are not ordered by copies");

    const auto held = root / "held";
    writeClockCapture(held, "{\"magic\":\"aps5-frame-capture 1\",\"guest_clock_us\":[5000000,5100000,5200000,5300000,5400000,5500000,5600000,5700000,5800000,5900000]}\n");
    const auto guest = AgcDriverTools::FindCaptureClocks(AgcDriver::FrameCaptureReader(held));
    check(guest.guestTime && guest.seconds.size() == ClockFrames + 1 && std::abs(guest.seconds.back() - 0.9) < 1e-9, "the title's own clock in the capture was not used");
    check(guest.clocks.size() == found.clocks.size() && guest.clocks.front().pace == ClockPace::Uneven, "a value that does not follow the title's clock was matched to it");
}

}

int main() {
    const auto root = std::filesystem::temp_directory_path() / ("agc_memory_census_" + std::to_string(getpid()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    testCensus(root);
    testDepthPlanes(root);
    testChainedFlips(root);
    testClocks(root);
    std::filesystem::remove_all(root);
    std::printf("agc memory census: ok\n");
    return 0;
}
