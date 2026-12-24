#include "prx/libSceAgc/Acb/include/Memory.hpp"
#include "prx/libSceAgc/Acb/include/Sync.hpp"
#include "prx/libSceAgc/DcbFlow/include/Control.hpp"
#include "execution/VulkanTestDevice.hpp"
#include "prx/libSceAgc/DcbFlow/include/Memory.hpp"
#include "prx/libSceAgc/DcbFlow/include/Sync.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"
#include "prx/libSceAgcDriver/Execution/include/FrameRecorder.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/PageDigest.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/Presentation.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Execution/include/VideoOutput.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "prx/libc/include/FailureReport.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "SceTypes.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/wait.h>
#endif

namespace AgcDriver::DriverDetail {
struct DriverTestAccess {
    static void OpenDevice() {
        auto& driver = Driver::Get();
        std::lock_guard gpuLock(GuestMemory::GpuMutex());
        if (driver.device == nullptr) driver.device = std::make_shared<VulkanDevice>();
    }
};
}

namespace {

using AgcDriver::FrameCallKind;
using AgcDriver::FrameCaptureReader;
using AgcDriver::FrameMemoryKind;

constexpr std::uint32_t Handle = 7;
constexpr std::uint8_t GraphicsMemory = 0x0a;
constexpr std::uint8_t ComputeMemory = 5;
constexpr std::uint8_t DmaMemory = 0;
constexpr std::size_t BlockBytes = 1u << 20;
constexpr std::size_t CommandBytes = 64u * 1024u;
constexpr std::size_t DataBytes = 4096;
constexpr std::uint32_t Done = 1;
constexpr const char* CaptureFailure = "intentional capture failure";

struct Inconclusive : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check(bool condition, const std::string& reason) {
    if (!condition) throw std::runtime_error(reason);
}

std::uint64_t at(const volatile void* pointer) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

class Request final : public AgcDriver::IFlipRequest {
public:
    explicit Request(std::atomic<int>& ready) : ready(ready) {}
    void GpuReady(const std::shared_ptr<AgcDriver::FrameTiming>&) override { ++ready; }
    void Fail(std::exception_ptr error) noexcept override {
        if (!error) std::terminate();
    }

private:
    std::atomic<int>& ready;
};

class Output final : public AgcDriver::IVideoOutput {
public:
    std::shared_ptr<AgcDriver::IFlipRequest> Reserve(const AgcDriver::FlipInfo&) override { return std::make_shared<Request>(ready); }
    void Fail(std::exception_ptr error) noexcept override {
        if (!error) std::terminate();
    }
    std::atomic<int> ready = 0;
};

class HeldOutput final : public AgcDriver::IVideoOutput {
public:
    std::shared_ptr<AgcDriver::IFlipRequest> Reserve(const AgcDriver::FlipInfo&) override { return std::make_shared<Request>(ready); }
    void WaitForFlipRoom() override {
        std::unique_lock lock(mutex);
        ++waiting;
        changed.notify_all();
        changed.wait(lock, [&] { return room; });
    }
    void Fail(std::exception_ptr error) noexcept override {
        if (!error) std::terminate();
    }
    bool WaitUntilHeld() {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, std::chrono::seconds(10), [&] { return waiting != 0; });
    }
    void Open() {
        {
            std::lock_guard lock(mutex);
            room = true;
        }
        changed.notify_all();
    }
    std::atomic<int> ready = 0;

private:
    std::mutex mutex;
    std::condition_variable changed;
    int waiting = 0;
    bool room = false;
};

struct Layout {
    std::byte* base = nullptr;
    std::uint32_t* firstCommands = nullptr;
    std::uint32_t* secondCommands = nullptr;
    std::byte* source = nullptr;
    std::byte* firstTarget = nullptr;
    std::byte* secondTarget = nullptr;
    std::uint32_t* label = nullptr;
};

Layout layoutAt(std::byte* block, std::size_t bytes, std::size_t registrationBytes, bool cpu, bool cpuWrites = true) {
    GuestArena::GuestArenaCommit_nid_postfix(block, bytes, 0x04, bytes);
#ifdef __linux__
    GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, bytes);
#endif
    {
        GuestAllocations::Mutation mutation;
        const auto piece = registrationBytes == 0 ? bytes : registrationBytes;
        check(piece != 0 && bytes % piece == 0, "invalid guest registration size");
        for (std::size_t offset = 0; offset < bytes; offset += piece) mutation.Add(block + offset, piece, cpu, cpu && cpuWrites, true, cpu);
    }
    Layout layout;
    layout.base = block;
    layout.firstCommands = reinterpret_cast<std::uint32_t*>(block);
    layout.secondCommands = reinterpret_cast<std::uint32_t*>(block + CommandBytes);
    layout.source = block + 2 * CommandBytes;
    layout.firstTarget = layout.source + DataBytes;
    layout.secondTarget = layout.firstTarget + DataBytes;
    layout.label = reinterpret_cast<std::uint32_t*>(layout.secondTarget + DataBytes);
    return layout;
}

Layout allocate(std::size_t bytes = BlockBytes, std::size_t registrationBytes = 0, bool cpu = true, bool cpuWrites = true) {
    auto* const block = static_cast<std::byte*>(GuestArena::GuestArenaAllocate_nid_postfix(bytes, 65536));
    check(block != nullptr, "cannot allocate guest memory");
    return layoutAt(block, bytes, registrationBytes, cpu, cpuWrites);
}

Layout allocateInMapperWindow() {
    std::uintptr_t base = 0;
    std::size_t bytes = 0;
    int error = 0;
    GuestArena::GuestArenaMapperWindow_nid_no_patch(&base, &bytes, &error);
    if (base == 0 || bytes < BlockBytes) throw Inconclusive("the AMM mapper window is not reserved (error " + std::to_string(error) + ")");
    return layoutAt(reinterpret_cast<std::byte*>(base), BlockBytes, 0, true);
}

std::vector<std::byte> pattern(std::uint8_t seed) {
    std::vector<std::byte> bytes(DataBytes);
    for (std::size_t index = 0; index < bytes.size(); ++index) bytes[index] = static_cast<std::byte>((index * 31 + seed) & 0xff);
    return bytes;
}

std::uint32_t encodeCopy(std::uint32_t* words, std::size_t commandBytes, const std::byte* source, std::byte* target, std::uint32_t* label) {
    CommandBuffer buffer{words, words + commandBytes / sizeof(std::uint32_t), words, words + commandBytes / sizeof(std::uint32_t), nullptr, nullptr, 0};
    sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, at(target), DmaMemory, 0, at(source), DataBytes, 0, 1, 0);
    sceAgcDcbWriteData(&buffer, GraphicsMemory, 0, at(label), &Done, 1, 0, 1);
    return static_cast<std::uint32_t>(buffer.cursor_up - words);
}

void copy(std::uint32_t* words, std::size_t commandBytes, const std::byte* source, std::byte* target, std::uint32_t* label) {
    Packet packet{words, encodeCopy(words, commandBytes, source, target, label), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "submission failed");
}

void copyFrame(std::uint32_t* words, const Layout& layout, std::byte* target) {
    copy(words, CommandBytes, layout.source, target, layout.label);
}

void flip() {
    AgcDriverSubmitFlip_nid_postfix(AgcDriver::FlipInfo{Handle, -1, 1, 0});
}

std::vector<std::byte> readFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    check(file.is_open(), "cannot open " + path.string());
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::vector<std::byte> result(bytes.size());
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
}

std::string pipelineCacheLines(const std::filesystem::path& log) {
    const auto bytes = readFile(log);
    const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    std::string lines;
    for (std::size_t start = 0; start < text.size();) {
        const auto end = std::min(text.find('\n', start), text.size());
        const auto line = text.substr(start, end - start);
        if (line.find("[pipeline-cache]") != std::string_view::npos) lines += "\n  " + std::string(line);
        start = end + 1;
    }
    return lines.empty() ? std::string("\n  no [pipeline-cache] line") : lines;
}

std::string pipelineCacheFiles() {
    std::string files;
    if (const char* directory = std::getenv("ANYPS5_SHADER_CACHE_DIR"); directory != nullptr && *directory != '\0') {
        std::error_code error;
        for (std::filesystem::recursive_directory_iterator entry(directory, error), end; !error && entry != end; entry.increment(error)) {
            if (!entry->path().filename().string().starts_with("vk-pipelines-")) continue;
            std::error_code sizeError;
            const auto bytes = entry->file_size(sizeError);
            files += "\n  " + entry->path().string() + (sizeError ? std::string(", size unknown") : ", " + std::to_string(bytes) + " bytes");
        }
    }
    return files.empty() ? std::string("\n  no vk-pipelines file") : files;
}

bool equal(const std::byte* bytes, const std::vector<std::byte>& expected) {
    return std::memcmp(bytes, expected.data(), expected.size()) == 0;
}

void testCaptureAndReplay(const std::filesystem::path& tool, bool pipelines) {
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    const auto first = pattern(3);
    const auto second = pattern(101);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    AgcDriverUnregisterVideoOutput_nid_postfix(Handle, output);
    output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    std::memcpy(layout.source, first.data(), first.size());
    copyFrame(layout.firstCommands, layout, layout.firstTarget);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    AgcDriverUnregisterVideoOutput_nid_postfix(Handle, output);
    output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    const auto late = allocate();
    std::memcpy(late.source, second.data(), second.size());
    copyFrame(late.firstCommands, late, late.firstTarget);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(equal(layout.firstTarget, first) && equal(late.firstTarget, second), "the driver did not run the copies while capturing");

    const FrameCaptureReader reader(capture);
    check(!reader.Truncated(), "the capture is truncated");
    check(reader.Header().find("\"frames\":2") != std::string::npos, "the capture header does not record two frames: " + reader.Header());
    std::size_t submits = 0, flips = 0, memory = 0, starts = 0, registrations = 0, unregistrations = 0;
    for (const auto& call : reader.Calls()) {
        submits += call.kind == FrameCallKind::Submit;
        flips += call.kind == FrameCallKind::Flip;
        memory += call.kind == FrameCallKind::Memory;
        starts += call.kind == FrameCallKind::FrameStart;
        registrations += call.kind == FrameCallKind::RegisterVideoOutput;
        unregistrations += call.kind == FrameCallKind::UnregisterVideoOutput;
    }
    check(starts == 1 && submits == 2 && flips == 2, "the capture holds " + std::to_string(submits) + " submits and " + std::to_string(flips) + " flips after " + std::to_string(starts) + " frame starts");
    check(memory >= 2, "the CPU writes before each copy were not recorded as memory deltas");
    check(registrations == 3 && unregistrations == 2, "video output close and reopen was not recorded before and during capture");
    const auto recorded = [&](const std::byte* base) {
        return std::any_of(reader.Chunks().begin(), reader.Chunks().end(), [&](const auto& chunk) {
            return chunk.kind == FrameMemoryKind::Range && chunk.address <= at(base) && at(base) + BlockBytes <= chunk.address + chunk.bytes;
        });
    };
    check(recorded(layout.base), "the guest block is not in the snapshot ranges");
    check(recorded(late.base), "the block committed during the capture is not in its ranges");
    check(reader.Header().find("\"late_ranges\":1") != std::string::npos, "the capture header does not count one range committed during the capture: " + reader.Header());

    const auto firstDump = capture / "first dump.bin";
    const auto secondDump = capture / "second dump.bin";
    const auto replay = [&](const std::string& options, const std::filesystem::path& output) {
        std::filesystem::remove(firstDump);
        std::filesystem::remove(secondDump);
        auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict " + options + " --dump " + std::to_string(at(layout.firstTarget)) + ":" + std::to_string(DataBytes) + ":\"" +
                       firstDump.string() + "\" --dump " + std::to_string(at(late.firstTarget)) + ":" + std::to_string(DataBytes) + ":\"" + secondDump.string() + "\" > \"" + output.string() + "\" 2> \"" + output.string() + ".log\"";
#ifdef _WIN32
        command = "\"" + command + "\"";
#endif
        const auto code = std::system(command.c_str());
        check(code == 0, "agc_frame_replay " + options + " exited with " + std::to_string(code));
        check(readFile(firstDump) == first, "the replay " + options + " did not reproduce the first copy");
        check(readFile(secondDump) == second, "the replay " + options + " did not reproduce the second copy");
        const auto json = readFile(output);
        return std::string(reinterpret_cast<const char*>(json.data()), json.size());
    };
    const auto single = replay("", capture / "replay output.json");
    check(single.find(",\"draws\":0,\"dispatches\":0,\"gpu_busy_ms\":null,\"timed_batches\":0}") != std::string::npos, "the replay without --gpu-time did not report the pass's work without a GPU time: " + single);
    if (pipelines) {
        check(std::getenv("APS5_HEADLESS_PIPELINE_CACHE") != nullptr, "the pipeline cache switch was not inherited");
        const auto seedLog = readFile(capture / "replay output.json.log");
        const std::string seeded(reinterpret_cast<const char*>(seedLog.data()), seedLog.size());
        if (const auto refused = seeded.find("[pipeline-cache] not saving to "); refused != std::string::npos) throw Inconclusive("the device does not return a pipeline cache that a later run can load: " + seeded.substr(refused, seeded.find_first_of("\r\n", refused) - refused));
        const auto warm = capture / "warm output.json";
        replay("", warm);
        const auto warmLog = readFile(warm.string() + ".log");
        const std::string warmed(reinterpret_cast<const char*>(warmLog.data()), warmLog.size());
        if (warmed.find("no Vulkan header") != std::string::npos) throw Inconclusive("the device saved a pipeline cache without a Vulkan header: " + pipelineCacheLines(warm.string() + ".log"));
        check(warmed.find("[pipeline-cache] loaded ") != std::string::npos, "the warm replay did not load the seeded pipeline cache; the first replay logged:" + pipelineCacheLines(capture / "replay output.json.log") + "\nthe warm replay logged:" + pipelineCacheLines(warm.string() + ".log") + "\npipeline cache files:" + pipelineCacheFiles());
        const auto cold = capture / "cold output.json";
        replay("--cold-pipelines", cold);
        const auto coldLog = readFile(cold.string() + ".log");
        check(std::string(reinterpret_cast<const char*>(coldLog.data()), coldLog.size()).find("[pipeline-cache] loaded ") == std::string::npos, "--cold-pipelines loaded a cache with APS5_HEADLESS_PIPELINE_CACHE inherited; the cold replay logged:" + pipelineCacheLines(cold.string() + ".log"));
        return;
    }
    const auto repeated = replay("--repeat 3 --verify-reset --gpu-time", capture / "repeat output.json");
    std::size_t passes = 0;
    for (auto found = repeated.find("\"frames\":2,\"p50\""); found != std::string::npos; found = repeated.find("\"frames\":2,\"p50\"", found + 1)) ++passes;
    check(passes == 3, "the repeated replay did not replay both frames in each of three passes: " + repeated);
    std::size_t timed = 0;
    for (auto found = repeated.find(",\"draws\":0,\"dispatches\":0,\"gpu_busy_ms\":"); found != std::string::npos; found = repeated.find(",\"draws\":0,\"dispatches\":0,\"gpu_busy_ms\":", found + 1)) ++timed;
    check(timed == 3 && repeated.find("\"gpu_busy_ms\":null") == std::string::npos, "the replay with --gpu-time did not report a GPU time for each of its three passes: " + repeated);
}

void testSubpageRanges(const std::filesystem::path& tool) {
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    constexpr std::size_t LooseBytes = 65536;
    constexpr std::size_t First = 0x20;
    constexpr std::size_t Shared = 0x40;
    constexpr std::size_t Second = 0x1010;
    auto* const loose = static_cast<std::byte*>(GuestArena::GuestArenaAllocate_nid_postfix(LooseBytes, 65536));
    check(loose != nullptr, "cannot allocate the guest block of the sub-page ranges");
    GuestArena::GuestArenaCommit_nid_postfix(loose, LooseBytes, 0x04, LooseBytes);
#ifdef __linux__
    GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(loose, LooseBytes);
#endif
    loose[First] = std::byte{0x5a};
    std::memset(loose + Shared, 0x6e, 0x10);
    std::memset(loose + Second, 0x3c, 0x30);
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(loose + First, 1, true, true, false);
        mutation.Add(loose + Shared, 0x10, true, true, false);
        mutation.Add(loose + Second, 0x30, true, true, false);
    }
    const auto bytes = pattern(29);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    flip();
    std::memcpy(layout.source, bytes.data(), bytes.size());
    copyFrame(layout.firstCommands, layout, layout.firstTarget);
    flip();
    copyFrame(layout.secondCommands, layout, layout.secondTarget);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(equal(layout.firstTarget, bytes) && equal(layout.secondTarget, bytes), "the driver did not run the copies while capturing");

    const FrameCaptureReader reader(capture);
    check(!reader.Truncated(), "the capture is truncated");
    const auto recorded = [&](const std::byte* pointer, std::uint64_t size) {
        return std::any_of(reader.Chunks().begin(), reader.Chunks().end(), [&](const auto& chunk) {
            return chunk.kind == FrameMemoryKind::Range && chunk.address == at(pointer) && chunk.bytes == size;
        });
    };
    check(recorded(loose + First, 1) && recorded(loose + Shared, 0x10) && recorded(loose + Second, 0x30), "the sub-page registrations are not ranges of the capture");
    const auto targetDump = capture / "subpage target.bin";
    const auto firstDump = capture / "subpage first.bin";
    const auto secondDump = capture / "subpage second.bin";
    const auto sharedDump = capture / "subpage shared.bin";
    const auto result = capture / "subpage output.json";
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict --dump " + std::to_string(at(layout.secondTarget)) + ":" + std::to_string(DataBytes) + ":\"" + targetDump.string() +
                   "\" --dump " + std::to_string(at(loose + First)) + ":1:\"" + firstDump.string() + "\" --dump " + std::to_string(at(loose + Shared)) + ":16:\"" + sharedDump.string() + "\" --dump " + std::to_string(at(loose + Second)) + ":48:\"" + secondDump.string() + "\" > \"" + result.string() +
                   "\" 2> \"" + result.string() + ".log\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const auto code = std::system(command.c_str());
    check(code == 0, "agc_frame_replay of a capture with sub-page ranges exited with " + std::to_string(code));
    check(readFile(targetDump) == bytes, "the replay did not reproduce the copy");
    check(readFile(firstDump) == std::vector<std::byte>{std::byte{0x5a}}, "the replay did not restore the one-byte range");
    check(readFile(sharedDump) == std::vector<std::byte>(0x10, std::byte{0x6e}), "the replay did not restore the 16-byte range in the page of the one-byte range");
    check(readFile(secondDump) == std::vector<std::byte>(0x30, std::byte{0x3c}), "the replay did not restore the 48-byte range");
}


void testConcurrentCopies(const std::filesystem::path& tool) {
    constexpr std::size_t Copies = 64;
    constexpr std::size_t Frames = 8;
    constexpr std::size_t CopyCommandBytes = 1024;
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    const auto other = allocate();
    auto* const otherSource = other.base + 128 * 1024;
    auto* const targets = otherSource + DataBytes;
    auto* const otherLabel = reinterpret_cast<std::uint32_t*>(other.base + 512 * 1024);
    const auto copied = pattern(57);
    std::memcpy(otherSource, copied.data(), copied.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    std::thread copier([&] {
        for (std::size_t index = 0; index < Copies; ++index) {
            copy(reinterpret_cast<std::uint32_t*>(other.base + index * CopyCommandBytes), CopyCommandBytes, otherSource, targets + index * DataBytes, otherLabel);
        }
    });
    for (std::size_t frame = 0; frame + 1 < Frames; ++frame) {
        const auto bytes = pattern(static_cast<std::uint8_t>(frame));
        std::memcpy(layout.source, bytes.data(), bytes.size());
        copyFrame(layout.firstCommands, layout, layout.firstTarget);
        flip();
    }
    copier.join();
    flip();
    AgcDriverWaitIdle_nid_postfix();

    const FrameCaptureReader reader(capture);
    check(!reader.Truncated(), "the capture is truncated");
    std::uint64_t base = 0;
    std::size_t submits = 0, memory = 0;
    for (const auto& call : reader.Calls()) {
        if (call.kind == FrameCallKind::FrameStart) base = call.completed;
        if (call.kind == FrameCallKind::Memory) {
            ++memory;
            check(call.completed >= base + submits, "a memory delta was read with " + std::to_string(base + submits - call.completed) + " of the " + std::to_string(submits) + " submissions recorded before it unfinished");
        }
        submits += call.kind == FrameCallKind::Submit;
    }
    check(submits == Copies + Frames - 1, "the capture holds " + std::to_string(submits) + " submits, not " + std::to_string(Copies + Frames - 1));
    check(memory != 0, "the capture holds no memory deltas");

    const auto dump = capture / "targets.bin";
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict --dump " + std::to_string(at(targets)) + ":" + std::to_string(Copies * DataBytes) + ":\"" + dump.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const auto code = std::system(command.c_str());
    check(code == 0, "agc_frame_replay exited with " + std::to_string(code));
    const auto replayed = readFile(dump);
    check(replayed.size() == Copies * DataBytes, "the replay dumped " + std::to_string(replayed.size()) + " bytes of the copy targets");
    for (std::size_t index = 0; index < Copies; ++index) {
        check(std::memcmp(replayed.data() + index * DataBytes, copied.data(), DataBytes) == 0, "the replay did not reproduce copy " + std::to_string(index) + " of the second thread");
    }
}

void testParkedRewindReplays(const std::filesystem::path& tool) {
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    const auto copied = pattern(77);
    std::memcpy(layout.source, copied.data(), copied.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const words = layout.firstCommands;
    const std::array<std::uint32_t, 6> commands{0xc0005900u, 0u, 0xc0023f00u, 0u, 0u, 1u << 20u};
    std::memcpy(words, commands.data(), sizeof(commands));
    Packet packet{words, static_cast<std::uint32_t>(commands.size()), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "the REWIND submission failed");
    const auto parked = [&] {
        std::array<AgcDriver::AwaitedWait, 64> awaited{};
        const auto count = AgcDriverAwaitedWaits_nid_postfix(awaited.data(), awaited.size());
        return std::any_of(awaited.begin(), awaited.begin() + static_cast<std::ptrdiff_t>(count), [&](const auto& wait) { return wait.address == at(words + 1); });
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!parked() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(parked(), "the queue did not park at the unreleased REWIND");
    const auto segment = encodeCopy(layout.secondCommands, CommandBytes, layout.source, layout.firstTarget, layout.label);
    words[3] = static_cast<std::uint32_t>(at(layout.secondCommands));
    words[4] = static_cast<std::uint32_t>(at(layout.secondCommands) >> 32u);
    words[5] = (1u << 20u) | segment;
    std::atomic_ref<std::uint32_t>(words[1]).store(AgcDriver::Pm4::RewindValid, std::memory_order_release);
    AgcDriverWaitIdle_nid_postfix();
    check(equal(layout.firstTarget, copied), "the driver did not run the copy chained from the released REWIND tail");
    flip();
    AgcDriverWaitIdle_nid_postfix();

    const FrameCaptureReader reader(capture);
    check(!reader.Truncated(), "the capture is truncated");
    const auto submits = std::count_if(reader.Calls().begin(), reader.Calls().end(), [&](const auto& call) { return call.kind == FrameCallKind::Submit && call.address == at(words); });
    check(submits == 1, "the capture does not hold the REWIND submission once");

    const auto dump = capture / "rewind.bin";
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict --dump " + std::to_string(at(layout.firstTarget)) + ":" + std::to_string(DataBytes) + ":\"" + dump.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const auto code = std::system(command.c_str());
    check(code == 0, "agc_frame_replay exited with " + std::to_string(code));
    check(readFile(dump) == copied, "the replay did not run the copy chained from the released REWIND tail");
}

std::uint32_t encodeWrite(std::uint32_t* words, std::byte* target, std::uint32_t value) {
    CommandBuffer buffer{words, words + CommandBytes / sizeof(std::uint32_t), words, words + CommandBytes / sizeof(std::uint32_t), nullptr, nullptr, 0};
    sceAgcDcbWriteData(&buffer, GraphicsMemory, 0, at(target), &value, 1, 0, 1);
    return static_cast<std::uint32_t>(buffer.cursor_up - words);
}

void testRewindTargetReuse(const std::filesystem::path& tool) {
    constexpr std::uint32_t First = 0x1234abcdu;
    constexpr std::uint32_t Second = 0x5678ef01u;
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    const auto copied = pattern(91);
    std::memcpy(layout.source, copied.data(), copied.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const words = layout.firstCommands;
    const std::array<std::uint32_t, 6> commands{0xc0005900u, 0u, 0xc0023f00u, 0u, 0u, 1u << 20u};
    std::memcpy(words, commands.data(), sizeof(commands));
    Packet packet{words, static_cast<std::uint32_t>(commands.size()), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "the REWIND submission failed");
    const auto parked = [&] {
        std::array<AgcDriver::AwaitedWait, 64> awaited{};
        const auto count = AgcDriverAwaitedWaits_nid_postfix(awaited.data(), awaited.size());
        return std::any_of(awaited.begin(), awaited.begin() + static_cast<std::ptrdiff_t>(count), [&](const auto& wait) { return wait.address == at(words + 1); });
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!parked() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(parked(), "the queue did not park at the unreleased REWIND");
    auto* const target = layout.secondCommands;
    const auto segment = encodeWrite(target, layout.firstTarget, First);
    words[3] = static_cast<std::uint32_t>(at(target));
    words[4] = static_cast<std::uint32_t>(at(target) >> 32u);
    words[5] = (1u << 20u) | segment;
    std::atomic_ref<std::uint32_t>(words[1]).store(AgcDriver::Pm4::RewindValid, std::memory_order_release);
    AgcDriverWaitIdle_nid_postfix();
    flip();
    check(encodeWrite(target, layout.secondTarget, Second) == segment, "the reused target does not have the length of the tail it replaces");
    copyFrame(layout.secondCommands + CommandBytes / sizeof(std::uint32_t) / 2, layout, layout.base + BlockBytes / 2);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    std::uint32_t first = 0, second = 0;
    std::memcpy(&first, layout.firstTarget, sizeof(first));
    std::memcpy(&second, layout.secondTarget, sizeof(second));
    check(first == First && second == 0, "the driver did not run the tail before its target was reused");

    const FrameCaptureReader reader(capture);
    check(!reader.Truncated(), "the capture is truncated");
    const auto firstDump = capture / "first.bin";
    const auto secondDump = capture / "second.bin";
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict --no-pace --repeat 5 --dump " + std::to_string(at(layout.firstTarget)) + ":4:\"" + firstDump.string() + "\" --dump " +
                   std::to_string(at(layout.secondTarget)) + ":4:\"" + secondDump.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const auto code = std::system(command.c_str());
    check(code == 0, "agc_frame_replay exited with " + std::to_string(code));
    const auto replayedFirst = readFile(firstDump);
    const auto replayedSecond = readFile(secondDump);
    check(replayedFirst.size() == 4 && replayedSecond.size() == 4, "the replay did not dump both targets");
    std::memcpy(&first, replayedFirst.data(), sizeof(first));
    std::memcpy(&second, replayedSecond.data(), sizeof(second));
    check(first == First, "the replay did not run the REWIND tail as captured");
    check(second == 0, "the replay ran the REWIND tail from the bytes of a later delta");
}

constexpr std::uint32_t RewindHeader = 0xc0005900u;
constexpr std::size_t PageWords = 1024;

class RewindCapture {
public:
    explicit RewindCapture(const std::filesystem::path& directory) : directory(directory), writer(directory), words(BlockBytes / sizeof(std::uint32_t)) {}

    std::uint64_t address(std::size_t index) const {
        return at(layout.base) + index * sizeof(std::uint32_t);
    }

    void place(std::size_t index, std::span<const std::uint32_t> values) {
        std::copy(values.begin(), values.end(), words.begin() + static_cast<std::ptrdiff_t>(index));
    }

    std::vector<std::uint32_t> writeData(std::size_t label, std::uint32_t value) const {
        std::array<std::uint32_t, 16> encoded{};
        CommandBuffer buffer{encoded.data(), encoded.data() + encoded.size(), encoded.data(), encoded.data() + encoded.size(), nullptr, nullptr, 0};
        sceAgcDcbWriteData(&buffer, GraphicsMemory, 0, address(label), &value, 1, 0, 1);
        return {encoded.data(), buffer.cursor_up};
    }

    std::vector<std::uint32_t> compute(const std::function<void(CommandBuffer&)>& encode) const {
        std::array<std::uint32_t, 64> encoded{};
        CommandBuffer buffer{encoded.data(), encoded.data() + encoded.size(), encoded.data(), encoded.data() + encoded.size(), nullptr, nullptr, 0};
        encode(buffer);
        return {encoded.data(), buffer.cursor_up};
    }

    void waitFor(CommandBuffer& buffer, std::size_t label, std::uint32_t value) const {
        sceAgcAcbWaitRegMem(&buffer, 0, 3, 0, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(address(label))), value, 0xffffffffu, 0);
    }

    void store(CommandBuffer& buffer, std::size_t target, std::uint32_t value) const {
        sceAgcAcbWriteData(&buffer, ComputeMemory, 0, address(target), &value, 1, 0, 1);
    }

    void copyWord(CommandBuffer& buffer, std::size_t target, std::size_t source) const {
        sceAgcAcbDmaData(&buffer, DmaMemory, 0, address(target), DmaMemory, 0, address(source), sizeof(std::uint32_t), 0, 1);
    }

    std::vector<std::uint32_t> chain(std::size_t target, std::size_t count) const {
        return {0xc0023f00u, static_cast<std::uint32_t>(address(target)), static_cast<std::uint32_t>(address(target) >> 32u), (1u << 20u) | static_cast<std::uint32_t>(count)};
    }

    void start() {
        writer.WriteRange(at(layout.base), BlockBytes, AgcDriver::FrameRangeKind::Watched, 0x04, AgcDriver::FrameRangeAccess::Readable | AgcDriver::FrameRangeAccess::Writable | AgcDriver::FrameRangeAccess::Gpu);
        writer.WriteSnapshot(at(layout.base), std::as_bytes(std::span(words)));
        AgcDriver::FrameCall call;
        call.kind = FrameCallKind::FrameStart;
        call.ordinal = ++ordinal;
        writer.WriteCall(call);
    }

    void submit(std::size_t index, std::size_t count, std::uint32_t queue = 0, std::uint64_t inFlight = 0) {
        AgcDriver::FrameCall call;
        call.kind = FrameCallKind::Submit;
        call.ordinal = ++ordinal;
        call.thread = 1;
        call.queue = queue;
        call.address = address(index);
        call.size = count;
        call.accepted = submitted;
        call.completed = submitted - inFlight;
        ++submitted;
        writer.WriteCall(call);
    }

    void delta(std::uint64_t inFlight, std::initializer_list<std::pair<std::size_t, std::size_t>> pages, std::initializer_list<std::size_t> parked, std::uint64_t thread = 1) {
        ++group;
        for (const auto& [first, last] : pages) writer.WriteDelta(group, submitted - inFlight, address(first * PageWords), std::as_bytes(std::span(words).subspan(first * PageWords, (last - first) * PageWords)));
        AgcDriver::FrameCall call;
        call.kind = FrameCallKind::Memory;
        call.ordinal = ++ordinal;
        call.thread = thread;
        call.accepted = submitted;
        call.completed = submitted - inFlight;
        call.values = {group, parked.size()};
        for (const auto index : parked) call.values.push_back(address(index));
        std::sort(call.values.begin() + 2, call.values.end());
        writer.WriteCall(call);
    }

    std::uint32_t replay(const std::filesystem::path& tool, std::size_t label, const std::string& options = "") {
        std::uintptr_t base = 0;
        std::size_t size = 0;
        GuestArena::GuestArenaRange_nid_postfix(&base, &size);
        writer.Finish("{\"arena_base\":" + std::to_string(base) + "}");
        const auto dump = directory / "label.bin";
        const auto log = directory / "replay.log";
        std::filesystem::remove(dump);
        auto command = "\"" + tool.string() + "\" \"" + directory.string() + "\" --strict" + options + " --dump " + std::to_string(address(label)) + ":4:\"" + dump.string() + "\" > \"" + (directory / "replay.json").string() + "\" 2> \"" + log.string() + "\"";
#ifdef _WIN32
        command = "\"" + command + "\"";
#endif
        const auto code = std::system(command.c_str());
        const auto errors = readFile(log);
        check(code == 0, "agc_frame_replay of " + directory.filename().string() + " exited with " + std::to_string(code) + ": " + std::string(reinterpret_cast<const char*>(errors.data()), errors.size()));
        const auto bytes = readFile(dump);
        check(bytes.size() == sizeof(std::uint32_t), "the replay dumped " + std::to_string(bytes.size()) + " bytes of the label");
        std::uint32_t value = 0;
        std::memcpy(&value, bytes.data(), sizeof(value));
        return value;
    }

    void checkReported(const std::string& name, std::uint64_t expected) const {
        const auto json = readFile(directory / "replay.json");
        const std::string line(reinterpret_cast<const char*>(json.data()), json.size());
        const auto field = line.find("\"" + name + "\":");
        check(field != std::string::npos, "the replay JSON has no " + name);
        const auto value = std::strtoull(line.c_str() + field + name.size() + 3, nullptr, 10);
        check(value == expected, "the replay reported " + std::to_string(value) + " " + name + ", expected " + std::to_string(expected));
    }

private:
    std::filesystem::path directory;
    Layout layout = allocate();
    AgcDriver::FrameCaptureWriter writer;
    std::vector<std::uint32_t> words;
    std::uint64_t ordinal = 0;
    std::uint64_t group = 0;
    std::uint64_t submitted = 0;
};

std::filesystem::path rewindCaptureDirectory() {
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    return directory;
}

void testChainedRewindGates(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::size_t Label = 3 * PageWords;
    constexpr std::size_t Segment = 2 * PageWords;
    capture.place(0, std::array{RewindHeader, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
    capture.start();
    capture.submit(0, 8);
    const auto write = capture.writeData(Label, Done);
    capture.place(1, std::array{AgcDriver::Pm4::RewindValid, RewindHeader, AgcDriver::Pm4::RewindValid});
    capture.place(4, capture.chain(Segment, write.size()));
    capture.place(Segment, write);
    capture.delta(0, {{0, 1}, {2, 3}}, {});
    check(capture.replay(tool, Label) == Done, "the replay did not run the segment behind the second of two REWINDs released by one memory group");
}

void testRewindControlAtPageStart(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::size_t Writes = 1000;
    constexpr std::size_t Control = 5 * PageWords;
    constexpr std::size_t Scratch = 7 * PageWords;
    constexpr std::size_t Label = 8 * PageWords;
    const auto busy = capture.writeData(Scratch, Done);
    const auto start = Control - 1 - Writes * busy.size();
    for (std::size_t index = 0; index < Writes; ++index) capture.place(start + index * busy.size(), busy);
    capture.place(Control - 1, std::array{RewindHeader});
    capture.start();
    const auto write = capture.writeData(Label, Done);
    capture.submit(start, Control + 1 + write.size() - start);
    capture.place(Control, std::array{AgcDriver::Pm4::RewindValid});
    capture.place(Control + 1, write);
    capture.delta(1, {{5, 6}}, {Control});
    check(capture.replay(tool, Label) == Done, "the replay did not run the tail of a REWIND whose control word starts a memory chunk");
}

void testZeroRewindControlRewritten(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::size_t Label = 3 * PageWords;
    const auto write = capture.writeData(Label, Done);
    capture.place(0, std::array{RewindHeader, 0u});
    capture.start();
    capture.submit(0, 2 + write.size());
    capture.place(2, write);
    capture.delta(1, {{0, 1}}, {1});
    capture.place(1, std::array{AgcDriver::Pm4::RewindValid});
    capture.delta(0, {{0, 1}}, {});
    check(capture.replay(tool, Label) == Done, "the replay did not run the tail of a REWIND whose block was rewritten while its control stayed zero");
}

void testZeroRewindControlRestoredAtPark(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::size_t First = 1;
    constexpr std::size_t Second = 3;
    constexpr std::size_t Label = 3 * PageWords;
    const auto write = capture.writeData(Label, Done);
    capture.place(0, std::array{RewindHeader, 0u, RewindHeader, 0u});
    capture.place(Second + 1, write);
    capture.start();
    capture.submit(0, Second + 1 + write.size());
    capture.place(First, std::array{AgcDriver::Pm4::RewindValid});
    capture.delta(1, {{0, 1}}, {Second});
    capture.place(Second, std::array{AgcDriver::Pm4::RewindValid});
    capture.delta(0, {{0, 1}}, {});
    check(capture.replay(tool, Label) == Done, "the replay did not run the tail of a REWIND whose zero control was restored again once the queue parked on it");
    const auto json = readFile(rewindCaptureDirectory() / "replay.json");
    const std::string line(reinterpret_cast<const char*>(json.data()), json.size());
    constexpr std::string_view Field = "\"park_restores\":";
    const auto field = line.find(Field);
    check(field != std::string::npos, "the replay JSON has no park_restores");
    check(std::strtoull(line.c_str() + field + Field.size(), nullptr, 10) != 0, "the replay did not restore the memory group again once the queue parked on the zero REWIND control");
}

void testRewindControlsKeptAnywhere(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::size_t Last = 4 * PageWords - 1;
    capture.start();
    std::vector<std::uint32_t> image(4 * PageWords);
    for (const auto header : {std::size_t{0}, std::size_t{14}, std::size_t{15}, std::size_t{100}, std::size_t{101}, PageWords - 2, PageWords - 1, 3 * PageWords - 1, Last - 1}) image[header] = RewindHeader;
    image[40] = 0xc0ff5902u;
    std::size_t decoy = 200;
    for (const auto word : {0x00590000u, 0x80005900u, 0xc0005a00u, 0x0000c059u, 0x59c00000u}) image[decoy += 2] = word;
    for (std::size_t index = 1; index < image.size(); ++index) {
        if (image[index] == 0 && image[index - 1] != 0) image[index] = AgcDriver::Pm4::RewindValid | static_cast<std::uint32_t>(index);
    }
    capture.place(0, image);
    std::size_t expected = 0;
    for (const auto& [first, last] : {std::pair{std::size_t{0}, PageWords}, std::pair{2 * PageWords, 4 * PageWords}}) {
        ++expected;
        for (auto index = first + 1; index < last; ++index) expected += (image[index - 1] >> 30u) == 3u && ((image[index - 1] >> 8u) & 0xffu) == 0x59u;
    }
    capture.delta(0, {{0, 1}, {2, 4}}, {});
    const auto control = capture.replay(tool, Last);
    check(control == image[Last], "the replay left " + std::to_string(control) + " in the REWIND control that ends a memory chunk");
    const auto json = readFile(rewindCaptureDirectory() / "replay.json");
    const std::string line(reinterpret_cast<const char*>(json.data()), json.size());
    constexpr std::string_view Field = "\"kept_words\":";
    const auto field = line.find(Field);
    check(field != std::string::npos, "the replay JSON has no kept_words");
    const auto kept = std::strtoull(line.c_str() + field + Field.size(), nullptr, 10);
    check(kept == expected, "the replay stored " + std::to_string(kept) + " control words after their memory group, expected " + std::to_string(expected));
}

void testReleaseBehindSubmissionOfAnotherThread(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::uint64_t Worker = 2;
    constexpr std::size_t Segment = PageWords;
    constexpr std::size_t Label = 2 * PageWords;
    constexpr std::size_t Copied = Label + 16;
    constexpr std::size_t Stale = 3 * PageWords;
    constexpr std::size_t Commands = 4 * PageWords;
    constexpr std::size_t Padding = 240 * PageWords;
    const auto write = capture.writeData(Label, Done);
    const std::vector<std::uint32_t> stale(write.size(), 0x5au);
    std::array<std::uint32_t, 64> encoded{};
    CommandBuffer buffer{encoded.data(), encoded.data() + encoded.size(), encoded.data(), encoded.data() + encoded.size(), nullptr, nullptr, 0};
    sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, capture.address(Segment), DmaMemory, 0, capture.address(Stale), stale.size() * sizeof(std::uint32_t), 0, 1, 0);
    sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, capture.address(Copied), DmaMemory, 0, capture.address(Stale), sizeof(std::uint32_t), 0, 1, 0);
    sceAgcDcbWaitRegMem(&buffer, 0, 3, 0, 0, reinterpret_cast<const std::uint32_t*>(static_cast<std::uintptr_t>(capture.address(Copied))), stale.front(), 0xffffffffu, 0);
    const std::span<const std::uint32_t> copies(encoded.data(), buffer.cursor_up);
    const auto control = Commands + Padding + copies.size() + 1;
    capture.place(Stale, stale);
    for (std::size_t word = 0; word < Padding; word += 2) capture.place(Commands + word, std::array{0xc0001000u, 0u});
    capture.place(Commands + Padding, copies);
    capture.place(control - 1, std::array{RewindHeader, 0u, 0u, 0u, 0u, 0u});
    capture.start();
    capture.submit(Commands, control + 5 - Commands);
    capture.place(Segment, write);
    capture.place(control, std::array{AgcDriver::Pm4::RewindValid});
    capture.place(control + 1, capture.chain(Segment, write.size()));
    capture.delta(1, {{1, 2}, {control / PageWords, control / PageWords + 1}}, {control}, Worker);
    check(capture.replay(tool, Label) == Done, "the replay applied a queue worker's memory delta before the submission recorded in front of it was accepted");
}

constexpr std::uint32_t RecordedWord = 0x11111111u;
constexpr std::uint32_t ChangedWord = 0x22222222u;

std::vector<std::uint32_t> slowCopies(const RewindCapture& capture, std::size_t target, std::size_t source, std::size_t count) {
    constexpr std::size_t Scratch = 80 * PageWords;
    constexpr std::size_t ScratchWords = 64 * PageWords;
    constexpr std::size_t Copies = 2000;
    std::vector<std::uint32_t> encoded(8 * (Copies + 2));
    CommandBuffer buffer{encoded.data(), encoded.data() + encoded.size(), encoded.data(), encoded.data() + encoded.size(), nullptr, nullptr, 0};
    for (std::size_t copy = 0; copy < Copies; ++copy) {
        const auto from = capture.address(Scratch + copy % 2 * ScratchWords);
        const auto to = capture.address(Scratch + (copy + 1) % 2 * ScratchWords);
        sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, to, DmaMemory, 0, from, ScratchWords * sizeof(std::uint32_t), 0, 1, 0);
    }
    sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, capture.address(target), DmaMemory, 0, capture.address(source), count * sizeof(std::uint32_t), 0, 1, 0);
    return {encoded.data(), buffer.cursor_up};
}

void testSourceReadInFlight(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::size_t Source = PageWords;
    constexpr std::size_t SourceWords = 32 * PageWords;
    constexpr std::size_t Target = 40 * PageWords;
    constexpr std::size_t Commands = 220 * PageWords;
    const auto commands = slowCopies(capture, Target, Source, SourceWords);
    capture.place(Commands, commands);
    capture.place(Source, std::vector<std::uint32_t>(SourceWords, RecordedWord));
    capture.start();
    capture.submit(Commands, commands.size());
    capture.place(Source, std::vector<std::uint32_t>(SourceWords, ChangedWord));
    capture.delta(0, {{Source / PageWords, (Source + SourceWords) / PageWords}}, {});
    check(capture.replay(tool, Target + SourceWords - 1) == RecordedWord, "the replay changed the source of a copy that the GPU had not run yet");
}

void testDeltaBesideReads(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::size_t Source = PageWords;
    constexpr std::size_t Target = 40 * PageWords;
    constexpr std::size_t Commands = 220 * PageWords;
    constexpr std::size_t Unread = 240 * PageWords;
    const auto commands = slowCopies(capture, Target, Source, PageWords);
    capture.place(Commands, commands);
    capture.place(Unread, std::array{RecordedWord});
    capture.start();
    capture.submit(Commands, commands.size());
    capture.place(Unread, std::array{ChangedWord});
    capture.delta(0, {{Unread / PageWords, Unread / PageWords + 1}}, {});
    check(capture.replay(tool, Unread) == ChangedWord, "the replay did not apply a memory delta beside running copies");
    capture.checkReported("read_waits", 0);
}

void testReleaseBehindEntry(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::uint64_t Worker = 2;
    constexpr std::uint32_t SlowQueue = 0x20;
    constexpr std::size_t Marker = 512;
    constexpr std::size_t Label = 2 * PageWords;
    constexpr std::size_t Copied = 3 * PageWords;
    constexpr std::size_t Commands = 4 * PageWords;
    constexpr std::size_t Padding = 240 * PageWords;
    const auto write = capture.writeData(Label, Done);
    const auto copy = capture.compute([&](CommandBuffer& buffer) { capture.copyWord(buffer, Copied, Marker); });
    capture.place(0, std::array{RewindHeader, 0u});
    capture.place(2, write);
    capture.place(Marker, std::array{RecordedWord});
    for (std::size_t word = 0; word < Padding; word += 2) capture.place(Commands + word, std::array{0xc0001000u, 0u});
    capture.place(Commands + Padding, copy);
    capture.start();
    capture.submit(0, 2 + write.size());
    capture.submit(Commands, Padding + copy.size(), SlowQueue, 1);
    capture.place(1, std::array{AgcDriver::Pm4::RewindValid});
    capture.place(Marker, std::array{ChangedWord});
    capture.delta(1, {{0, 1}}, {1}, Worker);
    check(capture.replay(tool, Copied, " --release-after-ms 0") == RecordedWord, "the replay released a wait ahead of its turn while a submission was still on its way into the driver");
    capture.checkReported("released_waits", 0);
}

void testEarlyReleaseRestoredInOrder(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    constexpr std::size_t Label = 3 * PageWords;
    constexpr std::uint32_t Reset = 2;
    const auto write = capture.writeData(Label, Done);
    capture.place(0, std::array{RewindHeader, 0u});
    capture.start();
    capture.submit(0, 2 + write.size());
    capture.place(1, std::array{AgcDriver::Pm4::RewindValid});
    capture.place(2, write);
    capture.place(Label, std::array{Reset});
    capture.delta(0, {{0, 1}, {3, 4}}, {});
    const auto label = capture.replay(tool, Label);
    check(label == Reset, "the replay left " + std::to_string(label) + " in a label that the group released early holds as " + std::to_string(Reset) + " after the tail wrote " + std::to_string(Done));
}

constexpr std::size_t SecondCommands = PageWords;
constexpr std::size_t ThirdCommands = 2 * PageWords;
constexpr std::size_t FourthCommands = 3 * PageWords;
constexpr std::size_t LabelPage = 8;
constexpr std::size_t FirstLabel = LabelPage * PageWords;
constexpr std::size_t SecondLabel = FirstLabel + 8;
constexpr std::size_t StoredWord = FirstLabel + 16;
constexpr std::size_t CopiedWord = (LabelPage + 1) * PageWords;
constexpr std::size_t UnreachedGate = (LabelPage + 2) * PageWords;
constexpr std::uint32_t StoredValue = 77;
constexpr std::uint32_t FirstComputeQueue = 0x20;
constexpr std::uint32_t SecondComputeQueue = 0x21;

void testNewerLabelKept(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    const auto first = capture.writeData(FirstLabel, 1);
    const auto second = capture.writeData(FirstLabel, 2);
    const auto consumer = capture.compute([&](CommandBuffer& buffer) {
        capture.waitFor(buffer, FirstLabel, 2);
        capture.copyWord(buffer, CopiedWord, StoredWord);
    });
    capture.place(0, first);
    capture.place(SecondCommands, second);
    capture.place(ThirdCommands, consumer);
    capture.start();
    capture.submit(0, first.size());
    capture.submit(SecondCommands, second.size());
    capture.place(FirstLabel, std::array{1u});
    capture.place(StoredWord, std::array{StoredValue});
    capture.delta(1, {{LabelPage, LabelPage + 1}}, {UnreachedGate});
    capture.submit(ThirdCommands, consumer.size(), FirstComputeQueue);
    const auto copied = capture.replay(tool, CopiedWord, " --no-synthesize");
    check(copied == StoredValue, "the compute queue copied " + std::to_string(copied) + " behind a label whose page the title wrote before the recorded GPU reached it");
    capture.checkReported("kept_labels", 1);
    capture.checkReported("released_waits", 0);
}

void testReplacedLabelReleased(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    const auto producer = capture.writeData(FirstLabel, 6);
    const auto consumer = capture.compute([&](CommandBuffer& buffer) {
        capture.waitFor(buffer, FirstLabel, 6);
        capture.copyWord(buffer, CopiedWord, StoredWord);
    });
    capture.place(0, producer);
    capture.place(SecondCommands, consumer);
    capture.place(FirstLabel, std::array{5u});
    capture.start();
    capture.submit(0, producer.size());
    capture.place(StoredWord, std::array{StoredValue});
    capture.delta(1, {{LabelPage, LabelPage + 1}}, {UnreachedGate});
    capture.submit(SecondCommands, consumer.size(), FirstComputeQueue);
    const auto copied = capture.replay(tool, CopiedWord, " --no-synthesize");
    check(copied == StoredValue, "the compute queue copied " + std::to_string(copied) + " behind a label that a memory group set back to its value from before the capture");
    capture.checkReported("kept_labels", 0);
    capture.checkReported("released_waits", 1);
    capture.checkReported("of_them_own_stores", 1);
}

void testResetLabelWritten(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    const auto cleared = capture.writeData(FirstLabel, 0);
    const auto signalled = capture.writeData(FirstLabel, 1);
    const auto consumer = capture.compute([&](CommandBuffer& buffer) {
        capture.waitFor(buffer, FirstLabel, 1);
        capture.copyWord(buffer, CopiedWord, SecondLabel);
    });
    auto producer = capture.writeData(SecondLabel, StoredValue);
    producer.insert(producer.end(), signalled.begin(), signalled.end());
    capture.place(0, cleared);
    capture.place(SecondCommands, signalled);
    capture.place(ThirdCommands, consumer);
    capture.place(FourthCommands, producer);
    capture.start();
    capture.submit(0, cleared.size());
    capture.submit(SecondCommands, signalled.size());
    capture.place(StoredWord, std::array{StoredValue});
    capture.delta(0, {{LabelPage, LabelPage + 1}}, {});
    capture.submit(ThirdCommands, consumer.size(), FirstComputeQueue);
    capture.submit(FourthCommands, producer.size(), 0, 1);
    const auto copied = capture.replay(tool, CopiedWord, " --release-after-ms 2000 --no-synthesize");
    check(copied == StoredValue, "the compute queue copied " + std::to_string(copied) + " before the producer signalled the label that the title had cleared");
    capture.checkReported("kept_labels", 0);
    capture.checkReported("released_waits", 0);
}

void testPendingStoreAwaited(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    const auto consumer = capture.compute([&](CommandBuffer& buffer) {
        capture.waitFor(buffer, SecondLabel, Done);
        capture.copyWord(buffer, CopiedWord, StoredWord);
    });
    const auto producer = capture.compute([&](CommandBuffer& buffer) {
        capture.waitFor(buffer, FirstLabel, Done);
        capture.store(buffer, StoredWord, StoredValue);
        capture.store(buffer, SecondLabel, Done);
    });
    capture.place(0, consumer);
    capture.place(SecondCommands, producer);
    capture.start();
    capture.submit(0, consumer.size(), FirstComputeQueue);
    capture.submit(SecondCommands, producer.size(), SecondComputeQueue, 1);
    const auto copied = capture.replay(tool, CopiedWord);
    check(copied == StoredValue, "the replay released the wait of the first queue, which copied " + std::to_string(copied) + ", although the second queue had yet to store its label");
    capture.checkReported("of_them_synthesized", 1);
}

void testStagedLabelStoredMeanwhile(const std::filesystem::path& tool) {
    RewindCapture capture(rewindCaptureDirectory());
    const auto producer = capture.compute([&](CommandBuffer& buffer) {
        capture.waitFor(buffer, FirstLabel, Done);
        capture.store(buffer, SecondLabel, 2);
    });
    const auto consumer = capture.compute([&](CommandBuffer& buffer) {
        capture.waitFor(buffer, SecondLabel, 2);
        capture.copyWord(buffer, CopiedWord, StoredWord);
    });
    capture.place(0, producer);
    capture.place(SecondCommands, consumer);
    capture.start();
    capture.submit(0, producer.size(), FirstComputeQueue);
    capture.submit(SecondCommands, consumer.size(), SecondComputeQueue, 1);
    capture.place(FirstLabel, std::array{Done});
    capture.place(SecondLabel, std::array{1u});
    capture.delta(2, {{LabelPage, LabelPage + 1}}, {FirstLabel, SecondLabel});
    const auto label = capture.replay(tool, SecondLabel, " --no-synthesize");
    check(label == 2, "the replay left " + std::to_string(label) + " in a label that a queue stored after the same memory group had released it");
    capture.checkReported("kept_labels", 1);
}

void testReservationError(const std::filesystem::path& tool) {
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    std::uintptr_t base = 0;
    std::size_t size = 0;
    GuestArena::GuestArenaRange_nid_postfix(&base, &size);
    AgcDriver::FrameCaptureWriter writer(capture);
    AgcDriver::FrameCall output;
    output.kind = FrameCallKind::RegisterVideoOutput;
    output.values = {Handle};
    writer.WriteCall(output);
    AgcDriver::FrameCall reservation;
    reservation.kind = FrameCallKind::ReserveEopFlip;
    reservation.values = {Handle, static_cast<std::uint64_t>(-1), 1, 0, AgcDriver::EopFlipTokenBase};
    writer.WriteCall(reservation);
    AgcDriver::FrameCall start;
    start.kind = FrameCallKind::FrameStart;
    writer.WriteCall(start);
    output.kind = FrameCallKind::UnregisterVideoOutput;
    writer.WriteCall(output);
    output.kind = FrameCallKind::RegisterVideoOutput;
    writer.WriteCall(output);
    reservation.values[3] = 1;
    writer.WriteCall(reservation);
    writer.Finish("{\"arena_base\":" + std::to_string(base) + "}");
    const auto result = capture / "reservation error.json";
    const auto log = capture / "reservation error.log";
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --repeat 2 --strict > \"" + result.string() + "\" 2> \"" + log.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    check(std::system(command.c_str()) != 0, "the replay accepted an incompatible reservation on the second pass");
    const auto errors = readFile(log);
    check(std::string(reinterpret_cast<const char*>(errors.data()), errors.size()).find("EOP flip token is reserved for a different flip") != std::string::npos, "the repeated replay did not report the incompatible reservation");
    const auto report = readFile(result);
    check(std::string(reinterpret_cast<const char*>(report.data()), report.size()).find("\"p50\"") == std::string::npos, "a failed repeated reservation produced a successful replay report");
}

constexpr std::uint32_t DepthWidth = 128;
constexpr std::uint32_t DepthHeight = 64;
constexpr std::uint32_t DepthSamplesLog2 = 2;
constexpr std::size_t HtileOffset = 64u * 1024u;
constexpr std::size_t PageBytes = 4096;
constexpr std::size_t PlaneBytes = static_cast<std::size_t>(DepthWidth) * DepthHeight * (1u << DepthSamplesLog2) * sizeof(float);
constexpr std::size_t CopyTexels = DepthWidth * DepthHeight;
constexpr std::size_t CopyCount = 5;
constexpr std::size_t CopyBytes = CopyCount * CopyTexels * sizeof(float);
constexpr std::uint32_t StandardLocations4x = 0x622ae6aeu;
constexpr float DrawnDepth = 0.25f;
constexpr float ClearedDepth = 0.0f;
constexpr float Untouched = -1.0f;
constexpr std::array<std::uint32_t, 16> DepthVertexCode{
    0x7e000d05u, 0x080200f4u, 0x10020300u, 0x100202f4u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x060404f3u,
    0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u,
};
constexpr std::array<std::uint32_t, 4> DepthPixelCode{0x7e0e02f2u, 0xf800180fu, 0x07070707u, 0xbf810000u};

struct ShaderHeader {
    Shader shader{};
    ShaderUserData userData{};
    std::array<ShaderRegister, 4> registers{};
};

const std::uint32_t* registerShader(std::byte* memory, std::span<const std::uint32_t> code, std::uint8_t type) {
    auto* const words = reinterpret_cast<std::uint32_t*>(memory);
    std::copy(code.begin(), code.end(), words);
    auto* const header = new (memory + 256) ShaderHeader{};
    header->shader.file_header = 0x34333231u;
    header->shader.version = 0x18u;
    header->shader.header_size = sizeof(ShaderHeader);
    header->shader.shader_size = static_cast<std::uint32_t>(code.size_bytes());
    header->shader.code = words;
    header->shader.type = type;
    header->shader.user_data = &header->userData;
    if (type == 1) {
        header->registers = {{{0x008, static_cast<std::uint32_t>(at(words) >> 8u)}, {0x009, static_cast<std::uint32_t>(at(words) >> 40u)}, {0x00b, 0}, {0x00a, 0}}};
        header->shader.sh_registers = header->registers.data();
        header->shader.num_sh_registers = static_cast<std::uint8_t>(header->registers.size());
    }
    AgcDriverRegisterShader_nid_postfix(&header->shader);
    return words;
}

void appendRegister(std::vector<std::uint32_t>& commands, std::uint32_t opcode, std::uint32_t offset, std::uint32_t value) {
    commands.insert(commands.end(), {0xc0010000u | (opcode << 8u), offset, value});
}

void appendDepthDraw(std::vector<std::uint32_t>& commands, const std::uint32_t* vertex, const std::uint32_t* pixel, const float* color, std::uint64_t depth, std::uint64_t htile, bool depthCopy, std::uint32_t copySample = 0, std::uint32_t samplesLog2 = DepthSamplesLog2, std::span<const std::pair<std::uint32_t, std::uint32_t>> changed = {}) {
    const auto colorAddress = at(color);
    const bool multisampled = samplesLog2 != 0u;
    const auto locations = depthCopy || !multisampled ? 0u : StandardLocations4x;
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> context{
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 0}, {0x207, 0}, {0x200, depthCopy ? 0u : 0x76u}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, depthCopy || !multisampled ? 0u : 0x0020c002u}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff}, {0x8c, 0xa},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, depthCopy ? 1u : 0u}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 1}, {0x1c3, 4}, {0x31c, 0x8710},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((DepthWidth - 1u) << 14u) | (DepthHeight - 1u)},
        {0x3b8, 0x9000000}, {0x1e0, 0},
        {0xc, 0}, {0xd, (DepthHeight << 16u) | DepthWidth},
        {0x81, 0x80000000}, {0x82, (DepthHeight << 16u) | DepthWidth},
        {0x90, 0x80000000}, {0x91, (DepthHeight << 16u) | DepthWidth},
        {0x94, 0x80000000}, {0x95, (DepthHeight << 16u) | DepthWidth},
        {0x10f, std::bit_cast<std::uint32_t>(DepthWidth / 2.0f)}, {0x110, std::bit_cast<std::uint32_t>(DepthWidth / 2.0f)},
        {0x111, std::bit_cast<std::uint32_t>(-(DepthHeight / 2.0f))}, {0x112, std::bit_cast<std::uint32_t>(DepthHeight / 2.0f)},
        {0x113, std::bit_cast<std::uint32_t>(1.0f)}, {0x114, std::bit_cast<std::uint32_t>(DrawnDepth)},
        {0xb4, 0}, {0xb5, std::bit_cast<std::uint32_t>(1.0f)},
        {0x2fe, locations}, {0x302, locations}, {0x306, locations}, {0x30a, locations},
        {0x318, static_cast<std::uint32_t>(colorAddress >> 8u)}, {0x390, static_cast<std::uint32_t>(colorAddress >> 40u)}, {0x292, depthCopy ? 2u : 3u},
        {0x000, depthCopy ? (copySample == 0 ? 0x84u : 4u | (copySample << 8u)) : 0u}, {0x002, 0}, {0x007, ((DepthHeight - 1u) << 16u) | (DepthWidth - 1u)},
        {0x008, 0}, {0x009, std::bit_cast<std::uint32_t>(1.0f)}, {0x00a, 0}, {0x00b, 0},
        {0x010, 3u | (samplesLog2 << 2u) | (24u << 4u) | (1u << 20u) | (1u << 29u)}, {0x011, 1u << 29u}, {0x2af, 1u << 18u},
        {0x012, static_cast<std::uint32_t>(depth >> 8u)}, {0x014, static_cast<std::uint32_t>(depth >> 8u)},
        {0x01a, static_cast<std::uint32_t>(depth >> 40u)}, {0x01c, static_cast<std::uint32_t>(depth >> 40u)},
        {0x005, static_cast<std::uint32_t>(htile >> 8u)}, {0x01e, static_cast<std::uint32_t>(htile >> 40u)},
    };
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> shader{
        {0xc8, static_cast<std::uint32_t>(at(vertex) >> 8u)}, {0xc9, static_cast<std::uint32_t>(at(vertex) >> 40u)}, {0x8b, 1u << 1u}, {0x8c, 0},
        {0x008, static_cast<std::uint32_t>(at(pixel) >> 8u)}, {0x009, static_cast<std::uint32_t>(at(pixel) >> 40u)}, {0x00a, 0}, {0x00b, 0},
    };
    appendRegister(commands, 0x79, 0x242, 4);
    for (const auto& [offset, value] : context) appendRegister(commands, 0x69, offset, value);
    for (const auto& [offset, value] : changed) appendRegister(commands, 0x69, offset, value);
    for (const auto& [offset, value] : shader) appendRegister(commands, 0x76, offset, value);
    commands.insert(commands.end(), {0xc0012d00u, 3u, 2u});
}

std::vector<std::byte> snapshotOf(const FrameCaptureReader& reader, std::uint64_t address, std::size_t bytes) {
    std::vector<std::byte> result(bytes);
    for (const auto& chunk : reader.Chunks()) {
        if (chunk.kind != FrameMemoryKind::Snapshot || chunk.address + chunk.bytes <= address || address + bytes <= chunk.address) continue;
        const auto piece = reader.Read(chunk);
        const auto begin = std::max(chunk.address, address);
        const auto end = std::min(chunk.address + chunk.bytes, address + bytes);
        std::memcpy(result.data() + (begin - address), piece.data() + (begin - chunk.address), static_cast<std::size_t>(end - begin));
    }
    return result;
}

std::vector<std::uint64_t> passValues(const std::string& report, const std::string& name) {
    std::vector<std::uint64_t> values;
    const auto key = "\"" + name + "\":";
    for (auto found = report.find(key); found != std::string::npos; found = report.find(key, found + 1)) values.push_back(std::strtoull(report.c_str() + found + key.size(), nullptr, 10));
    return values;
}

void testSingleSampleDepthPasses(const std::filesystem::path& tool) {
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    const auto planes = allocate();
    auto* const target = reinterpret_cast<float*>(layout.source);
    auto* const later = target + CopyTexels;
    constexpr std::size_t Copies = 2;
    constexpr std::size_t Bytes = Copies * CopyTexels * sizeof(float);
    std::fill(target, target + Copies * CopyTexels, Untouched);
    auto* const shaders = reinterpret_cast<std::byte*>(layout.secondCommands);
    const auto* const vertex = registerShader(shaders, DepthVertexCode, 2);
    const auto* const pixel = registerShader(shaders + 1024, DepthPixelCode, 1);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    std::vector<std::uint32_t> commands;
    appendDepthDraw(commands, vertex, pixel, target, at(planes.base), at(planes.base + HtileOffset), true, 0, 0);
    appendDepthDraw(commands, vertex, pixel, target, at(planes.base), at(planes.base + HtileOffset), false, 0, 0);
    appendDepthDraw(commands, vertex, pixel, later, at(planes.base), at(planes.base + HtileOffset), true, 0, 0);
    std::copy(commands.begin(), commands.end(), layout.firstCommands);
    Packet packet{layout.firstCommands, static_cast<std::uint32_t>(commands.size()), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "the single-sample depth draw and its DB depth copies were not submitted");
    flip();
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::GuestMemory::FlushGpuWrites(at(target), Bytes);
    std::vector<std::byte> drawn(Bytes);
    std::memcpy(drawn.data(), target, Bytes);
    std::size_t cleared = 0;
    std::size_t covered = 0;
    for (std::size_t index = 0; index < CopyTexels; ++index) {
        check(target[index] == ClearedDepth || target[index] == Untouched, "the single-sample DB depth copy before the draw holds " + std::to_string(target[index]) + " at texel " + std::to_string(index));
        check(later[index] == DrawnDepth || later[index] == ClearedDepth || later[index] == Untouched, "the single-sample DB depth copy after the draw holds " + std::to_string(later[index]) + " at texel " + std::to_string(index));
        cleared += target[index] == ClearedDepth;
        covered += later[index] == DrawnDepth;
    }
    check(cleared != 0, "the single-sample DB depth copy before the draw did not read the cleared depth");
    check(covered != 0 && covered != CopyTexels, "the single-sample depth triangle covered " + std::to_string(covered) + " texels, expected an edge through the target");
    {
        std::exception_ptr failure;
        AgcDriverFlushGuestMemory_nid_no_patch(at(planes.base), BlockBytes, &failure);
        if (failure) std::rethrow_exception(failure);
        std::size_t owners = 1;
        AgcDriverResidentOwnersOver_nid_no_patch(at(planes.base), BlockBytes, true, &owners, &failure);
        if (failure) std::rethrow_exception(failure);
        check(owners == 0, "the reset flush left " + std::to_string(owners) + " GPU owners over the single-sample depth plane");
        const auto* const plane = reinterpret_cast<const float*>(planes.base);
        check(std::count(plane, plane + CopyTexels, DrawnDepth) != 0, "the reset flush did not store the drawn single-sample depth into guest memory");
    }
    AgcDriverShutdown_nid_postfix();

    const auto dump = capture / "single sample depth copy.bin";
    std::filesystem::remove(dump);
    const auto result = capture / "single sample depth.json";
    const auto log = capture / "single sample depth.log";
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict --verify-reset --repeat 2 --dump " + std::to_string(at(target)) + ":" + std::to_string(Bytes) + ":\"" + dump.string() + "\" > \"" + result.string() + "\" 2> \"" + log.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const auto code = std::system(command.c_str());
    const auto errors = readFile(log);
    check(code == 0, "agc_frame_replay --repeat 2 of the single-sample depth frame exited with " + std::to_string(code) + ": " + std::string(reinterpret_cast<const char*>(errors.data()), errors.size()));
    const auto copies = readFile(dump);
    check(copies.size() == drawn.size(), "the replay dumped " + std::to_string(copies.size()) + " bytes of the single-sample DB depth copies");
    for (std::size_t index = 0; index < Copies * CopyTexels; ++index) {
        float expected = 0.0f;
        float found = 0.0f;
        std::memcpy(&expected, drawn.data() + index * sizeof(float), sizeof(float));
        std::memcpy(&found, copies.data() + index * sizeof(float), sizeof(float));
        check(std::memcmp(&expected, &found, sizeof(float)) == 0, "pass 2 left " + std::to_string(found) + " in single-sample DB depth copy " + std::to_string(index / CopyTexels) + " at texel " + std::to_string(index % CopyTexels) + ", captured " + std::to_string(expected));
    }
}

void testMultisampleDepth(const std::filesystem::path& tool, bool faultsOnly) {
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    check(GuestArena::GuestArenaAllocate_nid_postfix(BlockBytes, 65536) != nullptr, "cannot reserve the guest memory between the copy target and the depth planes");
    const auto planeLow = allocate();
    const auto planeHigh = allocate();
    check(planeHigh.base == planeLow.base + BlockBytes, "the two blocks holding the depth planes are not adjacent");
    auto* const planeBase = planeLow.base + BlockBytes - PlaneBytes / 2u;
    auto* const htileBase = planeHigh.base + HtileOffset;
    auto* const target = reinterpret_cast<float*>(layout.source);
    auto* const later = target + CopyTexels;
    std::fill(target, target + CopyCount * CopyTexels, Untouched);
    auto* const shaders = reinterpret_cast<std::byte*>(layout.secondCommands);
    const auto* const vertex = registerShader(shaders, DepthVertexCode, 2);
    const auto* const pixel = registerShader(shaders + 1024, DepthPixelCode, 1);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    std::vector<std::uint32_t> commands;
    appendDepthDraw(commands, vertex, pixel, target, at(planeBase), at(htileBase), true);
    appendDepthDraw(commands, vertex, pixel, target, at(planeBase), at(htileBase), false);
    appendDepthDraw(commands, vertex, pixel, later, at(planeBase), at(htileBase), true);
    for (std::uint32_t sample = 1; sample < 4; ++sample) appendDepthDraw(commands, vertex, pixel, later + sample * CopyTexels, at(planeBase), at(htileBase), true, sample);
    check(commands.size() * sizeof(std::uint32_t) <= CommandBytes, "the multisample depth commands do not fit their buffer");
    std::copy(commands.begin(), commands.end(), layout.firstCommands);
    Packet packet{layout.firstCommands, static_cast<std::uint32_t>(commands.size()), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "the multisample depth draw and its DB depth copies were not submitted");
    flip();
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::GuestMemory::FlushGpuWrites(at(target), CopyBytes);
    AgcDriver::GuestMemory::FlushGpuWrites(at(planeLow.base), 2u * BlockBytes);
    std::vector<std::byte> drawn(CopyBytes);
    std::memcpy(drawn.data(), target, CopyBytes);
    std::size_t cleared = 0;
    std::size_t covered = 0;
    for (std::size_t index = 0; index < CopyTexels; ++index) {
        check(target[index] == ClearedDepth || target[index] == Untouched, "the DB depth copy before the draw holds " + std::to_string(target[index]) + " at texel " + std::to_string(index));
        check(later[index] == DrawnDepth || later[index] == ClearedDepth || later[index] == Untouched, "the DB depth copy after the draw holds " + std::to_string(later[index]) + " at texel " + std::to_string(index));
        cleared += target[index] == ClearedDepth;
        covered += later[index] == DrawnDepth;
    }
    check(cleared != 0, "the DB depth copy before the draw did not read the cleared depth");
    check(covered != 0 && covered != CopyTexels, "the multisample depth triangle covered " + std::to_string(covered) + " texels, expected an edge through the target");
    bool samplesDiffer = false;
    for (std::size_t copy = 2; copy < CopyCount; ++copy) {
        std::size_t drawnTexels = 0;
        for (std::size_t index = 0; index < CopyTexels; ++index) {
            const auto value = target[copy * CopyTexels + index];
            check(value == DrawnDepth || value == ClearedDepth || value == Untouched, "the DB depth copy of sample " + std::to_string(copy - 1) + " holds " + std::to_string(value) + " at texel " + std::to_string(index));
            drawnTexels += value == DrawnDepth;
            samplesDiffer |= value != later[index];
        }
        check(drawnTexels != 0, "the DB depth copy of sample " + std::to_string(copy - 1) + " holds no drawn depth");
    }
    check(samplesDiffer, "the DB depth copies of samples 1 to 3 equal the copy of sample 0 at every texel");
    const std::array<std::pair<const Layout*, std::vector<std::byte>>, 3> finals{{
        {&layout, std::vector<std::byte>(layout.base, layout.base + BlockBytes)},
        {&planeLow, std::vector<std::byte>(planeLow.base, planeLow.base + BlockBytes)},
        {&planeHigh, std::vector<std::byte>(planeHigh.base, planeHigh.base + BlockBytes)},
    }};
    std::vector<std::pair<std::uint64_t, std::uint64_t>> hostOnly;
    std::exception_ptr failure;
    AgcDriverGpuOwnedRanges_nid_no_patch(at(planeLow.base), 2u * BlockBytes, hostOnly, &failure);
    if (failure) std::rethrow_exception(failure);
    check(!hostOnly.empty(), "the multisample depth draw left no samples only on the host");
    check(sceAgcDriverSubmitDcb(&packet) == 0, "the multisample depth commands were not submitted again");
    struct Probe {
        bool contended = true;
        std::uint64_t accepted = 0;
        std::uint64_t completed = 1;
    } probe;
    AgcDriverGuestMemoryTransaction_nid_no_patch([](void* context) {
        auto& inside = *static_cast<Probe*>(context);
        AgcDriverSerialProgress_nid_postfix(&inside.accepted, &inside.completed);
        inside.contended = std::async(std::launch::async, [] {
            std::unique_lock lock(AgcDriver::GuestMemory::GpuMutex(), std::try_to_lock);
            return lock.owns_lock();
        }).get();
    }, &probe, &failure);
    if (failure) std::rethrow_exception(failure);
    check(probe.accepted == probe.completed, "the GPU had work in flight inside a guest memory transaction");
    check(!probe.contended, "another thread took the GPU lock inside a guest memory transaction");
    static Packet* late = nullptr;
    static int lateResult = -1;
    late = &packet;
    AgcDriverSetGuestMemoryTransactionHookForTest_nid_no_patch([] { lateResult = sceAgcDriverSubmitDcb(late); });
    AgcDriverGuestMemoryTransaction_nid_no_patch([](void*) {}, nullptr, &failure);
    AgcDriverSetGuestMemoryTransactionHookForTest_nid_no_patch(nullptr);
    check(lateResult == 0, "the submission made inside a guest memory transaction was not accepted");
    std::string rejection;
    try {
        if (failure) std::rethrow_exception(failure);
    } catch (const std::runtime_error& error) {
        rejection = error.what();
    }
    check(rejection.find("accepted during a guest memory transaction") != std::string::npos, "a guest memory transaction ended without failing although a submission was accepted inside it: " + rejection);
    AgcDriverWaitIdle_nid_postfix();
    failure = nullptr;
    {
        std::lock_guard held(AgcDriver::GuestMemory::GpuMutex());
        AgcDriverGuestMemoryTransaction_nid_no_patch([](void*) {}, nullptr, &failure);
    }
    rejection.clear();
    try {
        if (failure) std::rethrow_exception(failure);
    } catch (const std::runtime_error& error) {
        rejection = error.what();
    }
    check(rejection.find("with the GPU lock held") != std::string::npos, "a guest memory transaction entered with the GPU lock held did not fail: " + rejection);
    failure = nullptr;
    check(std::async(std::launch::async, [] {
        std::unique_lock lock(AgcDriver::GuestMemory::GpuMutex(), std::try_to_lock);
        return lock.owns_lock();
    }).get(), "a guest memory transaction kept the GPU lock after it ended");
    AgcDriverShutdown_nid_postfix();

    const FrameCaptureReader reader(capture);
    std::size_t expectedPages = 0;
    std::size_t heldPages = 0;
    std::size_t heldMatching = 0;
    for (const auto& [block, bytes] : finals) {
        const auto snapshot = snapshotOf(reader, at(block->base), BlockBytes);
        for (std::size_t offset = 0; offset < BlockBytes; offset += PageBytes) {
            const auto page = at(block->base) + offset;
            const bool held = std::any_of(hostOnly.begin(), hostOnly.end(), [&](const auto& range) { return range.first < page + PageBytes && page < range.first + range.second; });
            const bool differs = std::memcmp(bytes.data() + offset, snapshot.data() + offset, PageBytes) != 0;
            expectedPages += differs;
            heldPages += held;
            heldMatching += held && !differs;
        }
    }
    check(heldMatching != 0, "every page of the multisample depth owners differs from the snapshot, so an owner retired without a rewrite is not exercised");

    const auto dump = capture / "multisample depth copy.bin";
    const auto replay = [&](std::size_t passes) {
        std::filesystem::remove(dump);
        const auto result = capture / ("multisample depth " + std::to_string(passes) + ".json");
        const auto log = capture / ("multisample depth " + std::to_string(passes) + ".log");
        auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict --verify-reset --repeat " + std::to_string(passes) + " --dump " + std::to_string(at(target)) + ":" + std::to_string(CopyBytes) + ":\"" + dump.string() + "\" > \"" + result.string() + "\" 2> \"" + log.string() + "\"";
#ifdef _WIN32
        command = "\"" + command + "\"";
#endif
        const auto code = std::system(command.c_str());
        const auto errors = readFile(log);
        check(code == 0, "agc_frame_replay --repeat " + std::to_string(passes) + " exited with " + std::to_string(code) + ": " + std::string(reinterpret_cast<const char*>(errors.data()), errors.size()));
        const auto copies = readFile(dump);
        check(copies.size() == drawn.size(), "the replay with " + std::to_string(passes) + " passes dumped " + std::to_string(copies.size()) + " bytes of the DB depth copies");
        for (std::size_t index = 0; index < CopyCount * CopyTexels; ++index) {
            float expected = 0.0f;
            float found = 0.0f;
            std::memcpy(&expected, drawn.data() + index * sizeof(float), sizeof(float));
            std::memcpy(&found, copies.data() + index * sizeof(float), sizeof(float));
            check(std::memcmp(&expected, &found, sizeof(float)) == 0, "the replay with " + std::to_string(passes) + " passes left " + std::to_string(found) + " in DB depth copy " + std::to_string(index / CopyTexels) + " at texel " + std::to_string(index % CopyTexels) + ", captured " + std::to_string(expected));
        }
        const auto json = readFile(result);
        const std::string report(reinterpret_cast<const char*>(json.data()), json.size());
        std::size_t replayed = 0;
        for (auto found = report.find("\"frames\":1,\"p50\""); found != std::string::npos; found = report.find("\"frames\":1,\"p50\"", found + 1)) ++replayed;
        check(replayed == passes, "the replay did not replay the frame in each of " + std::to_string(passes) + " passes: " + report);
        if (passes < 2) return;
        const auto rewritten = passValues(report, "rewritten_bytes");
        const auto captured = passValues(report, "range_bytes");
        check(rewritten.size() == passes && captured.size() == passes && rewritten[0] == 0, "the replay report lists " + std::to_string(rewritten.size()) + " passes with rewritten bytes: " + report);
        const auto workers = passValues(report, "reset_workers");
        const auto retiredDepth = passValues(report, "retired_depth_owners");
        check(workers.size() == passes && retiredDepth.size() == passes, "the replay report lists " + std::to_string(workers.size()) + " passes with reset workers: " + report);
        for (std::size_t pass = 1; pass < passes; ++pass) {
            check(std::thread::hardware_concurrency() < 2 || workers[pass] >= 2, "pass " + std::to_string(pass + 1) + " compared the captured ranges on " + std::to_string(workers[pass]) + " threads");
            check(rewritten[pass] == expectedPages * PageBytes, "pass " + std::to_string(pass + 1) + " rewrote " + std::to_string(rewritten[pass]) + " of " + std::to_string(captured[pass]) + " captured bytes, expected exactly the " + std::to_string(expectedPages) + " pages that differ from the snapshot (" + std::to_string(heldPages) + " pages hold GPU owners, " + std::to_string(heldMatching) + " of them unchanged)");
            check(retiredDepth[pass] != 0, "pass " + std::to_string(pass + 1) + " retired no native depth owner although the earlier pass left samples only on the GPU");
        }
    };
    if (faultsOnly) {
        for (const auto& [fault, expected] : {std::pair<std::string, std::string>{"owners", "survived the reset"}, {"omit", "survived the reset"}, {"bytes", "differs from the captured contents"}, {"remap", "mapped or unmapped during the reset"}}) {
            const auto faultLog = capture / ("multisample depth fault " + fault + ".log");
#ifdef _WIN32
            _putenv_s("APS5_REPLAY_RESET_FAULT_FOR_TEST", fault.c_str());
#else
            setenv("APS5_REPLAY_RESET_FAULT_FOR_TEST", fault.c_str(), 1);
#endif
            auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict --verify-reset --repeat 2 > \"" + (capture / "multisample depth fault.json").string() + "\" 2> \"" + faultLog.string() + "\"";
#ifdef _WIN32
            command = "\"" + command + "\"";
#endif
            const auto code = std::system(command.c_str());
#ifdef _WIN32
            _putenv_s("APS5_REPLAY_RESET_FAULT_FOR_TEST", "");
#else
            unsetenv("APS5_REPLAY_RESET_FAULT_FOR_TEST");
#endif
            const auto errors = readFile(faultLog);
            const std::string text(reinterpret_cast<const char*>(errors.data()), errors.size());
            check(code != 0 && text.find(expected) != std::string::npos, "--verify-reset accepted a reset made faulty by " + fault + " (exit " + std::to_string(code) + "): " + text);
        }
        return;
    }
    replay(1);
    replay(2);
    replay(3);
#ifdef __linux__
    const auto refusedLog = capture / "multisample depth unwatched.log";
    const auto refused = std::system(("APS5_NO_WRITE_WATCH=1 \"" + tool.string() + "\" \"" + capture.string() + "\" --strict > /dev/null 2> \"" + refusedLog.string() + "\"").c_str());
    const auto refusal = readFile(refusedLog);
    check(refused != 0 && std::string(reinterpret_cast<const char*>(refusal.data()), refusal.size()).find("write watch does not cover") != std::string::npos, "the replay accepted a watched range without the guest write watch");
#endif
}

void testMultisampleDepthPasses(const std::filesystem::path& tool) {
    testMultisampleDepth(tool, false);
}

void testMultisampleDepthFaults(const std::filesystem::path& tool) {
    testMultisampleDepth(tool, true);
}

CommandBuffer commands(std::uint32_t* words) {
    return CommandBuffer{words, words + CommandBytes / sizeof(std::uint32_t), words, words + CommandBytes / sizeof(std::uint32_t), nullptr, nullptr, 0};
}

std::uint32_t* submitRewound(std::uint32_t* words, const std::function<void(CommandBuffer&)>& before, const std::function<void(CommandBuffer&)>& tail) {
    auto buffer = commands(words);
    before(buffer);
    auto* const control = sceAgcDcbRewind(&buffer, 0) + 1;
    tail(buffer);
    Packet packet{words, static_cast<std::uint32_t>(buffer.cursor_up - words), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "submission failed");
    return control;
}

void release(std::uint32_t* word) {
    std::atomic_ref<std::uint32_t>(*word).store(AgcDriver::Pm4::RewindValid, std::memory_order_release);
}

void writeDone(CommandBuffer& buffer, const std::uint32_t* label) {
    sceAgcDcbWriteData(&buffer, GraphicsMemory, 0, at(label), &Done, 1, 0, 1);
}

void releaseMem(CommandBuffer& buffer, const std::uint32_t* label) {
    const std::array<std::uint32_t, 8> words{0xc0064900u, 0x06200504u, 0x20000000u, static_cast<std::uint32_t>(at(label)), static_cast<std::uint32_t>(at(label) >> 32u), Done, 0u, 0u};
    std::memcpy(buffer.cursor_up, words.data(), sizeof(words));
    buffer.cursor_up += words.size();
}

void waitUntil(const std::function<bool()>& done, const char* message) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!done()) {
        check(std::chrono::steady_clock::now() < deadline, message);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool parkedOn(const volatile void* address) {
    std::array<AgcDriver::AwaitedWait, 8> waits{};
    const auto count = AgcDriverAwaitedWaits_nid_postfix(waits.data(), waits.size());
    return std::any_of(waits.begin(), waits.begin() + static_cast<std::ptrdiff_t>(count), [&](const auto& wait) { return wait.address == at(address); });
}

std::filesystem::path checkCapture(std::uint64_t inFlight) {
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const FrameCaptureReader reader(capture);
    check(!reader.Truncated(), "the capture is truncated");
    check(reader.Header().find("stopped") == std::string::npos, "the capture stopped: " + reader.Header());
    check(reader.Header().find("\"frames\":2") != std::string::npos, "the capture header does not record two frames: " + reader.Header());
    const bool parked = std::any_of(reader.Calls().begin(), reader.Calls().end(), [&](const auto& call) { return call.kind == FrameCallKind::Memory && call.accepted - call.completed == inFlight; });
    check(parked, "no memory delta was read while " + std::to_string(inFlight) + " submissions waited for the CPU");
    return capture;
}

std::vector<std::byte> replayed(const std::filesystem::path& tool, const std::filesystem::path& capture, const void* address, std::size_t bytes, const std::string& options = "") {
    const auto dump = capture / "dump.bin";
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict" + options + " --dump " + std::to_string(at(address)) + ":" + std::to_string(bytes) + ":\"" + dump.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const auto code = std::system(command.c_str());
    check(code == 0, "agc_frame_replay exited with " + std::to_string(code));
    return readFile(dump);
}

std::vector<std::byte> contentsAtFirstSubmit(const FrameCaptureReader& reader, std::uint64_t address, std::size_t bytes) {
    auto result = snapshotOf(reader, address, bytes);
    bool started = false;
    for (const auto& call : reader.Calls()) {
        started = started || call.kind == FrameCallKind::FrameStart;
        if (started && call.kind == FrameCallKind::Submit) break;
        if (call.kind != FrameCallKind::Memory) continue;
        for (const auto& chunk : reader.Chunks()) {
            if (chunk.kind != FrameMemoryKind::Delta || chunk.group != call.values.at(0) || chunk.address + chunk.bytes <= address || address + bytes <= chunk.address) continue;
            const auto piece = reader.Read(chunk);
            const auto first = std::max(chunk.address, address);
            const auto last = std::min(chunk.address + chunk.bytes, address + bytes);
            std::memcpy(result.data() + (first - address), piece.data() + (first - chunk.address), static_cast<std::size_t>(last - first));
        }
    }
    return result;
}

template <typename Texel>
std::ptrdiff_t countTexels(const std::vector<std::byte>& bytes, Texel value) {
    std::vector<Texel> texels(bytes.size() / sizeof(Texel));
    std::memcpy(texels.data(), bytes.data(), texels.size() * sizeof(Texel));
    return std::count(texels.begin(), texels.end(), value);
}

void testDepthDrawnBeforeCapture(const std::filesystem::path& tool, bool sixteenBits) {
    constexpr std::size_t StencilOffset = 2 * HtileOffset;
    constexpr std::size_t Bytes = CopyTexels * sizeof(float);
    constexpr std::uint8_t DrawnStencil = 0x5a;
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    const auto planes = allocate();
    auto* const target = reinterpret_cast<float*>(layout.source);
    std::fill(target, target + CopyTexels, Untouched);
    auto* const shaders = reinterpret_cast<std::byte*>(layout.secondCommands);
    const auto* const vertex = registerShader(shaders, DepthVertexCode, 2);
    const auto* const pixel = registerShader(shaders + 1024, DepthPixelCode, 1);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    const auto submit = [&](std::uint32_t* words, bool depthCopy) {
        const auto stencil = at(planes.base + StencilOffset);
        std::vector<std::pair<std::uint32_t, std::uint32_t>> changed;
        if (sixteenBits) {
            changed = {{0x010, 1u | (24u << 4u) | (1u << 20u) | (1u << 29u)}, {0x000, 0u}};
            if (depthCopy) changed.emplace_back(0x200, 0x22u);
        } else {
            changed = {{0x011, 0x20000181u}, {0x013, static_cast<std::uint32_t>(stencil >> 8u)}, {0x015, static_cast<std::uint32_t>(stencil >> 8u)}, {0x01b, static_cast<std::uint32_t>(stencil >> 40u)}, {0x01d, static_cast<std::uint32_t>(stencil >> 40u)}, {0x10b, 3u << 4u}, {0x10c, 0x01ffff00u | DrawnStencil}};
            if (!depthCopy) changed.emplace_back(0x200, 0x777u);
        }
        std::vector<std::uint32_t> commands;
        appendDepthDraw(commands, vertex, pixel, target, at(planes.base), at(planes.base + HtileOffset), depthCopy, 0, 0, changed);
        std::copy(commands.begin(), commands.end(), words);
        Packet packet{words, static_cast<std::uint32_t>(commands.size()), 0, {}};
        check(sceAgcDriverSubmitDcb(&packet) == 0, depthCopy ? "the recorded draw was not submitted" : "the depth draw was not submitted");
    };
    submit(layout.firstCommands, false);
    AgcDriverWaitIdle_nid_postfix();
    flip();
    submit(layout.firstCommands + CommandBytes / 2 / sizeof(std::uint32_t), true);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    for (const auto offset : {std::size_t{0}, StencilOffset}) {
        std::vector<std::byte> plane(HtileOffset);
        AgcDriver::GuestMemory::ReadCommittedUnsynced(at(planes.base + offset), plane);
        check(AgcDriver::AllZero(plane), "the recorder changed the title's memory under a depth or stencil plane");
    }
    AgcDriver::GuestMemory::FlushGpuWrites(at(target), Bytes);
    const auto covered = std::count(target, target + CopyTexels, sixteenBits ? 1.0f : DrawnDepth);
    const std::vector<std::byte> live(reinterpret_cast<const std::byte*>(target), reinterpret_cast<const std::byte*>(target) + Bytes);
    if (covered == 0 || covered == CopyTexels) {
        std::size_t held = 0;
        AgcDriver::Graphics::ReadHostDepthPlanes([&](std::uint64_t address, std::span<const std::byte> bytes) {
            const std::vector<std::byte> plane(bytes.begin(), bytes.end());
            if (address == at(planes.base)) held += sixteenBits ? countTexels(plane, static_cast<std::uint16_t>(std::lrint(DrawnDepth * 65535.0f))) : countTexels(plane, DrawnDepth);
        });
        throw std::runtime_error("the depth copy read " + std::to_string(covered) + " drawn and " + std::to_string(std::count(target, target + CopyTexels, ClearedDepth)) + " cleared texels and left " + std::to_string(std::count(target, target + CopyTexels, Untouched)) + " unwritten, expected an edge through the target; the host's depth image holds " + std::to_string(held) + " drawn texels that memory does not");
    }
    AgcDriverShutdown_nid_postfix();

    const auto verify = [&](const std::vector<std::byte>& depth, const std::vector<std::byte>& stencil, const std::string& where) {
        const auto texels = sixteenBits ? countTexels(depth, static_cast<std::uint16_t>(std::lrint(DrawnDepth * 65535.0f))) : countTexels(depth, DrawnDepth);
        check(texels == covered, where + " holds " + std::to_string(texels) + " of the " + std::to_string(covered) + " depth texels drawn before the capture");
        if (sixteenBits) return;
        const auto references = countTexels(stencil, DrawnStencil);
        check(references == covered, where + " holds " + std::to_string(references) + " of the " + std::to_string(covered) + " stencil texels drawn before the capture");
    };
    const FrameCaptureReader reader(capture);
    verify(contentsAtFirstSubmit(reader, at(planes.base), HtileOffset), contentsAtFirstSubmit(reader, at(planes.base + StencilOffset), HtileOffset), "the capture");
    const auto recorded = std::string("\"depth_planes\":") + (sixteenBits ? "1" : "2") + ",";
    check(reader.Header().find(recorded) != std::string::npos && reader.Header().find("\"depth_planes_left\":0") != std::string::npos, "the capture header does not count the depth planes: " + reader.Header());

    const auto replay = replayed(tool, capture, planes.base, StencilOffset + HtileOffset, " --verify-reset --repeat 2");
    check(replay.size() == StencilOffset + HtileOffset, "the replay dumped " + std::to_string(replay.size()) + " bytes of the depth planes");
    const auto part = [&](std::size_t offset) { return std::vector<std::byte>(replay.begin() + static_cast<std::ptrdiff_t>(offset), replay.begin() + static_cast<std::ptrdiff_t>(offset + HtileOffset)); };
    verify(part(0), part(StencilOffset), "the replay's memory");
    for (const auto* const passes : {"", " --verify-reset --repeat 2"}) {
        const auto drawn = replayed(tool, capture, layout.source, Bytes, passes);
        check(drawn == live, std::string("the replayed draw") + passes + " does not read the depth drawn before the capture: " + std::to_string(sixteenBits ? countTexels(drawn, 1.0f) : countTexels(drawn, DrawnDepth)) + " of " + std::to_string(covered) + " texels");
    }
    const auto without = replayed(tool, capture, layout.source, Bytes, " --no-depth-planes");
    check((sixteenBits ? countTexels(without, 1.0f) : countTexels(without, DrawnDepth)) == 0, "the replay without the recorded planes still reads the depth drawn before the capture");
}

void testCaptureStoppedByFailure(const std::filesystem::path& tool, bool terminated) {
    const auto layout = allocate();
    const auto copied = pattern(9);
    std::memcpy(layout.source, copied.data(), copied.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    copyFrame(layout.firstCommands, layout, layout.firstTarget);
    AgcDriverWaitIdle_nid_postfix();
    if (terminated) LibcRunFailureReports_nid_no_patch();
    else AgcDriverReportFailure_nid_postfix(std::make_exception_ptr(std::runtime_error(CaptureFailure)));

    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    check(std::filesystem::exists(capture / "capture.json"), "the capture stopped by a failure has no metadata");
    const FrameCaptureReader reader(capture);
    const std::string reason = terminated ? "stopped: the process terminated" : std::string("stopped: driver failure: ") + CaptureFailure;
    check(!reader.Truncated(), "the capture stopped by a failure is truncated");
    check(reader.Header().find(reason) != std::string::npos, "the capture header does not give the stop reason: " + reader.Header());
    check(std::ranges::any_of(reader.Calls(), [](const auto& call) { return call.kind == FrameCallKind::Submit; }), "the submission before the failure was not flushed to the capture");
    check(replayed(tool, capture, layout.firstTarget, DataBytes) == copied, "the replay of the stopped capture did not run the recorded copy");
}

void testStoreAfterGatedCopy(const std::filesystem::path& tool) {
    const auto layout = allocate();
    const auto copied = pattern(7);
    const auto stored = pattern(211);
    std::memcpy(layout.source, copied.data(), copied.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const gate = layout.label + 1;
    auto* const control = submitRewound(layout.firstCommands, [&](CommandBuffer& buffer) {
        sceAgcDcbWaitRegMem(&buffer, 0, 3, 0, 0, gate, Done, 0xffffffffu, 0);
        sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, at(layout.firstTarget), DmaMemory, 0, at(layout.source), DataBytes, 0, 1, 0);
    }, [&](CommandBuffer& buffer) { writeDone(buffer, layout.label); });
    std::atomic_ref<std::uint32_t>(*gate).store(Done, std::memory_order_release);
    waitUntil([&] { return equal(layout.firstTarget, copied); }, "the copy before the REWIND did not land");
    std::memcpy(layout.firstTarget, stored.data(), stored.size());
    flip();
    release(control);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(*layout.label == Done && equal(layout.firstTarget, stored), "the driver did not run the tail after the CPU store");
    check(replayed(tool, checkCapture(1), layout.firstTarget, DataBytes) == stored, "the replay applied the CPU store before the copy that preceded it");
}

void testCopyInFlightAtDelta(const std::filesystem::path& tool) {
    constexpr std::size_t CopyBytes = 128u << 20;
    constexpr std::size_t ChunkBytes = CopyBytes / 8;
    constexpr std::size_t Stored = 64;
    const auto layout = allocate();
    const auto big = allocate(2 * CopyBytes);
    auto* const source = big.base;
    auto* const target = big.base + CopyBytes;
    for (std::size_t index = 0; index < CopyBytes; ++index) source[index] = static_cast<std::byte>((index * 13 + 5) & 0xff);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const control = submitRewound(layout.firstCommands, [&](CommandBuffer& buffer) {
        for (std::size_t offset = 0; offset < CopyBytes - Stored; offset += ChunkBytes) {
            const auto bytes = std::min(ChunkBytes, CopyBytes - Stored - offset);
            sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, at(target + Stored + offset), DmaMemory, 0, at(source + offset), bytes, 0, 1, 0);
        }
    }, [&](CommandBuffer& buffer) { writeDone(buffer, layout.label); });
    std::memset(target, 0x5a, Stored);
    const auto gpuWaits = AgcDriver::Graphics::Recorder::ThreadHookWaits();
    flip();
    const bool inFlight = AgcDriver::Graphics::Recorder::ThreadHookWaits() > gpuWaits;
    release(control);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    std::vector<std::byte> expected(DataBytes, std::byte{0x5a});
    std::memcpy(expected.data() + Stored, source, DataBytes - Stored);
    check(equal(target, expected), "the driver did not run the copy beside the CPU store");
    check(replayed(tool, checkCapture(1), target, DataBytes) == expected, "the memory delta was read before the copy that preceded the REWIND landed");
    if (!inFlight) throw Inconclusive("the GPU copy finished before the memory delta was read");
}

void testComputeWaitBehindRewind(const std::filesystem::path& tool) {
    constexpr std::uint32_t ComputeQueue = 0x20;
    const auto layout = allocate();
    const auto stored = pattern(99);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const released = layout.label + 1;
    auto* const control = submitRewound(layout.firstCommands, [](CommandBuffer&) {}, [&](CommandBuffer& buffer) { writeDone(buffer, released); });
    auto compute = commands(layout.secondCommands);
    sceAgcAcbWaitRegMem(&compute, 0, 3, 0, released, Done, 0xffffffffu, 0);
    sceAgcAcbWriteData(&compute, ComputeMemory, 0, at(layout.label), &Done, 1, 0, 1);
    Packet packet{layout.secondCommands, static_cast<std::uint32_t>(compute.cursor_up - layout.secondCommands), 0, {}};
    check(sceAgcDriverSubmitAcb(ComputeQueue, &packet) == 0, "compute submission failed");
    std::memcpy(layout.source, stored.data(), stored.size());
    flip();
    release(control);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(*layout.label == Done, "the compute queue did not pass its wait");
    const auto capture = checkCapture(2);
    check(replayed(tool, capture, layout.label, 4) == std::vector<std::byte>{std::byte{Done}, std::byte{0}, std::byte{0}, std::byte{0}}, "the replay did not run the compute queue past its wait");
}

void testLabelFromLaterSubmission(const std::filesystem::path& tool) {
    constexpr std::uint32_t ComputeQueue = 0x20;
    const auto layout = allocate();
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const awaited = layout.label + 1;
    auto compute = commands(layout.secondCommands);
    sceAgcAcbWaitRegMem(&compute, 0, 3, 0, awaited, Done, 0xffffffffu, 0);
    sceAgcAcbWriteData(&compute, ComputeMemory, 0, at(layout.label), &Done, 1, 0, 1);
    Packet consumer{layout.secondCommands, static_cast<std::uint32_t>(compute.cursor_up - layout.secondCommands), 0, {}};
    check(sceAgcDriverSubmitAcb(ComputeQueue, &consumer) == 0, "compute submission failed");
    waitUntil([&] { return parkedOn(awaited); }, "the compute wait never reached the awaited-wait registry");
    *layout.source = std::byte{0x77};
    auto graphics = commands(layout.firstCommands);
    writeDone(graphics, awaited);
    Packet producer{layout.firstCommands, static_cast<std::uint32_t>(graphics.cursor_up - layout.firstCommands), 0, {}};
    const auto began = std::chrono::steady_clock::now();
    check(sceAgcDriverSubmitDcb(&producer) == 0, "graphics submission failed");
    const auto submitted = std::chrono::steady_clock::now() - began;
    check(submitted < std::chrono::seconds(2), "the producer submission waited " + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(submitted).count()) + " ms for the capture");
    waitUntil([&] { return std::atomic_ref<std::uint32_t>(*layout.label).load() == Done; }, "the compute queue did not pass its wait");
    flip();
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(replayed(tool, checkCapture(1), layout.label, 4) == std::vector<std::byte>{std::byte{Done}, std::byte{0}, std::byte{0}, std::byte{0}}, "the replay did not run the compute queue past the label the later submission wrote");
}

void testReplayEndedEarly(const std::filesystem::path& tool) {
    constexpr std::uint64_t PixelFormat = 0x8000000000000000ull;
    constexpr std::uint8_t Filled = 0x5a;
    const auto layout = allocate();
    auto* const source = layout.base + BlockBytes / 2;
    const auto first = pattern(17);
    const auto second = pattern(140);
    std::memcpy(layout.source, first.data(), first.size());
    std::memcpy(source, second.data(), second.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    copyFrame(layout.firstCommands, layout, layout.firstTarget);
    AgcDriverWaitIdle_nid_postfix();
    check(equal(layout.firstTarget, first), "the driver did not run the first frame's copy");
    flip();
    AgcDriver::FrameRecorder::Active()->PresentBuffer({at(layout.firstTarget), PixelFormat, 32, 32, 1, 32, 0, 0, 4096});
    auto* const gate = layout.label + 1;
    auto buffer = commands(layout.secondCommands);
    sceAgcDcbWaitRegMem(&buffer, 0, 3, 0, 0, gate, Done, 0xffffffffu, 0);
    sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, at(layout.firstTarget), DmaMemory, 0, at(source), DataBytes, 0, 1, 0);
    Packet gated{layout.secondCommands, static_cast<std::uint32_t>(buffer.cursor_up - layout.secondCommands), 0, {}};
    check(sceAgcDriverSubmitDcb(&gated) == 0, "the second frame was not submitted");
    waitUntil([&] { return parkedOn(gate); }, "the second frame never reached its wait");
    std::atomic_ref<std::uint32_t>(*gate).store(Done);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(equal(layout.firstTarget, second), "the driver did not run the second frame's copy");

    const auto capture = checkCapture(0);
    std::vector<std::uint64_t> work;
    for (const auto& call : FrameCaptureReader(capture).Calls()) {
        if (call.kind == FrameCallKind::Submit || call.kind == FrameCallKind::Flip) work.push_back(call.ordinal);
    }
    check(work.size() == 4, "the capture holds " + std::to_string(work.size()) + " submissions and flips, expected 4");
    const auto pictures = capture / "pictures";
    std::string report;
    const auto run = [&](const std::string& options) {
        std::filesystem::remove_all(pictures);
        const auto file = capture / "report.json";
        const auto target = replayed(tool, capture, layout.firstTarget, DataBytes, options + " --frames \"" + pictures.string() + "\" > \"" + file.string() + "\"");
        const auto bytes = readFile(file);
        report.assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        return target;
    };
    const auto replay = [&](const std::string& options, const std::vector<std::byte>& expected, std::initializer_list<std::string> parts) {
        check(run(options) == expected, "the replay with" + options + " left other bytes in the copies' target: " + report);
        for (const auto& part : parts) check(report.find(part) != std::string::npos, "the replay with" + options + " did not report " + part + ": " + report);
    };
    const auto until = [&](std::size_t index) { return " --until " + std::to_string(work[index]); };
    const std::string wholeReplay = "\"unfinished\":0,\"frames_compared\":1,\"pixels_identical\":1.000000,";
    const std::string partOfReplay = "\"unfinished\":0,\"frames_compared\":0,";
    for (const auto& options : {std::string(), until(3)}) {
        replay(options, second, {"{\"frames\":2,", wholeReplay});
        check(report.find("ended_before") == std::string::npos && std::filesystem::exists(pictures / "reference-0.bmp"), "the replay with" + options + " did not run to the end: " + report);
    }
    const auto lastPicture = readFile(pictures / "reference-0.bmp");
    replay(until(1), first, {"{\"frames\":1,", partOfReplay, "\"ended_before\":" + std::to_string(work[1] + 1) + "}"});
    check(std::filesystem::exists(pictures / "replay-0.bmp") && !std::filesystem::exists(pictures / "reference-0.bmp"), "a replay until the first frame's flip did not write the replayed display buffer alone");
    const auto firstPicture = readFile(pictures / "replay-0.bmp");
    replay(until(1) + " --repeat 2 --verify-reset", first, {"{\"frames\":1,", partOfReplay});
    replay(until(2), second, {"{\"frames\":1,", "\"of_them_synthesized\":1,", partOfReplay});
    const auto distance = [](const std::vector<std::byte>& left, const std::vector<std::byte>& right) {
        std::uint64_t sum = 0;
        for (std::size_t index = 0; index < DataBytes; ++index) sum += index % 4 == 3 ? 0 : static_cast<std::uint64_t>(std::abs(static_cast<int>(left[index]) - static_cast<int>(right[index])));
        char text[32];
        std::snprintf(text, sizeof(text), "%.3f", static_cast<double>(sum) / static_cast<double>(DataBytes / 4 * 3));
        return std::string(text);
    };
    const auto recording = [&](const std::string& name) { return " --passes \"" + (capture / name).string() + "\""; };
    const std::vector<std::byte> black(DataBytes);
    const auto change = distance(second, first);
    replay(recording("passes"), second, {"{\"frames\":2,", wholeReplay, "\"pictures\":[{\"flip\":1,\"buffer\":0,\"mean\":" + distance(first, black) + ",\"from_first\":0.000,\"from_previous\":null},{\"flip\":2,\"buffer\":0,\"mean\":" + distance(second, black) + ",\"from_first\":" + change + ",\"from_previous\":" + change + "}]}"});
    check(std::filesystem::exists(pictures / "flip-0-0.bmp") && readFile(pictures / "flip-1-0.bmp") == firstPicture && readFile(pictures / "flip-2-0.bmp") == lastPicture, "a recording replay did not write the picture that each flip shows");
    static_cast<void>(run(recording("passes of one frame") + " --pass-frames 1"));
    check(report.find("{\"frames\":1,") != std::string::npos && report.find("\"ended_before\":") != std::string::npos && std::filesystem::exists(pictures / "flip-1-0.bmp") && !std::filesystem::exists(pictures / "flip-2-0.bmp"), "--pass-frames 1 did not end the replay after the first flip: " + report);
    replay(recording("replay in one pass") + " --pass-size replay", second, {wholeReplay});
    check(report.find("\"pictures\"") == std::string::npos, "a replay recorded as one pass reported pictures of its flips: " + report);
    const auto fill = " --fill " + std::to_string(at(source)) + ":" + std::to_string(DataBytes) + ":";
    replay(fill + std::to_string(Filled), std::vector<std::byte>(DataBytes, std::byte{Filled}), {"{\"frames\":2,", "\"frames_compared\":1,\"pixels_identical\":0.0"});

    for (const auto& options : {std::string(" --until"), std::string(" --until 0x10"), std::string(" --until -1"), fill, fill + "256", fill + "1x", " --fill " + std::to_string(at(source)) + ":0:1", fill + "1 --repeat 2", std::string(" --fill 1:1:1")}) {
        auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\"" + options + " 2> \"" + (capture / "refused.log").string() + "\"";
#ifdef _WIN32
        command = "\"" + command + "\"";
        const auto code = std::system(command.c_str());
#else
        const auto status = std::system(command.c_str());
        const auto code = status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
        check(code == 2, "agc_frame_replay" + options + " exited with " + std::to_string(code) + ", expected 2");
    }
}

void testReleaseDuringDelta(const std::filesystem::path& tool) {
    constexpr std::size_t BulkBytes = 256u << 20;
    const auto layout = allocate();
    const auto bulk = allocate(BulkBytes);
    auto* const target = bulk.base + BulkBytes - DataBytes;
    const auto copied = pattern(173);
    const auto stored = pattern(31);
    std::memcpy(layout.source, copied.data(), copied.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const gate = layout.label + 1;
    auto* const control = submitRewound(layout.firstCommands, [&](CommandBuffer& buffer) {
        sceAgcDcbWaitRegMem(&buffer, 0, 3, 0, 0, gate, Done, 0xffffffffu, 0);
        sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, at(target), DmaMemory, 0, at(layout.source), DataBytes, 0, 1, 0);
    }, [&](CommandBuffer& buffer) { writeDone(buffer, layout.label); });
    for (std::size_t offset = 0; offset + DataBytes < BulkBytes; offset += 2 * DataBytes) std::memset(bulk.base + offset, 0x6b, DataBytes);
    std::memcpy(target, stored.data(), stored.size());
    bool held = false;
    std::thread opener([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!(held = parkedOn(gate) && AgcDriverSettledHeld_nid_postfix()) && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        std::atomic_ref<std::uint32_t>(*gate).store(Done, std::memory_order_release);
    });
    flip();
    opener.join();
    check(held, "the recorder never held the queue parked on its gate while it read the memory delta");
    release(control);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(*layout.label == Done && equal(target, copied), "the driver did not run the copy after the gate opened");
    const auto capture = checkCapture(1);
    const FrameCaptureReader reader(capture);
    const auto parked = std::find_if(reader.Calls().begin(), reader.Calls().end(), [](const auto& call) { return call.kind == FrameCallKind::Memory && call.completed < call.accepted; });
    const auto chunk = std::find_if(reader.Chunks().begin(), reader.Chunks().end(), [&](const auto& chunk) { return chunk.kind == FrameMemoryKind::Delta && chunk.group == parked->values[0] && chunk.address <= at(target) && at(target) < chunk.address + chunk.bytes; });
    check(chunk != reader.Chunks().end(), "the parked memory delta does not hold the CPU store");
    const auto bytes = reader.Read(*chunk);
    check(std::equal(stored.begin(), stored.end(), bytes.begin() + static_cast<std::ptrdiff_t>(at(target) - chunk->address)), "the memory delta read while the queue waited on its gate holds the copy the queue made after the gate opened");
    check(replayed(tool, capture, target, DataBytes) == copied, "the replay did not run the copy after the gate");
}

void testFilledRewindTail(const std::filesystem::path& tool) {
    const auto layout = allocate();
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    auto called = commands(layout.secondCommands);
    writeDone(called, layout.label);
    auto* const gate = layout.label + 1;
    const auto build = [&](const std::uint32_t* target, std::uint32_t words) {
        auto buffer = commands(layout.firstCommands);
        sceAgcDcbWaitRegMem(&buffer, 0, 3, 0, 0, gate, Done, 0xffffffffu, 0);
        auto* const control = sceAgcDcbRewind(&buffer, 0) + 1;
        sceAgcDcbJump(&buffer, 0, 0, target, words);
        return std::pair{control, Packet{layout.firstCommands, static_cast<std::uint32_t>(buffer.cursor_up - layout.firstCommands), 0, {}}};
    };
    auto [control, packet] = build(nullptr, 0);

    flip();
    check(sceAgcDriverSubmitDcb(&packet) == 0, "submission failed");
    waitUntil([&] { return parkedOn(gate); }, "the queue did not wait at the gate before the REWIND");
    build(layout.secondCommands, static_cast<std::uint32_t>(called.cursor_up - layout.secondCommands));
    release(control);
    std::atomic_ref<std::uint32_t>(*gate).store(Done, std::memory_order_release);
    waitUntil([&] { return std::atomic_ref<std::uint32_t>(*layout.label).load() == Done; }, "the filled REWIND tail did not run");
    AgcDriverWaitIdle_nid_postfix();
    flip();
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(replayed(tool, checkCapture(0), layout.label, 4) == std::vector<std::byte>{std::byte{Done}, std::byte{0}, std::byte{0}, std::byte{0}}, "the replay did not run the REWIND tail the title filled in the delta that released it");
}

void testRewindFilledAcrossChunks(const std::filesystem::path& tool) {
    constexpr std::size_t BulkBytes = 64u << 20;
    const auto layout = allocate();
    const auto bulk = allocate(BulkBytes);
    const auto jumped = allocate();
    check(at(layout.base) < at(bulk.base) && at(bulk.base) < at(jumped.base), "the guest allocations do not ascend");
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    auto called = commands(layout.secondCommands);
    writeDone(called, layout.label);
    const auto words = static_cast<std::uint32_t>(called.cursor_up - layout.secondCommands);
    auto buffer = commands(layout.firstCommands);
    auto* const control = sceAgcDcbRewind(&buffer, 0) + 1;
    sceAgcDcbJump(&buffer, 0, 0, jumped.firstCommands, words);
    Packet packet{layout.firstCommands, static_cast<std::uint32_t>(buffer.cursor_up - layout.firstCommands), 0, {}};

    flip();
    check(sceAgcDriverSubmitDcb(&packet) == 0, "submission failed");
    waitUntil([&] { return parkedOn(control); }, "the queue did not park at the unreleased REWIND");
    std::memcpy(jumped.firstCommands, layout.secondCommands, words * sizeof(std::uint32_t));
    for (std::size_t offset = 0; offset < BulkBytes; offset += 4096) bulk.base[offset] = std::byte{1};
    release(control);
    waitUntil([&] { return std::atomic_ref<std::uint32_t>(*layout.label).load() == Done; }, "the REWIND tail did not run");
    flip();
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(replayed(tool, checkCapture(1), layout.label, 4) == std::vector<std::byte>{std::byte{Done}, std::byte{0}, std::byte{0}, std::byte{0}}, "the replay resumed the REWIND before the delta restored the buffer its tail jumps to");
}

void testFenceReused(const std::filesystem::path& tool) {
    const auto layout = allocate();
    const auto copied = pattern(53);
    std::memcpy(layout.source, copied.data(), copied.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    auto* const fence = layout.label + 1;
    const auto gatedCopy = [&](std::uint32_t* words, std::byte* target, std::uint32_t* label) {
        auto buffer = commands(words);
        sceAgcDcbWaitRegMem(&buffer, 0, 3, 0, 0, fence, Done, 0xffffffffu, 0);
        sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, at(target), DmaMemory, 0, at(layout.source), DataBytes, 0, 1, 0);
        writeDone(buffer, label);
        Packet packet{words, static_cast<std::uint32_t>(buffer.cursor_up - words), 0, {}};
        check(sceAgcDriverSubmitDcb(&packet) == 0, "graphics submission failed");
        std::atomic_ref<std::uint32_t>(*fence).store(Done, std::memory_order_release);
        waitUntil([&] { return std::atomic_ref<std::uint32_t>(*label).load(std::memory_order_acquire) == Done; }, "the driver did not run the copy behind the fence");
        std::atomic_ref<std::uint32_t>(*fence).store(0, std::memory_order_release);
    };

    flip();
    gatedCopy(layout.firstCommands, layout.firstTarget, layout.label);
    flip();
    gatedCopy(layout.secondCommands, layout.secondTarget, layout.label + 2);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(replayed(tool, checkCapture(0), layout.firstTarget, 2 * DataBytes) == [&] {
        auto both = copied;
        both.insert(both.end(), copied.begin(), copied.end());
        return both;
    }(), "the replay did not run both copies behind the fence the title released and re-armed between recorded calls");
}

void testRegisteredRangeBoundaries(const std::filesystem::path& tool) {
    const auto layout = allocate(2 * BlockBytes, BlockBytes);
    auto* const otherTarget = layout.base + BlockBytes + DataBytes;
    const auto expected = pattern(43);
    std::memcpy(layout.source, expected.data(), expected.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    copyFrame(layout.firstCommands, layout, otherTarget);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    auto back = layout;
    back.source = otherTarget;
    copyFrame(layout.secondCommands, back, layout.firstTarget);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(equal(layout.firstTarget, expected) && equal(otherTarget, expected), "the driver did not copy across the registered boundary in both directions");

    const auto capture = checkCapture(0);
    const FrameCaptureReader reader(capture);
    const auto boundary = at(layout.base + BlockBytes);
    const auto recorded = [&](std::uint64_t address) {
        return std::any_of(reader.Chunks().begin(), reader.Chunks().end(), [&](const auto& chunk) {
            return chunk.kind == FrameMemoryKind::Range && chunk.address == address && chunk.bytes == BlockBytes;
        });
    };
    check(recorded(at(layout.base)) && recorded(boundary), "the capture merged adjacent registered ranges with identical access and protection");
    const auto dumped = replayed(tool, capture, layout.base, 2 * BlockBytes);
    check(dumped.size() == 2 * BlockBytes, "the replay dump has the wrong size");
    check(std::equal(expected.begin(), expected.end(), dumped.begin() + (layout.firstTarget - layout.base)) &&
              std::equal(expected.begin(), expected.end(), dumped.begin() + (otherTarget - layout.base)),
          "the replay did not preserve copies across the registered boundary in both directions");
}

void testGpuOnlyRange(const std::filesystem::path& tool) {
    const auto layout = allocate();
    const auto gpuOnly = allocate(BlockBytes, 0, false);
    const auto expected = pattern(61);
    std::memcpy(gpuOnly.source, expected.data(), expected.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    copy(layout.firstCommands, CommandBytes, gpuOnly.source, layout.firstTarget, layout.label);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(equal(layout.firstTarget, expected), "the driver did not copy out of the GPU-only range");

    const auto capture = checkCapture(0);
    const FrameCaptureReader reader(capture);
    const bool recorded = std::any_of(reader.Chunks().begin(), reader.Chunks().end(), [&](const auto& chunk) {
        return chunk.kind == FrameMemoryKind::Range && chunk.address <= at(gpuOnly.base) && at(gpuOnly.base) + BlockBytes <= chunk.address + chunk.bytes &&
               (chunk.access & AgcDriver::FrameRangeAccess::Gpu) != 0 && (chunk.access & AgcDriver::FrameRangeAccess::Readable) == 0;
    });
    check(recorded, "the capture left out the GPU-only range or recorded it as readable by the CPU");
    std::memset(layout.firstTarget, 0, DataBytes);
    const auto dumped = replayed(tool, capture, layout.firstTarget, DataBytes);
    check(dumped == expected, "the replay did not copy the GPU-only range's bytes");
}

void testMapperWindowRange(const std::filesystem::path& tool) {
    const auto layout = allocate();
    const auto mapped = allocateInMapperWindow();
    const auto first = pattern(67);
    const auto second = pattern(149);
    std::memcpy(mapped.source, first.data(), first.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    copy(layout.firstCommands, CommandBytes, mapped.source, mapped.firstTarget, layout.label);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    std::memcpy(mapped.source, second.data(), second.size());
    copy(layout.secondCommands, CommandBytes, mapped.source, layout.firstTarget, layout.label);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(equal(mapped.firstTarget, first) && equal(layout.firstTarget, second), "the driver did not run the copies out of the mapper window");

    const auto capture = checkCapture(0);
    const FrameCaptureReader reader(capture);
    // The recorder may list the block as a host range (its pages are compared each delta); the replay
    // commits mapper window ranges inside its own window reservation either way.
    const bool captured = std::any_of(reader.Chunks().begin(), reader.Chunks().end(), [&](const auto& chunk) {
        return chunk.kind == FrameMemoryKind::Range && chunk.address <= at(mapped.base) && at(mapped.base) + BlockBytes <= chunk.address + chunk.bytes &&
               (chunk.access & AgcDriver::FrameRangeAccess::Gpu) != 0;
    });
    check(captured, "the capture left out the mapper window block or its GPU access");
    std::memset(layout.firstTarget, 0, DataBytes);
    check(replayed(tool, capture, mapped.firstTarget, DataBytes) == first, "the replay did not copy the mapper window block's captured bytes");
    check(replayed(tool, capture, layout.firstTarget, DataBytes) == second, "the replay did not apply the CPU store into the mapper window made during the capture");
}

alignas(256) constexpr std::array<std::uint32_t, 5> GlobalStoreCode{0x34020082u, 0x4a100081u, 0xdc708000u, 0x00000801u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 8> LoadedAddressStoreCode{0x34020083u, 0xdc348000u, 0x02000001u, 0xbf8c3f70u, 0x4a100081u, 0xdc700000u, 0x007d0802u, 0xbf810000u};

std::vector<std::byte> storeLanes(const Layout& layout, std::byte* target, std::span<const std::uint32_t> code = GlobalStoreCode, std::byte* addresses = nullptr, bool frames = true) {
    constexpr std::uint32_t Lanes = 32;
    std::vector<std::byte> expected(Lanes * 4u);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        const auto value = lane + 1u;
        std::memcpy(expected.data() + lane * 4u, &value, 4);
        if (addresses == nullptr) continue;
        const auto address = at(target) + lane * 4u;
        std::memcpy(addresses + lane * 8u, &address, 8);
    }
    const auto codeAddress = at(registerShader(reinterpret_cast<std::byte*>(layout.secondCommands), code, 0));
    const auto stored = at(target);
    const auto userData = addresses == nullptr ? stored : at(addresses);
    const std::array<std::uint32_t, 21> dispatch{
        0xc0027600u, 0x20cu, static_cast<std::uint32_t>(codeAddress >> 8u), static_cast<std::uint32_t>(codeAddress >> 40u),
        0xc0037600u, 0x207u, Lanes, 1u, 1u,
        0xc0017600u, 0x213u, 2u << 1u,
        0xc0027600u, 0x240u, static_cast<std::uint32_t>(userData), static_cast<std::uint32_t>(userData >> 32u),
        0xc0031500u, 1u, 1u, 1u, 0x8041u,
    };
    std::copy(dispatch.begin(), dispatch.end(), layout.firstCommands);
    auto buffer = commands(layout.firstCommands + dispatch.size());
    sceAgcDcbWriteData(&buffer, GraphicsMemory, 0, at(layout.label), &Done, 1, 0, 1);
    if (frames) flip();
    Packet packet{layout.firstCommands, static_cast<std::uint32_t>(buffer.cursor_up - layout.firstCommands), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "submission failed");
    if (frames) flip();
    AgcDriverWaitIdle_nid_postfix();
    if (frames) flip();
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::GuestMemory::FlushGpuWrites(stored, expected.size());
    return expected;
}

void testGpuWritableRange(const std::filesystem::path& tool) {
    const auto layout = allocate();
    const auto target = allocate(BlockBytes, 0, true, false);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    const auto expected = storeLanes(layout, target.firstTarget);
    check(equal(target.firstTarget, expected), "the compute shader did not store into the range only the GPU may write");

    const auto capture = checkCapture(0);
    const FrameCaptureReader reader(capture);
    const bool recorded = std::any_of(reader.Chunks().begin(), reader.Chunks().end(), [&](const auto& chunk) {
        return chunk.kind == FrameMemoryKind::Range && chunk.address <= at(target.base) && at(target.base) + BlockBytes <= chunk.address + chunk.bytes &&
               (chunk.access & AgcDriver::FrameRangeAccess::GpuWritable) != 0 && (chunk.access & AgcDriver::FrameRangeAccess::Writable) == 0;
    });
    check(recorded, "the capture did not record that only the GPU may write the range");
    check(replayed(tool, capture, target.firstTarget, expected.size()) == expected, "the replay did not store into the range only the GPU may write");
}

void testImportBudgetHeld(const std::filesystem::path& tool) {
    constexpr std::uint64_t Earlier = std::uint64_t{2} << 30u;
    constexpr std::uint64_t Budget = std::uint64_t{3} << 30u;
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    AgcDriverSetHostImportBudget_nid_postfix(Earlier);
    const auto before = allocate();
    const auto beforeTarget = allocate();
    const auto stored = storeLanes(before, beforeTarget.firstTarget, GlobalStoreCode, nullptr, false);
    check(equal(beforeTarget.firstTarget, stored), "the compute shader did not store its lanes before the frames");
    check(AgcDriverHostImportBudget_nid_postfix() == Earlier, "the driver does not report the import budget its imports were checked against");
    AgcDriverSetHostImportBudget_nid_postfix(Budget);
    check(AgcDriverHostImportBudget_nid_postfix() == Budget, "the driver reports the import budget from before the last one set, until an import is checked again");
    const auto layout = allocate();
    const auto target = allocate();
    const auto expected = storeLanes(layout, target.firstTarget);
    check(equal(target.firstTarget, expected), "the compute shader did not store its lanes");

    const auto capture = checkCapture(0);
    const FrameCaptureReader reader(capture);
    check(reader.Header().find("\"host_import_budget\":" + std::to_string(Budget)) != std::string::npos, "the capture did not record the title's host import budget");
    const auto json = capture / "replay.json";
    const auto log = capture / "replay.log";
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict > \"" + json.string() + "\" 2> \"" + log.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
    _putenv_s("APS5_ADDRESS_COPY_MAX_MIB", "4096");
#else
    setenv("APS5_ADDRESS_COPY_MAX_MIB", "4096", 1);
#endif
    const auto code = std::system(command.c_str());
#ifdef _WIN32
    _putenv_s("APS5_ADDRESS_COPY_MAX_MIB", "");
#else
    unsetenv("APS5_ADDRESS_COPY_MAX_MIB");
#endif
    check(code == 0, "agc_frame_replay exited with " + std::to_string(code));
    const auto logged = readFile(log);
    const std::string notes(reinterpret_cast<const char*>(logged.data()), logged.size());
    check(notes.find("[frame-replay] APS5_ADDRESS_COPY_MAX_MIB: the title ran with unset, this replay with \"4096\"") != std::string::npos, "the replay did not name a driver setting it runs with and the title did not: " + notes);
    check(notes.find("APS5_NO_PIPELINE_JOURNAL:") == std::string::npos, "the replay named a setting it shares with the title");
    const auto bytes = readFile(json);
    const std::string line(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    const auto expectedField = "\"host_import_budget_mib\":" + std::to_string(Budget >> 20u) + "}";
    check(line.find(expectedField) != std::string::npos, "the replay did not hold the captured host import budget: " + line);
}

void testSteadyStart(const std::filesystem::path& tool) {
    const auto layout = allocate();
    const auto expected = pattern(83);
    std::memcpy(layout.source, expected.data(), expected.size());
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    for (int frame = 0; frame < 3; ++frame) flip();
    copy(layout.firstCommands, CommandBytes, layout.source, layout.firstTarget, layout.label);
    flip();
    AgcDriverWaitIdle_nid_postfix();
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(equal(layout.firstTarget, expected), "the driver did not run the copy");
    const auto capture = checkCapture(0);
    const FrameCaptureReader reader(capture);
    check(reader.Header().find("\"start_boundary\":3,") != std::string::npos, "the capture did not start after the boundary that armed it and two steady frames: " + reader.Header());
    check(replayed(tool, capture, layout.firstTarget, DataBytes) == expected, "the replay did not run the copy recorded after the steady frames");
}

void testStoreReachCeiling(const std::filesystem::path& tool) {
    const auto layout = allocate();
    const auto target = allocate();
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    const auto expected = storeLanes(layout, target.firstTarget, LoadedAddressStoreCode, layout.source);
    check(equal(target.firstTarget, expected), "the compute shader did not store its lanes through the addresses it loaded");

    const auto capture = checkCapture(0);
    const auto dump = capture / "dump.bin";
    const auto log = capture / "ceiling.log";
#ifdef _WIN32
    _putenv_s("APS5_NARROW_STORE_REACH", "ceiling");
#else
    setenv("APS5_NARROW_STORE_REACH", "ceiling", 1);
#endif
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --strict --dump " + std::to_string(at(target.firstTarget)) + ":" + std::to_string(expected.size()) + ":\"" + dump.string() + "\" 2> \"" + log.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const auto code = std::system(command.c_str());
#ifdef _WIN32
    _putenv_s("APS5_NARROW_STORE_REACH", "");
#else
    unsetenv("APS5_NARROW_STORE_REACH");
#endif
    check(code == 0, "agc_frame_replay exited with " + std::to_string(code));
    const auto bytes = readFile(log);
    const std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    constexpr std::string_view Named = "[store-reach] ceiling (measurement only): the first address-storing use noted none of its ";
    const auto line = text.find(Named);
    check(line != std::string::npos, "the replay did not run the store-reach ceiling");
    check(text.compare(line + Named.size(), 2, "0 ") != 0, "the ceiling dropped no address-store reach: " + text.substr(line, text.find('\n', line) - line));
    check(readFile(dump) == expected, "the ceiling replay did not store the lanes");
}

void testQueueBusyPastPacing(const std::filesystem::path& tool) {
    constexpr std::uint32_t ComputeQueue = 0x20;
    constexpr std::size_t CopyBytes = 64u << 20;
    const auto layout = allocate();
    const auto big = allocate(2 * CopyBytes);
    const auto copied = pattern(29);
    std::memcpy(layout.source, copied.data(), copied.size());
    for (std::size_t index = 0; index < CopyBytes; ++index) big.base[index] = static_cast<std::byte>((index * 13 + 5) & 0xff);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const fence = layout.label + 1;
    auto graphics = commands(layout.firstCommands);
    sceAgcDcbWaitRegMem(&graphics, 0, 3, 0, 0, fence, Done, 0xffffffffu, 0);
    for (std::size_t offset = 0; offset < CopyBytes; offset += CopyBytes / 8) sceAgcDcbDmaData(&graphics, 0, DmaMemory, 0, at(big.base + CopyBytes + offset), DmaMemory, 0, at(big.base + offset), CopyBytes / 8, 0, 1, 0);
    sceAgcDcbDmaData(&graphics, 0, DmaMemory, 0, at(layout.secondTarget), DmaMemory, 0, at(layout.source), DataBytes, 0, 1, 0);
    releaseMem(graphics, layout.label);
    Packet producer{layout.firstCommands, static_cast<std::uint32_t>(graphics.cursor_up - layout.firstCommands), 0, {}};
    check(sceAgcDriverSubmitDcb(&producer) == 0, "graphics submission failed");
    auto compute = commands(layout.secondCommands);
    sceAgcAcbWaitRegMem(&compute, 0, 3, 0, layout.label, Done, 0xffffffffu, 0);
    sceAgcAcbDmaData(&compute, DmaMemory, 0, at(layout.firstTarget), DmaMemory, 0, at(layout.secondTarget), DataBytes, 0, 1);
    Packet consumer{layout.secondCommands, static_cast<std::uint32_t>(compute.cursor_up - layout.secondCommands), 0, {}};
    check(sceAgcDriverSubmitAcb(ComputeQueue, &consumer) == 0, "compute submission failed");
    std::atomic_ref<std::uint32_t>(*fence).store(Done, std::memory_order_release);
    AgcDriverWaitIdle_nid_postfix();
    check(equal(layout.firstTarget, copied), "the driver did not copy behind the label");
    flip();
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(replayed(tool, checkCapture(0), layout.firstTarget, DataBytes, " --pace-timeout-ms 1") == copied, "the replay gave up pacing or released the compute queue while the graphics queue was still copying");
}

void testRewindPageRestored(const std::filesystem::path& tool) {
    constexpr std::uint32_t ComputeQueue = 0x20;
    constexpr std::size_t Deltas = 8;
    const auto layout = allocate();
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const control = submitRewound(layout.firstCommands, [](CommandBuffer&) {}, [&](CommandBuffer& buffer) { writeDone(buffer, layout.label); });
    waitUntil([&] {
        std::array<AgcDriver::AwaitedWait, 8> waits{};
        const auto count = AgcDriverAwaitedWaits_nid_postfix(waits.data(), waits.size());
        return std::any_of(waits.begin(), waits.begin() + static_cast<std::ptrdiff_t>(count), [&](const auto& wait) { return wait.address == at(control); });
    }, "the queue did not park at the unreleased REWIND");
    auto* const neighbours = layout.firstCommands + 16;
    auto* const scratch = layout.label + 2;
    for (std::size_t delta = 0; delta < Deltas; ++delta) {
        neighbours[delta] = static_cast<std::uint32_t>(delta + 1);
        auto* const words = layout.secondCommands + delta * 16;
        auto compute = commands(words);
        sceAgcAcbWriteData(&compute, ComputeMemory, 0, at(scratch), &Done, 1, 0, 1);
        Packet packet{words, static_cast<std::uint32_t>(compute.cursor_up - words), 0, {}};
        check(sceAgcDriverSubmitAcb(ComputeQueue, &packet) == 0, "compute submission failed");
    }
    release(control);
    flip();
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(*layout.label == Done, "the driver did not run the REWIND tail");
    check(replayed(tool, checkCapture(1), layout.label, 4) == std::vector<std::byte>{std::byte{Done}, std::byte{0}, std::byte{0}, std::byte{0}}, "the replay did not run the REWIND tail after the deltas that restored the page of its control");
}

void testRewindReleasedAfterLastCall(const std::filesystem::path& tool) {
    const auto layout = allocate();
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    auto buffer = commands(layout.firstCommands);
    auto* const control = sceAgcDcbRewind(&buffer, 0) + 1;
    sceAgcDcbJump(&buffer, 0, 0, nullptr, 0);
    Packet packet{layout.firstCommands, static_cast<std::uint32_t>(buffer.cursor_up - layout.firstCommands), 0, {}};

    flip();
    check(sceAgcDriverSubmitDcb(&packet) == 0, "submission failed");
    waitUntil([&] { return parkedOn(control); }, "the queue did not park at the unreleased REWIND");
    auto chunk = commands(layout.secondCommands);
    writeDone(chunk, layout.label);
    auto jump = commands(control + 1);
    sceAgcDcbJump(&jump, 0, 0, layout.secondCommands, static_cast<std::uint32_t>(chunk.cursor_up - layout.secondCommands));
    release(control);
    AgcDriverWaitIdle_nid_postfix();
    check(std::atomic_ref<std::uint32_t>(*layout.label).load() == Done, "the driver did not run the chunk behind the released REWIND");
    flip();
    flip();
    AgcDriverWaitIdle_nid_postfix();
    const auto capture = checkCapture(1);
    const FrameCaptureReader reader(capture);
    const auto releaseDelta = std::find_if(reader.Calls().begin(), reader.Calls().end(), [&](const auto& call) {
        return call.kind == FrameCallKind::Memory && call.completed < call.accepted && call.values.size() >= 3 &&
               std::find(call.values.begin() + 2, call.values.end(), at(control)) != call.values.end();
    });
    check(releaseDelta != reader.Calls().end(), "the capture did not write the memory delta before resuming the REWIND");
    const auto group = releaseDelta->values[0];
    const auto inReleaseDelta = [&](std::uint64_t address, std::span<const std::byte> expected) {
        return std::ranges::any_of(reader.Chunks(), [&](const auto& memory) {
            if (memory.kind != FrameMemoryKind::Delta || memory.group != group || address < memory.address ||
                address - memory.address >= memory.bytes || expected.size() > memory.bytes - (address - memory.address)) return false;
            const auto bytes = reader.Read(memory);
            return std::ranges::equal(expected, std::span(bytes).subspan(address - memory.address, expected.size()));
        });
    };
    const auto released = std::atomic_ref<std::uint32_t>(*control).load();
    check(inReleaseDelta(at(control), std::as_bytes(std::span(&released, 1))) &&
          inReleaseDelta(at(layout.secondCommands), std::as_bytes(std::span(layout.secondCommands, chunk.cursor_up))),
          "the release delta did not contain both the release control and the separate command chunk it published");
    check(replayed(tool, capture, layout.label, 4) == std::vector<std::byte>{std::byte{Done}, std::byte{0}, std::byte{0}, std::byte{0}}, "the replay did not run the chunk the title wrote and released behind a REWIND after its last recorded call");
}

constexpr std::uint32_t FillGroups = 16;
constexpr std::uint32_t FillWords = FillGroups * 64;
constexpr std::uint32_t FillOffset = 0x1234;
constexpr std::array<std::uint32_t, 8> FillCode{0x8f048604u, 0x4a000004u, 0x16020087u, 0x4a0202ffu, FillOffset, 0xe0702000u, 0x80000100u, 0xbf810000u};

void appendFill(std::vector<std::uint32_t>& commands, const std::uint32_t* program, const std::uint32_t* target) {
    const auto address = at(target);
    commands.insert(commands.end(), {
        0xc0037600u, 0x207u, 64u, 1u, 1u,
        0xc0027600u, 0x20cu, static_cast<std::uint32_t>(at(program) >> 8u), static_cast<std::uint32_t>(at(program) >> 40u),
        0xc0017600u, 0x213u, (4u << 1u) | (1u << 7u),
        0xc0047600u, 0x240u, static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u) | (4u << 16u), FillWords, 0x10014204u,
        0xc0031500u, FillGroups, 1u, 1u, 0x41u,
    });
}

struct PassRecord {
    std::filesystem::path directory;
    std::vector<std::string> lines;
    std::vector<std::string> inputs;
    std::vector<std::string> passes;
    std::vector<std::uint64_t> pages;
    std::string end;
};

int exitCode(std::string command) {
#ifdef _WIN32
    command = "\"" + command + "\"";
    return std::system(command.c_str());
#else
    const auto status = std::system(command.c_str());
    return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

PassRecord recordPasses(const std::filesystem::path& tool, const std::filesystem::path& capture, const std::string& name, const std::string& options = "") {
    PassRecord record;
    record.directory = capture / name;
    std::filesystem::remove_all(record.directory);
    const auto log = capture / (name + ".log");
    const auto code = exitCode("\"" + tool.string() + "\" \"" + capture.string() + "\" --strict --passes \"" + record.directory.string() + "\"" + options + " > \"" + (capture / (name + ".json")).string() + "\" 2> \"" + log.string() + "\"");
    const auto errors = readFile(log);
    check(code == 0, "agc_frame_replay --passes" + options + " exited with " + std::to_string(code) + ": " + std::string(reinterpret_cast<const char*>(errors.data()), errors.size()));
    std::ifstream file(record.directory / "passes.jsonl");
    for (std::string line; std::getline(file, line);) record.lines.push_back(line);
    std::ifstream inputs(record.directory / "inputs.jsonl");
    for (std::string line; std::getline(inputs, line);) record.inputs.push_back(line);
    check(record.lines.size() >= 2 && record.lines.front().starts_with("{\"kind\":\"start\"") && record.lines.back().starts_with("{\"kind\":\"end\""), "the record " + name + " has no start or end line");
    record.end = record.lines.back();
    for (const auto& line : record.lines) {
        if (line.starts_with("{\"pass\":") && line.find("\"kind\":\"cpu\"") == std::string::npos) record.passes.push_back(line);
    }
    const auto bytes = readFile(record.directory / "pages.bin");
    record.pages.resize(bytes.size() / sizeof(std::uint64_t));
    std::memcpy(record.pages.data(), bytes.data(), record.pages.size() * sizeof(std::uint64_t));
    return record;
}

void testConcurrentRecords(const std::filesystem::path& tool) {
    const std::filesystem::path capture(std::getenv("APS5_FRAME_CAPTURE"));
    const auto first = recordPasses(tool, capture, "first record");
    for (const std::string name : {"second record", "third record"}) {
        const auto again = recordPasses(tool, capture, name);
        for (std::size_t index = 0; index < std::min(first.lines.size(), again.lines.size()); ++index) check(again.lines[index] == first.lines[index], "the " + name + " of two threads' submissions differs from the first: " + again.lines[index] + " instead of " + first.lines[index]);
        check(again.lines.size() == first.lines.size() && again.pages == first.pages, "the " + name + " of two threads' submissions holds other entries or pages than the first");
    }
}

std::map<std::uint64_t, std::uint64_t> changedPages(const PassRecord& record, const std::string& pass, bool before = false) {
    const auto count = passValues(pass, "pages").at(0);
    const auto first = passValues(pass, "pages_at").at(0);
    check(3 * (first + count) <= record.pages.size(), "a pass lists pages past the end of pages.bin: " + pass);
    std::map<std::uint64_t, std::uint64_t> pages;
    for (auto index = first; index < first + count; ++index) pages.emplace(record.pages[3 * index], record.pages[3 * index + (before ? 1 : 2)]);
    return pages;
}

void checkPageHistories(const PassRecord& record) {
    std::map<std::uint64_t, std::uint64_t> latest;
    for (const auto& line : record.lines) {
        if (!line.starts_with("{\"pass\":")) continue;
        const auto after = changedPages(record, line);
        for (const auto& [page, digest] : changedPages(record, line, true)) {
            check(latest.emplace(page, digest).first->second == digest, "an entry does not start from the page that an earlier entry left: " + line);
            latest[page] = after.at(page);
        }
    }
}

std::string passId(const std::string& pass) {
    constexpr std::string_view Key = "{\"pass\":\"";
    return pass.substr(Key.size(), pass.find('"', Key.size()) - Key.size());
}

std::vector<std::byte> recordedBytes(const FrameCaptureReader& capture, const FrameCaptureReader& content, std::uint64_t group, const std::byte* address, std::size_t bytes) {
    auto result = snapshotOf(capture, at(address), bytes);
    for (const auto& chunk : content.Chunks()) {
        if (chunk.kind != FrameMemoryKind::Delta || chunk.group > group || chunk.address + chunk.bytes <= at(address) || at(address) + bytes <= chunk.address) continue;
        const auto piece = content.Read(chunk);
        const auto begin = std::max(chunk.address, at(address));
        const auto end = std::min(chunk.address + chunk.bytes, at(address) + bytes);
        std::memcpy(result.data() + (begin - at(address)), piece.data() + (begin - chunk.address), static_cast<std::size_t>(end - begin));
    }
    return result;
}

void setProgramToSkip(std::uint64_t address) {
    char text[17];
    std::snprintf(text, sizeof(text), "%llx", static_cast<unsigned long long>(address));
#ifdef _WIN32
    _putenv_s("APS5_SKIP_SHADER", text);
#else
    setenv("APS5_SKIP_SHADER", text, 1);
#endif
}

void testPassRecord(const std::filesystem::path& tool) {
    constexpr std::uint32_t ComputeQueue = 0x20;
    constexpr std::size_t FillAt = 256 * 1024;
    constexpr std::size_t DepthCopyAt = 512 * 1024;
    const auto layout = allocate();
    const auto work = allocate();
    const auto planes = allocate();
    const auto* const fill = registerShader(work.base, FillCode, 0);
    const auto* const vertex = registerShader(work.base + 1024, DepthVertexCode, 2);
    const auto* const pixel = registerShader(work.base + 2048, DepthPixelCode, 1);
    const auto* const drawing = registerShader(work.base + 3072, DepthVertexCode, 2);
    auto* const filled = reinterpret_cast<std::uint32_t*>(work.base + FillAt);
    auto* const depthCopy = work.base + DepthCopyAt;
    auto* const later = reinterpret_cast<std::uint32_t*>(work.base + 64 * 1024);
    auto* const clock = layout.label + 2;
    auto* const behind = layout.secondTarget;
    const auto first = pattern(3);
    const auto second = pattern(101);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    std::memcpy(layout.source, first.data(), first.size());
    auto buffer = commands(layout.firstCommands);
    sceAgcDcbDmaData(&buffer, 0, DmaMemory, 0, at(layout.firstTarget), DmaMemory, 0, at(layout.source), DataBytes, 0, 1, 0);
    writeDone(buffer, layout.label);
    const std::array<std::uint32_t, 8> clockStore{0xc0064900u, 0x06200504u, 0x60000000u, static_cast<std::uint32_t>(at(clock)), static_cast<std::uint32_t>(at(clock) >> 32u), 0u, 0u, 0u};
    std::vector<std::uint32_t> words(clockStore.begin(), clockStore.end());
    appendFill(words, fill, filled);
    appendDepthDraw(words, drawing, pixel, reinterpret_cast<const float*>(depthCopy), at(planes.base), at(planes.base + HtileOffset), false, 0, 0);
    words.insert(words.end(), {0xc0012d00u, 3u, 2u});
    appendDepthDraw(words, vertex, pixel, reinterpret_cast<const float*>(depthCopy), at(planes.base), at(planes.base + HtileOffset), true, 0, 0);
    buffer.cursor_up = std::copy(words.begin(), words.end(), buffer.cursor_up);
    Packet frame{layout.firstCommands, static_cast<std::uint32_t>(buffer.cursor_up - layout.firstCommands), 0, {}};
    check(sceAgcDriverSubmitDcb(&frame) == 0, "the first frame was not submitted");
    AgcDriverWaitIdle_nid_postfix();
    flip();
    AgcDriverWaitIdle_nid_postfix();

    std::memcpy(layout.source, second.data(), second.size());
    filled[1] = Done;
    auto graphics = commands(later);
    sceAgcDcbDmaData(&graphics, 0, DmaMemory, 0, at(layout.firstTarget), DmaMemory, 0, at(layout.source), DataBytes, 0, 1, 0);
    writeDone(graphics, layout.label + 4);
    sceAgcDcbWaitRegMem(&graphics, 0, 3, 0, 0, layout.label + 5, Done, 0xffffffffu, 0);
    sceAgcDcbDmaData(&graphics, 0, DmaMemory, 0, at(behind), DmaMemory, 0, at(filled), DataBytes, 0, 1, 0);
    Packet leading{later, static_cast<std::uint32_t>(graphics.cursor_up - later), 0, {}};
    auto compute = commands(layout.secondCommands);
    sceAgcAcbWaitRegMem(&compute, 0, 3, 0, layout.label + 4, Done, 0xffffffffu, 0);
    sceAgcAcbDmaData(&compute, DmaMemory, 0, at(filled), DmaMemory, 0, at(layout.firstTarget), DataBytes, 0, 1);
    releaseMem(compute, layout.label + 5);
    Packet following{layout.secondCommands, static_cast<std::uint32_t>(compute.cursor_up - layout.secondCommands), 0, {}};
    check(sceAgcDriverSubmitDcb(&leading) == 0 && sceAgcDriverSubmitAcb(ComputeQueue, &following) == 0, "the second frame was not submitted");
    AgcDriverWaitIdle_nid_postfix();
    flip();
    AgcDriverWaitIdle_nid_postfix();
    check(equal(behind, second), "the driver did not run the copies across the two queues");
    AgcDriver::GuestMemory::FlushGpuWrites(at(depthCopy), CopyTexels * sizeof(float));
    const std::vector<std::byte> drawn(depthCopy, depthCopy + CopyTexels * sizeof(float));
    const auto capture = checkCapture(0);

    const auto digest = [](std::span<const std::byte> page) { return AgcDriver::GuestMemory::PageDigest(page.data(), page.size()); };
    using Pages = std::map<std::uint64_t, std::uint64_t>;
    const std::vector<std::byte> untouched(PageBytes);
    auto labels = untouched;
    std::memcpy(labels.data(), &Done, sizeof(Done));
    std::array<std::uint32_t, FillWords> values{};
    for (std::uint32_t index = 0; index < FillWords; ++index) values[index] = index * 7u + FillOffset;
    Pages depthPages;
    for (std::size_t offset = 0; offset < drawn.size(); offset += PageBytes) {
        const auto page = std::span(drawn).subspan(offset, PageBytes);
        if (!std::equal(page.begin(), page.end(), untouched.begin())) depthPages.emplace(at(depthCopy) + offset, digest(page));
    }
    check(!depthPages.empty(), "the driver did not copy the drawn depth");

    const auto record = recordPasses(tool, capture, "record", " --pass-content all");
    constexpr std::array<std::string_view, 9> Kinds{"copy", "dispatch", "draw", "draw", "flip", "copy", "copy", "copy", "flip"};
    check(record.passes.size() == Kinds.size(), "the record holds " + std::to_string(record.passes.size()) + " passes, expected " + std::to_string(Kinds.size()));
    for (std::size_t index = 0; index < Kinds.size(); ++index) {
        check(record.passes[index].find("\"kind\":\"" + std::string(Kinds[index]) + "\"") != std::string::npos, "pass " + std::to_string(index) + " is not a " + std::string(Kinds[index]) + ": " + record.passes[index]);
        check(passId(record.passes[index]).starts_with(index == 6 ? std::to_string(ComputeQueue) + "." : "0."), "pass " + std::to_string(index) + " ran on another queue: " + record.passes[index]);
    }
    check(record.end.find("\"unattributed_pages\":0,") != std::string::npos, "memory changed outside every recorded pass and write: " + record.end);
    check(changedPages(record, record.passes[0]) == Pages{{at(layout.firstTarget), digest(first)}, {at(layout.label), digest(labels)}}, "the first copy's pass does not hold the copied page and the label's page without its clock: " + record.passes[0]);
    check(changedPages(record, record.passes[0], true).at(at(layout.firstTarget)) == digest(untouched), "the first copy's pass does not name the page's content before the copy: " + record.passes[0]);
    checkPageHistories(record);
    std::uint64_t overwritten = 0;
    bool refilled = false;
    for (const auto& line : record.lines) {
        if (line.find("\"kind\":\"cpu\"") == std::string::npos) continue;
        const auto pages = passValues(line, "overwritten_gpu_pages").at(0);
        overwritten += pages;
        refilled |= pages == 1 && changedPages(record, line).contains(at(filled));
    }
    check(refilled && passValues(record.lines.at(1), "overwritten_gpu_pages").at(0) == 0 && passValues(record.end, "overwritten_gpu_pages").at(0) == overwritten, "the record does not count the page that a CPU write changed after the dispatch filled it: " + record.end);
    check(changedPages(record, record.passes[1]) == Pages{{at(filled), digest(std::as_bytes(std::span(values)))}}, "the dispatch's pass does not hold the filled page: " + record.passes[1]);
    check(record.passes[1].find("\"stage\":\"compute\",\"address\":" + std::to_string(at(fill)) + ",") != std::string::npos && record.passes[1].find("\"groups\":[" + std::to_string(FillGroups) + ",1,1]") != std::string::npos, "the dispatch's pass does not name its program and size: " + record.passes[1]);
    const auto depth = changedPages(record, record.passes[2]);
    check(passValues(record.passes[2], "work").at(0) == 2 && !depth.empty() && depth.begin()->first >= at(planes.base) && depth.rbegin()->first < at(planes.base) + BlockBytes, "the two depth draws did not share a pass that changes the depth plane: " + record.passes[2]);
    check(changedPages(record, record.passes[3]) == depthPages, "the depth copy's pass does not hold the pages that the driver wrote while capturing: " + record.passes[3]);

    const auto worksOf = [&](std::size_t pass) {
        std::vector<std::string> works;
        std::ranges::copy_if(record.inputs, std::back_inserter(works), [&](const std::string& line) { return line.starts_with("{\"pass\":\"" + passId(record.passes[pass]) + "\","); });
        return works;
    };
    const auto bindings = [&](const std::string& work, const std::string& stage) {
        constexpr std::string_view Set = "{\"set\":";
        const auto found = std::ranges::find_if(record.inputs, [&](const std::string& line) { return line.starts_with(Set) && line.find("\"stage\":\"" + stage + "\"") != std::string::npos && work.find(line.substr(Set.size(), 18)) != std::string::npos; });
        check(found != record.inputs.end(), "the record holds no resources for the " + stage + " stage of " + work);
        return *found;
    };
    const auto low = [](std::uint64_t value) { return std::to_string(static_cast<std::uint32_t>(value)); };
    check(worksOf(1).size() == 1 && worksOf(2).size() == 2 && worksOf(3).size() == 1 && worksOf(0).empty(), "the inputs do not list one dispatch, two depth draws and one depth copy");
    check(bindings(worksOf(1)[0], "compute").find("\"buffers\":[[" + low(at(filled)) + "," + std::to_string((at(filled) >> 32u) | (4u << 16u)) + "," + std::to_string(FillWords) + "," + std::to_string(0x10014204u) + ",2,0,0]]") != std::string::npos, "the dispatch does not name the buffer it only writes: " + bindings(worksOf(1)[0], "compute"));
    check(worksOf(2)[0].find("\"draw\":[3,1,0,0]") != std::string::npos && worksOf(2)[0].find("\"index\"") == std::string::npos, "a depth draw does not name its three vertices: " + worksOf(2)[0]);
    const auto sampled = bindings(worksOf(3)[0], "pixel");
    check(sampled.find("\"images\":[[" + low(at(planes.base) >> 8u) + ",") != std::string::npos && sampled.find(",1]]") != std::string::npos, "the depth copy does not name the depth it samples: " + sampled);

    const FrameCaptureReader original(capture);
    const FrameCaptureReader content(record.directory / "content");
    const auto contentAt = [&](std::size_t pass, const std::string& when, const std::byte* address) { return recordedBytes(original, content, passValues(record.passes[pass], "content_" + when).at(0), address, DataBytes); };
    check(contentAt(0, "before", layout.firstTarget) == untouched && contentAt(0, "after", layout.firstTarget) == first, "the stored memory does not hold the first copy's target before and after it");
    check(contentAt(5, "before", layout.firstTarget) == first && contentAt(5, "after", layout.firstTarget) == second, "the stored memory does not hold the second copy's target before and after it");
    check(contentAt(7, "before", behind) == untouched && contentAt(7, "after", behind) == second, "the stored memory does not hold the last copy's target before and after it");

    const auto again = recordPasses(tool, capture, "record again", " --pass-content all");
    check(again.lines == record.lines && again.pages == record.pages && again.inputs == record.inputs, "two records of one capture differ");
    const auto oneFrame = recordPasses(tool, capture, "record of one frame", " --pass-frames 1 --pass-content all");
    check(oneFrame.passes == std::vector<std::string>(record.passes.begin(), record.passes.begin() + 5), "--pass-frames 1 did not stop after the first flip");
    const auto finalDigest = [](const PassRecord& recorded) { return recorded.end.substr(recorded.end.find("\"digest\":")); };
    const auto draws = recordPasses(tool, capture, "record of draws", " --pass-size draw");
    check(draws.passes.size() == Kinds.size() + 1 && passValues(draws.passes[2], "work").at(0) == 1 && finalDigest(draws) == finalDigest(record), "--pass-size draw did not give each draw a pass and the same final memory");
    const auto whole = recordPasses(tool, capture, "record of the replay", " --pass-size replay --pass-content all");
    check(whole.passes.size() == 1 && passId(whole.passes[0]) == "replay" && finalDigest(whole) == finalDigest(record), "the replay without stops did not leave the memory that the stepped replay left");
    const FrameCaptureReader wholeContent(whole.directory / "content");
    const auto wholeAt = [&](const std::string& when, const std::byte* address) { return recordedBytes(original, wholeContent, passValues(whole.passes[0], "content_" + when).at(0), address, DataBytes); };
    check(wholeAt("before", behind) == untouched && wholeAt("after", behind) == second && wholeAt("after", layout.firstTarget) == second, "the stored memory does not hold the copies' targets before and after the replay without stops");

    const auto fromRecord = " --pass-reference \"" + record.directory.string() + "\"";
    const auto differs = [](const std::string& pass) { return pass.find("\"content_differing\"") != std::string::npos; };
    const auto stepped = recordPasses(tool, capture, "stepped record", fromRecord);
    for (std::size_t index = 0; index < Kinds.size(); ++index) {
        const auto& pass = record.passes[index];
        const auto stored = pass.find(",\"content_before\"");
        check(stepped.passes.at(index) == pass.substr(0, stored) + pass.substr(pass.find(",\"pages\"", stored)), "a replay that starts each pass from the record's memory has another pass " + std::to_string(index) + ": " + stepped.passes[index]);
    }
    setProgramToSkip(at(drawing));
    const auto dropped = recordPasses(tool, capture, "record without depth draws");
    const auto droppedStepped = recordPasses(tool, capture, "stepped record without depth draws", fromRecord);
    setProgramToSkip(0);
    check(changedPages(dropped, dropped.passes[2]).empty() && changedPages(dropped, dropped.passes[3]) != depthPages, "the depth copy did not depend on the dropped depth draws: " + dropped.passes[3]);
    check(changedPages(droppedStepped, droppedStepped.passes[2]).empty() && differs(droppedStepped.passes[2]), "the stepped replay does not name the pass whose draws were dropped: " + droppedStepped.passes[2]);
    check(changedPages(droppedStepped, droppedStepped.passes[3]) == depthPages && std::ranges::count_if(droppedStepped.passes, differs) == 1, "a pass after the dropped draws did not start from the record's memory: " + droppedStepped.passes[3]);
    check(finalDigest(droppedStepped) == finalDigest(record), "the stepped replay did not end with the record's memory");
    const FrameCaptureReader kept(droppedStepped.directory / "content");
    check(!kept.Chunks().empty() && kept.Chunks().front().address >= at(planes.base) && kept.Read(kept.Chunks().front()) == recordedBytes(original, content, passValues(record.passes[2], "content_before").at(0), reinterpret_cast<const std::byte*>(static_cast<std::uintptr_t>(kept.Chunks().front().address)), static_cast<std::size_t>(kept.Chunks().front().bytes)), "the stepped replay did not keep the memory that the dropped draws left");

    const auto directory = " --passes \"" + (capture / "refused").string() + "\"";
    for (const auto& options : {fromRecord, directory + fromRecord + " --pass-content all", directory + fromRecord + " --pass-size draw", directory + " --pass-reference \"" + stepped.directory.string() + "\"", directory + " --pass-reference \"" + draws.directory.string() + "\"", std::string(" --pass-size draw"), std::string(" --pass-content all"), directory + " --repeat 2", directory + " --no-pace", directory + " --pass-frames 0", directory + " --pass-size whole", directory + " --pass-size replay --pass-frames 1", directory + " --pass-size replay --pass-content 0.0.0"}) {
        const auto code = exitCode("\"" + tool.string() + "\" \"" + capture.string() + "\"" + options + " 2> \"" + (capture / "refused.log").string() + "\"");
        check(code == 2, "agc_frame_replay" + options + " exited with " + std::to_string(code) + ", expected the usage error 2");
    }
}

void testDepth16DrawnInEachPass(const std::filesystem::path& tool) {
    constexpr std::size_t Bytes = CopyTexels * sizeof(float);
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    const auto planes = allocate();
    auto* const target = reinterpret_cast<float*>(layout.source);
    std::fill(target, target + CopyTexels, Untouched);
    auto* const shaders = reinterpret_cast<std::byte*>(layout.secondCommands);
    const auto* const vertex = registerShader(shaders, DepthVertexCode, 2);
    const auto* const pixel = registerShader(shaders + 1024, DepthPixelCode, 1);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    flip();
    const std::array<std::pair<std::uint32_t, std::uint32_t>, 3> changed{{{0x010, 1u | (24u << 4u) | (1u << 20u)}, {0x000, 0u}, {0x200, 0x56u}}};
    std::vector<std::uint32_t> commands;
    appendDepthDraw(commands, vertex, pixel, target, at(planes.base), at(planes.base + HtileOffset), true, 0, 0, changed);
    std::copy(commands.begin(), commands.end(), layout.firstCommands);
    Packet packet{layout.firstCommands, static_cast<std::uint32_t>(commands.size()), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "the depth draw was not submitted");
    flip();
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::GuestMemory::FlushGpuWrites(at(target), Bytes);
    const auto covered = std::count(target, target + CopyTexels, 1.0f);
    check(covered != 0 && covered != CopyTexels, "the depth triangle covered " + std::to_string(covered) + " texels, expected an edge through the target");
    const std::vector<std::byte> live(reinterpret_cast<const std::byte*>(target), reinterpret_cast<const std::byte*>(target) + Bytes);
    AgcDriverShutdown_nid_postfix();
    const auto drawn = replayed(tool, capture, layout.source, Bytes, " --verify-reset --repeat 2");
    check(drawn == live, "the second pass kept the first pass's 16-bit depth: " + std::to_string(countTexels(drawn, 1.0f)) + " of " + std::to_string(covered) + " texels drawn");

    const auto depthTexels = [&](std::span<const std::byte> plane) { return countTexels(std::vector<std::byte>(plane.begin(), plane.end()), static_cast<std::uint16_t>(std::lrint(DrawnDepth * 65535.0f))); };
    const auto record = recordPasses(tool, capture, "record", " --pass-content all");
    const auto pass = std::ranges::find_if(record.passes, [](const std::string& line) { return line.find("\"kind\":\"draw\"") != std::string::npos; });
    check(pass != record.passes.end(), "the record holds no draw");
    const FrameCaptureReader original(capture);
    const FrameCaptureReader content(record.directory / "content");
    const auto planeAt = [&](const std::string& when) { return recordedBytes(original, content, passValues(*pass, "content_" + when).at(0), planes.base, HtileOffset); };
    const auto before = planeAt("before");
    const auto after = planeAt("after");
    check(depthTexels(before) == 0 && depthTexels(after) == covered, "the stored memory holds " + std::to_string(depthTexels(after)) + " of the " + std::to_string(covered) + " depth texels that the pass drew");
    std::map<std::uint64_t, std::uint64_t> expected;
    for (std::size_t offset = 0; offset < after.size(); offset += PageBytes) {
        const auto page = std::span(after).subspan(offset, PageBytes);
        if (!std::ranges::equal(page, std::span(before).subspan(offset, PageBytes))) expected.emplace(at(planes.base) + offset, AgcDriver::GuestMemory::PageDigest(page.data(), page.size()));
    }
    auto listed = changedPages(record, *pass);
    std::erase_if(listed, [&](const auto& page) { return page.first < at(planes.base) || at(planes.base) + HtileOffset <= page.first; });
    check(!expected.empty() && listed == expected, "the pass lists " + std::to_string(listed.size()) + " pages of its 16-bit depth, expected " + std::to_string(expected.size()));
    check(pass->find("\"gpu_only\":[[" + std::to_string(at(planes.base))) == std::string::npos, "the record calls the depth it stored GPU-only: " + *pass);
    check(record.end.find("\"unattributed_pages\":0,") != std::string::npos, "the depth changed outside every recorded pass: " + record.end);
    checkPageHistories(record);
    const auto finalDigest = [](const PassRecord& recorded) { return recorded.end.substr(recorded.end.find("\"digest\":")); };
    const auto whole = recordPasses(tool, capture, "record of the replay", " --pass-size replay --pass-content all");
    check(whole.passes.size() == 1 && finalDigest(whole) == finalDigest(record), "the replay without stops did not leave the depth that the stepped replay left");
}

void testCountedDraws(const std::filesystem::path& tool) {
    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto layout = allocate();
    const auto planes = allocate();
    auto* const target = reinterpret_cast<float*>(layout.source);
    std::fill(target, target + CopyTexels, Untouched);
    auto asideCode = DepthVertexCode;
    std::ranges::replace(asideCode, 0x060202f3u, 0x060202f6u);
    auto* const shaders = reinterpret_cast<std::byte*>(layout.secondCommands);
    const auto* const vertex = registerShader(shaders, DepthVertexCode, 2);
    const auto* const aside = registerShader(shaders + 1024, asideCode, 2);
    const auto* const pixel = registerShader(shaders + 2048, DepthPixelCode, 1);
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    flip();
    constexpr std::pair<std::uint32_t, std::uint32_t> Colored{0x8eu, 1u};
    constexpr std::pair<std::uint32_t, std::uint32_t> Culled{0x205u, 0x243u};
    constexpr std::pair<std::uint32_t, std::uint32_t> NeverPasses{0x200u, 0x06u};
    std::vector<std::uint32_t> commands;
    const auto draw = [&](const std::uint32_t* program, std::initializer_list<std::pair<std::uint32_t, std::uint32_t>> changed) {
        appendDepthDraw(commands, program, pixel, target, at(planes.base), at(planes.base + HtileOffset), false, 0, 0, changed);
    };
    draw(vertex, {Colored});
    draw(aside, {Colored});
    draw(vertex, {Colored, Culled});
    draw(vertex, {Colored, NeverPasses});
    const auto sampleCount = at(shaders) + 4096;
    commands.insert(commands.end(), {0xc0024600u, 0x139u, static_cast<std::uint32_t>(sampleCount), static_cast<std::uint32_t>(sampleCount >> 32u)});
    draw(vertex, {Colored});
    auto* const records = reinterpret_cast<std::uint32_t*>(shaders + 4096 + 256);
    const auto drawIndirect = [&](std::size_t record, const std::array<std::uint32_t, 4>& words) {
        std::ranges::copy(words, records + record * words.size());
        draw(vertex, {Colored});
        commands.resize(commands.size() - 3);
        commands.insert(commands.end(), {0xc0021100u, 1u, static_cast<std::uint32_t>(at(records)), static_cast<std::uint32_t>(at(records) >> 32u)});
        commands.insert(commands.end(), {0xc0032400u, static_cast<std::uint32_t>(record * sizeof(words)), 0u, 0u, 2u});
    };
    drawIndirect(0, {3, 1, 0, 0});
    drawIndirect(1, {3, 0, 0, 0});
    std::copy(commands.begin(), commands.end(), layout.firstCommands);
    Packet packet{layout.firstCommands, static_cast<std::uint32_t>(commands.size()), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "the draws were not submitted");
    flip();
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::GuestMemory::FlushGpuWrites(at(target), CopyTexels * sizeof(float));
    const auto covered = static_cast<std::uint64_t>(std::count(target, target + CopyTexels, 1.0f));
    check(covered != 0 && covered != CopyTexels, "the visible triangle covered " + std::to_string(covered) + " texels, expected an edge through the target");
    AgcDriverShutdown_nid_postfix();

    const auto plain = recordPasses(tool, capture, "record");
    check(!std::filesystem::exists(plain.directory / "draws.jsonl"), "a record without --count-draws holds counts");
    const auto placed = [&](float value) {
        const auto texel = static_cast<std::size_t>(std::find(target, target + CopyTexels, value) - target);
        char place[64];
        std::snprintf(place, sizeof(place), "%.6f,%.6f", (static_cast<double>(texel % DepthWidth) + 0.5) / DepthWidth, (static_cast<double>(texel / DepthWidth) + 0.5) / DepthHeight);
        return std::string(place);
    };
    const auto counted = recordPasses(tool, capture, "record with counts", " --count-draws --probe " + placed(1.0f) + " --probe " + placed(Untouched));
    check(counted.lines == plain.lines && counted.pages == plain.pages && counted.inputs == plain.inputs, "counting the draws changed the record");
    std::vector<std::string> draws;
    std::ifstream file(counted.directory / "draws.jsonl");
    for (std::string line; std::getline(file, line);) draws.push_back(line);
    std::vector<std::string> works;
    std::ranges::copy_if(counted.inputs, std::back_inserter(works), [](const std::string& line) { return line.find("\"draw\":[") != std::string::npos; });
    check(works.size() == 6 && draws.size() == 7, "the record holds " + std::to_string(draws.size()) + " counted draws and the inputs of " + std::to_string(works.size()) + ", expected 7 and 6");
    const auto shows = [&](std::size_t index, const std::string& text) { check(draws[index].find(text) != std::string::npos, "expected " + text + " in " + draws[index]); };
    for (std::size_t index = 0; index < works.size(); ++index) {
        check(passId(draws[index]) == passId(works[index]) && passValues(draws[index], "offset") == passValues(works[index], "offset"), "the counts name another draw than the inputs: " + draws[index] + " beside " + works[index]);
        shows(index, "\"stage\":\"vertex\",\"host_draws\":1,");
        check(passValues(draws[index], "invocations").at(0) >= 3 && passValues(draws[index], "primitives").at(0) == 1, "a draw of one triangle counts other vertices or primitives: " + draws[index]);
        shows(index, "\"records\":1,\"arguments\":[[3,1,0,0]],\"arguments_at\":" + (index == 5 ? std::to_string(at(records)) : "null") + ",");
        shows(index, "\"state\":{\"extent\":[128,64],\"viewport\":[0,64,128,-64,0.25,1.25],\"scissor\":[0,0,128,64],\"depth_test\":\"" + std::string(index == 3 ? "never" : "always") + "\",\"depth_write\":true,\"depth_bounds\":null,\"stencil_test\":null,\"cull\":\"" + (index == 2 ? "both" : "none") + "\",\"front_face\":\"counter_clockwise\",\"write_masks\":[1]}}");
        shows(index, std::string("\"covers\":[") + (index == 1 ? "0" : "1") + ",0],\"passes\":[" + (index >= 1 && index <= 3 ? "0" : "1") + ",0],");
        check((draws[index].find("\"samples\":null") != std::string::npos) == (index >= 4), "only the draws after the title's own sample count lack samples: " + draws[index]);
    }
    const auto count = [&](std::size_t index, const char* name) { return passValues(draws[index], name).at(0); };
    check(count(0, "after_clipping") == 1 && count(0, "pixels") >= covered && count(0, "samples") == covered, "the visible triangle covers " + std::to_string(covered) + " texels, but its counts say otherwise: " + draws[0]);
    check(count(1, "after_clipping") == 0 && count(1, "pixels") == 0 && count(1, "samples") == 0, "the triangle beside the picture still counts something after clipping: " + draws[1]);
    check(count(2, "pixels") == 0 && count(2, "samples") == 0, "the culled triangle still counts pixels: " + draws[2]);
    check(count(3, "after_clipping") == 1 && count(3, "samples") == 0, "the triangle that the depth test refuses counts samples: " + draws[3]);
    for (const std::size_t index : {4, 5}) check(count(index, "after_clipping") == 1 && count(index, "pixels") >= covered, "the draw after the title's sample count lost its other counts: " + draws[index]);
    shows(6, "\"host_draws\":0,\"invocations\":null,\"primitives\":null,\"after_clipping\":null,\"pixels\":null,\"samples\":null,\"covers\":[null,null],\"passes\":[null,null],\"records\":1,\"arguments\":[[3,0,0,0]],\"arguments_at\":" + std::to_string(at(records) + 16) + ",\"state\":{");

    const auto refused = " --passes \"" + (capture / "refused").string() + "\"";
    for (const auto& options : {std::string(" --count-draws"), refused + " --pass-size replay --count-draws", refused + " --probe 0.5,0.5", refused + " --count-draws --probe 0.5", refused + " --count-draws --probe 0.5,1"}) {
        const auto code = exitCode("\"" + tool.string() + "\" \"" + capture.string() + "\"" + options + " 2> \"" + (capture / "refused.log").string() + "\"");
        check(code == 2, "agc_frame_replay" + options + " exited with " + std::to_string(code) + ", expected the usage error 2");
    }
}

void testUnfinishedReplayExits(const std::filesystem::path& tool) {
    const auto layout = allocate();
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);

    flip();
    auto* const control = submitRewound(layout.firstCommands, [](CommandBuffer&) {}, [&](CommandBuffer& buffer) { writeDone(buffer, layout.label); });
    waitUntil([&] { return parkedOn(control); }, "the queue did not park at the unreleased REWIND");
    flip();
    flip();
    release(control);
    AgcDriverWaitIdle_nid_postfix();

    const char* directory = std::getenv("APS5_FRAME_CAPTURE");
    check(directory != nullptr && *directory != '\0', "APS5_FRAME_CAPTURE is not set");
    const std::filesystem::path capture(directory);
    const auto result = capture / "unfinished.json";
    const auto log = capture / "unfinished.log";
    auto command = "\"" + tool.string() + "\" \"" + capture.string() + "\" --no-release > \"" + result.string() + "\" 2> \"" + log.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const auto status = std::system(command.c_str());
#ifdef _WIN32
    const auto code = status;
#else
    const auto code = status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    const auto errors = readFile(log);
    const std::string errorText(reinterpret_cast<const char*>(errors.data()), errors.size());
    check(code == 3, "the replay with unfinished work exited with " + std::to_string(code) + ": " + errorText);
    check(errorText.find("(REWIND, control 0x0)") != std::string::npos, "the replay did not report the blocking REWIND: " + errorText);
    const auto report = readFile(result);
    const std::string_view reportText(reinterpret_cast<const char*>(report.data()), report.size());
    check(reportText.find("\"unfinished\":") != std::string::npos && reportText.find("\"unfinished\":0,") == std::string::npos,
        "the replay report does not count the unfinished submission");
}

void testSharedRewindTail() {
    const auto layout = allocate();
    auto output = std::make_shared<HeldOutput>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    AgcDriverTrackRewindTails_nid_postfix();
    auto* const words = layout.firstCommands;
    auto buffer = commands(words);
    auto* const control = sceAgcDcbRewind(&buffer, 0) + 1;
    const std::array<std::uint32_t, 6> flip{AgcDriver::FlipPacketHeader, Handle, 0, 1, 0, 0};
    std::memcpy(buffer.cursor_up, flip.data(), sizeof(flip));
    buffer.cursor_up += flip.size();
    Packet packet{words, static_cast<std::uint32_t>(buffer.cursor_up - words), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "the first submission of the REWIND buffer failed");
    check(sceAgcDriverSubmitDcb(&packet) == 0, "the second submission of the REWIND buffer failed");
    waitUntil([&] { return parkedOn(control); }, "the queue did not park at the unreleased REWIND");
    check(!AgcDriverRewindTailsUnread_nid_postfix(), "a tail behind an unreleased REWIND counts as unread");
    release(control);
    const bool held = output->WaitUntilHeld();
    const bool secondUnread = AgcDriverRewindTailsUnread_nid_postfix();
    output->Open();
    AgcDriverWaitIdle_nid_postfix();
    check(held, "the first submission's tail did not wait for flip room");
    check(secondUnread, "after the first of two submissions sharing a REWIND buffer copied its tail, the second submission's unread copy of the same tail was forgotten");
    check(!AgcDriverRewindTailsUnread_nid_postfix(), "a tail counts as unread after both submissions copied it");
    check(output->ready.load() == 2, "the flips in both copies of the tail did not run");
}


void testSettledBesideReleasedTail() {
    const auto layout = allocate();
    auto output = std::make_shared<Output>();
    AgcDriverRegisterVideoOutput_nid_postfix(Handle, output);
    AgcDriverTrackRewindTails_nid_postfix();
    auto* const control = submitRewound(layout.firstCommands, [](CommandBuffer&) {}, [&](CommandBuffer& buffer) { writeDone(buffer, layout.label); });
    waitUntil([&] { return parkedOn(control); }, "the queue did not park at the unreleased REWIND");
    check(AgcDriverHoldSettled_nid_postfix(10000), "the driver did not settle with its queue parked at an unreleased REWIND");
    release(control);
    const bool settledUnread = AgcDriverSettled_nid_postfix();
    AgcDriverReleaseSettled_nid_postfix();
    check(!settledUnread, "the driver counted as settled while a released REWIND tail was unread, so a replay holding it would wait for a tail its queue cannot copy");
    const bool settled = AgcDriverHoldSettled_nid_postfix(10000);
    const bool unread = AgcDriverRewindTailsUnread_nid_postfix();
    AgcDriverReleaseSettled_nid_postfix();
    check(settled, "the driver did not settle once its queue could copy the released REWIND tail");
    check(!unread, "a settled hold was taken while a released REWIND tail was unread");
    AgcDriverWaitIdle_nid_postfix();
    check(std::atomic_ref<std::uint32_t>(*layout.label).load() == Done, "the driver did not run the released REWIND tail");
}
}

int main(int argc, char** argv) {
    const std::string mode = argc == 3 ? argv[2] : "";
    const std::map<std::string, void (*)(const std::filesystem::path&)> rewound{
        {"rewind_store", testStoreAfterGatedCopy}, {"rewind_copy", testCopyInFlightAtDelta}, {"rewind_compute", testComputeWaitBehindRewind}, {"rewind_release", testReleaseDuringDelta}, {"rewind_fill", testFilledRewindTail}, {"rewind_split", testRewindFilledAcrossChunks}, {"wait_label", testLabelFromLaterSubmission}, {"until", testReplayEndedEarly}, {"fence_reuse", testFenceReused}, {"busy_queue", testQueueBusyPastPacing}, {"rewind_page", testRewindPageRestored}, {"allocation_ranges", testRegisteredRangeBoundaries}, {"gpu_only", testGpuOnlyRange}, {"mapper_window", testMapperWindowRange}, {"gpu_writable", testGpuWritableRange}, {"import_budget", testImportBudgetHeld}, {"steady_start", testSteadyStart}, {"store_reach_ceiling", testStoreReachCeiling}, {"rewind_after_last_call", testRewindReleasedAfterLastCall}, {"unfinished_exit", testUnfinishedReplayExits},
        {"capture_driver_failure", [](const std::filesystem::path& tool) { testCaptureStoppedByFailure(tool, false); }},
        {"capture_terminated", [](const std::filesystem::path& tool) { testCaptureStoppedByFailure(tool, true); }}};
    const std::map<std::string, void (*)(const std::filesystem::path&)> restored{
        {"rewind_chained", testChainedRewindGates}, {"rewind_page_start", testRewindControlAtPageStart}, {"rewind_zero_control", testZeroRewindControlRewritten}, {"rewind_zero_control_parked", testZeroRewindControlRestoredAtPark}, {"rewind_in_order", testEarlyReleaseRestoredInOrder}, {"rewind_from_worker", testReleaseBehindSubmissionOfAnotherThread}, {"rewind_kept_words", testRewindControlsKeptAnywhere},
        {"label_newer", testNewerLabelKept}, {"label_replaced", testReplacedLabelReleased}, {"label_reset", testResetLabelWritten}, {"label_pending", testPendingStoreAwaited}, {"label_staged", testStagedLabelStoredMeanwhile},
        {"source_in_flight", testSourceReadInFlight}, {"delta_beside_reads", testDeltaBesideReads}, {"release_behind_entry", testReleaseBehindEntry},
        {"multisample_depth", testMultisampleDepthPasses}, {"multisample_depth_faults", testMultisampleDepthFaults}, {"passes", testPassRecord}, {"single_sample_depth", testSingleSampleDepthPasses}, {"depth_before_capture", [](const std::filesystem::path& tool) { testDepthDrawnBeforeCapture(tool, false); }}, {"depth16_before_capture", [](const std::filesystem::path& tool) { testDepthDrawnBeforeCapture(tool, true); }}, {"depth16_in_each_pass", testDepth16DrawnInEachPass}, {"counted_draws", testCountedDraws}};
    if (argc != 2 && !(argc == 3 && (mode == "concurrent" || mode == "subpage" || mode == "pipelines" || mode == "reservation_error" || mode == "rewind" || mode == "rewind_reuse" || mode == "rewind_shared_tail" || mode == "rewind_settled_tail" || rewound.contains(mode) || restored.contains(mode)))) {
        std::fprintf(stderr, "usage: agc_driver_frame_replay_tests <agc_frame_replay> [concurrent|subpage|pipelines|reservation_error|rewind|rewind_store|rewind_copy|rewind_compute|rewind_release|rewind_fill|rewind_split|wait_label|until|fence_reuse|busy_queue|rewind_reuse|rewind_shared_tail|rewind_settled_tail|rewind_page|rewind_chained|rewind_page_start|rewind_zero_control|rewind_zero_control_parked|rewind_in_order|rewind_from_worker|rewind_kept_words|label_newer|label_replaced|label_reset|label_pending|label_staged|source_in_flight|delta_beside_reads|release_behind_entry|multisample_depth|multisample_depth_faults|single_sample_depth|depth_before_capture|depth16_before_capture|depth16_in_each_pass|counted_draws|allocation_ranges|gpu_only|passes|mapper_window|gpu_writable|import_budget|steady_start|store_reach_ceiling|rewind_after_last_call|unfinished_exit|capture_driver_failure|capture_terminated]\n");
        return 2;
    }
    int status = 0;
    try {
        if (!OpenVulkanTestDevice()) return VulkanTestSkipped;
        if (const auto test = rewound.find(mode); test != rewound.end()) {
            try {
                AgcDriver::DriverDetail::DriverTestAccess::OpenDevice();
            } catch (const std::exception& error) {
                if (std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr) throw;
                throw Inconclusive(std::string("no usable Vulkan device: ") + error.what());
            }
            test->second(argv[1]);
        } else if (mode == "concurrent") {
            testConcurrentCopies(argv[1]);
            testConcurrentRecords(argv[1]);
        } else if (mode == "subpage") testSubpageRanges(argv[1]);
        else if (mode == "reservation_error") testReservationError(argv[1]);
        else if (mode == "rewind") testParkedRewindReplays(argv[1]);
        else if (mode == "rewind_reuse") testRewindTargetReuse(argv[1]);
        else if (mode == "rewind_shared_tail") testSharedRewindTail();
        else if (mode == "rewind_settled_tail") testSettledBesideReleasedTail();
        else if (const auto test = restored.find(mode); test != restored.end()) test->second(argv[1]);
        else testCaptureAndReplay(argv[1], mode == "pipelines");
    } catch (const Inconclusive& error) {
        std::printf("skipped, %s\n", error.what());
        status = 77;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        status = 1;
    }
    try {
        AgcDriverShutdown_nid_postfix();
        if (mode == "capture_driver_failure" && status == 0) {
            std::fprintf(stderr, "FAILED shutdown: the injected driver failure was not propagated\n");
            return 1;
        }
    } catch (const std::exception& error) {
        if (mode != "capture_driver_failure" || std::string_view(error.what()) != CaptureFailure) {
            std::fprintf(stderr, "FAILED shutdown: %s\n", error.what());
            return 1;
        }
    }
    if (status != 0) return status;
    std::puts("frame replay tests passed");
    return 0;
}
