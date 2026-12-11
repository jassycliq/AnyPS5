#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_FRAMECAPTURE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_FRAMECAPTURE_HPP

#include "SceShaders.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace AgcDriver {

enum class FrameCallKind : std::uint32_t {
    RegisterShader = 1,
    ResolveShaderAbi,
    ResolveGraphicsAbi,
    ResolveGraphicsStagesAbi,
    RegisterVideoOutput,
    SetTessellationFactorRing,
    Submit,
    Flip,
    ReserveEopFlip,
    Suspend,
    Memory,
    FrameStart,
    End,
    DisplayBuffer,
    UnregisterVideoOutput,
};

struct FrameCall {
    FrameCallKind kind = FrameCallKind::End;
    std::uint64_t ordinal = 0;
    std::uint64_t timeNs = 0;
    std::uint64_t thread = 0;
    std::uint64_t accepted = 0;
    std::uint64_t completed = 0;
    std::uint32_t queue = 0;
    std::uint32_t flags = 0;
    bool cpuFlip = false;
    std::uint64_t address = 0;
    std::uint64_t size = 0;
    std::vector<std::uint64_t> values;
    std::vector<ShaderRegister> context;
    std::vector<ShaderRegister> primitive;
};

enum class FrameMemoryKind : std::uint32_t { Range = 1, Snapshot, Delta, Reference };

enum class FrameRangeKind : std::uint32_t { Watched = 1, Unwatched, Section, Alias, File, Host };

struct FrameRangeAccess {
    static constexpr std::uint32_t Readable = 1;
    static constexpr std::uint32_t Writable = 2;
    static constexpr std::uint32_t Gpu = 4;
    static constexpr std::uint32_t GpuWritable = 8;
};

struct FrameMemoryChunk {
    FrameMemoryKind kind = FrameMemoryKind::Range;
    FrameRangeKind rangeKind = FrameRangeKind::Watched;
    std::uint32_t protection = 0;
    std::uint32_t access = 0;
    std::uint64_t group = 0;
    std::uint64_t completed = 0;
    std::uint64_t address = 0;
    std::uint64_t bytes = 0;
    std::uint64_t compressedBytes = 0;
    std::uint64_t offset = 0;
};

class FrameCaptureWriter {
public:
    static constexpr std::string_view CallsName = "calls.bin";
    static constexpr std::string_view MemoryName = "memory.bin";
    static constexpr std::string_view HeaderName = "capture.json";
    static constexpr std::string_view CallsMagic = "aps5-frame-calls 2\n";
    static constexpr std::uint32_t CallsVersionResumed = 5;
    static constexpr std::string_view CallsMagicResumed = "aps5-frame-calls 5\n";
    static constexpr std::string_view CallsMagicV1 = "aps5-frame-calls 1\n";
    static constexpr std::string_view MemoryMagic = "aps5-frame-memory 1\n";
    static constexpr std::size_t BlockBytes = 64u * 1024u;
    static constexpr std::size_t ChunkBytes = 4u * 1024u * 1024u;

    explicit FrameCaptureWriter(const std::filesystem::path& directory, int level = 1, std::uint32_t callsFormat = 2);
    FrameCaptureWriter(const FrameCaptureWriter&) = delete;
    FrameCaptureWriter& operator=(const FrameCaptureWriter&) = delete;

    void WriteCall(const FrameCall& call);
    std::streamoff WriteRange(std::uint64_t address, std::uint64_t bytes, FrameRangeKind kind, std::uint32_t protection, std::uint32_t access, std::streamoff replace = -1);
    std::uint64_t WriteSnapshot(std::uint64_t address, std::span<const std::byte> bytes);
    void WriteDelta(std::uint64_t group, std::uint64_t completed, std::uint64_t address, std::span<const std::byte> bytes);
    void WriteReference(std::uint64_t index, std::uint64_t address, std::span<const std::byte> pixels);
    void Finish(std::string_view header);

    std::uint64_t RawBytes() const;
    std::uint64_t StoredBytes() const;
    const std::filesystem::path& Directory() const;

private:
    void writeChunk(const FrameMemoryChunk& chunk, std::span<const std::byte> payload);
    std::vector<std::byte> compress(std::span<const std::byte> bytes) const;

    std::filesystem::path directory;
    int level;
    mutable std::mutex mutex;
    std::ofstream calls;
    std::ofstream memory;
    std::uint64_t rawBytes = 0;
    std::uint64_t storedBytes = 0;
    bool finished = false;
};

class FrameCaptureReader {
public:
    explicit FrameCaptureReader(const std::filesystem::path& directory);
    ~FrameCaptureReader();

    const std::vector<FrameCall>& Calls() const;
    const std::vector<FrameMemoryChunk>& Chunks() const;
    const std::string& Header() const;
    std::uint32_t Version() const;
    bool Truncated() const;
    void Read(const FrameMemoryChunk& chunk, std::span<std::byte> destination) const;
    std::vector<std::byte> Read(const FrameMemoryChunk& chunk) const;

private:
    struct Stream;

    std::unique_ptr<Stream> takeStream() const;
    void returnStream(std::unique_ptr<Stream> stream) const;

    std::filesystem::path memoryPath;
    mutable std::mutex streamMutex;
    mutable std::vector<std::unique_ptr<Stream>> streams;
    std::vector<FrameCall> calls;
    std::vector<FrameMemoryChunk> chunks;
    std::string header;
    std::uint32_t version = 2;
    bool truncated = false;
};

class FrameSettleWatch {
public:
    enum class Verdict { Wait, Still, Limit };
    static constexpr std::chrono::milliseconds StillTimeout{10000};
    static constexpr std::chrono::milliseconds Limit{600000};

    FrameSettleWatch(std::chrono::steady_clock::time_point now, std::uint64_t completed, std::chrono::milliseconds still = StillTimeout, std::chrono::milliseconds limit = Limit)
        : began(now), progressed(now), completed(completed), still(still), limit(limit) {}

    Verdict Observe(std::chrono::steady_clock::time_point now, std::uint64_t completedNow, bool running) {
        if (running || completedNow != completed) {
            completed = completedNow;
            progressed = now;
        }
        if (now - began >= limit) return Verdict::Limit;
        if (now - progressed >= still) return Verdict::Still;
        return Verdict::Wait;
    }

    std::chrono::steady_clock::duration Waited(std::chrono::steady_clock::time_point now) const { return now - began; }

private:
    std::chrono::steady_clock::time_point began;
    std::chrono::steady_clock::time_point progressed;
    std::uint64_t completed = 0;
    std::chrono::milliseconds still;
    std::chrono::milliseconds limit;
};

class FrameSteadyGate {
public:
    FrameSteadyGate(std::uint64_t frames, std::chrono::milliseconds minimum, std::chrono::milliseconds maximum) : frames(frames), minimum(minimum), maximum(maximum) {
        if (frames == 0 || maximum.count() <= 0 || minimum > maximum) throw std::invalid_argument("frame capture: APS5_FRAME_CAPTURE_STEADY needs <frames>:<minimum ms>:<maximum ms> with at least one frame and a minimum not above the maximum");
    }

    static std::optional<FrameSteadyGate> Parse(const char* text) {
        if (text == nullptr || *text == '\0') return std::nullopt;
        const std::string value(text);
        const auto first = value.find(':');
        const auto second = first == std::string::npos ? std::string::npos : value.find(':', first + 1);
        const auto number = [&](std::size_t begin, std::size_t end) -> std::uint64_t {
            const auto part = value.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
            if (part.empty() || part.find_first_not_of("0123456789") != std::string::npos) throw std::invalid_argument("frame capture: APS5_FRAME_CAPTURE_STEADY is not <frames>:<minimum ms>:<maximum ms>: " + value);
            return std::stoull(part);
        };
        if (second == std::string::npos) number(0, 0);
        return FrameSteadyGate(number(0, first), std::chrono::milliseconds(number(first + 1, second)), std::chrono::milliseconds(number(second + 1, std::string::npos)));
    }

    bool Observe(std::chrono::steady_clock::duration frame) {
        run = frame >= minimum && frame <= maximum ? run + 1 : 0;
        return run >= frames;
    }

    void Reset() { run = 0; }
    std::uint64_t Run() const { return run; }
    std::uint64_t Frames() const { return frames; }
    std::chrono::milliseconds Minimum() const { return minimum; }
    std::chrono::milliseconds Maximum() const { return maximum; }

private:
    std::uint64_t frames;
    std::chrono::milliseconds minimum;
    std::chrono::milliseconds maximum;
    std::uint64_t run = 0;
};

std::string_view FrameCallName(FrameCallKind kind);
bool AllZero(std::span<const std::byte> bytes);
using GuestRead = void (*)(std::uint64_t address, std::span<std::byte> destination);
std::uint64_t ReadAroundRanges(std::uint64_t address, std::span<std::byte> bytes, std::span<const std::pair<std::uint64_t, std::uint64_t>> skipped, GuestRead read);

}

#endif
