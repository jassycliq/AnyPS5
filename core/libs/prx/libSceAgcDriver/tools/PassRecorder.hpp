#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSRECORDER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSRECORDER_HPP

#include "PassInputWriter.hpp"
#include "PassRecord.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"
#include "prx/libSceAgcDriver/Execution/include/PacketObserver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace AgcDriver {

using MemoryRuns = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

enum class PassSize : std::uint8_t { Draw, Targets, Replay };

struct PassRecorderOptions {
    std::filesystem::path directory;
    std::filesystem::path reference;
    PassSize size = PassSize::Targets;
    std::set<std::string> content;
    bool everyContent = false;
    std::size_t frames = std::numeric_limits<std::size_t>::max();
    bool countDraws = false;
    bool meshQueries = false;
    std::vector<DrawProbe> probes;
    std::function<void(std::size_t)> flipped;
};

struct PassRecorderTotals {
    std::uint64_t entries = 0;
    std::uint64_t changedPages = 0;
    std::uint64_t unattributedPages = 0;
    std::uint64_t overwrittenPages = 0;
    std::uint64_t skipped = 0;
    std::uint64_t differingPasses = 0;
    std::uint64_t differingPages = 0;
    std::uint64_t outOfStepPages = 0;
    std::uint64_t unmatchedPasses = 0;
    std::size_t frames = 0;
};

class PassRecorder final : public IPacketObserver {
public:
    PassRecorder(PassRecorderOptions options, MemoryRuns captured, const FrameCaptureReader& capture);
    ~PassRecorder() override;
    PassRecorder(const PassRecorder&) = delete;
    PassRecorder& operator=(const PassRecorder&) = delete;

    void RegisterProgram(std::uint64_t header);
    void Start();
    bool Stopped() const { return stopped.load(std::memory_order_acquire); }
    void BeforePacket(const ObservedPacket& packet) override;
    void WorkInputs(std::uint32_t queue, const ObservedWork& work) override;
    void AfterWork(std::uint32_t queue, WorkOutcome outcome) override;
    void EndSubmission(std::uint32_t queue, std::uint64_t serial) override;
    void Write(std::string_view cause, const MemoryRuns& written, const std::function<void()>& write);
    PassRecorderTotals Finish();

private:
    class Step {
    public:
        void Acquire();
        void Release();

    private:
        std::mutex mutex;
        std::condition_variable freed;
        std::uint64_t issued = 0;
        std::uint64_t serving = 0;
    };

    struct Range {
        std::uint64_t begin;
        std::uint64_t end;
        std::size_t firstPage;
    };

    struct PageChange {
        std::uint64_t address;
        std::uint64_t before;
        std::uint64_t after;
    };

    struct DepthPlane {
        std::uint64_t begin;
        std::vector<std::byte> bytes;

        std::uint64_t End() const { return begin + bytes.size(); }
    };

    struct Program {
        std::uint32_t bytes;
        std::uint32_t type;
        std::uint64_t hash;
    };

    using RegisterValues = std::vector<std::pair<std::uint32_t, std::uint32_t>>;
    using StagePrograms = std::vector<std::pair<std::string_view, std::uint64_t>>;

    struct Pass {
        std::string id;
        std::string_view kind;
        std::size_t last = 0;
        std::uint64_t work = 0;
        std::uint64_t empty = 0;
        std::uint64_t skipped = 0;
        std::map<std::pair<std::string_view, std::uint64_t>, std::uint64_t> programs;
        StagePrograms bound;
        RegisterValues targets;
        MemoryRuns stores;
        std::string groups;
        std::optional<std::uint64_t> contentBefore;
    };

    struct Lane {
        bool holds = false;
        std::uint64_t submissions = 0;
        std::optional<Pass> open;
        Registers shader;
        Registers context;
        Registers userConfig;
    };

    struct Timing;

    Lane& laneOf(std::uint32_t queue);
    void watch(const ObservedPacket& packet);
    void begin(Lane& lane, const ObservedPacket& packet, std::string_view kind);
    void end(std::uint32_t queue, Lane& lane);
    void release(Lane& lane);
    void addWork(Lane& lane, const ObservedPacket& packet, const StagePrograms& stages);
    void addStores(Lane& lane, const ObservedPacket& packet, std::span<const Pm4::PacketStore> stores);
    void writePacket(Lane& lane, const ObservedPacket& packet);
    bool holds(std::uint64_t address, std::uint64_t bytes) const;
    std::string argumentList(const DrawCounts::Arguments& arguments) const;
    void writeDraws(const std::string& pass);
    void writeEntry(std::string entry, const std::vector<PageChange>& changes);
    void finishRecord();

    void flush() const;
    std::vector<PageChange> scan(Timing& timing, bool whole);
    std::vector<PageChange> compare(std::vector<MemoryRuns>& perRange, Timing& timing);
    void addDrawnDepth(std::vector<PageChange>& changes);
    const std::byte* contentOf(std::uint64_t address, std::size_t index) const;
    std::uint64_t digestOf(std::uint64_t begin, std::uint64_t end) const;
    std::pair<std::uint64_t, std::uint64_t> pageSpan(const Range& range, std::uint64_t page) const;
    const Range* rangeOf(std::uint64_t address, std::uint64_t bytes) const;
    void noteStore(std::uint64_t address, std::uint64_t bytes, bool clock);
    std::string gpuOnly();
    std::uint64_t storeContent();
    std::string followReference(const std::string& id, const std::vector<PageChange>& changes);
    std::size_t digestIndex(std::uint64_t page) const;
    StagePrograms graphicsPrograms(const Registers& shader, const Registers& context);
    std::string programList(const Pass& pass);
    ProgramHashes programHashes(const StagePrograms& stages);
    std::string dispatchGroups(const ObservedPacket& packet) const;

    PassRecorderOptions options;
    std::vector<Range> ranges;
    std::vector<std::uint64_t> digests;
    std::vector<std::uint64_t> memoryDigests;
    std::vector<DepthPlane> depthPlanes;
    std::uint64_t depthRead = 0;
    std::vector<std::uint64_t> stored;
    std::vector<std::uint8_t> gpuWritten;
    std::uint64_t since = 0;
    std::map<std::uint64_t, std::uint64_t> clocks;
    MemoryRuns remasked;
    MemoryRuns ownedByGpu;
    Step step;
    std::atomic<bool> stopped{true};
    std::mutex lanesMutex;
    std::map<std::uint32_t, Lane> lanes;
    std::mutex programsMutex;
    std::map<std::uint64_t, Program> programs;
    std::ofstream passes;
    std::ofstream packets;
    std::unique_ptr<PassInputWriter> inputs;
    std::ofstream pages;
    std::ofstream timings;
    std::ofstream draws;
    std::unique_ptr<FrameCaptureWriter> content;
    std::unique_ptr<PassRecord> reference;
    std::unique_ptr<RecordedMemory> referenceMemory;
    std::vector<std::uint64_t> startDigests;
    std::uint64_t contentGroup = 0;
    std::uint64_t pagesWritten = 0;
    std::uint64_t writes = 0;
    PassRecorderTotals totals;
};

}

#endif
