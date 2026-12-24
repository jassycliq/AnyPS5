#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMPUTEPREWARM_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMPUTEPREWARM_HPP

#include "prx/libSceAgcDriver/Execution/include/PrewarmGate.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ComputePrewarmManifest.hpp"
#include "Recompiler.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace AgcDriver {

class VulkanDevice;

namespace ComputePrewarm {

using ProgramKey = Graphics::PrewarmManifest::ProgramKey;

[[nodiscard]] ProgramKey KeyOf(const ShaderRecompiler::RecompileRequest& request);
[[nodiscard]] std::optional<ProgramKey> KeyOfWords(std::span<const std::uint64_t> requestWords);

void Offer(const ShaderRecompiler::RecompileRequest& request, const std::shared_ptr<const ShaderRecompiler::SourceHandle>& handle);
void RecordUse(const ShaderRecompiler::RecompileResult& shader);
void NoteUsed();
void NoteRefusedAtUse();
void NoteUnused(std::uint64_t pipelines, std::uint64_t giants);
void NotePresent();
[[nodiscard]] bool ProcessRunningFrom(const std::filesystem::path& image);
[[nodiscard]] std::optional<std::string> BusyReason(std::span<const std::filesystem::path> files, std::span<const std::filesystem::path> processes);

class Run {
public:
    virtual ~Run() = default;
    virtual void Stop() = 0;
    virtual void StopForReplacement() = 0;
};

enum class Mode { Game, Precompile };

[[nodiscard]] std::shared_ptr<Run> Start(VulkanDevice& device, Mode mode = Mode::Game);
void WaitIdle();
void Flush();
void StopDiagnosticOutput();

struct Counters {
    std::uint64_t predicted = 0;
    std::uint64_t waiting = 0;
    std::uint64_t queued = 0;
    std::uint64_t running = 0;
    std::uint64_t built = 0;
    std::uint64_t present = 0;
    std::uint64_t used = 0;
    std::uint64_t refusedIds = 0;
    std::uint64_t refusedShape = 0;
    std::uint64_t refusedPush = 0;
    std::uint64_t refusedClasses = 0;
    std::uint64_t failed = 0;
    std::uint64_t refusedAtUse = 0;
    std::uint64_t unattributed = 0;
    std::uint64_t memoryHeld = 0;
    std::uint64_t recordedPipelines = 0;
    std::uint64_t recordedPrograms = 0;
    std::uint64_t unused = 0;
    std::uint64_t lowestFreeBytes = 0;
    std::uint64_t reservedBytes = 0;
    std::uint64_t lowestCommitBytes = 0;
    std::uint64_t peakRunning = 0;
    // Predicted pipelines whose record was made with an earlier constant numbering, those of them that lacked a
    // constant this build has, and how many constants were given 0 for that.
    std::uint64_t renumberedPipelines = 0;
    std::uint64_t filledPipelines = 0;
    std::uint64_t filledIds = 0;
    // SPIR-V words of the modules built here and of the modules their pipelines were recorded with, and the time the builds took.
    std::uint64_t builtWords = 0;
    std::uint64_t recordedWords = 0;
    std::uint64_t buildNanoseconds = 0;
};

[[nodiscard]] Counters Totals();

[[nodiscard]] inline std::uint32_t DefaultPrecompileWorkers() { return PrecompileWorkersFor(std::thread::hardware_concurrency()); }

struct PrecompileOptions {
    std::uint32_t workers = DefaultPrecompileWorkers();
    std::optional<std::uint64_t> reserveBytes;
    bool listOnly = false;
    std::optional<std::uint64_t> untilPresent;
    std::function<std::optional<std::string>()> busy;
};

struct PrecompileSummary {
    std::uint64_t programs = 0;
    std::uint64_t programsPrepared = 0;
    std::uint64_t programsFailed = 0;
    std::uint64_t programsOtherTarget = 0;
    // Program records whose key differs under this build's compute target, those of them with the
    // same code, and the program and pipeline records given this build's key before the precompile.
    std::uint64_t programsKeyedElsewhere = 0;
    std::uint64_t programsKeyedElsewhereSameCode = 0;
    std::uint64_t programsRekeyed = 0;
    std::uint64_t pipelinesRekeyed = 0;
    std::uint64_t predictions = 0;
    std::vector<std::uint64_t> programFirstUses;
    std::optional<Graphics::PrewarmManifest::PresentStop> stop;
    std::uint64_t leftOut = 0;
    std::optional<std::string> busy;
    Counters counters;
};

[[nodiscard]] PrecompileSummary Precompile(VulkanDevice& device, const PrecompileOptions& options);

struct ImportSummary {
    std::uint64_t sourceVersion = 0;
    std::uint64_t journalPipelines = 0;
    std::uint64_t linkedPipelines = 0;
    std::uint64_t pipelineRecords = 0;
    std::uint64_t programRecords = 0;
    std::uint64_t programsUnparsed = 0;
    std::uint64_t specializedEntries = 0;
    std::uint64_t variantEntries = 0;
    std::uint64_t laterVersions = 0;
    bool inManifest = false;
};

[[nodiscard]] std::optional<ImportSummary> ImportVersionFolder(const std::filesystem::path& folder, const std::filesystem::path& manifest, const ShaderRecompiler::SpirvTarget* computeTarget32, const ShaderRecompiler::SpirvTarget* computeTarget64);

}

}

#endif
