#include "prx/libSceAgcDriver/Execution/include/ComputePrewarm.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceOverlay.hpp"
#include "prx/libSceAgcDriver/Execution/include/PrewarmGate.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/HostMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Pipeline.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "CacheKey.hpp"
#include "CompiledVariant.hpp"
#include "ControlFlow/RequestSerializer.hpp"
#include "PipelineSpecialization.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#endif
#ifdef __APPLE__
#include <pthread.h>
#include <sys/qos.h>
#endif

namespace AgcDriver::ComputePrewarm {

namespace {

namespace Manifest = Graphics::PrewarmManifest;

constexpr std::uint64_t GiantWords = 500000u;
constexpr auto RecentReservation = std::chrono::seconds(10);

std::uint64_t configured(const char* name, std::uint64_t fallback) {
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') return fallback;
    char* end = nullptr;
    errno = 0;
    const auto value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || std::strchr(text, '-') != nullptr || errno == ERANGE) throw std::runtime_error(std::string("AGC prewarm: ") + name + " must be a whole number");
    return value;
}

bool otherVersionFolders(const std::filesystem::path& root, std::uint64_t version) {
    char own[17];
    std::snprintf(own, sizeof(own), "%016llx", static_cast<unsigned long long>(version));
    std::error_code error;
    for (std::filesystem::directory_iterator entry(root, error), end; !error && entry != end; entry.increment(error)) {
        const auto name = entry->path().filename().string();
        std::error_code entryError;
        if (name.size() != 16u || name == own || name.find_first_not_of("0123456789abcdef") != std::string::npos) continue;
        if (std::filesystem::exists(entry->path() / "pipelines.journal", entryError)) return true;
    }
    return false;
}

std::optional<std::uint64_t> contextHashOfComputeWords(std::span<const std::uint64_t> words) {
    using Key = ShaderRecompiler::RecompileCacheKey;
    if (words.size() < 4u || words[1] != static_cast<std::uint64_t>(ShaderRecompiler::ShaderStage::Compute)) return std::nullopt;
    std::size_t position = 4u;
    if (position < words.size() && words[position] == Key::NanMarker) ++position;
    const auto start = position;
    bool ok = position <= words.size();
    const auto skip = [&](std::uint64_t count) {
        if (!ok || count > words.size() - position) ok = false;
        else position += static_cast<std::size_t>(count);
    };
    const auto take = [&]() -> std::uint64_t {
        if (!ok || position >= words.size()) {
            ok = false;
            return 0;
        }
        return words[position++];
    };
    skip(3u);
    const auto compute = take();
    if (compute > 1u) return std::nullopt;
    if (compute == 1u) skip(13u);
    if (take() != 0u || take() != 0u) return std::nullopt;
    const auto floatMode = take();
    if (floatMode > 1u) return std::nullopt;
    if (floatMode == 1u) skip(4u);
    skip(3u);
    skip(take());
    skip(take());
    if (!ok) return std::nullopt;
    std::uint64_t hash = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t word) { hash = (hash ^ word) * 0x100000001b3ull; };
    mix(words[0]);
    mix(words[1]);
    for (std::size_t index = start; index < position; ++index) mix(words[index]);
    return hash;
}

struct OwnedRequest {
    ShaderRecompiler::RecompileRequest request{};
    std::vector<std::uint32_t> code;
    std::vector<std::byte> header;
    std::vector<std::uint32_t> userData;
    std::vector<std::uint32_t> fallbacks;
    std::vector<std::uint32_t> splitState;
    std::vector<std::vector<std::byte>> regionBytes;
    std::vector<ShaderRecompiler::MemoryRegion> regions;
    std::vector<std::uint32_t> capabilities;
    std::vector<std::string> extensionStorage;
    std::vector<std::string_view> extensions;
};

std::shared_ptr<OwnedRequest> own(const ShaderRecompiler::RecompileRequest& source) {
    auto owned = std::make_shared<OwnedRequest>();
    owned->request = source;
    owned->request.graphics.reset();
    owned->code.assign(source.shader.code.begin(), source.shader.code.end());
    owned->header.assign(source.shader.header.begin(), source.shader.header.end());
    owned->userData.assign(source.context.userData.begin(), source.context.userData.end());
    owned->fallbacks.assign(source.context.linkedCallFallbacks.begin(), source.context.linkedCallFallbacks.end());
    owned->splitState.assign(source.context.splitState.begin(), source.context.splitState.end());
    owned->regionBytes.reserve(source.context.memory.size());
    owned->regions.reserve(source.context.memory.size());
    for (const auto& region : source.context.memory) {
        const auto& bytes = owned->regionBytes.emplace_back(region.bytes.begin(), region.bytes.end());
        owned->regions.push_back({region.guestAddress, bytes});
    }
    owned->capabilities.assign(source.target.supportedCapabilities.begin(), source.target.supportedCapabilities.end());
    owned->extensionStorage.assign(source.target.supportedExtensions.begin(), source.target.supportedExtensions.end());
    for (const auto& extension : owned->extensionStorage) owned->extensions.push_back(extension);
    owned->request.shader.code = owned->code;
    owned->request.shader.header = owned->header;
    owned->request.context.userData = owned->userData;
    owned->request.context.linkedCallFallbacks = owned->fallbacks;
    owned->request.context.splitState = owned->splitState;
    owned->request.context.memory = std::span<const ShaderRecompiler::MemoryRegion>(owned->regions);
    owned->request.target.supportedCapabilities = owned->capabilities;
    owned->request.target.supportedExtensions = owned->extensions;
    return owned;
}

struct ProgramState {
    ProgramKey key;
    std::shared_ptr<const ShaderRecompiler::SourceHandle> handle;
    std::shared_ptr<OwnedRequest> owned;
    std::uint64_t codeAddress = 0;
};

struct Job {
    std::shared_ptr<ProgramState> program;
    std::shared_ptr<const Manifest::PipelineRecord> record;
};

// APS5_TRACE_PREWARM_REFUSALS: names what a record the precompile refused lacks, for the first 64:
// the SpecId decorations (raw ids) its module declares that the record holds no value for (read before the
// build adapts the record to this build's conventions, so ids that adaptation supplies may be named
// too), or its push bytes against the module's push data use.
void traceRefusal(ShaderRecompiler::RecordedRefusal refusal, const ProgramState& program, const Manifest::PipelineRecord& record) {
    static const bool trace = std::getenv("APS5_TRACE_PREWARM_REFUSALS") != nullptr;
    if (!trace || program.handle == nullptr || program.handle->artifact == nullptr) return;
    if (refusal != ShaderRecompiler::RecordedRefusal::SpecializationIds && refusal != ShaderRecompiler::RecordedRefusal::PushConstants) return;
    static std::atomic<std::uint32_t> printed{0};
    if (printed.fetch_add(1, std::memory_order_relaxed) >= 64u) return;
    const auto& variant = *program.handle->artifact;
    if (refusal == ShaderRecompiler::RecordedRefusal::PushConstants) {
        std::fprintf(stderr, "[prewarm] refused by push constants: program 0x%llx, sequence %llu: the record has %llu push bytes, the module %s push data\n", static_cast<unsigned long long>(program.codeAddress), static_cast<unsigned long long>(record.sequence), static_cast<unsigned long long>(record.pushBytes), variant.bindings.layout.UsesPushData() ? "uses" : "does not use");
        return;
    }
    std::set<std::uint32_t> recorded;
    for (const auto& constant : record.constants) recorded.insert(constant.id);
    const auto words = variant.artifact.spirv.Words();
    std::string missing;
    std::size_t count = 0;
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto wordCount = words[cursor] >> 16u;
        if (wordCount == 0u || wordCount > words.size() - cursor) break;
        if ((words[cursor] & 0xffffu) == 71u && wordCount == 4u && words[cursor + 2u] == 1u) {
            const auto id = words[cursor + 3u];
            if (!ShaderRecompiler::PipelineSpecialization::IsWorkgroupOffset(id) && !ShaderRecompiler::PipelineSpecialization::IsAtomicLockTable(id) && !recorded.contains(id) && ++count <= 8u) missing += " " + std::to_string(id);
        }
        cursor += wordCount;
    }
    std::fprintf(stderr, "[prewarm] refused by specialization ids: program 0x%llx, sequence %llu: %llu declared ids without a recorded value:%s%s (%llu recorded)\n", static_cast<unsigned long long>(program.codeAddress), static_cast<unsigned long long>(record.sequence), static_cast<unsigned long long>(count), missing.c_str(), count > 8u ? " ..." : "", static_cast<unsigned long long>(record.constants.size()));
}

struct PredictedProgram {
    Manifest::ProgramRecord record;
    std::uint64_t predictions = 0;
    std::uint64_t firstUse = 0;
};

struct Atomics {
    std::atomic<std::uint64_t> predicted{0};
    std::atomic<std::uint64_t> built{0};
    std::atomic<std::uint64_t> present{0};
    std::atomic<std::uint64_t> used{0};
    std::atomic<std::uint64_t> refusedIds{0};
    std::atomic<std::uint64_t> renumberedPipelines{0};
    std::atomic<std::uint64_t> filledPipelines{0};
    std::atomic<std::uint64_t> filledIds{0};
    std::atomic<std::uint64_t> builtWords{0};
    std::atomic<std::uint64_t> recordedWords{0};
    std::atomic<std::uint64_t> buildNanoseconds{0};
    std::atomic<std::uint64_t> refusedShape{0};
    std::atomic<std::uint64_t> refusedPush{0};
    std::atomic<std::uint64_t> refusedClasses{0};
    std::atomic<std::uint64_t> failed{0};
    std::atomic<std::uint64_t> refusedAtUse{0};
    std::atomic<std::uint64_t> unattributed{0};
    std::atomic<std::uint64_t> memoryHeld{0};
    std::atomic<std::uint64_t> recordedPipelines{0};
    std::atomic<std::uint64_t> recordedPrograms{0};
    std::atomic<std::uint64_t> unused{0};
    std::atomic<std::uint64_t> offerFailures{0};
    std::atomic<std::uint64_t> lowestFree{0};
    std::atomic<std::uint64_t> lowestCommit{0};
    std::atomic<std::uint64_t> peakRunning{0};
};

void lowerThisThread() {
#ifdef _WIN32
    if (!SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)) std::fprintf(stderr, "[prewarm] worker priority not lowered (error %lu)\n", GetLastError());
#elif defined(__APPLE__)
    if (const int error = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0); error != 0) std::fprintf(stderr, "[prewarm] worker priority not lowered (error %d)\n", error);
#endif
}

void restoreThisThread() {
#ifdef _WIN32
    if (!SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL)) std::fprintf(stderr, "[prewarm] worker priority not restored (error %lu)\n", GetLastError());
#elif defined(__APPLE__)
    if (const int error = pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0); error != 0) std::fprintf(stderr, "[prewarm] worker priority not restored (error %d)\n", error);
#endif
}

class LoweredWhileBuilding {
public:
    explicit LoweredWhileBuilding(bool lower) : lowered(lower) {
        if (lowered) lowerThisThread();
    }
    ~LoweredWhileBuilding() {
        if (lowered) restoreThisThread();
    }
    LoweredWhileBuilding(const LoweredWhileBuilding&) = delete;
    LoweredWhileBuilding& operator=(const LoweredWhileBuilding&) = delete;

private:
    bool lowered;
};

std::function<void()> boostForThisThread() {
#ifdef _WIN32
    const HANDLE opened = OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, FALSE, GetCurrentThreadId());
    if (opened == nullptr) return {};
    const std::shared_ptr<void> handle(opened, [](void* value) { CloseHandle(static_cast<HANDLE>(value)); });
    return [handle] { SetThreadPriority(static_cast<HANDLE>(handle.get()), THREAD_PRIORITY_NORMAL); };
#else
    return {};
#endif
}

class RunImpl;

class Service {
public:
    static Service& Instance() {
        static auto* service = new Service;
        return *service;
    }

    [[nodiscard]] bool Enabled() const { return enabled; }

    void EnsureLoaded() {
        std::call_once(loadOnce, [&] {
            loadStarted.store(true, std::memory_order_relaxed);
            try {
                load();
            } catch (const std::exception& error) {
                std::fprintf(stderr, "[prewarm] cannot read %s: %s; recording only\n", path.string().c_str(), error.what());
            }
        });
    }

    void Offer(const ShaderRecompiler::RecompileRequest& request, const std::shared_ptr<const ShaderRecompiler::SourceHandle>& handle) {
        EnsureLoaded();
        const auto key = KeyOf(request);
        const auto variantId = ShaderRecompiler::GetPreparedArtifact(*handle).variantId;
        bool writeProgram = false;
        bool predict = false;
        {
            std::lock_guard lock(mutex);
            variantKeys[variantId] = key;
            if (!offered.insert(key).second) return;
            writeProgram = !precompiling && currentPrograms.insert(key).second;
            predict = predicting && predictions.contains(key);
        }
        if (!writeProgram && !predict) return;
        auto owned = own(request);
        if (writeProgram) {
            counters.recordedPrograms.fetch_add(1, std::memory_order_relaxed);
            writer().Enqueue([owned, key, version = version] {
                Manifest::ProgramRecord record;
                record.sourceVersion = version;
                record.key = key;
                record.waveSize = owned->request.context.waveSize;
                record.flags = Manifest::ProgramHasRequest;
                record.request = ShaderRecompiler::RequestSerializer{}.Serialize(owned->request);
                return std::optional<Manifest::Record>(Manifest::Encode(record));
            });
        }
        if (!predict) return;
        std::lock_guard lock(mutex);
        const auto found = predictions.find(key);
        if (found == predictions.end()) return;
        auto program = std::make_shared<ProgramState>();
        program->key = key;
        program->handle = handle;
        program->owned = std::move(owned);
        program->codeAddress = request.shader.codeAddress;
        for (const auto& record : found->second) ready.push_back({program, record});
        counters.predicted.fetch_add(found->second.size(), std::memory_order_relaxed);
        predictions.erase(found);
        std::ranges::stable_sort(ready, {}, [](const Job& job) { return job.record->sequence; });
        changed.notify_all();
    }

    void RecordUse(const ShaderRecompiler::RecompileResult& shader) {
        std::optional<ProgramKey> key;
        {
            std::lock_guard lock(mutex);
            if (const auto found = variantKeys.find(shader.variantId); found != variantKeys.end()) key = found->second;
        }
        if (!key.has_value() || (shader.moduleSpecialization == nullptr && shader.specializationId != 0u)) {
            counters.unattributed.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        auto record = std::make_shared<Manifest::PipelineRecord>();
        record->sourceVersion = version;
        record->key = *key;
        record->spirvWords = shader.spirv.size();
        record->identity = Graphics::DescribedPipelineIdentity(shader);
        record->pushBytes = static_cast<std::uint32_t>(shader.pushConstants.size());
        record->hostSubgroupSize = shader.hostSubgroupSize;
        record->flags = (shader.moduleSpecialization != nullptr ? Manifest::PipelineSpecialized : 0u) | (shader.fullSubgroups ? Manifest::PipelineFullSubgroups : 0u) | (shader.dispatchThreadLimit ? Manifest::PipelineDispatchThreadLimit : 0u) | (shader.bindlessHeap ? Manifest::PipelineBindlessHeap : 0u) | (shader.bdaWrites ? Manifest::PipelineBdaWrites : 0u) | (shader.imageTableShader != 0u ? Manifest::PipelineImageTableShader : 0u) | (shader.splitStateLanes != 0u ? Manifest::PipelineSplitState : 0u);
        record->scratchPoolSlotDwords = shader.scratchPoolSlotDwords;
        record->workgroupMemoryDwords = shader.workgroupMemoryDwords;
        if (shader.moduleSpecialization != nullptr) {
            record->classes = shader.moduleSpecialization->classes;
            record->constants = shader.moduleSpecialization->constants;
        }
        record->bindings = ShaderRecompiler::RecordedBindingsOf(shader);
        const auto hash = Manifest::PipelineRecordHash(*record);
        {
            std::lock_guard lock(mutex);
            if (!recordHashes.insert(hash).second) return;
            record->sequence = nextSequence++;
            currentPipelines.insert({record->key, Manifest::SpecializationHash(record->classes, record->constants)});
        }
        counters.recordedPipelines.fetch_add(1, std::memory_order_relaxed);
        writer().Enqueue([record] { return std::optional<Manifest::Record>(Manifest::Encode(*record)); });
    }

    void NotePresent() {
        const auto present = presents.fetch_add(1, std::memory_order_relaxed) + 1u;
        if (!Manifest::PresentMilestone(present)) return;
        EnsureLoaded();
        Manifest::MilestoneRecord record;
        {
            std::lock_guard lock(mutex);
            if (precompiling || !milestonesRecorded.insert(present).second) return;
            record = {version, present, nextSequence - 1u};
        }
        writer().Enqueue([record] { return std::optional<Manifest::Record>(Manifest::Encode(record)); });
    }

    std::optional<Manifest::PresentStop> KeepUsedByPresent(std::uint64_t present, std::uint64_t& leftOut) {
        std::lock_guard lock(mutex);
        if (predictedVersions.empty()) return std::nullopt;
        const auto stop = Manifest::StopAtPresent(milestones, predictedVersions.front(), present);
        for (auto entry = predictions.begin(); entry != predictions.end();) {
            auto& records = entry->second;
            const auto before = records.size();
            std::erase_if(records, [&](const std::shared_ptr<const Manifest::PipelineRecord>& record) { return !stop.Keeps(*record); });
            leftOut += before - records.size();
            predictedPipelines -= before - records.size();
            entry = records.empty() ? predictions.erase(entry) : std::next(entry);
        }
        predictedPrograms = predictions.size();
        return stop;
    }

    void Flush() {
        if (auto* existing = writerInstance.load(std::memory_order_acquire); existing != nullptr) existing->Flush();
    }

    Counters Totals() const {
        Counters totals;
        totals.predicted = counters.predicted.load(std::memory_order_relaxed);
        totals.built = counters.built.load(std::memory_order_relaxed);
        totals.present = counters.present.load(std::memory_order_relaxed);
        totals.used = counters.used.load(std::memory_order_relaxed);
        totals.refusedIds = counters.refusedIds.load(std::memory_order_relaxed);
        totals.renumberedPipelines = counters.renumberedPipelines.load(std::memory_order_relaxed);
        totals.filledPipelines = counters.filledPipelines.load(std::memory_order_relaxed);
        totals.filledIds = counters.filledIds.load(std::memory_order_relaxed);
        totals.builtWords = counters.builtWords.load(std::memory_order_relaxed);
        totals.recordedWords = counters.recordedWords.load(std::memory_order_relaxed);
        totals.buildNanoseconds = counters.buildNanoseconds.load(std::memory_order_relaxed);
        totals.refusedShape = counters.refusedShape.load(std::memory_order_relaxed);
        totals.refusedPush = counters.refusedPush.load(std::memory_order_relaxed);
        totals.refusedClasses = counters.refusedClasses.load(std::memory_order_relaxed);
        totals.failed = counters.failed.load(std::memory_order_relaxed);
        totals.refusedAtUse = counters.refusedAtUse.load(std::memory_order_relaxed);
        totals.unattributed = counters.unattributed.load(std::memory_order_relaxed);
        totals.memoryHeld = counters.memoryHeld.load(std::memory_order_relaxed);
        totals.recordedPipelines = counters.recordedPipelines.load(std::memory_order_relaxed);
        totals.recordedPrograms = counters.recordedPrograms.load(std::memory_order_relaxed);
        totals.unused = counters.unused.load(std::memory_order_relaxed);
        std::lock_guard lock(mutex);
        std::uint64_t waiting = 0;
        for (const auto& [key, records] : predictions) waiting += records.size();
        totals.waiting = waiting;
        totals.queued = ready.size();
        totals.running = running;
        totals.reservedBytes = reserved;
        totals.lowestFreeBytes = counters.lowestFree.load(std::memory_order_relaxed);
        totals.lowestCommitBytes = counters.lowestCommit.load(std::memory_order_relaxed);
        totals.peakRunning = counters.peakRunning.load(std::memory_order_relaxed);
        return totals;
    }

    // Gives earlier records this build's program keys where only the key changed: a program
    // record whose request, read under this device's compute target, keys the same code (hash,
    // words and stage) under another interface hash, as when a merge adds a field to the target's
    // part of the key. Its pipeline records follow it. A record whose code keys differently is
    // left as it is. Runs before the manifest is loaded, so the predictions use the new keys.
    void Rekey(VulkanDevice& device, PrecompileSummary& summary) {
        if (loadStarted.load(std::memory_order_relaxed)) {
            std::fprintf(stderr, "[prewarm] manifest keys: not checked, this process had already read the manifest\n");
            return;
        }
        const auto contents = Manifest::Read(path, true);
        std::map<ProgramKey, ProgramKey> keys;
        std::uint64_t otherKey = 0;
        for (const auto& record : contents.programs) {
            if ((record.flags & Manifest::ProgramHasRequest) == 0u || record.request.empty()) continue;
            try {
                auto deserialized = std::make_unique<ShaderRecompiler::DeserializedRequest>(ShaderRecompiler::RequestSerializer{}.Deserialize(record.request));
                auto& request = deserialized->request;
                request.target = device.ComputeTarget(request.context.waveSize);
                const auto key = KeyOf(request);
                if (key == record.key) continue;
                ++otherKey;
                if (key.codeHash != record.key.codeHash || key.codeWords != record.key.codeWords || key.stage != record.key.stage) continue;
                keys.emplace(record.key, key);
            } catch (const std::exception&) {
                // The precompile counts a request that does not read as failed.
            }
        }
        summary.programsKeyedElsewhere = otherKey;
        summary.programsKeyedElsewhereSameCode = keys.size();
        std::fprintf(stderr, "[prewarm] manifest keys: %llu of %llu program records key differently under this build's compute target; %llu distinct keys of them name the same code (hash, words, stage)\n",
                     static_cast<unsigned long long>(otherKey), static_cast<unsigned long long>(contents.programs.size()), static_cast<unsigned long long>(keys.size()));
        if (keys.empty()) return;
        const auto counts = Manifest::Rekey(path, keys);
        if (!counts.has_value()) {
            std::fprintf(stderr, "[prewarm] manifest keys: the manifest could not be rewritten, so those programs stay keyed for another target\n");
            return;
        }
        summary.programsRekeyed = counts->programs;
        summary.pipelinesRekeyed = counts->pipelines;
        std::fprintf(stderr, "[prewarm] manifest keys: re-keyed %llu program records and %llu pipeline records to this build's compute target\n",
                     static_cast<unsigned long long>(counts->programs), static_cast<unsigned long long>(counts->pipelines));
    }

    void SetPrecompile() {
        std::lock_guard lock(mutex);
        precompiling = true;
        predicting = true;
    }

    std::size_t PutBack(std::vector<Job> jobs) {
        std::size_t queued = 0;
        {
            std::lock_guard lock(mutex);
            for (auto& job : jobs) {
                if (currentPipelines.contains({job.record->key, Manifest::SpecializationHash(job.record->classes, job.record->constants)})) continue;
                ready.push_back(std::move(job));
                ++queued;
            }
            std::ranges::stable_sort(ready, {}, [](const Job& job) { return job.record->sequence; });
        }
        changed.notify_all();
        return queued;
    }

    std::vector<PredictedProgram> PredictedRequests() {
        auto contents = Manifest::Read(path, true);
        std::lock_guard lock(mutex);
        std::map<std::uint64_t, std::size_t> rank;
        for (const auto version : predictedVersions) rank.emplace(version, rank.size());
        std::map<ProgramKey, std::pair<std::size_t, Manifest::ProgramRecord*>> best;
        for (auto& record : contents.programs) {
            const auto found = rank.find(record.sourceVersion);
            if (found == rank.end() || record.request.empty() || !predictions.contains(record.key)) continue;
            auto& slot = best[record.key];
            if (slot.second == nullptr || found->second < slot.first) slot = {found->second, &record};
        }
        std::vector<PredictedProgram> requests;
        for (const auto& [key, slot] : best) {
            const auto& records = predictions.at(key);
            requests.push_back({std::move(*slot.second), records.size(), records.front()->sequence});
        }
        std::ranges::stable_sort(requests, {}, &PredictedProgram::firstUse);
        return requests;
    }

    Atomics counters;
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::vector<Job> ready;
    std::size_t running = 0;
    std::uint64_t reserved = 0;
    std::vector<RunningReservation> reservations;
    std::uint64_t nextReservation = 0;
    RunImpl* bound = nullptr;
    std::uint64_t predictedPrograms = 0;
    std::uint64_t predictedPipelines = 0;
    std::vector<std::uint64_t> predictedVersions;
    bool earlierFolders = false;

private:
    Service() {
        try {
            enabled = Manifest::Enabled();
            if (!enabled) return;
            path = Manifest::DefaultPath();
            version = ShaderRecompiler::ShaderDiskCache::SourceVersion();
            predicting = configured("APS5_PREWARM_THREADS", 2u) != 0u;
        } catch (const std::exception& error) {
            enabled = false;
            std::fprintf(stderr, "[prewarm] the compute prewarm is off: %s\n", error.what());
        }
    }

    Manifest::Writer& writer() {
        std::call_once(writerOnce, [&] { writerInstance.store(new Manifest::Writer(path), std::memory_order_release); });
        return *writerInstance.load(std::memory_order_acquire);
    }

    void load() {
        const auto contents = Manifest::Read(path, false);
        const auto kept = Manifest::KeptVersions();
        std::lock_guard lock(mutex);
        std::uint64_t sequence = 0;
        for (const auto& record : contents.pipelines) {
            if (record.sourceVersion != version) continue;
            currentPipelines.insert({record.key, Manifest::SpecializationHash(record.classes, record.constants)});
            recordHashes.insert(Manifest::PipelineRecordHash(record));
            sequence = std::max(sequence, record.sequence);
        }
        nextSequence = sequence + 1u;
        milestones = contents.milestones;
        for (const auto& record : milestones) {
            if (record.sourceVersion == version) milestonesRecorded.insert(record.present);
        }
        for (const auto& record : contents.programs) {
            if (record.sourceVersion == version) currentPrograms.insert(record.key);
        }
        std::map<std::uint64_t, std::size_t> rank;
        for (const auto earlier : contents.versionOrder) {
            if (earlier == version) continue;
            if (rank.size() == kept) break;
            rank.emplace(earlier, rank.size());
            predictedVersions.push_back(earlier);
        }
        struct Best {
            std::size_t rank;
            std::shared_ptr<const Manifest::PipelineRecord> record;
        };
        std::map<ProgramKey, std::map<std::uint64_t, Best>> best;
        for (const auto& record : contents.pipelines) {
            const auto found = rank.find(record.sourceVersion);
            if (found == rank.end()) continue;
            const auto specialization = Manifest::SpecializationHash(record.classes, record.constants);
            if (currentPipelines.contains({record.key, specialization})) continue;
            auto& slot = best[record.key][specialization];
            if (slot.record == nullptr || found->second < slot.rank || (found->second == slot.rank && record.sequence < slot.record->sequence)) slot = {found->second, std::make_shared<const Manifest::PipelineRecord>(record)};
        }
        for (auto& [key, records] : best) {
            auto& list = predictions[key];
            for (auto& [specialization, entry] : records) list.push_back(std::move(entry.record));
            std::ranges::sort(list, {}, [](const std::shared_ptr<const Manifest::PipelineRecord>& record) { return record->sequence; });
            predictedPipelines += list.size();
        }
        predictedPrograms = predictions.size();
        earlierFolders = predictedVersions.empty() && otherVersionFolders(path.parent_path(), version);
    }

    bool enabled = false;
    bool predicting = false;
    bool precompiling = false;
    std::filesystem::path path;
    std::uint64_t version = 0;
    std::once_flag loadOnce;
    std::atomic<bool> loadStarted{false};
    std::once_flag writerOnce;
    std::atomic<Manifest::Writer*> writerInstance{nullptr};
    std::unordered_map<std::uint64_t, ProgramKey> variantKeys;
    std::set<ProgramKey> offered;
    std::set<ProgramKey> currentPrograms;
    std::set<std::pair<ProgramKey, std::uint64_t>> currentPipelines;
    std::set<std::uint64_t> recordHashes;
    std::map<ProgramKey, std::vector<std::shared_ptr<const Manifest::PipelineRecord>>> predictions;
    std::uint64_t nextSequence = 1;
    std::atomic<std::uint64_t> presents{0};
    std::set<std::uint64_t> milestonesRecorded;
    std::vector<Manifest::MilestoneRecord> milestones;
};

std::string describe(const Counters& counters) {
    char line[896];
    std::snprintf(line, sizeof(line), "[prewarm] predicted %llu, waiting for their program %llu, queued %llu, running %llu, built %llu, used %llu, unused %llu, present %llu; skipped: %llu specialization ids, %llu binding shape, %llu push constants, %llu classes, %llu failed; refused at use %llu; unattributed results %llu; memory held back %llu times, lowest free %llu MiB, lowest commit headroom %llu MiB, reserved %llu MiB, most running %llu",
                  static_cast<unsigned long long>(counters.predicted), static_cast<unsigned long long>(counters.waiting), static_cast<unsigned long long>(counters.queued), static_cast<unsigned long long>(counters.running), static_cast<unsigned long long>(counters.built), static_cast<unsigned long long>(counters.used), static_cast<unsigned long long>(counters.unused), static_cast<unsigned long long>(counters.present),
                  static_cast<unsigned long long>(counters.refusedIds), static_cast<unsigned long long>(counters.refusedShape), static_cast<unsigned long long>(counters.refusedPush), static_cast<unsigned long long>(counters.refusedClasses), static_cast<unsigned long long>(counters.failed), static_cast<unsigned long long>(counters.refusedAtUse), static_cast<unsigned long long>(counters.unattributed), static_cast<unsigned long long>(counters.memoryHeld), static_cast<unsigned long long>(counters.lowestFreeBytes >> 20u), static_cast<unsigned long long>(counters.lowestCommitBytes >> 20u), static_cast<unsigned long long>(counters.reservedBytes >> 20u), static_cast<unsigned long long>(counters.peakRunning));
    return line;
}

class RunImpl final : public Run {
public:
    RunImpl(Service& service, VulkanDevice& device, PrewarmGate gate, std::uint32_t threads, Mode mode, std::function<std::optional<std::string>()> busy) : service(service), device(device), gate(gate), mode(mode), replaceable(mode == Mode::Game && device.Window() == nullptr), busy(std::move(busy)) {
        workers.reserve(threads);
        for (std::uint32_t index = 0; index < threads; ++index) workers.push_back(Libc::StartHostThread([this] { work(); }));
        reporter = Libc::StartHostThread([this] { report(); });
    }

    ~RunImpl() override { Stop(); }

    void Stop() override {
        {
            std::lock_guard lock(service.mutex);
            if (stopped) return;
            stopping = true;
        }
        service.changed.notify_all();
        {
            std::lock_guard lock(reportMutex);
        }
        reportWake.notify_all();
        for (auto& worker : workers) {
            if (worker.joinable()) worker.join();
        }
        if (reporter.joinable()) reporter.join();
        std::lock_guard lock(service.mutex);
        stopped = true;
        if (service.bound == this) service.bound = nullptr;
        service.changed.notify_all();
    }

    void StopForReplacement() override {
        Stop();
        std::vector<Job> jobs;
        {
            std::lock_guard lock(service.mutex);
            jobs.swap(built);
        }
        if (const auto queued = service.PutBack(std::move(jobs)); queued != 0u) std::fprintf(stderr, "[prewarm] %zu pipelines prewarmed on a device that is being replaced are queued again for its replacement\n", queued);
    }

    bool CheckBusy() {
        if (!busy) return false;
        std::optional<std::string> reason;
        try {
            reason = busy();
        } catch (const std::exception& error) {
            reason = std::string("the busy check failed: ") + error.what();
        }
        if (!reason.has_value()) return false;
        {
            std::lock_guard lock(service.mutex);
            if (!halted.has_value()) halted = std::move(reason);
        }
        service.changed.notify_all();
        return true;
    }

    [[nodiscard]] bool Halted() const {
        std::lock_guard lock(service.mutex);
        return halted.has_value();
    }

    std::optional<std::string> Finish() {
        {
            std::unique_lock lock(service.mutex);
            service.changed.wait(lock, [&] { return (service.ready.empty() || halted.has_value()) && service.running == 0u; });
        }
        Stop();
        std::lock_guard lock(service.mutex);
        return halted;
    }

private:
    void work() {
        const auto boost = mode == Mode::Game ? boostForThisThread() : std::function<void()>{};
        for (;;) {
            Job job;
            std::uint64_t estimate = 0;
            std::uint64_t reservation = 0;
            {
                std::unique_lock lock(service.mutex);
                for (;;) {
                    if (stopping || halted.has_value()) return;
                    if (!service.ready.empty()) {
                        std::vector<std::uint64_t> words;
                        words.reserve(service.ready.size());
                        for (const auto& candidate : service.ready) words.push_back(candidate.record->spirvWords);
                        const auto memory = Graphics::HostMemoryNow();
                        const auto lowestOf = [](std::atomic<std::uint64_t>& lowest, std::uint64_t value) {
                            if (value == 0u) return;
                            const auto current = lowest.load(std::memory_order_relaxed);
                            if (current == 0u || value < current) lowest.store(value, std::memory_order_relaxed);
                        };
                        lowestOf(service.counters.lowestFree, memory.available);
                        lowestOf(service.counters.lowestCommit, memory.commitAvailable);
                        const auto now = std::chrono::steady_clock::now();
                        const auto privateNow = mode == Mode::Precompile ? ReadProcessPrivateBytes() : std::nullopt;
                        const auto reserved = privateNow.has_value() ? OutstandingReservation(service.reservations, *privateNow, now, RecentReservation) : service.reserved;
                        const auto selected = gate.Select(words, memory.available, reserved, device.ComputeCompilesAtUse() != 0u, service.running, memory.commitAvailable);
                        if (selected.has_value()) {
                            job = std::move(service.ready[*selected]);
                            service.ready.erase(service.ready.begin() + static_cast<std::ptrdiff_t>(*selected));
                            estimate = gate.Estimate(words[*selected]);
                            service.reserved += estimate;
                            ++service.running;
                            reservation = service.nextReservation++;
                            service.reservations.push_back({reservation, estimate, now, privateNow.value_or(0u)});
                            if (service.running > service.counters.peakRunning.load(std::memory_order_relaxed)) service.counters.peakRunning.store(service.running, std::memory_order_relaxed);
                            break;
                        }
                        service.counters.memoryHeld.fetch_add(1, std::memory_order_relaxed);
                    }
                    service.changed.wait_for(lock, std::chrono::seconds(1));
                }
            }
            if (CheckBusy()) {
                {
                    std::lock_guard lock(service.mutex);
                    service.ready.push_back(std::move(job));
                    std::ranges::stable_sort(service.ready, {}, [](const Job& queued) { return queued.record->sequence; });
                    service.reserved -= estimate;
                    --service.running;
                    std::erase_if(service.reservations, [&](const RunningReservation& held) { return held.id == reservation; });
                }
                service.changed.notify_all();
                return;
            }
            const bool kept = execute(job, boost);
            {
                std::lock_guard lock(service.mutex);
                service.reserved -= estimate;
                --service.running;
                std::erase_if(service.reservations, [&](const RunningReservation& held) { return held.id == reservation; });
                if (kept && replaceable) built.push_back(std::move(job));
            }
            service.changed.notify_all();
        }
    }

    bool execute(const Job& job, const std::function<void()>& boost) {
        auto& counters = service.counters;
        const auto& record = *job.record;
        try {
            auto request = job.program->owned->request;
            request.target = device.ComputeTarget(request.context.waveSize);
            ShaderRecompiler::RecordedSpecialization recorded;
            if (record.Specialized()) recorded.module = std::make_shared<const ShaderRecompiler::ModuleSpecialization>(ShaderRecompiler::ModuleSpecialization{record.classes, record.constants});
            recorded.bindings = record.bindings;
            recorded.pushConstantBytes = record.pushBytes;
            recorded.layout = record.constantLayout;
            const auto materialized = ShaderRecompiler::MaterializeRecordedSpecialization(request, *job.program->handle, recorded);
            if (materialized.renumbered) counters.renumberedPipelines.fetch_add(1, std::memory_order_relaxed);
            if (materialized.filledIds != 0u) {
                counters.filledPipelines.fetch_add(1, std::memory_order_relaxed);
                counters.filledIds.fetch_add(materialized.filledIds, std::memory_order_relaxed);
            }
            switch (materialized.refusal) {
                case ShaderRecompiler::RecordedRefusal::None: break;
                case ShaderRecompiler::RecordedRefusal::SpecializationIds:
                    counters.refusedIds.fetch_add(1, std::memory_order_relaxed);
                    traceRefusal(materialized.refusal, *job.program, record);
                    return false;
                case ShaderRecompiler::RecordedRefusal::BindingShape: counters.refusedShape.fetch_add(1, std::memory_order_relaxed); return false;
                case ShaderRecompiler::RecordedRefusal::PushConstants:
                    counters.refusedPush.fetch_add(1, std::memory_order_relaxed);
                    traceRefusal(materialized.refusal, *job.program, record);
                    return false;
                case ShaderRecompiler::RecordedRefusal::Classes: counters.refusedClasses.fetch_add(1, std::memory_order_relaxed); return false;
                case ShaderRecompiler::RecordedRefusal::NotCompute: counters.failed.fetch_add(1, std::memory_order_relaxed); return false;
            }
            const auto& shader = *materialized.result;
            const auto started = std::chrono::steady_clock::now();
            const auto outcome = [&] {
                const LoweredWhileBuilding lowered(mode == Mode::Game);
                return device.PrewarmComputePipeline(shader, job.program->codeAddress, boost);
            }();
            if (outcome == VulkanDevice::PrewarmOutcome::Built) {
                const auto elapsed = std::chrono::steady_clock::now() - started;
                counters.built.fetch_add(1, std::memory_order_relaxed);
                counters.builtWords.fetch_add(shader.spirv.size(), std::memory_order_relaxed);
                counters.recordedWords.fetch_add(record.spirvWords, std::memory_order_relaxed);
                counters.buildNanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()), std::memory_order_relaxed);
                if (shader.spirv.size() > GiantWords) std::fprintf(stderr, "[prewarm] built %zu SPIR-V words in %.0f ms (program 0x%llx, sequence %llu, %llu words when recorded)\n", shader.spirv.size(), std::chrono::duration<double, std::milli>(elapsed).count(), static_cast<unsigned long long>(job.program->codeAddress), static_cast<unsigned long long>(record.sequence), static_cast<unsigned long long>(record.spirvWords));
                return true;
            }
            if (outcome == VulkanDevice::PrewarmOutcome::Present) counters.present.fetch_add(1, std::memory_order_relaxed);
            else counters.failed.fetch_add(1, std::memory_order_relaxed);
        } catch (const std::exception& error) {
            if (counters.failed.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[prewarm] a predicted pipeline of program 0x%llx failed: %s\n", static_cast<unsigned long long>(job.program->codeAddress), error.what());
        }
        return false;
    }

    void report() {
        std::string last;
        std::unique_lock lock(reportMutex);
        for (;;) {
            const bool stop = reportWake.wait_for(lock, std::chrono::seconds(10), [&] {
                std::lock_guard serviceLock(service.mutex);
                return stopping;
            });
            const auto line = describe(service.Totals());
            if (line != last) {
                std::fprintf(stderr, "%s\n", line.c_str());
                last = line;
            }
            if (stop) return;
        }
    }

    Service& service;
    VulkanDevice& device;
    PrewarmGate gate;
    Mode mode;
    bool replaceable;
    std::function<std::optional<std::string>()> busy;
    std::optional<std::string> halted;
    bool stopping = false;
    bool stopped = false;
    std::vector<Job> built;
    std::vector<std::thread> workers;
    std::thread reporter;
    std::mutex reportMutex;
    std::condition_variable reportWake;
};

PrewarmGate gateFor(Mode mode) {
    PrewarmGate gate;
    gate.reserveBytes = configured("APS5_PREWARM_RESERVE_MB", 2048u) << 20u;
    gate.giantBytes = configured("APS5_PREWARM_GIANT_MB", 1536u) << 20u;
    gate.smallBytes = configured("APS5_PREWARM_SMALL_MB", 256u) << 20u;
    gate.giantWords = GiantWords;
    gate.giantBaseBytes = std::uint64_t{820} << 20u;
    gate.giantBytesPerMillionWords = std::uint64_t{1045} << 20u;
    gate.alwaysOne = mode == Mode::Precompile;
    return gate;
}

}

ProgramKey KeyOf(const ShaderRecompiler::RecompileRequest& request) {
    ProgramKey key;
    key.codeHash = ShaderRecompiler::RecompileCacheKey::HashCode(request.shader.code);
    key.codeWords = static_cast<std::uint32_t>(request.shader.code.size());
    key.stage = static_cast<std::uint32_t>(request.shader.stage);
    key.interfaceHash = ShaderRecompiler::RecompileCacheKey::ContextHash(request);
    return key;
}

std::optional<ProgramKey> KeyOfWords(std::span<const std::uint64_t> requestWords) {
    if (requestWords.size() < 4u || requestWords[2] > 0xffffffffull || requestWords[1] > 0xffffffffull) return std::nullopt;
    const auto context = contextHashOfComputeWords(requestWords);
    if (!context.has_value()) return std::nullopt;
    ProgramKey key;
    key.stage = static_cast<std::uint32_t>(requestWords[1]);
    key.codeWords = static_cast<std::uint32_t>(requestWords[2]);
    key.codeHash = requestWords[3];
    key.interfaceHash = *context;
    return key;
}

void Offer(const ShaderRecompiler::RecompileRequest& request, const std::shared_ptr<const ShaderRecompiler::SourceHandle>& handle) {
    try {
        auto& service = Service::Instance();
        if (!service.Enabled() || request.shader.stage != ShaderRecompiler::ShaderStage::Compute || handle == nullptr || handle->artifact == nullptr) return;
        service.Offer(request, handle);
    } catch (const std::exception& error) {
        if (Service::Instance().counters.offerFailures.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[prewarm] a compute program could not be offered: %s\n", error.what());
    } catch (...) {
        Service::Instance().counters.offerFailures.fetch_add(1, std::memory_order_relaxed);
    }
}

void RecordUse(const ShaderRecompiler::RecompileResult& shader) {
    try {
        auto& service = Service::Instance();
        if (!service.Enabled()) return;
        service.RecordUse(shader);
    } catch (const std::exception& error) {
        if (Service::Instance().counters.offerFailures.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[prewarm] a compute pipeline could not be recorded: %s\n", error.what());
    } catch (...) {
        Service::Instance().counters.offerFailures.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteUsed() {
    Service::Instance().counters.used.fetch_add(1, std::memory_order_relaxed);
}

void NoteRefusedAtUse() {
    Service::Instance().counters.refusedAtUse.fetch_add(1, std::memory_order_relaxed);
}

void NotePresent() {
    try {
        auto& service = Service::Instance();
        if (!service.Enabled()) return;
        service.NotePresent();
    } catch (const std::exception& error) {
        if (Service::Instance().counters.offerFailures.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[prewarm] a present could not be recorded: %s\n", error.what());
    } catch (...) {
        Service::Instance().counters.offerFailures.fetch_add(1, std::memory_order_relaxed);
    }
}

bool ProcessRunningFrom(const std::filesystem::path& image) {
    std::error_code error;
    if (!std::filesystem::exists(image, error)) return false;
#ifdef _WIN32
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot list the running processes (error " + std::to_string(GetLastError()) + ")");
    const std::shared_ptr<void> closeSnapshot(snapshot, [](void* handle) { CloseHandle(static_cast<HANDLE>(handle)); });
    PROCESSENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Process32FirstW(snapshot, &entry); more; more = Process32NextW(snapshot, &entry)) {
        const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ProcessID);
        if (process == nullptr) continue;
        std::wstring name(32768, L'\0');
        DWORD size = static_cast<DWORD>(name.size());
        const bool named = QueryFullProcessImageNameW(process, 0, name.data(), &size) != 0;
        CloseHandle(process);
        if (!named) continue;
        name.resize(size);
        std::error_code compared;
        if (std::filesystem::equivalent(std::filesystem::path(name), image, compared)) return true;
    }
    return false;
#elif defined(__linux__)
    for (std::filesystem::directory_iterator entry("/proc", error), end; !error && entry != end; entry.increment(error)) {
        const auto name = entry->path().filename().string();
        if (name.empty() || name.find_first_not_of("0123456789") != std::string::npos) continue;
        std::error_code linkError;
        const auto executable = std::filesystem::read_symlink(entry->path() / "exe", linkError);
        if (linkError) continue;
        std::error_code compared;
        if (std::filesystem::equivalent(executable, image, compared)) return true;
    }
    if (error) throw std::runtime_error("cannot list the running processes: " + error.message());
    return false;
#else
    throw std::runtime_error("cannot list the running processes on this system");
#endif
}

std::optional<std::string> BusyReason(std::span<const std::filesystem::path> files, std::span<const std::filesystem::path> processes) {
    for (const auto& file : files) {
        std::error_code error;
        if (std::filesystem::exists(file, error)) return file.string() + " exists";
    }
    for (const auto& process : processes) {
        std::error_code error;
        if (!std::filesystem::exists(process, error)) return process.string() + " does not exist, so no process running from it can be found";
        if (ProcessRunningFrom(process)) return "a process runs from " + process.string();
    }
    return std::nullopt;
}

void NoteUnused(std::uint64_t pipelines, std::uint64_t giants) {
    Service::Instance().counters.unused.fetch_add(pipelines, std::memory_order_relaxed);
    std::fprintf(stderr, "[prewarm] %llu prewarmed pipelines were never used (%llu of them over %llu words)\n", static_cast<unsigned long long>(pipelines), static_cast<unsigned long long>(giants), static_cast<unsigned long long>(GiantWords));
}

namespace {

std::shared_ptr<RunImpl> startRun(VulkanDevice& device, Mode mode, std::uint32_t threads, const PrewarmGate& gate, std::function<std::optional<std::string>()> busy = {}) {
    try {
        auto& service = Service::Instance();
        if (!service.Enabled() || threads == 0u) return nullptr;
        service.EnsureLoaded();
        std::shared_ptr<RunImpl> run;
        {
            std::lock_guard lock(service.mutex);
            if (service.bound != nullptr) return nullptr;
            if (mode == Mode::Game && service.predictedPipelines == 0u && service.ready.empty()) {
                if (service.earlierFolders) std::fprintf(stderr, "[prewarm] no compute pipelines to predict: the manifest holds no earlier version; agc_compute_precompile --import-only imports earlier shader cache folders\n");
                return nullptr;
            }
        }
        run = std::make_shared<RunImpl>(service, device, gate, threads, mode, std::move(busy));
        {
            std::lock_guard lock(service.mutex);
            if (service.bound != nullptr) {
                run.reset();
                return nullptr;
            }
            service.bound = run.get();
            if (mode == Mode::Game) {
                std::string versions;
                for (const auto version : service.predictedVersions) {
                    char text[24];
                    std::snprintf(text, sizeof(text), "%s%016llx", versions.empty() ? "" : ", ", static_cast<unsigned long long>(version));
                    versions += text;
                }
                std::fprintf(stderr, "[prewarm] %llu compute pipelines of %llu programs predicted from source versions %s; %u workers, %llu MiB kept free\n", static_cast<unsigned long long>(service.predictedPipelines), static_cast<unsigned long long>(service.predictedPrograms), versions.c_str(), threads, static_cast<unsigned long long>(gate.reserveBytes >> 20u));
            }
        }
        service.changed.notify_all();
        return run;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[prewarm] not started: %s\n", error.what());
        return nullptr;
    }
}

}

std::shared_ptr<Run> Start(VulkanDevice& device, Mode mode) {
    try {
        if (!Service::Instance().Enabled()) return nullptr;
        const auto threads = static_cast<std::uint32_t>(std::min<std::uint64_t>(configured("APS5_PREWARM_THREADS", 2u), 64u));
        return startRun(device, mode, threads, gateFor(mode));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[prewarm] not started: %s\n", error.what());
        return nullptr;
    }
}

PrecompileSummary Precompile(VulkanDevice& device, const PrecompileOptions& options) {
    auto& service = Service::Instance();
    if (!service.Enabled()) throw std::runtime_error("AGC prewarm: the shader cache is off, so there is no manifest to precompile from");
    PrecompileSummary summary;
    service.Rekey(device, summary);
    service.SetPrecompile();
    service.EnsureLoaded();
    if (options.untilPresent.has_value()) {
        if (!Manifest::PresentMilestone(*options.untilPresent)) throw std::runtime_error("AGC prewarm: presents are recorded at 1, 10, 100 and further powers of ten only");
        summary.stop = service.KeepUsedByPresent(*options.untilPresent, summary.leftOut);
    }
    auto requests = service.PredictedRequests();
    summary.programs = requests.size();
    for (const auto& request : requests) {
        summary.predictions += request.predictions;
        summary.programFirstUses.push_back(request.firstUse);
    }
    if (options.listOnly) {
        summary.counters = Totals();
        return summary;
    }
    if (options.busy) {
        if (auto reason = options.busy()) {
            summary.busy = std::move(reason);
            summary.counters = Totals();
            return summary;
        }
    }
    auto gate = gateFor(Mode::Precompile);
    if (options.reserveBytes.has_value()) gate.reserveBytes = *options.reserveBytes;
    const auto threads = std::max<std::uint32_t>(options.workers, 1u);
    auto run = startRun(device, Mode::Precompile, threads, gate, options.busy);
    if (run == nullptr) throw std::runtime_error("AGC prewarm: another prewarm is running in this process");
    std::atomic<std::size_t> next{0};
    std::atomic<std::uint64_t> prepared{0};
    std::atomic<std::uint64_t> failed{0};
    std::atomic<std::uint64_t> otherTarget{0};
    const auto prepare = [&] {
        for (;;) {
            if (run->Halted() || run->CheckBusy()) return;
            const auto index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= requests.size()) return;
            const auto& record = requests[index].record;
            try {
                auto deserialized = std::make_unique<ShaderRecompiler::DeserializedRequest>(ShaderRecompiler::RequestSerializer{}.Deserialize(record.request));
                auto& request = deserialized->request;
                request.target = device.ComputeTarget(request.context.waveSize);
                if (KeyOf(request) != record.key) {
                    otherTarget.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                static_cast<void>(DriverDetail::PrepareShaderWithDiagnostics(request));
                prepared.fetch_add(1, std::memory_order_relaxed);
            } catch (const std::exception& error) {
                if (failed.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[prewarm] program %016llx could not be prepared: %s\n", static_cast<unsigned long long>(record.key.codeHash), error.what());
            }
        }
    };
    std::vector<std::thread> preparers;
    for (std::uint32_t index = 0; index < threads; ++index) preparers.push_back(Libc::StartHostThread(prepare));
    for (auto& preparer : preparers) preparer.join();
    summary.busy = run->Finish();
    summary.programsPrepared = prepared.load(std::memory_order_relaxed);
    summary.programsFailed = failed.load(std::memory_order_relaxed);
    summary.programsOtherTarget = otherTarget.load(std::memory_order_relaxed);
    summary.counters = Totals();
    std::fprintf(stderr, "[prewarm] records of an earlier build: %llu predicted pipelines renumbered, %llu of them without a value for some constant of this build (%llu constants given 0)\n",
                 static_cast<unsigned long long>(summary.counters.renumberedPipelines), static_cast<unsigned long long>(summary.counters.filledPipelines), static_cast<unsigned long long>(summary.counters.filledIds));
    if (summary.counters.built != 0u) std::fprintf(stderr, "[prewarm] built modules: %llu SPIR-V words, %llu when their pipelines were recorded; %.1f s of pipeline builds over all workers\n",
                                                   static_cast<unsigned long long>(summary.counters.builtWords), static_cast<unsigned long long>(summary.counters.recordedWords), static_cast<double>(summary.counters.buildNanoseconds) / 1e9);
    return summary;
}

void WaitIdle() {
    auto& service = Service::Instance();
    std::unique_lock lock(service.mutex);
    service.changed.wait(lock, [&] { return (service.ready.empty() || service.bound == nullptr) && service.running == 0u; });
}

void Flush() {
    Service::Instance().Flush();
}

void StopDiagnosticOutput() {
    StopProfileOutput_nid_no_patch();
}

Counters Totals() {
    return Service::Instance().Totals();
}

}
