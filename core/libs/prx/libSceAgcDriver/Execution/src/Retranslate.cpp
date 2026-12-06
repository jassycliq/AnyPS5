#include "prx/libSceAgcDriver/Execution/include/Retranslate.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/PrewarmGate.hpp"
#include "prx/libSceAgcDriver/Execution/include/TranslationRecorder.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/HostMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TranslationRequestStore.hpp"
#include "prx/libSceAgcDriver/Graphics/src/JournalFile.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "CacheKey.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace AgcDriver::Retranslate {

namespace {

namespace Store = Graphics::TranslationStore;

constexpr std::string_view SpecializedTag = "specialized-spirv";
constexpr std::size_t AppendBatch = 512u;

std::optional<std::uint64_t> folderVersion(const std::filesystem::path& folder) {
    const auto name = folder.filename().string();
    if (name.size() != 16u || name.find_first_not_of("0123456789abcdef") != std::string::npos) return std::nullopt;
    return std::stoull(name, nullptr, 16);
}

std::int64_t milliseconds(const std::filesystem::file_time_type& time) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(time.time_since_epoch()).count();
}

struct FolderEntry {
    std::filesystem::path path;
    std::vector<std::byte> key;
    std::uint32_t format = 0;
    std::uint64_t payloadBytes = 0;
    std::int64_t written = 0;
    ShaderRecompiler::ShaderDiskCache::VariantKeyFields fields;
};

struct DeviceTargets {
    ShaderRecompiler::SpirvTarget graphics;
    ShaderRecompiler::SpirvTarget compute32;
    ShaderRecompiler::SpirvTarget compute64;

    explicit DeviceTargets(const VulkanDevice& device) : graphics(device.Target()), compute32(device.ComputeTarget(32u)), compute64(device.ComputeTarget(64u)) {}

    [[nodiscard]] ShaderRecompiler::RequestTargets Targets() const { return {&graphics, &compute32, &compute64}; }

    [[nodiscard]] const ShaderRecompiler::SpirvTarget& For(std::uint32_t stage, std::uint32_t waveSize) const {
        if (stage != static_cast<std::uint32_t>(ShaderRecompiler::ShaderStage::Compute)) return graphics;
        return waveSize == 32u ? compute32 : compute64;
    }
};

struct Rebuilt {
    std::unique_ptr<ShaderRecompiler::ParsedRequest> parsed;
    std::uint64_t address = 0;
    std::uint64_t planAddress = 0;
    const char* refusal = nullptr;
};

Rebuilt rebuild(const FolderEntry& entry, const std::filesystem::path& folder, const DeviceTargets& targets) {
    Rebuilt result;
    const auto info = ShaderRecompiler::ShaderDiskCache::ReadForeignVariantInfo(entry.path);
    if (const auto planKey = ShaderRecompiler::ShaderDiskCache::PlanKeyOfVariantKey(entry.key)) {
        result.planAddress = ShaderRecompiler::ShaderDiskCache::ForeignPlanAddress(folder / ShaderRecompiler::ShaderDiskCache::EntryName(*planKey)).value_or(0u);
    }
    // An entry whose fields after its SPIR-V do not decode under this build takes its plan's
    // address: the title compiled a program's variants from the program its plan was built from.
    result.address = info.has_value() ? info->shaderHash : result.planAddress;
    if (result.address == 0u) {
        result.refusal = "no address";
        return result;
    }
    const char* refusal = nullptr;
    result.parsed = ShaderRecompiler::RecompileCacheKey::ParseRequest(entry.fields.request, entry.fields.code, result.address, targets.Targets(), entry.fields.layout, entry.format, &refusal);
    if (result.parsed == nullptr) {
        result.refusal = refusal != nullptr ? refusal : "the key does not rebuild";
        return result;
    }
    auto& request = result.parsed->request;
    if (request.context.vertex.has_value() && request.context.vertex->fetchEmbedded) {
        // The key does not hold an embedded fetch's indexes, but the entry records them.
        if (!info.has_value()) {
            result.parsed.reset();
            result.refusal = "embedded vertex fetch indexes unknown";
            return result;
        }
        for (const auto& input : info->vertexInputs) {
            if (input.location < request.context.vertex->resourcesNum) request.context.vertex->resourcesDst[input.location].fetchIndex = input.fetchIndex;
        }
    }
    if (!ShaderRecompiler::ShaderDiskCache::RebuildsKey(request, entry.key)) {
        result.parsed.reset();
        result.refusal = "other settings";
    }
    return result;
}

std::vector<FolderEntry> variantEntries(const std::filesystem::path& folder) {
    std::vector<FolderEntry> entries;
    std::error_code error;
    for (std::filesystem::directory_iterator item(folder, error), end; !error && item != end; item.increment(error)) {
        const auto& path = item->path();
        if (path.extension() != ".bin" || path.stem().native().size() != 32u) continue;
        auto header = ShaderRecompiler::ShaderDiskCache::ReadForeignEntry(path, false);
        if (!header.has_value()) continue;
        if (header->key.size() >= SpecializedTag.size() && std::memcmp(header->key.data(), SpecializedTag.data(), SpecializedTag.size()) == 0) continue;
        auto fields = ShaderRecompiler::ShaderDiskCache::ParseVariantKey(header->key);
        if (!fields.has_value() || fields->format != header->format) continue;
        std::error_code timeError;
        const auto written = std::filesystem::last_write_time(path, timeError);
        FolderEntry entry;
        entry.path = path;
        entry.key = std::move(header->key);
        entry.format = header->format;
        entry.payloadBytes = header->payloadBytes;
        entry.written = timeError ? 0 : milliseconds(written);
        entry.fields = std::move(*fields);
        entries.push_back(std::move(entry));
    }
    std::ranges::sort(entries, {}, &FolderEntry::written);
    return entries;
}

Store::RequestRecord requestRecord(const ShaderRecompiler::RecompileRequest& request, const Store::RequestId& id, std::uint64_t sourceVersion, std::uint64_t targetId, Store::Origin origin, std::uint64_t address, std::uint64_t planAddress, std::uint64_t firstUse, std::uint64_t expectedBytes) {
    Store::RequestRecord record;
    record.id = id;
    record.sourceVersion = sourceVersion;
    record.layoutVersion = ShaderRecompiler::RecompileCacheKey::LayoutVersion;
    record.targetId = targetId;
    record.code = Store::CodeIdOf(request.shader.code);
    record.origin = origin;
    record.entryAddress = address;
    record.planAddress = planAddress;
    record.firstUseMilliseconds = firstUse;
    record.expectedEntryBytes = expectedBytes;
    record.stage = static_cast<std::uint32_t>(request.shader.stage);
    record.waveSize = request.context.waveSize;
    record.compact = Store::EncodeCompactRequest(request);
    return record;
}

void ensureTarget(const std::filesystem::path& store, const Store::Contents& contents, const Store::TargetRecord& target) {
    if (std::ranges::any_of(contents.targets, [&](const Store::TargetRecord& known) { return known.targetId == target.targetId; })) return;
    const std::array records{Store::Encode(target)};
    static_cast<void>(Store::Append(store, records));
}

std::string stageName(std::uint32_t stage) {
    static constexpr std::array<const char*, 8> names{"compute", "vertex", "hull", "domain", "geometry", "pixel", "local", "mesh"};
    return stage < names.size() ? names[stage] : "stage " + std::to_string(stage);
}

}

std::optional<ImportSummary> ImportFolder(const VulkanDevice& device, const std::filesystem::path& folder, const std::filesystem::path& store, bool markCaptured) {
    const auto version = folderVersion(folder);
    if (!version.has_value()) return std::nullopt;
    Graphics::JournalFileLock lock(folder / std::string(ShaderRecompiler::ShaderDiskCache::ImportLock));
    if (!lock.Held()) return std::nullopt;
    ImportSummary summary;
    summary.sourceVersion = *version;
    const auto entries = variantEntries(folder);
    summary.variants = entries.size();
    const auto contents = Store::Read(store, Store::ReadMode::Index);
    const auto newest = entries.empty() ? std::int64_t{0} : entries.back().written;
    if (std::ranges::any_of(contents.folders, [&](const Store::FolderRecord& record) { return record.sourceVersion == *version && record.entries == entries.size() && record.newestEntry == newest; })) {
        summary.alreadyImported = true;
        return summary;
    }
    const auto tool = TranslationRecorder::DeviceTargetRecord(device, Store::ProcessKind::Tool);
    ensureTarget(store, contents, tool);
    std::unordered_set<Store::RequestId, Store::RequestIdHash> known;
    for (const auto& request : contents.requests) known.insert(request.id);
    std::unordered_set<Store::CodeId, Store::CodeIdHash> knownCode;
    for (const auto& [code, location] : contents.code) knownCode.insert(code);
    const DeviceTargets targets(device);
    const auto earliest = entries.empty() ? std::int64_t{0} : entries.front().written;
    // A folder written under another key layout rebuilds none of its first keys.
    const auto probe = std::min<std::size_t>(entries.size(), 64u);
    bool probed = probe == 0u;
    for (std::size_t index = 0; index < probe && !probed; ++index) probed = rebuild(entries[index], folder, targets).parsed != nullptr;
    std::vector<Store::Record> records;
    const auto flush = [&] {
        if (records.empty()) return;
        if (!Store::Append(store, records)) summary.storeFailed = true;
        records.clear();
    };
    if (!probed) {
        summary.layoutDiffers = true;
        summary.refused["the key layout differs"] = entries.size();
    } else {
        for (const auto& entry : entries) {
            const auto id = Store::RequestIdOf(entry.key);
            if (known.contains(id)) {
                ++summary.alreadyStored;
                continue;
            }
            auto rebuilt = rebuild(entry, folder, targets);
            if (rebuilt.parsed == nullptr) {
                ++summary.refused[rebuilt.refusal];
                continue;
            }
            const auto& request = rebuilt.parsed->request;
            auto record = requestRecord(request, id, entry.fields.sourceVersion, tool.targetId, Store::Origin::ImportedKey, rebuilt.address, rebuilt.planAddress, static_cast<std::uint64_t>(std::max<std::int64_t>(entry.written - earliest, 0)), entry.payloadBytes);
            if (knownCode.insert(record.code).second) records.push_back(Store::EncodeCode(record.code, request.shader.code));
            records.push_back(Store::Encode(record));
            known.insert(id);
            ++summary.imported;
            ++summary.importedByStage[std::min<std::size_t>(record.stage, 7u)];
            if (records.size() >= AppendBatch) flush();
        }
    }
    Store::FolderRecord folderRecord;
    folderRecord.sourceVersion = *version;
    folderRecord.entries = entries.size();
    folderRecord.newestEntry = newest;
    folderRecord.imported = summary.imported;
    for (const auto& [reason, count] : summary.refused) folderRecord.refused.emplace_back(reason, count);
    records.push_back(Store::Encode(folderRecord));
    flush();
    std::uint64_t refusedWithAddress = 0;
    for (const auto& [reason, count] : summary.refused) {
        if (reason != "no address") refusedWithAddress += count;
    }
    if (markCaptured && !summary.storeFailed && refusedWithAddress == 0u) {
        std::ofstream(folder / std::string(ShaderRecompiler::ShaderDiskCache::CapturedMarker), std::ios::binary | std::ios::trunc).close();
        summary.captured = true;
    }
    return summary;
}

namespace {

struct Job {
    std::uint64_t firstUse = 0;
    std::uint64_t words = 0;
    Store::CodeId code;
    std::vector<const Store::RequestRecord*> requests;
};

struct PassState {
    std::mutex mutex;
    std::condition_variable changed;
    std::size_t next = 0;
    std::size_t running = 0;
    std::uint64_t reserved = 0;
    bool stopping = false;
    PassSummary summary;
    std::vector<Store::Record> aliases;
    std::uint64_t failuresPrinted = 0;
};

}

PassSummary RunPass(const VulkanDevice& device, const PassOptions& options) {
    const auto started = std::chrono::steady_clock::now();
    PassState state;
    auto& summary = state.summary;
    summary.lowestFreeBytes = std::numeric_limits<std::uint64_t>::max();
    const auto contents = Store::Read(options.store, Store::ReadMode::Full);
    const auto own = TranslationRecorder::DeviceTargetRecord(device, Store::ProcessKind::Tool);
    const auto current = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    std::unordered_map<std::uint64_t, const Store::TargetRecord*> targetsById;
    for (const auto& target : contents.targets) targetsById[target.targetId] = &target;
    // The newest source versions by the order their records were appended.
    std::vector<std::uint64_t> order;
    const auto note = [&](std::uint64_t version) {
        std::erase(order, version);
        order.push_back(version);
    };
    for (const auto& request : contents.requests) note(request.sourceVersion);
    for (const auto& seen : contents.seen) note(seen.sourceVersion);
    std::erase(order, current);
    if (order.size() > options.newestVersions) order.erase(order.begin(), order.end() - options.newestVersions);
    const std::set<std::uint64_t> versions(order.begin(), order.end());
    std::unordered_set<Store::RequestId, Store::RequestIdHash> seenInVersions;
    for (const auto& seen : contents.seen) {
        if (versions.contains(seen.sourceVersion)) seenInVersions.insert(seen.id);
    }
    // A class whose headless target differs from a title's of this build and GPU is skipped: its
    // entries would never be asked for.
    std::array<bool, 3> classUsable{true, true, true};
    for (auto target = contents.targets.rbegin(); target != contents.targets.rend(); ++target) {
        if (target->process != Store::ProcessKind::Title || target->sourceVersion != current || target->vendorId != own.vendorId || target->deviceId != own.deviceId || target->driver != own.driver) continue;
        static constexpr std::array<const char*, 3> classes{"graphics", "compute wave32", "compute wave64"};
        for (std::size_t index = 0; index < classUsable.size(); ++index) {
            classUsable[index] = target->targetDigests[index] == own.targetDigests[index];
            if (!classUsable[index]) std::fprintf(stderr, "[retranslate] the %s target differs from the title's on this GPU and driver; its requests are skipped\n", classes[index]);
        }
        if (target->switches != own.switches) std::fprintf(stderr, "[retranslate] the switch settings differ from the title's newest run of this build: entries made under them are used only by a boot with the same settings (--env-file)\n");
        break;
    }
    const auto classOf = [](std::uint32_t stage, std::uint32_t waveSize) -> std::size_t {
        if (stage != static_cast<std::uint32_t>(ShaderRecompiler::ShaderStage::Compute)) return 0u;
        return waveSize == 32u ? 1u : 2u;
    };
    std::unordered_map<Store::RequestId, const Store::RequestRecord*, Store::RequestIdHash> chosen;
    for (const auto& request : contents.requests) {
        const auto found = targetsById.find(request.targetId);
        if (found == targetsById.end() || found->second->vendorId != own.vendorId || found->second->deviceId != own.deviceId) {
            ++summary.refused["another GPU"];
            continue;
        }
        if (found->second->gcn != own.gcn) {
            ++summary.refused["other settings"];
            continue;
        }
        if (!versions.contains(request.sourceVersion) && request.sourceVersion != current && !seenInVersions.contains(request.id)) continue;
        if (!classUsable[classOf(request.stage, request.waveSize)]) {
            ++summary.refused["target class"];
            continue;
        }
        auto& slot = chosen[request.id];
        if (slot == nullptr || (slot->origin != Store::Origin::Recorded && request.origin == Store::Origin::Recorded)) slot = &request;
    }
    std::unordered_map<Store::CodeId, std::size_t, Store::CodeIdHash> jobOf;
    std::vector<Job> jobs;
    for (const auto& [id, request] : chosen) {
        const auto [found, added] = jobOf.try_emplace(request->code, jobs.size());
        if (added) {
            jobs.emplace_back();
            jobs.back().code = request->code;
            jobs.back().firstUse = request->firstUseMilliseconds;
        }
        auto& job = jobs[found->second];
        job.requests.push_back(request);
        job.firstUse = std::min(job.firstUse, request->firstUseMilliseconds);
        job.words = std::max<std::uint64_t>(job.words, request->expectedEntryBytes / sizeof(std::uint32_t));
    }
    for (auto& job : jobs) std::ranges::sort(job.requests, {}, &Store::RequestRecord::firstUseMilliseconds);
    std::ranges::sort(jobs, {}, &Job::firstUse);
    summary.selected = chosen.size();
    if (options.list) {
        std::array<std::uint64_t, 8> byStage{};
        for (const auto& [id, request] : chosen) ++byStage[std::min<std::uint32_t>(request->stage, 7u)];
        for (std::uint32_t stage = 0; stage < byStage.size(); ++stage) {
            if (byStage[stage] != 0u) std::printf("translation pass: %llu %s requests\n", static_cast<unsigned long long>(byStage[stage]), stageName(stage).c_str());
        }
        return summary;
    }
    PrewarmGate gate;
    gate.reserveBytes = options.reserveBytes;
    gate.giantBaseBytes = std::uint64_t{820} << 20u;
    gate.giantBytesPerMillionWords = std::uint64_t{1045} << 20u;
    gate.alwaysOne = true;
    const DeviceTargets targets(device);
    const auto cacheFolder = ShaderRecompiler::ShaderDiskCache::EntryDirectory();
    const auto translate = [&](const Job& job) {
        const auto location = contents.code.find(job.code);
        std::optional<std::vector<std::uint32_t>> code;
        if (location != contents.code.end()) code = Store::ReadCode(options.store, location->second, job.code);
        for (const auto* record : job.requests) {
            const auto refuse = [&](const char* reason) {
                std::lock_guard lock(state.mutex);
                ++summary.refused[reason];
            };
            if (!code.has_value()) {
                refuse("code mismatch");
                continue;
            }
            const auto decoded = Store::DecodeCompactRequest(record->compact, record->codecVersion, *code, record->entryAddress, targets.For(record->stage, record->waveSize));
            if (decoded == nullptr) {
                refuse(record->codecVersion > Store::CompactCodecVersion ? "newer record" : "undecodable");
                continue;
            }
            std::vector<std::byte> key;
            ShaderRecompiler::ShaderDiskCache::BuildKey(decoded->request, ShaderRecompiler::HostSubgroupSizeOf(decoded->request), key);
            const auto id = Store::RequestIdOf(key);
            if (record->sourceVersion == current && id != record->id) {
                refuse("key differs");
                continue;
            }
            try {
                const auto result = ShaderRecompiler::TranslateForCache(decoded->request, record->planAddress, ShaderRecompiler::CacheTranslationMode::Write);
                std::lock_guard lock(state.mutex);
                if (result.refused != nullptr) {
                    ++summary.refused[result.refused];
                    continue;
                }
                if (result.present) ++summary.present;
                else {
                    ++summary.written;
                    ++summary.writtenByStage[std::min<std::uint32_t>(record->stage, 7u)];
                    summary.bytesWritten += result.entryBytes;
                }
                if (result.planBytes != 0u) {
                    ++summary.plansWritten;
                    summary.bytesWritten += result.planBytes;
                }
                if (result.planWithheld) ++summary.plansWithheld;
                if (id != record->id) {
                    state.aliases.push_back(Store::Encode(Store::AliasRecord{record->id, id}));
                    ++summary.aliases;
                }
            } catch (const std::exception& error) {
                std::lock_guard lock(state.mutex);
                ++summary.failed;
                if (state.failuresPrinted++ < 20u) std::fprintf(stderr, "[retranslate] %s at 0x%llx failed: %s\n", stageName(record->stage).c_str(), static_cast<unsigned long long>(record->entryAddress), error.what());
            }
        }
    };
    const auto stopReason = [&]() -> std::optional<std::string> {
        if (options.busy) {
            if (auto reason = options.busy()) return reason;
        }
        std::error_code error;
        const auto space = std::filesystem::space(cacheFolder, error);
        if (!error && space.available < options.minFreeBytes) return "free space on the cache volume is under the floor (" + std::to_string(space.available >> 30u) + " GiB left)";
        return std::nullopt;
    };
    const auto work = [&] {
        for (;;) {
            std::size_t index = 0;
            std::uint64_t estimate = 0;
            {
                std::unique_lock lock(state.mutex);
                for (;;) {
                    if (state.stopping || state.next >= jobs.size()) return;
                    const auto memory = Graphics::HostMemoryNow();
                    summary.lowestFreeBytes = std::min(summary.lowestFreeBytes, memory.available);
                    if (gate.Admits(jobs[state.next].words, memory.available, state.reserved, false, state.running, memory.commitAvailable)) break;
                    ++summary.memoryHeld;
                    state.changed.wait_for(lock, std::chrono::milliseconds(200));
                }
                if (auto reason = stopReason()) {
                    state.stopping = true;
                    if (options.busy && options.busy()) summary.busy = reason;
                    else summary.stopped = reason;
                    state.changed.notify_all();
                    return;
                }
                index = state.next++;
                estimate = gate.Estimate(jobs[index].words);
                state.reserved += estimate;
                ++state.running;
            }
            translate(jobs[index]);
            std::lock_guard lock(state.mutex);
            state.reserved -= estimate;
            --state.running;
            state.changed.notify_all();
        }
    };
    std::atomic<bool> finished{false};
    auto reporter = Libc::StartHostThread([&] {
        auto last = std::chrono::steady_clock::now();
        std::unique_lock lock(state.mutex);
        while (!finished.load(std::memory_order_acquire)) {
            state.changed.wait_for(lock, std::chrono::seconds(1));
            if (std::chrono::steady_clock::now() - last < std::chrono::seconds(10)) continue;
            last = std::chrono::steady_clock::now();
            const auto totals = ShaderRecompiler::ShaderDiskCache::Totals();
            std::uint64_t refused = 0;
            for (const auto& [reason, count] : summary.refused) refused += count;
            std::printf("[retranslate] %zu of %zu programs started, %zu running; %llu written, %llu already present, %llu refused, %llu failed; memory held back %llu times, lowest free %llu MiB; translation time compute %.0f s, vertex %.0f s, pixel %.0f s, mesh %.0f s\n", state.next, jobs.size(), state.running, static_cast<unsigned long long>(summary.written), static_cast<unsigned long long>(summary.present), static_cast<unsigned long long>(refused), static_cast<unsigned long long>(summary.failed), static_cast<unsigned long long>(summary.memoryHeld), static_cast<unsigned long long>(summary.lowestFreeBytes >> 20u), totals.compileNanoseconds[0] / 1e9, totals.compileNanoseconds[1] / 1e9, totals.compileNanoseconds[5] / 1e9, totals.compileNanoseconds[7] / 1e9);
            std::fflush(stdout);
        }
    });
    std::vector<std::thread> workers;
    for (std::uint32_t index = 0; index < std::max<std::uint32_t>(options.workers, 1u); ++index) workers.push_back(Libc::StartHostThread(work));
    for (auto& worker : workers) worker.join();
    finished.store(true, std::memory_order_release);
    state.changed.notify_all();
    reporter.join();
    if (!state.aliases.empty()) static_cast<void>(Store::Append(options.store, state.aliases));
    summary.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (summary.lowestFreeBytes == std::numeric_limits<std::uint64_t>::max()) summary.lowestFreeBytes = 0;
    return summary;
}

namespace {

std::string describe(std::uint32_t stage, std::uint64_t address) {
    char text[32];
    std::snprintf(text, sizeof(text), " at 0x%llx", static_cast<unsigned long long>(address));
    return stageName(stage) + text;
}

// Translates `request` in compare mode with its plan at `planAddress` and compares the entry and plan
// bytes with the ones the cache holds under the same keys. `source` names the request in reports.
void verifyTranslation(const ShaderRecompiler::RecompileRequest& request, std::uint64_t planAddress, const std::string& source, VerifySummary& summary, std::uint64_t& printed) {
    try {
        const auto result = ShaderRecompiler::TranslateForCache(request, planAddress, ShaderRecompiler::CacheTranslationMode::Compare);
        if (result.refused != nullptr) {
            ++summary.failed;
            return;
        }
        const auto stored = ShaderRecompiler::ShaderDiskCache::ReadEntryFile(result.key);
        if (!stored.has_value()) {
            ++summary.failed;
            return;
        }
        ++summary.compared;
        if (*stored == result.entry) {
            ++summary.matched;
        } else {
            ++summary.mismatched;
            if (printed++ < 20u) std::printf("verify: %s differs from its entry %s (%zu stored bytes, %zu translated)\n", source.c_str(), ShaderRecompiler::ShaderDiskCache::EntryName(result.key).c_str(), stored->size(), result.entry.size());
        }
        if (!result.planEntry.empty()) {
            if (const auto storedPlan = ShaderRecompiler::ShaderDiskCache::ReadEntryFile(result.planKey)) {
                ++summary.planCompared;
                if (*storedPlan != result.planEntry) {
                    ++summary.planMismatched;
                    if (printed++ < 20u) std::printf("verify: the resource plan of %s (plan at 0x%llx) differs from its entry %s\n", source.c_str(), static_cast<unsigned long long>(planAddress), ShaderRecompiler::ShaderDiskCache::EntryName(result.planKey).c_str());
                }
            }
        }
    } catch (const std::exception& error) {
        ++summary.failed;
        if (printed++ < 20u) std::printf("verify: %s failed: %s\n", source.c_str(), error.what());
    }
}

// The requests to compare, spread over the stages: the largest expected entry of each stage first,
// then the rest in turn, up to `count`.
template<typename T, typename TBytes>
std::vector<T> pickSpread(std::array<std::vector<T>, 8> byStage, std::uint64_t count, TBytes&& bytes) {
    for (auto& items : byStage) std::ranges::sort(items, std::ranges::greater{}, bytes);
    std::vector<T> picked;
    for (std::size_t round = 0; picked.size() < count; ++round) {
        bool any = false;
        for (auto& items : byStage) {
            if (round < items.size() && picked.size() < count) {
                picked.push_back(std::move(items[round]));
                any = true;
            }
        }
        if (!any) break;
    }
    return picked;
}

}

VerifySummary VerifyExisting(const VulkanDevice& device, const std::filesystem::path& store, std::uint64_t count) {
    VerifySummary summary;
    const auto contents = Store::Read(store, Store::ReadMode::Full);
    const auto current = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    std::unordered_set<Store::RequestId, Store::RequestIdHash> missed;
    for (const auto& seen : contents.seen) {
        if (seen.sourceVersion == current && !seen.hit) missed.insert(seen.id);
    }
    std::array<std::vector<const Store::RequestRecord*>, 8> byStage;
    std::unordered_set<Store::RequestId, Store::RequestIdHash> taken;
    for (const auto& request : contents.requests) {
        if (request.origin != Store::Origin::Recorded || request.sourceVersion != current || !missed.contains(request.id) || !taken.insert(request.id).second) continue;
        byStage[std::min<std::uint32_t>(request.stage, 7u)].push_back(&request);
    }
    const auto picked = pickSpread(std::move(byStage), count, &Store::RequestRecord::expectedEntryBytes);
    const DeviceTargets targets(device);
    std::uint64_t printed = 0;
    for (const auto* record : picked) {
        const auto location = contents.code.find(record->code);
        const auto code = location != contents.code.end() ? Store::ReadCode(store, location->second, record->code) : std::nullopt;
        const auto decoded = code.has_value() ? Store::DecodeCompactRequest(record->compact, record->codecVersion, *code, record->entryAddress, targets.For(record->stage, record->waveSize)) : nullptr;
        if (decoded == nullptr) {
            ++summary.failed;
            continue;
        }
        verifyTranslation(decoded->request, record->planAddress, describe(record->stage, record->entryAddress), summary, printed);
    }
    return summary;
}

namespace {

// Requests planned from images are translated after every request the title met.
constexpr std::uint64_t ImportedImageFirstUse = std::uint64_t{1} << 40u;

// Calls `visit` with the path and bytes of each stored shader image under `folder`, at any depth:
// a file that starts with the shader header magic and version. `visit` returns false to stop.
// Returns how many other files were met.
template<typename TVisit>
std::uint64_t forEachImage(const std::filesystem::path& folder, TVisit&& visit) {
    constexpr std::uint64_t LargestImage = std::uint64_t{64} << 20u;
    std::uint64_t others = 0;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator item(folder, std::filesystem::directory_options::skip_permission_denied, error), end; !error && item != end; item.increment(error)) {
        std::error_code fileError;
        if (!item->is_regular_file(fileError) || fileError) continue;
        const auto size = item->file_size(fileError);
        std::ifstream file(item->path(), std::ios::binary);
        std::array<std::uint32_t, 2> head{};
        if (fileError || size < sizeof(head) || size > LargestImage || !file.read(reinterpret_cast<char*>(head.data()), sizeof(head)) || head[0] != 0x34333231u || head[1] != 0x18u) {
            ++others;
            continue;
        }
        std::vector<std::byte> bytes(static_cast<std::size_t>(size));
        std::memcpy(bytes.data(), head.data(), sizeof(head));
        if (!file.read(reinterpret_cast<char*>(bytes.data() + sizeof(head)), static_cast<std::streamsize>(size - sizeof(head)))) {
            ++others;
            continue;
        }
        if (!visit(std::span<const std::byte>(bytes))) break;
    }
    return others;
}

// A refusal reason with its addresses and numbers taken out, so refusals group by kind.
std::string reasonKey(std::string_view prefix, std::string_view text) {
    std::string key(prefix);
    for (std::size_t index = 0; index < text.size() && key.size() < 120u; ++index) {
        if (std::isdigit(static_cast<unsigned char>(text[index]))) {
            key += '#';
            while (index + 1 < text.size() && (std::isxdigit(static_cast<unsigned char>(text[index + 1])) || text[index + 1] == 'x')) ++index;
            continue;
        }
        key += text[index];
    }
    return key;
}

}

ImageImportSummary ImportImages(const VulkanDevice& device, const std::filesystem::path& folder, const std::filesystem::path& store) {
    ImageImportSummary summary;
    const auto contents = Store::Read(store, Store::ReadMode::Index);
    const auto tool = TranslationRecorder::DeviceTargetRecord(device, Store::ProcessKind::Tool);
    ensureTarget(store, contents, tool);
    std::unordered_set<Store::RequestId, Store::RequestIdHash> known;
    for (const auto& request : contents.requests) known.insert(request.id);
    std::unordered_set<Store::CodeId, Store::CodeIdHash> knownCode;
    for (const auto& [code, location] : contents.code) knownCode.insert(code);
    const auto current = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    std::vector<Store::Record> records;
    const auto flush = [&] {
        if (records.empty()) return;
        if (!Store::Append(store, records)) summary.storeFailed = true;
        records.clear();
    };
    summary.otherFiles = forEachImage(folder, [&](std::span<const std::byte> bytes) {
        ++summary.images;
        std::optional<DriverDetail::ShaderSnapshot> snapshot;
        try {
            snapshot.emplace(DriverDetail::SnapshotOfShaderImage(bytes));
        } catch (const std::exception& error) {
            ++summary.refused[reasonKey("unreadable image: ", error.what())];
            return true;
        }
        ++summary.imagesByType[std::min<std::size_t>(snapshot->type, summary.imagesByType.size() - 1u)];
        const auto planned = DriverDetail::PlanRegistrationRequests(*snapshot, device);
        if (planned.requests.empty()) {
            ++summary.refused[reasonKey(planned.deferred ? "deferred: " : "", planned.refusal)];
            return true;
        }
        ++summary.planned;
        for (const auto& request : planned.requests) {
            std::vector<std::byte> key;
            ShaderRecompiler::ShaderDiskCache::BuildKey(request, ShaderRecompiler::HostSubgroupSizeOf(request), key);
            const auto id = Store::RequestIdOf(key);
            if (known.contains(id)) {
                ++summary.alreadyStored;
                continue;
            }
            const auto address = request.shader.codeAddress;
            auto record = requestRecord(request, id, current, tool.targetId, Store::Origin::ImportedImage, address, address, ImportedImageFirstUse, 0u);
            record.flags = Store::AddressFromRequest;
            const auto decoded = Store::DecodeCompactRequest(record.compact, Store::CompactCodecVersion, request.shader.code, address, request.target);
            if (decoded == nullptr || !ShaderRecompiler::ShaderDiskCache::RebuildsKey(decoded->request, key)) {
                ++summary.refused["request: does not rebuild its key from its record"];
                continue;
            }
            if (knownCode.insert(record.code).second) records.push_back(Store::EncodeCode(record.code, request.shader.code));
            records.push_back(Store::Encode(record));
            known.insert(id);
            ++summary.imported;
            ++summary.importedByStage[std::min<std::size_t>(record.stage, 7u)];
            if (records.size() >= AppendBatch) flush();
        }
        return true;
    });
    flush();
    return summary;
}

ImageVerifySummary VerifyImages(const VulkanDevice& device, const std::filesystem::path& folder, const std::filesystem::path& store, std::uint64_t count) {
    ImageVerifySummary summary;
    const auto contents = Store::Read(store, Store::ReadMode::Full);
    const auto current = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    std::unordered_set<Store::RequestId, Store::RequestIdHash> missed;
    for (const auto& seen : contents.seen) {
        if (seen.sourceVersion == current && !seen.hit) missed.insert(seen.id);
    }
    std::unordered_map<Store::RequestId, const Store::RequestRecord*, Store::RequestIdHash> recorded;
    for (const auto& request : contents.requests) {
        if (request.origin == Store::Origin::Recorded && request.sourceVersion == current && missed.contains(request.id)) recorded.emplace(request.id, &request);
    }
    struct Candidate {
        const Store::RequestRecord* recorded = nullptr;
        std::vector<std::byte> compact;
        std::vector<std::uint32_t> code;
        std::vector<std::byte> key;
    };
    std::array<std::vector<Candidate>, 8> byStage;
    std::unordered_set<Store::RequestId, Store::RequestIdHash> taken;
    static_cast<void>(forEachImage(folder, [&](std::span<const std::byte> bytes) {
        ++summary.images;
        try {
            const auto snapshot = DriverDetail::SnapshotOfShaderImage(bytes);
            const auto planned = DriverDetail::PlanRegistrationRequests(snapshot, device);
            for (const auto& request : planned.requests) {
                ++summary.requests;
                Candidate candidate;
                ShaderRecompiler::ShaderDiskCache::BuildKey(request, ShaderRecompiler::HostSubgroupSizeOf(request), candidate.key);
                const auto id = Store::RequestIdOf(candidate.key);
                const auto match = recorded.find(id);
                if (match == recorded.end()) continue;
                ++summary.titleEntries;
                auto& stage = byStage[std::min<std::uint32_t>(match->second->stage, 7u)];
                if (stage.size() >= count || !taken.insert(id).second) continue;
                const auto address = request.shader.codeAddress;
                candidate.recorded = match->second;
                candidate.compact = requestRecord(request, id, current, 0u, Store::Origin::ImportedImage, address, address, 0u, 0u).compact;
                candidate.code.assign(request.shader.code.begin(), request.shader.code.end());
                stage.push_back(std::move(candidate));
            }
        } catch (const std::exception&) {
            // Images the import refuses are counted there; they have nothing to compare.
        }
        return true;
    }));
    const auto picked = pickSpread(std::move(byStage), count, [](const Candidate& candidate) { return candidate.recorded->expectedEntryBytes; });
    const DeviceTargets targets(device);
    std::uint64_t printed = 0;
    for (const auto& candidate : picked) {
        const auto& record = *candidate.recorded;
        const auto source = "image request for the title's " + describe(record.stage, record.entryAddress);
        // The image's request, placed at the address the title's entry was translated for.
        const auto decoded = Store::DecodeCompactRequest(candidate.compact, Store::CompactCodecVersion, candidate.code, record.entryAddress, targets.For(record.stage, record.waveSize));
        if (decoded == nullptr || !ShaderRecompiler::ShaderDiskCache::RebuildsKey(decoded->request, candidate.key)) {
            ++summary.compare.failed;
            if (printed++ < 20u) std::printf("verify: %s does not rebuild its key at that address\n", source.c_str());
            continue;
        }
        verifyTranslation(decoded->request, record.planAddress, source, summary.compare, printed);
    }
    return summary;
}

}
