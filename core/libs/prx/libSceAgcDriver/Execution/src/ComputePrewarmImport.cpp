#include "prx/libSceAgcDriver/Execution/include/ComputePrewarm.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ComputePrewarmManifest.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Pipeline.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineJournal.hpp"
#include "CacheKey.hpp"
#include "ControlFlow/RequestSerializer.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace AgcDriver::ComputePrewarm {

namespace {

namespace Manifest = Graphics::PrewarmManifest;

struct ContentKey {
    std::size_t operator()(const ShaderRecompiler::SpirvContentHash& hash) const {
        return static_cast<std::size_t>(hash.low ^ (hash.high * 0x9e3779b97f4a7c15ull));
    }
};

struct JournaledModule {
    std::uint64_t order = 0;
    ShaderRecompiler::PipelineIdentity identity;
    ShaderRecompiler::SpirvContentHash content;
    std::uint64_t words = 0;
    std::uint32_t pushBytes = 0;
    std::uint32_t hostSubgroupSize = 0;
    std::uint32_t flags = 0;
    std::uint32_t scratchPoolSlotDwords = 0;
    std::uint32_t workgroupMemoryDwords = 0;
    std::vector<ShaderRecompiler::RecordedBinding> bindings;
};

struct SpecializedEntry {
    ShaderRecompiler::SpirvContentHash base;
    std::vector<std::uint32_t> classes;
    std::vector<ShaderRecompiler::PipelineSpecializationConstant> constants;
};

struct VariantEntry {
    ProgramKey key;
    std::uint32_t waveSize = 0;
    std::uint64_t address = 0;
    ShaderRecompiler::ShaderDiskCache::VariantKeyFields fields;
};

std::optional<std::int64_t> lastUsedSeconds(const std::filesystem::path& folder) {
    std::error_code error;
    auto stamp = std::filesystem::last_write_time(folder / "last-used", error);
    if (error) stamp = std::filesystem::last_write_time(folder, error);
    if (error) return std::nullopt;
    return std::chrono::duration_cast<std::chrono::seconds>(stamp.time_since_epoch()).count();
}

std::filesystem::path versionFolder(const std::filesystem::path& root, std::uint64_t version) {
    char name[17];
    std::snprintf(name, sizeof(name), "%016llx", static_cast<unsigned long long>(version));
    return root / name;
}

std::vector<Manifest::Record> laterVersions(const Manifest::Contents& existing, const std::filesystem::path& root, std::int64_t importedUsed) {
    std::map<std::uint64_t, Manifest::VersionRecord> described;
    for (const auto& record : existing.versions) {
        const auto [slot, added] = described.try_emplace(record.sourceVersion, record);
        if (added) continue;
        if (record.origin == Manifest::OriginImported) slot->second.origin = record.origin;
        slot->second.folderLastUsed = std::max(slot->second.folderLastUsed, record.folderLastUsed);
    }
    std::vector<Manifest::Record> records;
    for (auto version = existing.versionOrder.rbegin(); version != existing.versionOrder.rend(); ++version) {
        const auto found = described.find(*version);
        auto used = lastUsedSeconds(versionFolder(root, *version));
        if (!used.has_value() && found != described.end() && found->second.folderLastUsed != 0) used = found->second.folderLastUsed;
        if (!used.has_value() || *used <= importedUsed) continue;
        const auto origin = found != described.end() ? found->second.origin : Manifest::OriginRecorded;
        records.push_back(Manifest::Encode(Manifest::VersionRecord{*version, origin, *used}));
    }
    return records;
}

std::uint32_t moduleFlags(const ShaderRecompiler::RecompileResult& module, bool specialized) {
    return (specialized ? Manifest::PipelineSpecialized : 0u) | (module.fullSubgroups ? Manifest::PipelineFullSubgroups : 0u) | (module.dispatchThreadLimit ? Manifest::PipelineDispatchThreadLimit : 0u) | (module.bindlessHeap ? Manifest::PipelineBindlessHeap : 0u) | (module.bdaWrites ? Manifest::PipelineBdaWrites : 0u) | (module.imageTableShader != 0u ? Manifest::PipelineImageTableShader : 0u) | (module.splitStateLanes != 0u ? Manifest::PipelineSplitState : 0u);
}

}

std::optional<ImportSummary> ImportVersionFolder(const std::filesystem::path& folder, const std::filesystem::path& manifest, const ShaderRecompiler::SpirvTarget* computeTarget32, const ShaderRecompiler::SpirvTarget* computeTarget64) {
    std::vector<JournaledModule> journaled;
    std::unordered_set<std::uint64_t> wordCounts;
    const auto journal = Graphics::ReadJournalComputeModules(folder / "pipelines.journal", [&](const Graphics::JournaledCompute& compute) {
        const auto& module = *compute.module;
        JournaledModule entry;
        entry.order = compute.order;
        entry.identity = compute.identity;
        entry.content = module.spirv.ContentHash();
        entry.words = module.spirv.size();
        entry.pushBytes = static_cast<std::uint32_t>(module.pushConstants.size());
        entry.hostSubgroupSize = module.hostSubgroupSize;
        entry.flags = moduleFlags(module, false);
        entry.scratchPoolSlotDwords = module.scratchPoolSlotDwords;
        entry.workgroupMemoryDwords = module.workgroupMemoryDwords;
        entry.bindings = ShaderRecompiler::RecordedBindingsOf(module);
        wordCounts.insert(entry.words);
        journaled.push_back(std::move(entry));
    });
    if (!journal.has_value()) return std::nullopt;
    ImportSummary summary;
    summary.sourceVersion = journal->sourceVersion;
    summary.journalPipelines = journaled.size();
    const auto existing = Manifest::Read(manifest, false);
    summary.inManifest = std::ranges::any_of(existing.pipelines, [&](const Manifest::PipelineRecord& record) { return record.sourceVersion == summary.sourceVersion; });
    if (summary.inManifest || journaled.empty()) return summary;
    std::unordered_map<ShaderRecompiler::SpirvContentHash, std::vector<SpecializedEntry>, ContentKey> specialized;
    std::unordered_map<ShaderRecompiler::SpirvContentHash, std::vector<std::size_t>, ContentKey> variantsByBase;
    std::vector<VariantEntry> variants;
    constexpr std::string_view tag = "specialized-spirv";
    std::error_code error;
    for (std::filesystem::directory_iterator item(folder, error), end; !error && item != end; item.increment(error)) {
        const auto& path = item->path();
        if (path.extension() != ".bin" || path.stem().native().size() != 32u) continue;
        const auto header = ShaderRecompiler::ShaderDiskCache::ReadForeignEntry(path, false);
        if (!header.has_value() || header->sourceVersion != summary.sourceVersion) continue;
        if (header->key.size() >= tag.size() && std::memcmp(header->key.data(), tag.data(), tag.size()) == 0) {
            if (header->payloadBytes % sizeof(std::uint32_t) != 0u || !wordCounts.contains(header->payloadBytes / sizeof(std::uint32_t))) continue;
            auto fields = ShaderRecompiler::ParseSpecializedCacheKey(header->key);
            if (!fields.has_value()) continue;
            const auto whole = ShaderRecompiler::ShaderDiskCache::ReadForeignEntry(path, true);
            if (!whole.has_value() || whole->payload.size() % sizeof(std::uint32_t) != 0u) continue;
            std::vector<std::uint32_t> words(whole->payload.size() / sizeof(std::uint32_t));
            std::memcpy(words.data(), whole->payload.data(), whole->payload.size());
            const auto content = ShaderRecompiler::SharedSpirv{std::move(words)}.ContentHash();
            specialized[content].push_back({fields->base, std::move(fields->classes), std::move(fields->constants)});
            ++summary.specializedEntries;
            continue;
        }
        auto fields = ShaderRecompiler::ShaderDiskCache::ParseVariantKey(header->key);
        if (!fields.has_value() || fields->format != header->format || fields->request[1] != static_cast<std::uint64_t>(ShaderRecompiler::ShaderStage::Compute) || fields->request.size() < 5u) continue;
        const auto key = KeyOfWords(fields->request);
        if (!key.has_value()) continue;
        const auto whole = ShaderRecompiler::ShaderDiskCache::ReadForeignEntry(path, true);
        if (!whole.has_value()) continue;
        const auto base = ShaderRecompiler::ShaderDiskCache::ForeignArtifactContent(whole->payload);
        if (!base.has_value()) continue;
        VariantEntry variant;
        variant.key = *key;
        variant.waveSize = static_cast<std::uint32_t>(fields->request[4]);
        // The program is rebuilt at the code address its entry carries, so the entries the
        // precompile writes from it name the program the title translated.
        // An entry whose fields after its SPIR-V do not decode under this build takes its plan's
        // address, as the title compiled a program's variants from the program its plan was built from.
        if (const auto info = ShaderRecompiler::ShaderDiskCache::ReadForeignVariantInfo(path)) variant.address = info->shaderHash;
        else if (const auto planKey = ShaderRecompiler::ShaderDiskCache::PlanKeyOfVariantKey(header->key)) variant.address = ShaderRecompiler::ShaderDiskCache::ForeignPlanAddress(folder / ShaderRecompiler::ShaderDiskCache::EntryName(*planKey)).value_or(0u);
        variant.fields = std::move(*fields);
        variantsByBase[*base].push_back(variants.size());
        variants.push_back(std::move(variant));
        ++summary.variantEntries;
    }
    std::vector<Manifest::Record> records;
    const auto used = lastUsedSeconds(folder).value_or(0);
    records.push_back(Manifest::Encode(Manifest::VersionRecord{summary.sourceVersion, Manifest::OriginImported, used}));
    std::set<std::uint64_t> written;
    std::set<ProgramKey> programs;
    const auto emit = [&](const JournaledModule& module, const VariantEntry& variant, const SpecializedEntry* specialization) {
        Manifest::PipelineRecord record;
        record.sourceVersion = summary.sourceVersion;
        record.key = variant.key;
        record.sequence = module.order + 1u;
        record.spirvWords = module.words;
        record.identity = module.identity;
        record.pushBytes = module.pushBytes;
        record.hostSubgroupSize = module.hostSubgroupSize;
        record.flags = module.flags | (specialization != nullptr ? Manifest::PipelineSpecialized : 0u);
        record.scratchPoolSlotDwords = module.scratchPoolSlotDwords;
        record.workgroupMemoryDwords = module.workgroupMemoryDwords;
        if (specialization != nullptr) {
            record.classes = specialization->classes;
            record.constants = specialization->constants;
        }
        record.bindings = module.bindings;
        if (!written.insert(Manifest::PipelineRecordHash(record)).second) return false;
        records.push_back(Manifest::Encode(record));
        programs.insert(variant.key);
        ++summary.pipelineRecords;
        return true;
    };
    for (const auto& module : journaled) {
        bool linked = false;
        if (const auto found = specialized.find(module.content); found != specialized.end()) {
            for (const auto& entry : found->second) {
                const auto bases = variantsByBase.find(entry.base);
                if (bases == variantsByBase.end()) continue;
                for (const auto index : bases->second) linked = emit(module, variants[index], &entry) || linked;
            }
        }
        if (const auto bases = variantsByBase.find(module.content); bases != variantsByBase.end()) {
            for (const auto index : bases->second) linked = emit(module, variants[index], nullptr) || linked;
        }
        if (linked) ++summary.linkedPipelines;
    }
    std::set<ProgramKey> requested;
    for (const auto& variant : variants) {
        if (!programs.contains(variant.key) || requested.contains(variant.key)) continue;
        const ShaderRecompiler::RequestTargets targets{nullptr, computeTarget32, computeTarget64};
        const auto parsed = variant.address != 0u ? ShaderRecompiler::RecompileCacheKey::ParseRequest(variant.fields.request, variant.fields.code, variant.address, targets, variant.fields.layout) : nullptr;
        if (parsed == nullptr) {
            ++summary.programsUnparsed;
            continue;
        }
        requested.insert(variant.key);
        Manifest::ProgramRecord record;
        record.sourceVersion = summary.sourceVersion;
        record.key = variant.key;
        record.waveSize = variant.waveSize;
        record.flags = Manifest::ProgramHasRequest | Manifest::ProgramReconstructed;
        record.request = ShaderRecompiler::RequestSerializer{}.Serialize(parsed->request);
        records.push_back(Manifest::Encode(record));
        ++summary.programRecords;
    }
    if (summary.pipelineRecords == 0u) return summary;
    const auto later = laterVersions(existing, folder.parent_path(), used);
    summary.laterVersions = later.size();
    records.insert(records.end(), later.begin(), later.end());
    constexpr std::size_t Batch = 256u;
    for (std::size_t first = 0; first < records.size(); first += Batch) {
        const auto count = std::min(Batch, records.size() - first);
        if (!Manifest::Append(manifest, std::span<const Manifest::Record>(records).subspan(first, count))) return std::nullopt;
    }
    return summary;
}

}
