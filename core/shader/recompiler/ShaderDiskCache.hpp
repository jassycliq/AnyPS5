#ifndef CORE_SHADER_RECOMPILER_SHADERDISKCACHE_HPP
#define CORE_SHADER_RECOMPILER_SHADERDISKCACHE_HPP

#include "CompiledVariant.hpp"
#include "IntermediateRepresentation/IrMetadata/ResourcePlan.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ShaderRecompiler {
struct NanSpeculationConfig;
}

namespace ShaderRecompiler::ShaderDiskCache {

// Upstream's number plus 1000 while entries hold fields upstream's do not, so neither build reads the other's.
inline constexpr std::uint32_t FormatVersion = 1127;

[[nodiscard]] constexpr bool ReadableForeignFormat(std::uint32_t format) {
    return format == FormatVersion;
}

enum class LoadStatus {
    Loaded,
    Absent,
    KeyMismatch,
    Rejected,
};

struct Counters {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t writes = 0;
    std::uint64_t loadFailures = 0;
    std::uint64_t writeFailures = 0;
    std::uint64_t bytesRead = 0;
    std::uint64_t bytesWritten = 0;
    std::uint64_t planHits = 0;
    std::uint64_t planMisses = 0;
    std::uint64_t planWrites = 0;
    std::uint64_t planLoadFailures = 0;
    std::uint64_t specializedHits = 0;
    std::uint64_t specializedMisses = 0;
    std::uint64_t specializedWrites = 0;
    std::uint64_t specializedLoadFailures = 0;
    std::uint64_t prebuiltHits = 0;
    std::uint64_t prebuiltMisses = 0;
    std::uint64_t prebuiltRejected = 0;
    std::uint64_t lookupNanoseconds = 0;
    std::uint64_t readNanoseconds = 0;
    std::uint64_t decodeNanoseconds = 0;
    std::uint64_t loadNanoseconds = 0;
    std::uint64_t maxLoadNanoseconds = 0;
    std::uint64_t prebuiltBytesRead = 0;
    std::uint64_t prebuiltLoadNanoseconds = 0;
    // Summed translation time per ShaderStage, every thread's time added.
    std::array<std::uint64_t, 8> compileNanoseconds{};
    std::array<std::uint64_t, 8> compiles{};
};

[[nodiscard]] std::uint64_t SourceVersion();
[[nodiscard]] std::uint64_t SourceVersionFor(const NanSpeculationConfig& speculation, bool exactF32);

void BuildKey(const RecompileRequest& request, std::uint32_t hostSubgroupSize, std::vector<std::byte>& key);

[[nodiscard]] std::string EntryName(std::span<const std::byte> key);

[[nodiscard]] std::string PipelineCacheFileName(std::uint32_t vendorID, std::uint32_t deviceID, std::uint32_t driverVersion, std::span<const std::uint8_t> uuid);
[[nodiscard]] bool IsPipelineCacheFileName(const std::filesystem::path& name);
[[nodiscard]] std::filesystem::path SeedMarker(const std::filesystem::path& pipelineCacheFile);

void EncodeResult(const RecompileResult& result, std::vector<std::byte>& out);
[[nodiscard]] bool DecodeResult(std::span<const std::byte> bytes, RecompileResult& result, std::shared_ptr<const void> owner = nullptr);
[[nodiscard]] bool ValidateCachedSpirv(std::span<const std::uint32_t> words, bool nonConstantImageOffsets);

[[nodiscard]] std::vector<std::byte> EncodeEntry(std::span<const std::byte> key, const CompiledVariant& variant);
[[nodiscard]] LoadStatus DecodeEntry(std::span<const std::byte> file, std::span<const std::byte> key, CompiledVariant& variant, std::shared_ptr<const void> owner = nullptr);
[[nodiscard]] LoadStatus DecodePrebuiltEntry(std::span<const std::byte> file, std::span<const std::byte> key, CompiledVariant& variant, bool nonConstantImageOffsets);

void BuildPlanKey(const RecompileRequest& request, std::uint32_t hostSubgroupSize, std::vector<std::byte>& key);
[[nodiscard]] bool EncodePlan(const IrResourcePlan& plan, std::vector<std::byte>& out);
[[nodiscard]] bool DecodePlan(std::span<const std::byte> bytes, IrResourcePlan& plan);
[[nodiscard]] std::vector<std::byte> EncodePlanEntry(std::span<const std::byte> key, const IrResourcePlan& plan);
[[nodiscard]] LoadStatus DecodePlanEntry(std::span<const std::byte> file, std::span<const std::byte> key, IrResourcePlan& plan);

[[nodiscard]] bool Enabled();
[[nodiscard]] std::filesystem::path EntryDirectory();

[[nodiscard]] bool Load(std::span<const std::byte> key, CompiledVariant& variant, bool nonConstantImageOffsets = false);
void Store(std::vector<std::byte> key, std::shared_ptr<const CompiledVariant> variant);
[[nodiscard]] std::shared_ptr<const CompiledVariant> Persist(std::span<const std::byte> key, const CompiledVariant& variant);
[[nodiscard]] bool LoadPlan(std::span<const std::byte> key, IrResourcePlan& plan);
[[nodiscard]] std::shared_ptr<const IrResourcePlan> LoadSharedPlan(std::span<const std::byte> key, std::uint64_t shaderHash);
// The entry carries `shaderHash` as the plan's code address when given, whatever the plan holds.
void StorePlan(std::vector<std::byte> key, std::shared_ptr<const IrResourcePlan> plan, std::optional<std::uint64_t> shaderHash = std::nullopt);
[[nodiscard]] bool LoadSpecialized(std::span<const std::byte> key, std::vector<std::uint32_t>& words, bool* pending = nullptr, std::size_t expectedWords = 0);
void StoreSpecialized(std::vector<std::byte> key, std::vector<std::uint32_t> words);
void Flush();
void HoldWrites(bool held);
void ReleaseMapped(const SharedSpirv& spirv) noexcept;
void Shutdown();
[[nodiscard]] unsigned Writers();
[[nodiscard]] std::uint64_t MappedBytes();
[[nodiscard]] Counters Totals();
void NoteCompileTime(ShaderStage stage, std::uint64_t nanoseconds);

// Whether an entry for `key` is where Load looks: a prebuilt pack, a loose prebuilt folder or this
// source version's folder.
[[nodiscard]] bool Contains(std::span<const std::byte> key);
// The bytes of the entry file for `key` in this source version's folder or a loose prebuilt folder.
[[nodiscard]] std::optional<std::vector<std::byte>> ReadEntryFile(std::span<const std::byte> key);
enum class EntryKind { Variant, Plan };
// Writes a whole encoded entry file for `key` into this source version's folder, synchronously and
// atomically, and counts it.
[[nodiscard]] bool WriteEntryFile(std::span<const std::byte> key, std::span<const std::byte> file, EntryKind kind);
// Whether `request` builds `key` once the key's format and source version are taken as this build's:
// the key a variant entry of another version would have under this build.
[[nodiscard]] bool RebuildsKey(const RecompileRequest& request, std::span<const std::byte> key);
// The variant key `key` with its format and source version zeroed: the same for one request in
// every source version whose key layout is the same.
[[nodiscard]] std::vector<std::byte> VersionlessKey(std::span<const std::byte> key);

inline constexpr std::string_view ImportLock = "import.lock";
inline constexpr std::string_view PipelineBinaryPack = "pipeline-binaries.pack";

struct ForeignEntry {
    std::uint32_t format = 0;
    std::uint64_t sourceVersion = 0;
    std::uint64_t payloadBytes = 0;
    std::vector<std::byte> key;
    std::vector<std::byte> payload;
};

[[nodiscard]] std::optional<ForeignEntry> ReadForeignEntry(const std::filesystem::path& file, bool withPayload);

struct VariantKeyFields {
    std::uint32_t format = 0;
    std::uint64_t sourceVersion = 0;
    std::uint8_t gcn = 0;
    std::vector<std::uint64_t> request;
    std::vector<std::uint32_t> code;
    std::uint32_t hostSubgroupSize = 0;
    BindingLayout layout;
};

[[nodiscard]] std::optional<VariantKeyFields> ParseVariantKey(std::span<const std::byte> key);
[[nodiscard]] std::optional<SpirvContentHash> ForeignArtifactContent(std::span<const std::byte> payload);

// The resource plan key of the program a variant key of any readable format belongs to: the
// variant key without its binding layout, marked as a plan's.
[[nodiscard]] std::optional<std::vector<std::byte>> PlanKeyOfVariantKey(std::span<const std::byte> variantKey);
// The code address a resource plan entry of any readable format carries.
[[nodiscard]] std::optional<std::uint64_t> ForeignPlanAddress(const std::filesystem::path& file);

struct ForeignVariantInfo {
    std::uint64_t shaderHash = 0;
    std::vector<VertexInput> vertexInputs;
};
// The code address and vertex inputs a variant entry of any readable format carries, read past its
// SPIR-V without reading it. Null when the fields after the SPIR-V do not decode in this build's
// layout of the entry's format.
[[nodiscard]] std::optional<ForeignVariantInfo> ReadForeignVariantInfo(const std::filesystem::path& file);

}

#endif
