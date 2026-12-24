#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_COMPUTEPREWARMMANIFEST_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_COMPUTEPREWARMMANIFEST_HPP

#include "Recompiler.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace AgcDriver::Graphics::PrewarmManifest {

inline constexpr std::uint32_t FileMagic = 0x4d575041u;
inline constexpr std::uint32_t FileFormat = 1u;
inline constexpr std::size_t FileHeaderBytes = 32u;
inline constexpr std::uint32_t VersionKind = 1u;
inline constexpr std::uint32_t ProgramKind = 2u;
inline constexpr std::uint32_t PipelineKind = 3u;
inline constexpr std::uint32_t MilestoneKind = 4u;

inline constexpr std::uint32_t OriginRecorded = 0u;
inline constexpr std::uint32_t OriginImported = 1u;

inline constexpr std::uint32_t ProgramHasRequest = 1u;
inline constexpr std::uint32_t ProgramReconstructed = 2u;

inline constexpr std::uint32_t PipelineSpecialized = 1u;
inline constexpr std::uint32_t PipelineFullSubgroups = 2u;
inline constexpr std::uint32_t PipelineDispatchThreadLimit = 4u;
inline constexpr std::uint32_t PipelineBindlessHeap = 8u;
inline constexpr std::uint32_t PipelineBdaWrites = 16u;
inline constexpr std::uint32_t PipelineImageTableShader = 32u;
inline constexpr std::uint32_t PipelineSplitState = 64u;

struct ProgramKey {
    std::uint64_t codeHash = 0;
    std::uint64_t interfaceHash = 0;
    std::uint32_t codeWords = 0;
    std::uint32_t stage = 0;
    auto operator<=>(const ProgramKey&) const = default;
};

struct VersionRecord {
    std::uint64_t sourceVersion = 0;
    std::uint32_t origin = OriginRecorded;
    std::int64_t folderLastUsed = 0;
    bool operator==(const VersionRecord&) const = default;
};

struct ProgramRecord {
    std::uint64_t sourceVersion = 0;
    ProgramKey key;
    std::uint32_t waveSize = 0;
    std::uint32_t flags = 0;
    std::string request;
    bool operator==(const ProgramRecord&) const = default;
};

struct PipelineRecord {
    std::uint64_t sourceVersion = 0;
    ProgramKey key;
    std::uint64_t sequence = 0;
    std::uint64_t spirvWords = 0;
    ShaderRecompiler::PipelineIdentity identity;
    std::uint32_t pushBytes = 0;
    std::uint32_t hostSubgroupSize = 0;
    std::uint32_t flags = 0;
    std::uint32_t scratchPoolSlotDwords = 0;
    std::uint32_t workgroupMemoryDwords = 0;
    // ShaderRecompiler::RecordedConstantLayout of the build that recorded it; 0 in the records made before it was stored.
    std::uint32_t constantLayout = ShaderRecompiler::RecordedConstantLayout;
    std::vector<std::uint32_t> classes;
    std::vector<ShaderRecompiler::PipelineSpecializationConstant> constants;
    std::vector<ShaderRecompiler::RecordedBinding> bindings;
    bool operator==(const PipelineRecord&) const = default;
    [[nodiscard]] bool Specialized() const { return (flags & PipelineSpecialized) != 0u; }
};

struct MilestoneRecord {
    std::uint64_t sourceVersion = 0;
    std::uint64_t present = 0;
    std::uint64_t sequence = 0;
    bool operator==(const MilestoneRecord&) const = default;
};

struct PresentStop {
    std::uint64_t sourceVersion = 0;
    std::uint64_t present = 0;
    std::optional<std::uint64_t> sequence;
    [[nodiscard]] bool Keeps(const PipelineRecord& record) const;
};

struct Record {
    std::uint32_t kind = 0;
    std::vector<std::byte> payload;
};

struct Contents {
    bool headerValid = false;
    std::uint64_t validBytes = 0;
    std::uint64_t fileBytes = 0;
    std::vector<VersionRecord> versions;
    std::vector<ProgramRecord> programs;
    std::vector<PipelineRecord> pipelines;
    std::vector<MilestoneRecord> milestones;
    std::vector<std::uint64_t> versionOrder;
};

[[nodiscard]] std::uint64_t ProgramKeyHash(const ProgramKey& key);
[[nodiscard]] std::uint64_t SpecializationHash(std::span<const std::uint32_t> classes, std::span<const ShaderRecompiler::PipelineSpecializationConstant> constants);
[[nodiscard]] std::uint64_t PipelineRecordHash(const PipelineRecord& record);

[[nodiscard]] Record Encode(const VersionRecord& record);
[[nodiscard]] Record Encode(const ProgramRecord& record);
[[nodiscard]] Record Encode(const PipelineRecord& record);
[[nodiscard]] Record Encode(const MilestoneRecord& record);
[[nodiscard]] std::optional<VersionRecord> DecodeVersion(std::span<const std::byte> payload);
[[nodiscard]] std::optional<ProgramRecord> DecodeProgram(std::span<const std::byte> payload, bool withRequest = true);
[[nodiscard]] std::optional<PipelineRecord> DecodePipeline(std::span<const std::byte> payload);
[[nodiscard]] std::optional<MilestoneRecord> DecodeMilestone(std::span<const std::byte> payload);

[[nodiscard]] bool PresentMilestone(std::uint64_t present);
[[nodiscard]] PresentStop StopAtPresent(std::span<const MilestoneRecord> milestones, std::uint64_t sourceVersion, std::uint64_t present);

[[nodiscard]] std::vector<std::byte> NewFileHeader();
[[nodiscard]] Contents Parse(std::span<const std::byte> file, bool withRequests = true);

[[nodiscard]] std::filesystem::path DefaultPath();
[[nodiscard]] bool Enabled();

[[nodiscard]] Contents Read(const std::filesystem::path& path, bool withRequests = true);
bool Append(const std::filesystem::path& path, std::span<const Record> records);
// Rewrites the file with the current version and the newest `keepVersions` others; false when it
// would keep every version (the file is then neither rewritten nor changed) or cannot.
bool Compact(const std::filesystem::path& path, std::uint64_t currentVersion, std::uint32_t keepVersions);

struct RekeyCounts {
    std::uint64_t programs = 0;
    std::uint64_t pipelines = 0;
};

// Rewrites the program and pipeline records whose key `keys` maps to another key and leaves every
// other record as it was; nullopt when the file cannot be locked, read or replaced.
[[nodiscard]] std::optional<RekeyCounts> Rekey(const std::filesystem::path& path, const std::map<ProgramKey, ProgramKey>& keys);
[[nodiscard]] std::uint64_t MaxBytes();
[[nodiscard]] std::uint32_t KeptVersions();

class Writer {
public:
    explicit Writer(std::filesystem::path path);
    ~Writer();
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;
    void Enqueue(std::function<std::optional<Record>()> build);
    void Flush();
    [[nodiscard]] std::uint64_t Written() const;
    [[nodiscard]] std::uint64_t Failures() const;

private:
    struct State;
    std::shared_ptr<State> state;
};

}

#endif
