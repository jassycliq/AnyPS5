#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_TRANSLATIONREQUESTSTORE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_TRANSLATIONREQUESTSTORE_HPP

#include "Recompiler.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// The translation request store: `translation-requests.store` at the shader cache root holds the
// shader translation requests the title made or met in the shader disk cache, each once by its disk
// key, with each guest program's code once, so agc_compute_precompile can translate them again for
// a later source version. It is kept apart from compute-prewarm.manifest, which older builds cut at
// the first record kind they do not know and which the title reads whole at start.
//
// Records are framed and hashed like the pipeline journal. Unlike the manifest, a reader skips a
// record of a kind it does not know, and only a torn or corrupt tail is cut, so later record kinds
// survive older builds.
namespace AgcDriver::Graphics::TranslationStore {

inline constexpr std::string_view FileName = "translation-requests.store";
inline constexpr std::uint32_t FormatVersion = 1;
inline constexpr std::uint32_t CompactCodecVersion = 1;

[[nodiscard]] std::filesystem::path DefaultPath();

using RequestId = std::array<std::uint64_t, 2>;

struct CodeId {
    std::array<std::uint64_t, 2> hash{};
    std::uint64_t words = 0;
    bool operator==(const CodeId&) const = default;
};

struct RequestIdHash {
    std::size_t operator()(const RequestId& id) const { return static_cast<std::size_t>(id[0] ^ (id[1] * 0x9e3779b97f4a7c15ull)); }
};
struct CodeIdHash {
    std::size_t operator()(const CodeId& id) const { return static_cast<std::size_t>(id.hash[0] ^ (id.hash[1] * 0x9e3779b97f4a7c15ull) ^ id.words); }
};

// The id of a request: a hash of its variant disk key with the format and source version zeroed,
// the same in every source version whose key layout is the same.
[[nodiscard]] RequestId RequestIdOf(std::span<const std::byte> diskKey);
[[nodiscard]] CodeId CodeIdOf(std::span<const std::uint32_t> code);

enum class Kind : std::uint32_t {
    Target = 1,
    Code = 2,
    Request = 3,
    Seen = 4,
    Specialization = 5,
    Alias = 6,
    FolderImported = 7,
};

enum class Origin : std::uint8_t {
    Recorded = 1,
    ImportedKey = 2,
    ImportedManifest = 3,
    // Planned from a stored shader image as its registration would plan it, at a host address.
    ImportedImage = 4,
};

enum RequestFlag : std::uint8_t {
    // The entry carried no address (it was written from a rebuilt request), so the request's own
    // address was recorded.
    AddressFromRequest = 1u,
};

enum class ProcessKind : std::uint32_t {
    Title = 1,
    Tool = 2,
};

// The device and settings a process recorded or imported under.
struct TargetRecord {
    std::uint64_t targetId = 0;
    std::uint32_t vendorId = 0;
    std::uint32_t deviceId = 0;
    std::string deviceName;
    std::string driver;
    ProcessKind process = ProcessKind::Title;
    std::uint8_t gcn = 0;
    std::uint32_t layoutVersion = 0;
    std::uint64_t sourceVersion = 0;
    // A digest of the graphics target and the compute targets of wave 32 and 64, to compare a
    // headless device's targets with a window device's.
    std::array<std::uint64_t, 3> targetDigests{};
    // The disk keys' switch tail of the process.
    std::vector<std::byte> switches;
};

struct RequestRecord {
    RequestId id{};
    std::uint64_t sourceVersion = 0;
    std::uint32_t layoutVersion = 0;
    std::uint64_t targetId = 0;
    CodeId code;
    Origin origin = Origin::Recorded;
    std::uint8_t flags = 0;
    std::uint64_t entryAddress = 0;
    std::uint64_t planAddress = 0;
    std::uint64_t firstUseMilliseconds = 0;
    std::uint64_t expectedEntryBytes = 0;
    std::uint32_t stage = 0;
    std::uint32_t waveSize = 0;
    std::uint32_t codecVersion = CompactCodecVersion;
    // The compact request, uncompressed.
    std::vector<std::byte> compact;
};

struct SeenRecord {
    RequestId id{};
    std::uint64_t sourceVersion = 0;
    std::uint64_t runId = 0;
    std::uint64_t rank = 0;
    std::uint64_t milliseconds = 0;
    bool hit = false;
};

struct AliasRecord {
    RequestId recorded{};
    RequestId current{};
};

struct FolderRecord {
    std::uint64_t sourceVersion = 0;
    std::uint64_t entries = 0;
    std::int64_t newestEntry = 0;
    std::uint64_t imported = 0;
    std::vector<std::pair<std::string, std::uint64_t>> refused;
};

struct CodeLocation {
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

struct Contents {
    std::vector<TargetRecord> targets;
    std::unordered_map<CodeId, CodeLocation, CodeIdHash> code;
    std::vector<RequestRecord> requests;
    std::vector<SeenRecord> seen;
    std::vector<AliasRecord> aliases;
    std::vector<FolderRecord> folders;
    std::uint64_t validBytes = 0;
    std::uint64_t unknownRecords = 0;
    std::uint64_t undecodable = 0;
};

enum class ReadMode {
    // Request ids, code ids and the small records; request payloads and code are skipped.
    Index,
    // Everything but the code words.
    Full,
};

[[nodiscard]] Contents Read(const std::filesystem::path& path, ReadMode mode);
// The words of the code record at `location`, checked against `id`.
[[nodiscard]] std::optional<std::vector<std::uint32_t>> ReadCode(const std::filesystem::path& path, const CodeLocation& location, const CodeId& id);

struct Record {
    Kind kind;
    std::vector<std::byte> payload;
};

[[nodiscard]] Record Encode(const TargetRecord& record);
[[nodiscard]] Record EncodeCode(const CodeId& id, std::span<const std::uint32_t> words);
[[nodiscard]] Record Encode(const RequestRecord& record);
[[nodiscard]] Record Encode(const SeenRecord& record);
[[nodiscard]] Record Encode(const AliasRecord& record);
[[nodiscard]] Record Encode(const FolderRecord& record);

// Appends records under the store's lock, after cutting a torn or corrupt tail. False when the
// store cannot be opened, locked or written.
[[nodiscard]] bool Append(const std::filesystem::path& path, std::span<const Record> records);

// The request without its guest memory, linked programs, code and target, in a tagged form a later
// build reads with defaults for the fields it adds.
[[nodiscard]] std::vector<std::byte> EncodeCompactRequest(const ShaderRecompiler::RecompileRequest& request);

struct CompactRequest {
    std::vector<std::uint32_t> code;
    std::vector<std::byte> header;
    std::vector<std::uint32_t> userData;
    std::vector<std::uint32_t> fallbacks;
    std::vector<std::uint32_t> splitState;
    std::array<ShaderRecompiler::MemoryRegion, 1> memory{};
    ShaderRecompiler::RecompileRequest request{};
};

// The request at `address` with `code` and `target`; null for a record of a newer codec or one that
// does not decode. The memory is one region holding the code at the address.
[[nodiscard]] std::unique_ptr<CompactRequest> DecodeCompactRequest(std::span<const std::byte> compact, std::uint32_t codecVersion, std::span<const std::uint32_t> code, std::uint64_t address, const ShaderRecompiler::SpirvTarget& target);

// A digest of a target as the cache key holds it.
[[nodiscard]] std::uint64_t TargetDigest(const ShaderRecompiler::SpirvTarget& target);

}

#endif
