#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PIPELINEBINARYPACK_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PIPELINEBINARYPACK_HPP

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>
#include <array>
#include <atomic>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics::PipelineBinaries {

inline constexpr std::uint32_t FileMagic = 0x4b425041u;
inline constexpr std::uint32_t FileFormat = 1u;
inline constexpr std::size_t FileHeaderBytes = 32u;
inline constexpr std::uint32_t PipelineKind = 1u;
inline constexpr std::uint32_t MaxBinaries = 64u;
inline constexpr std::uint64_t MaxRecordBytes = std::uint64_t{1} << 30u;

struct Key {
    std::uint32_t size = 0;
    std::array<std::uint8_t, VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR> bytes{};
    auto operator<=>(const Key&) const = default;
    [[nodiscard]] bool Valid() const { return size != 0u && size <= bytes.size(); }
    [[nodiscard]] static Key Of(const VkPipelineBinaryKeyKHR& key);
    [[nodiscard]] VkPipelineBinaryKeyKHR Vulkan() const;
};

struct Identity {
    std::uint64_t low = 0;
    std::uint64_t high = 0;
    std::uint64_t variant = 0;
    auto operator<=>(const Identity&) const = default;
};

struct Binary {
    Key key;
    std::vector<std::byte> data;
    bool operator==(const Binary&) const = default;
};

struct Record {
    Identity identity;
    Key pipelineKey;
    Key globalKey;
    std::vector<Binary> binaries;
    bool operator==(const Record&) const = default;
};

[[nodiscard]] std::vector<std::byte> EncodePayload(const Record& record);
[[nodiscard]] std::optional<Record> DecodePayload(std::span<const std::byte> payload, bool withData = true);
[[nodiscard]] std::vector<std::byte> FrameRecord(const Record& record);
[[nodiscard]] std::vector<std::byte> NewFileHeader();

struct OpenSummary {
    std::uint64_t records = 0;
    std::uint64_t bytes = 0;
    std::uint64_t damaged = 0;
    std::uint64_t otherKeys = 0;
    std::uint64_t cutBytes = 0;
    bool replaced = false;
    bool locked = true;
    double scanMs = 0;
};

enum class AppendOutcome { Written, Present, Full, Failed };

class Pack {
public:
    Pack(std::filesystem::path path, Key globalKey, std::uint64_t maxBytes);
    Pack(const Pack&) = delete;
    Pack& operator=(const Pack&) = delete;

    OpenSummary Open();
    [[nodiscard]] std::optional<Record> Find(const Identity& identity, const Key& pipelineKey);
    [[nodiscard]] bool Holds(const Identity& identity) const;
    void Forget(const Identity& identity, const Key& pipelineKey);
    AppendOutcome Append(const Record& record, bool replace, std::uint64_t* writtenBytes = nullptr);
    [[nodiscard]] std::uint64_t Records() const;
    [[nodiscard]] std::uint64_t Bytes() const;
    [[nodiscard]] std::uint64_t Damaged() const;
    [[nodiscard]] bool Full() const;
    [[nodiscard]] const std::filesystem::path& Path() const { return path; }
    [[nodiscard]] const Key& GlobalKey() const { return globalKey; }

private:
    struct Entry {
        std::uint64_t offset = 0;
        std::uint64_t payloadBytes = 0;
        std::uint64_t payloadHash = 0;
    };
    using IndexKey = std::pair<Identity, Key>;

    OpenSummary openLocked(bool exclusive);
    void scanLocked(std::uint64_t from, std::uint64_t size, bool exclusive, OpenSummary& summary);
    void catchUp();
    bool refresh();
    [[nodiscard]] std::optional<Entry> lookup(const Identity& identity, const Key& pipelineKey) const;
    [[nodiscard]] std::optional<std::uint64_t> fileSize() const;

    std::filesystem::path path;
    std::filesystem::path lockPath;
    Key globalKey;
    std::uint64_t maxBytes = 0;
    std::mutex appendMutex;
    mutable std::shared_mutex indexMutex;
    std::map<IndexKey, Entry> index;
    std::uint64_t validBytes = 0;
    bool headerValid = false;
    std::atomic<std::uint64_t> damaged{0};
    std::atomic<bool> full{false};
};

}

#endif
