#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_RETRANSLATE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_RETRANSLATE_HPP

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace AgcDriver {
class VulkanDevice;
}

// agc_compute_precompile's translation pass: the import of translation requests from earlier
// shader cache version folders into the translation request store, and the translation of the
// store's requests into the current source version's folder before any pipeline is built.
namespace AgcDriver::Retranslate {

struct ImportSummary {
    std::uint64_t sourceVersion = 0;
    std::uint64_t variants = 0;
    std::uint64_t imported = 0;
    std::uint64_t alreadyStored = 0;
    std::array<std::uint64_t, 8> importedByStage{};
    std::map<std::string, std::uint64_t> refused;
    bool alreadyImported = false;
    bool layoutDiffers = false;
    bool captured = false;
    bool storeFailed = false;
};

// Imports the variant requests of one version folder into `store`. A request is imported only when
// its key rebuilds under this build with the address its entry carries; an entry without an address
// is never a source. With `markCaptured`, the folder gets its `captured` marker once every variant
// entry with an address has its request in the store.
[[nodiscard]] std::optional<ImportSummary> ImportFolder(const VulkanDevice& device, const std::filesystem::path& folder, const std::filesystem::path& store, bool markCaptured);

struct ImageImportSummary {
    std::uint64_t images = 0;
    std::uint64_t otherFiles = 0;
    std::uint64_t planned = 0;
    std::uint64_t imported = 0;
    std::uint64_t alreadyStored = 0;
    std::array<std::uint64_t, 16> imagesByType{};
    std::array<std::uint64_t, 8> importedByStage{};
    // Images whose registration plans nothing, and requests not imported, by reason.
    std::map<std::string, std::uint64_t> refused;
    bool storeFailed = false;
};

// Imports into `store` the translation requests that registering each stored shader image under
// `folder` would prepare: files that start with the shader header magic and version, at any depth.
// Each request is planned as the title's registration plans it, at a host code address, and kept
// only when its record rebuilds its disk key; requests whose ids the store holds are skipped.
[[nodiscard]] ImageImportSummary ImportImages(const VulkanDevice& device, const std::filesystem::path& folder, const std::filesystem::path& store);

struct PassOptions {
    std::filesystem::path store;
    std::uint32_t workers = 1;
    std::uint64_t reserveBytes = std::uint64_t{2048} << 20u;
    std::uint64_t minFreeBytes = std::uint64_t{20} << 30u;
    // Source versions, newest first by their records' order in the store, whose requests are
    // translated again.
    std::uint32_t newestVersions = 3;
    bool list = false;
    std::function<std::optional<std::string>()> busy;
};

struct PassSummary {
    std::uint64_t selected = 0;
    std::uint64_t written = 0;
    std::uint64_t present = 0;
    std::uint64_t plansWritten = 0;
    std::uint64_t plansWithheld = 0;
    std::uint64_t failed = 0;
    std::uint64_t aliases = 0;
    std::uint64_t bytesWritten = 0;
    std::uint64_t memoryHeld = 0;
    std::uint64_t lowestFreeBytes = 0;
    std::array<std::uint64_t, 8> writtenByStage{};
    std::map<std::string, std::uint64_t> refused;
    std::optional<std::string> busy;
    std::optional<std::string> stopped;
    double seconds = 0.0;
};

[[nodiscard]] PassSummary RunPass(const VulkanDevice& device, const PassOptions& options);

struct VerifySummary {
    std::uint64_t compared = 0;
    std::uint64_t matched = 0;
    std::uint64_t mismatched = 0;
    std::uint64_t planCompared = 0;
    std::uint64_t planMismatched = 0;
    std::uint64_t failed = 0;
};

// Translates again, in compare mode, up to `count` requests the title recorded and stored (missed)
// in the current source version, spread over the stages, and compares the bytes with its entries.
[[nodiscard]] VerifySummary VerifyExisting(const VulkanDevice& device, const std::filesystem::path& store, std::uint64_t count);

struct ImageVerifySummary {
    std::uint64_t images = 0;
    std::uint64_t requests = 0;
    // Requests whose ids the title recorded, missed and stored in the current source version.
    std::uint64_t titleEntries = 0;
    VerifySummary compare;
};

// Plans the stored shader images under `folder` as ImportImages does and, for up to `count` of their
// requests that the title recorded and stored in the current source version, spread over the
// stages, translates the image's request in compare mode at the title's code and plan addresses and
// compares the bytes with the title's entries.
[[nodiscard]] ImageVerifySummary VerifyImages(const VulkanDevice& device, const std::filesystem::path& folder, const std::filesystem::path& store, std::uint64_t count);

}

#endif
