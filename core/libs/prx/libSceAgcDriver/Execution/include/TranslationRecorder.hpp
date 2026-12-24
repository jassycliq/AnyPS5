#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_TRANSLATIONRECORDER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_TRANSLATIONRECORDER_HPP

#include "prx/libSceAgcDriver/Graphics/include/TranslationRequestStore.hpp"
#include <cstdint>
#include <filesystem>
#include <vector>

namespace AgcDriver {
class VulkanDevice;
}

// Records the shader translation requests the title stores in, or loads from, the shader disk cache
// into the translation request store, so agc_compute_precompile can translate them again for a later
// source version. A request is recorded once per disk key and kept only when decoding its record
// rebuilds the disk key it was stored under. A hit records only a seen note once the store's ids are
// known. The work on the translating thread is an encode, a decode and a key rebuild per miss, and
// one hash per hit; the writing is done on a thread of its own. APS5_NO_TRANSLATION_RECORD=1 turns it
// off; it is also off while the shader disk cache is.
namespace AgcDriver::TranslationRecorder {

// Starts recording for the device the title draws with, once per process.
void Start(const VulkanDevice& device);
// Turns recording off for the rest of the process; agc_compute_precompile calls it first.
void Disable();
// Writes what is queued, for tests and shutdown.
void Flush();

struct Counters {
    std::uint64_t requests = 0;
    std::uint64_t seen = 0;
    std::uint64_t code = 0;
    std::uint64_t roundTripRefusals = 0;
    std::uint64_t dropped = 0;
    std::uint64_t errors = 0;
    std::uint64_t writeFailures = 0;
};
[[nodiscard]] Counters Totals();

// Starts recording into `store` without a device, with the targets the requests carry: for tests.
void StartForTest(const std::filesystem::path& store);

// Starts recording into `store` with `target` as the process's target record, once per process.
void StartRecording(Graphics::TranslationStore::TargetRecord target, const std::filesystem::path& store);
// The switch tail this process's disk keys end in.
[[nodiscard]] std::vector<std::byte> SwitchTail();
// The id of a target record: a hash of its contents.
[[nodiscard]] std::uint64_t TargetIdOf(const Graphics::TranslationStore::TargetRecord& target);

// The target record of a device for a process of this build and its settings.
[[nodiscard]] Graphics::TranslationStore::TargetRecord DeviceTargetRecord(const VulkanDevice& device, Graphics::TranslationStore::ProcessKind process);

}

#endif
