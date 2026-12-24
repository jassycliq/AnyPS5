#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DEFERREDLABELS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DEFERREDLABELS_HPP

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace AgcDriver::GuestMemory {
enum class GpuLockSite : std::uint8_t;
}

namespace AgcDriver::DriverDetail {

inline constexpr std::chrono::microseconds ReapInterval{250};

struct DeferredLabel {
    static constexpr std::size_t Capacity = 32;
    std::uint64_t address;
    std::size_t size;
    bool completion;
    std::array<std::byte, Capacity> bytes;
};

struct DeferredLabels {
    std::vector<DeferredLabel> labels;

    std::chrono::steady_clock::time_point since;
};

DeferredLabels& deferredLabels();

// Unless APS5_NO_LABEL_READBACK_PREWAIT is set: called first thing in an outermost GPU mutex hold that is about to
// record labels (this thread's queued ones, or one of its own when `writing`), before the device is
// read. Finishes, with the mutex released, the address-based batches whose leases the labels'
// readback-before-label store would otherwise wait for under the hold, then counts the rest of the
// hold under `site` again.
void PrewaitLabelReadback(GuestMemory::GpuLockSite site, bool writing);

bool DeferLabels();

bool QueuedLabelTable();

bool LabelBatchSubmit();

std::size_t& queuedLabelsNoted();

bool NeedsRecordedLabels(std::uint32_t header);

bool PacketLocksItself(std::uint32_t header);

}

#endif
