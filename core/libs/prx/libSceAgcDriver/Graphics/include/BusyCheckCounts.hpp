#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_BUSYCHECKCOUNTS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_BUSYCHECKCOUNTS_HPP

#include <cstdint>

namespace AgcDriver::Graphics {

// How the "is submitted GPU work still running" check was answered, and what the label flush after a
// commit did with it, since the start of the run. Printed per [present] window as [busy-check].
struct BusyCheckCounts {
    std::uint64_t watcherChecks = 0;
    std::uint64_t watcherRunning = 0;
    std::uint64_t timelineChecks = 0;
    std::uint64_t timelineRunning = 0;
    std::uint64_t flushIdle = 0;
    std::uint64_t flushHeld = 0;
    std::uint64_t flushBusyDeadline = 0;
};

enum class LabelFlushCheck { SubmittedIdle, HeldBusy, SubmittedAtBusyDeadline };

BusyCheckCounts ReadBusyCheckCounts();
void NoteLabelFlushCheck(LabelFlushCheck outcome);

}

#endif
