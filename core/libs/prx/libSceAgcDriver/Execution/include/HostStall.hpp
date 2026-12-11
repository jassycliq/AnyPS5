#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_HOSTSTALL_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_HOSTSTALL_HPP

#include "prx/libkernel/Time/include/Time.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include <cstdint>

namespace AgcDriver::HostStall {

inline thread_local bool guestBlocking = false;

inline void MarkGuestBlockingThread() {
    guestBlocking = true;
}

// Reports a host stall to the guest sleep hold (libkernel). APS5_NO_SLEEP_HOLD set at startup turns the hold off
// for the run; as a runtime switch it stops new stalls being reported while set, so held sleeps end once the
// stalls already open close and the stall chain lapses (250 ms), and APS5_AB can compare the hold inside one run.
class Scope {
public:
    explicit Scope(bool enabled = true) : stall(enabled && guestBlocking && !Graphics::RuntimeSwitches::Set(Graphics::RuntimeSwitch::NoSleepHold) ? KernelBeginHostStall_nid_no_patch() : 0) {}
    ~Scope() {
        if (stall != 0) KernelEndHostStall_nid_no_patch(stall);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    const std::uint64_t stall;
};

}

#endif
