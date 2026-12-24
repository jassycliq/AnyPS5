#include "prx/libkernel/Pthread/include/Pthread.hpp"

WaitNotes::Note* CurrentGuestWaitNote() noexcept {
    return nullptr;
}

std::size_t SnapshotGuestWaitNotes(std::span<WaitNotes::ThreadView>, bool& complete) noexcept {
    complete = true;
    return 0;
}

void PrepareGuestWaitNotes() noexcept {
}
