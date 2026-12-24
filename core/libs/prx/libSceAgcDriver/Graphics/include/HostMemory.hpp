#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_HOSTMEMORY_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_HOSTMEMORY_HPP

#include <cstdint>

namespace AgcDriver::Graphics {

struct HostMemory {
    std::uint64_t available = 0;
    std::uint64_t installed = 0;
    std::uint64_t commitAvailable = 0;
};

HostMemory HostMemoryNow();

}

#endif
