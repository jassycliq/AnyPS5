#ifndef CORE_SHADER_REFERENCE_INCLUDE_SHADERREFERENCE_GUESTMEMORY_HPP
#define CORE_SHADER_REFERENCE_INCLUDE_SHADERREFERENCE_GUESTMEMORY_HPP

#include <cstddef>
#include <cstdint>

namespace ShaderReference {

inline constexpr std::uint64_t GuestPageBytes = 4096;

class GuestMemory {
public:
    virtual ~GuestMemory() = default;
    [[nodiscard]] virtual const std::byte* ReadablePage(std::uint64_t address) = 0;
    [[nodiscard]] virtual std::byte* WritablePage(std::uint64_t address) = 0;
};

}

#endif
