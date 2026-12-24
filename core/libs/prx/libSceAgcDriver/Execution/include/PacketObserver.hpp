#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_PACKETOBSERVER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_PACKETOBSERVER_HPP

#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/QueueState.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Shaders.hpp"
#include <cstddef>
#include <cstdint>
#include <span>

namespace AgcDriver {

struct ObservedPacket {
    std::uint32_t queue;
    std::uint64_t serial;
    std::size_t offset;
    std::span<const std::uint32_t> words;
    const QueueState& state;
    bool flips;
};

struct ObservedWork {
    std::span<const Graphics::CompiledShader> stages;
    std::span<const Graphics::GuestMemorySnapshot> walked;
    const Pm4::DrawParameters* draw = nullptr;
};

enum class WorkOutcome : std::uint8_t { Ran, Empty, Skipped };

class IPacketObserver {
public:
    virtual ~IPacketObserver() = default;
    virtual void BeforePacket(const ObservedPacket& packet) = 0;
    virtual void WorkInputs(std::uint32_t queue, const ObservedWork& work) = 0;
    virtual void AfterWork(std::uint32_t queue, WorkOutcome outcome) = 0;
    virtual void EndSubmission(std::uint32_t queue, std::uint64_t serial) = 0;
};

}

#endif
