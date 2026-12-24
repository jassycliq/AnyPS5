#ifndef CORE_SHADER_REFERENCE_INCLUDE_SHADERREFERENCE_COMPUTEINTERPRETER_HPP
#define CORE_SHADER_REFERENCE_INCLUDE_SHADERREFERENCE_COMPUTEINTERPRETER_HPP

#include "GuestMemory.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ShaderReference {

struct FloatState {
    std::uint8_t modeBits = 0xc0;
    bool dx10Clamp = true;
    bool ieee = false;
    bool halfOverflowSaturates = false;
};

struct ComputeDispatch {
    std::uint64_t programAddress = 0;
    std::uint32_t waveSize = 32;
    FloatState floatState;
    std::array<std::uint32_t, 3> groupThreads{1, 1, 1};
    std::array<std::uint32_t, 3> partialThreads{};
    std::array<std::uint32_t, 3> firstGroup{};
    std::array<std::uint32_t, 3> groupCount{1, 1, 1};
    std::vector<std::uint32_t> userData;
    std::array<bool, 3> groupIdEnable{};
    bool groupSizeEnable = false;
    std::uint32_t threadIdComponents = 1;
    std::uint32_t localShareBytes = 0;
    std::uint32_t scratchBytesPerThread = 0;
    std::uint32_t firstSharedVectorRegister = 256;
    std::uint32_t sharedVectorRegisters = 0;
    std::uint64_t borderColorTable = 0;
};

struct ExecutionLimits {
    std::uint64_t instructionsPerGroup = 1ull << 32;
};

enum class StopReason : std::uint8_t { Completed, UnsupportedInstruction, UndecodableInstruction, UnreadableProgram, InstructionLimit };

struct AccessFault {
    std::uint64_t address = 0;
    std::uint64_t instructionAddress = 0;
    bool write = false;
};

enum class UnmeasuredRule : std::uint8_t {
    MisalignedLocalAccess,
    MisalignedLocalAtomic,
    MisalignedGuestAccess,
    MisalignedFlatLocalAccess,
    MisalignedBufferAccess,
    MisalignedBufferElement,
    PartialBufferElementRange,
    FlatInstructionOffset,
    BlockAlphaInterpolation,
    ThreeChannelStoreOrder,
    SampleIndexPastCount,
    FilteredLastBits,
    QuadLevel,
    AnisotropicFootprint,
    CubeCornerBlend,
    GatherLevel,
    CompareReferenceTie,
    CompressionKeys,
    RayTriangleLastBits,
    Count,
};

struct UnmeasuredUse {
    std::uint64_t count = 0;
    std::uint64_t firstInstructionAddress = 0;
};

[[nodiscard]] std::string_view NameOf(UnmeasuredRule rule);

struct ExecutionReport {
    static constexpr std::size_t MaxFaults = 64;

    StopReason stop = StopReason::Completed;
    std::string stopDetail;
    std::uint64_t stopAddress = 0;
    std::uint64_t instructions = 0;
    std::uint64_t approximateResults = 0;
    std::uint64_t faultCount = 0;
    std::vector<AccessFault> faults;
    std::array<UnmeasuredUse, static_cast<std::size_t>(UnmeasuredRule::Count)> unmeasured{};
};

struct RayTest {
    std::uint64_t instructionAddress = 0;
    std::uint32_t thread = 0;
    std::array<std::uint32_t, 4> descriptor{};
    std::uint64_t node = 0;
    std::uint64_t address = 0;
    float extent = 0.0f;
    std::array<float, 3> origin{};
    std::array<float, 3> direction{};
    std::array<float, 3> inverse{};
    std::array<std::uint32_t, 4> result{};
};

class RayObserver {
public:
    virtual ~RayObserver() = default;
    virtual void Tested(const RayTest& test) = 0;
};

[[nodiscard]] ExecutionReport RunCompute(const ComputeDispatch& dispatch, GuestMemory& memory, const ExecutionLimits& limits = {}, RayObserver* rays = nullptr);

}

#endif
