#ifndef CORE_SHADER_REFERENCE_SRC_EXECUTION_HPP
#define CORE_SHADER_REFERENCE_SRC_EXECUTION_HPP

#include "FloatArithmetic.hpp"
#include "ShaderReference/ComputeInterpreter.hpp"
#include "ShaderReference/Instruction.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ShaderReference {

inline constexpr std::uint32_t MaxLanes = 64;
inline constexpr std::uint32_t VectorRegisters = 256;

namespace ScalarCode {

inline constexpr std::uint32_t GeneralRegisters = 106;
inline constexpr std::uint32_t VccLow = 106;
inline constexpr std::uint32_t M0 = 124;
inline constexpr std::uint32_t Null = 125;
inline constexpr std::uint32_t ExecLow = 126;
inline constexpr std::uint32_t ExecHigh = 127;
inline constexpr std::uint32_t Zero = 128;
inline constexpr std::uint32_t LastPositive = 192;
inline constexpr std::uint32_t LastNegative = 208;
inline constexpr std::uint32_t SharedBase = 235;
inline constexpr std::uint32_t SharedLimit = 236;
inline constexpr std::uint32_t PrivateBase = 237;
inline constexpr std::uint32_t PrivateLimit = 238;
inline constexpr std::uint32_t PopsWave = 239;
inline constexpr std::uint32_t FirstFloat = 240;
inline constexpr std::uint32_t LastFloat = 248;
inline constexpr std::uint32_t VccZero = 251;
inline constexpr std::uint32_t ExecZero = 252;
inline constexpr std::uint32_t Scc = 253;
inline constexpr std::uint32_t LocalDirect = 254;
inline constexpr std::uint32_t Literal = 255;
inline constexpr std::uint32_t FirstVector = 256;

}

inline constexpr std::uint64_t SharedAperture = 0x8000000000000000ull;
inline constexpr std::uint64_t PrivateAperture = 0x7000000000000000ull;
inline constexpr std::uint64_t ApertureBytes = 0x100000000ull;

namespace ModeBit {

inline constexpr std::uint32_t Dx10Clamp = 1u << 8u;
inline constexpr std::uint32_t Ieee = 1u << 9u;
inline constexpr std::uint32_t HalfOverflow = 1u << 23u;

}

struct Wave {
    std::uint32_t lanes = 32;
    std::uint32_t index = 0;
    std::uint64_t pc = 0;
    std::uint32_t mode = 0;
    bool scc = false;
    bool ended = false;
    bool atBarrier = false;
    std::uint64_t flatScratch = 0;
    std::array<std::uint32_t, 128> scalars{};
    std::vector<std::uint32_t> vectors;
    std::vector<std::byte> scratch;
    std::uint32_t firstShared = VectorRegisters;
    std::uint32_t lastShared = VectorRegisters;

    [[nodiscard]] std::uint64_t LaneMask() const { return lanes == 64 ? ~0ull : 0xffffffffull; }
    [[nodiscard]] std::uint64_t Pair(std::uint32_t index) const { return scalars[index] | (static_cast<std::uint64_t>(scalars[index + 1]) << 32u); }
    [[nodiscard]] std::uint64_t Mask(std::uint32_t index) const { return lanes == 64 ? Pair(index) : scalars[index]; }
    [[nodiscard]] std::uint64_t Exec() const { return Mask(ScalarCode::ExecLow); }
    [[nodiscard]] std::uint32_t& Vector(std::uint32_t reg, std::uint32_t lane) {
        const auto shared = lane >= 32u && reg >= firstShared && reg < lastShared;
        return vectors[static_cast<std::size_t>(reg) * MaxLanes + (shared ? lane - 32u : lane)];
    }

    void SetScalar(std::uint32_t code, std::uint32_t value) {
        if (code != ScalarCode::Null) scalars[code] = value;
    }
    void SetPair(std::uint32_t code, std::uint64_t value) {
        if (code == ScalarCode::Null) return;
        scalars[code] = static_cast<std::uint32_t>(value);
        scalars[code + 1] = static_cast<std::uint32_t>(value >> 32u);
    }
    void SetMask(std::uint32_t code, std::uint64_t value) {
        if (lanes == 64) SetPair(code, value);
        else SetScalar(code, static_cast<std::uint32_t>(value));
    }

    [[nodiscard]] FloatControls SingleControls() const {
        return {static_cast<Rounding>(mode & 3u), (mode & 0x10u) != 0, (mode & 0x20u) != 0, (mode & ModeBit::Ieee) != 0, false};
    }
    [[nodiscard]] FloatControls DoubleControls() const {
        return {static_cast<Rounding>((mode >> 2u) & 3u), (mode & 0x40u) != 0, (mode & 0x80u) != 0, (mode & ModeBit::Ieee) != 0, false};
    }
    [[nodiscard]] FloatControls HalfControls() const {
        auto controls = DoubleControls();
        controls.saturateOverflow = (mode & ModeBit::HalfOverflow) != 0;
        return controls;
    }
    template <typename F> [[nodiscard]] FloatControls Controls() const {
        if constexpr (F::Width == 16) return HalfControls();
        else if constexpr (F::Width == 32) return SingleControls();
        else return DoubleControls();
    }
};

class MemoryPort {
public:
    MemoryPort(GuestMemory& memory, ExecutionReport& report) : memory(memory), report(report) {}

    void At(std::uint64_t instruction) { instructionAddress = instruction; }

    bool Read(std::uint64_t address, void* data, std::uint32_t bytes) {
        const auto offset = static_cast<std::uint32_t>(address % GuestPageBytes);
        if (offset + bytes > GuestPageBytes) {
            const auto first = static_cast<std::uint32_t>(GuestPageBytes) - offset;
            const bool low = Read(address, data, first);
            return Read(address + first, static_cast<std::byte*>(data) + first, bytes - first) && low;
        }
        const auto* page = readable(address - offset);
        if (page == nullptr) {
            std::memset(data, 0, bytes);
            Fault(address, false);
            return false;
        }
        std::memcpy(data, page + offset, bytes);
        return true;
    }

    bool Write(std::uint64_t address, const void* data, std::uint32_t bytes) {
        const auto offset = static_cast<std::uint32_t>(address % GuestPageBytes);
        if (offset + bytes > GuestPageBytes) {
            const auto first = static_cast<std::uint32_t>(GuestPageBytes) - offset;
            const bool low = Write(address, data, first);
            return Write(address + first, static_cast<const std::byte*>(data) + first, bytes - first) && low;
        }
        auto* page = writable(address - offset);
        if (page == nullptr) {
            Fault(address, true);
            return false;
        }
        std::memcpy(page + offset, data, bytes);
        return true;
    }

    template <typename T> T Load(std::uint64_t address) {
        T value{};
        Read(address, &value, sizeof(T));
        return value;
    }

    template <typename T> void Store(std::uint64_t address, T value) { Write(address, &value, sizeof(T)); }

    void Assume(UnmeasuredRule rule) {
        auto& use = report.unmeasured[static_cast<std::size_t>(rule)];
        if (use.count++ == 0) use.firstInstructionAddress = instructionAddress;
    }

    void Fault(std::uint64_t address, bool write) {
        ++report.faultCount;
        if (report.faults.size() < ExecutionReport::MaxFaults) report.faults.push_back({address, instructionAddress, write});
    }

private:
    struct Entry {
        std::uint64_t page = ~0ull;
        std::byte* data = nullptr;
    };

    static constexpr std::size_t Entries = 256;

    const std::byte* readable(std::uint64_t page) {
        auto& entry = reads[(page / GuestPageBytes) % Entries];
        if (entry.page != page) entry = {page, const_cast<std::byte*>(memory.ReadablePage(page))};
        return entry.data;
    }

    std::byte* writable(std::uint64_t page) {
        auto& entry = writes[(page / GuestPageBytes) % Entries];
        if (entry.page != page) {
            entry = {page, memory.WritablePage(page)};
            reads[(page / GuestPageBytes) % Entries] = {};
        }
        return entry.data;
    }

    GuestMemory& memory;
    ExecutionReport& report;
    std::uint64_t instructionAddress = 0;
    std::array<Entry, Entries> reads{};
    std::array<Entry, Entries> writes{};
};

struct Operand {
    std::uint16_t code = ScalarCode::Zero;
    std::uint8_t select = 6;
    bool signExtend = false;
    bool absolute = false;
    bool negate = false;
    bool half = false;
};

enum class LaneSource : std::uint8_t { Own, Dpp16, Dpp8 };

struct VectorOperation {
    std::uint16_t function = 0;
    std::uint8_t destination = 0;
    std::uint8_t scalarDestination = ScalarCode::VccLow;
    std::uint8_t destinationSelect = 6;
    std::uint8_t destinationUnused = 2;
    bool sdwa = false;
    bool destinationHalf = false;
    bool clamp = false;
    std::uint8_t outputModifier = 0;
    std::uint8_t halfHigh = 0;
    std::uint8_t negateHigh = 0;
    LaneSource laneSource = LaneSource::Own;
    std::uint8_t movedSource = 0;
    bool fetchInactive = false;
    std::array<Operand, 3> sources{};
};

struct Operation {
    Instruction instruction;
    std::uint64_t address = 0;
    std::uint64_t next = 0;
    VectorOperation vector;
    const Operation* following = nullptr;
};

class ImageViews;

struct Context {
    Wave& wave;
    MemoryPort& memory;
    std::vector<std::byte>& share;
    ImageViews& images;
    const ComputeDispatch& dispatch;
    ExecutionReport& report;
    RayObserver* rays;
};

[[nodiscard]] std::uint32_t ReadScalar32(const Context& context, std::uint32_t code, std::uint32_t literal);
[[nodiscard]] std::uint64_t ReadScalar64(const Context& context, std::uint32_t code, std::uint32_t literal);
[[nodiscard]] VectorOperation DecodeVector(const Instruction& instruction);

[[nodiscard]] bool ExecuteScalar(Context& context, const Operation& operation);
[[nodiscard]] bool ExecuteVector(Context& context, const Operation& operation);
[[nodiscard]] bool ExecuteDataShare(Context& context, const Operation& operation);
[[nodiscard]] bool ExecuteScalarMemory(Context& context, const Operation& operation);
[[nodiscard]] bool ExecuteBuffer(Context& context, const Operation& operation);
[[nodiscard]] bool ExecuteFlat(Context& context, const Operation& operation);
[[nodiscard]] bool ExecuteImage(Context& context, const Operation& operation);

}

#endif
