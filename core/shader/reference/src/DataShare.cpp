#include "Atomics.hpp"
#include "Execution.hpp"
#include <algorithm>
#include <bit>
#include <optional>

namespace ShaderReference {

namespace {

constexpr std::uint32_t HalfWaveLanes = 32;

std::uint32_t reverseFiveBits(std::uint32_t value) {
    std::uint32_t result = 0;
    for (std::uint32_t bit = 0; bit < 5u; ++bit) result |= ((value >> bit) & 1u) << (4u - bit);
    return result;
}

std::uint32_t swizzleSource(std::uint32_t lane, std::uint32_t control) {
    const auto half = lane & HalfWaveLanes;
    const auto place = lane & (HalfWaveLanes - 1u);
    if (control >= 0xe000u) {
        const auto mask = control & 0x1fu;
        return half | (reverseFiveBits(place) >> static_cast<std::uint32_t>(std::popcount(mask))) | (place & mask);
    }
    if (control >= 0xc000u) {
        const auto mask = control & 0x1fu;
        const auto amount = (control >> 5u) & 0x1fu;
        const auto moved = (control & 0x400u) != 0 ? place - amount : place + amount;
        return half | (place & mask) | (moved & ~mask & 0x1fu);
    }
    if ((control & 0x8000u) != 0) return (lane & ~3u) + ((control >> ((lane & 3u) * 2u)) & 3u);
    return half | (((place & (control & 0x1fu)) | ((control >> 5u) & 0x1fu)) ^ ((control >> 10u) & 0x1fu));
}

std::optional<AtomicFunction> atomicFunction(std::uint32_t index) {
    switch (index) {
    case 0: return AtomicFunction::Add;
    case 1: return AtomicFunction::Subtract;
    case 2: return AtomicFunction::ReverseSubtract;
    case 3: return AtomicFunction::Increment;
    case 4: return AtomicFunction::Decrement;
    case 5: return AtomicFunction::SignedMinimum;
    case 6: return AtomicFunction::SignedMaximum;
    case 7: return AtomicFunction::UnsignedMinimum;
    case 8: return AtomicFunction::UnsignedMaximum;
    case 9: return AtomicFunction::And;
    case 10: return AtomicFunction::Or;
    case 11: return AtomicFunction::Xor;
    case 12: return AtomicFunction::MaskedOr;
    case 13: return AtomicFunction::Swap;
    case 16: return AtomicFunction::CompareSwap;
    case 17: return AtomicFunction::FloatCompareSwap;
    case 18: return AtomicFunction::FloatMinimum;
    case 19: return AtomicFunction::FloatMaximum;
    case 21: return AtomicFunction::FloatAdd;
    default: return std::nullopt;
    }
}

class DataShareUnit {
public:
    DataShareUnit(Context& context, const Instruction& instruction)
        : context(context), wave(context.wave), instruction(instruction), exec(context.wave.Exec()), offset(instruction.Bits(0, 0, 16)), offset0(instruction.Bits(0, 0, 8)), offset1(instruction.Bits(0, 8, 8)), address(instruction.Bits(1, 0, 8)), data0(instruction.Bits(1, 8, 8)), data1(instruction.Bits(1, 16, 8)), destination(instruction.Bits(1, 24, 8)) {}

    bool Execute() {
        const auto opcode = instruction.opcode;
        if (opcode == 20u) return true;
        if (opcode == 53u) return swizzle();
        if (opcode == 178u) return permuteForward();
        if (opcode == 179u) return permuteBackward();
        if (instruction.Bits(0, 17, 1) != 0) return false;
        switch (opcode) {
        case 14: return write2(4, 1);
        case 15: return write2(4, 64);
        case 78: return write2(8, 1);
        case 79: return write2(8, 64);
        case 13: return write(4, false);
        case 30: return write(1, false);
        case 31: return write(2, false);
        case 77: return write(8, false);
        case 160: return write(1, true);
        case 161: return write(2, true);
        case 222: return write(12, false);
        case 223: return write(16, false);
        case 46: return exchange2<std::uint32_t>(1);
        case 47: return exchange2<std::uint32_t>(64);
        case 110: return exchange2<std::uint64_t>(1);
        case 111: return exchange2<std::uint64_t>(64);
        case 52: return atomic<std::uint32_t>(AtomicFunction::Wrap, true);
        case 85: return atomic<std::uint32_t>(AtomicFunction::FloatAdd, true);
        case 126: return conditionalExchange();
        case 54: return read(4);
        case 118: return read(8);
        case 254: return read(12);
        case 255: return read(16);
        case 55: return read2(4, 1);
        case 56: return read2(4, 64);
        case 119: return read2(8, 1);
        case 120: return read2(8, 64);
        case 57: return readNarrow(1, true, Part::Whole);
        case 58: return readNarrow(1, false, Part::Whole);
        case 59: return readNarrow(2, true, Part::Whole);
        case 60: return readNarrow(2, false, Part::Whole);
        case 162: return readNarrow(1, false, Part::Low);
        case 163: return readNarrow(1, false, Part::High);
        case 164: return readNarrow(1, true, Part::Low);
        case 165: return readNarrow(1, true, Part::High);
        case 166: return readNarrow(2, false, Part::Low);
        case 167: return readNarrow(2, false, Part::High);
        case 61: return countLanes(true);
        case 62: return countLanes(false);
        case 176: return writeByLane();
        case 177: return readByLane();
        default: break;
        }
        const auto function = atomicFunction(opcode & 0x1fu);
        if (!function) return false;
        const auto group = opcode >> 5u;
        if (group == 0 || group == 1u) return atomic<std::uint32_t>(*function, group == 1u);
        if (group == 2u || group == 3u) return atomic<std::uint64_t>(*function, group == 3u);
        if (group == 4u) return atomicFromShare<std::uint32_t>(*function);
        if (group == 6u) return atomicFromShare<std::uint64_t>(*function);
        return false;
    }

private:
    enum class Part : std::uint8_t { Whole, Low, High };

    template <typename Function> bool forLanes(Function function) {
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (((exec >> lane) & 1u) != 0) function(lane);
        }
        return true;
    }

    [[nodiscard]] bool inside(std::uint32_t where, std::uint32_t bytes) const { return static_cast<std::uint64_t>(where) + bytes <= context.share.size(); }

    [[nodiscard]] std::uint32_t aligned(std::uint32_t where, std::uint32_t bytes) const {
        const auto size = std::min(bytes, 4u);
        if (where % size == 0) return where;
        context.memory.Assume(UnmeasuredRule::MisalignedLocalAccess);
        return size == 4u ? where & ~3u : where;
    }

    bool placeAtomic(std::uint32_t& where, std::uint32_t bytes) const {
        if (where % bytes == 0) return true;
        context.memory.Assume(UnmeasuredRule::MisalignedLocalAtomic);
        if (bytes == 4u) {
            where &= ~3u;
            return true;
        }
        context.memory.Fault(SharedAperture + where, true);
        return false;
    }

    bool fetch(std::uint32_t where, void* data, std::uint32_t bytes) const {
        where = aligned(where, bytes);
        const bool valid = inside(where, bytes);
        if (valid) std::memcpy(data, context.share.data() + where, bytes);
        else std::memset(data, 0, bytes);
        return valid;
    }

    void put(std::uint32_t where, const void* data, std::uint32_t bytes) const {
        where = aligned(where, bytes);
        if (inside(where, bytes)) std::memcpy(context.share.data() + where, data, bytes);
    }

    template <typename Word> [[nodiscard]] Word data(std::uint32_t reg, std::uint32_t lane) const {
        if constexpr (sizeof(Word) == 8) return wave.Vector(reg, lane) | (static_cast<std::uint64_t>(wave.Vector(reg + 1u, lane)) << 32u);
        else return wave.Vector(reg, lane);
    }

    template <typename Word> void result(std::uint32_t reg, std::uint32_t lane, Word value) const {
        wave.Vector(reg, lane) = static_cast<std::uint32_t>(value);
        if constexpr (sizeof(Word) == 8) wave.Vector(reg + 1u, lane) = static_cast<std::uint32_t>(value >> 32u);
    }

    template <typename Word> [[nodiscard]] FloatControls controls() const {
        if constexpr (sizeof(Word) == 8) return wave.DoubleControls();
        else return wave.SingleControls();
    }

    bool write(std::uint32_t bytes, bool high) {
        return forLanes([&](std::uint32_t lane) {
            std::array<std::uint32_t, 4> values{};
            for (std::uint32_t index = 0; index * 4u < bytes; ++index) values[index] = wave.Vector(data0 + index, lane);
            if (high) values[0] >>= 16u;
            put(wave.Vector(address, lane) + offset, values.data(), bytes);
        });
    }

    bool write2(std::uint32_t bytes, std::uint32_t scale) {
        const auto store = [&](std::uint32_t reg, std::uint32_t distance) {
            forLanes([&](std::uint32_t lane) {
                const std::array<std::uint32_t, 2> values{wave.Vector(reg, lane), wave.Vector(reg + 1u, lane)};
                put(wave.Vector(address, lane) + distance * bytes * scale, values.data(), bytes);
            });
        };
        store(data0, offset0);
        store(data1, offset1);
        return true;
    }

    bool read(std::uint32_t bytes) {
        return forLanes([&](std::uint32_t lane) {
            std::array<std::uint32_t, 4> values{};
            fetch(wave.Vector(address, lane) + offset, values.data(), bytes);
            for (std::uint32_t index = 0; index * 4u < bytes; ++index) wave.Vector(destination + index, lane) = values[index];
        });
    }

    bool read2(std::uint32_t bytes, std::uint32_t scale) {
        return forLanes([&](std::uint32_t lane) {
            std::array<std::uint32_t, 4> values{};
            const auto base = wave.Vector(address, lane);
            fetch(base + offset0 * bytes * scale, values.data(), bytes);
            fetch(base + offset1 * bytes * scale, values.data() + bytes / 4u, bytes);
            for (std::uint32_t index = 0; index * 2u < bytes; ++index) wave.Vector(destination + index, lane) = values[index];
        });
    }

    bool readNarrow(std::uint32_t bytes, bool isSigned, Part part) {
        return forLanes([&](std::uint32_t lane) {
            std::uint32_t value = 0;
            fetch(wave.Vector(address, lane) + offset, &value, bytes);
            const auto unused = 32u - bytes * 8u;
            if (isSigned) value = static_cast<std::uint32_t>(static_cast<std::int32_t>(value << unused) >> unused);
            auto& target = wave.Vector(destination, lane);
            if (part == Part::Whole) target = value;
            else if (part == Part::Low) target = (target & 0xffff0000u) | (value & 0xffffu);
            else target = (target & 0xffffu) | (value << 16u);
        });
    }

    template <typename Word> Word update(AtomicFunction function, std::uint32_t where, Word value, Word second) {
        AtomicOperands<Word> operands{0, value, second};
        if (!placeAtomic(where, sizeof(Word)) || !fetch(where, &operands.old, sizeof(Word))) return 0;
        const auto stored = ApplyAtomic<Word>(function, operands, controls<Word>());
        put(where, &stored, sizeof(Word));
        return operands.old;
    }

    template <typename Word> bool atomic(AtomicFunction function, bool returns) {
        const bool compares = function == AtomicFunction::CompareSwap || function == AtomicFunction::FloatCompareSwap;
        return forLanes([&](std::uint32_t lane) {
            const auto first = data<Word>(data0, lane);
            const auto second = data<Word>(data1, lane);
            const auto old = update<Word>(function, wave.Vector(address, lane) + offset, compares ? second : first, compares ? first : second);
            if (returns) result<Word>(destination, lane, old);
        });
    }

    template <typename Word> bool atomicFromShare(AtomicFunction function) {
        const auto distance = static_cast<std::uint32_t>((static_cast<std::int32_t>(offset << 17u) >> 17) * 4);
        const bool addressed = (offset & 0x8000u) != 0;
        return forLanes([&](std::uint32_t lane) {
            const auto place = wave.Vector(address, lane);
            const auto where = addressed ? place & 0xffffu : place;
            if (where % sizeof(Word) != 0 || (addressed && (place & 0x30000u) != 0)) return;
            const auto step = !addressed ? distance : (place >> 16u) == 0 ? 0u : ((place >> 20u) << 5u) | 8u;
            Word value{};
            fetch(where + step, &value, sizeof(Word));
            static_cast<void>(update<Word>(function, where, value, Word{}));
        });
    }

    template <typename Word> bool exchange2(std::uint32_t scale) {
        std::array<std::array<Word, MaxLanes>, 2> old{};
        const auto exchange = [&](std::uint32_t index, std::uint32_t reg, std::uint32_t distance) {
            forLanes([&](std::uint32_t lane) { old[index][lane] = update<Word>(AtomicFunction::Swap, wave.Vector(address, lane) + distance * scale * static_cast<std::uint32_t>(sizeof(Word)), data<Word>(reg, lane), Word{}); });
        };
        exchange(0, data0, offset0);
        exchange(1, data1, offset1);
        return forLanes([&](std::uint32_t lane) {
            result<Word>(destination, lane, old[0][lane]);
            result<Word>(destination + static_cast<std::uint32_t>(sizeof(Word) / 4u), lane, old[1][lane]);
        });
    }

    bool conditionalExchange() {
        return forLanes([&](std::uint32_t lane) {
            auto where = wave.Vector(address, lane) + offset;
            std::array<std::uint32_t, 2> old{};
            const std::array<std::uint32_t, 2> values{wave.Vector(data0, lane), wave.Vector(data0 + 1u, lane)};
            if (placeAtomic(where, 8) && fetch(where, old.data(), 8)) {
                for (std::uint32_t index = 0; index < 2u; ++index) {
                    const auto stored = values[index] & 0x7fffffffu;
                    if (values[index] != stored) put(where + index * 4u, &stored, 4);
                }
            }
            wave.Vector(destination, lane) = old[0];
            wave.Vector(destination + 1u, lane) = old[1];
        });
    }

    bool countLanes(bool consume) {
        const auto where = (wave.scalars[ScalarCode::M0] >> 16u) + offset;
        const auto old = update<std::uint32_t>(consume ? AtomicFunction::Subtract : AtomicFunction::Add, where, static_cast<std::uint32_t>(std::popcount(exec)), 0);
        return forLanes([&](std::uint32_t lane) { wave.Vector(destination, lane) = old; });
    }

    bool writeByLane() {
        const auto base = (wave.scalars[ScalarCode::M0] & 0xffffu) + offset;
        return forLanes([&](std::uint32_t lane) {
            const auto value = wave.Vector(data0, lane);
            put(base + lane * 4u, &value, 4);
        });
    }

    bool readByLane() {
        const auto base = (wave.scalars[ScalarCode::M0] & 0xffffu) + offset;
        return forLanes([&](std::uint32_t lane) {
            std::uint32_t value = 0;
            fetch(base + lane * 4u, &value, 4);
            wave.Vector(destination, lane) = value;
        });
    }

    bool finish(const std::array<std::uint32_t, MaxLanes>& values) {
        return forLanes([&](std::uint32_t lane) { wave.Vector(destination, lane) = values[lane]; });
    }

    bool swizzle() {
        std::array<std::uint32_t, MaxLanes> values{};
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            const auto source = swizzleSource(lane, offset);
            if (((exec >> source) & 1u) != 0) values[lane] = wave.Vector(address, source);
        }
        return finish(values);
    }

    [[nodiscard]] std::uint32_t namedLane(std::uint32_t lane) const {
        return (lane & HalfWaveLanes) | (((wave.Vector(address, lane) + offset) / 4u) & (HalfWaveLanes - 1u));
    }

    bool permuteForward() {
        std::array<std::uint32_t, MaxLanes> values{};
        forLanes([&](std::uint32_t lane) { values[namedLane(lane)] = wave.Vector(data0, lane); });
        return finish(values);
    }

    bool permuteBackward() {
        std::array<std::uint32_t, MaxLanes> values{};
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            const auto source = namedLane(lane);
            if (((exec >> source) & 1u) != 0) values[lane] = wave.Vector(data0, source);
        }
        return finish(values);
    }

    Context& context;
    Wave& wave;
    const Instruction& instruction;
    std::uint64_t exec;
    std::uint32_t offset;
    std::uint32_t offset0;
    std::uint32_t offset1;
    std::uint32_t address;
    std::uint32_t data0;
    std::uint32_t data1;
    std::uint32_t destination;
};

}

bool ExecuteDataShare(Context& context, const Operation& operation) {
    return DataShareUnit(context, operation.instruction).Execute();
}

}
