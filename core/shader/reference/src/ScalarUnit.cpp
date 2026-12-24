#include "Execution.hpp"
#include <bit>
#include <limits>
#include <type_traits>

namespace ShaderReference {

namespace {

constexpr std::array<std::uint32_t, 9> SingleConstants{0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u, 0x40800000u, 0xc0800000u, 0x3e22f983u};
constexpr std::array<std::uint64_t, 9> DoubleConstants{0x3fe0000000000000ull, 0xbfe0000000000000ull, 0x3ff0000000000000ull, 0xbff0000000000000ull, 0x4000000000000000ull, 0xc000000000000000ull, 0x4010000000000000ull, 0xc010000000000000ull, 0x3fc45f306dc9c882ull};

constexpr std::uint32_t HardwareMode = 1;
constexpr std::uint32_t HardwareFlatScratchLow = 20;
constexpr std::uint32_t HardwareFlatScratchHigh = 21;

std::int32_t inlineInteger(std::uint32_t code) {
    return code <= ScalarCode::LastPositive ? static_cast<std::int32_t>(code - ScalarCode::Zero) : static_cast<std::int32_t>(ScalarCode::LastPositive) - static_cast<std::int32_t>(code);
}

std::uint64_t apertureValue(std::uint32_t code) {
    switch (code) {
    case ScalarCode::SharedBase: return SharedAperture;
    case ScalarCode::SharedLimit: return SharedAperture + ApertureBytes - 1;
    case ScalarCode::PrivateBase: return PrivateAperture;
    default: return PrivateAperture + ApertureBytes - 1;
    }
}

std::uint32_t specialValue(const Wave& wave, std::uint32_t code) {
    if (code == ScalarCode::VccZero) return wave.Mask(ScalarCode::VccLow) == 0 ? 1u : 0u;
    if (code == ScalarCode::ExecZero) return wave.Exec() == 0 ? 1u : 0u;
    return code == ScalarCode::Scc && wave.scc ? 1u : 0u;
}

template <typename T> T bitField(T value, std::uint32_t offset, std::uint32_t width, bool isSigned) {
    constexpr auto bits = static_cast<std::uint32_t>(std::numeric_limits<T>::digits);
    offset &= bits - 1u;
    width &= 0x7fu;
    if (width == 0) return 0;
    using Signed = std::make_signed_t<T>;
    const T shifted = isSigned ? static_cast<T>(static_cast<Signed>(value) >> offset) : static_cast<T>(value >> offset);
    if (width >= bits) return shifted;
    const auto unused = bits - width;
    return isSigned ? static_cast<T>(static_cast<Signed>(static_cast<T>(shifted << unused)) >> unused) : static_cast<T>(static_cast<T>(shifted << unused) >> unused);
}

template <typename T> T reverseBits(T value) {
    T result = 0;
    for (int bit = 0; bit < std::numeric_limits<T>::digits; ++bit) result |= static_cast<T>((value >> bit) & 1u) << (std::numeric_limits<T>::digits - 1 - bit);
    return result;
}

template <typename T> T wholeQuads(T value) {
    T result = 0;
    for (int quad = 0; quad < std::numeric_limits<T>::digits; quad += 4) {
        if (((value >> quad) & 0xfu) != 0) result |= static_cast<T>(T{0xf} << quad);
    }
    return result;
}

template <typename T> T quadMask(T value) {
    T result = 0;
    for (int quad = 0; quad < std::numeric_limits<T>::digits; quad += 4) {
        if (((value >> quad) & 0xfu) != 0) result |= T{1} << (quad / 4);
    }
    return result;
}

template <typename T> std::uint32_t signRun(T value) {
    const T flipped = static_cast<std::make_signed_t<T>>(value) < 0 ? static_cast<T>(~value) : value;
    return flipped == 0 ? 0xffffffffu : static_cast<std::uint32_t>(std::countl_zero(flipped));
}

template <typename T> std::uint32_t firstSet(T value) {
    return value == 0 ? 0xffffffffu : static_cast<std::uint32_t>(std::countr_zero(value));
}

template <typename T> std::uint32_t leadingZeros(T value) {
    return value == 0 ? 0xffffffffu : static_cast<std::uint32_t>(std::countl_zero(value));
}

class ScalarUnit {
public:
    ScalarUnit(Context& context, const Operation& operation) : context(context), wave(context.wave), operation(operation), instruction(operation.instruction) {}

    bool One();
    bool Two();
    bool Compare();
    bool Constant();
    bool Program();

private:
    std::uint32_t source32(std::uint32_t code) const { return ReadScalar32(context, code, instruction.extra); }
    std::uint64_t source64(std::uint32_t code) const { return ReadScalar64(context, code, instruction.extra); }
    std::uint64_t signed64(std::uint32_t code) const { return code == ScalarCode::Literal ? static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(instruction.extra))) : source64(code); }
    std::uint32_t destination() const { return instruction.Bits(0, 16, 7); }
    std::int32_t immediate() const { return static_cast<std::int16_t>(instruction.raw[0] & 0xffffu); }
    std::uint64_t branchTarget() const { return operation.next + static_cast<std::uint64_t>(static_cast<std::int64_t>(immediate()) * 4); }

    bool write32(std::uint32_t value) {
        wave.SetScalar(destination(), value);
        return true;
    }
    bool write32(std::uint32_t value, bool scc) {
        wave.scc = scc;
        return write32(value);
    }
    bool write64(std::uint64_t value) {
        wave.SetPair(destination(), value);
        return true;
    }
    bool write64(std::uint64_t value, bool scc) {
        wave.scc = scc;
        return write64(value);
    }
    bool test32(std::uint32_t value) { return write32(value, value != 0); }
    bool test64(std::uint64_t value) { return write64(value, value != 0); }
    bool compare(bool result) {
        wave.scc = result;
        return true;
    }
    bool branch(bool taken) {
        if (taken) wave.pc = branchTarget();
        return true;
    }

    bool saveExec32(std::uint32_t exec) {
        write32(wave.scalars[ScalarCode::ExecLow]);
        wave.scalars[ScalarCode::ExecLow] = exec;
        wave.scc = exec != 0;
        return true;
    }
    bool saveExec64(std::uint64_t exec) {
        write64(wave.Pair(ScalarCode::ExecLow));
        wave.SetPair(ScalarCode::ExecLow, exec);
        wave.scc = exec != 0;
        return true;
    }
    bool writeExec32(std::uint32_t exec) {
        wave.scalars[ScalarCode::ExecLow] = exec;
        return test32(exec);
    }
    bool writeExec64(std::uint64_t exec) {
        wave.SetPair(ScalarCode::ExecLow, exec);
        return test64(exec);
    }

    std::uint32_t hardwareRegister(std::uint32_t id) const;
    bool setHardwareRegister(std::uint32_t value);
    bool subvectorLoopBegin();
    bool subvectorLoopEnd();

    Context& context;
    Wave& wave;
    const Operation& operation;
    const Instruction& instruction;
};

bool ScalarUnit::One() {
    const auto code = instruction.Bits(0, 0, 8);
    const auto exec = wave.Pair(ScalarCode::ExecLow);
    const auto exec32 = wave.scalars[ScalarCode::ExecLow];
    const auto m0 = wave.scalars[ScalarCode::M0];
    switch (instruction.opcode) {
    case 3: return write32(source32(code));
    case 4: return write64(source64(code));
    case 5: return !wave.scc || write32(source32(code));
    case 6: return !wave.scc || write64(source64(code));
    case 7: return test32(~source32(code));
    case 8: return test64(~source64(code));
    case 9: return test32(wholeQuads(source32(code)));
    case 10: return test64(wholeQuads(source64(code)));
    case 11: return write32(reverseBits(source32(code)));
    case 12: return write64(reverseBits(source64(code)));
    case 13: return test32(32u - static_cast<std::uint32_t>(std::popcount(source32(code))));
    case 14: return test32(64u - static_cast<std::uint32_t>(std::popcount(source64(code))));
    case 15: return test32(static_cast<std::uint32_t>(std::popcount(source32(code))));
    case 16: return test32(static_cast<std::uint32_t>(std::popcount(source64(code))));
    case 17: return write32(firstSet(~source32(code)));
    case 18: return write32(firstSet(~source64(code)));
    case 19: return write32(firstSet(source32(code)));
    case 20: return write32(firstSet(source64(code)));
    case 21: return write32(leadingZeros(source32(code)));
    case 22: return write32(leadingZeros(source64(code)));
    case 23: return write32(signRun(source32(code)));
    case 24: return write32(signRun(signed64(code)));
    case 25: return write32(static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int8_t>(source32(code)))));
    case 26: return write32(static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int16_t>(source32(code)))));
    case 27: return write32(source32(destination()) & ~(1u << (source32(code) & 31u)));
    case 28: return write64(source64(destination()) & ~(1ull << (source32(code) & 63u)));
    case 29: return write32(source32(destination()) | (1u << (source32(code) & 31u)));
    case 30: return write64(source64(destination()) | (1ull << (source32(code) & 63u)));
    case 31: return write64(operation.next);
    case 32:
        wave.pc = source64(code);
        return true;
    case 33: {
        const auto target = source64(code);
        write64(operation.next);
        wave.pc = target;
        return true;
    }
    case 36: return saveExec64(source64(code) & exec);
    case 37: return saveExec64(source64(code) | exec);
    case 38: return saveExec64(source64(code) ^ exec);
    case 39: return saveExec64(source64(code) & ~exec);
    case 40: return saveExec64(source64(code) | ~exec);
    case 41: return saveExec64(~(source64(code) & exec));
    case 42: return saveExec64(~(source64(code) | exec));
    case 43: return saveExec64(~(source64(code) ^ exec));
    case 44: return test32(quadMask(source32(code)));
    case 45: return test64(quadMask(source64(code)));
    case 46: return code + m0 < ScalarCode::GeneralRegisters + 2u && write32(source32(code + m0));
    case 47: return code + m0 < ScalarCode::GeneralRegisters + 1u && write64(source64(code + m0));
    case 48:
        if (destination() + m0 >= ScalarCode::GeneralRegisters + 2u) return false;
        wave.SetScalar(destination() + m0, source32(code));
        return true;
    case 49:
        if (destination() + m0 >= ScalarCode::GeneralRegisters + 1u) return false;
        wave.SetPair(destination() + m0, source64(code));
        return true;
    case 52: {
        const auto value = source32(code);
        return test32((value & 0x80000000u) != 0 ? 0u - value : value);
    }
    case 55: return saveExec64(~source64(code) & exec);
    case 56: return saveExec64(~source64(code) | exec);
    case 57: return writeExec64(~source64(code) & exec);
    case 58: return writeExec64(source64(code) & ~exec);
    case 59: {
        const auto value = source32(code);
        std::uint64_t result = 0;
        for (std::uint32_t bit = 0; bit < 32u; ++bit) result |= static_cast<std::uint64_t>((value >> bit) & 1u) * 3ull << (bit * 2u);
        return write64(result);
    }
    case 60: return saveExec32(source32(code) & exec32);
    case 61: return saveExec32(source32(code) | exec32);
    case 62: return saveExec32(source32(code) ^ exec32);
    case 63: return saveExec32(source32(code) & ~exec32);
    case 64: return saveExec32(source32(code) | ~exec32);
    case 65: return saveExec32(~(source32(code) & exec32));
    case 66: return saveExec32(~(source32(code) | exec32));
    case 67: return saveExec32(~(source32(code) ^ exec32));
    case 68: return saveExec32(~source32(code) & exec32);
    case 69: return saveExec32(~source32(code) | exec32);
    case 70: return writeExec32(~source32(code) & exec32);
    case 71: return writeExec32(source32(code) & ~exec32);
    case 73: {
        const auto from = code + (m0 & 0x3ffu);
        const auto to = destination() + ((m0 >> 16u) & 0x3ffu);
        if (from >= ScalarCode::GeneralRegisters + 2u || to >= ScalarCode::GeneralRegisters + 2u) return false;
        wave.SetScalar(to, source32(from));
        return true;
    }
    default: return false;
    }
}

bool ScalarUnit::Two() {
    const auto first = instruction.Bits(0, 0, 8);
    const auto second = instruction.Bits(0, 8, 8);
    const auto a = source32(first);
    const auto b = source32(second);
    const auto signedA = static_cast<std::int32_t>(a);
    const auto signedB = static_cast<std::int32_t>(b);
    const auto shiftAdd = [&](std::uint32_t count) {
        const auto sum = (static_cast<std::uint64_t>(a) << count) + b;
        return write32(static_cast<std::uint32_t>(sum), (sum >> 32u) != 0);
    };
    switch (instruction.opcode) {
    case 0: return write32(a + b, a + b < a);
    case 1: return write32(a - b, b > a);
    case 2: {
        const auto sum = a + b;
        return write32(sum, ((~(a ^ b) & (a ^ sum)) >> 31u) != 0);
    }
    case 3: {
        const auto difference = a - b;
        return write32(difference, (((a ^ b) & (a ^ difference)) >> 31u) != 0);
    }
    case 4: {
        const auto sum = static_cast<std::uint64_t>(a) + b + (wave.scc ? 1u : 0u);
        return write32(static_cast<std::uint32_t>(sum), (sum >> 32u) != 0);
    }
    case 5: {
        const auto subtrahend = static_cast<std::uint64_t>(b) + (wave.scc ? 1u : 0u);
        return write32(static_cast<std::uint32_t>(a - subtrahend), subtrahend > a);
    }
    case 6: return write32(signedA < signedB ? a : b, signedA < signedB);
    case 7: return write32(a < b ? a : b, a < b);
    case 8: return write32(signedA > signedB ? a : b, signedA > signedB);
    case 9: return write32(a > b ? a : b, a > b);
    case 10: return write32(wave.scc ? a : b);
    case 11: return write64(wave.scc ? source64(first) : source64(second));
    case 14: return test32(a & b);
    case 15: return test64(source64(first) & source64(second));
    case 16: return test32(a | b);
    case 17: return test64(source64(first) | source64(second));
    case 18: return test32(a ^ b);
    case 19: return test64(source64(first) ^ source64(second));
    case 20: return test32(a & ~b);
    case 21: return test64(source64(first) & ~source64(second));
    case 22: return test32(a | ~b);
    case 23: return test64(source64(first) | ~source64(second));
    case 24: return test32(~(a & b));
    case 25: return test64(~(source64(first) & source64(second)));
    case 26: return test32(~(a | b));
    case 27: return test64(~(source64(first) | source64(second)));
    case 28: return test32(~(a ^ b));
    case 29: return test64(~(source64(first) ^ source64(second)));
    case 30: return test32(a << (b & 31u));
    case 31: return test64(source64(first) << (b & 63u));
    case 32: return test32(a >> (b & 31u));
    case 33: return test64(source64(first) >> (b & 63u));
    case 34: return test32(static_cast<std::uint32_t>(signedA >> (b & 31u)));
    case 35: return test64(static_cast<std::uint64_t>(static_cast<std::int64_t>(signed64(first)) >> (b & 63u)));
    case 36: return write32(((1u << (a & 31u)) - 1u) << (b & 31u));
    case 37: return write64(((1ull << (a & 63u)) - 1ull) << (b & 63u));
    case 38: return write32(a * b);
    case 39: return test32(bitField(a, b, b >> 16u, false));
    case 40: return test32(bitField(a, b, b >> 16u, true));
    case 41: return test64(bitField(source64(first), b, b >> 16u, false));
    case 42: return test64(bitField(signed64(first), b, b >> 16u, true));
    case 44: {
        const auto difference = a - b;
        return test32((difference & 0x80000000u) != 0 ? 0u - difference : difference);
    }
    case 46: return shiftAdd(1);
    case 47: return shiftAdd(2);
    case 48: return shiftAdd(3);
    case 49: return shiftAdd(4);
    case 50: return write32((a & 0xffffu) | (b << 16u));
    case 51: return write32((a & 0xffffu) | (b & 0xffff0000u));
    case 52: return write32((a >> 16u) | (b & 0xffff0000u));
    case 53: return write32(static_cast<std::uint32_t>((static_cast<std::uint64_t>(a) * b) >> 32u));
    case 54: return write32(static_cast<std::uint32_t>((static_cast<std::int64_t>(signedA) * signedB) >> 32));
    default: return false;
    }
}

bool ScalarUnit::Compare() {
    const auto first = instruction.Bits(0, 0, 8);
    const auto second = instruction.Bits(0, 8, 8);
    const auto a = source32(first);
    const auto b = source32(second);
    const auto signedA = static_cast<std::int32_t>(a);
    const auto signedB = static_cast<std::int32_t>(b);
    switch (instruction.opcode) {
    case 0:
    case 6: return compare(a == b);
    case 1:
    case 7: return compare(a != b);
    case 2: return compare(signedA > signedB);
    case 3: return compare(signedA >= signedB);
    case 4: return compare(signedA < signedB);
    case 5: return compare(signedA <= signedB);
    case 8: return compare(a > b);
    case 9: return compare(a >= b);
    case 10: return compare(a < b);
    case 11: return compare(a <= b);
    case 12: return compare(((a >> (b & 31u)) & 1u) == 0);
    case 13: return compare(((a >> (b & 31u)) & 1u) != 0);
    case 14: return compare(((source64(first) >> (b & 63u)) & 1u) == 0);
    case 15: return compare(((source64(first) >> (b & 63u)) & 1u) != 0);
    case 18: return compare(source64(first) == source64(second));
    case 19: return compare(source64(first) != source64(second));
    default: return false;
    }
}

std::uint32_t ScalarUnit::hardwareRegister(std::uint32_t id) const {
    if (id == HardwareFlatScratchLow) return static_cast<std::uint32_t>(wave.flatScratch);
    if (id == HardwareFlatScratchHigh) return static_cast<std::uint32_t>(wave.flatScratch >> 32u);
    return wave.mode;
}

bool ScalarUnit::setHardwareRegister(std::uint32_t value) {
    const auto id = instruction.Bits(0, 0, 6);
    if (id != HardwareMode && id != HardwareFlatScratchLow && id != HardwareFlatScratchHigh) return false;
    const auto offset = instruction.Bits(0, 6, 5);
    const auto width = instruction.Bits(0, 11, 5) + 1u;
    const auto mask = (width == 32u ? 0xffffffffu : (1u << width) - 1u) << offset;
    const auto merged = (hardwareRegister(id) & ~mask) | ((value << offset) & mask);
    if (id == HardwareMode) wave.mode = merged;
    else if (id == HardwareFlatScratchLow) wave.flatScratch = (wave.flatScratch & ~0xffffffffull) | merged;
    else wave.flatScratch = (wave.flatScratch & 0xffffffffull) | (static_cast<std::uint64_t>(merged) << 32u);
    return true;
}

bool ScalarUnit::subvectorLoopBegin() {
    if (wave.lanes != 64) return false;
    auto& low = wave.scalars[ScalarCode::ExecLow];
    auto& high = wave.scalars[ScalarCode::ExecHigh];
    if (low == 0 && high == 0) {
        wave.pc = branchTarget();
    } else if (low == 0) {
        write32(low);
    } else {
        write32(high);
        high = 0;
    }
    return true;
}

bool ScalarUnit::subvectorLoopEnd() {
    if (wave.lanes != 64) return false;
    auto& low = wave.scalars[ScalarCode::ExecLow];
    auto& high = wave.scalars[ScalarCode::ExecHigh];
    const auto saved = source32(destination());
    if (high != 0) {
        low = saved;
    } else if (saved != 0) {
        high = saved;
        write32(low);
        low = 0;
        wave.pc = branchTarget();
    }
    return true;
}

bool ScalarUnit::Constant() {
    const auto value = source32(destination());
    const auto signedValue = static_cast<std::int32_t>(value);
    const auto constant = immediate();
    const auto unsignedConstant = static_cast<std::uint32_t>(constant) & 0xffffu;
    switch (instruction.opcode) {
    case 0: return write32(static_cast<std::uint32_t>(constant));
    case 1: return true;
    case 2: return !wave.scc || write32(static_cast<std::uint32_t>(constant));
    case 3: return compare(signedValue == constant);
    case 4: return compare(signedValue != constant);
    case 5: return compare(signedValue > constant);
    case 6: return compare(signedValue >= constant);
    case 7: return compare(signedValue < constant);
    case 8: return compare(signedValue <= constant);
    case 9: return compare(value == unsignedConstant);
    case 10: return compare(value != unsignedConstant);
    case 11: return compare(value > unsignedConstant);
    case 12: return compare(value >= unsignedConstant);
    case 13: return compare(value < unsignedConstant);
    case 14: return compare(value <= unsignedConstant);
    case 15: {
        const auto addend = static_cast<std::uint32_t>(constant);
        const auto sum = value + addend;
        return write32(sum, ((~(value ^ addend) & (value ^ sum)) >> 31u) != 0);
    }
    case 16: return write32(value * static_cast<std::uint32_t>(constant));
    case 18: {
        const auto id = instruction.Bits(0, 0, 6);
        if (id != HardwareMode && id != HardwareFlatScratchLow && id != HardwareFlatScratchHigh) return false;
        return write32(bitField(hardwareRegister(id), instruction.Bits(0, 6, 5), instruction.Bits(0, 11, 5) + 1u, false));
    }
    case 19: return setHardwareRegister(value);
    case 21: return setHardwareRegister(instruction.extra);
    case 22:
        write64(operation.next);
        return branch(true);
    case 23:
    case 24:
    case 25:
    case 26: return true;
    case 27: return subvectorLoopBegin();
    case 28: return subvectorLoopEnd();
    default: return false;
    }
}

bool ScalarUnit::Program() {
    switch (instruction.opcode) {
    case 0:
    case 3:
    case 12:
    case 14:
    case 15:
    case 16:
    case 19:
    case 20:
    case 21:
    case 22:
    case 32:
    case 33:
    case 34:
    case 35:
    case 40: return true;
    case 1:
    case 11:
    case 27:
    case 30:
        wave.ended = true;
        return true;
    case 2: return branch(true);
    case 4: return branch(!wave.scc);
    case 5: return branch(wave.scc);
    case 6: return branch(wave.Mask(ScalarCode::VccLow) == 0);
    case 7: return branch(wave.Mask(ScalarCode::VccLow) != 0);
    case 8: return branch(wave.Exec() == 0);
    case 9: return branch(wave.Exec() != 0);
    case 10:
        wave.atBarrier = true;
        return true;
    case 13: return (instruction.raw[0] & 1u) == 0;
    case 23:
    case 24:
    case 25:
    case 26: return branch(false);
    case 36:
        wave.mode = (wave.mode & ~0xfu) | instruction.Bits(0, 0, 4);
        return true;
    case 37:
        wave.mode = (wave.mode & ~0xf0u) | (instruction.Bits(0, 0, 4) << 4u);
        return true;
    default: return false;
    }
}

}

std::uint32_t ReadScalar32(const Context& context, std::uint32_t code, std::uint32_t literal) {
    if (code < ScalarCode::Zero) return code == ScalarCode::Null ? 0u : context.wave.scalars[code];
    if (code <= ScalarCode::LastNegative) return static_cast<std::uint32_t>(inlineInteger(code));
    if (code >= ScalarCode::FirstFloat && code <= ScalarCode::LastFloat) return SingleConstants[code - ScalarCode::FirstFloat];
    if (code >= ScalarCode::SharedBase && code <= ScalarCode::PrivateLimit) return static_cast<std::uint32_t>(apertureValue(code));
    if (code == ScalarCode::Literal) return literal;
    return specialValue(context.wave, code);
}

std::uint64_t ReadScalar64(const Context& context, std::uint32_t code, std::uint32_t literal) {
    if (code < ScalarCode::Zero) return code == ScalarCode::Null || code == ScalarCode::ExecHigh ? 0ull : context.wave.Pair(code);
    if (code <= ScalarCode::LastNegative) return static_cast<std::uint64_t>(static_cast<std::int64_t>(inlineInteger(code)));
    if (code >= ScalarCode::FirstFloat && code <= ScalarCode::LastFloat) return DoubleConstants[code - ScalarCode::FirstFloat];
    if (code >= ScalarCode::SharedBase && code <= ScalarCode::PrivateLimit) return apertureValue(code);
    if (code == ScalarCode::Literal) return literal;
    return specialValue(context.wave, code);
}

bool ExecuteScalar(Context& context, const Operation& operation) {
    ScalarUnit unit(context, operation);
    switch (operation.instruction.encoding) {
    case Encoding::SOP1: return unit.One();
    case Encoding::SOP2: return unit.Two();
    case Encoding::SOPC: return unit.Compare();
    case Encoding::SOPK: return unit.Constant();
    case Encoding::SOPP: return unit.Program();
    default: return false;
    }
}

}
