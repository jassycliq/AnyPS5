#include "Execution.hpp"

namespace ShaderReference {

namespace {

constexpr std::uint16_t Vop2Base = 0x100;
constexpr std::uint16_t Vop1Base = 0x180;
constexpr std::uint16_t Vop3pBase = 0x400;

constexpr std::uint32_t field(std::uint32_t word, std::uint32_t first, std::uint32_t count) {
    return (word >> first) & ((1u << count) - 1u);
}

void applySubDword(const Instruction& instruction, VectorOperation& vector) {
    const auto word = instruction.extra;
    vector.sdwa = true;
    if (instruction.encoding == Encoding::VOPC) {
        if (field(word, 15, 1) != 0) vector.scalarDestination = static_cast<std::uint8_t>(field(word, 8, 7));
    } else {
        vector.destinationSelect = static_cast<std::uint8_t>(field(word, 8, 3));
        vector.destinationUnused = static_cast<std::uint8_t>(field(word, 11, 2));
        vector.clamp = field(word, 13, 1) != 0;
        vector.outputModifier = static_cast<std::uint8_t>(field(word, 14, 2));
    }
    const auto source = [&](Operand& operand, std::uint32_t code, std::uint32_t scalar, std::uint32_t first) {
        operand.code = static_cast<std::uint16_t>(scalar != 0 ? code : ScalarCode::FirstVector + code);
        operand.select = static_cast<std::uint8_t>(field(word, first, 3));
        operand.signExtend = field(word, first + 3, 1) != 0;
        operand.negate = field(word, first + 4, 1) != 0;
        operand.absolute = field(word, first + 5, 1) != 0;
    };
    source(vector.sources[0], field(word, 0, 8), field(word, 23, 1), 16);
    if (instruction.encoding != Encoding::VOP1) source(vector.sources[1], instruction.Bits(0, 9, 8), field(word, 31, 1), 24);
}

bool movesSecondSource(std::uint16_t function) {
    switch (function) {
    case Vop2Base + 0x16:
    case Vop2Base + 0x18:
    case Vop2Base + 0x1a:
    case Vop2Base + 0x27:
    case Vop2Base + 0x2a: return true;
    default: return false;
    }
}

void applyLanePermute(const Instruction& instruction, VectorOperation& vector) {
    const auto word = instruction.extra;
    vector.sources[0].code = static_cast<std::uint16_t>(ScalarCode::FirstVector + field(word, 0, 8));
    vector.movedSource = movesSecondSource(vector.function) ? 1 : 0;
    if (instruction.extraWord == ExtraWord::Dpp8) {
        vector.laneSource = LaneSource::Dpp8;
        vector.fetchInactive = instruction.Bits(0, 0, 9) == 234u;
        return;
    }
    vector.laneSource = LaneSource::Dpp16;
    vector.fetchInactive = field(word, 18, 1) != 0;
    vector.sources[0].negate = field(word, 20, 1) != 0;
    vector.sources[0].absolute = field(word, 21, 1) != 0;
    vector.sources[1].negate = field(word, 22, 1) != 0;
    vector.sources[1].absolute = field(word, 23, 1) != 0;
}

void decodeShort(const Instruction& instruction, VectorOperation& vector) {
    vector.sources[0].code = static_cast<std::uint16_t>(instruction.Bits(0, 0, 9));
    vector.sources[1].code = static_cast<std::uint16_t>(ScalarCode::FirstVector + instruction.Bits(0, 9, 8));
    vector.sources[2].code = ScalarCode::VccLow;
    vector.destination = static_cast<std::uint8_t>(instruction.Bits(0, 17, 8));
    if (instruction.encoding == Encoding::VOPC) vector.function = instruction.opcode;
    else vector.function = static_cast<std::uint16_t>((instruction.encoding == Encoding::VOP1 ? Vop1Base : Vop2Base) + instruction.opcode);
    if (instruction.extraWord == ExtraWord::Sdwa) applySubDword(instruction, vector);
    if (instruction.extraWord == ExtraWord::Dpp16 || instruction.extraWord == ExtraWord::Dpp8) applyLanePermute(instruction, vector);
}

void decodeLong(const Instruction& instruction, VectorOperation& vector) {
    const bool packed = instruction.encoding == Encoding::VOP3P;
    const bool scalar = !packed && IsVop3WithScalarDestination(instruction.opcode);
    vector.function = static_cast<std::uint16_t>(instruction.opcode + (packed ? Vop3pBase : 0u));
    vector.destination = static_cast<std::uint8_t>(instruction.Bits(0, 0, 8));
    vector.clamp = instruction.Bits(0, 15, 1) != 0;
    vector.outputModifier = static_cast<std::uint8_t>(packed ? 0u : instruction.Bits(1, 27, 2));
    if (scalar) vector.scalarDestination = static_cast<std::uint8_t>(instruction.Bits(0, 8, 7));
    else if (vector.function < Vop2Base) vector.scalarDestination = static_cast<std::uint8_t>(instruction.Bits(0, 0, 7));
    for (std::uint32_t index = 0; index < 3u; ++index) {
        auto& operand = vector.sources[index];
        operand.code = static_cast<std::uint16_t>(instruction.Bits(1, index * 9u, 9));
        operand.negate = instruction.Bits(1, 29u + index, 1) != 0;
        if (scalar) continue;
        operand.absolute = !packed && instruction.Bits(0, 8u + index, 1) != 0;
        operand.half = instruction.Bits(0, 11u + index, 1) != 0;
    }
    if (packed) {
        vector.negateHigh = static_cast<std::uint8_t>(instruction.Bits(0, 8, 3));
        vector.halfHigh = static_cast<std::uint8_t>(instruction.Bits(1, 27, 2) | (instruction.Bits(0, 14, 1) << 2u));
    } else if (!scalar) {
        vector.destinationHalf = instruction.Bits(0, 14, 1) != 0;
    }
}

}

VectorOperation DecodeVector(const Instruction& instruction) {
    VectorOperation vector;
    if (instruction.encoding == Encoding::VOP3 || instruction.encoding == Encoding::VOP3P) decodeLong(instruction, vector);
    else decodeShort(instruction, vector);
    return vector;
}

}
