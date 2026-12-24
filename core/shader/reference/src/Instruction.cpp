#include "ShaderReference/Instruction.hpp"
#include <algorithm>

namespace ShaderReference {

namespace {

constexpr std::uint32_t LiteralSource = 255u;
constexpr std::uint32_t SdwaSource = 249u;
constexpr std::uint32_t Dpp16Source = 250u;
constexpr std::uint32_t Dpp8Source = 233u;
constexpr std::uint32_t Dpp8FetchInactiveSource = 234u;
constexpr std::uint16_t SopkSetregImmediate = 21;
constexpr std::uint16_t SopkCall = 22;
constexpr std::uint16_t SopkSubvectorLoopBegin = 27;
constexpr std::uint16_t SopkSubvectorLoopEnd = 28;
constexpr std::uint16_t SoppEndProgram = 1;
constexpr std::uint16_t SoppBranch = 2;
constexpr std::uint16_t SoppEndProgramSaved = 27;
constexpr std::uint16_t SoppEndProgramOrdered = 30;
constexpr std::uint16_t SoppCodeEnd = 31;
constexpr std::uint16_t Sop1SetPc = 32;
constexpr std::uint16_t Sop1SwapPc = 33;
constexpr std::uint16_t Sop1ReturnFromException = 34;

constexpr std::uint32_t field(std::uint32_t word, std::uint32_t first, std::uint32_t count) {
    return (word >> first) & ((1u << count) - 1u);
}

bool hasMandatoryLiteral(std::uint16_t vop2Opcode) {
    return vop2Opcode == 32 || vop2Opcode == 33 || vop2Opcode == 44 || vop2Opcode == 45 || vop2Opcode == 55 || vop2Opcode == 56;
}

ExtraWord vectorExtraWord(std::uint32_t source0) {
    switch (source0) {
    case LiteralSource: return ExtraWord::Literal;
    case SdwaSource: return ExtraWord::Sdwa;
    case Dpp16Source: return ExtraWord::Dpp16;
    case Dpp8Source:
    case Dpp8FetchInactiveSource: return ExtraWord::Dpp8;
    default: return ExtraWord::None;
    }
}

void decodeVector32(std::uint32_t word, Instruction& instruction) {
    const auto family = field(word, 25, 6);
    if (family == 0x3fu) {
        instruction.encoding = Encoding::VOP1;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 9, 8));
    } else if (family == 0x3eu) {
        instruction.encoding = Encoding::VOPC;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 17, 8));
    } else {
        instruction.encoding = Encoding::VOP2;
        instruction.opcode = static_cast<std::uint16_t>(family);
        if (hasMandatoryLiteral(instruction.opcode)) {
            instruction.extraWord = ExtraWord::Literal;
            return;
        }
    }
    instruction.extraWord = vectorExtraWord(field(word, 0, 9));
}

void decodeScalar(std::uint32_t word, Instruction& instruction) {
    const auto top = field(word, 23, 9);
    if (top == 0x17du) {
        instruction.encoding = Encoding::SOP1;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 8, 8));
        if (field(word, 0, 8) == LiteralSource) instruction.extraWord = ExtraWord::Literal;
    } else if (top == 0x17eu) {
        instruction.encoding = Encoding::SOPC;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 16, 7));
        if (field(word, 0, 8) == LiteralSource || field(word, 8, 8) == LiteralSource) instruction.extraWord = ExtraWord::Literal;
    } else if (top == 0x17fu) {
        instruction.encoding = Encoding::SOPP;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 16, 7));
    } else if (field(word, 28, 4) == 0xbu) {
        instruction.encoding = Encoding::SOPK;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 23, 5));
        if (instruction.opcode == SopkSetregImmediate) instruction.extraWord = ExtraWord::Literal;
    } else {
        instruction.encoding = Encoding::SOP2;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 23, 7));
        if (field(word, 0, 8) == LiteralSource || field(word, 8, 8) == LiteralSource) instruction.extraWord = ExtraWord::Literal;
    }
}

bool decodeWide(std::uint32_t word, std::uint32_t second, Instruction& instruction) {
    switch (field(word, 26, 6)) {
    case 0x32:
        instruction.encoding = Encoding::VINTRP;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 16, 2));
        return true;
    case 0x33:
        if (field(word, 23, 3) != 0) return false;
        instruction.encoding = Encoding::VOP3P;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 16, 7));
        instruction.words = 2;
        break;
    case 0x35:
        instruction.encoding = Encoding::VOP3;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 16, 10));
        instruction.words = 2;
        break;
    case 0x36:
        instruction.encoding = Encoding::DS;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 18, 8));
        instruction.words = 2;
        return true;
    case 0x37: {
        constexpr std::array<Encoding, 4> segments{Encoding::FLAT, Encoding::SCRATCH, Encoding::GLOBAL, Encoding::Unknown};
        instruction.encoding = segments[field(word, 14, 2)];
        instruction.opcode = static_cast<std::uint16_t>(field(word, 18, 7));
        instruction.words = 2;
        return instruction.encoding != Encoding::Unknown;
    }
    case 0x38:
        instruction.encoding = Encoding::MUBUF;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 18, 8));
        instruction.words = 2;
        return true;
    case 0x3a:
        instruction.encoding = Encoding::MTBUF;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 16, 3) | (field(second, 21, 1) << 3u));
        instruction.words = 2;
        return true;
    case 0x3c:
        instruction.encoding = Encoding::MIMG;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 18, 7) | (field(word, 0, 1) << 7u));
        instruction.words = static_cast<std::uint8_t>(2u + field(word, 1, 2));
        return true;
    case 0x3d:
        instruction.encoding = Encoding::SMEM;
        instruction.opcode = static_cast<std::uint16_t>(field(word, 18, 8));
        instruction.words = 2;
        return true;
    case 0x3e:
        instruction.encoding = Encoding::EXP;
        instruction.words = 2;
        return true;
    default:
        return false;
    }
    const auto literal = field(second, 0, 9) == LiteralSource || field(second, 9, 9) == LiteralSource || field(second, 18, 9) == LiteralSource;
    if (literal) instruction.extraWord = ExtraWord::Literal;
    return true;
}

bool endsFallthrough(const Instruction& instruction) {
    if (instruction.encoding == Encoding::SOPP) return instruction.opcode == SoppBranch || instruction.opcode == SoppEndProgram || instruction.opcode == SoppEndProgramSaved || instruction.opcode == SoppEndProgramOrdered || instruction.opcode == SoppCodeEnd;
    return instruction.encoding == Encoding::SOP1 && (instruction.opcode == Sop1SetPc || instruction.opcode == Sop1ReturnFromException);
}

bool calls(const Instruction& instruction) {
    return (instruction.encoding == Encoding::SOP1 && instruction.opcode == Sop1SwapPc) || (instruction.encoding == Encoding::SOPK && instruction.opcode == SopkCall);
}

std::size_t wordsUpToLastEnd(std::span<const std::uint32_t> code) {
    for (auto count = code.size(); count != 0; --count) {
        const auto instruction = DecodeInstruction(code.subspan(count - 1, 1), 0);
        if (instruction && endsFallthrough(*instruction) && !(instruction->encoding == Encoding::SOPP && (instruction->opcode == SoppBranch || instruction->opcode == SoppCodeEnd))) return count;
    }
    return 0;
}

void append(std::string& text, bool condition, std::string_view name) {
    if (!condition) return;
    text += '+';
    text += name;
}

void append(std::string& text, bool condition, std::string_view name, std::uint32_t value) {
    if (!condition) return;
    text += '+';
    text += name;
    text += std::to_string(value);
}

constexpr std::array<std::string_view, 4> OutputModifierNames{"", "mul2", "mul4", "div2"};
constexpr std::array<std::string_view, 8> SelectNames{"b0", "b1", "b2", "b3", "w0", "w1", "dw", "sel7"};
constexpr std::array<std::string_view, 4> UnusedNames{"pad", "sext", "preserve", "unused3"};

std::string_view dppName(std::uint32_t control) {
    if (control <= 0xffu) return "quad_perm";
    if (control >= 0x101u && control <= 0x10fu) return "row_shl";
    if (control >= 0x111u && control <= 0x11fu) return "row_shr";
    if (control >= 0x121u && control <= 0x12fu) return "row_ror";
    if (control == 0x140u) return "row_mirror";
    if (control == 0x141u) return "row_half_mirror";
    if (control >= 0x150u && control <= 0x15fu) return "row_share";
    if (control >= 0x160u && control <= 0x16fu) return "row_xmask";
    return "dpp_reserved";
}

void appendVectorExtra(std::string& text, const Instruction& instruction) {
    const auto word = instruction.extra;
    if (instruction.extraWord == ExtraWord::Literal) {
        text += "+lit";
    } else if (instruction.extraWord == ExtraWord::Dpp8) {
        text += "+dpp8";
        append(text, instruction.Bits(0, 0, 9) == Dpp8FetchInactiveSource, "fi");
    } else if (instruction.extraWord == ExtraWord::Dpp16) {
        text += "+dpp16+";
        text += dppName(field(word, 8, 9));
        append(text, field(word, 18, 1) != 0, "fi");
        append(text, field(word, 19, 1) != 0, "bc");
        append(text, field(word, 20, 1) != 0 || field(word, 22, 1) != 0, "neg");
        append(text, field(word, 21, 1) != 0 || field(word, 23, 1) != 0, "abs");
        append(text, field(word, 24, 8) != 0xffu, "masked");
    } else if (instruction.extraWord == ExtraWord::Sdwa) {
        text += "+sdwa";
        if (instruction.encoding == Encoding::VOPC) {
            append(text, field(word, 15, 1) != 0, "sdst");
        } else {
            const auto select = field(word, 8, 3);
            if (select != 6u) {
                text += "+dst_";
                text += SelectNames[select];
                text += '+';
                text += UnusedNames[field(word, 11, 2)];
            }
            append(text, field(word, 13, 1) != 0, "clamp");
            append(text, field(word, 14, 2) != 0, OutputModifierNames[field(word, 14, 2)]);
        }
        const auto source0 = field(word, 16, 3);
        const auto source1 = instruction.encoding == Encoding::VOP1 ? 6u : field(word, 24, 3);
        if (source0 != 6u) {
            text += "+src0_";
            text += SelectNames[source0];
        }
        if (source1 != 6u) {
            text += "+src1_";
            text += SelectNames[source1];
        }
        append(text, field(word, 19, 1) != 0 || (instruction.encoding != Encoding::VOP1 && field(word, 27, 1) != 0), "sext");
        append(text, field(word, 20, 1) != 0 || (instruction.encoding != Encoding::VOP1 && field(word, 28, 1) != 0), "neg");
        append(text, field(word, 21, 1) != 0 || (instruction.encoding != Encoding::VOP1 && field(word, 29, 1) != 0), "abs");
    }
}

std::string_view exportTargetName(std::uint32_t target) {
    if (target < 8u) return "mrt";
    if (target == 8u) return "mrtz";
    if (target == 9u) return "null";
    if (target >= 12u && target <= 16u) return "pos";
    if (target == 20u) return "prim";
    if (target >= 32u) return "param";
    return "reserved";
}

}

std::string_view EncodingName(Encoding encoding) {
    constexpr std::array<std::string_view, 21> names{"UNKNOWN", "SOP1", "SOP2", "SOPK", "SOPC", "SOPP", "SMEM", "VOP1", "VOP2", "VOP3", "VOP3P", "VOPC", "VINTRP", "DS", "MUBUF", "MTBUF", "MIMG", "EXP", "FLAT", "GLOBAL", "SCRATCH"};
    return names[static_cast<std::size_t>(encoding)];
}

std::string_view DecodeFailureName(DecodeFailure failure) {
    constexpr std::array<std::string_view, 5> names{"none", "unknown encoding", "instruction runs past the code", "branch outside the code", "no program end"};
    return names[static_cast<std::size_t>(failure)];
}

bool IsVop3WithScalarDestination(std::uint16_t opcode) {
    switch (opcode) {
    case 0x128:
    case 0x129:
    case 0x12a:
    case 0x16d:
    case 0x16e:
    case 0x176:
    case 0x177:
    case 0x30f:
    case 0x310:
    case 0x319: return true;
    default: return false;
    }
}

std::optional<Instruction> DecodeInstruction(std::span<const std::uint32_t> code, std::uint32_t wordIndex) {
    if (wordIndex >= code.size()) return std::nullopt;
    const auto word = code[wordIndex];
    const auto second = wordIndex + 1 < code.size() ? code[wordIndex + 1] : 0u;
    Instruction instruction;
    instruction.pc = wordIndex * 4u;
    if ((word >> 31u) == 0) decodeVector32(word, instruction);
    else if ((word >> 30u) == 2u) decodeScalar(word, instruction);
    else if (!decodeWide(word, second, instruction)) return std::nullopt;
    const auto extraIndex = instruction.words;
    if (instruction.extraWord != ExtraWord::None) ++instruction.words;
    const auto available = std::min<std::size_t>(instruction.words, code.size() - wordIndex);
    std::copy_n(code.begin() + wordIndex, available, instruction.raw.begin());
    if (instruction.extraWord != ExtraWord::None) instruction.extra = instruction.raw[extraIndex];
    return instruction;
}

std::optional<std::uint32_t> BranchTarget(const Instruction& instruction) {
    const auto offset = static_cast<std::int32_t>(static_cast<std::int16_t>(instruction.raw[0] & 0xffffu)) * 4;
    const auto next = static_cast<std::int64_t>(instruction.pc) + 4;
    const bool scalar = instruction.encoding == Encoding::SOPP && (instruction.opcode == SoppBranch || (instruction.opcode >= 4 && instruction.opcode <= 9) || (instruction.opcode >= 23 && instruction.opcode <= 26));
    const bool constant = instruction.encoding == Encoding::SOPK && (instruction.opcode == SopkCall || instruction.opcode == SopkSubvectorLoopBegin || instruction.opcode == SopkSubvectorLoopEnd);
    if (!scalar && !constant) return std::nullopt;
    return static_cast<std::uint32_t>(next + offset);
}

DecodedProgram DecodeProgram(std::span<const std::uint32_t> code) {
    DecodedProgram program;
    std::vector<bool> visited(code.size(), false);
    std::vector<std::uint32_t> starts{0};
    std::optional<std::size_t> lastEnd;
    const auto fail = [&](DecodeFailure failure, std::uint32_t word) {
        if (program.failure != DecodeFailure::None) return;
        program.failure = failure;
        program.failureWord = word;
    };
    while (!starts.empty()) {
        auto index = starts.back();
        starts.pop_back();
        for (bool reachable = true; reachable;) {
            if (index >= code.size()) {
                fail(DecodeFailure::NoProgramEnd, index);
                break;
            }
            if (visited[index]) break;
            const auto instruction = DecodeInstruction(code, index);
            if (!instruction) {
                fail(DecodeFailure::UnknownEncoding, index);
                break;
            }
            if (index + instruction->words > code.size()) {
                fail(DecodeFailure::Truncated, index);
                break;
            }
            visited[index] = true;
            program.instructions.push_back(*instruction);
            if (const auto target = BranchTarget(*instruction)) {
                if (*target / 4u >= code.size()) fail(DecodeFailure::BranchOutsideCode, index);
                else starts.push_back(*target / 4u);
            }
            index += instruction->words;
            program.codeWords = std::max(program.codeWords, index);
            reachable = !endsFallthrough(*instruction);
            if (!calls(*instruction)) continue;
            if (!lastEnd) lastEnd = wordsUpToLastEnd(code);
            if (*lastEnd > index) continue;
            program.endsInCall = true;
            reachable = false;
        }
    }
    std::sort(program.instructions.begin(), program.instructions.end(), [](const Instruction& left, const Instruction& right) { return left.pc < right.pc; });
    return program;
}

std::string FormName(const Instruction& instruction) {
    std::string text(EncodingName(instruction.encoding));
    text += ':';
    text += std::to_string(instruction.opcode);
    text += ':';
    const auto flags = text.size();
    switch (instruction.encoding) {
    case Encoding::SOP1:
    case Encoding::SOP2:
    case Encoding::SOPC:
        append(text, instruction.extraWord == ExtraWord::Literal, "lit");
        break;
    case Encoding::SOPK:
        if (instruction.opcode >= 18 && instruction.opcode <= 21) {
            append(text, true, "hwreg", instruction.Bits(0, 0, 6));
            append(text, true, "at", instruction.Bits(0, 6, 5));
            append(text, true, "size", instruction.Bits(0, 11, 5) + 1u);
        }
        break;
    case Encoding::SOPP:
        if (instruction.opcode == 16 || instruction.opcode == 17) append(text, true, "msg", instruction.Bits(0, 0, 8));
        if (instruction.opcode == 36 || instruction.opcode == 37) append(text, true, "mode", instruction.Bits(0, 0, 4));
        break;
    case Encoding::SMEM:
        append(text, instruction.Bits(1, 0, 21) != 0, "imm");
        append(text, instruction.Bits(1, 25, 7) != 125u, "sgpr");
        append(text, instruction.Bits(0, 16, 1) != 0, "glc");
        append(text, instruction.Bits(0, 14, 1) != 0, "dlc");
        break;
    case Encoding::VOP1:
    case Encoding::VOP2:
    case Encoding::VOPC:
        appendVectorExtra(text, instruction);
        break;
    case Encoding::VOP3: {
        append(text, instruction.extraWord == ExtraWord::Literal, "lit");
        append(text, instruction.Bits(1, 29, 3) != 0, "neg");
        if (IsVop3WithScalarDestination(instruction.opcode)) {
            append(text, instruction.Bits(0, 15, 1) != 0, "clamp");
        } else {
            append(text, instruction.Bits(0, 8, 3) != 0, "abs");
            append(text, instruction.Bits(0, 11, 4) != 0, "opsel");
            append(text, instruction.Bits(0, 15, 1) != 0, "clamp");
        }
        append(text, instruction.Bits(1, 27, 2) != 0, OutputModifierNames[instruction.Bits(1, 27, 2)]);
        break;
    }
    case Encoding::VOP3P:
        append(text, instruction.extraWord == ExtraWord::Literal, "lit");
        append(text, instruction.Bits(1, 29, 3) != 0, "neg");
        append(text, instruction.Bits(0, 8, 3) != 0, "neghi");
        append(text, instruction.Bits(0, 11, 3) != 0, "opsel");
        append(text, instruction.Bits(1, 27, 2) != 3u || instruction.Bits(0, 14, 1) == 0, "opselhi");
        append(text, instruction.Bits(0, 15, 1) != 0, "clamp");
        break;
    case Encoding::DS:
        append(text, instruction.Bits(0, 17, 1) != 0, "gds");
        append(text, instruction.Bits(0, 0, 16) != 0, "offset");
        break;
    case Encoding::MTBUF:
        append(text, true, "fmt", instruction.Bits(0, 19, 7));
        [[fallthrough]];
    case Encoding::MUBUF:
        append(text, instruction.Bits(0, 12, 1) != 0, "offen");
        append(text, instruction.Bits(0, 13, 1) != 0, "idxen");
        append(text, instruction.Bits(0, 14, 1) != 0, "glc");
        append(text, instruction.Bits(0, 15, 1) != 0, "dlc");
        append(text, instruction.Bits(1, 22, 1) != 0, "slc");
        append(text, instruction.Bits(1, 23, 1) != 0, "tfe");
        append(text, instruction.encoding == Encoding::MUBUF && instruction.Bits(0, 16, 1) != 0, "lds");
        break;
    case Encoding::FLAT:
    case Encoding::GLOBAL:
    case Encoding::SCRATCH: {
        const auto scalarAddress = instruction.Bits(1, 16, 7);
        append(text, scalarAddress != 125u && scalarAddress != 127u, "saddr");
        append(text, instruction.Bits(0, 0, 12) != 0, "offset");
        append(text, instruction.Bits(0, 12, 1) != 0, "dlc");
        append(text, instruction.Bits(0, 13, 1) != 0, "lds");
        append(text, instruction.Bits(0, 16, 1) != 0, "glc");
        append(text, instruction.Bits(0, 17, 1) != 0, "slc");
        break;
    }
    case Encoding::MIMG: {
        constexpr std::array<std::string_view, 8> dimensions{"1d", "2d", "3d", "cube", "1d_array", "2d_array", "2d_msaa", "2d_msaa_array"};
        text += '+';
        text += dimensions[instruction.Bits(0, 3, 3)];
        append(text, true, "dmask", instruction.Bits(0, 8, 4));
        append(text, instruction.Bits(0, 1, 2) != 0, "nsa", instruction.Bits(0, 1, 2));
        append(text, instruction.Bits(0, 12, 1) != 0, "unrm");
        append(text, instruction.Bits(0, 13, 1) != 0, "glc");
        append(text, instruction.Bits(0, 7, 1) != 0, "dlc");
        append(text, instruction.Bits(0, 25, 1) != 0, "slc");
        append(text, instruction.Bits(0, 15, 1) != 0, "r128");
        append(text, instruction.Bits(0, 16, 1) != 0, "tfe");
        append(text, instruction.Bits(0, 17, 1) != 0, "lwe");
        append(text, instruction.Bits(1, 30, 1) != 0, "a16");
        append(text, instruction.Bits(1, 31, 1) != 0, "d16");
        break;
    }
    case Encoding::EXP:
        text += '+';
        text += exportTargetName(instruction.Bits(0, 4, 6));
        append(text, true, "en", instruction.Bits(0, 0, 4));
        append(text, instruction.Bits(0, 10, 1) != 0, "compr");
        append(text, instruction.Bits(0, 11, 1) != 0, "done");
        append(text, instruction.Bits(0, 12, 1) != 0, "vm");
        break;
    case Encoding::VINTRP:
    case Encoding::Unknown:
        break;
    }
    if (text.size() == flags) text += "plain";
    else text.erase(flags, 1);
    return text;
}

}
