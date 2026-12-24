#ifndef CORE_SHADER_REFERENCE_INCLUDE_SHADERREFERENCE_INSTRUCTION_HPP
#define CORE_SHADER_REFERENCE_INCLUDE_SHADERREFERENCE_INSTRUCTION_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ShaderReference {

enum class Encoding : std::uint8_t {
    Unknown,
    SOP1,
    SOP2,
    SOPK,
    SOPC,
    SOPP,
    SMEM,
    VOP1,
    VOP2,
    VOP3,
    VOP3P,
    VOPC,
    VINTRP,
    DS,
    MUBUF,
    MTBUF,
    MIMG,
    EXP,
    FLAT,
    GLOBAL,
    SCRATCH
};

enum class ExtraWord : std::uint8_t { None, Literal, Sdwa, Dpp16, Dpp8 };

inline constexpr std::size_t MaxInstructionWords = 5;

struct Instruction {
    Encoding encoding = Encoding::Unknown;
    ExtraWord extraWord = ExtraWord::None;
    std::uint8_t words = 1;
    std::uint16_t opcode = 0;
    std::uint32_t pc = 0;
    std::uint32_t extra = 0;
    std::array<std::uint32_t, MaxInstructionWords> raw{};

    [[nodiscard]] std::uint32_t Bits(std::uint32_t word, std::uint32_t first, std::uint32_t count) const {
        return (raw[word] >> first) & (count == 32 ? 0xffffffffu : (1u << count) - 1u);
    }
};

enum class DecodeFailure : std::uint8_t { None, UnknownEncoding, Truncated, BranchOutsideCode, NoProgramEnd };

struct DecodedProgram {
    std::vector<Instruction> instructions;
    std::uint32_t codeWords = 0;
    std::uint32_t failureWord = 0;
    DecodeFailure failure = DecodeFailure::None;
    bool endsInCall = false;
};

[[nodiscard]] std::string_view EncodingName(Encoding encoding);
[[nodiscard]] std::string_view DecodeFailureName(DecodeFailure failure);
[[nodiscard]] bool IsVop3WithScalarDestination(std::uint16_t opcode);
[[nodiscard]] std::optional<Instruction> DecodeInstruction(std::span<const std::uint32_t> code, std::uint32_t wordIndex);
[[nodiscard]] std::optional<std::uint32_t> BranchTarget(const Instruction& instruction);
[[nodiscard]] DecodedProgram DecodeProgram(std::span<const std::uint32_t> code);
[[nodiscard]] std::string FormName(const Instruction& instruction);

}

#endif
