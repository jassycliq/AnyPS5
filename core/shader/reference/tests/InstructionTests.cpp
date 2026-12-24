#include "ShaderReference/Instruction.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using ShaderReference::DecodeFailure;

struct FormRow {
    std::array<std::uint32_t, 3> words;
    std::uint8_t length;
    std::string_view form;
};

constexpr std::array FormRows{
    FormRow{{0xbe840402}, 1, "SOP1:4:plain"},
    FormRow{{0xbe8403ff, 0x12345678}, 2, "SOP1:3:lit"},
    FormRow{{0x8004ff05, 0x12345678}, 2, "SOP2:0:lit"},
    FormRow{{0xbf068704}, 1, "SOPC:6:plain"},
    FormRow{{0xb9840901}, 1, "SOPK:19:hwreg1+at4+size2"},
    FormRow{{0xba803801, 0x000000f0}, 2, "SOPK:21:hwreg1+at0+size8"},
    FormRow{{0xbfa40003}, 1, "SOPP:36:mode3"},
    FormRow{{0xbf900009}, 1, "SOPP:16:msg9"},
    FormRow{{0xf4080100, 0xfa000010}, 2, "SMEM:2:imm"},
    FormRow{{0xf4200100, 0x0c000000}, 2, "SMEM:8:sgpr"},
    FormRow{{0x7e020302}, 1, "VOP1:1:plain"},
    FormRow{{0x060206f9, 0x06051102}, 2, "VOP2:3:sdwa+dst_b1+preserve+src0_w1"},
    FormRow{{0x7c0204f9, 0x00068401}, 2, "VOPC:1:sdwa+sdst+src1_b0"},
    FormRow{{0x060206fa, 0xff00f502}, 2, "VOP2:3:dpp16+quad_perm"},
    FormRow{{0x7e0202e9, 0x05397702}, 2, "VOP1:1:dpp8"},
    FormRow{{0x7e0202fa, 0xf1091102}, 2, "VOP1:1:dpp16+row_shr+bc+masked"},
    FormRow{{0x42020702, 0x3f800000}, 2, "VOP2:33:lit"},
    FormRow{{0xd54b8201, 0x2bfe0702, 0x3fc00000}, 3, "VOP3:331:lit+neg+abs+clamp+mul2"},
    FormRow{{0xd70f0601, 0x00020702}, 2, "VOP3:783:plain"},
    FormRow{{0xcc0fc801, 0x10020702}, 2, "VOP3P:15:opsel+opselhi+clamp"},
    FormRow{{0xc8040d02}, 1, "VINTRP:0:plain"},
    FormRow{{0xd8800010, 0x01000302}, 2, "DS:32:offset"},
    FormRow{{0xd8fa0000, 0x01000000}, 2, "DS:62:gds"},
    FormRow{{0xe0305000, 0x80010102}, 2, "MUBUF:12:offen+glc"},
    FormRow{{0xea3f2000, 0x80210102}, 2, "MTBUF:15:fmt71+idxen"},
    FormRow{{0xf0800f08, 0x00220102}, 2, "MIMG:32:2d+dmask15"},
    FormRow{{0xf0bc010a, 0x00220102, 0x00000409}, 3, "MIMG:47:2d+dmask1+nsa1"},
    FormRow{{0xf800180f, 0x04030201}, 2, "EXP:0:mrt+en15+done+vm"},
    FormRow{{0xdc308ff8, 0x01040002}, 2, "GLOBAL:12:saddr+offset"},
    FormRow{{0xdc300000, 0x017d0002}, 2, "FLAT:12:plain"},
    FormRow{{0xbe842106}, 1, "SOP1:33:plain"},
};

void require(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error(what);
}

void checkForms() {
    for (const auto& row : FormRows) {
        const auto instruction = ShaderReference::DecodeInstruction(row.words, 0);
        require(instruction.has_value(), std::string(row.form) + " does not decode");
        require(instruction->words == row.length, std::string(row.form) + " has length " + std::to_string(instruction->words));
        const auto form = ShaderReference::FormName(*instruction);
        require(form == row.form, std::string(row.form) + " decodes as " + form);
    }
    require(!ShaderReference::DecodeInstruction(std::array{0xc0000000u}, 0), "a reserved encoding decodes");
}

void checkProgram(const char* name, std::vector<std::uint32_t> code, std::size_t instructions, std::uint32_t words, DecodeFailure failure, bool endsInCall = false) {
    const auto program = ShaderReference::DecodeProgram(code);
    require(program.failure == failure, std::string(name) + " ends with " + std::string(ShaderReference::DecodeFailureName(program.failure)));
    require(program.instructions.size() == instructions, std::string(name) + " has " + std::to_string(program.instructions.size()) + " instructions");
    require(program.codeWords == words, std::string(name) + " has " + std::to_string(program.codeWords) + " code words");
    require(program.endsInCall == endsInCall, std::string(name) + (endsInCall ? " does not end" : " ends") + " in a call");
}

void checkPrograms() {
    constexpr std::uint32_t endProgram = 0xbf810000u;
    constexpr std::uint32_t reserved = 0xc0000000u;
    constexpr std::uint32_t call = 0xbe842106u;
    constexpr std::uint32_t jumpBack = 0xbe802004u;
    constexpr std::uint32_t codeEnd = 0xbf9f0000u;
    checkProgram("straight code", {0x7e020302u, endProgram, reserved}, 2, 2, DecodeFailure::None);
    checkProgram("early end behind a branch", {0xbf850001u, endProgram, 0x7e020302u, endProgram, reserved}, 4, 4, DecodeFailure::None);
    checkProgram("words a branch skips", {0xbf820001u, reserved, 0x7e020302u, endProgram}, 3, 4, DecodeFailure::None);
    checkProgram("code only a backward branch reaches", {0xbf820002u, 0x7e020302u, endProgram, 0xbf82fffdu, reserved}, 4, 4, DecodeFailure::None);
    checkProgram("reachable reserved word", {0x7e020302u, reserved, endProgram}, 1, 1, DecodeFailure::UnknownEncoding);
    checkProgram("cut literal", {0xbe8403ffu}, 0, 0, DecodeFailure::Truncated);
    checkProgram("branch past the end", {0xbf820010u, endProgram}, 1, 1, DecodeFailure::BranchOutsideCode);
    checkProgram("no end", {0x7e020302u}, 1, 1, DecodeFailure::NoProgramEnd);
    checkProgram("call that returns", {call, 0x7e020302u, endProgram, reserved}, 3, 3, DecodeFailure::None);
    checkProgram("call that returns to a jump", {call, 0x7e020302u, jumpBack, reserved}, 3, 3, DecodeFailure::None);
    checkProgram("reserved word after a call that returns", {call, reserved, 0x7e020302u, endProgram}, 1, 1, DecodeFailure::UnknownEncoding);
    checkProgram("last instruction is a call", {0x7e020302u, call, reserved, 0x7e020302u}, 2, 2, DecodeFailure::None, true);
    checkProgram("padding after a last call", {0x7e020302u, call, codeEnd, codeEnd}, 2, 2, DecodeFailure::None, true);
    checkProgram("nothing after a last call", {call}, 1, 1, DecodeFailure::None, true);
    const std::array loop{0x7e020302u, 0xbf85fffeu, endProgram};
    const auto branch = ShaderReference::DecodeInstruction(loop, 1);
    require(branch && ShaderReference::BranchTarget(*branch) == 0u, "a backward branch has the wrong target");
}

}

int main() {
    try {
        checkForms();
        checkPrograms();
        std::puts("shader reference instruction tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
