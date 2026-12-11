#define SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/spirv.hpp>
#undef SPV_ENABLE_UTILITY_CODE
#include "Recompiler.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace ShaderRecompiler;

namespace {

struct Instruction {
    std::uint32_t opcode = 0;
    std::vector<std::uint32_t> operands;
};

struct Module {
    std::vector<Instruction> sequence;
    std::map<std::uint32_t, Instruction> definitions;
    std::map<std::uint32_t, std::uint32_t> constants;
};

Module Parse(std::span<const std::uint32_t> words) {
    if (words.size() < 5 || words[0] != spv::MagicNumber) throw std::runtime_error("the recompiler returned no SPIR-V module");
    Module module;
    for (std::size_t offset = 5; offset < words.size();) {
        const auto count = words[offset] >> spv::WordCountShift;
        if (count == 0 || count > words.size() - offset) throw std::runtime_error("the recompiler returned a malformed SPIR-V instruction");
        const auto opcode = words[offset] & spv::OpCodeMask;
        Instruction instruction{opcode, {words.begin() + static_cast<std::ptrdiff_t>(offset + 1), words.begin() + static_cast<std::ptrdiff_t>(offset + count)}};
        bool hasResult = false;
        bool hasType = false;
        spv::HasResultAndType(static_cast<spv::Op>(opcode), &hasResult, &hasType);
        if (hasResult && hasType && count >= 3) {
            Instruction defined{opcode, {words.begin() + static_cast<std::ptrdiff_t>(offset + 3), words.begin() + static_cast<std::ptrdiff_t>(offset + count)}};
            if (opcode == spv::OpConstant && defined.operands.size() == 1) module.constants[words[offset + 2]] = defined.operands[0];
            module.definitions.emplace(words[offset + 2], std::move(defined));
        }
        module.sequence.push_back(std::move(instruction));
        offset += count;
    }
    return module;
}

bool Constant(const Module& module, std::uint32_t id, std::uint32_t value) {
    const auto found = module.constants.find(id);
    return found != module.constants.end() && found->second == value;
}

bool NanTest(const Module& module, std::uint32_t id) {
    const auto compare = module.definitions.find(id);
    if (compare == module.definitions.end() || compare->second.opcode != spv::OpUGreaterThan || compare->second.operands.size() != 2) return false;
    if (!Constant(module, compare->second.operands[1], 0x7f800000u)) return false;
    const auto magnitude = module.definitions.find(compare->second.operands[0]);
    return magnitude != module.definitions.end() && magnitude->second.opcode == spv::OpBitwiseAnd && magnitude->second.operands.size() == 2 && Constant(module, magnitude->second.operands[1], 0x7fffffffu);
}

std::uint32_t NanRepairBranches(const Module& module) {
    std::uint32_t branches = 0;
    for (std::size_t index = 0; index + 1 < module.sequence.size(); ++index) {
        const auto& merge = module.sequence[index];
        const auto& branch = module.sequence[index + 1];
        if (merge.opcode != spv::OpSelectionMerge || merge.operands.size() != 2 || merge.operands[1] != spv::SelectionControlDontFlattenMask) continue;
        if (branch.opcode == spv::OpBranchConditional && !branch.operands.empty() && NanTest(module, branch.operands[0])) ++branches;
    }
    return branches;
}

std::uint32_t DontFlattenSelections(const Module& module) {
    std::uint32_t selections = 0;
    for (const auto& instruction : module.sequence) {
        if (instruction.opcode == spv::OpSelectionMerge && instruction.operands.size() == 2 && instruction.operands[1] == spv::SelectionControlDontFlattenMask) ++selections;
    }
    return selections;
}

std::uint32_t PropagatingNanSelects(const Module& module) {
    std::uint32_t selects = 0;
    for (const auto& [id, instruction] : module.definitions) {
        if (instruction.opcode != spv::OpSelect || instruction.operands.size() != 3 || !NanTest(module, instruction.operands[0])) continue;
        if (Constant(module, instruction.operands[1], 0xffc00000u)) continue;
        const auto chain = module.definitions.find(instruction.operands[1]);
        if (chain != module.definitions.end() && (chain->second.opcode == spv::OpSelect || chain->second.opcode == spv::OpBitwiseOr)) ++selects;
    }
    return selects;
}

std::vector<std::uint32_t> Recompiled(std::span<const std::uint32_t> code, std::uint32_t waveSize = 64u) {
    const std::array<std::uint32_t, 4> userData{0x10000000u, 0x00100000u, 0x40u, 0x00027facu};
    const std::array<std::uint32_t, 2> capabilities{1u, 61u};
    const std::array<std::string_view, 1> extensions{"SPV_KHR_storage_buffer_storage_class"};
    RecompileRequest request{};
    request.shader = {ShaderStage::Compute, 0x20000u, code, 0, {}};
    request.context.waveSize = waveSize;
    request.context.userDataBaseRegister = 0;
    request.context.userData = userData;
    request.context.compute = ShaderComputeStageInfo{{waveSize, 1u, 1u}, 0u, {false, false, false}, false, 1u};
    request.target.vulkanVersion = 0x00403000u;
    request.target.spirvVersion = 0x00010600u;
    request.target.subgroupSize = 32u;
    request.target.bdaAbiVersion = 1;
    request.target.supportedCapabilities = capabilities;
    request.target.supportedExtensions = extensions;
    request.target.maxWorkgroupSize = {1024u, 1024u, 64u};
    request.target.maxWorkgroupInvocations = 1024;
    request.target.maxWorkgroupSharedMemoryBytes = 49152;
    request.layout = {0, 0, 0, 128};
    request.useCache = false;
    const auto result = Recompile(request);
    const auto& words = result.spirv.Words();
    return {words.begin(), words.end()};
}

alignas(256) constexpr std::array<std::uint32_t, 10> Chain{
    0x34020084u, 0xe0381000u, 0x80000401u, 0xbf8c3f70u,
    0x10100b04u, 0xd54b0008u, 0x041c0d08u,
    0xe0701000u, 0x80000801u, 0xbf810000u,
};

// v_add_f32 v8, v4, v5; v_add_f32 v8, v8, v6; v_sub_f32 v8, v8, v7 between Chain's load and store.
// At wave32 each invocation holds one lane, so the three repairs form one NaN-guarded region.
alignas(256) constexpr std::array<std::uint32_t, 10> Sums{
    0x34020084u, 0xe0381000u, 0x80000401u, 0xbf8c3f70u,
    0x06100b04u, 0x06100d08u, 0x08100f08u,
    0xe0701000u, 0x80000801u, 0xbf810000u,
};

int RegionTest(bool branchless) {
    const auto module = Parse(Recompiled(Sums, 32u));
    const auto selections = DontFlattenSelections(module);
    const auto repairs = NanRepairBranches(module);
    const auto selects = PropagatingNanSelects(module);
    bool passed = true;
    if (branchless) {
        if (selections != 0u) {
            std::printf("FAIL: %u DontFlatten selections remain in a region of three f32 repairs with the select form switched on\n", selections);
            passed = false;
        }
        if (selects < 3u) {
            std::printf("FAIL: %u NaN repairs select a propagated source NaN, expected one for each of the three operations\n", selects);
            passed = false;
        }
    } else if (selections <= repairs) {
        std::printf("FAIL: no region branch (%u DontFlatten selections, %u of them single repairs); three f32 repairs at wave32 should form a NaN-guarded region\n", selections, repairs);
        passed = false;
    }
    if (passed) std::printf("PASS: %s region (%u DontFlatten selections, %u single repair branches, %u propagating selects)\n", branchless ? "select-form" : "speculated", selections, repairs, selects);
    return passed ? 0 : 1;
}

}

int main(int argc, char** argv) {
    try {
        bool branchless = false;
        bool region = false;
        for (int index = 1; index < argc; ++index) {
            branchless = branchless || std::string_view(argv[index]) == "branchless";
            region = region || std::string_view(argv[index]) == "region";
        }
        if (region) return RegionTest(branchless);
        const auto module = Parse(Recompiled(Chain));
        const auto branches = NanRepairBranches(module);
        const auto selects = PropagatingNanSelects(module);
        bool passed = true;
        // The repair of a single f32 operation is always the select form (upstream #28820);
        // APS5_BRANCHLESS_NAN_REPAIR only changes NaN-guarded regions.
        if (branches != 0u) {
            std::printf("FAIL: %u NaN repairs of v_mul_f32 and v_fma_f32 still branch\n", branches);
            passed = false;
        }
        if (selects < 2u) {
            std::printf("FAIL: %u NaN repairs select a propagated source NaN, expected one for v_mul_f32 and one for v_fma_f32\n", selects);
            passed = false;
        }
        if (passed) std::printf("PASS: select-form NaN repair%s (%u branches, %u propagating selects)\n", branchless ? " with the region switch on" : "", branches, selects);
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
