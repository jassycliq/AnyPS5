#include "SpirvBackend/SpirvModule.hpp"
#include "SpirvBackend/SpirvSpecialization.hpp"
#include "Recompiler.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iterator>
#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/NonSemanticDebugPrintf.h>
#include <spirv/unified1/OpenCLDebugInfo100.h>
#include <spirv/unified1/spirv.hpp>
#include <utility>
#include <vector>

using namespace ShaderRecompiler;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", what);
        ++failures;
    }
}

std::map<std::uint32_t, std::size_t> opcodeCounts(const std::vector<std::uint32_t>& words) {
    std::map<std::uint32_t, std::size_t> counts;
    std::size_t offset = 5;
    while (offset < words.size()) {
        const auto header = words[offset];
        const auto wordCount = header >> spv::WordCountShift;
        if (wordCount == 0 || offset + wordCount > words.size()) {
            return counts;
        }
        ++counts[header & 0xffffu];
        offset += wordCount;
    }
    return counts;
}

std::size_t declared(const SpirvModule& module, std::uint32_t opcode) {
    const auto counts = opcodeCounts(module.Finalize());
    const auto found = counts.find(opcode);
    return found == counts.end() ? 0 : found->second;
}

void testRepeatedTypesShareOneId() {
    SpirvModule module;
    const auto first = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto second = module.Type(spv::OpTypeInt, 32u, 0u);
    check(first == second, "a repeated OpTypeInt 32 0 returned a different id");
    check(declared(module, spv::OpTypeInt) == 1, "a repeated OpTypeInt 32 0 was declared more than once");
    check(module.Type(spv::OpTypeVoid) == module.Type(spv::OpTypeVoid), "a repeated OpTypeVoid returned a different id");
    check(declared(module, spv::OpTypeVoid) == 1, "OpTypeVoid was not declared exactly once");
    check(module.Type(spv::OpTypeBool) == module.Type(spv::OpTypeBool), "a repeated OpTypeBool returned a different id");
    check(module.Type(spv::OpTypeFloat, 32u) == module.Type(spv::OpTypeFloat, 32u), "a repeated OpTypeFloat 32 returned a different id");
    check(declared(module, spv::OpTypeFloat) == 1, "OpTypeFloat was not declared exactly once");
}

void testOperandShapesDoNotCollide() {
    SpirvModule module;
    const auto oneWord = module.Type(spv::OpTypeInt, 32u);
    const auto twoWords = module.Type(spv::OpTypeInt, 32u, 0u);
    check(oneWord != twoWords, "OpTypeInt with one operand collided with OpTypeInt with two");
    check(declared(module, spv::OpTypeInt) == 2, "the two OpTypeInt shapes were not both declared");
    const auto voidType = module.Type(spv::OpTypeVoid);
    const auto boolType = module.Type(spv::OpTypeBool);
    check(voidType != boolType, "OpTypeVoid collided with OpTypeBool");
    check(module.Type(spv::OpTypeInt, 32u, 0u) != module.Type(spv::OpTypeInt, 32u, 1u), "unsigned and signed OpTypeInt 32 collided");
    check(module.Type(spv::OpTypeInt, 32u, 0u) != module.Type(spv::OpTypeInt, 64u, 0u), "OpTypeInt 32 collided with OpTypeInt 64");
    check(module.Type(spv::OpTypeFloat, 32u) != module.Type(spv::OpTypeFloat, 64u), "OpTypeFloat 32 collided with OpTypeFloat 64");
}

void testOperandKindsAgree() {
    SpirvModule module;
    const auto fromUnsigned = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto fromSigned = module.Type(spv::OpTypeInt, static_cast<std::int32_t>(32), static_cast<std::int32_t>(0));
    check(fromUnsigned == fromSigned, "OpTypeInt disagreed between unsigned and signed operands");
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto fromEnum = module.Type(spv::OpTypePointer, spv::StorageClassFunction, typeU32);
    const auto fromWord = module.Type(spv::OpTypePointer, static_cast<std::uint32_t>(spv::StorageClassFunction), typeU32);
    check(fromEnum == fromWord, "OpTypePointer disagreed between enum and integer operands");
    check(fromEnum == module.Type(spv::OpTypePointer, spv::StorageClassFunction, typeU32), "a repeated enum-operand OpTypePointer returned a different id");
    check(declared(module, spv::OpTypePointer) == 1, "OpTypePointer was not declared exactly once");
}

void testDecoratedTypesStayDistinct() {
    SpirvModule module;
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto plain = module.Type(spv::OpTypeRuntimeArray, typeU32);
    const auto decorated = module.DecoratedType(spv::OpTypeRuntimeArray, {{spv::OpDecorate, {spv::DecorationArrayStride, 4u}}}, typeU32);
    check(plain != decorated, "a plain OpTypeRuntimeArray collided with the decorated one");
    check(decorated == module.DecoratedType(spv::OpTypeRuntimeArray, {{spv::OpDecorate, {spv::DecorationArrayStride, 4u}}}, typeU32), "a repeated decorated type returned a different id");
    check(declared(module, spv::OpTypeRuntimeArray) == 2, "the plain and decorated OpTypeRuntimeArray were not both declared");
}

void testConstantsShareOneId() {
    SpirvModule module;
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto typeBool = module.Type(spv::OpTypeBool);
    check(module.Constant(spv::OpConstant, typeU32, 0u) == module.Constant(spv::OpConstant, typeU32, 0u), "a repeated OpConstant 0 returned a different id");
    check(module.Constant(spv::OpConstant, typeU32, 0u) != module.Constant(spv::OpConstant, typeU32, 1u), "OpConstant 0 collided with OpConstant 1");
    check(module.Constant(spv::OpConstant, typeU32, 1000u) != module.Constant(spv::OpConstant, typeU32, 0u), "OpConstant 1000 collided with OpConstant 0");
    check(module.Constant(spv::OpConstantTrue, typeBool) == module.Constant(spv::OpConstantTrue, typeBool), "a repeated OpConstantTrue returned a different id");
    check(module.Constant(spv::OpConstantTrue, typeBool) != module.Constant(spv::OpConstantFalse, typeBool), "OpConstantTrue collided with OpConstantFalse");
    check(declared(module, spv::OpConstant) == 3, "OpConstant was not declared once per distinct value");
    check(declared(module, spv::OpConstantTrue) == 1, "OpConstantTrue was not declared exactly once");
    const auto signedId = module.Constant(spv::OpConstant, module.Type(spv::OpTypeInt, 32u, 1u), static_cast<std::uint32_t>(-1));
    check(signedId != 0, "a signed OpConstant produced a zero id");
}

void testOperandFreeConstantsShareOneId() {
    SpirvModule module;
    const auto typeBool = module.Type(spv::OpTypeBool);
    const auto typeVoid = module.Type(spv::OpTypeVoid);
    check(module.Constant(spv::OpConstantTrue, typeBool) == module.Constant(spv::OpConstantTrue, typeBool), "a repeated OpConstantTrue returned a different id");
    check(module.Constant(spv::OpConstantTrue, typeBool) != module.Constant(spv::OpConstantFalse, typeBool), "OpConstantTrue collided with OpConstantFalse");
    check(module.Constant(spv::OpConstantTrue, typeVoid) != module.Constant(spv::OpConstantTrue, typeBool), "OpConstantTrue of different types collided");
    check(declared(module, spv::OpConstantTrue) == 2, "OpConstantTrue was not declared once per type");
    check(declared(module, spv::OpConstantFalse) == 1, "OpConstantFalse was not declared exactly once");
    check(module.Type(spv::OpTypeVoid) == typeVoid, "a repeated operand-free type returned a different id");
}

void testIdsSurviveInterleavedAllocation() {
    SpirvModule module;
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto constant = module.Constant(spv::OpConstant, typeU32, 4u);
    for (int i = 0; i < 8; ++i) {
        check(module.AllocateId() != 0, "AllocateId returned zero");
        check(module.Type(spv::OpTypeInt, 32u, 0u) == typeU32, "a memoized type changed id after AllocateId");
        check(module.Constant(spv::OpConstant, typeU32, 4u) == constant, "a memoized constant changed id after AllocateId");
    }
}

void testModulesAreIndependent() {
    SpirvModule first;
    SpirvModule second;
    const auto firstId = first.Type(spv::OpTypeInt, 32u, 0u);
    const auto secondId = second.Type(spv::OpTypeInt, 32u, 0u);
    check(firstId == 1, "the first id of a fresh module was not 1");
    check(secondId == 1, "a second module did not start its ids from 1");
    first.Type(spv::OpTypeVoid);
    check(second.Type(spv::OpTypeInt, 32u, 0u) == secondId, "a second module's ids moved when the first module was used");
}

void testIdsStayUniqueBeyondCacheCapacity() {
    SpirvModule module;
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    std::vector<std::uint32_t> ids;
    ids.reserve(4096);
    for (std::uint32_t value = 0; value < 4096; ++value) {
        ids.push_back(module.Constant(spv::OpConstant, typeU32, value));
    }
    const std::set<std::uint32_t> distinct(ids.begin(), ids.end());
    check(distinct.size() == ids.size(), "distinct constants shared an id once the cache was overrun");
    for (std::uint32_t value = 0; value < 4096; ++value) {
        if (module.Constant(spv::OpConstant, typeU32, value) != ids[value]) {
            std::fprintf(stderr, "constant %u changed id after the cache was overrun\n", value);
            ++failures;
            break;
        }
    }
    std::uint32_t largest = 0;
    for (const auto id : distinct) {
        largest = largest < id ? id : largest;
    }
    const auto first = ids.front();
    check(largest - first + 1 == distinct.size(), "the constant ids were not contiguous, so some were never declared");
    check(first > typeU32, "a constant was numbered before the type it uses");
}

void testSelectTreeOverSpecializedFormatFolds() {
    constexpr std::uint32_t Entries = 78u;
    const auto entry = [](std::uint32_t index) { return index < Entries ? 0x100u + (index / 2u) * 7u : 0u; };
    for (std::uint32_t format = 0; format < 128u; ++format) {
        SpirvModule module;
        module.EmitCapability(spv::CapabilityShader);
        const auto typeVoid = module.Type(spv::OpTypeVoid);
        const auto typeBool = module.Type(spv::OpTypeBool);
        const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
        const auto zero = module.Constant(spv::OpConstant, typeU32, 0u);
        const auto word3 = module.Constant(spv::OpConstant, typeU32, (format << 12u) | 0xfacu);
        const auto typePrivatePtr = module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeU32);
        const auto typeFunction = module.Type(spv::OpTypeFunction, typeVoid);
        const auto output = module.DefineGlobalVariable(typePrivatePtr, spv::StorageClassPrivate);
        const auto mainId = module.AllocateId();
        module.AddFunction(spv::OpFunction, typeVoid, mainId, spv::FunctionControlMaskNone, typeFunction);
        module.AddFunction(spv::OpLabel, module.AllocateId());
        const auto field = module.AllocateId();
        module.AddFunction(spv::OpBitFieldUExtract, typeU32, field, word3, module.Constant(spv::OpConstant, typeU32, 12u), module.Constant(spv::OpConstant, typeU32, 7u));
        std::vector<std::uint32_t> odd;
        for (std::uint32_t span = 1u; span < Entries; span <<= 1u) {
            const auto masked = module.AllocateId();
            module.AddFunction(spv::OpBitwiseAnd, typeU32, masked, field, module.Constant(spv::OpConstant, typeU32, span));
            const auto set = module.AllocateId();
            module.AddFunction(spv::OpINotEqual, typeBool, set, masked, zero);
            odd.push_back(set);
        }
        std::vector<std::uint32_t> values;
        for (std::uint32_t index = 0; index < (1u << odd.size()); ++index) values.push_back(module.Constant(spv::OpConstant, typeU32, entry(index)));
        for (const auto condition : odd) {
            std::vector<std::uint32_t> halves;
            for (std::size_t pair = 0; pair < values.size(); pair += 2u) {
                if (values[pair] == values[pair + 1u]) {
                    halves.push_back(values[pair]);
                    continue;
                }
                const auto chosen = module.AllocateId();
                module.AddFunction(spv::OpSelect, typeU32, chosen, condition, values[pair + 1u], values[pair]);
                halves.push_back(chosen);
            }
            values = std::move(halves);
        }
        module.AddFunction(spv::OpStore, output, values.front());
        module.AddFunction(spv::OpReturn);
        module.AddFunction(spv::OpFunctionEnd);
        const auto folded = ShaderRecompiler::SpecializeSpirv(module.Finalize());
        const auto counts = opcodeCounts(folded);
        check(!counts.contains(spv::OpSelect), "a select tree over a specialized buffer format kept an OpSelect");
        check(!counts.contains(spv::OpBitFieldUExtract), "a specialized buffer format field was not folded");
        std::map<std::uint32_t, std::uint32_t> constants;
        std::uint32_t stored = 0;
        for (std::size_t cursor = 5; cursor < folded.size(); cursor += folded[cursor] >> 16u) {
            if ((folded[cursor] >> 16u) == 0u) break;
            if ((folded[cursor] & 0xffffu) == spv::OpConstant && (folded[cursor] >> 16u) == 4u) constants[folded[cursor + 2u]] = folded[cursor + 3u];
            if ((folded[cursor] & 0xffffu) == spv::OpStore && folded[cursor + 1u] == output) stored = folded[cursor + 2u];
        }
        check(constants.contains(stored) && constants.at(stored) == entry(format), "a select tree over a specialized buffer format folded to the wrong entry");
    }
}

void testEmittedWordsAreStable() {
    SpirvModule module;
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    for (int i = 0; i < 32; ++i) {
        module.Type(spv::OpTypeVector, typeU32, 4u);
        module.Type(spv::OpTypePointer, spv::StorageClassFunction, typeU32);
        module.Constant(spv::OpConstant, typeU32, static_cast<std::uint32_t>(i % 8));
        module.AddFunction(spv::OpNop);
    }
    const auto words = module.Finalize();
    check(!words.empty(), "Finalize produced no words");
    const auto counts = opcodeCounts(words);
    check(counts.at(spv::OpTypeVector) == 1, "OpTypeVector was declared more than once");
    check(counts.at(spv::OpTypePointer) == 1, "OpTypePointer was declared more than once");
    check(counts.at(spv::OpConstant) == 8, "OpConstant was not declared once per distinct value");
    check(counts.at(spv::OpNop) == 32, "the function body lost instructions");
}

}

void testStructExtractsAreNotShuffled() {
    const auto op = [](std::uint32_t count, spv::Op code) { return (count << 16u) | static_cast<std::uint32_t>(code); };
    for (const bool vectorSource : {false, true}) {
        const std::vector<std::uint32_t> words{
            spv::MagicNumber, 0x00010300u, 0u, 20u, 0u,
            op(2, spv::OpCapability), spv::CapabilityShader,
            op(3, spv::OpMemoryModel), spv::AddressingModelLogical, spv::MemoryModelGLSL450,
            op(6, spv::OpEntryPoint), spv::ExecutionModelGLCompute, 10u, 0x6e69616du, 0u, 9u,
            op(6, spv::OpExecutionMode), 10u, spv::ExecutionModeLocalSize, 1u, 1u, 1u,
            op(2, spv::OpTypeVoid), 1u,
            op(4, spv::OpTypeInt), 2u, 32u, 0u,
            vectorSource ? op(4, spv::OpTypeVector) : op(4, spv::OpTypeStruct), 3u, 2u, 2u,
            op(4, spv::OpTypeVector), 4u, 2u, 4u,
            op(4, spv::OpTypePointer), 5u, spv::StorageClassPrivate, 4u,
            op(3, spv::OpTypeFunction), 6u, 1u,
            op(4, spv::OpConstant), 2u, 7u, 1u,
            op(4, spv::OpConstant), 2u, 8u, 2u,
            op(4, spv::OpVariable), 5u, 9u, spv::StorageClassPrivate,
            op(5, spv::OpFunction), 1u, 10u, 0u, 6u,
            op(2, spv::OpLabel), 11u,
            op(5, spv::OpCompositeConstruct), 3u, 12u, 7u, 8u,
            op(5, spv::OpCompositeExtract), 2u, 13u, 12u, 0u,
            op(5, spv::OpCompositeExtract), 2u, 14u, 12u, 1u,
            op(7, spv::OpCompositeConstruct), 4u, 15u, 13u, 14u, 13u, 13u,
            op(3, spv::OpStore), 9u, 15u,
            op(1, spv::OpReturn),
            op(1, spv::OpFunctionEnd),
        };
        const auto specialized = ShaderRecompiler::SpecializeSpirv(words);
        bool shuffled = false;
        for (std::size_t cursor = 5; cursor < specialized.size(); cursor += specialized[cursor] >> 16u) {
            if ((specialized[cursor] >> 16u) == 0u) break;
            if ((specialized[cursor] & 0xffffu) == spv::OpVectorShuffle) shuffled = true;
        }
        check(shuffled == vectorSource, vectorSource ? "extracts of one vector were not folded into a shuffle" : "extracts of a struct were folded into a vector shuffle");
    }
}

std::vector<std::uint32_t> foldedSwitchModule(std::uint32_t deadSum, std::array<std::uint32_t, 3> localSize) {
    const auto op = [](std::uint32_t count, spv::Op code) { return (count << 16u) | static_cast<std::uint32_t>(code); };
    return {
        spv::MagicNumber, 0x00010300u, 0u, 40u, 0u,
        op(2, spv::OpCapability), spv::CapabilityShader,
        op(3, spv::OpMemoryModel), spv::AddressingModelLogical, spv::MemoryModelGLSL450,
        op(6, spv::OpEntryPoint), spv::ExecutionModelGLCompute, 11u, 0x6e69616du, 0u, 10u,
        op(6, spv::OpExecutionMode), 11u, spv::ExecutionModeLocalSize, localSize[0], localSize[1], localSize[2],
        op(2, spv::OpTypeVoid), 1u,
        op(4, spv::OpTypeInt), 2u, 32u, 0u,
        op(4, spv::OpTypePointer), 4u, spv::StorageClassPrivate, 2u,
        op(3, spv::OpTypeFunction), 5u, 1u,
        op(4, spv::OpConstant), 2u, 6u, 2u,
        op(4, spv::OpConstant), 2u, 7u, 10u,
        op(4, spv::OpConstant), 2u, 8u, 20u,
        op(4, spv::OpVariable), 4u, 10u, spv::StorageClassPrivate,
        op(5, spv::OpFunction), 1u, 11u, 0u, 5u,
        op(2, spv::OpLabel), 12u,
        op(5, spv::OpIAdd), 2u, deadSum, 6u, 7u,
        op(5, spv::OpIMul), 2u, 14u, deadSum, 7u,
        op(3, spv::OpSelectionMerge), 20u, spv::SelectionControlMaskNone,
        op(7, spv::OpSwitch), 6u, 15u, 1u, 16u, 2u, 17u,
        op(2, spv::OpLabel), 15u,
        op(3, spv::OpStore), 10u, 7u,
        op(2, spv::OpBranch), 20u,
        op(2, spv::OpLabel), 16u,
        op(3, spv::OpStore), 10u, 8u,
        op(2, spv::OpBranch), 20u,
        op(2, spv::OpLabel), 17u,
        op(3, spv::OpStore), 10u, 14u,
        op(2, spv::OpBranch), 20u,
        op(2, spv::OpLabel), 20u,
        op(1, spv::OpReturn),
        op(1, spv::OpFunctionEnd),
    };
}

bool switchedOn(const char* name) {
    const char* text = std::getenv(name);
    return text == nullptr || std::string_view(text) != "0";
}

void checkFoldedSwitch(const std::vector<std::uint32_t>& words, std::uint32_t deadSum, const char* what) {
    const auto specialized = ShaderRecompiler::SpecializeSpirv(words);
    const auto counts = opcodeCounts(specialized);
    std::set<std::uint32_t> constants;
    bool storesFolded = false;
    for (std::size_t cursor = 5; cursor < specialized.size(); cursor += specialized[cursor] >> 16u) {
        if ((specialized[cursor] >> 16u) == 0u) break;
        const auto opcode = specialized[cursor] & 0xffffu;
        if (opcode == spv::OpConstant) constants.insert(specialized[cursor + 2u]);
        if (opcode == spv::OpStore && specialized[cursor + 2u] == 14u) storesFolded = true;
    }
    const std::string context = std::string(" (") + what + ")";
    check(!counts.contains(spv::OpUnreachable), ("blocks the folded switch left unreachable were kept" + context).c_str());
    if (switchedOn("APS5_SPIRV_CFG_CLEANUP")) {
        check(counts.at(spv::OpLabel) == 1u, ("the three live blocks of the specialized function were not merged into one" + context).c_str());
    } else {
        check(counts.at(spv::OpLabel) == 3u, ("the specialized function does not have exactly its three live blocks" + context).c_str());
    }
    check(storesFolded && constants.contains(14u), ("the folded product the live case stores is missing" + context).c_str());
    check(!constants.contains(deadSum), ("a folded constant without uses was kept" + context).c_str());
}

void testFoldingLeavesNoDeadBlocksOrConstants() {
    checkFoldedSwitch(foldedSwitchModule(13u, {1u, 1u, 1u}), 13u, "no literal names a dead id");
    checkFoldedSwitch(foldedSwitchModule(32u, {15u, 16u, 1u}), 32u, "the OpTypeInt width and the LocalSize literals equal the dead ids");
}

void testIdsBeyondTheBoundAreRejected() {
    auto words = foldedSwitchModule(13u, {1u, 1u, 1u});
    words[3] = 12u;
    bool rejected = false;
    try {
        static_cast<void>(ShaderRecompiler::SpecializeSpirv(words));
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "a module whose ids reach its bound was specialized");
}

void testPrivateCompositeTableLoadFolding() {
    for (const auto storageClass : {spv::StorageClassPrivate, spv::StorageClassFunction}) {
        for (const auto accessOp : {spv::OpAccessChain, spv::OpInBoundsAccessChain}) {
            const auto build = [&](bool dynamicIndex, bool storeThroughChain) {
                SpirvModule module;
                module.EmitCapability(spv::CapabilityShader);
                const auto typeVoid = module.Type(spv::OpTypeVoid);
                const auto typeBool = module.Type(spv::OpTypeBool);
                const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
                const auto falseVal = module.Constant(spv::OpConstantFalse, typeBool);
                const auto zero = module.Constant(spv::OpConstant, typeU32, 0u);
                const auto one = module.Constant(spv::OpConstant, typeU32, 1u);
                const auto three = module.Constant(spv::OpConstant, typeU32, 3u);
                const auto sixteen = module.Constant(spv::OpConstant, typeU32, 16u);
                const auto twenty = module.Constant(spv::OpConstant, typeU32, 20u);
                const auto thirty = module.Constant(spv::OpConstant, typeU32, 30u);
                const auto typeArray = module.Type(spv::OpTypeArray, typeU32, three);
                const auto initial = module.Constant(spv::OpConstantComposite, typeArray, std::vector<std::uint32_t>{sixteen, twenty, thirty});
                const auto typeInputPtr = module.Type(spv::OpTypePointer, spv::StorageClassInput, typeU32);
                const auto typeTablePtr = module.Type(spv::OpTypePointer, storageClass, typeArray);
                const auto typeElementPtr = module.Type(spv::OpTypePointer, storageClass, typeU32);
                const auto typePrivatePtr = module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeU32);
                const auto typeFunction = module.Type(spv::OpTypeFunction, typeVoid);
                const auto input = module.DefineGlobalVariable(typeInputPtr, spv::StorageClassInput);
                const auto table = storageClass == spv::StorageClassPrivate
                    ? module.DefineInitializedGlobalVariable(typeTablePtr, spv::StorageClassPrivate, initial)
                    : module.AllocateId();
                const auto output = module.DefineGlobalVariable(typePrivatePtr, spv::StorageClassPrivate);
                const auto mainId = module.AllocateId();
                const auto lane = module.AllocateId();
                const auto rawCond = module.AllocateId();
                const auto cond = module.AllocateId();
                const auto baseIndex = module.AllocateId();
                const auto index = module.AllocateId();
                const auto element = module.AllocateId();
                const auto loaded = module.AllocateId();
                const auto sum = module.AllocateId();
                module.AddFunction(spv::OpFunction, typeVoid, mainId, spv::FunctionControlMaskNone, typeFunction);
                module.AddFunction(spv::OpLabel, module.AllocateId());
                if (storageClass == spv::StorageClassFunction) module.AddFunction(spv::OpVariable, typeTablePtr, table, spv::StorageClassFunction, initial);
                module.AddFunction(spv::OpLoad, typeU32, lane, input);
                if (storeThroughChain) {
                    const auto writePtr = module.AllocateId();
                    module.AddFunction(accessOp, typeElementPtr, writePtr, table, zero);
                    module.AddFunction(spv::OpStore, writePtr, lane);
                }
                module.AddFunction(spv::OpUGreaterThan, typeBool, rawCond, lane, zero);
                module.AddFunction(spv::OpLogicalOr, typeBool, cond, rawCond, falseVal);
                module.AddFunction(spv::OpIAdd, typeU32, baseIndex, one, one);
                module.AddFunction(spv::OpSelect, typeU32, index, cond, baseIndex, baseIndex);
                module.AddFunction(accessOp, typeElementPtr, element, table, dynamicIndex ? lane : index);
                module.AddFunction(spv::OpLoad, typeU32, loaded, element);
                module.AddFunction(spv::OpIAdd, typeU32, sum, lane, loaded);
                module.AddFunction(spv::OpStore, output, sum);
                module.AddFunction(spv::OpReturn);
                module.AddFunction(spv::OpFunctionEnd);
                return std::pair{ShaderRecompiler::SpecializeSpirv(module.Finalize()), thirty};
            };
            const auto [folded, expectedConstant] = build(false, false);
            const auto foldedCounts = opcodeCounts(folded);
            check(!foldedCounts.contains(accessOp), "a constant-index composite table access chain was not removed");
            check(!foldedCounts.contains(spv::OpLogicalOr), "a right-false OpLogicalOr was not simplified");
            check(!foldedCounts.contains(spv::OpSelect), "an identical-arm OpSelect was not simplified");
            check(foldedCounts.contains(spv::OpLoad) && foldedCounts.at(spv::OpLoad) == 1u, "a constant-index composite table load was not folded");
            bool addedThirty = false;
            for (std::size_t cursor = 5; cursor < folded.size(); cursor += folded[cursor] >> 16u) {
                if ((folded[cursor] >> 16u) == 0u) break;
                if ((folded[cursor] & 0xffffu) == spv::OpIAdd && folded[cursor + 4u] == expectedConstant) addedThirty = true;
            }
            check(addedThirty, "a constant-index composite table load did not fold to its element constant");

            const auto [dynamic, unusedDynamic] = build(true, false);
            static_cast<void>(unusedDynamic);
            const auto dynamicCounts = opcodeCounts(dynamic);
            check(dynamicCounts.contains(accessOp) && dynamicCounts.at(accessOp) == 1u, "a dynamic-index composite table access chain was removed");
            check(dynamicCounts.contains(spv::OpLoad) && dynamicCounts.at(spv::OpLoad) == 2u, "a dynamic-index composite table load was folded");

            const auto [mutated, unusedMutated] = build(false, true);
            static_cast<void>(unusedMutated);
            const auto mutatedCounts = opcodeCounts(mutated);
            check(mutatedCounts.contains(accessOp) && mutatedCounts.at(accessOp) == 2u, "a mutated composite table access chain was removed");
            check(mutatedCounts.contains(spv::OpLoad) && mutatedCounts.at(spv::OpLoad) == 2u, "a mutated composite table load was folded despite a store through an access chain");
        }
    }
}

void testBlockBallotsOfOnePredicateShareOneBallot() {
    SpirvModule module;
    const auto typeBool = module.Type(spv::OpTypeBool);
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto typeBallot = module.Type(spv::OpTypeVector, typeU32, 4u);
    const auto typeVoid = module.Type(spv::OpTypeVoid);
    const auto typeFunction = module.Type(spv::OpTypeFunction, typeVoid);
    const auto scope = module.Constant(spv::OpConstant, typeU32, static_cast<std::uint32_t>(spv::ScopeSubgroup));
    const auto truth = module.Constant(spv::OpConstantTrue, typeBool);
    const auto other = module.Constant(spv::OpConstantFalse, typeBool);
    const auto helper = module.AllocateId();
    const auto main = module.AllocateId();
    const auto first = module.AllocateId();
    const auto repeated = module.AllocateId();
    const auto distinct = module.AllocateId();
    const auto inHelper = module.AllocateId();
    const auto afterHelper = module.AllocateId();
    const auto afterCall = module.AllocateId();
    const auto afterLabel = module.AllocateId();
    const auto next = module.AllocateId();
    module.AddFunction(spv::OpFunction, typeVoid, main, spv::FunctionControlMaskNone, typeFunction);
    module.AddFunction(spv::OpLabel, module.AllocateId());
    module.AddSubgroupBallot(typeBallot, first, scope, truth);
    module.AddSubgroupBallot(typeBallot, repeated, scope, truth);
    module.AddSubgroupBallot(typeBallot, distinct, scope, other);
    module.BeginHelperFunction();
    module.AddFunction(spv::OpFunction, typeVoid, helper, spv::FunctionControlMaskNone, typeFunction);
    module.AddFunction(spv::OpLabel, module.AllocateId());
    module.AddSubgroupBallot(typeBallot, inHelper, scope, truth);
    module.AddFunction(spv::OpReturn);
    module.AddFunction(spv::OpFunctionEnd);
    module.EndHelperFunction();
    module.AddSubgroupBallot(typeBallot, afterHelper, scope, truth);
    module.AddFunction(spv::OpFunctionCall, typeVoid, module.AllocateId(), helper);
    module.AddSubgroupBallot(typeBallot, afterCall, scope, truth);
    module.AddFunction(spv::OpBranch, next);
    module.AddFunction(spv::OpLabel, next);
    module.AddSubgroupBallot(typeBallot, afterLabel, scope, truth);
    module.AddFunction(spv::OpReturn);
    module.AddFunction(spv::OpFunctionEnd);
    const auto words = module.Finalize();
    std::map<std::uint32_t, std::uint32_t> ballotSources;
    std::map<std::uint32_t, std::uint32_t> copySources;
    for (std::size_t offset = 5; offset < words.size(); offset += words[offset] >> spv::WordCountShift) {
        if ((words[offset] >> spv::WordCountShift) == 0u) break;
        const auto opcode = words[offset] & 0xffffu;
        if (opcode == spv::OpGroupNonUniformBallot) ballotSources[words[offset + 2u]] = words[offset + 4u];
        if (opcode == spv::OpCopyObject) copySources[words[offset + 2u]] = words[offset + 3u];
    }
    check(ballotSources.size() == 5u, "a block did not ballot each predicate exactly once");
    check(copySources.size() == 2u && copySources.contains(repeated) && copySources.contains(afterHelper), "a repeated ballot in one block was not a copy of the first");
    check(copySources[repeated] == first && copySources[afterHelper] == first, "a repeated ballot did not copy the block's first ballot");
    check(ballotSources[distinct] == other, "a ballot of another predicate was reused");
    check(ballotSources.contains(inHelper), "a helper function reused a ballot of the function it interrupted");
    check(ballotSources.contains(afterCall), "a ballot after a function call reused one from before the call");
    check(ballotSources.contains(afterLabel), "a ballot in a later block reused one from an earlier block");
}

void testInternedSpirvSharesEqualWords() {
    const std::vector<std::uint32_t> words{spv::MagicNumber, 0x00010400u, 0u, 7u, 0u, (2u << 16u) | spv::OpCapability, spv::CapabilityShader};
    auto changed = words;
    changed.back() = spv::CapabilityInt64;
    const auto first = InternSpirv(words);
    const auto second = InternSpirv(words);
    const auto other = InternSpirv(changed);
    check(std::ranges::equal(first.Words(), words) && std::ranges::equal(other.Words(), changed), "interned SPIR-V changed its words");
    check(first.data() == second.data(), "two equal specialized modules kept separate copies of their words");
    check(first.data() != other.data(), "different SPIR-V was interned into one copy");
    auto edited = second;
    edited[6] = spv::CapabilityFloat64;
    const auto again = InternSpirv(words);
    check(edited[6] == spv::CapabilityFloat64 && first[6] == spv::CapabilityShader && again.data() == first.data(), "a write to one holder of interned SPIR-V changed the others");
}

void testInternedSpirvReleasesUnusedWords() {
    const std::vector<std::uint32_t> words{spv::MagicNumber, 0x00010400u, 0u, 7u, 0u, (2u << 16u) | spv::OpCapability, spv::CapabilityGeometry};
    SharedSpirv::Weak released;
    {
        const auto first = InternSpirv(words);
        const auto second = InternSpirv(words);
        check(first.data() == second.data(), "two equal specialized modules kept separate copies of their words");
        released = first.Weaken();
    }
    check(released.Expired(), "the SPIR-V interning table kept words no holder uses");
    const auto again = InternSpirv(words);
    check(std::ranges::equal(again.Words(), words) && released.Lock().empty(), "SPIR-V interned again after its release changed its words");
}

std::vector<std::uint32_t> foldedBitcasts(bool separateBlocks, bool differentInput, bool differentType, std::uint32_t nanOpcode, std::uint32_t decorationMask = 0u) {
    SpirvModule module;
    module.EmitCapability(spv::CapabilityShader);
    module.AddMemoryModel(spv::AddressingModelLogical, spv::MemoryModelGLSL450);
    const auto voidType = module.Type(spv::OpTypeVoid);
    const auto boolType = module.Type(spv::OpTypeBool);
    const auto wordType = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto floatType = module.Type(spv::OpTypeFloat, 32u);
    const auto otherType = differentType ? module.Type(spv::OpTypeInt, 32u, 1u) : floatType;
    const auto vectorType = module.Type(spv::OpTypeVector, wordType, 3u);
    const auto input = module.DefineGlobalVariable(module.Type(spv::OpTypePointer, spv::StorageClassInput, vectorType), spv::StorageClassInput);
    module.AddAnnotation(spv::OpDecorate, input, spv::DecorationBuiltIn, spv::BuiltInGlobalInvocationId);
    const auto firstOutputType = nanOpcode != 0u ? boolType : floatType;
    const auto secondOutputType = nanOpcode != 0u ? boolType : otherType;
    const std::array outputs{
        module.DefineGlobalVariable(module.Type(spv::OpTypePointer, spv::StorageClassPrivate, firstOutputType), spv::StorageClassPrivate),
        module.DefineGlobalVariable(module.Type(spv::OpTypePointer, spv::StorageClassPrivate, secondOutputType), spv::StorageClassPrivate)};
    const auto mainId = module.AllocateId();
    const auto functionType = module.Type(spv::OpTypeFunction, voidType);
    const auto zero = module.Constant(spv::OpConstant, wordType, 0u);
    const auto trueValue = module.Constant(spv::OpConstantTrue, boolType);
    module.EmitEntryPoint(spv::ExecutionModelGLCompute, mainId, "main", {input});
    module.AddExecutionMode(mainId, spv::ExecutionModeLocalSize, 1u, 1u, 1u);
    module.AddFunction(spv::OpFunction, voidType, mainId, spv::FunctionControlMaskNone, functionType);
    module.AddFunction(spv::OpLabel, module.AllocateId());
    const auto loaded = module.AllocateId();
    const auto first = module.AllocateId();
    const auto second = module.AllocateId();
    const auto alias = module.AllocateId();
    module.AddFunction(spv::OpLoad, vectorType, loaded, input);
    module.AddFunction(spv::OpCompositeExtract, wordType, first, loaded, 0u);
    module.AddFunction(spv::OpCompositeExtract, wordType, second, loaded, 1u);
    module.AddFunction(spv::OpSelect, wordType, alias, trueValue, first, second);
    const auto emit = [&](bool other) {
        const auto cast = module.AllocateId();
        module.AddFunction(spv::OpBitcast, other ? otherType : floatType, cast, other ? (differentInput ? second : alias) : first);
        if ((decorationMask & (other ? 2u : 1u)) != 0u) module.AddAnnotation(spv::OpDecorate, cast, spv::DecorationRelaxedPrecision);
        if ((decorationMask & (other ? 8u : 4u)) != 0u) {
            const auto group = module.AllocateId();
            module.AddAnnotation(spv::OpDecorationGroup, group);
            module.AddAnnotation(spv::OpDecorate, group, spv::DecorationRelaxedPrecision);
            module.AddAnnotation(spv::OpGroupDecorate, group, cast);
        }
        auto result = cast;
        if (nanOpcode != 0u) {
            result = module.AllocateId();
            if (nanOpcode == spv::OpIsNan) module.AddFunction(nanOpcode, boolType, result, cast);
            else module.AddFunction(nanOpcode, boolType, result, cast, cast);
        }
        module.AddFunction(spv::OpStore, outputs[other ? 1u : 0u], result);
    };
    if (separateBlocks) {
        const auto condition = module.AllocateId();
        const auto left = module.AllocateId();
        const auto right = module.AllocateId();
        const auto merge = module.AllocateId();
        module.AddFunction(spv::OpINotEqual, boolType, condition, first, zero);
        module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
        module.AddFunction(spv::OpBranchConditional, condition, left, right);
        module.AddFunction(spv::OpLabel, left);
        emit(false);
        module.AddFunction(spv::OpBranch, merge);
        module.AddFunction(spv::OpLabel, right);
        emit(true);
        module.AddFunction(spv::OpBranch, merge);
        module.AddFunction(spv::OpLabel, merge);
    } else {
        emit(false);
        emit(true);
    }
    module.AddFunction(spv::OpReturn);
    module.AddFunction(spv::OpFunctionEnd);
    return SpecializeSpirv(module.Finalize());
}

void testFoldedBitcastsAndNanTests() {
    for (const auto nanOpcode : std::array<std::uint32_t, 3>{0u, spv::OpIsNan, spv::OpFUnordNotEqual}) {
        const auto same = opcodeCounts(foldedBitcasts(false, false, false, nanOpcode));
        const auto other = opcodeCounts(foldedBitcasts(false, true, false, nanOpcode));
        const auto branches = opcodeCounts(foldedBitcasts(true, false, false, nanOpcode));
        const auto count = [](const auto& counts, std::uint32_t op) {
            const auto found = counts.find(op);
            return found == counts.end() ? 0u : found->second;
        };
        check(count(same, spv::OpBitcast) == 1u, "folding a select left repeated bitcasts of one value in a block");
        check(count(other, spv::OpBitcast) == 2u, "folding merged bitcasts of different input values");
        check(count(branches, spv::OpBitcast) == 2u, "folding reused a bitcast from a sibling branch");
        if (nanOpcode != 0u) {
            check(count(same, nanOpcode) == 1u, "folding left repeated NaN tests of one value in a block");
            check(count(other, nanOpcode) == 2u, "folding merged NaN tests of different input values");
            check(count(branches, nanOpcode) == 2u, "folding reused a NaN test from a sibling branch");
        }
    }
    check(opcodeCounts(foldedBitcasts(false, false, true, 0u))[spv::OpBitcast] == 2u, "folding merged bitcasts to different result types");
    for (const auto decorations : {1u, 2u, 3u, 4u, 8u}) {
        check(opcodeCounts(foldedBitcasts(false, false, false, 0u, decorations))[spv::OpBitcast] == 2u, "folding merged a decorated bitcast with another value");
    }
}

std::vector<std::uint32_t> foldedBitNanTests(bool separateBlocks, bool differentInput, std::uint32_t mask = 0x7fffffffu, std::uint32_t limit = 0x7f800000u, std::uint32_t fallback = 0xffc00000u) {
    SpirvModule module;
    module.EmitCapability(spv::CapabilityShader);
    module.AddMemoryModel(spv::AddressingModelLogical, spv::MemoryModelGLSL450);
    const auto voidType = module.Type(spv::OpTypeVoid);
    const auto boolType = module.Type(spv::OpTypeBool);
    const auto wordType = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto vectorType = module.Type(spv::OpTypeVector, wordType, 3u);
    const auto input = module.DefineGlobalVariable(module.Type(spv::OpTypePointer, spv::StorageClassInput, vectorType), spv::StorageClassInput);
    module.AddAnnotation(spv::OpDecorate, input, spv::DecorationBuiltIn, spv::BuiltInGlobalInvocationId);
    const std::array outputs{
        module.DefineGlobalVariable(module.Type(spv::OpTypePointer, spv::StorageClassPrivate, wordType), spv::StorageClassPrivate),
        module.DefineGlobalVariable(module.Type(spv::OpTypePointer, spv::StorageClassPrivate, wordType), spv::StorageClassPrivate)};
    const auto mainId = module.AllocateId();
    const auto functionType = module.Type(spv::OpTypeFunction, voidType);
    const auto zero = module.Constant(spv::OpConstant, wordType, 0u);
    const auto fallbackValue = module.Constant(spv::OpConstant, wordType, fallback);
    const auto maskValue = module.Constant(spv::OpConstant, wordType, mask);
    const auto limitValue = module.Constant(spv::OpConstant, wordType, limit);
    module.EmitEntryPoint(spv::ExecutionModelGLCompute, mainId, "main", {input});
    module.AddExecutionMode(mainId, spv::ExecutionModeLocalSize, 1u, 1u, 1u);
    module.AddFunction(spv::OpFunction, voidType, mainId, spv::FunctionControlMaskNone, functionType);
    module.AddFunction(spv::OpLabel, module.AllocateId());
    const auto loaded = module.AllocateId();
    const auto first = module.AllocateId();
    const auto second = module.AllocateId();
    module.AddFunction(spv::OpLoad, vectorType, loaded, input);
    module.AddFunction(spv::OpCompositeExtract, wordType, first, loaded, 0u);
    module.AddFunction(spv::OpCompositeExtract, wordType, second, loaded, 1u);
    const auto emit = [&](bool other) {
        const auto source = other && differentInput ? second : first;
        const auto magnitude = module.AllocateId();
        const auto nan = module.AllocateId();
        const auto result = module.AllocateId();
        module.AddFunction(spv::OpBitwiseAnd, wordType, magnitude, source, maskValue);
        module.AddFunction(spv::OpUGreaterThan, boolType, nan, magnitude, limitValue);
        module.AddFunction(spv::OpSelect, wordType, result, nan, source, fallbackValue);
        module.AddFunction(spv::OpStore, outputs[other ? 1u : 0u], result);
    };
    if (separateBlocks) {
        const auto condition = module.AllocateId();
        const auto left = module.AllocateId();
        const auto right = module.AllocateId();
        const auto merge = module.AllocateId();
        module.AddFunction(spv::OpINotEqual, boolType, condition, first, zero);
        module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
        module.AddFunction(spv::OpBranchConditional, condition, left, right);
        module.AddFunction(spv::OpLabel, left);
        emit(false);
        module.AddFunction(spv::OpBranch, merge);
        module.AddFunction(spv::OpLabel, right);
        emit(true);
        module.AddFunction(spv::OpBranch, merge);
        module.AddFunction(spv::OpLabel, merge);
    } else {
        emit(false);
        emit(true);
    }
    module.AddFunction(spv::OpReturn);
    module.AddFunction(spv::OpFunctionEnd);
    return SpecializeSpirv(module.Finalize());
}

void testFoldedBitNanTests() {
    using Counts = std::array<std::size_t, 3>;
    const auto tests = [](const std::vector<std::uint32_t>& words) {
        auto counts = opcodeCounts(words);
        return Counts{counts[spv::OpBitwiseAnd], counts[spv::OpUGreaterThan], counts[spv::OpSelect]};
    };
    check(tests(foldedBitNanTests(false, false)) == Counts{1u, 1u, 1u}, "folding left a repeated NaN bit test or NaN source select of one value in a block");
    check(tests(foldedBitNanTests(false, true)) == Counts{2u, 2u, 2u}, "folding merged NaN bit tests of different input values");
    check(tests(foldedBitNanTests(true, false)) == Counts{2u, 2u, 2u}, "folding reused a NaN bit test from a sibling branch");
    check(tests(foldedBitNanTests(false, false, 0x7ffffffeu, 0x7f800001u)) == Counts{2u, 2u, 2u}, "folding merged a mask and compare that are not the NaN bit test");
    check(tests(foldedBitNanTests(false, false, 0x7fffffffu, 0x7f800000u, 0u)) == Counts{1u, 1u, 2u}, "folding merged selects whose other value is not the default NaN");
}

void testInstructionLengthBounds() {
    SpirvModule module;
    std::vector<std::uint32_t> large(65536, 0u);
    bool threw = false;
    try {
        module.EmitFunctionInstruction(large);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "an instruction exceeding 65535 words did not throw");
}

void testDeferredPhiValidation() {
    SpirvModule module;
    module.AddFunction(spv::OpNop);
    bool threwNop = false;
    try {
        module.PatchDeferredPhi({0}, 0, 1u, 2u);
    } catch (const std::runtime_error&) {
        threwNop = true;
    }
    check(threwNop, "PatchDeferredPhi on OpNop did not throw");

    bool threwOutOfBounds = false;
    try {
        module.PatchDeferredPhi({100}, 0, 1u, 2u);
    } catch (const std::runtime_error&) {
        threwOutOfBounds = true;
    }
    check(threwOutOfBounds, "PatchDeferredPhi with out-of-bounds offset did not throw");

    SpirvModule moduleNonDeferred;
    moduleNonDeferred.EmitFunctionInstruction({spv::OpPhi, 11u, 12u, 0u, 0u});
    bool threwNonDeferred = false;
    try {
        moduleNonDeferred.PatchDeferredPhi({0}, 0, 21u, 22u);
    } catch (const std::runtime_error&) {
        threwNonDeferred = true;
    }
    check(threwNonDeferred, "PatchDeferredPhi on non-deferred OpPhi offset did not throw");

    SpirvModule moduleCount;
    const auto deferred = moduleCount.AddDeferredPhi(1u, 2u, 1);
    moduleCount.PatchDeferredPhi(deferred, 0, 10u, 20u);
    bool threwExcess = false;
    try {
        moduleCount.PatchDeferredPhi(deferred, 0, 10u, 20u);
    } catch (const std::runtime_error&) {
        threwExcess = true;
    }
    check(threwExcess, "PatchDeferredPhi beyond registered incoming count did not throw");
}

std::vector<std::uint32_t> constantUseModule(std::uint32_t dead, std::uint32_t firstLive, std::uint32_t secondLive, bool reverse = false) {
    const auto op = [](std::uint32_t count, spv::Op code) { return (count << 16u) | static_cast<std::uint32_t>(code); };
    std::array declarations{std::pair{7u, firstLive}, std::pair{8u, secondLive}};
    if (reverse) std::swap(declarations[0], declarations[1]);
    return {
        spv::MagicNumber, 0x00010300u, 0u, 14u, 0u,
        op(2, spv::OpCapability), spv::CapabilityShader,
        op(3, spv::OpMemoryModel), spv::AddressingModelLogical, spv::MemoryModelGLSL450,
        op(5, spv::OpEntryPoint), spv::ExecutionModelGLCompute, 10u, 0x6e69616du, 0u,
        op(6, spv::OpExecutionMode), 10u, spv::ExecutionModeLocalSize, 1u, 1u, 1u,
        op(3, spv::OpName), 5u, 0x78u,
        op(2, spv::OpTypeVoid), 1u,
        op(4, spv::OpTypeInt), 2u, 32u, 0u,
        op(4, spv::OpTypePointer), 3u, spv::StorageClassPrivate, 2u,
        op(3, spv::OpTypeFunction), 4u, 1u,
        op(4, spv::OpConstant), 2u, 5u, dead,
        op(4, spv::OpConstant), 2u, 6u, 3u,
        op(4, spv::OpConstant), 2u, declarations[0].first, declarations[0].second,
        op(4, spv::OpConstant), 2u, declarations[1].first, declarations[1].second,
        op(4, spv::OpTypeArray), 13u, 2u, 6u,
        op(4, spv::OpVariable), 3u, 9u, spv::StorageClassPrivate,
        op(5, spv::OpFunction), 1u, 10u, 0u, 4u,
        op(2, spv::OpLabel), 11u,
        op(5, spv::OpIAdd), 2u, 12u, 7u, 8u,
        op(3, spv::OpStore), 9u, 12u,
        op(1, spv::OpReturn),
        op(1, spv::OpFunctionEnd),
    };
}

void testNormalizedConstantsIgnoreDeadValuesAndDeclarationOrder() {
    const auto first = NormalizeSpirvConstants(constantUseModule(7u, 4u, 9u));
    const auto second = NormalizeSpirvConstants(constantUseModule(1u, 4u, 9u, true));
    check(first == second, "modules with the same live code and different constant declarations were not normalized to the same words");
    check(NormalizeSpirvConstants(constantUseModule(7u, 4u, 10u)) != first, "modules whose live constants differ were normalized to the same words");
    std::map<std::uint32_t, std::uint32_t> constants;
    std::vector<std::uint32_t> addends;
    bool named = false;
    bool arrayKept = false;
    for (std::size_t cursor = 5; cursor < first.size(); cursor += first[cursor] >> 16u) {
        const auto opcode = first[cursor] & 0xffffu;
        if (opcode == spv::OpConstant) constants.emplace(first[cursor + 2u], first[cursor + 3u]);
        if (opcode == spv::OpName) named = true;
        if (opcode == spv::OpIAdd) addends = {first[cursor + 3u], first[cursor + 4u]};
        if (opcode == spv::OpTypeArray) arrayKept = first[cursor + 3u] == 6u;
    }
    check(first[3] == 14u, "the normalized bound is not one past the highest id the module defines");
    check(constants == std::map<std::uint32_t, std::uint32_t>{{5u, 4u}, {6u, 3u}, {7u, 9u}}, "the normalized module does not hold the pinned constant and one canonical constant per used value in the lowest free id");
    check(addends == std::vector<std::uint32_t>{5u, 7u}, "a function use was not moved to its canonical constant");
    check(arrayKept, "a constant used outside a function lost its id");
    check(!named, "the name of a dropped constant was kept");
}

constexpr std::uint32_t spirvOp(std::uint32_t count, spv::Op code) {
    return (count << 16u) | static_cast<std::uint32_t>(code);
}

void testSpecializedIdentitiesFold() {
    SpirvModule module;
    module.EmitCapability(spv::CapabilityShader);
    const auto typeVoid = module.Type(spv::OpTypeVoid);
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto typeI32 = module.Type(spv::OpTypeInt, 32u, 1u);
    const auto zero = module.Constant(spv::OpConstant, typeU32, 0u);
    const auto one = module.Constant(spv::OpConstant, typeU32, 1u);
    const auto two = module.Constant(spv::OpConstant, typeU32, 2u);
    const auto typePrivatePtr = module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeU32);
    const auto typeSignedPtr = module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeI32);
    const auto typeFunction = module.Type(spv::OpTypeFunction, typeVoid);
    const auto input = module.DefineGlobalVariable(typePrivatePtr, spv::StorageClassPrivate);
    struct Case {
        spv::Op op;
        bool constantFirst;
        std::uint32_t constant;
        bool keepsInput;
        bool folds;
    };
    constexpr Case cases[] = {
        {spv::OpIMul, false, 0u, false, true}, {spv::OpIMul, true, 0u, false, true}, {spv::OpIMul, true, 1u, true, true}, {spv::OpIMul, false, 1u, true, true},
        {spv::OpIAdd, false, 0u, true, true}, {spv::OpIAdd, true, 0u, true, true}, {spv::OpISub, false, 0u, true, true}, {spv::OpBitwiseOr, true, 0u, true, true},
        {spv::OpBitwiseXor, false, 0u, true, true}, {spv::OpBitwiseAnd, false, 0u, false, true}, {spv::OpShiftLeftLogical, false, 0u, true, true},
        {spv::OpShiftRightLogical, false, 0u, true, true}, {spv::OpIMul, false, 2u, true, false}, {spv::OpISub, true, 0u, true, false},
    };
    std::vector<std::uint32_t> outputs;
    for (std::size_t index = 0; index < std::size(cases) + 1u; ++index) outputs.push_back(module.DefineGlobalVariable(index < std::size(cases) ? typePrivatePtr : typeSignedPtr, spv::StorageClassPrivate));
    const auto mainId = module.AllocateId();
    module.AddFunction(spv::OpFunction, typeVoid, mainId, spv::FunctionControlMaskNone, typeFunction);
    module.AddFunction(spv::OpLabel, module.AllocateId());
    const auto loaded = module.AllocateId();
    module.AddFunction(spv::OpLoad, typeU32, loaded, input);
    const auto constantOf = [&](std::uint32_t value) { return value == 0u ? zero : value == 1u ? one : two; };
    for (std::size_t index = 0; index < std::size(cases); ++index) {
        const auto& item = cases[index];
        const auto result = module.AllocateId();
        if (item.constantFirst) module.AddFunction(item.op, typeU32, result, constantOf(item.constant), loaded);
        else module.AddFunction(item.op, typeU32, result, loaded, constantOf(item.constant));
        module.AddFunction(spv::OpStore, outputs[index], result);
    }
    const auto signedSum = module.AllocateId();
    module.AddFunction(spv::OpIAdd, typeI32, signedSum, loaded, zero);
    module.AddFunction(spv::OpStore, outputs.back(), signedSum);
    module.AddFunction(spv::OpReturn);
    module.AddFunction(spv::OpFunctionEnd);
    const auto folded = ShaderRecompiler::SpecializeSpirv(module.Finalize());
    std::map<std::uint32_t, std::uint32_t> stored;
    std::map<std::uint32_t, std::uint32_t> producers;
    std::map<std::uint32_t, std::uint32_t> constants;
    std::map<std::uint32_t, std::uint32_t> copies;
    bool body = false;
    for (std::size_t cursor = 5; cursor < folded.size() && (folded[cursor] >> 16u) != 0u; cursor += folded[cursor] >> 16u) {
        const auto op = folded[cursor] & 0xffffu;
        const auto count = folded[cursor] >> 16u;
        if (op == spv::OpFunction) body = true;
        if (op == spv::OpStore) stored[folded[cursor + 1u]] = folded[cursor + 2u];
        if (op == spv::OpConstant && count == 4u) constants[folded[cursor + 2u]] = folded[cursor + 3u];
        if (op == spv::OpCopyObject && count == 4u) copies[folded[cursor + 2u]] = folded[cursor + 3u];
        if (body && count >= 3u && op != spv::OpStore) producers[folded[cursor + 2u]] = op;
    }
    const auto loadId = std::ranges::find_if(producers, [](const auto& entry) { return entry.second == spv::OpLoad; });
    check(loadId != producers.end(), "the identity fold module lost its input load");
    for (std::size_t index = 0; index < std::size(cases) && loadId != producers.end(); ++index) {
        const auto& item = cases[index];
        const auto value = stored.at(outputs[index]);
        if (!item.folds) {
            check(producers.contains(value) && producers.at(value) == static_cast<std::uint32_t>(item.op), "a specialized operation that is not an identity was folded");
        } else if (item.keepsInput) {
            check((copies.contains(value) ? copies.at(value) : value) == loadId->first, "a specialized identity did not fold to its other operand");
        } else {
            check(constants.contains(value) && constants.at(value) == 0u, "a specialized multiply or and by zero did not fold to zero");
        }
    }
    const auto signedValue = stored.at(outputs.back());
    check(producers.contains(signedValue) && producers.at(signedValue) == spv::OpIAdd, "an addition of zero whose operand type differs from its result type was replaced by the operand");
}

void testNormalizedConstantsDeclineTruncatedMemoryOperands() {
    auto words = constantUseModule(7u, 4u, 9u);
    words[3] = 15u;
    words.insert(words.end() - 2, {spirvOp(5, spv::OpLoad), 2u, 14u, 9u, spv::MemoryAccessAlignedMask});
    check(NormalizeSpirvConstants(words) == words, "normalization rewrote a module with a truncated memory operand");
    words[words.size() - 7u] = spirvOp(6, spv::OpLoad);
    words.insert(words.end() - 2, 4u);
    check(NormalizeSpirvConstants(words) != words, "normalization declined a complete aligned load");
}

void testNormalizedConstantsDeclineIncompleteSwitchCases() {
    auto words = constantUseModule(7u, 4u, 9u);
    words[3] = 15u;
    words.insert(words.end() - 2, {spirvOp(3, spv::OpSelectionMerge), 14u, spv::SelectionControlMaskNone,
                                  spirvOp(3, spv::OpSwitch), 7u, 14u, spirvOp(2, spv::OpLabel), 14u});
    check(NormalizeSpirvConstants(words) != words, "normalization declined a switch with no cases");
    words[words.size() - 7u] = spirvOp(4, spv::OpSwitch);
    words.insert(words.end() - 4, 0u);
    check(NormalizeSpirvConstants(words) == words, "normalization rewrote a module with an incomplete switch case");
}

void testSpecializedIdentitiesFold() {
    SpirvModule module;
    module.EmitCapability(spv::CapabilityShader);
    const auto typeVoid = module.Type(spv::OpTypeVoid);
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto typeI32 = module.Type(spv::OpTypeInt, 32u, 1u);
    const auto zero = module.Constant(spv::OpConstant, typeU32, 0u);
    const auto one = module.Constant(spv::OpConstant, typeU32, 1u);
    const auto two = module.Constant(spv::OpConstant, typeU32, 2u);
    const auto typePrivatePtr = module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeU32);
    const auto typeSignedPtr = module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeI32);
    const auto typeFunction = module.Type(spv::OpTypeFunction, typeVoid);
    const auto input = module.DefineGlobalVariable(typePrivatePtr, spv::StorageClassPrivate);
    struct Case {
        spv::Op op;
        bool constantFirst;
        std::uint32_t constant;
        bool keepsInput;
        bool folds;
    };
    constexpr Case cases[] = {
        {spv::OpIMul, false, 0u, false, true}, {spv::OpIMul, true, 0u, false, true}, {spv::OpIMul, true, 1u, true, true}, {spv::OpIMul, false, 1u, true, true},
        {spv::OpIAdd, false, 0u, true, true}, {spv::OpIAdd, true, 0u, true, true}, {spv::OpISub, false, 0u, true, true}, {spv::OpBitwiseOr, true, 0u, true, true},
        {spv::OpBitwiseXor, false, 0u, true, true}, {spv::OpBitwiseAnd, false, 0u, false, true}, {spv::OpShiftLeftLogical, false, 0u, true, true},
        {spv::OpShiftRightLogical, false, 0u, true, true}, {spv::OpIMul, false, 2u, true, false}, {spv::OpISub, true, 0u, true, false},
    };
    std::vector<std::uint32_t> outputs;
    for (std::size_t index = 0; index < std::size(cases) + 1u; ++index) outputs.push_back(module.DefineGlobalVariable(index < std::size(cases) ? typePrivatePtr : typeSignedPtr, spv::StorageClassPrivate));
    const auto mainId = module.AllocateId();
    module.AddFunction(spv::OpFunction, typeVoid, mainId, spv::FunctionControlMaskNone, typeFunction);
    module.AddFunction(spv::OpLabel, module.AllocateId());
    const auto loaded = module.AllocateId();
    module.AddFunction(spv::OpLoad, typeU32, loaded, input);
    const auto constantOf = [&](std::uint32_t value) { return value == 0u ? zero : value == 1u ? one : two; };
    for (std::size_t index = 0; index < std::size(cases); ++index) {
        const auto& item = cases[index];
        const auto result = module.AllocateId();
        if (item.constantFirst) module.AddFunction(item.op, typeU32, result, constantOf(item.constant), loaded);
        else module.AddFunction(item.op, typeU32, result, loaded, constantOf(item.constant));
        module.AddFunction(spv::OpStore, outputs[index], result);
    }
    const auto signedSum = module.AllocateId();
    module.AddFunction(spv::OpIAdd, typeI32, signedSum, loaded, zero);
    module.AddFunction(spv::OpStore, outputs.back(), signedSum);
    module.AddFunction(spv::OpReturn);
    module.AddFunction(spv::OpFunctionEnd);
    const auto folded = ShaderRecompiler::SpecializeSpirv(module.Finalize());
    std::map<std::uint32_t, std::uint32_t> stored;
    std::map<std::uint32_t, std::uint32_t> producers;
    std::map<std::uint32_t, std::uint32_t> constants;
    std::map<std::uint32_t, std::uint32_t> copies;
    bool body = false;
    for (std::size_t cursor = 5; cursor < folded.size() && (folded[cursor] >> 16u) != 0u; cursor += folded[cursor] >> 16u) {
        const auto op = folded[cursor] & 0xffffu;
        const auto count = folded[cursor] >> 16u;
        if (op == spv::OpFunction) body = true;
        if (op == spv::OpStore) stored[folded[cursor + 1u]] = folded[cursor + 2u];
        if (op == spv::OpConstant && count == 4u) constants[folded[cursor + 2u]] = folded[cursor + 3u];
        if (op == spv::OpCopyObject && count == 4u) copies[folded[cursor + 2u]] = folded[cursor + 3u];
        if (body && count >= 3u && op != spv::OpStore) producers[folded[cursor + 2u]] = op;
    }
    const auto loadId = std::ranges::find_if(producers, [](const auto& entry) { return entry.second == spv::OpLoad; });
    check(loadId != producers.end(), "the identity fold module lost its input load");
    for (std::size_t index = 0; index < std::size(cases) && loadId != producers.end(); ++index) {
        const auto& item = cases[index];
        const auto value = stored.at(outputs[index]);
        if (!item.folds) {
            check(producers.contains(value) && producers.at(value) == static_cast<std::uint32_t>(item.op), "a specialized operation that is not an identity was folded");
        } else if (item.keepsInput) {
            check((copies.contains(value) ? copies.at(value) : value) == loadId->first, "a specialized identity did not fold to its other operand");
        } else {
            check(constants.contains(value) && constants.at(value) == 0u, "a specialized multiply or and by zero did not fold to zero");
        }
    }
    const auto signedValue = stored.at(outputs.back());
    check(producers.contains(signedValue) && producers.at(signedValue) == spv::OpIAdd, "an addition of zero whose operand type differs from its result type was replaced by the operand");
}

std::vector<std::uint32_t> computeModule(std::uint32_t bound, std::initializer_list<std::uint32_t> globals, std::initializer_list<std::uint32_t> body, std::uint32_t voidType = 1u) {
    std::vector<std::uint32_t> words{
        spv::MagicNumber, 0x00010300u, 0u, bound, 0u,
        spirvOp(2, spv::OpCapability), spv::CapabilityShader,
        spirvOp(3, spv::OpMemoryModel), spv::AddressingModelLogical, spv::MemoryModelGLSL450,
        spirvOp(5, spv::OpEntryPoint), spv::ExecutionModelGLCompute, 10u, 0x6e69616du, 0u,
        spirvOp(6, spv::OpExecutionMode), 10u, spv::ExecutionModeLocalSize, 1u, 1u, 1u,
        spirvOp(2, spv::OpTypeVoid), voidType,
        spirvOp(4, spv::OpTypeInt), 2u, 32u, 0u,
        spirvOp(4, spv::OpTypePointer), 3u, spv::StorageClassPrivate, 2u,
        spirvOp(3, spv::OpTypeFunction), 4u, voidType,
    };
    words.insert(words.end(), globals);
    for (const auto word : {spirvOp(4, spv::OpVariable), 3u, 9u, static_cast<std::uint32_t>(spv::StorageClassPrivate), spirvOp(5, spv::OpFunction), voidType, 10u, 0u, 4u, spirvOp(2, spv::OpLabel), 11u}) words.push_back(word);
    words.insert(words.end(), body);
    words.push_back(spirvOp(1, spv::OpReturn));
    words.push_back(spirvOp(1, spv::OpFunctionEnd));
    return words;
}

std::vector<std::vector<std::uint32_t>> instructionsOf(const std::vector<std::uint32_t>& words, spv::Op code) {
    std::vector<std::vector<std::uint32_t>> found;
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        if (count == 0u || count > words.size() - cursor) throw std::runtime_error("truncated test SPIR-V instruction");
        if ((words[cursor] & 0xffffu) == static_cast<std::uint32_t>(code)) found.emplace_back(words.begin() + static_cast<std::ptrdiff_t>(cursor), words.begin() + static_cast<std::ptrdiff_t>(cursor + count));
        cursor += count;
    }
    return found;
}

std::map<std::uint32_t, std::vector<std::uint32_t>> constantsOf(const std::vector<std::uint32_t>& words) {
    std::map<std::uint32_t, std::vector<std::uint32_t>> constants;
    for (const auto& constant : instructionsOf(words, spv::OpConstant)) constants.emplace(constant[2], std::vector<std::uint32_t>(constant.begin() + 3, constant.end()));
    return constants;
}

std::vector<std::uint32_t> normalizedOrEmpty(const std::vector<std::uint32_t>& words, const char* what) {
    try {
        return NormalizeSpirvConstants(words);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s: %s\n", what, error.what());
        ++failures;
        return {};
    }
}

void testNormalizedIdsStayBelowTheInputBound() {
    constexpr std::uint32_t limit = 0x3fffffu;
    const auto module = computeModule(limit, {spirvOp(4, spv::OpConstant), 2u, limit - 1u, 9u}, {spirvOp(5, spv::OpIAdd), 2u, 12u, limit - 1u, limit - 1u, spirvOp(3, spv::OpStore), 9u, 12u});
    const auto normalized = normalizedOrEmpty(module, "a module at the id limit was not normalized");
    check(!normalized.empty() && normalized[3] <= limit, "normalizing a module at the SPIR-V id limit raised its bound past the limit");
}

void testNormalizedWordsIgnoreTheInputBoundAndAreIdempotent() {
    const auto low = computeModule(20u, {spirvOp(4, spv::OpConstant), 2u, 14u, 7u, spirvOp(4, spv::OpConstant), 2u, 15u, 9u}, {spirvOp(5, spv::OpIAdd), 2u, 12u, 15u, 15u, spirvOp(3, spv::OpStore), 9u, 12u});
    const auto high = computeModule(40u, {spirvOp(4, spv::OpConstant), 2u, 31u, 9u, spirvOp(4, spv::OpConstant), 2u, 30u, 8u}, {spirvOp(5, spv::OpIAdd), 2u, 12u, 31u, 31u, spirvOp(3, spv::OpStore), 9u, 12u});
    const auto first = normalizedOrEmpty(low, "the low-bound module was not normalized");
    const auto second = normalizedOrEmpty(high, "the high-bound module was not normalized");
    check(!first.empty() && first == second, "modules with the same live code and different input bounds were normalized to different words");
    for (const auto& module : {low, high, constantUseModule(7u, 4u, 9u), constantUseModule(1u, 4u, 9u)}) {
        const auto once = normalizedOrEmpty(module, "a module was not normalized");
        check(!once.empty() && normalizedOrEmpty(once, "a normalized module was not normalized again") == once, "normalizing a normalized module changed its words");
    }
}

void testNormalizationKeepsDecoratedConstants() {
    const auto module = computeModule(20u, {
        spirvOp(3, spv::OpDecorate), 5u, spv::DecorationRelaxedPrecision,
        spirvOp(3, spv::OpDecorate), 7u, spv::DecorationRelaxedPrecision,
        spirvOp(4, spv::OpConstant), 2u, 5u, 3u,
        spirvOp(4, spv::OpConstant), 2u, 6u, 3u,
        spirvOp(4, spv::OpConstant), 2u, 7u, 4u,
    }, {spirvOp(5, spv::OpIAdd), 2u, 12u, 5u, 6u, spirvOp(3, spv::OpStore), 9u, 12u});
    const auto normalized = normalizedOrEmpty(module, "a module with decorated constants was not normalized");
    const auto constants = constantsOf(normalized);
    const auto adds = instructionsOf(normalized, spv::OpIAdd);
    check(constants.contains(5u) && constants.at(5u) == std::vector<std::uint32_t>{3u}, "a decorated constant used in a function lost its id or value");
    check(constants.contains(7u) && constants.at(7u) == std::vector<std::uint32_t>{4u}, "an unused decorated constant was dropped");
    check(adds.size() == 1u && adds[0][3] == 5u && adds[0][4] != 5u && constants.contains(adds[0][4]) && constants.at(adds[0][4]) == std::vector<std::uint32_t>{3u}, "a RelaxedPrecision constant was merged with an undecorated constant of the same value");
}

void testNormalizationDropsDeadCompositeChains() {
    constexpr std::uint32_t depth = 200u;
    std::vector<std::uint32_t> globals{spirvOp(4, spv::OpConstant), 2u, 2000u, 5u};
    for (std::uint32_t level = 1; level <= depth; ++level) {
        for (const auto word : {spirvOp(3, spv::OpTypeStruct), 1000u + level, level == 1u ? 2u : 999u + level}) globals.push_back(word);
        for (const auto word : {spirvOp(4, spv::OpConstantComposite), 1000u + level, 2000u + level, 1999u + level}) globals.push_back(word);
    }
    for (const auto word : {spirvOp(4, spv::OpConstant), 2u, 3000u, 6u, spirvOp(4, spv::OpTypeStruct), 3001u, 2u, 2u, spirvOp(5, spv::OpConstantComposite), 3001u, 3002u, 3000u, 3000u}) globals.push_back(word);
    auto module = computeModule(3100u, {}, {spirvOp(5, spv::OpCompositeExtract), 2u, 12u, 3002u, 1u, spirvOp(3, spv::OpStore), 9u, 12u});
    const auto at = static_cast<std::ptrdiff_t>(std::distance(module.begin(), std::find(module.begin() + 5, module.end(), spirvOp(4, spv::OpVariable))));
    module.insert(module.begin() + at, globals.begin(), globals.end());
    const auto normalized = normalizedOrEmpty(module, "a module with a dead composite chain was not normalized");
    const auto composites = instructionsOf(normalized, spv::OpConstantComposite);
    const auto constants = constantsOf(normalized);
    check(composites.size() == 1u && composites[0][2] == 3002u && composites[0][3] == 3000u && composites[0][4] == 3000u, "the live composite was not kept with its pinned constituent, or a dead composite chain survived");
    check(constants.size() == 1u && constants.contains(3000u), "the dead chain's scalar survived or the live composite's constituent moved");
    check(instructionsOf(normalized, spv::OpTypeStruct).size() == depth + 1u, "dropping dead constants dropped a type");
}

void testNormalizationKeepsFloatBitPatternsApart() {
    const std::array<std::uint32_t, 4> bits{0x00000000u, 0x80000000u, 0x7fc00000u, 0x7fc00001u};
    std::vector<std::uint32_t> globals{spirvOp(3, spv::OpTypeFloat), 20u, 32u, spirvOp(4, spv::OpTypePointer), 21u, spv::StorageClassPrivate, 20u, spirvOp(4, spv::OpVariable), 21u, 22u, spv::StorageClassPrivate};
    for (std::uint32_t index = 0; index < bits.size(); ++index) {
        for (const auto word : {spirvOp(4, spv::OpConstant), 20u, 30u + index, bits[index]}) globals.push_back(word);
    }
    auto module = computeModule(60u, {}, {
        spirvOp(5, spv::OpFAdd), 20u, 40u, 30u, 31u,
        spirvOp(5, spv::OpFAdd), 20u, 41u, 32u, 33u,
        spirvOp(5, spv::OpFAdd), 20u, 42u, 40u, 41u,
        spirvOp(3, spv::OpStore), 22u, 42u,
    });
    const auto at = static_cast<std::ptrdiff_t>(std::distance(module.begin(), std::find(module.begin() + 5, module.end(), spirvOp(4, spv::OpVariable))));
    module.insert(module.begin() + at, globals.begin(), globals.end());
    const auto normalized = normalizedOrEmpty(module, "a module with float constants was not normalized");
    const auto constants = constantsOf(normalized);
    const auto adds = instructionsOf(normalized, spv::OpFAdd);
    const auto valueOf = [&](std::uint32_t id) { return constants.contains(id) ? constants.at(id).front() : 0xdeadbeefu; };
    check(adds.size() == 3u && valueOf(adds[0][3]) == bits[0] && valueOf(adds[0][4]) == bits[1] && valueOf(adds[1][3]) == bits[2] && valueOf(adds[1][4]) == bits[3], "normalizing merged +0.0 with -0.0 or two NaN payloads");
    check(constants.size() == bits.size(), "normalizing changed the number of distinct float constants");
}

void testNormalizationDecodesSpecConstantOperations() {
    const auto module = computeModule(40u, {
        spirvOp(4, spv::OpTypeVector), 20u, 2u, 2u,
        spirvOp(4, spv::OpConstant), 2u, 22u, 1u,
        spirvOp(5, spv::OpConstantComposite), 20u, 21u, 22u, 22u,
        spirvOp(8, spv::OpSpecConstantOp), 20u, 23u, spv::OpVectorShuffle, 21u, 21u, 0xffffffffu, 0u,
        spirvOp(6, spv::OpSpecConstantOp), 2u, 24u, spv::OpCompositeExtract, 23u, 1u,
        spirvOp(4, spv::OpConstant), 2u, 1u, 1u,
    }, {spirvOp(5, spv::OpIAdd), 2u, 12u, 24u, 1u, spirvOp(3, spv::OpStore), 9u, 12u}, 25u);
    const auto normalized = normalizedOrEmpty(module, "a module with spec constant operations was not normalized");
    const auto operations = instructionsOf(normalized, spv::OpSpecConstantOp);
    check(operations.size() == 2u && operations[0][6] == 0xffffffffu && operations[1][5] == 1u, "a literal of a spec constant operation was rewritten");
    const auto adds = instructionsOf(normalized, spv::OpIAdd);
    check(adds.size() == 1u && adds[0][4] == 22u, "a constant named only by a spec constant operation's literal index was pinned instead of merged");
    check(!constantsOf(normalized).contains(1u), "the duplicate constant whose id matches the extract index was kept");
    try {
        static_cast<void>(ShaderRecompiler::SpecializeSpirv(module));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "specializing an undefined shuffle component threw: %s\n", error.what());
        ++failures;
    }
}

void testNormalizationKeepsUnclassifiedExtendedInstructions() {
    SpirvModule module;
    module.EmitCapability(spv::CapabilityShader);
    const auto debug = module.Import("OpenCL.DebugInfo.100");
    module.AddMemoryModel(spv::AddressingModelLogical, spv::MemoryModelGLSL450);
    const auto file = module.AllocateId();
    module.EmitTypeDeclaration({spirvOp(3, spv::OpString), file, 0x78u});
    const auto typeVoid = module.Type(spv::OpTypeVoid);
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto typeFunction = module.Type(spv::OpTypeFunction, typeVoid);
    static_cast<void>(module.Constant(spv::OpConstant, typeU32, 7u));
    const auto source = module.AllocateId();
    const auto scope = module.AllocateId();
    const auto inlined = module.AllocateId();
    module.EmitGlobalVariable({spirvOp(6, spv::OpExtInst), typeVoid, source, debug, OpenCLDebugInfo100DebugSource, file});
    module.EmitGlobalVariable({spirvOp(9, spv::OpExtInst), typeVoid, scope, debug, OpenCLDebugInfo100DebugCompilationUnit, 2u, 4u, source, spv::SourceLanguageGLSL});
    module.EmitGlobalVariable({spirvOp(7, spv::OpExtInst), typeVoid, inlined, debug, OpenCLDebugInfo100DebugInlinedAt, 1000u, scope});
    const auto entry = module.AllocateId();
    module.EmitEntryPoint(spv::ExecutionModelGLCompute, entry, "main", {});
    module.AddExecutionMode(entry, spv::ExecutionModeLocalSize, 1u, 1u, 1u);
    module.AddFunction(spv::OpFunction, typeVoid, entry, spv::FunctionControlMaskNone, typeFunction);
    module.AddFunction(spv::OpLabel, module.AllocateId());
    module.AddFunction(spv::OpReturn);
    module.AddFunction(spv::OpFunctionEnd);
    const auto words = module.Finalize();
    check(normalizedOrEmpty(words, "an OpenCL.DebugInfo.100 literal was treated as an id") == words, "a module with an unclassified extended instruction was normalized");
}

void testNormalizationDecodesKnownExtendedInstructions() {
    SpirvModule module;
    module.EmitCapability(spv::CapabilityShader);
    module.EmitExtension("SPV_KHR_non_semantic_info");
    const auto glsl = module.Import("GLSL.std.450");
    const auto debug = module.Import("NonSemantic.DebugPrintf");
    module.AddMemoryModel(spv::AddressingModelLogical, spv::MemoryModelGLSL450);
    const auto format = module.AllocateId();
    module.EmitTypeDeclaration({spirvOp(3, spv::OpString), format, 0x7525u});
    const auto typeVoid = module.Type(spv::OpTypeVoid);
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto typeFunction = module.Type(spv::OpTypeFunction, typeVoid);
    const auto dead = module.Constant(spv::OpConstant, typeU32, 7u);
    const auto live = module.Constant(spv::OpConstant, typeU32, 9u);
    const auto entry = module.AllocateId();
    module.EmitEntryPoint(spv::ExecutionModelGLCompute, entry, "main", {});
    module.AddExecutionMode(entry, spv::ExecutionModeLocalSize, 1u, 1u, 1u);
    module.AddFunction(spv::OpFunction, typeVoid, entry, spv::FunctionControlMaskNone, typeFunction);
    module.AddFunction(spv::OpLabel, module.AllocateId());
    module.AddFunction(spv::OpExtInst, typeU32, module.AllocateId(), glsl, GLSLstd450UMin, live, live);
    module.AddFunction(spv::OpExtInst, typeVoid, module.AllocateId(), debug, NonSemanticDebugPrintfDebugPrintf, format, live);
    module.AddFunction(spv::OpReturn);
    module.AddFunction(spv::OpFunctionEnd);
    const auto normalized = normalizedOrEmpty(module.Finalize(), "a module with id-only extended instructions was not normalized");
    const auto constants = constantsOf(normalized);
    const auto instructions = instructionsOf(normalized, spv::OpExtInst);
    check(constants.size() == 1u && constants.contains(dead) && constants.at(dead) == std::vector<std::uint32_t>{9u}, "an id-only extended instruction's constant was not renumbered");
    check(instructions.size() == 2u && instructions[0][5] == dead && instructions[0][6] == dead && instructions[1][5] == format && instructions[1][6] == dead, "GLSL or NonSemantic extended instruction operands were not rewritten");
}

void testNormalizationKeepsConditionalDecorationOperands() {
    const auto module = [](spv::Op condition) {
        SpirvModule spirv;
        spirv.EmitCapability(spv::CapabilityShader);
        spirv.EmitCapability(spv::CapabilitySpecConditionalINTEL);
        spirv.EmitExtension("SPV_INTEL_function_variants");
        spirv.AddMemoryModel(spv::AddressingModelLogical, spv::MemoryModelGLSL450);
        const auto voidType = spirv.Type(spv::OpTypeVoid);
        const auto uintType = spirv.Type(spv::OpTypeInt, 32u, 0u);
        const auto boolType = spirv.Type(spv::OpTypeBool);
        const auto ptrType = spirv.Type(spv::OpTypePointer, spv::StorageClassPrivate, uintType);
        const auto conditionId = spirv.Constant(condition, boolType);
        const auto value = spirv.Constant(spv::OpConstant, uintType, 9u);
        const auto functionType = spirv.Type(spv::OpTypeFunction, voidType);
        const auto output = spirv.DefineGlobalVariable(ptrType, spv::StorageClassPrivate);
        const auto main = spirv.AllocateId();
        spirv.EmitEntryPoint(spv::ExecutionModelGLCompute, main, "main", {});
        spirv.AddExecutionMode(main, spv::ExecutionModeLocalSize, 1u, 1u, 1u);
        spirv.AddAnnotation(spv::OpDecorate, main, spv::DecorationConditionalINTEL, conditionId);
        spirv.AddFunction(spv::OpFunction, voidType, main, spv::FunctionControlMaskNone, functionType);
        spirv.AddFunction(spv::OpLabel, spirv.AllocateId());
        spirv.AddFunction(spv::OpStore, output, value);
        spirv.AddFunction(spv::OpReturn);
        spirv.AddFunction(spv::OpFunctionEnd);
        return spirv.Finalize();
    };
    const auto normalize = [&](spv::Op condition) {
        const auto normalized = normalizedOrEmpty(module(condition), "a module with a conditional decoration was not normalized");
        const auto decorations = instructionsOf(normalized, spv::OpDecorate);
        const auto definitions = instructionsOf(normalized, condition);
        check(decorations.size() == 1u && definitions.size() == 1u && decorations[0][3] == definitions[0][2], "normalization lost the constant named by ConditionalINTEL");
        return normalized;
    };
    check(normalize(spv::OpConstantTrue) != normalize(spv::OpConstantFalse), "modules with different decoration conditions normalized to the same words");
}

void testNormalizationKeepsUnclassifiedOperands() {
    const auto module = [](std::initializer_list<std::uint32_t> instruction) {
        auto words = computeModule(40u, {
            spirvOp(4, spv::OpConstant), 2u, 30u, 3u,
            spirvOp(4, spv::OpConstant), 2u, 31u, 4u,
        }, {
            spirvOp(5, spv::OpIAdd), 2u, 12u, 30u, 31u,
            spirvOp(3, spv::OpStore), 9u, 12u,
        });
        words.insert(words.begin() + 21, instruction);
        return words;
    };
    constexpr std::uint32_t unknownDecoration = 0xfffeu;
    for (const auto& words : {
        module({spirvOp(4, spv::OpDecorate), 9u, unknownDecoration, 30u}),
        module({spirvOp(4, spv::OpDecorateId), 9u, unknownDecoration, 30u}),
        module({spirvOp(5, spv::OpMemberDecorate), 9u, 0u, unknownDecoration, 30u}),
        module({spirvOp(6, spv::OpCooperativeMatrixMulAddKHR), 2u, 13u, 30u, 30u, 31u}),
    }) {
        check(normalizedOrEmpty(words, "an unclassified instruction or decoration was rejected") == words, "a module with unclassified operand kinds was normalized");
    }
}

void testNormalizationKeepsIdOperands() {
    constexpr std::array<std::uint32_t, 4> values{spv::ScopeWorkgroup, 4u, 8u, 16u};
    const auto normalize = [&](const std::array<std::uint32_t, 4>& operands, std::uint32_t copy) {
        auto words = computeModule(60u, {
            spirvOp(4, spv::OpConstant), 2u, 20u, operands[0],
            spirvOp(4, spv::OpConstant), 2u, 21u, operands[1],
            spirvOp(4, spv::OpConstant), 2u, 22u, operands[2],
            spirvOp(4, spv::OpConstant), 2u, 23u, operands[3],
            spirvOp(4, spv::OpConstant), 2u, copy, values[0],
            spirvOp(4, spv::OpConstant), 2u, copy + 1u, values[1],
            spirvOp(4, spv::OpConstant), 2u, copy + 2u, values[2],
            spirvOp(4, spv::OpConstant), 2u, copy + 3u, values[3],
        }, {
            spirvOp(5, spv::OpIAdd), 2u, 12u, copy, copy + 1u,
            spirvOp(5, spv::OpIAdd), 2u, 13u, copy + 2u, copy + 3u,
            spirvOp(3, spv::OpStore), 9u, 12u,
            spirvOp(3, spv::OpStore), 9u, 13u,
        });
        const auto mode = std::ranges::find(words, spirvOp(6, spv::OpExecutionMode));
        const std::array modeId{spirvOp(6, spv::OpExecutionModeId), 10u, static_cast<std::uint32_t>(spv::ExecutionModeLocalSizeId), 21u, 22u, 23u};
        std::ranges::copy(modeId, mode);
        words.insert(mode + modeId.size(), {spirvOp(4, spv::OpDecorateId), 9u, spv::DecorationUniformId, 20u});
        words.insert(words.begin() + 7, {spirvOp(2, spv::OpCapability), spv::CapabilityUniformDecoration});
        return normalizedOrEmpty(words, "a module with OpDecorateId and OpExecutionModeId was rejected");
    };
    const auto normalized = normalize(values, 30u);
    check(!normalized.empty() && normalized == normalize(values, 40u), "renumbering function constants changed a module with annotation and execution mode IDs");
    const auto decorations = instructionsOf(normalized, spv::OpDecorateId);
    const auto modes = instructionsOf(normalized, spv::OpExecutionModeId);
    const auto adds = instructionsOf(normalized, spv::OpIAdd);
    const auto constants = constantsOf(normalized);
    check(decorations.size() == 1u && modes.size() == 1u && adds.size() == 2u, "normalization lost an ID-bearing instruction");
    if (decorations.size() == 1u && modes.size() == 1u && adds.size() == 2u) {
        const std::array ids{decorations[0][3], modes[0][3], modes[0][4], modes[0][5]};
        check(ids == std::array{adds[0][3], adds[0][4], adds[1][3], adds[1][4]}, "function operands did not remap to the constants used by UniformId and LocalSizeId");
        check(constants.size() == ids.size(), "normalization retained duplicate constants or lost ID operands");
        for (std::size_t index = 0; index < ids.size(); ++index) {
            const auto found = constants.find(ids[index]);
            check(found != constants.end() && found->second == std::vector<std::uint32_t>{values[index]}, "an annotation or execution mode ID lost its constant");
        }
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
        auto changed = values;
        ++changed[index];
        const auto distinct = normalize(changed, 30u);
        check(!distinct.empty() && distinct != normalized, "changing an annotation or execution mode constant did not change the normalized module");
    }
}

void testNormalizationDecodesEmittedExtensionOpcodes() {
    const auto module = [](std::uint32_t addend, std::uint32_t scope) {
        auto words = computeModule(60u, {
            spirvOp(3, spv::OpTypeFloat), 20u, 32u,
            spirvOp(4, spv::OpTypeInt), 21u, 64u, 0u,
            spirvOp(4, spv::OpConstant), 20u, addend, 0x3f800000u,
            spirvOp(4, spv::OpConstant), 2u, scope, static_cast<std::uint32_t>(spv::ScopeSubgroup),
        }, {
            spirvOp(6, spv::OpFmaKHR), 20u, 40u, addend, addend, addend,
            spirvOp(4, spv::OpReadClockKHR), 21u, 41u, scope,
        });
        return words;
    };
    const auto first = normalizedOrEmpty(module(30u, 31u), "a module with extension opcodes was not normalized");
    const auto second = normalizedOrEmpty(module(35u, 36u), "a module with extension opcodes was not normalized");
    check(!first.empty() && first == second, "modules that differ only in the ids of constants used by OpFmaKHR and OpReadClockKHR were normalized to different words");
}

void testNormalizationReadsSixtyFourBitSwitchLiterals() {
    const auto module = computeModule(60u, {
        spirvOp(4, spv::OpTypeInt), 30u, 64u, 0u,
        spirvOp(5, spv::OpConstant), 30u, 31u, 5u, 0u,
        spirvOp(4, spv::OpConstant), 2u, 32u, 3u,
        spirvOp(4, spv::OpConstant), 2u, 33u, 3u,
    }, {
        spirvOp(3, spv::OpSelectionMerge), 40u, 0u,
        spirvOp(6, spv::OpSwitch), 31u, 40u, 0u, 32u, 41u,
        spirvOp(2, spv::OpLabel), 41u,
        spirvOp(5, spv::OpIAdd), 2u, 12u, 33u, 32u,
        spirvOp(3, spv::OpStore), 9u, 12u,
        spirvOp(2, spv::OpBranch), 40u,
        spirvOp(2, spv::OpLabel), 40u,
    });
    const auto normalized = normalizedOrEmpty(module, "a module with a 64-bit switch was not normalized");
    const auto constants = constantsOf(normalized);
    const auto switches = instructionsOf(normalized, spv::OpSwitch);
    const auto adds = instructionsOf(normalized, spv::OpIAdd);
    check(adds.size() == 1u && adds[0][3] == adds[0][4] && adds[0][3] != 32u, "the constant named by the 64-bit switch literal's high word was not renumbered");
    check(switches.size() == 1u && switches[0][3] == 0u && switches[0][4] == 32u && switches[0][5] == 41u, "a 64-bit OpSwitch case literal or target was rewritten");
    check(switches.size() == 1u && constants.contains(switches[0][1]) && constants.at(switches[0][1]) == std::vector<std::uint32_t>{5u, 0u}, "the 64-bit switch selector does not name its canonical constant");
}

void testNormalizationKeepsUnclassifiedSwitchSelectors() {
    SpirvModule declarations;
    declarations.EmitCapability(spv::CapabilityArbitraryPrecisionIntegersINTEL);
    declarations.EmitExtension("SPV_INTEL_arbitrary_precision_integers");
    const auto preamble = declarations.Finalize();
    const auto module = [&](std::uint32_t middle) {
        auto words = computeModule(60u, {
            spirvOp(4, spv::OpTypeInt), 30u, 96u, 0u,
            spirvOp(6, spv::OpConstant), 30u, 31u, 0u, 32u, 0u,
            spirvOp(4, spv::OpConstant), 2u, middle, 3u,
        }, {
            spirvOp(3, spv::OpSelectionMerge), 40u, 0u,
            spirvOp(7, spv::OpSwitch), 31u, 40u, 0u, middle, 0u, 41u,
            spirvOp(2, spv::OpLabel), 41u,
            spirvOp(3, spv::OpStore), 9u, middle,
            spirvOp(2, spv::OpBranch), 40u,
            spirvOp(2, spv::OpLabel), 40u,
        });
        words.insert(words.begin() + 7, preamble.begin() + 5, preamble.end());
        return words;
    };
    const auto first = module(32u);
    const auto second = module(33u);
    const auto normalizedFirst = normalizedOrEmpty(first, "a module with a 96-bit switch was rejected");
    const auto normalizedSecond = normalizedOrEmpty(second, "a module with a 96-bit switch was rejected");
    check(normalizedFirst != normalizedSecond, "96-bit switch cases with different middle literal words normalized to the same words");
    check(normalizedFirst == first && normalizedSecond == second, "normalization rewrote a module with a 96-bit switch");
}

void testTruncatedNamesAreRejected() {
    const auto module = computeModule(20u, {spirvOp(1, spv::OpName), spirvOp(4, spv::OpConstant), 2u, 5u, 1u}, {spirvOp(5, spv::OpIAdd), 2u, 12u, 5u, 5u, spirvOp(3, spv::OpStore), 9u, 12u});
    bool rejected = false;
    try {
        static_cast<void>(NormalizeSpirvConstants(module));
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "an OpName without a target was normalized");
}

void testUntypedResultsAtTheBoundAreRejected() {
    auto module = computeModule(20u, {}, {spirvOp(3, spv::OpStore), 9u, 9u});
    const auto at = static_cast<std::size_t>(std::distance(module.begin(), std::find(module.begin() + 5, module.end(), spirvOp(2, spv::OpTypeVoid))));
    bool rejected = false;
    try {
        module[at + 1u] = 20u;
        static_cast<void>(NormalizeSpirvConstants(module));
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "an OpTypeVoid whose result reaches the bound was normalized");
    module[at + 1u] = 19u;
    check(!normalizedOrEmpty(module, "an OpTypeVoid at bound - 1 was not normalized").empty(), "an OpTypeVoid at bound - 1 was rejected");
}

struct NumberingFixture {
    SpirvModule module;
    std::uint32_t typeVoid = 0;
    std::uint32_t typeBool = 0;
    std::uint32_t typeU32 = 0;
    std::uint32_t typeFloat = 0;
    std::uint32_t typeFunction = 0;
    std::uint32_t typePrivatePtr = 0;
    std::uint32_t lane = 0;
    std::uint32_t mainId = 0;

    NumberingFixture() {
        module.EmitCapability(spv::CapabilityShader);
        module.AddMemoryModel(spv::AddressingModelLogical, spv::MemoryModelGLSL450);
        typeVoid = module.Type(spv::OpTypeVoid);
        typeBool = module.Type(spv::OpTypeBool);
        typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
        typeFloat = module.Type(spv::OpTypeFloat, 32u);
        typeFunction = module.Type(spv::OpTypeFunction, typeVoid);
        typePrivatePtr = module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeU32);
        lane = module.DefineGlobalVariable(module.Type(spv::OpTypePointer, spv::StorageClassInput, typeU32), spv::StorageClassInput);
        module.AddAnnotation(spv::OpDecorate, lane, spv::DecorationBuiltIn, spv::BuiltInLocalInvocationIndex);
        mainId = module.AllocateId();
    }

    std::uint32_t U32(std::uint32_t value) { return module.Constant(spv::OpConstant, typeU32, value); }

    std::uint32_t Output(std::uint32_t pointerType) { return module.DefineGlobalVariable(pointerType, spv::StorageClassPrivate); }

    std::uint32_t Value(spv::Op op, std::uint32_t type, std::initializer_list<std::uint32_t> operands) {
        const auto result = module.AllocateId();
        std::vector<std::uint32_t> words{type, result};
        words.insert(words.end(), operands);
        module.AddFunction(op, std::span<const std::uint32_t>(words));
        return result;
    }

    std::uint32_t StorageBuffer(spv::Decoration decoration) {
        const auto array = module.DecoratedType(spv::OpTypeRuntimeArray, {{spv::OpDecorate, {spv::DecorationArrayStride, 4u}}}, typeU32);
        const auto block = module.DecoratedType(spv::OpTypeStruct, {{spv::OpDecorate, {spv::DecorationBlock}}, {spv::OpMemberDecorate, {0u, spv::DecorationOffset, 0u}}}, array);
        const auto variable = module.DefineGlobalVariable(module.Type(spv::OpTypePointer, spv::StorageClassStorageBuffer, block), spv::StorageClassStorageBuffer);
        if (decoration != spv::DecorationMax) module.AddAnnotation(spv::OpDecorate, variable, decoration);
        return variable;
    }

    std::uint32_t ElementPointer() { return module.Type(spv::OpTypePointer, spv::StorageClassStorageBuffer, typeU32); }

    std::uint32_t Begin() {
        module.EmitEntryPoint(spv::ExecutionModelGLCompute, mainId, "main", {lane});
        module.AddExecutionMode(mainId, spv::ExecutionModeLocalSize, 1u, 1u, 1u);
        module.AddFunction(spv::OpFunction, typeVoid, mainId, spv::FunctionControlMaskNone, typeFunction);
        return Label();
    }

    std::uint32_t Label() {
        const auto label = module.AllocateId();
        module.AddFunction(spv::OpLabel, label);
        return label;
    }

    void Store(std::uint32_t pointer, std::uint32_t value) { module.AddFunction(spv::OpStore, pointer, value); }

    void EndFunction() {
        module.AddFunction(spv::OpReturn);
        module.AddFunction(spv::OpFunctionEnd);
    }

    std::vector<std::uint32_t> End() {
        EndFunction();
        return module.Finalize();
    }
};

std::size_t countOf(const std::vector<std::uint32_t>& words, spv::Op op) {
    return instructionsOf(words, op).size();
}

std::uint32_t storedValue(const std::vector<std::uint32_t>& words, std::uint32_t pointer) {
    std::uint32_t value = 0;
    for (const auto& store : instructionsOf(words, spv::OpStore)) {
        if (store[1] == pointer) value = store[2];
    }
    return value;
}

std::vector<std::uint32_t> definitionOf(const std::vector<std::uint32_t>& words, spv::Op op, std::uint32_t id) {
    for (const auto& instruction : instructionsOf(words, op)) {
        if (instruction.size() > 2u && instruction[2] == id) return instruction;
    }
    return {};
}

std::map<std::uint32_t, std::uint32_t> scalarConstantsOf(const std::vector<std::uint32_t>& words) {
    std::map<std::uint32_t, std::uint32_t> constants;
    for (const auto& constant : instructionsOf(words, spv::OpConstant)) constants.emplace(constant[2], constant[3]);
    for (const auto& constant : instructionsOf(words, spv::OpConstantTrue)) constants.emplace(constant[2], 1u);
    for (const auto& constant : instructionsOf(words, spv::OpConstantFalse)) constants.emplace(constant[2], 0u);
    return constants;
}

std::vector<std::uint32_t> dominatedValuesModule(std::uint32_t& firstTest, std::uint32_t& secondOutput) {
    NumberingFixture f;
    const auto mask = f.U32(0x7fffffffu);
    const auto infinity = f.U32(0x7f800000u);
    const auto zero = f.U32(0u);
    const auto ten = f.U32(10u);
    const auto first = f.Output(f.typePrivatePtr);
    secondOutput = f.Output(f.typePrivatePtr);
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto masked = f.Value(spv::OpBitwiseAnd, f.typeU32, {lane, mask});
    firstTest = f.Value(spv::OpUGreaterThan, f.typeBool, {masked, infinity});
    const auto chosen = f.Value(spv::OpSelect, f.typeU32, {firstTest, f.U32(2u), f.U32(3u)});
    f.Store(first, chosen);
    const auto outer = f.Value(spv::OpINotEqual, f.typeBool, {lane, zero});
    const auto then = f.module.AllocateId();
    const auto nested = f.module.AllocateId();
    const auto innerMerge = f.module.AllocateId();
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, outer, then, merge);
    f.module.AddFunction(spv::OpLabel, then);
    const auto inner = f.Value(spv::OpULessThan, f.typeBool, {lane, ten});
    f.module.AddFunction(spv::OpSelectionMerge, innerMerge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, inner, nested, innerMerge);
    f.module.AddFunction(spv::OpLabel, nested);
    const auto again = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto maskedAgain = f.Value(spv::OpBitwiseAnd, f.typeU32, {mask, again});
    const auto testAgain = f.Value(spv::OpUGreaterThan, f.typeBool, {maskedAgain, infinity});
    const auto chosenAgain = f.Value(spv::OpSelect, f.typeU32, {testAgain, f.U32(4u), f.U32(5u)});
    f.Store(secondOutput, chosenAgain);
    f.module.AddFunction(spv::OpBranch, innerMerge);
    f.module.AddFunction(spv::OpLabel, innerMerge);
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, merge);
    return f.End();
}

void testDominatedValuesAreNumberedOnce() {
    std::uint32_t test = 0;
    std::uint32_t second = 0;
    const auto specialized = SpecializeSpirv(dominatedValuesModule(test, second));
    if (!SpirvValueNumbering()) {
        check(countOf(specialized, spv::OpBitwiseAnd) == 2u && countOf(specialized, spv::OpUGreaterThan) == 2u && countOf(specialized, spv::OpLoad) == 2u, "without value numbering a dominated value or reload was numbered as the dominating one");
        const auto selected = definitionOf(specialized, spv::OpSelect, storedValue(specialized, second));
        check(selected.size() == 6u && selected[3] != test, "without value numbering the nested store selects on the entry block's test");
        return;
    }
    check(countOf(specialized, spv::OpBitwiseAnd) == 1u, "a dominated BitwiseAnd with swapped operands was not numbered as the dominating one");
    check(countOf(specialized, spv::OpUGreaterThan) == 1u, "a dominated UGreaterThan of a numbered operand was not numbered as the dominating one");
    check(countOf(specialized, spv::OpLoad) == 1u, "a dominated reload of an input builtin was not numbered as the dominating load");
    const auto selected = definitionOf(specialized, spv::OpSelect, storedValue(specialized, second));
    check(selected.size() == 6u && selected[3] == test, "the nested store does not select on the entry block's test");
}

std::vector<std::uint32_t> siblingValuesModule() {
    NumberingFixture f;
    const auto mask = f.U32(0x7fffffffu);
    const auto infinity = f.U32(0x7f800000u);
    const auto zero = f.U32(0u);
    const std::array outputs{f.Output(f.typePrivatePtr), f.Output(f.typePrivatePtr)};
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto outer = f.Value(spv::OpINotEqual, f.typeBool, {lane, zero});
    const std::array arms{f.module.AllocateId(), f.module.AllocateId()};
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, outer, arms[0], arms[1]);
    for (std::size_t arm = 0; arm < arms.size(); ++arm) {
        f.module.AddFunction(spv::OpLabel, arms[arm]);
        const auto masked = f.Value(spv::OpBitwiseAnd, f.typeU32, {lane, mask});
        const auto test = f.Value(spv::OpUGreaterThan, f.typeBool, {masked, infinity});
        f.Store(outputs[arm], f.Value(spv::OpSelect, f.typeU32, {test, f.U32(2u), f.U32(3u)}));
        f.module.AddFunction(spv::OpBranch, merge);
    }
    f.module.AddFunction(spv::OpLabel, merge);
    return f.End();
}

void testSiblingValuesStayApart() {
    const auto specialized = SpecializeSpirv(siblingValuesModule());
    check(countOf(specialized, spv::OpBitwiseAnd) == 2u, "a BitwiseAnd was numbered as one in a sibling branch");
    check(countOf(specialized, spv::OpUGreaterThan) == 2u, "a UGreaterThan was numbered as one in a sibling branch");
    check(countOf(specialized, spv::OpSelect) == 2u, "a Select was numbered as one in a sibling branch");
}

struct InvariantLoadIds {
    std::uint32_t readOnly = 0;
    std::uint32_t writable = 0;
    std::uint32_t local = 0;
    std::uint32_t lane = 0;
};

std::vector<std::uint32_t> invariantLoadsModule(InvariantLoadIds& ids) {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto element = f.ElementPointer();
    ids.readOnly = f.StorageBuffer(spv::DecorationNonWritable);
    const auto aliased = f.StorageBuffer(spv::DecorationAliased);
    ids.writable = f.StorageBuffer(spv::DecorationMax);
    ids.lane = f.lane;
    const auto localPointer = f.module.Type(spv::OpTypePointer, spv::StorageClassFunction, f.typeU32);
    f.Begin();
    ids.local = f.module.AllocateId();
    f.module.AddFunction(spv::OpVariable, localPointer, ids.local, spv::StorageClassFunction);
    const auto readSlot = f.Value(spv::OpAccessChain, element, {ids.readOnly, zero, zero});
    const auto readFirst = f.Value(spv::OpLoad, f.typeU32, {readSlot});
    const auto aliasedSlot = f.Value(spv::OpAccessChain, element, {aliased, zero, zero});
    f.Store(aliasedSlot, readFirst);
    const auto readSlotAgain = f.Value(spv::OpAccessChain, element, {ids.readOnly, zero, zero});
    const auto readSecond = f.Value(spv::OpLoad, f.typeU32, {readSlotAgain});
    const auto writableSlot = f.Value(spv::OpAccessChain, element, {ids.writable, zero, zero});
    const auto writableFirst = f.Value(spv::OpLoad, f.typeU32, {writableSlot});
    f.Store(aliasedSlot, writableFirst);
    const auto writableSlotAgain = f.Value(spv::OpAccessChain, element, {ids.writable, zero, zero});
    const auto writableSecond = f.Value(spv::OpLoad, f.typeU32, {writableSlotAgain});
    f.Store(ids.local, readFirst);
    const auto localFirst = f.Value(spv::OpLoad, f.typeU32, {ids.local});
    f.Store(ids.local, writableFirst);
    const auto localSecond = f.Value(spv::OpLoad, f.typeU32, {ids.local});
    const auto laneFirst = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto laneSecond = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto volatileAccess = static_cast<std::uint32_t>(spv::MemoryAccessVolatileMask);
    const auto volatileFirst = f.Value(spv::OpLoad, f.typeU32, {readSlot, volatileAccess});
    const auto volatileSecond = f.Value(spv::OpLoad, f.typeU32, {readSlot, volatileAccess});
    auto sum = readFirst;
    for (const auto value : {readSecond, writableFirst, writableSecond, localFirst, localSecond, laneFirst, laneSecond, volatileFirst, volatileSecond}) sum = f.Value(spv::OpIAdd, f.typeU32, {sum, value});
    f.Store(aliasedSlot, sum);
    return f.End();
}

void testOnlyInvariantLoadsAreNumbered() {
    InvariantLoadIds ids;
    const auto specialized = SpecializeSpirv(invariantLoadsModule(ids));
    std::map<std::uint32_t, std::uint32_t> bases;
    for (const auto& chain : instructionsOf(specialized, spv::OpAccessChain)) bases[chain[2]] = chain[3];
    std::map<std::pair<std::uint32_t, bool>, std::size_t> loads;
    for (const auto& load : instructionsOf(specialized, spv::OpLoad)) {
        const auto base = bases.contains(load[3]) ? bases.at(load[3]) : load[3];
        const bool volatileLoad = load.size() > 4u && (load[4] & static_cast<std::uint32_t>(spv::MemoryAccessVolatileMask)) != 0u;
        ++loads[{base, volatileLoad}];
    }
    if (!SpirvValueNumbering()) {
        check(loads[{ids.readOnly, false}] == 2u && loads[{ids.lane, false}] == 2u && countOf(specialized, spv::OpAccessChain) == 5u, "without value numbering a load or an access chain was numbered as an earlier one");
        return;
    }
    check(loads[{ids.readOnly, false}] == 1u, "two loads of a NonWritable buffer element around a store to an Aliased buffer were not numbered as one");
    check(loads[{ids.readOnly, true}] == 2u, "two volatile loads were numbered as one");
    check(loads[{ids.writable, false}] == 2u, "two loads of a writable buffer element around a store were numbered as one");
    check(loads[{ids.local, false}] == 2u, "two loads of a function variable were numbered as one");
    check(loads[{ids.lane, false}] == 1u, "two loads of an input builtin were not numbered as one");
    check(countOf(specialized, spv::OpAccessChain) == 3u, "identical access chains into one buffer were not numbered as one");
}

std::vector<std::uint32_t> unnumberedOperationsModule() {
    NumberingFixture f;
    f.module.EmitCapability(spv::CapabilityGroupNonUniformBallot);
    const auto zero = f.U32(0u);
    const auto scope = f.U32(static_cast<std::uint32_t>(spv::ScopeSubgroup));
    const auto typeBallot = f.module.Type(spv::OpTypeVector, f.typeU32, 4u);
    const auto typeVector = f.module.Type(spv::OpTypeVector, f.typeFloat, 4u);
    const auto typeCoordinate = f.module.Type(spv::OpTypeVector, f.typeU32, 2u);
    const auto typeImage = f.module.Type(spv::OpTypeImage, f.typeFloat, spv::Dim2D, 0u, 0u, 0u, 1u, spv::ImageFormatUnknown);
    const auto image = f.module.DefineGlobalVariable(f.module.Type(spv::OpTypePointer, spv::StorageClassUniformConstant, typeImage), spv::StorageClassUniformConstant);
    const auto typeHelper = f.module.Type(spv::OpTypeFunction, f.typeU32);
    const auto ballotPtr = f.module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeBallot);
    const auto floatPtr = f.module.Type(spv::OpTypePointer, spv::StorageClassPrivate, f.typeFloat);
    const auto vectorPtr = f.module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeVector);
    const auto helper = f.module.AllocateId();
    const auto entry = f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto condition = f.Value(spv::OpINotEqual, f.typeBool, {lane, zero});
    for (int repeat = 0; repeat < 2; ++repeat) f.Store(f.Output(ballotPtr), f.Value(spv::OpGroupNonUniformBallot, typeBallot, {scope, condition}));
    for (int repeat = 0; repeat < 2; ++repeat) f.Store(f.Output(f.typePrivatePtr), f.Value(spv::OpFunctionCall, f.typeU32, {helper}));
    const auto real = f.Value(spv::OpConvertUToF, f.typeFloat, {lane});
    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto exact = f.Value(spv::OpFMul, f.typeFloat, {real, real});
        f.module.AddAnnotation(spv::OpDecorate, exact, spv::DecorationNoContraction);
        f.Store(f.Output(floatPtr), exact);
    }
    for (int repeat = 0; repeat < 2; ++repeat) f.Store(f.Output(floatPtr), f.Value(spv::OpFMul, f.typeFloat, {real, real}));
    const auto coordinate = f.Value(spv::OpCompositeConstruct, typeCoordinate, {lane, lane});
    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto loaded = f.Value(spv::OpLoad, typeImage, {image});
        f.Store(f.Output(vectorPtr), f.Value(spv::OpImageFetch, typeVector, {loaded, coordinate}));
    }
    const auto left = f.module.AllocateId();
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, condition, left, merge);
    f.module.AddFunction(spv::OpLabel, left);
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, merge);
    for (int repeat = 0; repeat < 2; ++repeat) f.Store(f.Output(f.typePrivatePtr), f.Value(spv::OpPhi, f.typeU32, {f.U32(2u), entry, f.U32(3u), left}));
    f.EndFunction();
    f.module.AddFunction(spv::OpFunction, f.typeU32, helper, spv::FunctionControlMaskNone, typeHelper);
    f.Label();
    f.module.AddFunction(spv::OpReturnValue, f.U32(7u));
    f.module.AddFunction(spv::OpFunctionEnd);
    return f.module.Finalize();
}

void testUnnumberedOperations() {
    const auto specialized = SpecializeSpirv(unnumberedOperationsModule());
    check(countOf(specialized, spv::OpGroupNonUniformBallot) == 2u, "a subgroup ballot was numbered");
    check(countOf(specialized, spv::OpFunctionCall) == 2u, "a function call was numbered");
    check(countOf(specialized, spv::OpPhi) == 2u, "a phi was numbered");
    check(countOf(specialized, spv::OpFMul) == 4u, "a float multiplication was numbered");
    check(countOf(specialized, spv::OpImageFetch) == 2u, "an image fetch was numbered");
    check(countOf(specialized, spv::OpLoad) == 3u, "a load of an image was numbered");
}

std::vector<std::uint32_t> constantValuesModule() {
    return computeModule(40u, {spirvOp(4, spv::OpConstant), 2u, 20u, 7u, spirvOp(4, spv::OpConstant), 2u, 21u, 7u}, {
        spirvOp(4, spv::OpLoad), 2u, 12u, 9u,
        spirvOp(5, spv::OpIAdd), 2u, 13u, 12u, 20u,
        spirvOp(5, spv::OpIAdd), 2u, 14u, 21u, 12u,
        spirvOp(3, spv::OpStore), 9u, 13u,
        spirvOp(3, spv::OpStore), 9u, 14u,
    });
}

void testNumberingUsesConstantValues() {
    const auto specialized = SpecializeSpirv(constantValuesModule());
    const auto stores = instructionsOf(specialized, spv::OpStore);
    if (!SpirvValueNumbering()) {
        check(countOf(specialized, spv::OpIAdd) == 2u, "without value numbering additions of two constants with one value were numbered as one");
        return;
    }
    check(countOf(specialized, spv::OpIAdd) == 1u, "additions of two constants with one value were not numbered as one");
    check(stores.size() == 2u && stores[0][2] == 13u && stores[1][2] == 13u, "a store does not use the numbered addition");
}

std::vector<std::uint32_t> everyUseModule(std::uint32_t& firstChain, std::uint32_t& firstMask) {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto one = f.U32(1u);
    const auto three = f.U32(3u);
    const auto element = f.ElementPointer();
    const auto counter = f.StorageBuffer(spv::DecorationMax);
    const auto output = f.Output(f.typePrivatePtr);
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    firstChain = f.Value(spv::OpAccessChain, element, {counter, zero, zero});
    const auto firstSum = f.Value(spv::OpAtomicIAdd, f.typeU32, {firstChain, one, zero, one});
    const auto secondChain = f.Value(spv::OpAccessChain, element, {counter, zero, zero});
    const auto secondSum = f.Value(spv::OpAtomicIAdd, f.typeU32, {secondChain, one, zero, one});
    firstMask = f.Value(spv::OpBitwiseAnd, f.typeU32, {lane, three});
    f.Store(output, firstMask);
    const auto secondMask = f.Value(spv::OpBitwiseAnd, f.typeU32, {lane, three});
    const std::array cases{f.module.AllocateId(), f.module.AllocateId()};
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpSwitch, secondMask, merge, 0u, cases[0], 1u, cases[1]);
    f.module.AddFunction(spv::OpLabel, cases[0]);
    f.Store(output, firstSum);
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, cases[1]);
    f.Store(output, secondSum);
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, merge);
    return f.End();
}

std::vector<std::uint32_t> copiedUsesModule(bool literalIds) {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto one = f.U32(1u);
    const auto element = f.ElementPointer();
    const auto counter = f.StorageBuffer(spv::DecorationMax);
    const auto output = f.Output(f.typePrivatePtr);
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto chain = f.Value(spv::OpCopyObject, element, {f.Value(spv::OpAccessChain, element, {counter, zero, zero})});
    const auto sum = f.Value(spv::OpAtomicIAdd, f.typeU32, {chain, one, zero, one});
    const auto selector = f.Value(spv::OpCopyObject, f.typeU32, {f.Value(spv::OpBitwiseAnd, f.typeU32, {lane, f.U32(3u)})});
    if (literalIds) {
        f.module.AddAnnotation(spv::OpDecorate, counter, spv::DecorationDescriptorSet, chain);
        f.module.AddAnnotation(spv::OpDecorate, counter, spv::DecorationBinding, selector);
    }
    const auto taken = f.module.AllocateId();
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpSwitch, selector, merge, 0u, taken);
    f.module.AddFunction(spv::OpLabel, taken);
    f.Store(output, sum);
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, merge);
    return f.End();
}

void testNumberingReachesEveryUse() {
    std::uint32_t chain = 0;
    std::uint32_t mask = 0;
    const auto specialized = SpecializeSpirv(everyUseModule(chain, mask));
    const auto copies = countOf(SpecializeSpirv(copiedUsesModule(false)), spv::OpCopyObject);
    const auto literalCopies = countOf(SpecializeSpirv(copiedUsesModule(true)), spv::OpCopyObject);
    if (!SpirvValueNumbering()) {
        check(copies == 2u && literalCopies == 2u, "without value numbering a copy feeding an atomic or a switch was removed");
        check(countOf(specialized, spv::OpAccessChain) == 2u && countOf(specialized, spv::OpBitwiseAnd) == 2u, "without value numbering a dominated access chain or mask was numbered");
        return;
    }
    check(copies == 0u, "a copy feeding an atomic or a switch was left behind");
    check(literalCopies == 0u, "a copy whose id a decoration literal repeats was left behind");
    const auto atomics = instructionsOf(specialized, spv::OpAtomicIAdd);
    const auto switches = instructionsOf(specialized, spv::OpSwitch);
    check(countOf(specialized, spv::OpCopyObject) == 0u, "a numbered value feeding an atomic or a switch was left as a copy");
    check(countOf(specialized, spv::OpAccessChain) == 1u && countOf(specialized, spv::OpBitwiseAnd) == 1u, "a dominated access chain or mask was not numbered");
    check(atomics.size() == 2u && atomics[0][3] == chain && atomics[1][3] == chain, "an atomic does not use the numbered access chain");
    check(switches.size() == 1u && switches[0][1] == mask, "the switch does not select on the numbered mask");
}

struct IdentityCase {
    std::uint32_t output = 0;
    std::optional<std::uint32_t> constant;
    std::uint32_t same = 0;
    const char* what = "";
    bool gated = false;
};

std::vector<std::uint32_t> identicalOperandsModule(std::vector<IdentityCase>& cases, std::uint32_t& compared) {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto truth = f.module.Constant(spv::OpConstantTrue, f.typeBool);
    const auto falsehood = f.module.Constant(spv::OpConstantFalse, f.typeBool);
    const auto boolPtr = f.module.Type(spv::OpTypePointer, spv::StorageClassPrivate, f.typeBool);
    const auto typeI32 = f.module.Type(spv::OpTypeInt, 32u, 1u);
    struct Planned {
        spv::Op op;
        bool boolean;
        bool predicate;
        std::optional<std::uint32_t> constant;
        bool keepsOperand;
        const char* what;
    };
    const Planned planned[] = {
        {spv::OpIEqual, true, false, 1u, false, "x == x did not fold to true"},
        {spv::OpUGreaterThanEqual, true, false, 1u, false, "x >= x did not fold to true"},
        {spv::OpSGreaterThanEqual, true, false, 1u, false, "signed x >= x did not fold to true"},
        {spv::OpULessThanEqual, true, false, 1u, false, "x <= x did not fold to true"},
        {spv::OpSLessThanEqual, true, false, 1u, false, "signed x <= x did not fold to true"},
        {spv::OpINotEqual, true, false, 0u, false, "x != x did not fold to false"},
        {spv::OpUGreaterThan, true, false, 0u, false, "x > x did not fold to false"},
        {spv::OpSGreaterThan, true, false, 0u, false, "signed x > x did not fold to false"},
        {spv::OpULessThan, true, false, 0u, false, "x < x did not fold to false"},
        {spv::OpSLessThan, true, false, 0u, false, "signed x < x did not fold to false"},
        {spv::OpISub, false, false, 0u, false, "x - x did not fold to zero"},
        {spv::OpBitwiseXor, false, false, 0u, false, "x ^ x did not fold to zero"},
        {spv::OpBitwiseAnd, false, false, std::nullopt, true, "x & x did not fold to x"},
        {spv::OpBitwiseOr, false, false, std::nullopt, true, "x | x did not fold to x"},
        {spv::OpLogicalEqual, true, true, 1u, false, "a logical x == x did not fold to true"},
        {spv::OpLogicalNotEqual, true, true, 0u, false, "a logical x != x did not fold to false"},
        {spv::OpLogicalAnd, true, true, std::nullopt, true, "x && x did not fold to x"},
        {spv::OpLogicalOr, true, true, std::nullopt, true, "x || x did not fold to x"},
    };
    std::vector<std::uint32_t> outputs;
    for (const auto& item : planned) outputs.push_back(f.Output(item.boolean ? boolPtr : f.typePrivatePtr));
    const auto andFalse = f.Output(boolPtr);
    const auto orTrue = f.Output(boolPtr);
    const auto floatCompare = f.Output(boolPtr);
    const auto signedSub = f.Output(f.module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeI32));
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto predicate = f.Value(spv::OpINotEqual, f.typeBool, {lane, zero});
    for (std::size_t index = 0; index < std::size(planned); ++index) {
        const auto& item = planned[index];
        const auto operand = item.predicate ? predicate : lane;
        const auto result = f.Value(item.op, item.boolean ? f.typeBool : f.typeU32, {operand, operand});
        f.Store(outputs[index], result);
        cases.push_back({outputs[index], item.constant, item.keepsOperand ? operand : 0u, item.what});
    }
    f.Store(andFalse, f.Value(spv::OpLogicalAnd, f.typeBool, {predicate, falsehood}));
    cases.push_back({andFalse, 0u, 0u, "x && false did not fold to false", true});
    f.Store(orTrue, f.Value(spv::OpLogicalOr, f.typeBool, {truth, predicate}));
    cases.push_back({orTrue, 1u, 0u, "true || x did not fold to true"});
    const auto real = f.Value(spv::OpBitcast, f.typeFloat, {lane});
    compared = f.Value(spv::OpFOrdEqual, f.typeBool, {real, real});
    f.Store(floatCompare, compared);
    f.Store(signedSub, f.Value(spv::OpISub, typeI32, {lane, lane}));
    cases.push_back({signedSub, 0u, 0u, "a signed x - x of an unsigned operand did not fold to zero"});
    return f.End();
}

void testIdenticalOperandsFold() {
    std::vector<IdentityCase> cases;
    std::uint32_t compared = 0;
    const auto specialized = SpecializeSpirv(identicalOperandsModule(cases, compared));
    const auto constants = scalarConstantsOf(specialized);
    const bool numbering = SpirvValueNumbering();
    for (const auto& item : cases) {
        const auto stored = storedValue(specialized, item.output);
        if (!numbering && item.gated && PipelineSpecialization::SrtGuardGate()) check(constants.contains(stored) && constants.at(stored) == 0u, "without value numbering but with the SRT guard gate a LogicalAnd with a false operand did not fold to false");
        else if (!numbering) check(stored != 0u && !constants.contains(stored) && stored != item.same, "without value numbering an operation on two identical operands or on a true or false operand was folded");
        else if (item.constant.has_value()) check(constants.contains(stored) && constants.at(stored) == *item.constant, item.what);
        else check(stored == item.same, item.what);
    }
    check(!definitionOf(specialized, spv::OpFOrdEqual, compared).empty(), "a float comparison of one value with itself was folded");
}

void testNumberingIsStableAndDeterministic() {
    std::uint32_t first = 0;
    std::uint32_t second = 0;
    InvariantLoadIds ids;
    std::vector<IdentityCase> cases;
    const std::vector<std::vector<std::uint32_t>> modules{
        dominatedValuesModule(first, second), siblingValuesModule(), invariantLoadsModule(ids), unnumberedOperationsModule(),
        constantValuesModule(), everyUseModule(first, second), identicalOperandsModule(cases, first),
    };
    for (const auto& module : modules) {
        const auto once = SpecializeSpirv(module);
        check(SpecializeSpirv(module) == once, "two specializations of one module gave different words");
        check(SpecializeSpirv(once) == once, "specializing a value-numbered module again changed it");
    }
}

std::vector<std::uint32_t> foldedAfterNumberingModule(std::uint32_t& slot) {
    NumberingFixture f;
    const auto element = f.ElementPointer();
    const auto table = f.StorageBuffer(spv::DecorationMax);
    f.Begin();
    const auto first = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto second = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto same = f.Value(spv::OpIEqual, f.typeBool, {first, second});
    slot = f.Value(spv::OpAccessChain, element, {table, f.U32(0u), f.U32(0u)});
    const auto then = f.module.AllocateId();
    const auto other = f.module.AllocateId();
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, same, then, other);
    f.module.AddFunction(spv::OpLabel, then);
    f.Store(slot, f.U32(7u));
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, other);
    f.Store(slot, f.U32(9u));
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, merge);
    return f.End();
}

void testConditionsFoldedAfterNumberingArePruned() {
    std::uint32_t slot = 0;
    const auto specialized = SpecializeSpirv(foldedAfterNumberingModule(slot));
    check(SpecializeSpirv(specialized) == specialized, "specializing a module whose branch condition folds only after numbering again changed it");
    if (!SpirvValueNumbering()) {
        check(countOf(specialized, spv::OpBranchConditional) == 1u && countOf(specialized, spv::OpStore) == 2u, "without value numbering a comparison of two loads of one invariant input was folded");
        return;
    }
    const auto constants = scalarConstantsOf(specialized);
    const auto stored = storedValue(specialized, slot);
    check(countOf(specialized, spv::OpBranchConditional) == 0u && countOf(specialized, spv::OpSelectionMerge) == 0u, "a branch whose condition folds only after numbering was kept");
    check(countOf(specialized, spv::OpStore) == 1u && constants.contains(stored) && constants.at(stored) == 7u, "the branch on a numbered comparison does not store the value of its true arm alone");
}

std::vector<std::uint32_t> deadExtractModule(bool truncated) {
    NumberingFixture f;
    const auto pair = f.module.Type(spv::OpTypeVector, f.typeU32, 2u);
    const auto output = f.Output(f.typePrivatePtr);
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto vector = f.Value(spv::OpCompositeConstruct, pair, {lane, lane});
    const auto dead = f.Value(spv::OpCompositeExtract, f.typeU32, {vector, 0u});
    f.Store(output, lane);
    auto words = f.End();
    if (!truncated) return words;
    for (std::size_t cursor = 5; cursor < words.size() && (words[cursor] >> 16u) != 0u; cursor += words[cursor] >> 16u) {
        if ((words[cursor] & 0xffffu) != spv::OpCompositeExtract || words[cursor + 2u] != dead) continue;
        words[cursor] = spirvOp(3, spv::OpCompositeExtract);
        words.erase(words.begin() + static_cast<std::ptrdiff_t>(cursor + 3u), words.begin() + static_cast<std::ptrdiff_t>(cursor + 5u));
        break;
    }
    return words;
}

void testDeadValuesAreNotDecodedWithoutCopies() {
    const auto expected = SpecializeSpirv(deadExtractModule(false));
    std::vector<std::uint32_t> specialized;
    try {
        specialized = SpecializeSpirv(deadExtractModule(true));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    check(!specialized.empty(), "a dead value that ends before its operands stopped the specialization of a module without copies");
    check(specialized == expected && countOf(specialized, spv::OpCompositeExtract) == 0u, "a dead value that ends before its operands was kept or changed the specialized module");
}

std::vector<std::uint32_t> emptyArmModule(bool armTargetsMerge, std::uint32_t& entry, std::uint32_t& arm) {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto output = f.Output(f.typePrivatePtr);
    entry = f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto condition = f.Value(spv::OpINotEqual, f.typeBool, {lane, zero});
    const auto then = f.module.AllocateId();
    arm = f.module.AllocateId();
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    if (armTargetsMerge) {
        f.module.AddFunction(spv::OpBranchConditional, condition, arm, merge);
        f.module.AddFunction(spv::OpLabel, arm);
        f.module.AddFunction(spv::OpBranch, merge);
        f.module.AddFunction(spv::OpLabel, merge);
        f.Store(output, f.Value(spv::OpPhi, f.typeU32, {f.U32(2u), entry, f.U32(3u), arm}));
        return f.End();
    }
    f.module.AddFunction(spv::OpBranchConditional, condition, then, arm);
    f.module.AddFunction(spv::OpLabel, then);
    const auto sum = f.Value(spv::OpIAdd, f.typeU32, {lane, f.U32(1u)});
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, arm);
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, merge);
    f.Store(output, f.Value(spv::OpPhi, f.typeU32, {sum, then, f.U32(2u), arm}));
    return f.End();
}

void testEmptyArmsAreSpliced() {
    std::uint32_t entry = 0;
    std::uint32_t arm = 0;
    const auto specialized = SpecializeSpirv(emptyArmModule(false, entry, arm));
    const auto phis = instructionsOf(specialized, spv::OpPhi);
    const auto branches = instructionsOf(specialized, spv::OpBranchConditional);
    bool armLabelKept = false;
    for (const auto& label : instructionsOf(specialized, spv::OpLabel)) armLabelKept |= label[1] == arm;
    if (!switchedOn("APS5_SPIRV_CFG_CLEANUP")) {
        check(armLabelKept && countOf(specialized, spv::OpLabel) == 4u && phis.size() == 1u && phis[0].size() == 7u && (phis[0][4] == arm || phis[0][6] == arm), "without block cleanup an empty selection arm was spliced");
        return;
    }
    check(countOf(specialized, spv::OpLabel) == 3u, "an empty selection arm that only branches to the merge block was kept");
    check(!armLabelKept, "the label of a spliced empty arm was kept");
    check(phis.size() == 1u && phis[0].size() == 7u && phis[0][6] == entry, "the merge phi does not name the selection header for the spliced arm");
    check(branches.size() == 1u && (branches[0][2] == phis[0][4] || branches[0][3] == phis[0][4]) && (branches[0][2] != arm && branches[0][3] != arm), "the selection header still branches to the spliced arm");
}

void testPhiPredecessorsStayDistinct() {
    std::uint32_t entry = 0;
    std::uint32_t arm = 0;
    const auto specialized = SpecializeSpirv(emptyArmModule(true, entry, arm));
    bool armLabelKept = false;
    for (const auto& label : instructionsOf(specialized, spv::OpLabel)) armLabelKept |= label[1] == arm;
    const auto phis = instructionsOf(specialized, spv::OpPhi);
    check(armLabelKept && countOf(specialized, spv::OpLabel) == 3u, "an empty arm whose header already branches to the merge was spliced into a phi with two values from one block");
    check(phis.size() == 1u && phis[0].size() == 7u && phis[0][4] == entry && phis[0][6] == arm, "the merge phi of a kept empty arm changed its predecessors");
}

std::vector<std::uint32_t> emptyThenModule(std::uint32_t version, bool maximal, std::uint32_t& arm) {
    NumberingFixture f;
    const auto output = f.Output(f.typePrivatePtr);
    f.Begin();
    if (maximal) {
        f.module.EmitExtension("SPV_KHR_maximal_reconvergence");
        f.module.AddExecutionMode(f.mainId, spv::ExecutionModeMaximallyReconvergesKHR);
    }
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto condition = f.Value(spv::OpIEqual, f.typeBool, {lane, f.U32(0u)});
    arm = f.module.AllocateId();
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, condition, arm, merge);
    f.module.AddFunction(spv::OpLabel, arm);
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, merge);
    f.Store(output, lane);
    auto words = f.End();
    words[1] = version;
    return words;
}

void testSplicedArmsKeepDistinctTargets() {
    struct Case {
        std::uint32_t version;
        bool maximal;
        bool splices;
        const char* what;
    };
    const bool cleanup = switchedOn("APS5_SPIRV_CFG_CLEANUP");
    const std::array cases{
        Case{0x00010500u, false, cleanup, "SPIR-V 1.5"},
        Case{0x00010600u, false, false, "SPIR-V 1.6"},
        Case{0x00010500u, true, false, "SPIR-V 1.5 with MaximallyReconvergesKHR"},
    };
    for (const auto& item : cases) {
        std::uint32_t arm = 0;
        const auto specialized = SpecializeSpirv(emptyThenModule(item.version, item.maximal, arm));
        const auto branches = instructionsOf(specialized, spv::OpBranchConditional);
        bool armLabelKept = false;
        for (const auto& label : instructionsOf(specialized, spv::OpLabel)) armLabelKept |= label[1] == arm;
        const std::string context = std::string(" (") + item.what + ")";
        check(!item.splices || !armLabelKept, ("an empty arm whose selection header also branches to the merge was kept" + context).c_str());
        check(item.splices || (armLabelKept && branches.size() == 1u && branches[0][2] != branches[0][3]), ("an empty arm was spliced into a conditional branch whose true and false labels are the same" + context).c_str());
        check(SpecializeSpirv(specialized) == specialized, ("specializing a module with a kept or spliced empty arm again changed it" + context).c_str());
    }
}

std::vector<std::uint32_t> straightLineModule(std::uint32_t& output, std::uint32_t& sum) {
    NumberingFixture f;
    output = f.Output(f.typePrivatePtr);
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const std::array blocks{f.module.AllocateId(), f.module.AllocateId(), f.module.AllocateId()};
    f.module.AddFunction(spv::OpBranch, blocks[0]);
    f.module.AddFunction(spv::OpLabel, blocks[0]);
    sum = f.Value(spv::OpIAdd, f.typeU32, {lane, f.U32(1u)});
    f.module.AddFunction(spv::OpBranch, blocks[1]);
    f.module.AddFunction(spv::OpLabel, blocks[1]);
    f.Store(output, sum);
    f.module.AddFunction(spv::OpBranch, blocks[2]);
    f.module.AddFunction(spv::OpLabel, blocks[2]);
    return f.End();
}

void testStraightLineBlocksMerge() {
    std::uint32_t output = 0;
    std::uint32_t sum = 0;
    const auto specialized = SpecializeSpirv(straightLineModule(output, sum));
    if (!switchedOn("APS5_SPIRV_CFG_CLEANUP")) check(countOf(specialized, spv::OpLabel) == 4u && countOf(specialized, spv::OpBranch) == 3u, "without block cleanup a chain of blocks that each have one predecessor was merged");
    else check(countOf(specialized, spv::OpLabel) == 1u && countOf(specialized, spv::OpBranch) == 0u, "a chain of blocks that each have one predecessor was not merged into one block");
    check(storedValue(specialized, output) == sum && countOf(specialized, spv::OpIAdd) == 1u, "merging straight-line blocks lost or changed their instructions");
}

std::vector<std::uint32_t> structuralBlocksModule(std::vector<std::uint32_t>& kept) {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto output = f.Output(f.typePrivatePtr);
    const auto entry = f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto condition = f.Value(spv::OpINotEqual, f.typeBool, {lane, zero});
    const auto inner = f.Value(spv::OpULessThan, f.typeBool, {lane, f.U32(10u)});
    const auto then = f.module.AllocateId();
    const auto nested = f.module.AllocateId();
    const auto innerMerge = f.module.AllocateId();
    const auto outerMerge = f.module.AllocateId();
    const auto header = f.module.AllocateId();
    const auto body = f.module.AllocateId();
    const auto continueTarget = f.module.AllocateId();
    const auto loopMerge = f.module.AllocateId();
    kept = {entry, then, nested, innerMerge, outerMerge, header, body, continueTarget, loopMerge};
    f.module.AddFunction(spv::OpSelectionMerge, outerMerge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, condition, then, outerMerge);
    f.module.AddFunction(spv::OpLabel, then);
    f.module.AddFunction(spv::OpSelectionMerge, innerMerge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, inner, nested, innerMerge);
    f.module.AddFunction(spv::OpLabel, nested);
    f.Store(output, lane);
    f.module.AddFunction(spv::OpBranch, innerMerge);
    f.module.AddFunction(spv::OpLabel, innerMerge);
    f.module.AddFunction(spv::OpBranch, outerMerge);
    f.module.AddFunction(spv::OpLabel, outerMerge);
    f.module.AddFunction(spv::OpBranch, header);
    f.module.AddFunction(spv::OpLabel, header);
    f.module.AddFunction(spv::OpLoopMerge, loopMerge, continueTarget, spv::LoopControlMaskNone);
    f.module.AddFunction(spv::OpBranch, body);
    f.module.AddFunction(spv::OpLabel, body);
    f.Store(output, zero);
    f.module.AddFunction(spv::OpBranchConditional, condition, continueTarget, loopMerge);
    f.module.AddFunction(spv::OpLabel, continueTarget);
    f.module.AddFunction(spv::OpBranch, header);
    f.module.AddFunction(spv::OpLabel, loopMerge);
    return f.End();
}

void testStructuralBlocksStay() {
    std::vector<std::uint32_t> kept;
    const auto specialized = SpecializeSpirv(structuralBlocksModule(kept));
    std::set<std::uint32_t> labels;
    for (const auto& label : instructionsOf(specialized, spv::OpLabel)) labels.insert(label[1]);
    check(labels == std::set<std::uint32_t>(kept.begin(), kept.end()), "block cleanup removed or merged a merge block, a continue target, a loop header or its body");
    check(countOf(specialized, spv::OpLoopMerge) == 1u && countOf(specialized, spv::OpSelectionMerge) == 2u, "block cleanup lost a merge instruction");
}

std::vector<std::uint32_t> identicalFunctionsModule() {
    auto words = computeModule(60u, {
        spirvOp(4, spv::OpConstant), 2u, 20u, 7u,
        spirvOp(4, spv::OpConstant), 2u, 21u, 7u,
        spirvOp(3, spv::OpTypeFunction), 22u, 2u,
        spirvOp(3, spv::OpDecorate), 45u, spv::DecorationRelaxedPrecision,
    }, {
        spirvOp(4, spv::OpFunctionCall), 2u, 12u, 30u,
        spirvOp(4, spv::OpFunctionCall), 2u, 13u, 31u,
        spirvOp(4, spv::OpFunctionCall), 2u, 14u, 40u,
        spirvOp(5, spv::OpIAdd), 2u, 15u, 12u, 13u,
        spirvOp(5, spv::OpIAdd), 2u, 16u, 15u, 14u,
        spirvOp(3, spv::OpStore), 9u, 16u,
    });
    for (const auto& [function, label, loaded, sum, constant] : std::array<std::array<std::uint32_t, 5>, 3>{{{30u, 32u, 33u, 34u, 20u}, {31u, 35u, 36u, 37u, 21u}, {40u, 43u, 44u, 45u, 20u}}}) {
        for (const auto word : {spirvOp(5, spv::OpFunction), 2u, function, 0u, 22u, spirvOp(2, spv::OpLabel), label, spirvOp(4, spv::OpLoad), 2u, loaded, 9u,
                 spirvOp(5, spv::OpIAdd), 2u, sum, loaded, constant, spirvOp(2, spv::OpReturnValue), sum, spirvOp(1, spv::OpFunctionEnd)}) words.push_back(word);
    }
    return words;
}

void testIdenticalFunctionsMerge() {
    const auto specialized = SpecializeSpirv(identicalFunctionsModule());
    std::set<std::uint32_t> functions;
    for (const auto& function : instructionsOf(specialized, spv::OpFunction)) functions.insert(function[2]);
    const auto calls = instructionsOf(specialized, spv::OpFunctionCall);
    if (!switchedOn("APS5_SPIRV_CFG_CLEANUP")) {
        check(functions == std::set<std::uint32_t>{10u, 30u, 31u, 40u} && calls.size() == 3u && calls[0][3] == 30u && calls[1][3] == 31u && calls[2][3] == 40u, "without block cleanup identical functions were merged");
        return;
    }
    check(functions == std::set<std::uint32_t>{10u, 30u, 40u}, "functions that differ only in constants of one value and their ids were not merged, or a function with a decorated result was merged");
    check(calls.size() == 3u && calls[0][3] == 30u && calls[1][3] == 30u && calls[2][3] == 40u, "a call to a merged function does not call the kept function");
    check(countOf(specialized, spv::OpIAdd) == 4u, "merging functions changed their bodies");
}

void testCleanupIsStable() {
    std::uint32_t first = 0;
    std::uint32_t second = 0;
    std::vector<std::uint32_t> kept;
    const std::vector<std::vector<std::uint32_t>> modules{
        emptyArmModule(false, first, second), emptyArmModule(true, first, second), straightLineModule(first, second), structuralBlocksModule(kept), identicalFunctionsModule(),
    };
    for (const auto& module : modules) {
        const auto once = SpecializeSpirv(module);
        check(SpecializeSpirv(module) == once, "two cleanups of one module gave different words");
        check(SpecializeSpirv(once) == once, "cleaning a cleaned module again changed it");
    }
}

std::vector<std::uint32_t> forwardingCasesModule(std::uint32_t cases, std::uint32_t& merge) {
    NumberingFixture f;
    const auto output = f.Output(f.typePrivatePtr);
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    merge = f.module.AllocateId();
    std::vector<std::uint32_t> labels(cases);
    for (auto& label : labels) label = f.module.AllocateId();
    std::vector<std::uint32_t> words{lane, merge};
    for (std::uint32_t index = 0; index < cases; ++index) {
        words.push_back(index);
        words.push_back(labels[index]);
    }
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpSwitch, std::span<const std::uint32_t>(words));
    for (const auto label : labels) {
        f.module.AddFunction(spv::OpLabel, label);
        f.module.AddFunction(spv::OpBranch, merge);
    }
    f.module.AddFunction(spv::OpLabel, merge);
    f.Store(output, lane);
    return f.End();
}

void testForwardingCasesAreSpliced() {
    constexpr std::uint32_t cases = 48;
    std::uint32_t merge = 0;
    const auto specialized = SpecializeSpirv(forwardingCasesModule(cases, merge));
    const auto switches = instructionsOf(specialized, spv::OpSwitch);
    check(SpecializeSpirv(specialized) == specialized, "specializing a switch whose empty cases were spliced again changed it");
    if (!switchedOn("APS5_SPIRV_CFG_CLEANUP")) {
        check(countOf(specialized, spv::OpLabel) == cases + 2u, "without block cleanup the empty cases of a switch were spliced");
        return;
    }
    bool direct = switches.size() == 1u && switches[0].size() == 3u + 2u * cases;
    for (std::size_t index = 4; direct && index < switches[0].size(); index += 2u) direct = switches[0][index] == merge;
    check(direct && countOf(specialized, spv::OpLabel) == 2u, "the empty cases of a switch that only branch to its merge block were not all spliced");
}

std::vector<std::uint32_t> longChainModule(std::uint32_t blocks, std::uint32_t& output, std::uint32_t& sum) {
    NumberingFixture f;
    output = f.Output(f.typePrivatePtr);
    f.Begin();
    sum = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    for (std::uint32_t block = 0; block < blocks; ++block) {
        const auto next = f.module.AllocateId();
        f.module.AddFunction(spv::OpBranch, next);
        f.module.AddFunction(spv::OpLabel, next);
        if (block % 64u == 0u) sum = f.Value(spv::OpIAdd, f.typeU32, {sum, f.U32(block + 1u)});
    }
    f.Store(output, sum);
    return f.End();
}

void testLongChainsMergeIntoOneBlock() {
    constexpr std::uint32_t blocks = 640;
    std::uint32_t output = 0;
    std::uint32_t sum = 0;
    const auto specialized = SpecializeSpirv(longChainModule(blocks, output, sum));
    check(storedValue(specialized, output) == sum && countOf(specialized, spv::OpIAdd) == blocks / 64u, "merging a long chain of blocks lost or changed its instructions");
    if (!switchedOn("APS5_SPIRV_CFG_CLEANUP")) {
        check(countOf(specialized, spv::OpLabel) == blocks + 1u, "without block cleanup a long chain of blocks was merged");
        return;
    }
    check(countOf(specialized, spv::OpLabel) == 1u && countOf(specialized, spv::OpBranch) == 0u, "a long chain of blocks that each have one predecessor was not merged into one block");
}

struct HoistIds {
    std::uint32_t merge = 0;
    std::uint32_t uniformValue = 0;
};

std::vector<std::uint32_t> uniformSiblingsModule(HoistIds& ids) {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto mask = f.U32(0x7fffffffu);
    const auto infinity = f.U32(0x7f800000u);
    const auto element = f.ElementPointer();
    const auto table = f.StorageBuffer(spv::DecorationNonWritable);
    const std::array outputs{f.Output(f.typePrivatePtr), f.Output(f.typePrivatePtr)};
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    ids.uniformValue = f.Value(spv::OpLoad, f.typeU32, {f.Value(spv::OpAccessChain, element, {table, zero, f.U32(1u)})});
    const auto divergent = f.Value(spv::OpINotEqual, f.typeBool, {lane, zero});
    const std::array arms{f.module.AllocateId(), f.module.AllocateId()};
    ids.merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, ids.merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, divergent, arms[0], arms[1]);
    for (std::size_t arm = 0; arm < arms.size(); ++arm) {
        f.module.AddFunction(spv::OpLabel, arms[arm]);
        const auto masked = f.Value(spv::OpBitwiseAnd, f.typeU32, {ids.uniformValue, mask});
        const auto test = f.Value(spv::OpUGreaterThan, f.typeBool, {masked, infinity});
        f.Store(outputs[arm], f.Value(spv::OpSelect, f.typeU32, {test, f.U32(2u), f.U32(3u)}));
        f.module.AddFunction(spv::OpBranch, ids.merge);
    }
    f.module.AddFunction(spv::OpLabel, ids.merge);
    return f.End();
}

std::size_t positionOf(const std::vector<std::uint32_t>& words, spv::Op op) {
    for (std::size_t cursor = 5; cursor < words.size() && (words[cursor] >> 16u) != 0u; cursor += words[cursor] >> 16u) {
        if ((words[cursor] & 0xffffu) == static_cast<std::uint32_t>(op)) return cursor;
    }
    return words.size();
}

void testUniformSiblingValuesAreHoisted() {
    HoistIds ids;
    const auto specialized = SpecializeSpirv(uniformSiblingsModule(ids));
    if (!switchedOn("APS5_SPIRV_UNIFORM_HOISTING")) {
        check(countOf(specialized, spv::OpBitwiseAnd) == 2u && countOf(specialized, spv::OpUGreaterThan) == 2u && countOf(specialized, spv::OpSelect) == 2u, "without uniform hoisting a uniform value computed in both arms of a branch was hoisted");
        return;
    }
    check(countOf(specialized, spv::OpBitwiseAnd) == 1u && countOf(specialized, spv::OpUGreaterThan) == 1u && countOf(specialized, spv::OpSelect) == 1u, "a uniform value computed in both arms of a branch was not hoisted to the branch");
    const auto header = positionOf(specialized, spv::OpSelectionMerge);
    check(positionOf(specialized, spv::OpBitwiseAnd) < header && positionOf(specialized, spv::OpUGreaterThan) < header && positionOf(specialized, spv::OpSelect) < header, "a hoisted uniform value is not computed in the block that dominates both arms");
    const auto stores = instructionsOf(specialized, spv::OpStore);
    const auto selects = instructionsOf(specialized, spv::OpSelect);
    check(stores.size() == 2u && selects.size() == 1u && stores[0][2] == selects[0][2] && stores[1][2] == selects[0][2], "the arms do not store the hoisted value");
}

std::vector<std::uint32_t> unhoistedSiblingsModule() {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto one = f.U32(1u);
    const auto element = f.ElementPointer();
    const auto table = f.StorageBuffer(spv::DecorationNonWritable);
    const auto writable = f.StorageBuffer(spv::DecorationMax);
    const auto output = f.Output(f.typePrivatePtr);
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto uniformValue = f.Value(spv::OpLoad, f.typeU32, {f.Value(spv::OpAccessChain, element, {table, zero, one})});
    const auto divisor = f.Value(spv::OpBitwiseOr, f.typeU32, {uniformValue, f.U32(4u)});
    const auto divergent = f.Value(spv::OpINotEqual, f.typeBool, {lane, zero});
    const auto tableSlot = f.Value(spv::OpAccessChain, element, {table, zero, zero});
    const auto writableSlot = f.Value(spv::OpAccessChain, element, {writable, zero, zero});
    const std::array arms{f.module.AllocateId(), f.module.AllocateId()};
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, divergent, arms[0], arms[1]);
    for (const auto arm : arms) {
        f.module.AddFunction(spv::OpLabel, arm);
        const auto quotient = f.Value(spv::OpUDiv, f.typeU32, {uniformValue, divisor});
        const auto loaded = f.Value(spv::OpLoad, f.typeU32, {tableSlot});
        const auto written = f.Value(spv::OpLoad, f.typeU32, {writableSlot});
        const auto counted = f.Value(spv::OpAtomicIAdd, f.typeU32, {writableSlot, one, zero, one});
        const auto laneSum = f.Value(spv::OpIAdd, f.typeU32, {lane, one});
        auto sum = quotient;
        for (const auto value : {loaded, written, counted, laneSum}) sum = f.Value(spv::OpIAdd, f.typeU32, {sum, value});
        f.Store(output, sum);
        f.module.AddFunction(spv::OpBranch, merge);
    }
    f.module.AddFunction(spv::OpLabel, merge);
    return f.End();
}

void testUnhoistableSiblingValuesStay() {
    const auto specialized = SpecializeSpirv(unhoistedSiblingsModule());
    check(countOf(specialized, spv::OpUDiv) == 2u, "a uniform division was hoisted out of the branches that compute it");
    check(countOf(specialized, spv::OpLoad) == 6u, "a load in two branches was hoisted out of them");
    check(countOf(specialized, spv::OpAtomicIAdd) == 2u, "an atomic in two branches was hoisted or merged");
    check(countOf(specialized, spv::OpIAdd) == 10u, "a lane-dependent value or a sum of loaded values was hoisted out of the branches that compute it");
    const auto specializedSiblings = SpecializeSpirv(siblingValuesModule());
    check(countOf(specializedSiblings, spv::OpBitwiseAnd) == 2u && countOf(specializedSiblings, spv::OpUGreaterThan) == 2u, "a lane-dependent value was hoisted out of the branches that compute it");
}

std::vector<std::uint32_t> loopHoistModule(bool afterLoop) {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto mask = f.U32(0xffu);
    const auto element = f.ElementPointer();
    const auto table = f.StorageBuffer(spv::DecorationNonWritable);
    const auto output = f.Output(f.typePrivatePtr);
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto uniformValue = f.Value(spv::OpLoad, f.typeU32, {f.Value(spv::OpAccessChain, element, {table, zero, zero})});
    const auto divergent = f.Value(spv::OpINotEqual, f.typeBool, {lane, zero});
    const auto header = f.module.AllocateId();
    const auto body = f.module.AllocateId();
    const auto continueTarget = f.module.AllocateId();
    const auto loopMerge = f.module.AllocateId();
    f.module.AddFunction(spv::OpBranch, header);
    f.module.AddFunction(spv::OpLabel, header);
    f.module.AddFunction(spv::OpLoopMerge, loopMerge, continueTarget, spv::LoopControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, divergent, body, loopMerge);
    f.module.AddFunction(spv::OpLabel, body);
    if (afterLoop) {
        f.Store(output, f.Value(spv::OpBitwiseAnd, f.typeU32, {uniformValue, mask}));
        f.module.AddFunction(spv::OpBranch, continueTarget);
    } else {
        const std::array arms{f.module.AllocateId(), f.module.AllocateId()};
        const auto join = f.module.AllocateId();
        f.module.AddFunction(spv::OpSelectionMerge, join, spv::SelectionControlMaskNone);
        f.module.AddFunction(spv::OpBranchConditional, divergent, arms[0], arms[1]);
        for (const auto arm : arms) {
            f.module.AddFunction(spv::OpLabel, arm);
            f.Store(output, f.Value(spv::OpBitwiseAnd, f.typeU32, {uniformValue, mask}));
            f.module.AddFunction(spv::OpBranch, join);
        }
        f.module.AddFunction(spv::OpLabel, join);
        f.module.AddFunction(spv::OpBranch, continueTarget);
    }
    f.module.AddFunction(spv::OpLabel, continueTarget);
    f.module.AddFunction(spv::OpBranch, header);
    f.module.AddFunction(spv::OpLabel, loopMerge);
    if (afterLoop) f.Store(output, f.Value(spv::OpBitwiseAnd, f.typeU32, {uniformValue, mask}));
    return f.End();
}

void testHoistingStaysOutOfLoops() {
    check(countOf(SpecializeSpirv(loopHoistModule(true)), spv::OpBitwiseAnd) == 2u, "a value computed in a loop and after it was hoisted into the loop header");
    const auto inside = SpecializeSpirv(loopHoistModule(false));
    if (!switchedOn("APS5_SPIRV_UNIFORM_HOISTING")) {
        check(countOf(inside, spv::OpBitwiseAnd) == 2u, "without uniform hoisting a uniform value computed in both arms of a branch inside a loop was hoisted");
        return;
    }
    check(countOf(inside, spv::OpBitwiseAnd) == 1u, "a uniform value computed in both arms of a branch inside a loop was not hoisted to the branch");
    check(positionOf(inside, spv::OpBitwiseAnd) > positionOf(inside, spv::OpLoopMerge), "a uniform value was hoisted out of the loop that computes it");
}

void testHoistingIsStable() {
    HoistIds ids;
    for (const auto& module : {uniformSiblingsModule(ids), unhoistedSiblingsModule(), loopHoistModule(true), loopHoistModule(false)}) {
        const auto once = SpecializeSpirv(module);
        check(SpecializeSpirv(module) == once, "two hoisting runs on one module gave different words");
        check(SpecializeSpirv(once) == once, "hoisting a hoisted module again changed it");
    }
}

std::vector<std::uint32_t> detourSiblingsModule(std::array<std::uint32_t, 2>& outputs) {
    NumberingFixture f;
    const auto zero = f.U32(0u);
    const auto five = f.U32(5u);
    const auto element = f.ElementPointer();
    const auto table = f.StorageBuffer(spv::DecorationNonWritable);
    outputs = {f.Output(f.typePrivatePtr), f.Output(f.typePrivatePtr)};
    f.Begin();
    const auto lane = f.Value(spv::OpLoad, f.typeU32, {f.lane});
    const auto pointer = f.Value(spv::OpAccessChain, element, {table, zero, f.U32(1u)});
    const auto uniformValue = f.Value(spv::OpLoad, f.typeU32, {pointer});
    const auto divergent = f.Value(spv::OpIEqual, f.typeBool, {lane, zero});
    const auto detour = f.module.AllocateId();
    const auto sibling = f.module.AllocateId();
    const auto body = f.module.AllocateId();
    const auto merge = f.module.AllocateId();
    f.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    f.module.AddFunction(spv::OpBranchConditional, divergent, detour, sibling);
    f.module.AddFunction(spv::OpLabel, detour);
    f.module.AddFunction(spv::OpBranch, body);
    f.module.AddFunction(spv::OpLabel, sibling);
    const auto reloaded = f.Value(spv::OpLoad, f.typeU32, {pointer});
    f.Store(outputs[1], f.Value(spv::OpIAdd, f.typeU32, {five, reloaded}));
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, body);
    f.Store(outputs[0], f.Value(spv::OpIAdd, f.typeU32, {uniformValue, five}));
    f.module.AddFunction(spv::OpBranch, merge);
    f.module.AddFunction(spv::OpLabel, merge);
    return f.End();
}

void testHoistingSeesBlocksMovedByMerging() {
    std::array<std::uint32_t, 2> outputs{};
    const auto specialized = SpecializeSpirv(detourSiblingsModule(outputs));
    check(SpecializeSpirv(specialized) == specialized, "specializing a module whose merged blocks moved a uniform value ahead of its sibling again changed it");
    const bool hoisted = switchedOn("APS5_SPIRV_UNIFORM_HOISTING") && (SpirvValueNumbering() || switchedOn("APS5_SPIRV_CFG_CLEANUP"));
    if (!hoisted) {
        check(countOf(specialized, spv::OpIAdd) == 2u, "a uniform sum whose sibling reads a reloaded operand was hoisted without numbering, block merging or hoisting");
        return;
    }
    const auto sums = instructionsOf(specialized, spv::OpIAdd);
    check(sums.size() == 1u && positionOf(specialized, spv::OpIAdd) < positionOf(specialized, spv::OpSelectionMerge), "a uniform sum computed in both arms of a branch was not hoisted to the branch");
    check(sums.size() == 1u && storedValue(specialized, outputs[0]) == sums[0][2] && storedValue(specialized, outputs[1]) == sums[0][2], "the arms do not store the hoisted sum");
}

std::vector<std::uint32_t> constantFunctionsModule(bool memberIndex) {
    auto words = computeModule(80u, {
        spirvOp(4, spv::OpConstant), 2u, 20u, 0u,
        spirvOp(4, spv::OpConstant), 2u, 21u, 1u,
        spirvOp(4, spv::OpConstant), 2u, 24u, 7u,
        spirvOp(4, spv::OpConstant), 2u, 25u, 9u,
        spirvOp(3, spv::OpTypeFunction), 22u, 2u,
        spirvOp(4, spv::OpTypeStruct), 50u, 2u, 2u,
        spirvOp(4, spv::OpTypePointer), 51u, spv::StorageClassPrivate, 50u,
        spirvOp(4, spv::OpVariable), 51u, 52u, spv::StorageClassPrivate,
    }, {
        spirvOp(4, spv::OpFunctionCall), 2u, 12u, 30u,
        spirvOp(4, spv::OpFunctionCall), 2u, 13u, 31u,
        spirvOp(5, spv::OpIAdd), 2u, 14u, 12u, 13u,
        spirvOp(3, spv::OpStore), 9u, 14u,
    });
    for (const auto& [function, label, address, value, constant] : std::array<std::array<std::uint32_t, 5>, 2>{{{30u, 32u, 33u, 34u, memberIndex ? 20u : 24u}, {31u, 35u, 36u, 37u, memberIndex ? 21u : 25u}}}) {
        if (memberIndex) {
            for (const auto word : {spirvOp(5, spv::OpFunction), 2u, function, 0u, 22u, spirvOp(2, spv::OpLabel), label, spirvOp(5, spv::OpAccessChain), 3u, address, 52u, constant,
                     spirvOp(4, spv::OpLoad), 2u, value, address, spirvOp(2, spv::OpReturnValue), value, spirvOp(1, spv::OpFunctionEnd)}) words.push_back(word);
        } else {
            for (const auto word : {spirvOp(5, spv::OpFunction), 2u, function, 0u, 22u, spirvOp(2, spv::OpLabel), label, spirvOp(4, spv::OpLoad), 2u, address, 9u,
                     spirvOp(5, spv::OpIAdd), 2u, value, address, constant, spirvOp(2, spv::OpReturnValue), value, spirvOp(1, spv::OpFunctionEnd)}) words.push_back(word);
        }
    }
    return words;
}

void testConstantOnlyFunctionsMerge() {
    const auto specialized = SpecializeSpirv(constantFunctionsModule(false));
    std::set<std::uint32_t> functions;
    for (const auto& function : instructionsOf(specialized, spv::OpFunction)) functions.insert(function[2]);
    const auto parameters = instructionsOf(specialized, spv::OpFunctionParameter);
    const auto calls = instructionsOf(specialized, spv::OpFunctionCall);
    if (!switchedOn("APS5_SPIRV_CFG_CLEANUP") || !switchedOn("APS5_SPIRV_CONSTANT_PARAMETERS")) {
        check(functions == std::set<std::uint32_t>{10u, 30u, 31u} && parameters.empty() && calls.size() == 2u && calls[0][3] == 30u && calls[1][3] == 31u, "without constant parameters functions that differ only in an addend were merged");
        return;
    }
    const auto constants = scalarConstantsOf(specialized);
    check(functions == std::set<std::uint32_t>{10u, 30u}, "functions that differ only in an addend were not merged into the first one");
    check(parameters.size() == 1u, "the merged function does not take the addend as its one parameter");
    const auto argument = [&](std::size_t call) { return calls.size() == 2u && calls[call].size() == 5u && constants.contains(calls[call][4]) ? constants.at(calls[call][4]) : 0u; };
    check(calls.size() == 2u && calls[0][3] == 30u && calls[1][3] == 30u && argument(0) == 7u && argument(1) == 9u, "a call to a merged function does not pass the addend of the function it called");
    bool added = false;
    for (const auto& add : instructionsOf(specialized, spv::OpIAdd)) added |= parameters.size() == 1u && add[4] == parameters[0][2];
    check(added, "the merged function does not add its parameter");
    check(SpecializeSpirv(specialized) == specialized && SpecializeSpirv(constantFunctionsModule(false)) == specialized, "merging functions that differ in constants is not stable or not deterministic");
}

void testRequiredConstantsKeepFunctionsApart() {
    const auto specialized = SpecializeSpirv(constantFunctionsModule(true));
    std::set<std::uint32_t> functions;
    for (const auto& function : instructionsOf(specialized, spv::OpFunction)) functions.insert(function[2]);
    check(functions == std::set<std::uint32_t>{10u, 30u, 31u}, "functions that differ in a struct member index were merged");
    check(countOf(specialized, spv::OpFunctionParameter) == 0u, "a struct member index became a function parameter");
}

std::vector<std::uint32_t> guardedReadModule(bool gated, std::uint32_t gateValue, bool gateFirst) {
    SpirvModule module;
    module.EmitCapability(spv::CapabilityShader);
    const auto typeVoid = module.Type(spv::OpTypeVoid);
    const auto typeBool = module.Type(spv::OpTypeBool);
    const auto typeU32 = module.Type(spv::OpTypeInt, 32u, 0u);
    const auto zero = module.Constant(spv::OpConstant, typeU32, 0u);
    const auto one = module.Constant(spv::OpConstant, typeU32, 1u);
    const auto gate = module.Constant(spv::OpConstant, typeU32, gateValue);
    const auto typePrivatePtr = module.Type(spv::OpTypePointer, spv::StorageClassPrivate, typeU32);
    const auto typeFunction = module.Type(spv::OpTypeFunction, typeVoid);
    const auto flags = module.DefineGlobalVariable(typePrivatePtr, spv::StorageClassPrivate);
    const auto latch = module.DefineGlobalVariable(typePrivatePtr, spv::StorageClassPrivate);
    const auto mainId = module.AllocateId();
    module.AddFunction(spv::OpFunction, typeVoid, mainId, spv::FunctionControlMaskNone, typeFunction);
    module.AddFunction(spv::OpLabel, module.AllocateId());
    const auto flag = module.AllocateId();
    const auto flagged = module.AllocateId();
    const auto then = module.AllocateId();
    const auto merge = module.AllocateId();
    const auto record = module.AllocateId();
    module.AddFunction(spv::OpLoad, typeU32, flag, flags);
    module.AddFunction(spv::OpINotEqual, typeBool, flagged, flag, zero);
    auto poisoned = flagged;
    if (gated) {
        const auto live = module.AllocateId();
        poisoned = module.AllocateId();
        module.AddFunction(spv::OpINotEqual, typeBool, live, gate, zero);
        module.AddFunction(spv::OpLogicalAnd, typeBool, poisoned, gateFirst ? live : flagged, gateFirst ? flagged : live);
    }
    module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    module.AddFunction(spv::OpBranchConditional, poisoned, then, merge);
    module.AddFunction(spv::OpLabel, then);
    module.AddFunction(spv::OpISub, typeU32, record, flag, one);
    module.AddFunction(spv::OpStore, latch, record);
    module.AddFunction(spv::OpBranch, merge);
    module.AddFunction(spv::OpLabel, merge);
    module.AddFunction(spv::OpReturn);
    module.AddFunction(spv::OpFunctionEnd);
    return ShaderRecompiler::SpecializeSpirv(module.Finalize());
}

void testFalseLogicalAndRemovesItsGuard() {
    const auto ungated = opcodeCounts(guardedReadModule(false, 1u, false));
    const auto count = [](const std::map<std::uint32_t, std::size_t>& counts, std::uint32_t op) {
        const auto found = counts.find(op);
        return found == counts.end() ? std::size_t{0} : found->second;
    };
    check(count(ungated, spv::OpBranchConditional) == 1u && count(ungated, spv::OpStore) == 1u && count(ungated, spv::OpLoad) == 1u, "the ungated guard lost its flag load, branch or latch");
    for (const bool gateFirst : {false, true}) {
        const auto live = guardedReadModule(true, 1u, gateFirst);
        check(opcodeCounts(live) == ungated, "a live guard gate left another module shape than the ungated guard");
        const auto conditional = instructionsOf(live, spv::OpBranchConditional);
        const auto compare = instructionsOf(live, spv::OpINotEqual);
        check(conditional.size() == 1u && compare.size() == 1u && conditional[0][1] == compare[0][2], "a live guard gate does not branch on the flag test alone");
        const auto dead = opcodeCounts(guardedReadModule(true, 0u, gateFirst));
        if (!PipelineSpecialization::SrtGuardGate() && !SpirvValueNumbering()) {
            check(count(dead, spv::OpLogicalAnd) == 1u && count(dead, spv::OpBranchConditional) == 1u && count(dead, spv::OpStore) == 1u, "without the SRT guard gate a LogicalAnd with a false operand was folded");
            continue;
        }
        for (const auto op : {spv::OpLogicalAnd, spv::OpINotEqual, spv::OpLoad, spv::OpISub, spv::OpStore, spv::OpBranchConditional, spv::OpSelectionMerge}) {
            check(count(dead, op) == 0u, gateFirst ? "a false gate on the left of LogicalAnd left part of the guard" : "a false gate on the right of LogicalAnd left part of the guard");
        }
    }
}

int main() {
    testNormalizedConstantsIgnoreDeadValuesAndDeclarationOrder();
    testNormalizedConstantsDeclineIncompleteSwitchCases();
    testNormalizedConstantsDeclineTruncatedMemoryOperands();
    testNormalizedIdsStayBelowTheInputBound();
    testNormalizedWordsIgnoreTheInputBoundAndAreIdempotent();
    testNormalizationKeepsDecoratedConstants();
    testNormalizationDropsDeadCompositeChains();
    testNormalizationKeepsFloatBitPatternsApart();
    testNormalizationDecodesSpecConstantOperations();
    testNormalizationKeepsUnclassifiedExtendedInstructions();
    testNormalizationDecodesKnownExtendedInstructions();
    testNormalizationKeepsConditionalDecorationOperands();
    testNormalizationKeepsUnclassifiedOperands();
    testNormalizationKeepsIdOperands();
    testNormalizationDecodesEmittedExtensionOpcodes();
    testNormalizationReadsSixtyFourBitSwitchLiterals();
    testNormalizationKeepsUnclassifiedSwitchSelectors();
    testTruncatedNamesAreRejected();
    testUntypedResultsAtTheBoundAreRejected();
    testFoldedBitcastsAndNanTests();
    testFoldedBitNanTests();
    testFoldingLeavesNoDeadBlocksOrConstants();
    testIdsBeyondTheBoundAreRejected();
    testStructExtractsAreNotShuffled();
    testPrivateCompositeTableLoadFolding();
    testSelectTreeOverSpecializedFormatFolds();
    testSpecializedIdentitiesFold();
    testFalseLogicalAndRemovesItsGuard();
    testRepeatedTypesShareOneId();
    testOperandShapesDoNotCollide();
    testOperandKindsAgree();
    testDecoratedTypesStayDistinct();
    testConstantsShareOneId();
    testOperandFreeConstantsShareOneId();
    testIdsSurviveInterleavedAllocation();
    testModulesAreIndependent();
    testIdsStayUniqueBeyondCacheCapacity();
    testEmittedWordsAreStable();
    testBlockBallotsOfOnePredicateShareOneBallot();
    testInternedSpirvSharesEqualWords();
    testInternedSpirvReleasesUnusedWords();
    testInstructionLengthBounds();
    testDeferredPhiValidation();
    testDominatedValuesAreNumberedOnce();
    testSiblingValuesStayApart();
    testOnlyInvariantLoadsAreNumbered();
    testUnnumberedOperations();
    testNumberingUsesConstantValues();
    testNumberingReachesEveryUse();
    testIdenticalOperandsFold();
    testNumberingIsStableAndDeterministic();
    testConditionsFoldedAfterNumberingArePruned();
    testDeadValuesAreNotDecodedWithoutCopies();
    testEmptyArmsAreSpliced();
    testPhiPredecessorsStayDistinct();
    testSplicedArmsKeepDistinctTargets();
    testStraightLineBlocksMerge();
    testStructuralBlocksStay();
    testIdenticalFunctionsMerge();
    testCleanupIsStable();
    testForwardingCasesAreSpliced();
    testLongChainsMergeIntoOneBlock();
    testUniformSiblingValuesAreHoisted();
    testUnhoistableSiblingValuesStay();
    testHoistingStaysOutOfLoops();
    testHoistingIsStable();
    testHoistingSeesBlocksMovedByMerging();
    testConstantOnlyFunctionsMerge();
    testRequiredConstantsKeepFunctionsApart();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    return 0;
}
