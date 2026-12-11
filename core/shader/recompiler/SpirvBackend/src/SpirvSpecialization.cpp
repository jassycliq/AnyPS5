#define SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/spirv.hpp>
#undef SPV_ENABLE_UTILITY_CODE
#include "SpirvBackend/SpirvSpecialization.hpp"
#include "SpirvInstructionOperands.hpp"
#include "PipelineSpecialization.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ShaderRecompiler {
namespace {

class WordArena {
public:
    explicit WordArena(std::size_t words) : next(std::max<std::size_t>(words, 1024u)) {}

    std::uint32_t* Allocate(std::size_t count) {
        if (count > available) {
            const auto size = std::max(count, next);
            chunks.push_back(std::make_unique<std::uint32_t[]>(size));
            cursor = chunks.back().get();
            available = size;
            next = size * 2u;
        }
        auto* words = cursor;
        cursor += count;
        available -= count;
        return words;
    }

private:
    std::vector<std::unique_ptr<std::uint32_t[]>> chunks;
    std::uint32_t* cursor = nullptr;
    std::size_t available = 0;
    std::size_t next;
};

template<typename T>
struct ArenaAllocator {
    using value_type = T;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;

    ArenaAllocator() = default;
    explicit ArenaAllocator(WordArena* arena) : arena(arena) {}
    template<typename U>
    ArenaAllocator(const ArenaAllocator<U>& other) : arena(other.arena) {}

    T* allocate(std::size_t count) {
        static_assert(std::is_same_v<T, std::uint32_t>);
        return arena != nullptr ? arena->Allocate(count) : std::allocator<T>{}.allocate(count);
    }

    void deallocate(T* words, std::size_t count) {
        if (arena == nullptr) std::allocator<T>{}.deallocate(words, count);
    }

    friend bool operator==(const ArenaAllocator& left, const ArenaAllocator& right) {
        return left.arena == right.arena;
    }

    WordArena* arena = nullptr;
};

using Instruction = std::vector<std::uint32_t, ArenaAllocator<std::uint32_t>>;

using SpirvInstructions::IdOnlyExtInstImports;
using SpirvInstructions::Opcode;
using SpirvInstructions::Result;
using SpirvInstructions::VisitIdOperands;

Instruction Make(spv::Op op, std::initializer_list<std::uint32_t> operands) {
    Instruction result;
    result.reserve(operands.size() + 1u);
    result.push_back((static_cast<std::uint32_t>(operands.size() + 1u) << 16u) | op);
    result.insert(result.end(), operands);
    return result;
}

bool PureInstruction(const Instruction& instruction) {
    switch (Opcode(instruction)) {
    case spv::OpVectorExtractDynamic:
    case spv::OpVectorInsertDynamic:
    case spv::OpVectorShuffle:
    case spv::OpCompositeConstruct:
    case spv::OpCompositeExtract:
    case spv::OpCompositeInsert:
    case spv::OpCopyObject:
    case spv::OpTranspose:
    case spv::OpConvertFToU:
    case spv::OpConvertFToS:
    case spv::OpConvertSToF:
    case spv::OpConvertUToF:
    case spv::OpUConvert:
    case spv::OpSConvert:
    case spv::OpFConvert:
    case spv::OpQuantizeToF16:
    case spv::OpConvertPtrToU:
    case spv::OpSatConvertSToU:
    case spv::OpSatConvertUToS:
    case spv::OpConvertUToPtr:
    case spv::OpPtrCastToGeneric:
    case spv::OpGenericCastToPtr:
    case spv::OpGenericCastToPtrExplicit:
    case spv::OpBitcast:
    case spv::OpSNegate:
    case spv::OpFNegate:
    case spv::OpIAdd:
    case spv::OpFAdd:
    case spv::OpISub:
    case spv::OpFSub:
    case spv::OpIMul:
    case spv::OpFMul:
    case spv::OpUDiv:
    case spv::OpSDiv:
    case spv::OpFDiv:
    case spv::OpUMod:
    case spv::OpSRem:
    case spv::OpSMod:
    case spv::OpFRem:
    case spv::OpFMod:
    case spv::OpVectorTimesScalar:
    case spv::OpMatrixTimesScalar:
    case spv::OpVectorTimesMatrix:
    case spv::OpMatrixTimesVector:
    case spv::OpMatrixTimesMatrix:
    case spv::OpOuterProduct:
    case spv::OpDot:
    case spv::OpIAddCarry:
    case spv::OpISubBorrow:
    case spv::OpUMulExtended:
    case spv::OpSMulExtended:
    case spv::OpAny:
    case spv::OpAll:
    case spv::OpIsNan:
    case spv::OpIsInf:
    case spv::OpIsFinite:
    case spv::OpIsNormal:
    case spv::OpSignBitSet:
    case spv::OpLessOrGreater:
    case spv::OpOrdered:
    case spv::OpUnordered:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpLogicalOr:
    case spv::OpLogicalAnd:
    case spv::OpLogicalNot:
    case spv::OpSelect:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpUGreaterThan:
    case spv::OpSGreaterThan:
    case spv::OpUGreaterThanEqual:
    case spv::OpSGreaterThanEqual:
    case spv::OpULessThan:
    case spv::OpSLessThan:
    case spv::OpULessThanEqual:
    case spv::OpSLessThanEqual:
    case spv::OpFOrdEqual:
    case spv::OpFUnordEqual:
    case spv::OpFOrdNotEqual:
    case spv::OpFUnordNotEqual:
    case spv::OpFOrdLessThan:
    case spv::OpFUnordLessThan:
    case spv::OpFOrdGreaterThan:
    case spv::OpFUnordGreaterThan:
    case spv::OpFOrdLessThanEqual:
    case spv::OpFUnordLessThanEqual:
    case spv::OpFOrdGreaterThanEqual:
    case spv::OpFUnordGreaterThanEqual:
    case spv::OpShiftRightLogical:
    case spv::OpShiftRightArithmetic:
    case spv::OpShiftLeftLogical:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpBitwiseAnd:
    case spv::OpNot:
    case spv::OpBitFieldInsert:
    case spv::OpBitFieldSExtract:
    case spv::OpBitFieldUExtract:
    case spv::OpBitReverse:
    case spv::OpBitCount:
    case spv::OpDPdx:
    case spv::OpDPdy:
    case spv::OpFwidth:
    case spv::OpDPdxFine:
    case spv::OpDPdyFine:
    case spv::OpFwidthFine:
    case spv::OpDPdxCoarse:
    case spv::OpDPdyCoarse:
    case spv::OpFwidthCoarse:
    case spv::OpAccessChain:
    case spv::OpInBoundsAccessChain:
    case spv::OpPtrAccessChain:
    case spv::OpInBoundsPtrAccessChain:
    case spv::OpArrayLength:
    case spv::OpPhi:
        return true;
    case spv::OpLoad:
        return instruction.size() == 4u || (instruction.size() == 5u && instruction[4] == spv::MemoryAccessMaskNone);
    default:
        return false;
    }
}

template<typename TVisitor>
bool VisitInputs(const Instruction& instruction, const TVisitor& visit) {
    std::size_t first = 3u;
    std::size_t end = instruction.size();
    switch (Opcode(instruction)) {
    case spv::OpVectorShuffle:
    case spv::OpCompositeInsert:
        end = 5u;
        break;
    case spv::OpCompositeExtract:
    case spv::OpGenericCastToPtrExplicit:
    case spv::OpArrayLength:
        end = 4u;
        break;
    case spv::OpLoad:
        if (instruction.size() > 5u) return false;
        end = 4u;
        break;
    case spv::OpStore:
        if (instruction.size() > 4u) return false;
        first = 1u;
        end = 3u;
        break;
    case spv::OpBranch:
    case spv::OpReturnValue:
        first = 1u;
        end = 2u;
        break;
    case spv::OpBranchConditional:
        first = 1u;
        end = 4u;
        break;
    case spv::OpSelectionMerge:
        first = 1u;
        end = 2u;
        break;
    case spv::OpLoopMerge:
        first = 1u;
        end = 3u;
        break;
    case spv::OpFunctionCall:
        break;
    case spv::OpReturn:
    case spv::OpUnreachable:
    case spv::OpKill:
    case spv::OpLabel:
    case spv::OpFunction:
    case spv::OpFunctionEnd:
    case spv::OpFunctionParameter:
    case spv::OpLine:
    case spv::OpNoLine:
        return true;
    default:
        if (!PureInstruction(instruction)) return false;
        break;
    }
    if (end > instruction.size()) throw std::runtime_error("truncated prepared instruction operands");
    for (auto index = first; index < end; ++index) visit(index);
    return true;
}

bool FoldRelevant(spv::Op op) {
    switch (op) {
    case spv::OpAccessChain:
    case spv::OpInBoundsAccessChain:
    case spv::OpSelect:
    case spv::OpLogicalAnd:
    case spv::OpLogicalOr:
    case spv::OpIMul:
    case spv::OpBitwiseAnd:
    case spv::OpIAdd:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpISub:
    case spv::OpShiftLeftLogical:
    case spv::OpShiftRightLogical:
    case spv::OpVectorExtractDynamic:
    case spv::OpBitcast:
    case spv::OpIsNan:
    case spv::OpFUnordNotEqual:
    case spv::OpCompositeExtract:
    case spv::OpCompositeConstruct:
    case spv::OpCopyObject:
    case spv::OpLoad:
    case spv::OpLogicalNot:
    case spv::OpNot:
    case spv::OpUDiv:
    case spv::OpUMod:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpULessThan:
    case spv::OpULessThanEqual:
    case spv::OpUGreaterThan:
    case spv::OpUGreaterThanEqual:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpBitFieldUExtract:
    case spv::OpSGreaterThanEqual:
    case spv::OpSLessThanEqual:
    case spv::OpSGreaterThan:
    case spv::OpSLessThan:
        return true;
    default:
        return false;
    }
}

bool IdentityOperandOp(spv::Op op) {
    switch (op) {
    case spv::OpIMul:
    case spv::OpBitwiseAnd:
    case spv::OpIAdd:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpISub:
    case spv::OpShiftLeftLogical:
    case spv::OpShiftRightLogical:
        return true;
    default:
        return false;
    }
}

bool EvaluatedOp(spv::Op op) {
    switch (op) {
    case spv::OpLoad:
    case spv::OpCopyObject:
    case spv::OpLogicalNot:
    case spv::OpNot:
    case spv::OpIAdd:
    case spv::OpISub:
    case spv::OpIMul:
    case spv::OpUDiv:
    case spv::OpUMod:
    case spv::OpBitwiseAnd:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpShiftRightLogical:
    case spv::OpShiftLeftLogical:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpULessThan:
    case spv::OpULessThanEqual:
    case spv::OpUGreaterThan:
    case spv::OpUGreaterThanEqual:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpLogicalAnd:
    case spv::OpLogicalOr:
    case spv::OpBitFieldUExtract:
        return true;
    default:
        return false;
    }
}

bool IdentityConstantOp(spv::Op op) {
    switch (op) {
    case spv::OpLogicalAnd:
    case spv::OpLogicalOr:
    case spv::OpIEqual:
    case spv::OpLogicalEqual:
    case spv::OpUGreaterThanEqual:
    case spv::OpSGreaterThanEqual:
    case spv::OpULessThanEqual:
    case spv::OpSLessThanEqual:
    case spv::OpINotEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpUGreaterThan:
    case spv::OpSGreaterThan:
    case spv::OpULessThan:
    case spv::OpSLessThan:
    case spv::OpISub:
    case spv::OpBitwiseXor:
        return true;
    default:
        return false;
    }
}

bool BlockTerminator(spv::Op op) {
    switch (op) {
    case spv::OpBranch:
    case spv::OpBranchConditional:
    case spv::OpSwitch:
    case spv::OpReturn:
    case spv::OpReturnValue:
    case spv::OpKill:
    case spv::OpUnreachable:
    case spv::OpTerminateInvocation:
        return true;
    default:
        return false;
    }
}

bool Derivative(spv::Op op) {
    switch (op) {
    case spv::OpDPdx:
    case spv::OpDPdy:
    case spv::OpFwidth:
    case spv::OpDPdxFine:
    case spv::OpDPdyFine:
    case spv::OpFwidthFine:
    case spv::OpDPdxCoarse:
    case spv::OpDPdyCoarse:
    case spv::OpFwidthCoarse:
        return true;
    default:
        return false;
    }
}

bool FloatArithmetic(spv::Op op) {
    switch (op) {
    case spv::OpFNegate:
    case spv::OpFAdd:
    case spv::OpFSub:
    case spv::OpFMul:
    case spv::OpFDiv:
    case spv::OpFRem:
    case spv::OpFMod:
    case spv::OpVectorTimesScalar:
    case spv::OpMatrixTimesScalar:
    case spv::OpVectorTimesMatrix:
    case spv::OpMatrixTimesVector:
    case spv::OpMatrixTimesMatrix:
    case spv::OpOuterProduct:
    case spv::OpDot:
        return true;
    default:
        return false;
    }
}

bool Commutative(spv::Op op) {
    switch (op) {
    case spv::OpIAdd:
    case spv::OpIMul:
    case spv::OpBitwiseAnd:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpLogicalAnd:
    case spv::OpLogicalOr:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpIEqual:
    case spv::OpINotEqual:
        return true;
    default:
        return false;
    }
}

std::size_t IdOperandEnd(const Instruction& instruction) {
    switch (Opcode(instruction)) {
    case spv::OpVectorShuffle:
    case spv::OpCompositeInsert:
        return 5u;
    case spv::OpCompositeExtract:
    case spv::OpGenericCastToPtrExplicit:
    case spv::OpArrayLength:
    case spv::OpLoad:
        return 4u;
    default:
        return instruction.size();
    }
}

std::size_t HashWords(const std::uint32_t* words, std::size_t count) {
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t index = 0; index < count; ++index) {
        hash ^= words[index];
        hash *= 1099511628211ull;
        hash ^= hash >> 29u;
    }
    return static_cast<std::size_t>(hash);
}

class FlatValueTable {
public:
    void reset(const std::vector<std::uint32_t>& words, std::size_t expected) {
        pool = &words;
        std::size_t buckets = 64u;
        while (buckets < expected) buckets *= 2u;
        heads.assign(buckets, NoEntry);
        entries.clear();
    }

    const std::uint32_t* find(std::size_t offset, std::size_t size, std::size_t hash) const {
        const auto* words = pool->data();
        const auto tag = static_cast<std::uint32_t>(hash);
        for (auto index = heads[hash & (heads.size() - 1u)]; index != NoEntry; index = entries[index].next) {
            const auto& entry = entries[index];
            if (entry.hash == tag && entry.size == size && std::equal(words + entry.offset, words + entry.offset + size, words + offset)) return &entry.value;
        }
        return nullptr;
    }

    void insert(std::size_t offset, std::size_t size, std::size_t hash, std::uint32_t value) {
        if (entries.size() >= heads.size()) grow();
        auto& head = heads[hash & (heads.size() - 1u)];
        entries.push_back({offset, static_cast<std::uint32_t>(size), static_cast<std::uint32_t>(hash), value, head});
        head = static_cast<std::uint32_t>(entries.size() - 1u);
    }

    std::size_t size() const { return entries.size(); }

    void pop() {
        const auto& entry = entries.back();
        heads[entry.hash & (heads.size() - 1u)] = entry.next;
        entries.pop_back();
    }

private:
    static constexpr std::uint32_t NoEntry = UINT32_MAX;

    struct Entry {
        std::size_t offset;
        std::uint32_t size;
        std::uint32_t hash;
        std::uint32_t value;
        std::uint32_t next;
    };

    void grow() {
        heads.assign(heads.size() * 2u, NoEntry);
        for (std::uint32_t index = 0; index < entries.size(); ++index) {
            auto& head = heads[entries[index].hash & (heads.size() - 1u)];
            entries[index].next = head;
            head = index;
        }
    }

    const std::vector<std::uint32_t>* pool = nullptr;
    std::vector<std::uint32_t> heads;
    std::vector<Entry> entries;
};

constexpr std::uint32_t NoBlock = UINT32_MAX;

template <std::size_t Words>
class BlockMap {
public:
    std::pair<std::uint32_t, bool> tryEmplace(const std::array<std::uint32_t, Words>& key, std::uint32_t value) {
        if (slots.empty()) slots.resize(64u);
        if ((used.size() + 1u) * 2u > slots.size()) grow();
        auto position = locate(key);
        if (slots[position].used) return {slots[position].value, false};
        slots[position] = {key, value, true};
        used.push_back(static_cast<std::uint32_t>(position));
        return {value, true};
    }
    void clear() {
        for (const auto position : used) slots[position].used = false;
        used.clear();
    }

private:
    struct Slot {
        std::array<std::uint32_t, Words> key{};
        std::uint32_t value = 0;
        bool used = false;
    };
    std::size_t locate(const std::array<std::uint32_t, Words>& key) const {
        auto position = HashWords(key.data(), Words) & (slots.size() - 1u);
        while (slots[position].used && slots[position].key != key) position = (position + 1u) & (slots.size() - 1u);
        return position;
    }
    void grow() {
        auto old = std::move(slots);
        slots.assign(old.size() * 2u, Slot{});
        used.clear();
        for (const auto& slot : old) {
            if (!slot.used) continue;
            const auto position = locate(slot.key);
            slots[position] = slot;
            used.push_back(static_cast<std::uint32_t>(position));
        }
    }
    std::vector<Slot> slots;
    std::vector<std::uint32_t> used;
};

constexpr std::uint64_t CanonicalKey(std::uint32_t type, std::uint32_t value) {
    return (static_cast<std::uint64_t>(type) << 32u) | value;
}

bool Hoistable(spv::Op op) {
    switch (op) {
    case spv::OpIAdd:
    case spv::OpISub:
    case spv::OpIMul:
    case spv::OpSNegate:
    case spv::OpNot:
    case spv::OpBitwiseAnd:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpShiftRightLogical:
    case spv::OpShiftRightArithmetic:
    case spv::OpShiftLeftLogical:
    case spv::OpBitFieldInsert:
    case spv::OpBitFieldSExtract:
    case spv::OpBitFieldUExtract:
    case spv::OpBitReverse:
    case spv::OpBitCount:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpUGreaterThan:
    case spv::OpSGreaterThan:
    case spv::OpUGreaterThanEqual:
    case spv::OpSGreaterThanEqual:
    case spv::OpULessThan:
    case spv::OpSLessThan:
    case spv::OpULessThanEqual:
    case spv::OpSLessThanEqual:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpLogicalOr:
    case spv::OpLogicalAnd:
    case spv::OpLogicalNot:
    case spv::OpSelect:
    case spv::OpUConvert:
    case spv::OpSConvert:
    case spv::OpBitcast:
        return true;
    default:
        return false;
    }
}

bool UniformBuiltIn(std::uint32_t builtIn) {
    switch (builtIn) {
    case spv::BuiltInWorkgroupId:
    case spv::BuiltInNumWorkgroups:
    case spv::BuiltInWorkgroupSize:
    case spv::BuiltInSubgroupSize:
    case spv::BuiltInNumSubgroups:
    case spv::BuiltInSubgroupId:
        return true;
    default:
        return false;
    }
}

bool UniformHoistingEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_SPIRV_UNIFORM_HOISTING");
        return text == nullptr || std::string_view(text) != "0";
    }();
    return enabled;
}

bool ParameterOperand(const Instruction& instruction, std::size_t position) {
    switch (Opcode(instruction)) {
    case spv::OpStore:
        return position == 2u;
    case spv::OpReturnValue:
        return position == 1u;
    case spv::OpFunctionCall:
        return position >= 4u;
    case spv::OpPhi:
        return position >= 3u && (position - 3u) % 2u == 0u;
    case spv::OpCompositeInsert:
        return position == 3u;
    case spv::OpCompositeConstruct:
    case spv::OpSelect:
    case spv::OpIAdd:
    case spv::OpISub:
    case spv::OpIMul:
    case spv::OpSNegate:
    case spv::OpNot:
    case spv::OpBitwiseAnd:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpUGreaterThan:
    case spv::OpSGreaterThan:
    case spv::OpUGreaterThanEqual:
    case spv::OpSGreaterThanEqual:
    case spv::OpULessThan:
    case spv::OpSLessThan:
    case spv::OpULessThanEqual:
    case spv::OpSLessThanEqual:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpLogicalOr:
    case spv::OpLogicalAnd:
    case spv::OpLogicalNot:
    case spv::OpUConvert:
    case spv::OpSConvert:
    case spv::OpBitcast:
    case spv::OpConvertUToF:
    case spv::OpConvertSToF:
    case spv::OpIAddCarry:
    case spv::OpISubBorrow:
    case spv::OpUMulExtended:
    case spv::OpSMulExtended:
        return position >= 3u;
    default:
        return false;
    }
}

bool ConstantParametersEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_SPIRV_CONSTANT_PARAMETERS");
        return text == nullptr || std::string_view(text) != "0";
    }();
    return enabled;
}

bool CfgCleanupEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_SPIRV_CFG_CLEANUP");
        return text == nullptr || std::string_view(text) != "0";
    }();
    return enabled;
}

struct ScalarType {
    std::uint32_t width;
    bool boolean;
};

struct IdPair {
    std::uint32_t first;
    std::uint32_t second;
};

template <typename T>
struct LazyAllocator {
    using value_type = T;

    LazyAllocator() = default;
    template <typename U>
    LazyAllocator(const LazyAllocator<U>&) {}

    T* allocate(std::size_t count) { return std::allocator<T>{}.allocate(count); }
    void deallocate(T* items, std::size_t count) { std::allocator<T>{}.deallocate(items, count); }
    template <typename U>
    void construct(U* item) { ::new (static_cast<void*>(item)) U; }
    template <typename U, typename... Arguments>
    void construct(U* item, Arguments&&... arguments) { ::new (static_cast<void*>(item)) U(std::forward<Arguments>(arguments)...); }

    friend bool operator==(const LazyAllocator&, const LazyAllocator&) { return true; }
};

class IdBits {
public:
    void Reset(std::size_t bound) {
        limit = bound;
        words.assign((bound + 63u) / 64u, 0u);
    }
    void Grow(std::size_t bound) {
        if (bound <= limit) return;
        limit = bound;
        words.resize((bound + 63u) / 64u, 0u);
    }
    std::size_t bound() const { return limit; }
    bool test(std::uint32_t id) const { return id < limit && ((words[id >> 6u] >> (id & 63u)) & 1u) != 0u; }
    bool set(std::uint32_t id) {
        auto& word = words[id >> 6u];
        const auto mask = std::uint64_t{1} << (id & 63u);
        if ((word & mask) != 0u) return false;
        word |= mask;
        return true;
    }
    void unset(std::uint32_t id) { words[id >> 6u] &= ~(std::uint64_t{1} << (id & 63u)); }
    std::uint32_t next(std::uint32_t id) const {
        while (id < limit) {
            const auto word = words[id >> 6u] >> (id & 63u);
            if (word != 0u) return std::min<std::uint32_t>(id + static_cast<std::uint32_t>(std::countr_zero(word)), static_cast<std::uint32_t>(limit));
            id = (id | 63u) + 1u;
        }
        return static_cast<std::uint32_t>(limit);
    }

private:
    std::vector<std::uint64_t> words;
    std::size_t limit = 0;
};

template <typename T>
class IdTable {
public:
    void Reset(std::size_t bound) {
        if (items.size() != bound) {
            std::vector<T, LazyAllocator<T>> fresh;
            fresh.reserve(bound + bound / 64u + 64u);
            fresh.resize(bound);
            items.swap(fresh);
        }
        present.Reset(bound);
        count = 0;
    }
    bool contains(std::uint32_t id) const { return present.test(id); }
    const T* find(std::uint32_t id) const { return contains(id) ? &items[id] : nullptr; }
    const T& at(std::uint32_t id) const {
        if (!contains(id)) throw std::out_of_range("prepared SPIR-V id has no entry");
        return items[id];
    }
    T& at(std::uint32_t id) {
        if (!contains(id)) throw std::out_of_range("prepared SPIR-V id has no entry");
        return items[id];
    }
    bool emplace(std::uint32_t id, T value) {
        check(id);
        if (present.test(id)) return false;
        items[id] = std::move(value);
        present.set(id);
        ++count;
        return true;
    }
    T& operator[](std::uint32_t id) {
        check(id);
        if (present.set(id)) {
            if constexpr (requires(T& item) { item.clear(); }) items[id].clear();
            else items[id] = T{};
            ++count;
        }
        return items[id];
    }
    void erase(std::uint32_t id) {
        if (!contains(id)) return;
        present.unset(id);
        items[id] = T{};
        --count;
    }
    void Grow(std::size_t bound) {
        if (bound <= items.size()) return;
        items.resize(bound);
        present.Grow(bound);
    }
    std::size_t size() const { return count; }
    bool empty() const { return count == 0; }
    class Iterator {
    public:
        Iterator(IdTable& table, std::uint32_t id) : table(table), id(table.present.next(id)) {}
        std::pair<std::uint32_t, T&> operator*() const { return {id, table.items[id]}; }
        Iterator& operator++() {
            id = table.present.next(id + 1u);
            return *this;
        }
        bool operator!=(const Iterator& other) const { return id != other.id; }

    private:
        IdTable& table;
        std::uint32_t id;
    };
    Iterator begin() { return Iterator(*this, 0u); }
    Iterator end() { return Iterator(*this, static_cast<std::uint32_t>(items.size())); }

private:
    void check(std::uint32_t id) const {
        if (id >= items.size()) throw std::runtime_error("prepared SPIR-V id exceeds the module bound");
    }
    std::vector<T, LazyAllocator<T>> items;
    IdBits present;
    std::size_t count = 0;
};

class IdSet {
public:
    void Reset(std::size_t bound) { present.Reset(bound); }
    void Grow(std::size_t bound) { present.Grow(bound); }
    bool contains(std::uint32_t id) const { return present.test(id); }
    bool insert(std::uint32_t id) {
        if (id >= present.bound()) throw std::runtime_error("prepared SPIR-V id exceeds the module bound");
        return present.set(id);
    }

private:
    IdBits present;
};

class Specialization {
public:
    explicit Specialization(std::span<const std::uint32_t> words) : arena(words.size()), numbering(SpirvValueNumbering()), srtGate(PipelineSpecialization::SrtGuardGate()), cleanup(CfgCleanupEnabled()), hoisting(UniformHoistingEnabled()), parameters(cleanup && ConstantParametersEnabled()) {
        if (words.size() < 5u || words[0] != spv::MagicNumber) throw std::runtime_error("invalid prepared SPIR-V header");
        header.assign(words.begin(), words.begin() + 5);
        bound = header[3];
        types.Reset(bound);
        values.Reset(bound);
        resultTypes.Reset(bound);
        vectorTypes.Reset(bound);
        removed.Reset(bound);
        decoratedResults.Reset(bound);
        aliases.Reset(bound);
        compositeIndex.Reset(bound);
        privateTables.Reset(bound);
        invariantVariables.Reset(bound);
        uniformSources.Reset(bound);
        opaqueTypes.Reset(bound);
        undefined.Reset(bound);
        constexpr std::uint32_t ReadOnly = 1u;
        constexpr std::uint32_t Aliased = 2u;
        constexpr std::uint32_t Shared = 4u;
        std::unordered_map<std::uint32_t, std::uint32_t> memoryFlags;
        std::unordered_map<std::uint32_t, std::uint32_t> pointees;
        std::unordered_map<std::uint32_t, std::uint32_t> elements;
        std::unordered_map<std::uint32_t, std::uint32_t> memberCounts;
        std::unordered_map<std::uint32_t, std::set<std::uint32_t>> readOnlyMembers;
        std::set<std::uint32_t> sharedBlocks;
        std::unordered_map<std::uint32_t, std::uint32_t> builtIns;
        std::vector<std::array<std::uint32_t, 3>> variables;
        constexpr std::uint32_t GlobalOwner = UINT32_MAX;
        std::vector<std::uint32_t> owners(bound, 0u);
        std::uint32_t functions = 0;
        std::uint32_t owner = 0;
        {
            std::size_t total = 0;
            for (std::size_t cursor = 5; cursor < words.size();) {
                const auto count = words[cursor] >> 16u;
                if (count == 0u || count > words.size() - cursor) break;
                ++total;
                cursor += count;
            }
            instructions.reserve(total);
        }
        for (std::size_t cursor = 5; cursor < words.size();) {
            const auto count = words[cursor] >> 16u;
            if (count == 0u || count > words.size() - cursor) throw std::runtime_error("truncated prepared SPIR-V instruction");
            instructions.emplace_back(words.begin() + cursor, words.begin() + cursor + count, ArenaAllocator<std::uint32_t>(&arena));
            const auto& instruction = instructions.back();
            const auto op = Opcode(instruction);
            if (op == spv::OpExtInstImport) extInstImports.Add(instruction);
            bool hasResult = false;
            bool hasType = false;
            spv::HasResultAndType(op, &hasResult, &hasType);
            if (hasResult && hasType) resultTypes.emplace(instruction.at(2), instruction.at(1));
            if (op == spv::OpDecorate || op == spv::OpDecorateId || op == spv::OpDecorateString) decoratedResults.insert(instruction.at(1));
            if (op == spv::OpGroupDecorate) for (std::size_t index = 2; index < instruction.size(); ++index) decoratedResults.insert(instruction[index]);
            if (op == spv::OpTypeBool) types.emplace(instruction.at(1), ScalarType{1u, true});
            if (op == spv::OpTypeInt) types.emplace(instruction.at(1), ScalarType{instruction.at(2), false});
            if (op == spv::OpTypeVector) vectorTypes.insert(instruction.at(1));
            if (op == spv::OpConstant && types.contains(instruction.at(1)) && types.at(instruction[1]).width <= 32u) values.emplace(instruction.at(2), instruction.at(3));
            if (op == spv::OpConstantTrue || op == spv::OpConstantFalse) values.emplace(instruction.at(2), op == spv::OpConstantTrue ? 1u : 0u);
            if ((op == spv::OpConstant || op == spv::OpConstantTrue || op == spv::OpConstantFalse) && values.contains(instruction.at(2))) canonical.emplace(CanonicalKey(instruction.at(1), values.at(instruction[2])), instruction[2]);
            if (op == spv::OpConstantComposite && instruction.size() >= 3u && compositeIndex.emplace(instruction.at(2), static_cast<std::uint32_t>(compositeElements.size()))) compositeElements.emplace_back(instruction.begin() + 3, instruction.end());
            if (op == spv::OpVariable && instruction.size() == 5u && (instruction[3] == spv::StorageClassPrivate || instruction[3] == spv::StorageClassFunction) && compositeIndex.contains(instruction[4])) privateTables.emplace(instruction.at(2), instruction[4]);
            if (op == spv::OpDecorate && instruction.size() >= 3u) {
                const auto decoration = instruction[2];
                if (decoration == spv::DecorationNonWritable) memoryFlags[instruction[1]] |= ReadOnly;
                if (decoration == spv::DecorationAliased) memoryFlags[instruction[1]] |= Aliased;
                if (decoration == spv::DecorationCoherent || decoration == spv::DecorationVolatile) memoryFlags[instruction[1]] |= Shared;
                if (decoration == spv::DecorationBuiltIn && instruction.size() >= 4u) builtIns[instruction[1]] = instruction[3];
                if (decoration == spv::DecorationBuiltIn && instruction.size() >= 4u && (instruction[3] == spv::BuiltInHelperInvocation || instruction[3] == spv::BuiltInSMIDNV || instruction[3] == spv::BuiltInWarpIDNV)) memoryFlags[instruction[1]] |= Shared;
            }
            if (op == spv::OpMemberDecorate && instruction.size() >= 4u) {
                if (instruction[3] == spv::DecorationNonWritable) readOnlyMembers[instruction[1]].insert(instruction[2]);
                if (instruction[3] == spv::DecorationCoherent || instruction[3] == spv::DecorationVolatile) sharedBlocks.insert(instruction[1]);
            }
            if (op == spv::OpTypeStruct && instruction.size() >= 2u) memberCounts[instruction[1]] = static_cast<std::uint32_t>(instruction.size() - 2u);
            if (op == spv::OpTypePointer && instruction.size() >= 4u) pointees[instruction[1]] = instruction[3];
            if (op == spv::OpTypeImage || op == spv::OpTypeSampler || op == spv::OpTypeSampledImage || op == spv::OpTypeAccelerationStructureKHR || op == spv::OpTypeRayQueryKHR) opaqueTypes.insert(instruction.at(1));
            if ((op == spv::OpTypeArray || op == spv::OpTypeRuntimeArray) && instruction.size() >= 3u) {
                elements[instruction[1]] = instruction[2];
                if (opaqueTypes.contains(instruction[2])) opaqueTypes.insert(instruction[1]);
            }
            if (op == spv::OpVariable && instruction.size() >= 4u) variables.push_back({instruction[2], instruction[1], instruction[3]});
            if (op == spv::OpUndef && instruction.size() >= 3u) undefined.insert(instruction[2]);
            if (op == spv::OpFunction) owner = ++functions;
            if (hasResult) {
                const std::size_t position = hasType ? 2u : 1u;
                const auto id = position < instruction.size() ? instruction[position] : bound;
                if (id >= bound || owners[id] != 0u) independentFunctions = false;
                else owners[id] = owner == 0u || op == spv::OpFunction ? GlobalOwner : owner;
            }
            if (op == spv::OpFunctionEnd) owner = 0u;
            cursor += count;
        }
        for (const auto& [variable, pointer, storage] : variables) {
            const auto flagged = memoryFlags.find(variable);
            const auto flags = flagged != memoryFlags.end() ? flagged->second : 0u;
            const auto pointee = pointees.find(pointer);
            auto block = pointee != pointees.end() ? pointee->second : 0u;
            for (std::size_t depth = 0; depth < 64u; ++depth) {
                const auto element = elements.find(block);
                if (element == elements.end()) break;
                block = element->second;
            }
            if ((flags & Shared) != 0u || sharedBlocks.contains(block)) continue;
            bool invariant = storage == spv::StorageClassInput || storage == spv::StorageClassUniformConstant || storage == spv::StorageClassPushConstant;
            if (!invariant && (flags & Aliased) == 0u) {
                const auto members = memberCounts.find(block);
                const auto readOnly = readOnlyMembers.find(block);
                invariant = (flags & ReadOnly) != 0u ||
                    (members != memberCounts.end() && members->second != 0u && readOnly != readOnlyMembers.end() && readOnly->second.size() == members->second && *readOnly->second.rbegin() < members->second);
            }
            if (!invariant) continue;
            invariantVariables.insert(variable);
            const auto builtIn = builtIns.find(variable);
            if (storage != spv::StorageClassInput || (builtIn != builtIns.end() && UniformBuiltIn(builtIn->second))) uniformSources.insert(variable);
        }
        IdTable<std::uint32_t> tablePointers;
        tablePointers.Reset(bound);
        owner = 0;
        functions = 0;
        for (const auto& instruction : instructions) {
            const auto op = Opcode(instruction);
            if (op == spv::OpFunction) owner = ++functions;
            const auto inside = owner;
            if (op == spv::OpFunctionEnd) owner = 0u;
            std::uint32_t switchLiteralWords = 1u;
            if (op == spv::OpSwitch && instruction.size() > 1u) {
                const auto* selectorType = resultTypes.find(instruction[1]);
                if (selectorType != nullptr && types.contains(*selectorType) && types.at(*selectorType).width == 64u) switchLiteralWords = 2u;
            }
            const auto foreign = [&](std::size_t index) {
                if (inside == 0u || instruction[index] >= bound) return;
                const auto defined = owners[instruction[index]];
                if (defined != 0u && defined != GlobalOwner && defined != inside) independentFunctions = false;
            };
            const auto local = [&] {
                if (inside == 0u || VisitIdOperands(instruction, switchLiteralWords, extInstImports, foreign)) return;
                decodedFunctions = false;
                for (std::size_t index = 1; index < instruction.size(); ++index) foreign(index);
            };
            if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain) && instruction.size() == 5u && privateTables.contains(instruction[3])) {
                tablePointers.emplace(instruction[2], instruction[3]);
                local();
                continue;
            }
            if ((op == spv::OpLoad && instruction.size() == 4u && tablePointers.contains(instruction[3])) || op == spv::OpVariable || op == spv::OpEntryPoint) {
                local();
                continue;
            }
            const auto escape = [&](std::size_t index) {
                if (!privateTables.empty()) {
                    privateTables.erase(instruction[index]);
                    if (const auto* table = tablePointers.find(instruction[index])) privateTables.erase(*table);
                }
                foreign(index);
            };
            if (!VisitIdOperands(instruction, switchLiteralWords, extInstImports, escape)) {
                if (inside != 0u) decodedFunctions = false;
                for (std::size_t index = 1; index < instruction.size(); ++index) escape(index);
            }
        }
        distinctTargets = scanDistinctBranchTargets();
    }

    std::vector<std::uint32_t> Run() {
        bool changed = true;
        bool numbered = false;
        bool deduplicated = false;
        bool merged = false;
        bool spliced = false;
        while (changed) {
            if (deduplicated) {
                changed = mergeFunctions();
                deduplicated = changed && duplicatesMerged && independentFunctions;
                pruneSettled = pruneSettled && !changed;
                continue;
            }
            changed = !numbered && !spliced && fold();
            changed |= !numbered && !spliced && !pruneSettled && prune();
            numbered = false;
            const bool settled = merged && !changed;
            const bool resumed = spliced;
            merged = false;
            spliced = false;
            if (!settled) changed |= propagateCopies();
            if (!changed && numbering && !settled) numbered = changed = numberValues();
            if (!changed && hoisting && !settled) changed = hoistValues(nullptr);
            if (!changed && hoisting && settled && !reorderedFunctions.empty()) changed = hoistValues(&reorderedFunctions);
            if (!changed && cleanup) {
                orderedReuse = settled;
                changed = mergeBlocks(resumed);
                merged = changed && blocksStable && independentFunctions;
                spliced = merged && !blocksAbsorbed;
                pruneSettled = pruneSettled && !changed;
            }
            if (!changed && cleanup) {
                changed = mergeFunctions();
                deduplicated = changed && duplicatesMerged && independentFunctions;
                pruneSettled = pruneSettled && !changed;
            }
        }
        shareConstants();
        removeDeadComputations();
        const auto referenced = referencedIds();
        removeUnreachableBlocks(referenced);
        removeUnusedConstants(referenced);
        std::vector<std::size_t> order;
        order.reserve(instructions.size());
        std::size_t total = header.size();
        {
            std::vector<std::size_t> copies;
            bool prefix = false;
            for (std::size_t index = 0; index < instructions.size(); ++index) {
                const auto& instruction = instructions[index];
                if (instruction.empty()) continue;
                total += instruction.size();
                const auto op = Opcode(instruction);
                if (op == spv::OpLabel) prefix = true;
                else if (prefix && op == spv::OpCopyObject) {
                    copies.push_back(index);
                    continue;
                } else if (prefix && op != spv::OpPhi && op != spv::OpLine && op != spv::OpNoLine) {
                    order.insert(order.end(), copies.begin(), copies.end());
                    copies.clear();
                    prefix = false;
                }
                order.push_back(index);
            }
            if (!copies.empty()) throw std::runtime_error("unterminated prepared phi block");
        }
        for (const auto& constant : constants) total += constant.size();
        std::vector<std::uint32_t> words;
        words.reserve(total);
        words.assign(header.begin(), header.end());
        bool inserted = false;
        for (const auto index : order) {
            const auto& instruction = instructions[index];
            if (!inserted && Opcode(instruction) == spv::OpFunction) {
                for (const auto& constant : constants) words.insert(words.end(), constant.begin(), constant.end());
                inserted = true;
            }
            if ((Opcode(instruction) == spv::OpName || Opcode(instruction) == spv::OpDecorate) && removed.contains(instruction.at(1))) continue;
            words.insert(words.end(), instruction.begin(), instruction.end());
        }
        return words;
    }

private:
    std::optional<std::uint32_t> value(std::uint32_t id) const {
        const auto* found = values.find(id);
        return found != nullptr ? std::optional(*found) : std::nullopt;
    }

    bool sameType(std::uint32_t id, std::uint32_t type) const {
        const auto* found = resultTypes.find(id);
        return found != nullptr && *found == type;
    }

    std::optional<std::uint32_t> identityOperand(spv::Op op, const Instruction& instruction) const {
        const auto left = value(instruction[3]);
        const auto right = value(instruction[4]);
        if (left.has_value() == right.has_value()) return std::nullopt;
        const auto equals = [](const std::optional<std::uint32_t>& operand, std::uint32_t number) { return operand.has_value() && *operand == number; };
        const auto kept = [&](std::size_t index) { return sameType(instruction[index], instruction[1]) ? std::optional(instruction[index]) : std::nullopt; };
        switch (op) {
        case spv::OpIMul:
            if (equals(left, 0u)) return kept(3u);
            if (equals(right, 0u)) return kept(4u);
            if (equals(left, 1u)) return kept(4u);
            if (equals(right, 1u)) return kept(3u);
            return std::nullopt;
        case spv::OpBitwiseAnd:
            if (equals(left, 0u)) return kept(3u);
            if (equals(right, 0u)) return kept(4u);
            return std::nullopt;
        case spv::OpIAdd:
        case spv::OpBitwiseOr:
        case spv::OpBitwiseXor:
            if (equals(left, 0u)) return kept(4u);
            if (equals(right, 0u)) return kept(3u);
            return std::nullopt;
        case spv::OpISub:
        case spv::OpShiftLeftLogical:
        case spv::OpShiftRightLogical:
            if (equals(right, 0u)) return kept(3u);
            return std::nullopt;
        default:
            return std::nullopt;
        }
    }

    std::optional<std::uint32_t> identityConstant(spv::Op op, const Instruction& instruction) const {
        if (instruction.size() != 5u || decoratedResults.contains(instruction[2])) return std::nullopt;
        const auto* type = types.find(instruction[1]);
        if (type == nullptr || type->width > 32u) return std::nullopt;
        const auto left = value(instruction[3]);
        const auto right = value(instruction[4]);
        if (op == spv::OpLogicalAnd && ((left && *left == 0u) || (right && *right == 0u))) return 0u;
        if (!numbering) return std::nullopt;
        if (op == spv::OpLogicalOr && ((left && *left != 0u) || (right && *right != 0u))) return 1u;
        if (instruction[3] != instruction[4] || undefined.contains(instruction[3])) return std::nullopt;
        switch (op) {
        case spv::OpIEqual:
        case spv::OpLogicalEqual:
        case spv::OpUGreaterThanEqual:
        case spv::OpSGreaterThanEqual:
        case spv::OpULessThanEqual:
        case spv::OpSLessThanEqual:
            return 1u;
        case spv::OpINotEqual:
        case spv::OpLogicalNotEqual:
        case spv::OpUGreaterThan:
        case spv::OpSGreaterThan:
        case spv::OpULessThan:
        case spv::OpSLessThan:
        case spv::OpISub:
        case spv::OpBitwiseXor:
            return 0u;
        default:
            return std::nullopt;
        }
    }

    std::optional<std::uint32_t> evaluate(const Instruction& instruction, const IdTable<IdPair>& constPointers) const {
        const auto op = Opcode(instruction);
        if (instruction.size() < 4u) return std::nullopt;
        const auto* type = types.find(instruction[1]);
        if (type == nullptr || type->width > 32u) return std::nullopt;
        if (op == spv::OpLoad && instruction.size() == 4u) {
            const auto* pointer = constPointers.find(instruction[3]);
            if (pointer == nullptr) return std::nullopt;
            const auto& elements = compositeElements[compositeIndex.at(pointer->first)];
            return pointer->second < elements.size() ? value(elements[pointer->second]) : std::nullopt;
        }
        const auto left = value(instruction[3]);
        if (!left) return std::nullopt;
        if (op == spv::OpCopyObject) return left;
        if (op == spv::OpLogicalNot) return *left == 0u;
        if (op == spv::OpNot) return ~*left;
        if (instruction.size() < 5u) return std::nullopt;
        const auto right = value(instruction[4]);
        if (!right) return std::nullopt;
        switch (op) {
        case spv::OpIAdd: return *left + *right;
        case spv::OpISub: return *left - *right;
        case spv::OpIMul: return *left * *right;
        case spv::OpUDiv: return *right != 0u ? std::optional(*left / *right) : std::nullopt;
        case spv::OpUMod: return *right != 0u ? std::optional(*left % *right) : std::nullopt;
        case spv::OpBitwiseAnd: return *left & *right;
        case spv::OpBitwiseOr: return *left | *right;
        case spv::OpBitwiseXor: return *left ^ *right;
        case spv::OpShiftRightLogical: return *right < type->width ? std::optional(*left >> *right) : std::nullopt;
        case spv::OpShiftLeftLogical: return *right < type->width ? std::optional(*left << *right) : std::nullopt;
        case spv::OpIEqual: return *left == *right;
        case spv::OpINotEqual: return *left != *right;
        case spv::OpULessThan: return *left < *right;
        case spv::OpULessThanEqual: return *left <= *right;
        case spv::OpUGreaterThan: return *left > *right;
        case spv::OpUGreaterThanEqual: return *left >= *right;
        case spv::OpLogicalEqual: return (*left != 0u) == (*right != 0u);
        case spv::OpLogicalNotEqual: return (*left != 0u) != (*right != 0u);
        case spv::OpLogicalAnd: return *left != 0u && *right != 0u;
        case spv::OpLogicalOr: return *left != 0u || *right != 0u;
        case spv::OpBitFieldUExtract: {
            if (instruction.size() != 6u) throw std::runtime_error("invalid prepared bitfield instruction");
            const auto count = value(instruction[5]);
            if (!count || *right > 32u || *count > 32u - *right) return std::nullopt;
            if (*count == 0u) return 0u;
            const auto mask = *count == 32u ? UINT32_MAX : (1u << *count) - 1u;
            return (*left >> *right) & mask;
        }
        default: return std::nullopt;
        }
    }

    bool fold() {
        bool changed = false;
        bool function = false;
        auto& extracts = foldExtracts;
        extracts.Reset(bound);
        auto& bitcasts = foldBitcasts;
        bitcasts.Reset(bound);
        auto& blockBitcasts = foldBlockBitcasts;
        auto& blockNanTests = foldBlockNanTests;
        blockBitcasts.clear();
        blockNanTests.clear();
        auto& constPointers = foldConstPointers;
        constPointers.Reset(bound);
        for (auto& instruction : instructions) {
            if (instruction.empty()) continue;
            auto op = Opcode(instruction);
            if (op == spv::OpFunction || op == spv::OpLabel) {
                blockBitcasts.clear();
                blockNanTests.clear();
            }
            if (op == spv::OpFunction) function = true;
            if (op == spv::OpFunctionEnd) function = false;
            if (!function) continue;
            if (!FoldRelevant(op)) continue;
            if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain) && instruction.size() == 5u && privateTables.contains(instruction[3])) {
                if (const auto index = value(instruction[4])) constPointers.emplace(instruction[2], IdPair{privateTables.at(instruction[3]), *index});
            }
            if (op == spv::OpSelect && instruction.size() == 6u) {
                if (const auto condition = value(instruction[3])) {
                    instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], instruction[*condition != 0u ? 4u : 5u]});
                    changed = true;
                } else if (instruction[4] == instruction[5]) {
                    instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], instruction[4]});
                    changed = true;
                }
            }
            if (op == spv::OpLogicalAnd && instruction.size() == 5u) {
                if (const auto left = value(instruction[3]); left && *left != 0u) {
                    instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], instruction[4]});
                    changed = true;
                } else if (const auto right = value(instruction[4]); right && *right != 0u) {
                    instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], instruction[3]});
                    changed = true;
                }
            }
            if (op == spv::OpLogicalOr && instruction.size() == 5u) {
                if (const auto left = value(instruction[3]); left && *left == 0u) {
                    instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], instruction[4]});
                    changed = true;
                } else if (const auto right = value(instruction[4]); right && *right == 0u) {
                    instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], instruction[3]});
                    changed = true;
                }
            }
            if (IdentityOperandOp(op) && instruction.size() == 5u && !decoratedResults.contains(instruction[2])) {
                if (const auto kept = identityOperand(op, instruction)) {
                    instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], *kept});
                    changed = true;
                }
            }
            if (numbering && Opcode(instruction) == op && instruction.size() == 5u && instruction[3] == instruction[4] && !decoratedResults.contains(instruction[2]) && !undefined.contains(instruction[3]) && sameType(instruction[3], instruction[1]) &&
                (op == spv::OpBitwiseAnd || op == spv::OpBitwiseOr || op == spv::OpLogicalAnd || op == spv::OpLogicalOr)) {
                instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], instruction[3]});
                changed = true;
            }
            if (op == spv::OpVectorExtractDynamic && instruction.size() == 5u) {
                if (const auto index = value(instruction[4])) {
                    instruction = Make(spv::OpCompositeExtract, {instruction[1], instruction[2], instruction[3], *index});
                    changed = true;
                }
            }
            if (op == spv::OpBitcast && instruction.size() == 4u) {
                const auto* chained = bitcasts.find(instruction[3]);
                const auto source = chained != nullptr && sameType(*chained, instruction[1]) ? *chained : instruction[3];
                if (sameType(source, instruction[1])) {
                    instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], source});
                    changed = true;
                } else {
                    const auto [found, inserted] = decoratedResults.contains(instruction[2])
                        ? std::pair{0u, true}
                        : blockBitcasts.tryEmplace({instruction[1], instruction[3]}, instruction[2]);
                    if (inserted) {
                        bitcasts.emplace(instruction[2], instruction[3]);
                    } else {
                        instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], found});
                        changed = true;
                    }
                }
            }
            const bool nanTest = (op == spv::OpIsNan && instruction.size() == 4u) || (op == spv::OpFUnordNotEqual && instruction.size() == 5u && instruction[3] == instruction[4]);
            const bool nanBits = instruction.size() == 5u && ((op == spv::OpBitwiseAnd && value(instruction[4]) == 0x7fffffffu) || (op == spv::OpUGreaterThan && value(instruction[4]) == 0x7f800000u));
            const bool nanSelect = op == spv::OpSelect && instruction.size() == 6u && value(instruction[5]) == 0xffc00000u;
            if ((nanTest || nanBits || nanSelect) && !decoratedResults.contains(instruction[2])) {
                const auto [found, inserted] = blockNanTests.tryEmplace({static_cast<std::uint32_t>(op), instruction[1], instruction[3], nanSelect ? instruction[4] : 0u}, instruction[2]);
                if (!inserted) {
                    instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], found});
                    changed = true;
                }
            }
            op = Opcode(instruction);
            if (op == spv::OpCompositeExtract && instruction.size() == 5u) extracts.emplace(instruction[2], IdPair{instruction[3], instruction[4]});
            if (op == spv::OpCompositeConstruct && instruction.size() == 7u) {
                const auto* first = extracts.find(instruction[3]);
                bool shuffle = first != nullptr && vectorTypes.contains(instruction[1]) && resultTypes.contains(first->first) && vectorTypes.contains(resultTypes.at(first->first));
                for (std::size_t index = 4; shuffle && index < instruction.size(); ++index) {
                    const auto* found = extracts.find(instruction[index]);
                    shuffle = found != nullptr && found->first == first->first;
                }
                if (shuffle) {
                    const auto source = first->first;
                    bool identity = resultTypes.contains(source) && resultTypes.at(source) == instruction[1];
                    Instruction replacement = Make(spv::OpVectorShuffle, {instruction[1], instruction[2], source, source});
                    for (std::size_t index = 3; index < instruction.size(); ++index) {
                        const auto channel = extracts.at(instruction[index]).second;
                        replacement.push_back(channel);
                        identity &= channel == index - 3u;
                    }
                    replacement[0] = (static_cast<std::uint32_t>(replacement.size()) << 16u) | spv::OpVectorShuffle;
                    instruction = identity ? Make(spv::OpCopyObject, {instruction[1], instruction[2], source}) : std::move(replacement);
                    changed = true;
                }
            }
            if (op == spv::OpCopyObject && values.contains(instruction.at(2))) continue;
            auto result = EvaluatedOp(op) ? evaluate(instruction, constPointers) : std::nullopt;
            if (!result && (numbering || srtGate) && IdentityConstantOp(op)) result = identityConstant(op, instruction);
            if (!result) continue;
            const auto type = types.at(instruction[1]);
            const auto bits = type.width == 32u ? *result : *result & ((1u << type.width) - 1u);
            values[instruction[2]] = bits;
            if (pruneConditions.contains(instruction[2])) pruneSettled = false;
            const auto [existing, created] = canonical.emplace(CanonicalKey(instruction[1], bits), instruction[2]);
            if (!created) aliases.emplace(instruction[2], existing->second);
            constants.push_back(type.boolean ? Make(bits != 0u ? spv::OpConstantTrue : spv::OpConstantFalse, {instruction[1], instruction[2]}) : Make(spv::OpConstant, {instruction[1], instruction[2], bits}));
            instruction.clear();
            changed = true;
        }
        return changed;
    }

    void resetCanonicalMemo() {
        canonicalMemo.Reset(bound);
        canonicalMemoBound = bound;
    }

    std::uint32_t canonicalValue(std::uint32_t id) const {
        if (!aliases.contains(id) && !values.contains(id)) return id;
        if (id >= canonicalMemoBound) return canonicalValueOf(id);
        if (const auto* memo = canonicalMemo.find(id)) return *memo;
        const auto result = canonicalValueOf(id);
        canonicalMemo.emplace(id, result);
        return result;
    }

    std::uint32_t canonicalValueOf(std::uint32_t id) const {
        if (const auto* alias = aliases.find(id)) id = *alias;
        if (decoratedResults.contains(id)) return id;
        const auto* number = values.find(id);
        const auto* type = number != nullptr ? resultTypes.find(id) : nullptr;
        if (type == nullptr) return id;
        const auto found = canonical.find(CanonicalKey(*type, *number));
        return found != canonical.end() && !decoratedResults.contains(found->second) ? found->second : id;
    }

    std::uint32_t switchLiteralWords(const Instruction& instruction) const {
        if (Opcode(instruction) != spv::OpSwitch || instruction.size() < 2u) return 1u;
        const auto* selectorType = resultTypes.find(instruction[1]);
        return selectorType != nullptr && types.contains(*selectorType) && types.at(*selectorType).width == 64u ? 2u : 1u;
    }

    void branchTargets(const Instruction& terminal, std::vector<std::uint32_t>& targets) const {
        switch (Opcode(terminal)) {
        case spv::OpBranch:
            targets.push_back(terminal.at(1));
            break;
        case spv::OpBranchConditional:
            targets.push_back(terminal.at(2));
            targets.push_back(terminal.at(3));
            break;
        case spv::OpSwitch: {
            targets.push_back(terminal.at(2));
            const auto stride = switchLiteralWords(terminal) + 1u;
            for (std::size_t index = 3; index + stride <= terminal.size(); index += stride) targets.push_back(terminal[index + stride - 1u]);
            break;
        }
        default:
            break;
        }
    }

    bool numberable(const Instruction& instruction, const IdTable<std::uint32_t>& bases) const {
        if (instruction.size() < 4u) return false;
        const auto op = Opcode(instruction);
        if (op == spv::OpPhi || op == spv::OpCopyObject || Derivative(op) || FloatArithmetic(op)) return false;
        if (op != spv::OpLoad && !PureInstruction(instruction)) return false;
        if (decoratedResults.contains(instruction[2])) return false;
        const auto end = std::min(IdOperandEnd(instruction), instruction.size());
        for (std::size_t index = 3; index < end; ++index) {
            if (undefined.contains(instruction[index])) return false;
        }
        if (op != spv::OpLoad) return true;
        if (opaqueTypes.contains(instruction[1])) return false;
        if (instruction.size() > 4u) {
            constexpr std::uint32_t aligned = static_cast<std::uint32_t>(spv::MemoryAccessAlignedMask);
            constexpr std::uint32_t allowed = aligned | static_cast<std::uint32_t>(spv::MemoryAccessNontemporalMask);
            const auto mask = instruction[4];
            if ((mask & ~allowed) != 0u || instruction.size() != ((mask & aligned) != 0u ? 6u : 5u)) return false;
        }
        const auto* base = bases.find(instruction[3]);
        return base != nullptr && invariantVariables.contains(*base);
    }

    const IdTable<std::uint32_t>& pointerBases() {
        auto& bases = basesScratch;
        bases.Reset(bound);
        for (const auto& instruction : instructions) {
            if (instruction.size() < 4u) continue;
            const auto op = Opcode(instruction);
            if (op == spv::OpVariable) {
                bases.emplace(instruction[2], instruction[2]);
            } else if (op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain || op == spv::OpPtrAccessChain || op == spv::OpInBoundsPtrAccessChain || op == spv::OpCopyObject) {
                if (const auto* base = bases.find(instruction[3])) {
                    const auto variable = *base;
                    bases.emplace(instruction[2], variable);
                }
            }
        }
        return bases;
    }

    bool scalarValue(std::uint32_t id) const {
        const auto* type = resultTypes.find(id);
        return type != nullptr && types.contains(*type);
    }

    bool hoistValues(const std::vector<std::size_t>* only) {
        resetCanonicalMemo();
        const auto& bases = basesFresh ? basesScratch : pointerBases();
        if (!basesFresh) numberedAt.clear();
        basesFresh = false;
        auto& scratch = hoistScratch;
        if (scratch.local.size() != bound) {
            scratch.local.assign(bound, NoBlock);
            scratch.blockOf.assign(bound, NoBlock);
            scratch.classOf.assign(bound, 0u);
            scratch.uniform.assign(bound, 0u);
            scratch.memberSlot.assign(bound, NoBlock);
        }
        bool changed = false;
        if (only != nullptr) {
            for (const auto first : *only) {
                auto last = first;
                while (last < instructions.size() && Opcode(instructions[last]) != spv::OpFunctionEnd) ++last;
                if (last == instructions.size()) throw std::logic_error("a reordered prepared function has no end");
                changed |= hoistFunction(first, last, bases, scratch);
            }
            return changed;
        }
        std::size_t begin = 0;
        for (std::size_t index = 0; index < instructions.size(); ++index) {
            if (instructions[index].empty()) continue;
            const auto op = Opcode(instructions[index]);
            if (op == spv::OpFunction) begin = index;
            if (op == spv::OpFunctionEnd) changed |= hoistFunction(begin, index, bases, scratch);
        }
        return changed;
    }

    struct HoistScratch {
        std::vector<std::uint32_t> enter;
        std::vector<std::uint32_t> leave;
        std::vector<std::uint32_t> preorder;
        std::vector<std::uint32_t> subtree;
        std::vector<std::uint32_t> position;
        std::vector<std::uint32_t> innermost;
        std::vector<std::pair<std::uint32_t, std::size_t>> stack;
        std::vector<std::uint32_t> memberSlot;
        std::vector<std::vector<std::size_t>> memberLists;
        std::vector<std::uint32_t> local;
        std::vector<std::uint32_t> blockOf;
        std::vector<std::uint32_t> classOf;
        std::vector<std::uint8_t> uniform;
        std::vector<std::uint32_t> defined;
    };

    bool hoistFunction(std::size_t begin, std::size_t end, const IdTable<std::uint32_t>& bases, HoistScratch& scratch) {
        const auto& graph = functionGraph(begin, end, scratch.local);
        const auto count = graph.starts.size();
        if (count < 2u) return false;
        const auto blockEnd = [&](std::size_t block) { return block + 1u < count ? graph.starts[block + 1u] : end; };
        auto& enter = scratch.enter;
        auto& leave = scratch.leave;
        auto& preorder = scratch.preorder;
        auto& subtree = scratch.subtree;
        enter.assign(count, 0u);
        leave.assign(count, 0u);
        subtree.assign(count, 0u);
        preorder.clear();
        {
            std::uint32_t clock = 0;
            auto& stack = scratch.stack;
            stack.assign(1u, {0u, 0u});
            enter[0] = clock++;
            subtree[0] = 0u;
            preorder.push_back(0u);
            while (!stack.empty()) {
                const auto block = stack.back().first;
                const auto next = stack.back().second;
                if (next < graph.children[block].size()) {
                    ++stack.back().second;
                    const auto child = graph.children[block][next];
                    enter[child] = clock++;
                    subtree[child] = static_cast<std::uint32_t>(preorder.size());
                    preorder.push_back(child);
                    stack.emplace_back(child, 0u);
                    continue;
                }
                leave[block] = clock++;
                subtree[block] = static_cast<std::uint32_t>(preorder.size()) - subtree[block];
                stack.pop_back();
            }
        }
        const auto reachable = [&](std::uint32_t block) { return graph.order[block] != NoBlock; };
        const auto dominates = [&](std::uint32_t over, std::uint32_t under) { return reachable(over) && reachable(under) && enter[over] <= enter[under] && leave[under] <= leave[over]; };
        auto& blockOfLabel = scratch.local;
        for (std::size_t block = 0; block < count; ++block) {
            auto& slot = blockOfLabel[instructions[graph.starts[block]].at(1)];
            if (slot == NoBlock) slot = static_cast<std::uint32_t>(block);
        }
        std::vector<std::pair<std::uint32_t, std::uint32_t>> loops;
        std::vector<std::size_t> insertAt(count);
        for (std::size_t block = 0; block < count; ++block) {
            auto last = blockEnd(block);
            while (last > graph.starts[block] + 1u && instructions[last - 1u].empty()) --last;
            insertAt[block] = last - 1u;
            for (auto index = graph.starts[block] + 1u; index < last; ++index) {
                const auto& instruction = instructions[index];
                const auto op = Opcode(instruction);
                if (op != spv::OpSelectionMerge && op != spv::OpLoopMerge) continue;
                insertAt[block] = index;
                if (op == spv::OpLoopMerge) {
                    const auto label = instruction.at(1);
                    loops.emplace_back(static_cast<std::uint32_t>(block), label < bound ? blockOfLabel[label] : NoBlock);
                }
            }
        }
        for (std::size_t block = 0; block < count; ++block) blockOfLabel[instructions[graph.starts[block]].at(1)] = NoBlock;
        const auto inLoop = [&](std::size_t loop, std::uint32_t block) {
            const auto [header, merge] = loops[loop];
            return dominates(header, block) && !(merge != NoBlock && dominates(merge, block));
        };
        auto& innermost = scratch.innermost;
        innermost.assign(count, NoBlock);
        {
            auto& position = scratch.position;
            position.assign(count, 0u);
            for (std::size_t at = 0; at < preorder.size(); ++at) position[preorder[at]] = static_cast<std::uint32_t>(at);
            for (std::size_t loop = 0; loop < loops.size(); ++loop) {
                const auto [header, merge] = loops[loop];
                if (!reachable(header)) continue;
                const auto first = position[header];
                for (auto at = first; at < first + subtree[header]; ++at) {
                    const auto block = preorder[at];
                    if (merge != NoBlock && dominates(merge, block)) continue;
                    if (innermost[block] == NoBlock || enter[header] > enter[loops[innermost[block]].first]) innermost[block] = static_cast<std::uint32_t>(loop);
                }
            }
        }
        auto& blockOf = scratch.blockOf;
        auto& classOf = scratch.classOf;
        auto& uniform = scratch.uniform;
        auto& defined = scratch.defined;
        defined.clear();
        for (auto index = begin; index < graph.starts[0]; ++index) {
            const auto result = Result(instructions[index]);
            if (result == 0u || result >= bound) continue;
            defined.push_back(result);
            blockOf[result] = 0u;
        }
        for (std::size_t block = 0; block < count; ++block) {
            for (auto index = graph.starts[block]; index < blockEnd(block); ++index) {
                const auto result = Result(instructions[index]);
                if (result == 0u || result >= bound) continue;
                defined.push_back(result);
                blockOf[result] = static_cast<std::uint32_t>(block);
            }
        }
        const auto uniformOf = [&](std::uint32_t id) { return id < bound && (blockOf[id] == NoBlock ? !undefined.contains(id) : uniform[id] != 0u); };
        const auto classOfId = [&](std::uint32_t id) { return id < bound && classOf[id] != 0u ? classOf[id] : canonicalValue(id); };
        auto& pool = valuePool;
        pool.clear();
        auto& table = valueTable;
        table.reset(pool, end - begin + 1u);
        auto& memberSlot = scratch.memberSlot;
        auto& memberLists = scratch.memberLists;
        std::size_t memberCount = 0;
        std::vector<std::uint32_t> classes;
        for (std::size_t block = 0; block < count; ++block) {
            if (!reachable(static_cast<std::uint32_t>(block))) continue;
            for (auto index = graph.starts[block] + 1u; index < blockEnd(block); ++index) {
                const auto& instruction = instructions[index];
                if (instruction.empty()) continue;
                const auto op = Opcode(instruction);
                const auto result = Result(instruction);
                if (result == 0u || result >= bound) continue;
                if (op == spv::OpCopyObject && instruction.size() == 4u && !decoratedResults.contains(result)) {
                    classOf[result] = classOfId(instruction[3]);
                    uniform[result] = uniformOf(instruction[3]) ? 1u : 0u;
                    continue;
                }
                if (numberedAt.empty() ? !numberable(instruction, bases) : numberedAt[index] == 0u) continue;
                const auto operands = IdOperandEnd(instruction);
                bool uniformOperands = true;
                for (std::size_t operand = 3; operand < operands; ++operand) uniformOperands = uniformOperands && uniformOf(instruction[operand]);
                if (op == spv::OpLoad) {
                    const auto* base = bases.find(instruction[3]);
                    uniformOperands = uniformOperands && base != nullptr && uniformSources.contains(*base);
                }
                uniform[result] = uniformOperands ? 1u : 0u;
                const auto offset = pool.size();
                pool.push_back(static_cast<std::uint32_t>(op));
                pool.push_back(instruction[1]);
                for (std::size_t operand = 3; operand < instruction.size(); ++operand) pool.push_back(operand < operands ? classOfId(instruction[operand]) : instruction[operand]);
                if (Commutative(op) && instruction.size() == 5u && pool[offset + 2u] > pool[offset + 3u]) std::swap(pool[offset + 2u], pool[offset + 3u]);
                const auto size = pool.size() - offset;
                const auto hash = HashWords(pool.data() + offset, size);
                std::uint32_t leader = result;
                if (const auto* found = table.find(offset, size, hash)) {
                    leader = *found;
                    pool.resize(offset);
                } else {
                    table.insert(offset, size, hash, result);
                }
                classOf[result] = leader;
                if (!uniformOperands || !Hoistable(op) || !scalarValue(result)) continue;
                bool scalarOperands = true;
                for (std::size_t operand = 3; operand < operands; ++operand) scalarOperands = scalarOperands && scalarValue(instruction[operand]);
                if (!scalarOperands) continue;
                auto& slot = memberSlot[leader];
                if (slot == NoBlock) {
                    slot = static_cast<std::uint32_t>(memberCount++);
                    if (memberLists.size() < memberCount) memberLists.emplace_back();
                    memberLists[slot].clear();
                    classes.push_back(leader);
                }
                memberLists[slot].push_back(index);
            }
        }
        struct Hoisted {
            std::uint32_t id;
            std::uint32_t block;
        };
        std::unordered_map<std::uint32_t, Hoisted> hoisted;
        std::vector<std::vector<Instruction>> inserts(count);
        bool changed = false;
        for (const auto group : classes) {
            const auto& list = memberLists[memberSlot[group]];
            if (list.size() < 2u) continue;
            auto common = blockOf[Result(instructions[list.front()])];
            bool spread = false;
            for (const auto index : list) {
                const auto block = blockOf[Result(instructions[index])];
                spread = spread || block != common;
                common = graph.intersect(common, block);
            }
            std::size_t anchor = list.size();
            for (std::size_t member = 0; member < list.size() && anchor == list.size(); ++member) {
                if (blockOf[Result(instructions[list[member]])] == common) anchor = member;
            }
            const auto& first = instructions[list.front()];
            Instruction moved = first;
            if (anchor == list.size()) {
                if (!spread) continue;
                if (const auto loop = innermost[common]; loop != NoBlock) {
                    bool inside = true;
                    for (const auto index : list) inside = inside && inLoop(loop, blockOf[Result(instructions[index])]);
                    if (!inside) continue;
                }
                bool available = true;
                for (std::size_t operand = 3; operand < IdOperandEnd(first) && available; ++operand) {
                    const auto id = first[operand];
                    if (id >= bound) {
                        available = false;
                        break;
                    }
                    if (blockOf[id] == NoBlock) continue;
                    const auto hoistedOperand = hoisted.find(classOfId(id));
                    if (hoistedOperand != hoisted.end() && dominates(hoistedOperand->second.block, common)) {
                        moved[operand] = hoistedOperand->second.id;
                        continue;
                    }
                    available = false;
                    for (const auto index : list) {
                        const auto candidate = instructions[index][operand];
                        if (candidate < bound && blockOf[candidate] != NoBlock && classOfId(candidate) == classOfId(id) && dominates(blockOf[candidate], common)) {
                            moved[operand] = candidate;
                            available = true;
                            break;
                        }
                    }
                }
                if (!available) continue;
            }
            const auto leader = anchor == list.size() ? Result(first) : Result(instructions[list[anchor]]);
            for (std::size_t member = 0; member < list.size(); ++member) {
                auto& instruction = instructions[list[member]];
                const auto result = Result(instruction);
                if (result == leader) {
                    if (anchor == list.size()) instruction.clear();
                    continue;
                }
                instruction = Make(spv::OpCopyObject, {instruction[1], result, leader});
            }
            if (anchor == list.size()) {
                inserts[common].push_back(std::move(moved));
                blockOf[leader] = common;
            }
            hoisted.emplace(group, Hoisted{leader, common});
            changed = true;
        }
        for (const auto group : classes) memberSlot[group] = NoBlock;
        for (const auto id : defined) {
            blockOf[id] = NoBlock;
            classOf[id] = 0u;
            uniform[id] = 0u;
        }
        bool moved = false;
        for (const auto& list : inserts) moved = moved || !list.empty();
        if (!moved) return changed;
        std::vector<std::uint32_t> pointBlock(end - begin + 1u, NoBlock);
        for (std::size_t block = 0; block < count; ++block) {
            if (!inserts[block].empty()) pointBlock[insertAt[block] - begin] = static_cast<std::uint32_t>(block);
        }
        std::vector<Instruction> rebuilt;
        rebuilt.reserve(end - begin + 1u);
        for (auto index = begin; index <= end; ++index) {
            if (const auto block = pointBlock[index - begin]; block != NoBlock) {
                for (auto& instruction : inserts[block]) rebuilt.push_back(std::move(instruction));
            }
            if (!instructions[index].empty()) rebuilt.push_back(std::move(instructions[index]));
        }
        if (rebuilt.size() > end - begin + 1u) throw std::logic_error("hoisting grew a prepared function");
        for (auto index = begin; index <= end; ++index) instructions[index] = Instruction{};
        for (std::size_t index = 0; index < rebuilt.size(); ++index) instructions[begin + index] = std::move(rebuilt[index]);
        return true;
    }

    bool numberValues() {
        resetCanonicalMemo();
        numberedAt.assign(instructions.size(), 0u);
        const auto& bases = pointerBases();
        auto& leaders = numberLeaders;
        leaders.Reset(bound);
        auto& local = localScratch();
        bool changed = false;
        std::size_t begin = 0;
        for (std::size_t index = 0; index < instructions.size(); ++index) {
            if (instructions[index].empty()) continue;
            const auto op = Opcode(instructions[index]);
            if (op == spv::OpFunction) begin = index;
            if (op == spv::OpFunctionEnd) changed |= numberFunction(begin, index, bases, leaders, local);
        }
        basesFresh = !changed;
        return changed;
    }

    struct FunctionGraph {
        std::vector<std::size_t> starts;
        std::vector<std::vector<std::uint32_t>> successors;
        std::vector<std::vector<std::uint32_t>> predecessors;
        std::vector<std::uint32_t> reversePostorder;
        std::vector<std::uint32_t> order;
        std::vector<std::uint32_t> dominators;
        std::vector<std::vector<std::uint32_t>> children;
        std::vector<std::uint32_t> labels;
        std::vector<std::uint32_t> targets;
        std::vector<std::uint8_t> visited;
        std::vector<std::pair<std::uint32_t, std::size_t>> stack;

        std::uint32_t intersect(std::uint32_t left, std::uint32_t right) const {
            while (left != right) {
                while (order[left] > order[right]) left = dominators[left];
                while (order[right] > order[left]) right = dominators[right];
            }
            return left;
        }
    };

    const FunctionGraph& functionGraph(std::size_t begin, std::size_t end, std::vector<std::uint32_t>& local) {
        auto& graph = graphScratch;
        graph.starts.clear();
        for (auto index = begin; index < end; ++index) {
            if (!instructions[index].empty() && Opcode(instructions[index]) == spv::OpLabel) graph.starts.push_back(index);
        }
        const auto count = graph.starts.size();
        if (count == 0u) return graph;
        auto& labels = graph.labels;
        labels.clear();
        for (std::size_t block = 0; block < count; ++block) {
            const auto label = instructions[graph.starts[block]].at(1);
            if (label >= bound) throw std::runtime_error("prepared SPIR-V id exceeds the module bound");
            local[label] = static_cast<std::uint32_t>(block);
            labels.push_back(label);
        }
        if (graph.successors.size() < count) graph.successors.resize(count);
        if (graph.predecessors.size() < count) graph.predecessors.resize(count);
        for (std::size_t block = 0; block < count; ++block) {
            graph.successors[block].clear();
            graph.predecessors[block].clear();
        }
        auto& targets = graph.targets;
        for (std::size_t block = 0; block < count; ++block) {
            auto last = block + 1u < count ? graph.starts[block + 1u] : end;
            while (last > graph.starts[block] + 1u && instructions[last - 1u].empty()) --last;
            targets.clear();
            branchTargets(instructions[last - 1u], targets);
            for (const auto target : targets) {
                const auto successor = target < bound ? local[target] : NoBlock;
                if (successor == NoBlock) {
                    for (const auto label : labels) local[label] = NoBlock;
                    throw std::runtime_error("prepared branch references a missing block");
                }
                graph.successors[block].push_back(successor);
                graph.predecessors[successor].push_back(static_cast<std::uint32_t>(block));
            }
        }
        for (const auto label : labels) local[label] = NoBlock;
        graph.reversePostorder.clear();
        graph.reversePostorder.reserve(count);
        auto& visited = graph.visited;
        visited.assign(count, 0u);
        auto& stack = graph.stack;
        stack.assign(1u, {0u, 0u});
        visited[0] = 1u;
        while (!stack.empty()) {
            const auto block = stack.back().first;
            const auto next = stack.back().second;
            if (next < graph.successors[block].size()) {
                ++stack.back().second;
                const auto successor = graph.successors[block][next];
                if (visited[successor] == 0u) {
                    visited[successor] = 1u;
                    stack.emplace_back(successor, 0u);
                }
                continue;
            }
            graph.reversePostorder.push_back(block);
            stack.pop_back();
        }
        std::reverse(graph.reversePostorder.begin(), graph.reversePostorder.end());
        graph.order.assign(count, NoBlock);
        for (std::size_t position = 0; position < graph.reversePostorder.size(); ++position) graph.order[graph.reversePostorder[position]] = static_cast<std::uint32_t>(position);
        graph.dominators.assign(count, NoBlock);
        graph.dominators[0] = 0u;
        for (bool moved = true; moved;) {
            moved = false;
            for (std::size_t position = 1; position < graph.reversePostorder.size(); ++position) {
                const auto block = graph.reversePostorder[position];
                auto chosen = NoBlock;
                for (const auto predecessor : graph.predecessors[block]) {
                    if (graph.dominators[predecessor] == NoBlock) continue;
                    chosen = chosen == NoBlock ? predecessor : graph.intersect(predecessor, chosen);
                }
                if (chosen != NoBlock && graph.dominators[block] != chosen) {
                    graph.dominators[block] = chosen;
                    moved = true;
                }
            }
        }
        if (graph.children.size() < count) graph.children.resize(count);
        for (std::size_t block = 0; block < count; ++block) graph.children[block].clear();
        for (std::size_t block = 1; block < count; ++block) {
            if (graph.dominators[block] != NoBlock) graph.children[graph.dominators[block]].push_back(static_cast<std::uint32_t>(block));
        }
        return graph;
    }

    bool numberFunction(std::size_t begin, std::size_t end, const IdTable<std::uint32_t>& bases, IdTable<std::uint32_t>& leaders, std::vector<std::uint32_t>& local) {
        const auto& graph = functionGraph(begin, end, local);
        const auto count = graph.starts.size();
        if (count == 0u) return false;
        const auto blockEnd = [&](std::size_t block) { return block + 1u < count ? graph.starts[block + 1u] : end; };
        const auto resolve = [&](std::uint32_t id) {
            if (const auto* leader = leaders.find(id)) id = *leader;
            return canonicalValue(id);
        };
        auto& pool = valuePool;
        pool.clear();
        auto& table = valueTable;
        table.reset(pool, end - begin + 1u);
        auto& marks = numberMarks;
        marks.assign(count, {0u, 0u});
        auto& walk = numberWalk;
        walk.assign(1u, {0u, false});
        bool changed = false;
        while (!walk.empty()) {
            const auto [block, leaving] = walk.back();
            walk.pop_back();
            if (leaving) {
                while (table.size() > marks[block].first) table.pop();
                pool.resize(marks[block].second);
                continue;
            }
            marks[block] = {table.size(), pool.size()};
            walk.emplace_back(block, true);
            for (auto index = graph.starts[block] + 1u; index < blockEnd(block); ++index) {
                auto& instruction = instructions[index];
                if (instruction.empty()) continue;
                const auto op = Opcode(instruction);
                if (op == spv::OpCopyObject && instruction.size() == 4u && !decoratedResults.contains(instruction[2])) {
                    leaders[instruction[2]] = resolve(instruction[3]);
                    continue;
                }
                const bool candidate = numberable(instruction, bases);
                numberedAt[index] = candidate ? 1u : 0u;
                if (!candidate) continue;
                const auto offset = pool.size();
                pool.push_back(static_cast<std::uint32_t>(op));
                pool.push_back(instruction[1]);
                const auto operands = IdOperandEnd(instruction);
                for (std::size_t operand = 3; operand < instruction.size(); ++operand) pool.push_back(operand < operands ? resolve(instruction[operand]) : instruction[operand]);
                if (Commutative(op) && instruction.size() == 5u && pool[offset + 2u] > pool[offset + 3u]) std::swap(pool[offset + 2u], pool[offset + 3u]);
                const auto size = pool.size() - offset;
                const auto hash = HashWords(pool.data() + offset, size);
                const auto* found = table.find(offset, size, hash);
                if (found == nullptr) {
                    table.insert(offset, size, hash, instruction[2]);
                    continue;
                }
                const auto leader = *found;
                pool.resize(offset);
                leaders[instruction[2]] = leader;
                instruction = Make(spv::OpCopyObject, {instruction[1], instruction[2], leader});
                changed = true;
            }
            for (auto child = graph.children[block].rbegin(); child != graph.children[block].rend(); ++child) walk.emplace_back(*child, false);
        }
        return changed;
    }

    void retarget(Instruction& terminal, std::uint32_t from, std::uint32_t to) const {
        switch (Opcode(terminal)) {
        case spv::OpBranch:
            if (terminal.at(1) == from) terminal[1] = to;
            break;
        case spv::OpBranchConditional:
            if (terminal.at(2) == from) terminal[2] = to;
            if (terminal.at(3) == from) terminal[3] = to;
            break;
        case spv::OpSwitch: {
            if (terminal.at(2) == from) terminal[2] = to;
            const auto stride = switchLiteralWords(terminal) + 1u;
            for (std::size_t index = 3; index + stride <= terminal.size(); index += stride) {
                if (terminal[index + stride - 1u] == from) terminal[index + stride - 1u] = to;
            }
            break;
        }
        default:
            throw std::runtime_error("prepared branch to an empty block has no branch terminator");
        }
    }

    bool distinctBranchTargets() const {
        return distinctTargets;
    }

    bool scanDistinctBranchTargets() const {
        return header.at(1) >= 0x00010600u || std::any_of(instructions.begin(), instructions.end(), [](const auto& instruction) {
            return !instruction.empty() && Opcode(instruction) == spv::OpExecutionMode && instruction.size() >= 3u && instruction[2] == spv::ExecutionModeMaximallyReconvergesKHR;
        });
    }

    bool mergeBlocks(bool resumed) {
        const bool distinct = distinctBranchTargets();
        auto& structural = mergeStructural;
        auto& continues = mergeContinues;
        auto& ranges = mergeRanges;
        if (!resumed) {
            structural.Reset(bound);
            continues.Reset(bound);
            ranges.clear();
            std::size_t begin = 0;
            for (std::size_t index = 0; index < instructions.size(); ++index) {
                const auto& instruction = instructions[index];
                const auto op = Opcode(instruction);
                if (op == spv::OpSelectionMerge && instruction.size() >= 2u) structural.insert(instruction[1]);
                if (op == spv::OpLoopMerge && instruction.size() >= 3u) {
                    structural.insert(instruction[1]);
                    structural.insert(instruction[2]);
                    continues.insert(instruction[2]);
                }
                if (op == spv::OpFunction) begin = index;
                if (op == spv::OpFunctionEnd) ranges.emplace_back(begin, index);
            }
        }
        auto& local = localScratch();
        bool changed = false;
        blocksStable = true;
        blocksAbsorbed = false;
        reorderedFunctions.clear();
        if (!orderedReuse) {
            for (const auto id : orderedFunctions) orderedSeen[id] = 0u;
            orderedFunctions.clear();
        }
        std::size_t kept = 0;
        for (const auto& [begin, end] : ranges) {
            if (!mergeFunctionBlocks(begin, end, structural, continues, local, distinct)) continue;
            changed = true;
            ranges[kept++] = {begin, end};
        }
        ranges.resize(kept);
        return changed;
    }

    bool knownOrdered(std::size_t begin, std::size_t end, const FunctionGraph& graph) {
        const auto& function = instructions[begin];
        const auto id = function.size() > 2u ? function[2] : 0u;
        const bool cached = id != 0u && id < bound;
        if (cached && orderedSeen.size() < bound) orderedSeen.resize(bound, 0u);
        if (cached && orderedSeen[id] != 0u) return true;
        if (!orderedFunction(begin, end, graph)) return false;
        if (cached) {
            orderedSeen[id] = 1u;
            orderedFunctions.push_back(id);
        }
        return true;
    }

    bool orderedFunction(std::size_t begin, std::size_t end, const FunctionGraph& graph) {
        const auto count = graph.starts.size();
        for (std::size_t block = 1; block < count; ++block) {
            if (graph.order[block] != NoBlock && graph.dominators[block] >= block) return false;
        }
        const auto blockEnd = [&](std::size_t block) { return block + 1u < count ? graph.starts[block + 1u] : end; };
        auto& enter = orderEnter;
        auto& leave = orderLeave;
        enter.assign(count, 0u);
        leave.assign(count, 0u);
        {
            std::uint32_t clock = 0;
            std::vector<std::pair<std::uint32_t, std::size_t>> stack{{0u, 0u}};
            enter[0] = clock++;
            while (!stack.empty()) {
                const auto block = stack.back().first;
                const auto next = stack.back().second;
                if (next < graph.children[block].size()) {
                    ++stack.back().second;
                    const auto child = graph.children[block][next];
                    enter[child] = clock++;
                    stack.emplace_back(child, 0u);
                    continue;
                }
                leave[block] = clock++;
                stack.pop_back();
            }
        }
        if (orderBlock.size() != bound) {
            orderBlock.assign(bound, NoBlock);
            orderIndex.assign(bound, 0u);
        }
        auto& defined = orderDefined;
        defined.clear();
        const auto prologue = static_cast<std::uint32_t>(count);
        for (std::size_t block = 0, index = begin; index < end; ++index) {
            while (block < count && graph.starts[block] == index) ++block;
            const auto& instruction = instructions[index];
            if (instruction.empty()) continue;
            bool hasResult = false;
            bool hasType = false;
            spv::HasResultAndType(Opcode(instruction), &hasResult, &hasType);
            const std::size_t position = hasType ? 2u : 1u;
            const auto result = hasResult && position < instruction.size() ? instruction[position] : 0u;
            if (result == 0u || result >= bound) continue;
            defined.push_back(result);
            orderBlock[result] = block == 0u ? prologue : static_cast<std::uint32_t>(block - 1u);
            orderIndex[result] = index;
        }
        bool ordered = true;
        for (std::size_t block = 0; block < count && ordered; ++block) {
            if (graph.order[block] == NoBlock) continue;
            for (auto index = graph.starts[block] + 1u; index < blockEnd(block) && ordered; ++index) {
                const auto& instruction = instructions[index];
                if (instruction.empty()) continue;
                const auto op = Opcode(instruction);
                if (op == spv::OpPhi || (op != spv::OpLoad && !PureInstruction(instruction))) continue;
                const auto operands = std::min(IdOperandEnd(instruction), instruction.size());
                for (std::size_t operand = 3; operand < operands; ++operand) {
                    const auto id = instruction[operand];
                    if (id >= bound) continue;
                    const auto from = orderBlock[id];
                    if (from == NoBlock || from == prologue) continue;
                    if (from == block ? orderIndex[id] < index : graph.order[from] != NoBlock && enter[from] <= enter[block] && leave[block] <= leave[from]) continue;
                    ordered = false;
                    break;
                }
            }
        }
        for (const auto id : defined) orderBlock[id] = NoBlock;
        return ordered;
    }

    bool mergeFunctionBlocks(std::size_t begin, std::size_t end, const IdSet& structural, const IdSet& continues, std::vector<std::uint32_t>& local, bool distinct) {
        const auto& graph = functionGraph(begin, end, local);
        const auto count = graph.starts.size();
        if (count < 2u) return false;
        const auto blockEnd = [&](std::size_t block) { return block + 1u < count ? graph.starts[block + 1u] : end; };
        const auto labelOf = [&](std::size_t block) { return instructions[graph.starts[block]].at(1); };
        std::vector<std::size_t> terminals(count);
        std::vector<std::uint8_t> headers(count, 0u);
        std::vector<std::uint8_t> phis(count, 0u);
        std::vector<std::uint8_t> forwarding(count, 0u);
        std::vector<std::uint32_t> selectionMerges(count, 0u);
        for (std::size_t block = 0; block < count; ++block) {
            std::size_t live = 0;
            auto terminal = graph.starts[block];
            for (auto index = graph.starts[block]; index < blockEnd(block); ++index) {
                if (instructions[index].empty()) continue;
                ++live;
                terminal = index;
                const auto op = Opcode(instructions[index]);
                if (op == spv::OpPhi) phis[block] = 1u;
                if (op == spv::OpLoopMerge) headers[block] = 1u;
                if (op == spv::OpSelectionMerge) {
                    headers[block] = 1u;
                    selectionMerges[block] = instructions[index].at(1);
                }
            }
            terminals[block] = terminal;
            forwarding[block] = live == 2u && Opcode(instructions[terminal]) == spv::OpBranch ? 1u : 0u;
        }
        const auto reachable = [&](std::size_t block) { return graph.order[block] != NoBlock; };
        std::vector<std::uint8_t> touched(count, 0u);
        std::vector<std::uint32_t> next(count, NoBlock);
        std::vector<std::uint32_t> absorbedBy(count, NoBlock);
        bool absorbed = false;
        for (std::size_t block = 0; block < count; ++block) {
            if (!reachable(block) || headers[block] != 0u || Opcode(instructions[terminals[block]]) != spv::OpBranch || graph.successors[block].size() != 1u) continue;
            const auto successor = graph.successors[block][0];
            if (successor == 0u || successor == block || next[block] != NoBlock || absorbedBy[successor] != NoBlock || graph.predecessors[successor].size() != 1u) continue;
            if (structural.contains(labelOf(successor)) || phis[successor] != 0u) continue;
            if (headers[successor] != 0u) {
                auto root = static_cast<std::uint32_t>(block);
                while (absorbedBy[root] != NoBlock) root = absorbedBy[root];
                if (continues.contains(labelOf(root))) continue;
            }
            next[block] = successor;
            absorbedBy[successor] = static_cast<std::uint32_t>(block);
            touched[block] = 1u;
            touched[successor] = 1u;
            absorbed = true;
        }
        bool changed = absorbed;
        if (absorbed && blocksStable) blocksStable = knownOrdered(begin, end, graph);
        std::vector<std::uint32_t> predecessors;
        for (std::size_t block = 1; block < count; ++block) {
            if (!reachable(block) || touched[block] != 0u || forwarding[block] == 0u || structural.contains(labelOf(block))) continue;
            const auto target = graph.successors[block][0];
            if (target == block || touched[target] != 0u) continue;
            predecessors.assign(graph.predecessors[block].begin(), graph.predecessors[block].end());
            std::sort(predecessors.begin(), predecessors.end());
            predecessors.erase(std::unique(predecessors.begin(), predecessors.end()), predecessors.end());
            const auto lands = [&](std::uint32_t label) { return label == labelOf(block) || label == labelOf(target); };
            bool splice = !predecessors.empty();
            for (const auto predecessor : predecessors) {
                if (!splice) break;
                const auto& terminal = instructions[terminals[predecessor]];
                const bool selectionArm = selectionMerges[predecessor] == labelOf(target) && Opcode(terminal) != spv::OpBranch;
                const bool fallThrough = headers[predecessor] == 0u && Opcode(terminal) == spv::OpBranch;
                const bool collapses = distinct && Opcode(terminal) == spv::OpBranchConditional && lands(terminal.at(2)) && lands(terminal.at(3));
                splice = reachable(predecessor) && touched[predecessor] == 0u && predecessor != target && (selectionArm || fallThrough) && !collapses;
            }
            if (splice && phis[target] != 0u) {
                const auto& targets = graph.successors[predecessors.front()];
                splice = predecessors.size() == 1u && std::find(targets.begin(), targets.end(), target) == targets.end();
            }
            if (!splice) continue;
            if (!changed && blocksStable) blocksStable = knownOrdered(begin, end, graph);
            const auto from = labelOf(block);
            const auto to = labelOf(target);
            for (const auto predecessor : predecessors) {
                retarget(instructions[terminals[predecessor]], from, to);
                touched[predecessor] = 1u;
            }
            if (phis[target] != 0u) {
                const auto parent = labelOf(predecessors.front());
                for (auto index = graph.starts[target] + 1u; index < blockEnd(target); ++index) {
                    auto& instruction = instructions[index];
                    if (instruction.empty() || Opcode(instruction) != spv::OpPhi) continue;
                    for (std::size_t operand = 4; operand < instruction.size(); operand += 2u) {
                        if (instruction[operand] == from) instruction[operand] = parent;
                    }
                }
            }
            removed.insert(from);
            for (auto index = graph.starts[block]; index < blockEnd(block); ++index) instructions[index].clear();
            touched[block] = 1u;
            touched[target] = 1u;
            changed = true;
        }
        if (!absorbed) return changed;
        blocksAbsorbed = true;
        const auto rootOf = [&](std::uint32_t block) {
            while (absorbedBy[block] != NoBlock) block = absorbedBy[block];
            return block;
        };
        for (std::size_t block = 0; block < count; ++block) {
            if (absorbedBy[block] == NoBlock || next[block] != NoBlock) continue;
            const auto from = labelOf(block);
            const auto to = labelOf(rootOf(static_cast<std::uint32_t>(block)));
            for (const auto successor : graph.successors[block]) {
                for (auto index = graph.starts[successor] + 1u; index < blockEnd(successor); ++index) {
                    auto& instruction = instructions[index];
                    if (instruction.empty() || Opcode(instruction) != spv::OpPhi) continue;
                    for (std::size_t operand = 4; operand < instruction.size(); operand += 2u) {
                        if (instruction[operand] == from) instruction[operand] = to;
                    }
                }
            }
        }
        std::vector<Instruction> rebuilt;
        rebuilt.reserve(end - begin + 1u);
        for (auto index = begin; index < graph.starts[0]; ++index) {
            if (!instructions[index].empty()) rebuilt.push_back(std::move(instructions[index]));
        }
        std::size_t latest = 0;
        bool reordered = false;
        for (std::size_t block = 0; block < count; ++block) {
            if (absorbedBy[block] != NoBlock) continue;
            for (auto current = static_cast<std::uint32_t>(block); current != NoBlock; current = next[current]) {
                const auto first = absorbedBy[current] == NoBlock ? graph.starts[current] : graph.starts[current] + 1u;
                if (absorbedBy[current] != NoBlock) removed.insert(labelOf(current));
                for (auto index = first; index < blockEnd(current); ++index) {
                    if (instructions[index].empty() || (next[current] != NoBlock && index == terminals[current])) continue;
                    reordered = reordered || index < latest;
                    latest = index;
                    rebuilt.push_back(std::move(instructions[index]));
                }
            }
        }
        if (reordered) reorderedFunctions.push_back(begin);
        rebuilt.push_back(std::move(instructions[end]));
        for (auto index = begin; index <= end; ++index) instructions[index] = Instruction{};
        for (std::size_t index = 0; index < rebuilt.size(); ++index) instructions[begin + index] = std::move(rebuilt[index]);
        return true;
    }

    struct FunctionShape {
        std::size_t first = 0;
        std::size_t last = 0;
        std::uint32_t id = 0;
        std::size_t words = 0;
        std::vector<std::uint64_t> shape;
        std::vector<std::uint32_t> slots;
        std::vector<std::uint32_t> locals;
        std::vector<std::array<std::size_t, 3>> uses;
    };

    std::optional<FunctionShape> functionShape(std::size_t first, std::size_t last, const std::set<std::uint32_t>& unmergeable,
                                               const std::vector<std::pair<std::uint32_t, std::size_t>>& decorations,
                                               const std::unordered_map<std::uint32_t, std::uint32_t>& replaced) const {
        constexpr std::uint64_t GlobalId = 1ull << 32u;
        constexpr std::uint64_t LocalId = 2ull << 32u;
        constexpr std::uint64_t Decoration = 3ull << 32u;
        constexpr std::uint64_t Slot = 4ull << 32u;
        FunctionShape result;
        result.first = first;
        result.last = last;
        result.id = instructions[first].at(2);
        std::unordered_map<std::uint32_t, std::uint32_t> ordinals;
        for (auto index = first; index <= last; ++index) {
            const auto& instruction = instructions[index];
            if (instruction.empty()) continue;
            result.words += instruction.size();
            bool hasResult = false;
            bool hasType = false;
            spv::HasResultAndType(Opcode(instruction), &hasResult, &hasType);
            if (!hasResult) continue;
            const auto id = instruction.at(hasType ? 2u : 1u);
            if (unmergeable.contains(id) || !ordinals.emplace(id, static_cast<std::uint32_t>(result.locals.size())).second) return std::nullopt;
            result.locals.push_back(id);
        }
        std::unordered_map<std::uint32_t, std::uint32_t> slotOf;
        auto& idPositions = shapePositions;
        for (auto index = first; index <= last; ++index) {
            const auto& instruction = instructions[index];
            if (instruction.empty()) continue;
            idPositions.assign(instruction.size(), 0u);
            if (!VisitIdOperands(instruction, switchLiteralWords(instruction), extInstImports, [&](std::size_t position) { idPositions[position] = 1u; })) return std::nullopt;
            bool hasResult = false;
            bool hasType = false;
            spv::HasResultAndType(Opcode(instruction), &hasResult, &hasType);
            if (hasResult && (hasType ? 2u : 1u) < instruction.size()) idPositions[hasType ? 2u : 1u] = 1u;
            result.shape.push_back(instruction[0]);
            for (std::size_t position = 1; position < instruction.size(); ++position) {
                const auto word = instruction[position];
                if (idPositions[position] == 0u) {
                    result.shape.push_back(word);
                } else if (const auto found = ordinals.find(word); found != ordinals.end()) {
                    result.shape.push_back(LocalId | found->second);
                } else if (const auto merged = replaced.find(word); merged != replaced.end()) {
                    result.shape.push_back(GlobalId | merged->second);
                } else {
                    const auto value = canonicalValue(word);
                    if (parameters && !decoratedResults.contains(word) && values.contains(value) && ParameterOperand(instruction, position)) {
                        const auto [slot, created] = slotOf.try_emplace(value, static_cast<std::uint32_t>(result.slots.size()));
                        if (created) result.slots.push_back(value);
                        result.uses.push_back({index, position, slot->second});
                        result.shape.push_back(Slot | slot->second);
                    } else {
                        result.shape.push_back(GlobalId | value);
                    }
                }
            }
        }
        for (const auto slot : result.slots) result.shape.push_back(GlobalId | resultTypes.at(slot));
        std::vector<std::vector<std::uint32_t>> list;
        for (std::size_t ordinal = 0; ordinal < result.locals.size(); ++ordinal) {
            const auto local = result.locals[ordinal];
            auto found = std::lower_bound(decorations.begin(), decorations.end(), local, [](const auto& entry, std::uint32_t id) { return entry.first < id; });
            if (found == decorations.end() || found->first != local) continue;
            list.clear();
            for (; found != decorations.end() && found->first == local; ++found) list.emplace_back(instructions[found->second].begin() + 2, instructions[found->second].end());
            std::sort(list.begin(), list.end());
            for (const auto& decoration : list) {
                result.shape.push_back(Decoration | ordinal);
                result.shape.push_back(decoration.size());
                result.shape.insert(result.shape.end(), decoration.begin(), decoration.end());
            }
        }
        return result;
    }

    void growBound(std::uint32_t count) {
        if (count > 0x3fffffu - bound) throw std::runtime_error("specialized SPIR-V has no free id for a function parameter");
        bound += count;
        header[3] = bound;
        types.Grow(bound);
        values.Grow(bound);
        resultTypes.Grow(bound);
        vectorTypes.Grow(bound);
        removed.Grow(bound);
        decoratedResults.Grow(bound);
        aliases.Grow(bound);
        compositeIndex.Grow(bound);
        privateTables.Grow(bound);
        invariantVariables.Grow(bound);
        uniformSources.Grow(bound);
        opaqueTypes.Grow(bound);
        undefined.Grow(bound);
    }

    bool mergeFunctions() {
        resetCanonicalMemo();
        duplicatesMerged = false;
        std::set<std::uint32_t> entryPoints;
        std::vector<std::pair<std::uint32_t, std::size_t>> decorations;
        std::set<std::uint32_t> unmergeable;
        std::vector<std::pair<std::size_t, std::size_t>> functions;
        std::unordered_map<std::uint32_t, std::size_t> calls;
        std::size_t begin = 0;
        for (std::size_t index = 0; index < instructions.size(); ++index) {
            const auto& instruction = instructions[index];
            if (instruction.empty()) continue;
            const auto op = Opcode(instruction);
            if (op == spv::OpEntryPoint && instruction.size() >= 3u) entryPoints.insert(instruction[2]);
            if (op == spv::OpDecorate && instruction.size() >= 2u) decorations.emplace_back(instruction[1], index);
            if ((op == spv::OpDecorateId || op == spv::OpDecorateString) && instruction.size() >= 2u) unmergeable.insert(instruction[1]);
            if (op == spv::OpGroupDecorate) unmergeable.insert(instruction.begin() + 2, instruction.end());
            if (op == spv::OpFunctionCall && instruction.size() >= 4u) ++calls[instruction[3]];
            if (op == spv::OpFunction) begin = index;
            if (op == spv::OpFunctionEnd) functions.emplace_back(begin, index);
        }
        std::sort(decorations.begin(), decorations.end());
        std::map<std::vector<std::uint64_t>, std::uint32_t> kept;
        std::map<std::vector<std::uint64_t>, std::vector<FunctionShape>> shapes;
        std::unordered_map<std::uint32_t, std::uint32_t> replaced;
        std::vector<std::pair<std::size_t, std::size_t>> duplicates;
        for (const auto& [first, last] : functions) {
            const auto function = instructions[first].at(2);
            if (entryPoints.contains(function) || decoratedResults.contains(function)) continue;
            auto shape = functionShape(first, last, unmergeable, decorations, replaced);
            if (!shape) continue;
            auto key = shape->shape;
            for (const auto slot : shape->slots) key.push_back(slot);
            const auto [found, inserted] = kept.try_emplace(std::move(key), function);
            if (!inserted) {
                replaced.emplace(function, found->second);
                duplicates.emplace_back(first, last);
                continue;
            }
            if (parameters && !shape->slots.empty()) shapes[shape->shape].push_back(std::move(*shape));
        }
        const auto redirect = [&](const std::unordered_map<std::uint32_t, std::uint32_t>& targets) {
            for (auto& instruction : instructions) {
                if (Opcode(instruction) != spv::OpFunctionCall || instruction.size() < 4u) continue;
                for (auto found = targets.find(instruction[3]); found != targets.end(); found = targets.find(instruction[3])) instruction[3] = found->second;
            }
        };
        const auto erase = [&](std::size_t first, std::size_t last) {
            for (auto index = first; index <= last; ++index) {
                if (const auto result = Result(instructions[index])) removed.insert(result);
                instructions[index].clear();
            }
        };
        if (!duplicates.empty()) {
            for (const auto& [first, last] : duplicates) erase(first, last);
            redirect(replaced);
            duplicatesMerged = true;
            return true;
        }
        struct Merge {
            std::vector<FunctionShape>* group;
            std::vector<std::uint32_t> varying;
        };
        std::vector<Merge> merges;
        std::uint32_t needed = 0;
        for (auto& [shape, group] : shapes) {
            if (group.size() < 2u) continue;
            std::vector<std::uint32_t> varying;
            for (std::uint32_t slot = 0; slot < group.front().slots.size(); ++slot) {
                bool differs = false;
                for (const auto& member : group) differs = differs || member.slots[slot] != group.front().slots[slot];
                if (differs) varying.push_back(slot);
            }
            std::size_t saved = 0;
            std::size_t sites = 0;
            for (std::size_t member = 0; member < group.size(); ++member) {
                if (member != 0u) saved += group[member].words;
                if (const auto found = calls.find(group[member].id); found != calls.end()) sites += found->second;
            }
            std::size_t parameterCount = 0;
            for (auto index = group.front().first; index <= group.front().last; ++index) parameterCount += Opcode(instructions[index]) == spv::OpFunctionParameter ? 1u : 0u;
            const auto cost = varying.size() * 3u + 3u + parameterCount + varying.size() + sites * varying.size();
            if (varying.empty() || saved <= cost) continue;
            needed += static_cast<std::uint32_t>(varying.size()) + 1u;
            merges.push_back({&group, std::move(varying)});
        }
        if (merges.empty()) return false;
        auto next = bound;
        growBound(needed);
        std::vector<std::pair<std::size_t, std::vector<Instruction>>> insertions;
        std::unordered_map<std::uint32_t, std::pair<std::uint32_t, const FunctionShape*>> callees;
        for (auto& merge : merges) {
            auto& group = *merge.group;
            const auto& keptShape = group.front();
            auto& function = instructions[keptShape.first];
            std::vector<std::uint32_t> signature;
            std::size_t parameterEnd = keptShape.first + 1u;
            for (auto index = keptShape.first + 1u; index <= keptShape.last; ++index) {
                if (instructions[index].empty()) continue;
                if (Opcode(instructions[index]) != spv::OpFunctionParameter) break;
                signature.push_back(instructions[index].at(1));
                parameterEnd = index + 1u;
            }
            std::vector<std::uint32_t> added;
            std::vector<Instruction> declared;
            for (const auto slot : merge.varying) {
                const auto type = resultTypes.at(keptShape.slots[slot]);
                const auto parameter = next++;
                resultTypes.emplace(parameter, type);
                signature.push_back(type);
                added.push_back(parameter);
                declared.push_back(Make(spv::OpFunctionParameter, {type, parameter}));
            }
            std::uint32_t functionType = 0;
            for (const auto& instruction : instructions) {
                if (Opcode(instruction) != spv::OpTypeFunction || instruction.size() != signature.size() + 3u || instruction[2] != function.at(1)) continue;
                if (std::equal(signature.begin(), signature.end(), instruction.begin() + 3)) functionType = instruction[1];
            }
            for (const auto& instruction : constants) {
                if (Opcode(instruction) != spv::OpTypeFunction || instruction.size() != signature.size() + 3u || instruction[2] != function.at(1)) continue;
                if (std::equal(signature.begin(), signature.end(), instruction.begin() + 3)) functionType = instruction[1];
            }
            if (functionType == 0u) {
                functionType = next++;
                Instruction type{(static_cast<std::uint32_t>(signature.size() + 3u) << 16u) | spv::OpTypeFunction, functionType, function.at(1)};
                type.insert(type.end(), signature.begin(), signature.end());
                constants.push_back(std::move(type));
            }
            function[4] = functionType;
            std::vector<std::uint32_t> parameterOf(keptShape.slots.size(), 0u);
            for (std::size_t index = 0; index < merge.varying.size(); ++index) parameterOf[merge.varying[index]] = added[index];
            for (const auto& [index, position, slot] : keptShape.uses) {
                if (parameterOf[slot] != 0u) instructions[index][position] = parameterOf[slot];
            }
            insertions.emplace_back(parameterEnd, std::move(declared));
            for (const auto& member : group) callees.emplace(member.id, std::pair{keptShape.id, &member});
        }
        for (auto& instruction : instructions) {
            if (Opcode(instruction) != spv::OpFunctionCall || instruction.size() < 4u) continue;
            const auto found = callees.find(instruction[3]);
            if (found == callees.end()) continue;
            const auto& [target, member] = found->second;
            const Merge* owner = nullptr;
            for (const auto& merge : merges) {
                if (merge.group->front().id == target) owner = &merge;
            }
            Instruction call(instruction.begin(), instruction.end());
            call[3] = target;
            for (const auto slot : owner->varying) call.push_back(member->slots[slot]);
            call[0] = (static_cast<std::uint32_t>(call.size()) << 16u) | spv::OpFunctionCall;
            instruction = std::move(call);
        }
        for (const auto& merge : merges) {
            for (std::size_t member = 1; member < merge.group->size(); ++member) erase((*merge.group)[member].first, (*merge.group)[member].last);
        }
        std::sort(insertions.begin(), insertions.end(), [](const auto& left, const auto& right) { return left.first > right.first; });
        for (auto& [position, declared] : insertions) {
            instructions.insert(instructions.begin() + static_cast<std::ptrdiff_t>(position), std::make_move_iterator(declared.begin()), std::make_move_iterator(declared.end()));
        }
        return true;
    }

    std::vector<std::uint32_t>& pruneSlotScratch() {
        if (pruneSlotOf.size() != bound) pruneSlotOf.assign(bound, NoBlock);
        return pruneSlotOf;
    }

    bool prune() {
        const bool distinct = distinctBranchTargets();
        auto& slotOf = pruneSlotScratch();
        auto& blocks = pruneRanges;
        auto& marks = pruneMarks;
        blocks.clear();
        marks.clear();
        std::vector<std::uint32_t> entries;
        std::uint32_t block = 0;
        bool entry = false;
        bool duplicate = false;
        for (std::size_t index = 0; index < instructions.size() && !duplicate; ++index) {
            const auto& instruction = instructions[index];
            if (instruction.empty()) continue;
            const auto op = Opcode(instruction);
            if (op == spv::OpFunction) entry = true;
            if (op == spv::OpFunctionEnd) block = 0;
            if (op == spv::OpLabel) {
                block = instruction.at(1);
                if (entry) entries.push_back(block);
                entry = false;
                if (block != 0u && block < bound) {
                    if (slotOf[block] != NoBlock) {
                        duplicate = true;
                        continue;
                    }
                    slotOf[block] = static_cast<std::uint32_t>(blocks.size());
                    blocks.push_back({block, index, index, 0u, marks.size(), false});
                }
                if (block >= bound) duplicate = true;
            }
            if (block == 0u || duplicate) continue;
            auto& current = blocks.back();
            current.last = index;
            ++current.count;
            if (op == spv::OpLoopMerge) current.loop = true;
            if (op == spv::OpLoopMerge || op == spv::OpSelectionMerge || op == spv::OpPhi) marks.push_back(index);
        }
        if (duplicate) {
            for (const auto& item : blocks) slotOf[item.label] = NoBlock;
            pruneSettled = false;
            return pruneSlow();
        }
        const auto blockCount = blocks.size();
        bool terminated = true;
        for (const auto& item : blocks) terminated = terminated && BlockTerminator(Opcode(instructions[item.last]));
        auto& conditions = pruneConditions;
        conditions.Reset(bound);
        const auto marksOf = [&](std::uint32_t slot) {
            const auto first = blocks[slot].marks;
            const auto last = slot + 1u < blockCount ? blocks[slot + 1u].marks : marks.size();
            return std::span<const std::size_t>(marks.data() + first, last - first);
        };
        auto& order = pruneOrderList;
        order.resize(blockCount);
        for (std::uint32_t slot = 0; slot < blockCount; ++slot) order[slot] = slot;
        std::sort(order.begin(), order.end(), [&](std::uint32_t left, std::uint32_t right) { return blocks[left].label < blocks[right].label; });
        const auto slotAt = [&](std::uint32_t label) {
            if (label >= slotOf.size() || slotOf[label] == NoBlock) throw std::out_of_range("prepared SPIR-V id has no entry");
            return slotOf[label];
        };
        bool changed = false;
        const auto linearSelection = [&](std::uint32_t target, std::uint32_t merge) {
            std::set<std::uint32_t> visited;
            while (target != merge) {
                if (!visited.insert(target).second) return false;
                const auto slot = slotAt(target);
                for (const auto index : marksOf(slot)) {
                    const auto op = Opcode(instructions[index]);
                    if (op == spv::OpSelectionMerge || op == spv::OpLoopMerge) return false;
                }
                const auto& terminal = instructions[blocks[slot].last];
                const auto op = Opcode(terminal);
                if (op == spv::OpBranchConditional || op == spv::OpSwitch) return false;
                if (op != spv::OpBranch) return true;
                target = terminal.at(1);
            }
            return true;
        };
        auto& loopHeaders = pruneLoopHeaders;
        loopHeaders.Reset(bound);
        std::map<std::uint32_t, std::uint32_t> continueHeaders;
        for (const auto slot : order) {
            if (!blocks[slot].loop) continue;
            const auto label = blocks[slot].label;
            for (const auto index : marksOf(slot)) {
                if (Opcode(instructions[index]) != spv::OpLoopMerge) continue;
                loopHeaders.insert(label);
                continueHeaders.emplace(instructions[index].at(2), label);
            }
        }
        auto& successorList = pruneSuccessorList;
        auto& successorRange = pruneSuccessorRange;
        successorList.clear();
        successorRange.assign(blockCount, {0u, 0u});
        for (const auto slot : order) {
            auto& terminal = instructions[blocks[slot].last];
            auto op = Opcode(terminal);
            if ((op == spv::OpBranchConditional || op == spv::OpSwitch) && terminal.size() > 1u && terminal[1] < bound) conditions.insert(terminal[1]);
            std::uint32_t target = 0;
            const bool loop = blocks[slot].loop;
            if (!loop && op == spv::OpBranchConditional) {
                if (const auto condition = value(terminal.at(1)); condition.has_value() && !loopHeaders.contains(terminal.at(*condition != 0u ? 3u : 2u))) target = terminal.at(*condition != 0u ? 2u : 3u);
            } else if (!loop && op == spv::OpSwitch) {
                if (const auto selector = value(terminal.at(1))) {
                    target = terminal.at(2);
                    if ((terminal.size() - 3u) % 2u != 0u) throw std::runtime_error("invalid prepared 32-bit switch");
                    for (std::size_t index = 3; index < terminal.size(); index += 2u) if (terminal[index] == *selector) target = terminal[index + 1u];
                }
            }
            if (target != 0u) {
                bool retainMerge = false;
                for (const auto index : marksOf(slot)) {
                    auto& instruction = instructions[index];
                    if (Opcode(instruction) != spv::OpSelectionMerge) continue;
                    retainMerge = !linearSelection(target, instruction.at(1));
                    if (!retainMerge) instruction.clear();
                }
                const auto replacement = !retainMerge ? Make(spv::OpBranch, {target}) : op == spv::OpSwitch ? Make(spv::OpSwitch, {terminal.at(1), target}) :
                    distinct ? terminal : Make(spv::OpBranchConditional, {terminal.at(1), target, target});
                if (terminal != replacement) {
                    terminal = replacement;
                    changed = true;
                }
                op = Opcode(terminal);
            }
            const auto first = successorList.size();
            if (op == spv::OpBranch) successorList.push_back(terminal.at(1));
            else if (op == spv::OpBranchConditional) {
                const auto whenTrue = terminal.at(2);
                const auto whenFalse = terminal.at(3);
                successorList.push_back(whenTrue);
                successorList.push_back(whenFalse);
            } else if (op == spv::OpSwitch) {
                successorList.push_back(terminal.at(2));
                const auto* selectorType = resultTypes.find(terminal.at(1));
                const auto stride = selectorType != nullptr && types.contains(*selectorType) && types.at(*selectorType).width == 64u ? 3u : 2u;
                for (std::size_t index = 3; index + stride <= terminal.size(); index += stride) successorList.push_back(terminal[index + stride - 1u]);
            }
            successorRange[slot] = {first, successorList.size()};
        }
        const auto successorsOf = [&](std::uint32_t slot) { return std::span<const std::uint32_t>(successorList.data() + successorRange[slot].first, successorRange[slot].second - successorRange[slot].first); };
        auto& live = pruneLive;
        live.Reset(bound);
        auto pending = entries;
        while (!pending.empty()) {
            const auto label = pending.back();
            pending.pop_back();
            if (label >= slotOf.size() || slotOf[label] == NoBlock) throw std::runtime_error("prepared branch references a missing block");
            if (!live.insert(label)) continue;
            const auto successors = successorsOf(slotOf[label]);
            pending.insert(pending.end(), successors.begin(), successors.end());
        }
        const auto backEdge = [&](std::uint32_t label) {
            const auto header = continueHeaders.find(label);
            return !live.contains(label) && header != continueHeaders.end() && live.contains(header->second) ? header->second : 0u;
        };
        const auto keptEdge = [&](std::uint32_t parent, std::uint32_t label) {
            if (!live.contains(parent)) return false;
            const auto successors = successorsOf(slotOf[parent]);
            return std::find(successors.begin(), successors.end(), label) != successors.end();
        };
        const auto clearBlock = [&](std::uint32_t slot) {
            for (auto index = blocks[slot].first + 1u; index <= blocks[slot].last; ++index) {
                auto& instruction = instructions[index];
                if (const auto result = Result(instruction)) removed.insert(result);
                instruction.clear();
            }
        };
        for (const auto slot : order) {
            const auto label = blocks[slot].label;
            const auto last = blocks[slot].last;
            if (const auto header = backEdge(label)) {
                const auto branch = Make(spv::OpBranch, {header});
                if (blocks[slot].count == 2u && instructions[last] == branch) continue;
                clearBlock(slot);
                instructions[last] = branch;
                changed = true;
                continue;
            }
            if (!live.contains(label)) {
                if (blocks[slot].count == 2u && Opcode(instructions[last]) == spv::OpUnreachable) continue;
                clearBlock(slot);
                instructions[last] = Make(spv::OpUnreachable, {});
                changed = true;
                continue;
            }
            for (const auto index : marksOf(slot)) {
                auto& instruction = instructions[index];
                if (instruction.empty() || Opcode(instruction) != spv::OpPhi) continue;
                if (instruction.size() > 5u && (instruction.size() - 3u) % 2u == 0u) {
                    bool kept = true;
                    for (std::size_t operand = 3; kept && operand + 1u < instruction.size(); operand += 2u) kept = keptEdge(instruction[operand + 1u], label);
                    if (kept) continue;
                }
                Instruction phi(instruction.begin(), instruction.begin() + 3);
                for (std::size_t operand = 3; operand + 1u < instruction.size(); operand += 2u) {
                    const auto parent = instruction[operand + 1u];
                    if (keptEdge(parent, label)) phi.insert(phi.end(), {instruction[operand], parent});
                    else if (backEdge(parent) == label) phi.insert(phi.end(), {instruction[2], parent});
                }
                if (phi.size() == 3u) throw std::runtime_error("reachable prepared phi has no predecessor");
                if (phi == instruction && phi.size() != 5u) continue;
                phi[0] = (static_cast<std::uint32_t>(phi.size()) << 16u) | spv::OpPhi;
                instruction = phi.size() == 5u ? Make(spv::OpCopyObject, {phi[1], phi[2], phi[3]}) : std::move(phi);
                changed = true;
            }
        }
        for (const auto& item : blocks) slotOf[item.label] = NoBlock;
        pruneSettled = !changed && terminated && independentFunctions;
        return changed;
    }

    bool pruneSlow() {
        const bool distinct = distinctBranchTargets();
        auto& blocks = pruneBlocks;
        blocks.Reset(bound);
        std::vector<std::uint32_t> entries;
        std::uint32_t block = 0;
        bool entry = false;
        for (std::size_t index = 0; index < instructions.size(); ++index) {
            const auto& instruction = instructions[index];
            if (instruction.empty()) continue;
            const auto op = Opcode(instruction);
            if (op == spv::OpFunction) entry = true;
            if (op == spv::OpFunctionEnd) block = 0;
            if (op == spv::OpLabel) {
                block = instruction.at(1);
                if (entry) entries.push_back(block);
                entry = false;
            }
            if (block != 0u) blocks[block].push_back(index);
        }
        bool changed = false;
        const auto linearSelection = [&](std::uint32_t target, std::uint32_t merge) {
            std::set<std::uint32_t> visited;
            while (target != merge) {
                if (!visited.insert(target).second) return false;
                const auto& indices = blocks.at(target);
                for (const auto index : indices) {
                    const auto op = Opcode(instructions[index]);
                    if (op == spv::OpSelectionMerge || op == spv::OpLoopMerge) return false;
                }
                const auto& terminal = instructions[indices.back()];
                const auto op = Opcode(terminal);
                if (op == spv::OpBranchConditional || op == spv::OpSwitch) return false;
                if (op != spv::OpBranch) return true;
                target = terminal.at(1);
            }
            return true;
        };
        auto& loopHeaders = pruneLoopHeaders;
        loopHeaders.Reset(bound);
        std::map<std::uint32_t, std::uint32_t> continueHeaders;
        for (const auto& [label, indices] : blocks) {
            for (const auto index : indices) {
                if (Opcode(instructions[index]) != spv::OpLoopMerge) continue;
                loopHeaders.insert(label);
                continueHeaders.emplace(instructions[index].at(2), label);
            }
        }
        auto& edges = pruneEdges;
        edges.Reset(bound);
        for (const auto& [label, indices] : blocks) {
            auto& terminal = instructions[indices.back()];
            auto op = Opcode(terminal);
            std::uint32_t target = 0;
            bool loop = false;
            for (const auto index : indices) loop |= Opcode(instructions[index]) == spv::OpLoopMerge;
            if (!loop && op == spv::OpBranchConditional) {
                if (const auto condition = value(terminal.at(1)); condition.has_value() && !loopHeaders.contains(terminal.at(*condition != 0u ? 3u : 2u))) target = terminal.at(*condition != 0u ? 2u : 3u);
            } else if (!loop && op == spv::OpSwitch) {
                if (const auto selector = value(terminal.at(1))) {
                    target = terminal.at(2);
                    if ((terminal.size() - 3u) % 2u != 0u) throw std::runtime_error("invalid prepared 32-bit switch");
                    for (std::size_t index = 3; index < terminal.size(); index += 2u) if (terminal[index] == *selector) target = terminal[index + 1u];
                }
            }
            if (target != 0u) {
                bool retainMerge = false;
                for (const auto index : indices) {
                    auto& instruction = instructions[index];
                    if (Opcode(instruction) != spv::OpSelectionMerge) continue;
                    retainMerge = !linearSelection(target, instruction.at(1));
                    if (!retainMerge) instruction.clear();
                }
                const auto replacement = !retainMerge ? Make(spv::OpBranch, {target}) : op == spv::OpSwitch ? Make(spv::OpSwitch, {terminal.at(1), target}) :
                    distinct ? terminal : Make(spv::OpBranchConditional, {terminal.at(1), target, target});
                if (terminal != replacement) {
                    terminal = replacement;
                    changed = true;
                }
                op = Opcode(terminal);
            }
            auto& successors = edges[label];
            if (op == spv::OpBranch) successors.push_back(terminal.at(1));
            else if (op == spv::OpBranchConditional) successors = {terminal.at(2), terminal.at(3)};
            else if (op == spv::OpSwitch) {
                successors.push_back(terminal.at(2));
                const auto* selectorType = resultTypes.find(terminal.at(1));
                const auto stride = selectorType != nullptr && types.contains(*selectorType) && types.at(*selectorType).width == 64u ? 3u : 2u;
                for (std::size_t index = 3; index + stride <= terminal.size(); index += stride) successors.push_back(terminal[index + stride - 1u]);
            }
        }
        auto& live = pruneLive;
        live.Reset(bound);
        auto pending = entries;
        while (!pending.empty()) {
            const auto label = pending.back();
            pending.pop_back();
            if (!blocks.contains(label)) throw std::runtime_error("prepared branch references a missing block");
            if (!live.insert(label)) continue;
            const auto& successors = edges.at(label);
            pending.insert(pending.end(), successors.begin(), successors.end());
        }
        const auto backEdge = [&](std::uint32_t label) {
            const auto header = continueHeaders.find(label);
            return !live.contains(label) && header != continueHeaders.end() && live.contains(header->second) ? header->second : 0u;
        };
        for (const auto& [label, indices] : blocks) {
            if (const auto header = backEdge(label)) {
                const auto branch = Make(spv::OpBranch, {header});
                if (indices.size() == 2u && instructions[indices.back()] == branch) continue;
                for (std::size_t index = 1; index < indices.size(); ++index) {
                    auto& instruction = instructions[indices[index]];
                    if (const auto result = Result(instruction)) removed.insert(result);
                    instruction.clear();
                }
                instructions[indices.back()] = branch;
                changed = true;
                continue;
            }
            if (!live.contains(label)) {
                if (indices.size() == 2u && Opcode(instructions[indices.back()]) == spv::OpUnreachable) continue;
                for (std::size_t index = 1; index < indices.size(); ++index) {
                    auto& instruction = instructions[indices[index]];
                    if (const auto result = Result(instruction)) removed.insert(result);
                    instruction.clear();
                }
                instructions[indices.back()] = Make(spv::OpUnreachable, {});
                changed = true;
                continue;
            }
            for (const auto index : indices) {
                auto& instruction = instructions[index];
                if (instruction.empty() || Opcode(instruction) != spv::OpPhi) continue;
                Instruction phi(instruction.begin(), instruction.begin() + 3);
                for (std::size_t operand = 3; operand + 1u < instruction.size(); operand += 2u) {
                    const auto parent = instruction[operand + 1u];
                    if (live.contains(parent) && std::ranges::find(edges.at(parent), label) != edges.at(parent).end()) phi.insert(phi.end(), {instruction[operand], parent});
                    else if (backEdge(parent) == label) phi.insert(phi.end(), {instruction[2], parent});
                }
                if (phi.size() == 3u) throw std::runtime_error("reachable prepared phi has no predecessor");
                if (phi == instruction && phi.size() != 5u) continue;
                phi[0] = (static_cast<std::uint32_t>(phi.size()) << 16u) | spv::OpPhi;
                instruction = phi.size() == 5u ? Make(spv::OpCopyObject, {phi[1], phi[2], phi[3]}) : std::move(phi);
                changed = true;
            }
        }
        return changed;
    }

    IdSet referencedIds() const {
        IdSet referenced;
        referenced.Reset(bound);
        for (const auto& instruction : instructions) {
            if (instruction.empty()) continue;
            std::uint32_t switchLiteralWords = 1u;
            if (Opcode(instruction) == spv::OpSwitch && instruction.size() > 1u) {
                const auto* selectorType = resultTypes.find(instruction[1]);
                if (selectorType != nullptr && types.contains(*selectorType) && types.at(*selectorType).width == 64u) switchLiteralWords = 2u;
            }
            if (!VisitIdOperands(instruction, switchLiteralWords, extInstImports, [&](std::size_t index) { referenced.insert(instruction[index]); })) {
                for (std::size_t index = 1; index < instruction.size(); ++index) {
                    if (instruction[index] < bound) referenced.insert(instruction[index]);
                }
            }
        }
        return referenced;
    }

    void removeUnreachableBlocks(const IdSet& referenced) {
        const auto next = [&](std::size_t index) {
            while (++index < instructions.size() && instructions[index].empty()) {}
            return index;
        };
        std::size_t previous = instructions.size();
        for (std::size_t index = 0; index < instructions.size(); ++index) {
            if (instructions[index].empty()) continue;
            const auto op = Opcode(instructions[index]);
            const auto following = next(index);
            const bool entry = previous < instructions.size() && (Opcode(instructions[previous]) == spv::OpFunction || Opcode(instructions[previous]) == spv::OpFunctionParameter);
            if (op == spv::OpLabel && !entry && following < instructions.size() && Opcode(instructions[following]) == spv::OpUnreachable && !referenced.contains(instructions[index].at(1))) {
                removed.insert(instructions[index].at(1));
                instructions[index].clear();
                instructions[following].clear();
                index = following;
                continue;
            }
            previous = index;
        }
    }

    void removeUnusedConstants(const IdSet& referenced) {
        std::erase_if(constants, [&](const Instruction& constant) {
            const auto id = Result(constant);
            if (referenced.contains(id)) return false;
            removed.insert(id);
            return true;
        });
    }

    void shareConstants() {
        if (aliases.empty()) return;
        bool function = false;
        for (auto& instruction : instructions) {
            if (instruction.empty()) continue;
            const auto op = Opcode(instruction);
            if (op == spv::OpFunction) function = true;
            if (op == spv::OpFunctionEnd) function = false;
            if (!function) continue;
            VisitInputs(instruction, [&](std::size_t index) {
                const auto* found = aliases.find(instruction[index]);
                if (found != nullptr) instruction[index] = *found;
            });
        }
    }

    bool propagateCopies() {
        auto& copies = copiesScratch;
        copies.Reset(bound);
        auto& kept = copiesKept;
        kept.clear();
        std::exception_ptr undecoded;
        bool inFunction = false;
        for (const auto& instruction : instructions) {
            if (instruction.empty()) continue;
            const auto op = Opcode(instruction);
            if (op == spv::OpCopyObject) {
                if (instruction.size() != 4u) throw std::runtime_error("invalid prepared copy instruction");
                copies.emplace(instruction[2], instruction[3]);
            }
            if (op == spv::OpFunction) inFunction = true;
            const bool inside = inFunction;
            if (op == spv::OpFunctionEnd) inFunction = false;
            if (op == spv::OpName || op == spv::OpMemberName || undecoded) continue;
            try {
                if (numbering && inside) {
                    if (decodedFunctions || VisitIdOperands(instruction, switchLiteralWords(instruction), extInstImports, [](std::size_t) {})) continue;
                } else if (!numbering) {
                    if (VisitInputs(instruction, [](std::size_t) {})) continue;
                }
                bool hasResult = false;
                bool hasType = false;
                spv::HasResultAndType(op, &hasResult, &hasType);
                const auto resultIndex = hasResult ? (hasType ? 2u : 1u) : 0u;
                const auto keep = [&](std::size_t index) {
                    if (index != resultIndex) kept.push_back(instruction[index]);
                };
                if (numbering && !inside) {
                    if (op == spv::OpDecorate || op == spv::OpMemberDecorate || op == spv::OpDecorateString || op == spv::OpMemberDecorateString) {
                        keep(1u);
                        continue;
                    }
                    if (VisitIdOperands(instruction, switchLiteralWords(instruction), extInstImports, keep)) continue;
                    if (VisitInputs(instruction, [](std::size_t) {})) continue;
                }
                for (std::size_t index = 1; index < instruction.size(); ++index) keep(index);
            } catch (...) {
                undecoded = std::current_exception();
            }
        }
        if (copies.empty()) return false;
        if (undecoded) std::rethrow_exception(undecoded);
        for (const auto id : kept) copies.erase(id);
        if (copies.empty()) return false;
        const auto resolve = [&](std::uint32_t id) {
            std::size_t count = 0;
            while (copies.contains(id)) {
                if (++count > copies.size()) throw std::runtime_error("cyclic prepared copy chain");
                id = copies.at(id);
            }
            return id;
        };
        bool function = false;
        for (auto& instruction : instructions) {
            if (instruction.empty()) continue;
            const auto op = Opcode(instruction);
            if (op == spv::OpFunction) function = true;
            if (op == spv::OpFunctionEnd) function = false;
            if (!function) continue;
            if (op == spv::OpCopyObject && copies.contains(instruction[2])) {
                removed.insert(instruction[2]);
                instruction.clear();
                continue;
            }
            bool referenced = false;
            for (std::size_t index = 1; index < instruction.size() && !referenced; ++index) referenced = copies.contains(instruction[index]);
            if (!referenced) continue;
            if (op == spv::OpBranchConditional || op == spv::OpSwitch) pruneSettled = false;
            if (numbering) {
                bool hasResult = false;
                bool hasType = false;
                spv::HasResultAndType(op, &hasResult, &hasType);
                const std::size_t resultIndex = hasResult ? (hasType ? 2u : 1u) : 0u;
                VisitIdOperands(instruction, switchLiteralWords(instruction), extInstImports, [&](std::size_t index) {
                    if (index == resultIndex) return;
                    const auto resolved = resolve(instruction[index]);
                    if (resolved != instruction[index]) instruction[index] = resolved;
                });
            } else {
                VisitInputs(instruction, [&](std::size_t index) {
                    const auto resolved = resolve(instruction[index]);
                    if (resolved != instruction[index]) instruction[index] = resolved;
                });
            }
        }
        return true;
    }

    void removeDeadComputations() {
        IdTable<std::size_t> definitions;
        definitions.Reset(bound);
        std::vector<std::uint32_t> defined;
        std::vector<std::uint32_t> pending;
        pending.reserve(instructions.size() * 2u);
        bool function = false;
        for (std::size_t index = 0; index < instructions.size(); ++index) {
            const auto& instruction = instructions[index];
            if (instruction.empty()) continue;
            const auto op = Opcode(instruction);
            if (op == spv::OpFunction) function = true;
            if (op == spv::OpFunctionEnd) function = false;
            if (!function) {
                if (op == spv::OpDecorateId || op == spv::OpGroupDecorate || op == spv::OpGroupMemberDecorate) {
                    for (std::size_t operand = 1; operand < instruction.size(); ++operand) pending.push_back(instruction[operand]);
                }
                continue;
            }
            if (PureInstruction(instruction)) {
                const auto result = Result(instruction);
                if (definitions.emplace(result, index)) defined.push_back(result);
                continue;
            }
            if (VisitInputs(instruction, [&](std::size_t operand) { pending.push_back(instruction[operand]); })) continue;
            bool hasResult = false;
            bool hasType = false;
            spv::HasResultAndType(op, &hasResult, &hasType);
            const auto resultIndex = hasResult ? (hasType ? 2u : 1u) : 0u;
            for (std::size_t operand = 1; operand < instruction.size(); ++operand) if (operand != resultIndex) pending.push_back(instruction[operand]);
        }
        auto& live = pruneLive;
        live.Reset(bound);
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            const auto* found = definitions.find(id);
            if (found == nullptr || !live.insert(id)) continue;
            const auto& instruction = instructions[*found];
            if (!VisitInputs(instruction, [&](std::size_t operand) { pending.push_back(instruction[operand]); })) throw std::runtime_error("missing prepared pure instruction operands");
        }
        for (const auto id : defined) {
            if (live.contains(id)) continue;
            removed.insert(id);
            instructions[*definitions.find(id)].clear();
        }
    }

    std::vector<std::uint32_t>& localScratch() {
        if (localBlocks.size() != bound) localBlocks.assign(bound, NoBlock);
        return localBlocks;
    }

    IdTable<IdPair> foldExtracts;
    IdTable<std::uint32_t> foldBitcasts;
    IdTable<IdPair> foldConstPointers;
    IdTable<std::uint32_t> basesScratch;
    HoistScratch hoistScratch;
    IdTable<std::uint32_t> numberLeaders;
    std::vector<std::uint32_t> localBlocks;
    IdSet mergeStructural;
    IdSet mergeContinues;
    IdTable<std::vector<std::size_t>> pruneBlocks;
    IdSet pruneLoopHeaders;
    IdTable<std::vector<std::uint32_t>> pruneEdges;
    IdSet pruneLive;
    IdTable<std::uint32_t> copiesScratch;
    std::vector<std::uint32_t> copiesKept;
    BlockMap<2> foldBlockBitcasts;
    BlockMap<4> foldBlockNanTests;
    std::vector<std::uint32_t> pruneSlotOf;
    struct PruneBlock {
        std::uint32_t label;
        std::size_t first;
        std::size_t last;
        std::uint32_t count;
        std::size_t marks;
        bool loop;
    };
    std::vector<PruneBlock> pruneRanges;
    std::vector<std::size_t> pruneMarks;
    std::vector<std::uint32_t> pruneOrderList;
    std::vector<std::uint32_t> pruneSuccessorList;
    std::vector<std::pair<std::size_t, std::size_t>> pruneSuccessorRange;
    FunctionGraph graphScratch;
    std::vector<std::uint32_t> valuePool;
    std::vector<std::pair<std::size_t, std::size_t>> numberMarks;
    std::vector<std::pair<std::uint32_t, bool>> numberWalk;
    FlatValueTable valueTable;
    std::vector<std::uint32_t> orderEnter;
    std::vector<std::uint32_t> orderLeave;
    std::vector<std::uint32_t> orderBlock;
    std::vector<std::size_t> orderIndex;
    std::vector<std::uint32_t> orderDefined;
    mutable IdTable<std::uint32_t> canonicalMemo;
    std::size_t canonicalMemoBound = 0;
    std::vector<std::uint32_t> header;
    WordArena arena;
    std::vector<Instruction> instructions;
    std::vector<Instruction> constants;
    IdOnlyExtInstImports extInstImports;
    std::uint32_t bound = 0;
    IdTable<ScalarType> types;
    IdTable<std::uint32_t> values;
    IdTable<std::uint32_t> resultTypes;
    IdSet vectorTypes;
    IdSet removed;
    IdSet decoratedResults;
    IdSet invariantVariables;
    IdSet opaqueTypes;
    IdSet undefined;
    bool numbering = true;
    bool srtGate = true;
    bool cleanup = true;
    bool hoisting = true;
    bool parameters = true;
    bool duplicatesMerged = false;
    bool distinctTargets = false;
    bool independentFunctions = true;
    bool orderedReuse = false;
    std::vector<std::uint32_t> orderedFunctions;
    std::vector<std::uint8_t> orderedSeen;
    std::vector<std::pair<std::size_t, std::size_t>> mergeRanges;
    std::vector<std::size_t> reorderedFunctions;
    bool blocksAbsorbed = false;
    mutable std::vector<std::uint8_t> shapePositions;
    std::vector<std::uint8_t> numberedAt;
    bool pruneSettled = false;
    IdSet pruneConditions;
    bool decodedFunctions = true;
    bool basesFresh = false;
    bool blocksStable = false;
    IdSet uniformSources;
    IdTable<std::uint32_t> aliases;
    IdTable<std::uint32_t> compositeIndex;
    std::vector<std::vector<std::uint32_t>> compositeElements;
    IdTable<std::uint32_t> privateTables;
    std::unordered_map<std::uint64_t, std::uint32_t> canonical;
};

}

bool SpirvValueNumbering() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_SPIRV_VALUE_NUMBERING");
        return text == nullptr || std::string_view(text) != "0";
    }();
    return enabled;
}

std::vector<std::uint32_t> SpecializeSpirv(std::span<const std::uint32_t> words) {
    return Specialization(words).Run();
}

std::vector<std::uint32_t> NormalizeSpirvConstants(std::span<const std::uint32_t> words) {
    if (words.size() < 5u || words[0] != spv::MagicNumber) throw std::runtime_error("invalid specialized SPIR-V header");
    const auto bound = words[3];
    constexpr std::uint32_t none = UINT32_MAX;
    struct Line {
        std::size_t at;
        std::uint32_t count;
        spv::Op op;
        bool function;
        std::size_t result;
    };
    std::vector<Line> lines;
    IdOnlyExtInstImports extInstImports;
    std::vector<std::uint32_t> resultTypes(bound, 0u);
    std::vector<std::uint32_t> intWidths(bound, 0u);
    std::vector<bool> decorated(bound, false);
    const auto checkId = [&](std::uint32_t id) {
        if (id >= bound) throw std::runtime_error("a specialized SPIR-V id reaches its bound");
        return id;
    };
    bool function = false;
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
        if (count == 0u || count > words.size() - cursor) throw std::runtime_error("truncated specialized SPIR-V instruction");
        if (op == spv::OpFunction) function = true;
        bool hasResult = false;
        bool hasType = false;
        spv::HasResultAndType(op, &hasResult, &hasType);
        const std::size_t result = hasResult ? (hasType ? 2u : 1u) : 0u;
        if (result != 0u && result >= count) throw std::runtime_error("truncated specialized SPIR-V instruction");
        if ((op == spv::OpName || op == spv::OpMemberName || op == spv::OpDecorate || op == spv::OpDecorateId || op == spv::OpDecorateString) && count < 2u) throw std::runtime_error("truncated specialized SPIR-V instruction");
        lines.push_back({cursor, count, op, function, result});
        if (result != 0u) checkId(words[cursor + result]);
        if (op == spv::OpExtInstImport) extInstImports.Add(words.subspan(cursor, count));
        if (hasResult && hasType) resultTypes[words[cursor + 2u]] = words[cursor + 1u];
        if (op == spv::OpTypeInt && count >= 3u) intWidths[checkId(words[cursor + 1u])] = words[cursor + 2u];
        if (op == spv::OpDecorate || op == spv::OpDecorateId || op == spv::OpDecorateString) decorated[checkId(words[cursor + 1u])] = true;
        if (op == spv::OpGroupDecorate) for (std::uint32_t index = 2u; index < count; ++index) decorated[checkId(words[cursor + index])] = true;
        if (op == spv::OpFunctionEnd) function = false;
        cursor += count;
    }
    const auto visit = [&](const Line& line, const auto& use) {
        const std::span<const std::uint32_t> instruction(words.data() + line.at, line.count);
        std::uint32_t switchLiteralWords = 1u;
        if (line.op == spv::OpSwitch) {
            if (line.count < 3u) return false;
            const auto width = intWidths[checkId(resultTypes[checkId(instruction[1])])];
            if (width == 64u) switchLiteralWords = 2u;
            else if (width != 8u && width != 16u && width != 32u) return false;
        }
        return VisitIdOperands(instruction, switchLiteralWords, extInstImports, [&](std::size_t index) {
            if (index != line.result) use(line.at + index);
        });
    };
    const auto removable = [](spv::Op op) {
        return op == spv::OpConstant || op == spv::OpConstantTrue || op == spv::OpConstantFalse || op == spv::OpConstantNull || op == spv::OpConstantComposite;
    };
    std::vector<std::uint32_t> uses(bound, 0u);
    std::vector<std::uint32_t> definitions(bound, none);
    for (std::size_t index = 0; index < lines.size(); ++index) {
        const auto& line = lines[index];
        if (!visit(line, [&](std::size_t at) { ++uses[checkId(words[at])]; })) return {words.begin(), words.end()};
        if (!line.function && removable(line.op)) definitions[words[line.at + line.result]] = static_cast<std::uint32_t>(index);
    }
    std::vector<bool> dropped(lines.size(), false);
    std::vector<std::uint32_t> dead;
    const auto unused = [&](std::uint32_t id) {
        return uses[id] == 0u && definitions[id] != none && !decorated[id] && !dropped[definitions[id]];
    };
    for (std::uint32_t id = 0; id < bound; ++id) {
        if (unused(id)) dead.push_back(id);
    }
    while (!dead.empty()) {
        const auto id = dead.back();
        dead.pop_back();
        if (!unused(id)) continue;
        dropped[definitions[id]] = true;
        visit(lines[definitions[id]], [&](std::size_t at) {
            const auto operand = words[at];
            if (--uses[operand] == 0u && unused(operand)) dead.push_back(operand);
        });
    }
    std::vector<bool> pinned(bound, false);
    std::vector<bool> usedInFunctions(bound, false);
    for (std::size_t index = 0; index < lines.size(); ++index) {
        const auto& line = lines[index];
        if (dropped[index]) continue;
        visit(line, [&](std::size_t at) {
            if (line.function) usedInFunctions[words[at]] = true;
            else pinned[words[at]] = true;
        });
    }
    const auto scalar = [](spv::Op op) {
        return op == spv::OpConstant || op == spv::OpConstantTrue || op == spv::OpConstantFalse;
    };
    const auto keyOf = [&](const Line& line) {
        std::vector<std::uint32_t> key{words[line.at + 1u], static_cast<std::uint32_t>(line.op)};
        key.insert(key.end(), words.begin() + static_cast<std::ptrdiff_t>(line.at + 3u), words.begin() + static_cast<std::ptrdiff_t>(line.at + line.count));
        return key;
    };
    std::map<std::vector<std::uint32_t>, std::uint32_t> canonical;
    for (std::size_t index = 0; index < lines.size(); ++index) {
        const auto& line = lines[index];
        if (dropped[index] || line.function || !scalar(line.op)) continue;
        const auto id = words[line.at + line.result];
        if (decorated[id] || !pinned[id]) continue;
        const auto [found, created] = canonical.emplace(keyOf(line), id);
        if (!created) found->second = std::min(found->second, id);
    }
    std::vector<bool> moved(lines.size(), false);
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> remapped;
    std::map<std::vector<std::uint32_t>, std::uint32_t> allocated;
    for (std::size_t index = 0; index < lines.size(); ++index) {
        const auto& line = lines[index];
        if (dropped[index] || line.function || !scalar(line.op)) continue;
        const auto id = words[line.at + line.result];
        if (decorated[id] || !usedInFunctions[id]) continue;
        auto key = keyOf(line);
        if (!canonical.contains(key)) allocated.emplace(key, 0u);
        remapped.emplace_back(id, std::move(key));
        moved[index] = !pinned[id];
    }
    std::vector<bool> occupied(bound, false);
    for (std::size_t index = 0; index < lines.size(); ++index) {
        const auto& line = lines[index];
        if (dropped[index]) continue;
        if (!moved[index] && line.result != 0u) occupied[words[line.at + line.result]] = true;
    }
    std::uint32_t free = 1u;
    for (auto& [key, id] : allocated) {
        while (free < bound && occupied[free]) ++free;
        if (free >= bound) throw std::runtime_error("normalized specialized SPIR-V has no free id for a constant");
        id = free++;
        canonical.emplace(key, id);
    }
    std::vector<std::uint32_t> remap(bound, 0u);
    for (const auto& [id, key] : remapped) {
        if (const auto target = canonical.at(key); target != id) remap[id] = target;
    }
    std::vector<bool> gone(bound, false);
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (dropped[index] || moved[index]) gone[words[lines[index].at + lines[index].result]] = true;
    }
    std::vector<std::uint32_t> normalized(words.begin(), words.begin() + 5);
    normalized.reserve(words.size());
    std::uint32_t highest = 0u;
    bool inserted = false;
    for (std::size_t index = 0; index < lines.size(); ++index) {
        const auto& line = lines[index];
        if (dropped[index] || moved[index]) continue;
        if ((line.op == spv::OpName || line.op == spv::OpMemberName) && gone[checkId(words[line.at + 1u])]) continue;
        if (!inserted && line.op == spv::OpFunction) {
            for (const auto& [key, id] : allocated) {
                normalized.push_back((static_cast<std::uint32_t>(key.size() + 1u) << 16u) | key[1]);
                normalized.push_back(key[0]);
                normalized.push_back(id);
                normalized.insert(normalized.end(), key.begin() + 2, key.end());
                highest = std::max(highest, id);
            }
            inserted = true;
        }
        if (line.result != 0u) highest = std::max(highest, words[line.at + line.result]);
        const auto start = normalized.size();
        normalized.insert(normalized.end(), words.begin() + static_cast<std::ptrdiff_t>(line.at), words.begin() + static_cast<std::ptrdiff_t>(line.at + line.count));
        if (line.function) visit(line, [&](std::size_t at) {
            if (remap[words[at]] != 0u) normalized[start + (at - line.at)] = remap[words[at]];
        });
    }
    if (!inserted && !allocated.empty()) throw std::runtime_error("specialized SPIR-V uses constants outside a function");
    normalized[3] = highest + 1u;
    return normalized;
}

}
