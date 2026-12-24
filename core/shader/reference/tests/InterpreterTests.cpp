#include "../src/ElementFormat.hpp"
#include "ShaderReference/ComputeInterpreter.hpp"
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using ShaderReference::ComputeDispatch;
using ShaderReference::ExecutionReport;
using ShaderReference::FloatState;
using ShaderReference::GuestPageBytes;
using ShaderReference::StopReason;
using ShaderReference::UnmeasuredRule;
using Row = std::array<std::uint32_t, 4>;
using Result = std::array<std::uint32_t, 2>;

constexpr std::uint64_t CodeAddress = 0x100000000ull;
constexpr std::uint64_t InputAddress = 0x200000000ull;
constexpr std::uint64_t OutputAddress = 0x300000000ull;
constexpr std::uint64_t BufferAddress = 0x400000000ull;
constexpr std::uint8_t Flushed = 0x00;
constexpr std::uint8_t TitleMode = 0xc0;
constexpr std::uint8_t Kept = 0xf0;

constexpr std::array<std::uint32_t, 14> ThreadIds{
    0xd5430003, 0x04050702, 0xd5430003, 0x04010b03, 0x93039e02, 0x4a060603, 0x34060684, 0x7e080202, 0x7e0a0300, 0x7e0c0301, 0x7e0e0302, 0xdc788000,
    0x00000403, 0xbf810000,
};
constexpr std::array<std::uint32_t, 13> Exchange{
    0x34020082, 0x4a0400ff, 0x00000064, 0xd8340000, 0x00000201, 0xbf8a0000, 0x3a0602ff, 0x00000080, 0xd8d80000, 0x04000003, 0xdc708000, 0x00000401,
    0xbf810000,
};
constexpr std::array<std::uint32_t, 9> EarlyEnd{0x34020082, 0x7d8800a0, 0xbf870001, 0xbf810000, 0xbf8a0000, 0x7e040287, 0xdc708000, 0x00000201, 0xbf810000};
constexpr std::array<std::uint32_t, 2> Loop{0xbf800000, 0xbf82fffe};
constexpr std::array<std::uint32_t, 2> Export{0xbf800000, 0xf800180f};
constexpr std::array<std::uint32_t, 2> Reserved{0xbf800000, 0xffffffff};
constexpr std::array<std::uint32_t, 12> NullStore{0x7e040280, 0x7e060280, 0x7e080285, 0xdc708000, 0x007d0402, 0xdc308010, 0x057d0002, 0x4a0a0a89, 0x34020082, 0xdc708000, 0x00000501, 0xbf810000};

constexpr std::array<std::uint32_t, 6> Prologue{0x34020084, 0xdc388000, 0x04000001, 0x34020083, 0x7e100280, 0x7e120280};
constexpr std::array<std::uint32_t, 3> Epilogue{0xdc748000, 0x00020801, 0xbf810000};
constexpr std::array<std::uint32_t, 1> AddSingle{0x06100b04};
constexpr std::array<std::uint32_t, 1> MultiplySingle{0x10100b04};
constexpr std::array<std::uint32_t, 2> FusedSingle{0xd54b0008, 0x041a0b04};
constexpr std::array<std::uint32_t, 2> UnfusedSingle{0xd5410008, 0x041a0b04};
constexpr std::array<std::uint32_t, 2> AddDouble{0xd5640008, 0x00020d04};
constexpr std::array<std::uint32_t, 2> MultiplyDouble{0xd5650008, 0x00020d04};
constexpr std::array<std::uint32_t, 1> MultiplyHalf{0x6a100b04};
constexpr std::array<std::uint32_t, 2> ScaleDouble{0xd5680008, 0x00020d04};
constexpr std::array<std::uint32_t, 2> RoundToInteger{0x7e101904, 0x7e121b04};
constexpr std::array<std::uint32_t, 2> ExponentLogarithm{0x7e104b04, 0x7e124f04};
constexpr std::array<std::uint32_t, 2> SineCosine{0x7e106b04, 0x7e126d04};
constexpr std::array<std::uint32_t, 2> Roots{0x7e105d04, 0x7e126704};
constexpr std::array<std::uint32_t, 4> ReversedMove{0x4e100ae9, 0x05397704, 0x4c120ae9, 0x05397704};
constexpr std::array<std::uint32_t, 3> CarryChain{0xd70f6a08, 0x00020d04, 0x50120f05};
constexpr std::array<std::uint32_t, 2> WideMultiply{0xd5760808, 0x041a0b04};
constexpr std::array<std::uint32_t, 5> PairedWrite{0x34040082, 0xd8380303, 0x00050402, 0xd8d8000c, 0x08000002};
constexpr std::array<std::uint32_t, 6> MisalignedShare{0x34040082, 0xd8340000, 0x00000402, 0x4a040482, 0xd8d80000, 0x08000002};
constexpr std::array<std::uint32_t, 2> BufferLoad{0xe0301000, 0x80010804};
constexpr std::array<std::uint32_t, 2> BufferIndexed{0xe0303000, 0x80010804};
constexpr std::array<std::uint32_t, 4> TypedStoreLoad{0xea6f2000, 0x80010400, 0xea692000, 0x80010800};

struct ModeRow {
    std::uint8_t modeBits;
    bool ieee;
    Row input;
    Result output;
};

void require(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error(what);
}

std::string hexadecimal(std::uint64_t value) {
    std::array<char, 20> text{};
    std::snprintf(text.data(), text.size(), "%llx", static_cast<unsigned long long>(value));
    return text.data();
}

class PagedMemory : public ShaderReference::GuestMemory {
public:
    void Map(std::uint64_t address, std::size_t bytes) {
        for (std::uint64_t page = address / GuestPageBytes; page * GuestPageBytes < address + bytes; ++page) pages[page * GuestPageBytes].resize(GuestPageBytes);
    }

    void Write(std::uint64_t address, std::span<const std::uint32_t> words) {
        Map(address, words.size_bytes());
        for (std::size_t index = 0; index < words.size(); ++index) std::memcpy(at(address + index * 4u), &words[index], 4);
    }

    [[nodiscard]] std::uint32_t Word(std::uint64_t address) {
        std::uint32_t value = 0;
        std::memcpy(&value, at(address), 4);
        return value;
    }

    const std::byte* ReadablePage(std::uint64_t address) override { return WritablePage(address); }
    std::byte* WritablePage(std::uint64_t address) override {
        const auto page = pages.find(address);
        return page == pages.end() ? nullptr : page->second.data();
    }

private:
    std::byte* at(std::uint64_t address) { return pages.at(address / GuestPageBytes * GuestPageBytes).data() + address % GuestPageBytes; }

    std::map<std::uint64_t, std::vector<std::byte>> pages;
};

std::vector<std::uint32_t> pointer(std::uint64_t address) { return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u)}; }

ExecutionReport launch(ComputeDispatch dispatch, std::span<const std::uint32_t> code, PagedMemory& memory, std::uint64_t limit = 1u << 20u) {
    memory.Write(CodeAddress, code);
    dispatch.programAddress = CodeAddress;
    if (dispatch.userData.empty()) dispatch.userData = pointer(OutputAddress);
    return ShaderReference::RunCompute(dispatch, memory, {limit});
}

void requireCompleted(const ExecutionReport& report, const std::string& name) {
    require(report.stop == StopReason::Completed, name + ": stopped, " + report.stopDetail);
    require(report.faultCount == 0, name + ": faulted at 0x" + (report.faults.empty() ? "?" : hexadecimal(report.faults.front().address)));
}

struct Computed {
    ExecutionReport report;
    std::vector<Result> results;
};

Computed compute(const std::string& name, std::span<const std::uint32_t> body, std::span<const Row> rows, const FloatState& state, PagedMemory& memory, std::span<const std::uint32_t> descriptor = {}) {
    std::vector<std::uint32_t> code(Prologue.begin(), Prologue.end());
    code.insert(code.end(), body.begin(), body.end());
    code.insert(code.end(), Epilogue.begin(), Epilogue.end());
    for (std::size_t index = 0; index < rows.size(); ++index) memory.Write(InputAddress + index * sizeof(Row), rows[index]);
    memory.Map(OutputAddress, rows.size() * sizeof(Result));
    ComputeDispatch dispatch;
    dispatch.floatState = state;
    dispatch.groupThreads = {static_cast<std::uint32_t>(rows.size()), 1, 1};
    dispatch.localShareBytes = 4096;
    dispatch.userData = pointer(InputAddress);
    const auto output = pointer(OutputAddress);
    dispatch.userData.insert(dispatch.userData.end(), output.begin(), output.end());
    dispatch.userData.insert(dispatch.userData.end(), descriptor.begin(), descriptor.end());
    Computed computed{launch(dispatch, code, memory), {}};
    requireCompleted(computed.report, name);
    for (std::size_t index = 0; index < rows.size(); ++index) computed.results.push_back({memory.Word(OutputAddress + index * 8u), memory.Word(OutputAddress + index * 8u + 4u)});
    return computed;
}

void checkRows(const std::string& name, std::span<const std::uint32_t> body, std::span<const ModeRow> rows) {
    for (const auto& row : rows) {
        PagedMemory memory;
        const auto computed = compute(name, body, std::span(&row.input, 1), {row.modeBits, true, row.ieee, false}, memory);
        const auto& result = computed.results.front();
        const auto shown = [](const Result& value) { return hexadecimal(value[0]) + " " + hexadecimal(value[1]); };
        require(result == row.output, name + " of " + hexadecimal(row.input[0]) + " " + hexadecimal(row.input[1]) + " " + hexadecimal(row.input[2]) + " gives " + shown(result) + ", not " + shown(row.output));
    }
}

void checkThreadIds() {
    PagedMemory memory;
    memory.Map(OutputAddress, 60u * 16u);
    ComputeDispatch dispatch;
    dispatch.groupThreads = {5, 3, 2};
    dispatch.partialThreads = {3, 0, 0};
    dispatch.groupCount = {2, 1, 1};
    dispatch.groupIdEnable = {true, false, false};
    dispatch.threadIdComponents = 3;
    requireCompleted(launch(dispatch, ThreadIds, memory), "thread ids");
    for (std::uint32_t slot = 0; slot < 60u; ++slot) {
        const std::array<std::uint32_t, 4> expected{slot / 30u, slot % 5u, slot / 5u % 3u, slot % 30u / 15u};
        const bool launched = expected[0] == 0 || expected[1] < 3u;
        for (std::uint32_t word = 0; word < 4u; ++word) require(memory.Word(OutputAddress + slot * 16u + word * 4u) == (launched ? expected[word] : 0u), "thread ids: slot " + std::to_string(slot) + " word " + std::to_string(word));
    }
}

void checkBarriers() {
    PagedMemory memory;
    memory.Map(OutputAddress, 64u * 4u);
    ComputeDispatch dispatch;
    dispatch.groupThreads = {64, 1, 1};
    dispatch.localShareBytes = 256;
    requireCompleted(launch(dispatch, Exchange, memory), "exchange");
    for (std::uint32_t thread = 0; thread < 64u; ++thread) require(memory.Word(OutputAddress + thread * 4u) == 100u + (thread ^ 32u), "exchange: thread " + std::to_string(thread) + " did not see the other wave's value");
    PagedMemory other;
    other.Map(OutputAddress, 64u * 4u);
    requireCompleted(launch(dispatch, EarlyEnd, other), "early end");
    for (std::uint32_t thread = 0; thread < 64u; ++thread) require(other.Word(OutputAddress + thread * 4u) == (thread < 32u ? 7u : 0u), "early end: thread " + std::to_string(thread));
}

void checkStops() {
    const auto stops = [](const std::string& name, std::span<const std::uint32_t> code, StopReason reason, std::uint64_t offset) {
        PagedMemory memory;
        const auto report = launch({}, code, memory, 2000);
        require(report.stop == reason && report.stopAddress == CodeAddress + offset, name + ": stop " + std::to_string(static_cast<int>(report.stop)) + " at 0x" + hexadecimal(report.stopAddress) + ", " + report.stopDetail);
    };
    stops("reserved encoding", Reserved, StopReason::UndecodableInstruction, 4);
    stops("export", Export, StopReason::UnsupportedInstruction, 4);
    std::vector<std::uint32_t> cut(GuestPageBytes / 4u, Export[0]);
    cut.back() = Export[1];
    stops("instruction cut by an unmapped page", cut, StopReason::UnreadableProgram, GuestPageBytes - 4u);
    PagedMemory memory;
    const auto endless = launch({}, Loop, memory, 1000);
    require(endless.stop == StopReason::InstructionLimit, "an endless program did not reach the instruction limit");
    ComputeDispatch dispatch;
    dispatch.programAddress = InputAddress;
    require(ShaderReference::RunCompute(dispatch, memory).stop == StopReason::UnreadableProgram, "an unmapped program ran");
}

void checkFaults() {
    PagedMemory memory;
    memory.Map(OutputAddress, 32u * 4u);
    ComputeDispatch dispatch;
    dispatch.groupThreads = {32, 1, 1};
    const auto report = launch(dispatch, NullStore, memory);
    require(report.stop == StopReason::Completed, "null store: stopped, " + report.stopDetail);
    require(report.faultCount == 64u && report.faults.size() == 64u, "null store: " + std::to_string(report.faultCount) + " faults");
    require(report.faults.front().write && report.faults.front().address == 0 && report.faults.front().instructionAddress == CodeAddress + 12u, "null store: the first fault is not the store");
    require(!report.faults.back().write && report.faults.back().address == 16u && report.faults.back().instructionAddress == CodeAddress + 20u, "null store: the last fault is not the load");
    for (std::uint32_t thread = 0; thread < 32u; ++thread) require(memory.Word(OutputAddress + thread * 4u) == 9u, "null store: a faulted load is not 0");
}

template <typename Real> Real hostResult(Real first, Real second, bool product, int direction) {
    volatile Real left = first;
    volatile Real right = second;
    const int before = std::fegetround();
    std::fesetround(direction);
    volatile Real result = product ? left * right : left + right;
    std::fesetround(before);
    return result;
}

template <typename Real> void checkHostArithmetic(const std::string& name, std::span<const std::uint32_t> body, bool product) {
    using Bits = std::conditional_t<sizeof(Real) == 8, std::uint64_t, std::uint32_t>;
    constexpr std::array directions{FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    constexpr bool wide = sizeof(Real) == 8;
    constexpr std::uint32_t fraction = wide ? 52u : 23u;
    std::mt19937_64 random(wide ? 2u : 1u);
    std::vector<Row> rows(1024);
    std::vector<std::array<Bits, 2>> operands;
    for (auto& row : rows) {
        std::array<Bits, 2> pair{static_cast<Bits>(random()), static_cast<Bits>(random())};
        if (random() % 4u != 0) {
            const auto exponent = [](Bits bits) { return (bits >> fraction) & (wide ? 0x7ffu : 0xffu); };
            const auto middle = static_cast<Bits>(wide ? 1023u : 127u);
            const auto target = product ? middle * 2u - std::min<Bits>(exponent(pair[0]), middle * 2u) + random() % 8u : exponent(pair[0]) + random() % 8u;
            pair[1] = static_cast<Bits>((pair[1] & ~(static_cast<Bits>(wide ? 0x7ffu : 0xffu) << fraction)) | ((target & (wide ? 0x7ffu : 0xffu)) << fraction));
        }
        operands.push_back(pair);
        if constexpr (wide) row = {static_cast<std::uint32_t>(pair[0]), static_cast<std::uint32_t>(pair[0] >> 32u), static_cast<std::uint32_t>(pair[1]), static_cast<std::uint32_t>(pair[1] >> 32u)};
        else row = {pair[0], pair[1], 0, 0};
    }
    for (std::uint32_t rounding = 0; rounding < directions.size(); ++rounding) {
        PagedMemory memory;
        const auto modeBits = static_cast<std::uint8_t>(Kept | rounding | (rounding << 2u));
        const auto computed = compute(name, body, rows, {modeBits, true, false, false}, memory);
        for (std::size_t index = 0; index < rows.size(); ++index) {
            const auto expected = hostResult(std::bit_cast<Real>(operands[index][0]), std::bit_cast<Real>(operands[index][1]), product, directions[rounding]);
            if (std::isnan(expected)) continue;
            const auto& words = computed.results[index];
            const auto result = static_cast<Bits>(words[0] | (static_cast<std::uint64_t>(words[1]) << 32u));
            require(result == std::bit_cast<Bits>(expected), name + " in round mode " + std::to_string(rounding) + " of " + hexadecimal(operands[index][0]) + " and " + hexadecimal(operands[index][1]) + " gives " + hexadecimal(result) + ", the host " + hexadecimal(std::bit_cast<Bits>(expected)));
        }
    }
}

void checkArithmeticRules() {
    constexpr std::array sums{
        ModeRow{TitleMode, false, {0x7f800001, 0x3f800000}, {0x7f800001, 0}},
        ModeRow{TitleMode, true, {0x7f800001, 0x3f800000}, {0x7fc00001, 0}},
        ModeRow{TitleMode, false, {0x3f800000, 0x7fa12345}, {0x7fa12345, 0}},
        ModeRow{TitleMode, false, {0x7f800000, 0xff800000}, {0xffc00000, 0}},
        ModeRow{TitleMode, false, {0x007fffff, 0x007fffff}, {0x00000000, 0}},
        ModeRow{Kept, false, {0x007fffff, 0x007fffff}, {0x00fffffe, 0}},
    };
    checkRows("v_add_f32", AddSingle, sums);
    constexpr std::array products{
        ModeRow{TitleMode, false, {0x3f7fffff, 0x00800000}, {0x00000000, 0}},
        ModeRow{TitleMode, false, {0x3fffffff, 0x3f000001}, {0x3f800000, 0}},
        ModeRow{TitleMode, false, {0x7f800000, 0x80000000}, {0xffc00000, 0}},
    };
    checkRows("v_mul_f32", MultiplySingle, products);
    constexpr std::array fused{
        ModeRow{TitleMode, false, {0x3f800001, 0x3f7ffffe, 0xbf800000}, {0xa8800000, 0}},
        ModeRow{TitleMode, false, {0xc0a80ac8, 0x40a80ac8, 0xbe646346}, {0xc1de6514, 0}},
        ModeRow{TitleMode, false, {0x7f800000, 0x00000000, 0x7fc12345}, {0xffc00000, 0}},
    };
    checkRows("v_fma_f32", FusedSingle, fused);
    constexpr std::array separate{
        ModeRow{TitleMode, false, {0x3f800001, 0x3f7ffffe, 0xbf800000}, {0x00000000, 0}},
        ModeRow{Kept, false, {0xc0a80ac8, 0x40a80ac8, 0xbe646346}, {0xc1de6515, 0}},
        ModeRow{Kept, false, {0x007fffff, 0x3f800000, 0x00000001}, {0x00000000, 0}},
    };
    checkRows("v_mad_f32", UnfusedSingle, separate);
    constexpr std::array halves{
        ModeRow{Flushed, false, {0x3bff, 0x0400}, {0x0000, 0}},
        ModeRow{Flushed, false, {0x3c01, 0x0400}, {0x0401, 0}},
        ModeRow{TitleMode, false, {0x3c01, 0x03ff}, {0x0400, 0}},
        ModeRow{TitleMode, false, {0x7bff, 0x4000}, {0x7c00, 0}},
    };
    checkRows("v_mul_f16", MultiplyHalf, halves);
    constexpr std::array scaled{
        ModeRow{Flushed, false, {0xffffffff, 0x3fffffff, 0xfffffc01}, {0, 0}},
        ModeRow{TitleMode, false, {0xffffffff, 0x3fffffff, 0xfffffc01}, {0, 0x00100000}},
        ModeRow{TitleMode, false, {0x00000000, 0x3ff00000, 0x00000400}, {0, 0x7ff00000}},
    };
    checkRows("v_ldexp_f64", ScaleDouble, scaled);
    constexpr std::array rounded{
        ModeRow{TitleMode, false, {0x7fc00000}, {0x7fffffff, 0x7fffffff}},
        ModeRow{TitleMode, false, {0xffc00000}, {0x80000000, 0x80000000}},
        ModeRow{TitleMode, false, {0xc0200000}, {0xfffffffe, 0xfffffffd}},
    };
    checkRows("v_cvt_rpi_i32_f32 and v_cvt_flr_i32_f32", RoundToInteger, rounded);
}

void checkApproximations() {
    constexpr std::array exponents{
        ModeRow{TitleMode, false, {0x3f7e0000}, {0x3ffe9e11, 0xbc3963dd}},
        ModeRow{TitleMode, false, {0x3f83ffff}, {0x4002cd86, 0x3d35d66f}},
        ModeRow{TitleMode, false, {0x42ffffff}, {0x7f7fffa7, 0x40dfffff}},
        ModeRow{TitleMode, false, {0xc2fc0001}, {0x00000000, 0xffc00000}},
        ModeRow{Kept, false, {0x337fffff}, {0x3f800000, 0xc1c00001}},
    };
    checkRows("v_exp_f32 and v_log_f32", ExponentLogarithm, exponents);
    constexpr std::array waves{
        ModeRow{TitleMode, false, {0x3f7e0000}, {0xbd48fb37, 0x3f7fb10e}},
        ModeRow{TitleMode, false, {0x3f83ffff}, {0x3e47c594, 0x3f7b14c1}},
        ModeRow{TitleMode, false, {0x00400000}, {0x00000000, 0x3f800000}},
        ModeRow{Kept, false, {0x00400000}, {0x01490fd5, 0x3f800000}},
        ModeRow{TitleMode, false, {0x7f800000}, {0xffc00000, 0xffc00000}},
    };
    checkRows("v_sin_f32 and v_cos_f32", SineCosine, waves);
    constexpr std::array roots{
        ModeRow{TitleMode, false, {0x3f844000}, {0x3f7bda5e, 0x3f821b8f}},
        ModeRow{TitleMode, false, {0x321d8000}, {0x46233044, 0x38c8cc64}},
        ModeRow{TitleMode, false, {0x7f7fffff}, {0x1f800000, 0x5f7fffff}},
        ModeRow{TitleMode, false, {0xbf800000}, {0xffc00000, 0xffc00000}},
    };
    checkRows("v_rsq_f32 and v_sqrt_f32", Roots, roots);
}

void checkIntegers() {
    PagedMemory memory;
    std::vector<Row> rows;
    std::mt19937 random(3);
    const auto word = [&] { return static_cast<std::uint32_t>(random()); };
    for (std::uint32_t index = 0; index < 64u; ++index) rows.push_back({word(), word(), word(), word()});
    const auto sums = compute("carry chain", CarryChain, rows, {}, memory).results;
    const auto products = compute("wide multiply", WideMultiply, rows, {}, memory).results;
    const auto moved = compute("lane move", ReversedMove, rows, {}, memory).results;
    for (std::uint32_t index = 0; index < rows.size(); ++index) {
        const auto& row = rows[index];
        const auto wide = [](std::uint32_t low, std::uint32_t high) { return low | (static_cast<std::uint64_t>(high) << 32u); };
        const auto& other = rows[index ^ 7u];
        require(wide(sums[index][0], sums[index][1]) == wide(row[0], row[1]) + wide(row[2], row[3]), "carry chain: lane " + std::to_string(index));
        require(wide(products[index][0], products[index][1]) == static_cast<std::uint64_t>(row[0]) * row[1] + wide(row[2], row[3]), "wide multiply: lane " + std::to_string(index));
        require(moved[index][0] == other[1] - row[0], "a reversed subtraction does not move its second operand");
        require(moved[index][1] == other[0] - row[1], "a subtraction does not move its first operand");
    }
}

void checkLocalMemory() {
    PagedMemory memory;
    std::vector<Row> rows;
    for (std::uint32_t index = 0; index < 32u; ++index) rows.push_back({index + 1u, index + 1000u});
    const auto paired = compute("paired write", PairedWrite, rows, {}, memory);
    for (std::uint32_t index = 0; index < rows.size(); ++index) require(paired.results[index][0] == rows[index][1], "two writes to one address keep the first");
    const auto misaligned = compute("misaligned read", MisalignedShare, rows, {}, memory);
    for (std::uint32_t index = 0; index < rows.size(); ++index) require(misaligned.results[index][0] == rows[index][0], "a misaligned read does not return its dword");
    const auto uses = [](const Computed& run) { return run.report.unmeasured[static_cast<std::size_t>(UnmeasuredRule::MisalignedLocalAccess)]; };
    require(uses(paired).count == 0, "an aligned access counts as unmeasured");
    require(uses(misaligned).count == 32u && uses(misaligned).firstInstructionAddress == CodeAddress + (Prologue.size() + 4u) * 4u, "the misaligned reads are not counted");
}

void checkBuffers() {
    constexpr std::uint32_t rangeRuleBit = 28;
    constexpr std::uint32_t uint32Selects = 0x00014facu;
    const auto descriptor = [&](std::uint32_t byte, std::uint32_t stride, std::uint32_t records, std::uint32_t rangeRule) {
        return std::array<std::uint32_t, 4>{static_cast<std::uint32_t>(BufferAddress) + byte, static_cast<std::uint32_t>(BufferAddress >> 32u) | (stride << 16u), records, uint32Selects | (rangeRule << rangeRuleBit)};
    };
    PagedMemory memory;
    constexpr std::array<std::uint32_t, 8> words{0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    memory.Write(BufferAddress, words);
    constexpr std::array<Row, 6> offsets{{{0}, {1}, {4}, {16}, {17}, {20}}};
    const auto raw = compute("raw load", BufferLoad, offsets, {}, memory, descriptor(1, 0, 20, 3)).results;
    constexpr std::array<std::uint32_t, 6> expectedRaw{0x11, 0x11, 0x22, 0x55, 0, 0};
    for (std::size_t index = 0; index < offsets.size(); ++index) require(raw[index][0] == expectedRaw[index], "raw load at offset " + std::to_string(offsets[index][0]) + " gives " + hexadecimal(raw[index][0]));
    constexpr std::array<Row, 5> records{{{0, 4}, {1, 0}, {1, 8}, {2, 0}, {3, 0}}};
    constexpr std::array<std::array<std::uint32_t, 5>, 2> expectedIndexed{{{0x22, 0x33, 0, 0x55, 0}, {0x22, 0x33, 0x55, 0x55, 0}}};
    for (std::uint32_t rule = 0; rule < 2u; ++rule) {
        const auto loaded = compute("indexed load", BufferIndexed, records, {}, memory, descriptor(0, 8, 3, rule)).results;
        for (std::size_t index = 0; index < records.size(); ++index) require(loaded[index][0] == expectedIndexed[rule][index], "indexed load " + std::to_string(index) + " under range rule " + std::to_string(rule) + " gives " + hexadecimal(loaded[index][0]));
    }
    std::vector<Row> values;
    for (std::uint32_t index = 0; index < 32u; ++index) values.push_back({index, ~index, index * 3u, 7u});
    PagedMemory typed;
    typed.Map(BufferAddress, values.size() * sizeof(Row));
    const auto stored = compute("typed store and load", TypedStoreLoad, values, {}, typed, descriptor(0, 16, 32, 0)).results;
    for (std::uint32_t index = 0; index < values.size(); ++index) {
        require(stored[index][0] == values[index][0] && stored[index][1] == values[index][1], "typed load of element " + std::to_string(index));
        for (std::uint32_t word = 0; word < 4u; ++word) require(typed.Word(BufferAddress + index * 16u + word * 4u) == values[index][word], "typed store of element " + std::to_string(index));
    }
}

void checkElementFormats() {
    using ShaderReference::NumberKind;
    std::uint32_t formats = 0;
    for (std::uint32_t code = 0; code < 128u; ++code) {
        const auto format = ShaderReference::BufferElementFormat(code);
        if (!format) continue;
        ++formats;
        if (format->kind == NumberKind::UnsignedScaled || format->kind == NumberKind::SignedScaled) continue;
        for (std::uint32_t component = 0; component < format->components; ++component) {
            const std::uint32_t width = format->widths[component];
            if (width == 32u) continue;
            const auto exponent = 0x1fu << (width == 16u ? 10u : width - 5u);
            for (std::uint32_t field = 0; field < 1u << width; ++field) {
                if (format->kind == NumberKind::Float && (field & exponent) == exponent) continue;
                const bool lowest = format->kind == NumberKind::SignedNormal && field == 1u << (width - 1u);
                const auto value = ShaderReference::DecodeField(*format, component, field, false);
                const auto encoded = ShaderReference::EncodeField(*format, component, value, false);
                require(encoded == (lowest ? field + 1u : field), "format " + std::to_string(code) + " component " + std::to_string(component) + " stores " + hexadecimal(encoded) + " for the value of " + hexadecimal(field));
            }
        }
    }
    require(formats == 77u, std::to_string(formats) + " buffer formats");
}

}

int main() {
    try {
        checkThreadIds();
        checkBarriers();
        checkStops();
        checkFaults();
        checkHostArithmetic<float>("v_add_f32", AddSingle, false);
        checkHostArithmetic<float>("v_mul_f32", MultiplySingle, true);
        checkHostArithmetic<double>("v_add_f64", AddDouble, false);
        checkHostArithmetic<double>("v_mul_f64", MultiplyDouble, true);
        checkArithmeticRules();
        checkApproximations();
        checkIntegers();
        checkLocalMemory();
        checkBuffers();
        checkElementFormats();
        std::puts("shader reference interpreter tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
