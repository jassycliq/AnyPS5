#ifndef CORE_SHADER_REFERENCE_TESTS_PROGRAMFIXTURE_HPP
#define CORE_SHADER_REFERENCE_TESTS_PROGRAMFIXTURE_HPP

#include "ShaderReference/ComputeInterpreter.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ProgramFixture {

using ShaderReference::ComputeDispatch;
using ShaderReference::ExecutionReport;
using ShaderReference::FloatState;
using ShaderReference::GuestPageBytes;
using ShaderReference::StopReason;
using ShaderReference::UnmeasuredRule;
using Row = std::array<std::uint32_t, 4>;
using Result = std::array<std::uint32_t, 2>;

inline constexpr std::uint64_t CodeAddress = 0x100000000ull;
inline constexpr std::uint64_t InputAddress = 0x200000000ull;
inline constexpr std::uint64_t OutputAddress = 0x300000000ull;
inline constexpr std::uint64_t ResourceAddress = 0x400000000ull;

inline constexpr std::array<std::uint32_t, 6> Prologue{0x34020084, 0xdc388000, 0x04000001, 0x34020083, 0x7e100280, 0x7e120280};
inline constexpr std::array<std::uint32_t, 3> Epilogue{0xdc748000, 0x00020801, 0xbf810000};

inline void Require(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error(what);
}

inline std::string Hexadecimal(std::uint64_t value) {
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

inline std::vector<std::uint32_t> Pointer(std::uint64_t address) { return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u)}; }

inline ExecutionReport Launch(ComputeDispatch dispatch, std::span<const std::uint32_t> code, PagedMemory& memory, std::uint64_t limit = 1u << 20u) {
    memory.Write(CodeAddress, code);
    dispatch.programAddress = CodeAddress;
    if (dispatch.userData.empty()) dispatch.userData = Pointer(OutputAddress);
    return ShaderReference::RunCompute(dispatch, memory, {limit});
}

inline void RequireCompleted(const ExecutionReport& report, const std::string& name) {
    Require(report.stop == StopReason::Completed, name + ": stopped, " + report.stopDetail);
    Require(report.faultCount == 0, name + ": faulted at 0x" + (report.faults.empty() ? "?" : Hexadecimal(report.faults.front().address)));
}

struct Computed {
    ExecutionReport report;
    std::vector<Result> results;
};

inline Computed Compute(std::span<const std::uint32_t> body, std::span<const Row> rows, const FloatState& state, PagedMemory& memory, std::span<const std::uint32_t> descriptors = {}) {
    std::vector<std::uint32_t> code(Prologue.begin(), Prologue.end());
    code.insert(code.end(), body.begin(), body.end());
    code.insert(code.end(), Epilogue.begin(), Epilogue.end());
    for (std::size_t index = 0; index < rows.size(); ++index) memory.Write(InputAddress + index * sizeof(Row), rows[index]);
    memory.Map(OutputAddress, rows.size() * sizeof(Result));
    ComputeDispatch dispatch;
    dispatch.floatState = state;
    dispatch.groupThreads = {static_cast<std::uint32_t>(rows.size()), 1, 1};
    dispatch.localShareBytes = 4096;
    dispatch.userData = Pointer(InputAddress);
    const auto output = Pointer(OutputAddress);
    dispatch.userData.insert(dispatch.userData.end(), output.begin(), output.end());
    dispatch.userData.insert(dispatch.userData.end(), descriptors.begin(), descriptors.end());
    Computed computed{Launch(dispatch, code, memory), {}};
    for (std::size_t index = 0; index < rows.size(); ++index) computed.results.push_back({memory.Word(OutputAddress + index * 8u), memory.Word(OutputAddress + index * 8u + 4u)});
    return computed;
}

inline Computed ComputeWithoutFaults(const std::string& name, std::span<const std::uint32_t> body, std::span<const Row> rows, const FloatState& state, PagedMemory& memory, std::span<const std::uint32_t> descriptors = {}) {
    auto computed = Compute(body, rows, state, memory, descriptors);
    RequireCompleted(computed.report, name);
    return computed;
}

}

#endif
