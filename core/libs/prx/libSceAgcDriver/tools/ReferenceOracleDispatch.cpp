#include "ReferenceOracleDispatch.hpp"
#include "ShaderReference/ComputeInterpreter.hpp"
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

constexpr std::uint64_t CodeAddress = 0x100000000ull;
constexpr std::uint64_t BlockAddress = 0x200000000ull;
constexpr ShaderReference::ExecutionLimits Limits{1ull << 26u};

class OracleMemory : public ShaderReference::GuestMemory {
public:
    OracleMemory(std::span<const std::uint32_t> text, std::size_t blockBytes) : code((text.size_bytes() / ShaderReference::GuestPageBytes + 1) * ShaderReference::GuestPageBytes), block(blockBytes) {
        std::memcpy(code.data(), text.data(), text.size_bytes());
    }

    const std::byte* ReadablePage(std::uint64_t address) override {
        if (address >= CodeAddress && address - CodeAddress < code.size()) return code.data() + (address - CodeAddress);
        return WritablePage(address);
    }

    std::byte* WritablePage(std::uint64_t address) override {
        if (address < BlockAddress || address - BlockAddress >= block.size()) return nullptr;
        return block.data() + (address - BlockAddress);
    }

    std::span<std::byte> Block() { return block; }

private:
    std::vector<std::byte> code;
    std::vector<std::byte> block;
};

std::string describe(const ShaderReference::AccessFault& fault) {
    std::ostringstream text;
    text << "the kernel " << (fault.write ? "wrote" : "read") << " outside its buffers at 0x" << std::hex << fault.address << ", instruction +0x" << fault.instructionAddress - CodeAddress;
    return text.str();
}

void printUnmeasured(const ShaderReference::ExecutionReport& report) {
    std::ostringstream text;
    for (std::size_t rule = 0; rule < report.unmeasured.size(); ++rule) {
        const auto& use = report.unmeasured[rule];
        if (use.count == 0) continue;
        text << "not measured on the console: " << ShaderReference::NameOf(static_cast<ShaderReference::UnmeasuredRule>(rule)) << ", " << std::dec << use.count << " uses, first at +0x" << std::hex << use.firstInstructionAddress - CodeAddress << '\n';
    }
    std::cerr << text.str();
}

}

std::vector<std::byte> RunReferenceOracleKernel(const OracleKernel& kernel, std::uint32_t threads, std::span<const std::byte> input) {
    const auto block = LayOutOracleBlock(kernel, threads, input.size());
    OracleMemory memory(kernel.text, block.size);
    FillOracleBlock(memory.Block(), block, BlockAddress, input);

    ShaderReference::ComputeDispatch dispatch;
    dispatch.programAddress = CodeAddress;
    dispatch.waveSize = kernel.waveSize;
    dispatch.floatState = {static_cast<std::uint8_t>(kernel.floatMode.floatMode), kernel.floatMode.dx10Clamp, kernel.floatMode.ieeeMode, kernel.floatMode.fp16Overflow};
    dispatch.groupThreads = {threads, 1, 1};
    dispatch.userData = {static_cast<std::uint32_t>(BlockAddress), static_cast<std::uint32_t>(BlockAddress >> 32u)};
    dispatch.groupIdEnable = kernel.groupIdEnable;
    dispatch.groupSizeEnable = kernel.tgSizeEnable;
    dispatch.threadIdComponents = kernel.threadIdComponentCount;
    dispatch.localShareBytes = (kernel.ldsBytes + 3u) & ~3u;
    const auto report = ShaderReference::RunCompute(dispatch, memory, Limits);
    if (report.stop != ShaderReference::StopReason::Completed) {
        std::ostringstream text;
        text << "the interpreter stopped at +0x" << std::hex << report.stopAddress - CodeAddress << ": " << report.stopDetail;
        throw std::runtime_error(text.str());
    }
    if (!report.faults.empty()) throw std::runtime_error(describe(report.faults.front()));
    printUnmeasured(report);
    const auto output = memory.Block().subspan(block.outputOffset, block.outputBytes);
    return {output.begin(), output.end()};
}
