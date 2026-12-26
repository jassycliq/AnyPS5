#include "ExecutionHelpers.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#include "../WatchedBlock.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::ResourceCache;
using ShaderRecompiler::DescriptorRole;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Threads = 32;
constexpr std::uint32_t Bytes = Threads * 4u;
constexpr std::size_t BlockBytes = 65536;
constexpr std::uint32_t Rounds = 3;

alignas(256) constexpr std::array<std::uint32_t, 8> AddressCode{
    0x34080082u, 0x7e0a0280u,
    0xdc308000u, 0x01000005u,
    0xbf8c3f70u,
    0xe0701000u, 0x80010104u,
    0xbf810000u,
};

alignas(256) constexpr std::array<std::uint32_t, 7> BufferCode{
    0x34080082u,
    0xe0301000u, 0x80020104u,
    0xbf8c3f70u,
    0xe0701000u, 0x80010104u,
    0xbf810000u,
};

struct Block {
    std::uint32_t* words = static_cast<std::uint32_t*>(AllocateWatched(BlockBytes, BlockBytes));

    Block() {
        if (words != nullptr) GuestAllocations::Mutation().Add(words, BlockBytes, true, true, true);
    }
    ~Block() {
        if (words == nullptr) return;
        GuestAllocations::Mutation().Remove(words);
        ReleaseWatched(words, BlockBytes);
    }
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;
};

ShaderRecompiler::RecompileResult Compile(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, const Block& input, const Block& output) {
    const auto address = reinterpret_cast<std::uintptr_t>(input.words);
    const auto written = BufferDescriptor(output.words, Bytes);
    const auto read = BufferDescriptor(input.words, Bytes);
    std::vector<std::uint32_t> userData{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u), 0u, 0u};
    userData.insert(userData.end(), written.begin(), written.end());
    userData.insert(userData.end(), read.begin(), read.end());
    const auto program = reinterpret_cast<std::uintptr_t>(code.data());
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{program, std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Threads, 1u, 1u}, 0u, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, program, code, 0, {}},
        {32, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 0}
    };
    request.useCache = true;
    return ShaderRecompiler::Recompile(request);
}

std::uint64_t LookupsOf(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, const Block& input, const Block& output, const std::string& name) {
    const auto compiled = Compile(device, code, input, output);
    const bool byAddress = std::ranges::any_of(compiled.bindings, [](const auto& binding) { return binding.role == DescriptorRole::BdaPagetable; });
    Require(byAddress == (code.data() == AddressCode.data()), "never reused: the " + name + " program does not read the way it is meant to");
    const auto program = reinterpret_cast<std::uintptr_t>(code.data());
    const auto before = ResourceCache::Finds();
    for (std::uint32_t round = 0; round < Rounds; ++round) {
        std::fill_n(output.words, Threads, 0u);
        if (round + 1u < Rounds) {
            device.Dispatch(compiled, 1, 1, 1, {}, program);
        } else {
            auto prepared = device.PrepareDispatch(compiled, {}, Threads, program);
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            device.Dispatch(compiled, 1, 1, 1, {}, program, std::move(prepared));
        }
        device.WaitIdle();
        for (std::uint32_t lane = 0; lane < Threads; ++lane) {
            const auto expected = input.words[byAddress ? 0u : lane];
            Require(output.words[lane] == expected, "never reused: " + name + " dispatch " + std::to_string(round + 1) + ", lane " + std::to_string(lane) + " stored " + Hex(output.words[lane]) + ", expected " + Hex(expected));
        }
    }
    return ResourceCache::Finds() - before;
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const Block input;
        const Block output;
        if (input.words == nullptr || output.words == nullptr) {
            std::puts("never reused: guest memory is not watched");
            return VulkanTestSkipped;
        }
        for (std::uint32_t lane = 0; lane < Threads; ++lane) input.words[lane] = 0x1000u + lane * 7u;
        const auto buffer = LookupsOf(*device, BufferCode, input, output, "buffer");
        const auto address = LookupsOf(*device, AddressCode, input, output, "address");
        std::printf("never reused: %llu lookups for dispatches that read a buffer, %llu for dispatches that read by address\n", static_cast<unsigned long long>(buffer), static_cast<unsigned long long>(address));
        Require(buffer >= Rounds, "never reused: dispatches that can be reused were not looked up");
        Require(address == 0, "never reused: dispatches that can never be reused were looked up " + std::to_string(address) + " times");
        std::puts("dispatch never reused tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
