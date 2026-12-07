#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/Shutdown.hpp"
#include "VulkanTestDevice.hpp"
#include "ExecutionHelpers.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::uint32_t Lanes = 32;
constexpr std::uint32_t BufferBytes = Lanes * 4u;
constexpr std::uint32_t ComputeQueue = 0x20;
constexpr std::size_t BlockBytes = 65536;
constexpr std::uint32_t Unwritten = 0xcafebabeu;

alignas(256) constexpr std::array<std::uint32_t, 13> AddressCode{0xf4000200u, 0xfa000000u, 0x34020082u, 0xdc308000u, 0x03020001u, 0xbf8cc07fu, 0x7e040208u, 0x4a040481u, 0xbf8c3f70u, 0x4a040503u, 0xe0701000u, 0x80010201u, 0xbf810000u};

std::uint32_t* NewBlock() {
#ifdef _WIN32
    auto* block = static_cast<std::uint32_t*>(VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
    auto* block = static_cast<std::uint32_t*>(std::aligned_alloc(BlockBytes, BlockBytes));
#endif
    if (block == nullptr) throw std::runtime_error("dispatch relocation: cannot allocate a guest block");
    std::memset(block, 0, BlockBytes);
    GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    return block;
}

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("dispatch relocation: " + what);
}

template <typename Ready>
void WaitUntil(Ready ready, const std::string& what) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("dispatch relocation: timed out waiting for " + what);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

std::vector<std::uint32_t> Dispatch(const std::uint32_t* constants, const std::uint32_t* input, const std::uint32_t* output) {
    const auto codeAddress = reinterpret_cast<std::uintptr_t>(AddressCode.data());
    const auto constantsAddress = reinterpret_cast<std::uintptr_t>(constants);
    const auto inputAddress = reinterpret_cast<std::uintptr_t>(input);
    const auto out = BufferDescriptor(output, BufferBytes);
    return {
        0xc0027600u, 0x20cu, static_cast<std::uint32_t>(codeAddress >> 8u), static_cast<std::uint32_t>(codeAddress >> 40u),
        0xc0037600u, 0x207u, Lanes, 1u, 1u,
        0xc0017600u, 0x213u, 8u << 1u,
        0xc0087600u, 0x240u, static_cast<std::uint32_t>(constantsAddress), static_cast<std::uint32_t>(constantsAddress >> 32u), static_cast<std::uint32_t>(inputAddress), static_cast<std::uint32_t>(inputAddress >> 32u), out[0], out[1], out[2], out[3],
        0xc0031500u, 1u, 1u, 1u, 0x8041u,
    };
}

void SetWords(std::uint32_t* where, std::uint32_t value, std::uint32_t step) {
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) where[lane] = value + lane * step;
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(where), BufferBytes);
}

void Round(const std::uint32_t* constants, const std::uint32_t* input, std::uint32_t* output, std::uint32_t expected, std::uint32_t step, const std::string& what) {
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) output[lane] = Unwritten;
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(output), BufferBytes);
    auto words = Dispatch(constants, input, output);
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    check(sceAgcDriverSubmitAcb(ComputeQueue, &packet) == 0, what + ": submission failed");
    AgcDriverWaitIdle_nid_postfix();
    WaitUntil([&] {
        AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(output), BufferBytes);
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
            if (std::atomic_ref<std::uint32_t>(output[lane]).load(std::memory_order_acquire) == Unwritten) return false;
        }
        return true;
    }, what + " to store");
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) check(output[lane] == expected + lane * step, what + ": lane " + std::to_string(lane) + " is " + std::to_string(output[lane]) + ", expected " + std::to_string(expected + lane * step));
}

}

int main() {
    try {
        {
            const auto probe = OpenVulkanTestDevice();
            if (!probe) return VulkanTestSkipped;
        }

        Shader shader{};
        shader.file_header = 0x34333231;
        shader.version = 0x18;
        shader.header_size = sizeof(Shader);
        shader.shader_size = sizeof(AddressCode);
        shader.code = AddressCode.data();
        AgcDriverRegisterShader_nid_postfix(&shader);

        auto* constantsA = NewBlock();
        auto* constantsB = NewBlock();
        auto* inputA = NewBlock();
        auto* inputB = NewBlock();
        auto* outputA = NewBlock();
        auto* outputB = NewBlock();
        SetWords(constantsA, 0x1111u, 0);
        SetWords(constantsB, 0x1111u, 0);
        SetWords(inputB, 0, 1);

        const auto relocated = [] { return AgcDriverDispatchesRelocated_nid_postfix(); };
        Round(constantsA, inputA, outputA, 0x1112u, 0, "the first dispatch");
        auto before = relocated();
        Round(constantsB, inputA, outputA, 0x1112u, 0, "the constants pointer moved to equal words");
        check(relocated() == before + 1, "a moved constants pointer over equal words was captured again instead of relocated");

        SetWords(constantsB, 0x2222u, 0);
        Round(constantsB, inputA, outputA, 0x2223u, 0, "the moved constants changed");

        before = relocated();
        Round(constantsA, inputB, outputA, 0x1112u, 1, "the input pointer moved");
        check(relocated() == before + 1, "a moved forwarded input pointer was captured again instead of relocated");

        SetWords(constantsA, 0x3333u, 0);
        before = relocated();
        Round(constantsB, inputB, outputA, 0x2223u, 1, "both pointers moved back and forth");
        check(relocated() == before + 1, "two moved pointers were captured again instead of relocated");

        before = relocated();
        Round(constantsB, inputB, outputB, 0x2223u, 1, "the output descriptor moved");
        check(relocated() == before, "a moved buffer descriptor in user data was relocated");

        std::printf("dispatch relocation: %llu dispatches relocated\n", static_cast<unsigned long long>(relocated()));
        LibcRunShutdown_nid_postfix();
        std::puts("dispatch relocation tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { LibcRunShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
