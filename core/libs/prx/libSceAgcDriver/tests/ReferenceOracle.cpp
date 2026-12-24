#include "../tools/ReferenceOracleDispatch.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t Threads = 64;

constexpr std::array<std::uint32_t, 34> HalfAdd{
    0xf4080100, 0xfa000000, 0x34020084, 0x34040086, 0xbf8cc07f, 0xdc388000, 0x04040001, 0xbf8c3f70,
    0x7e140280, 0x7e160280, 0x7e180280, 0x7e1a0280, 0x7e1c0280, 0x7e1e0280, 0x7e200280, 0x7e220280,
    0x7e240280, 0x7e260280, 0x7e280280, 0x7e2a0280, 0x7e2c0280, 0x7e2e0280, 0x7e300280, 0x7e320280,
    0x64140b04, 0xdc788000, 0x00060a02, 0xdc788010, 0x00060e02, 0xdc788020, 0x00061202, 0xdc788030,
    0x00061602, 0xbf810000,
};

constexpr std::array<std::uint32_t, 5> NullRead{0xbe840480, 0x7e000280, 0xdc308000, 0x01040000, 0xbf810000};
constexpr std::array<std::uint32_t, 1> Endless{0xbf82ffff};
constexpr std::array<std::uint32_t, 2> Undefined{0xffffffff, 0xbf810000};

constexpr std::array<std::array<std::uint32_t, 3>, 6> Rows{{
    {0x3c00, 0x3c00, 0x4000}, {0x0001, 0x0001, 0x0002}, {0x4200, 0x4400, 0x4700}, {0x3c00, 0xbc00, 0x0000}, {0x7bff, 0x3c00, 0x7bff}, {0x7bff, 0x7bff, 0x7c00},
}};

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

OracleKernel MakeKernel(std::span<const std::uint32_t> text) {
    OracleKernel kernel{};
    kernel.text.assign(text.begin(), text.end());
    kernel.ldsBytes = 4096;
    kernel.waveSize = 32;
    kernel.floatMode = {0xc0u, true, false, false};
    kernel.groupIdEnable = {true, false, false};
    kernel.threadIdComponentCount = 1;
    return kernel;
}

void Rejects(const std::string& label, const OracleKernel& kernel, std::uint32_t threads, std::span<const std::byte> input, const std::string& reason) {
    try {
        static_cast<void>(RunReferenceOracleKernel(kernel, threads, input));
    } catch (const std::runtime_error& error) {
        Require(std::string(error.what()).find(reason) != std::string::npos, label + ": refused with \"" + error.what() + "\"");
        return;
    }
    throw std::runtime_error(label + ": accepted");
}

}

int main() {
    try {
        std::vector<std::byte> input(Threads * 16);
        for (std::uint32_t lane = 0; lane < Threads; ++lane) std::memcpy(input.data() + lane * 16, Rows[lane % Rows.size()].data(), 8);
        const auto kernel = MakeKernel(HalfAdd);
        const auto output = RunReferenceOracleKernel(kernel, Threads, input);
        Require(output.size() == Threads * 64, "output size is not 64 bytes per lane");
        for (std::uint32_t lane = 0; lane < Threads; ++lane) {
            std::array<std::uint32_t, 16> words{};
            std::memcpy(words.data(), output.data() + lane * 64, sizeof(words));
            Require(words[0] == Rows[lane % Rows.size()][2], "lane " + std::to_string(lane) + " v10 is " + std::to_string(words[0]));
            for (std::size_t index = 1; index < words.size(); ++index) Require(words[index] == 0, "lane " + std::to_string(lane) + " v" + std::to_string(10 + index) + " is not 0");
        }
        Rejects("zero threads", kernel, 0, input, "at least 1");
        Rejects("too many threads", kernel, 1056, input, "must not exceed");
        Rejects("threads not a wave multiple", kernel, 48, input, "multiple of the wave size");
        Rejects("short input", kernel, Threads, std::span<const std::byte>(input).first(Threads * 16 - 1), "are needed");
        Rejects("null pointer read", MakeKernel(NullRead), 32, input, "read outside its buffers at 0x0, instruction +0x8");
        Rejects("undefined encoding", MakeKernel(Undefined), 32, input, "stopped at +0x0");
        Rejects("endless kernel", MakeKernel(Endless), 32, input, "instruction limit");
        std::puts("reference oracle passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
