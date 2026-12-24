#include "OracleCommand.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr std::uint32_t OutputDwords = 16;

std::vector<std::byte> ReadFile(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error(std::string("cannot open ") + path);
    const auto size = file.tellg();
    if (size < 0) throw std::runtime_error(std::string("cannot size ") + path);
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!file) throw std::runtime_error(std::string("cannot read ") + path);
    return bytes;
}

void WriteFile(const char* path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
    if (!file) throw std::runtime_error(std::string("cannot write ") + path);
}

}

int RunOracleCommand(std::span<char* const> arguments, std::string_view name, const OracleDispatchFunction& dispatch) {
    const auto usage = "usage: " + std::string(name) + " code.co threads in.bin out.bin out_dwords\n";
    if (arguments.size() == 2 && std::string_view(arguments[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    if (arguments.size() == 2 && std::string_view(arguments[1]) == "--target") {
        std::cerr << "oracle runner: --target is not supported\n";
        return 2;
    }
    if (arguments.size() != 6) {
        std::cerr << usage;
        return 2;
    }
    try {
        const auto threads = ParseOracleCount(arguments[2], "threads");
        if (ParseOracleCount(arguments[5], "out_dwords") != OutputDwords) throw std::runtime_error("out_dwords must be 16, the template stores 16 dwords per lane");
        const auto kernel = ParseOracleCodeObject(ReadFile(arguments[1]));
        WriteFile(arguments[4], dispatch(kernel, threads, ReadFile(arguments[3])));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "oracle runner: " << error.what() << '\n';
        return 1;
    }
}
