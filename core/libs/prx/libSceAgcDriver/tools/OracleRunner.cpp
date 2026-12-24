#include "OracleCommand.hpp"
#include "OracleDispatch.hpp"

int main(int argc, char** argv) {
    return RunOracleCommand({argv, static_cast<std::size_t>(argc)}, "agc_oracle_runner", [](const OracleKernel& kernel, std::uint32_t threads, std::span<const std::byte> input) {
        AgcDriver::VulkanDevice device;
        return RunOracleKernel(device, kernel, threads, input);
    });
}
