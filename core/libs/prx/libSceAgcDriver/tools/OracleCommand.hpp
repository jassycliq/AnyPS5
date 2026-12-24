#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_ORACLECOMMAND_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_ORACLECOMMAND_HPP

#include "OracleCodeObject.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

using OracleDispatchFunction = std::function<std::vector<std::byte>(const OracleKernel& kernel, std::uint32_t threads, std::span<const std::byte> input)>;

int RunOracleCommand(std::span<char* const> arguments, std::string_view name, const OracleDispatchFunction& dispatch);

#endif
