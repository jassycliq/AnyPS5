#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_REFERENCEORACLEDISPATCH_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_REFERENCEORACLEDISPATCH_HPP

#include "OracleCodeObject.hpp"
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

std::vector<std::byte> RunReferenceOracleKernel(const OracleKernel& kernel, std::uint32_t threads, std::span<const std::byte> input);

#endif
