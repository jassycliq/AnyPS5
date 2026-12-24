#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_COMMANDBUFFERS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_COMMANDBUFFERS_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace AgcDriver {

struct CommandPlace {
    std::uint64_t buffer = 0;
    std::uint64_t offset = 0;
    std::size_t depth = 0;
};

using CommandMemory = std::function<std::optional<std::vector<std::byte>>(std::uint64_t address, std::size_t bytes)>;
using CommandVisitor = std::function<void(std::span<const std::uint32_t> packet, const CommandPlace& place)>;

std::string_view WalkCommands(std::uint64_t address, std::uint64_t words, const CommandMemory& read, const CommandVisitor& visit);

}

#endif
