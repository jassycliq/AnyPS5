#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSINPUTWRITER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSINPUTWRITER_HPP

#include "prx/libSceAgcDriver/Execution/include/PacketObserver.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace AgcDriver {

using ProgramHashes = std::vector<std::pair<std::string_view, std::optional<std::uint64_t>>>;

class PassInputWriter {
public:
    explicit PassInputWriter(const std::filesystem::path& path);

    void Write(std::string_view pass, std::size_t offset, const ProgramHashes& programs, const ObservedWork& work);
    void Finish();

private:
    std::string storeOnce(std::string_view kind, std::string_view body);
    std::string tableOf(std::string_view name, std::span<const std::uint32_t> words, std::size_t elementWords);
    std::string setOf(const Graphics::CompiledShader& stage);

    std::ofstream file;
    std::unordered_set<std::uint64_t> stored;
    std::string packet;
    std::unordered_set<std::uint64_t> packetLines;
};

}

#endif
