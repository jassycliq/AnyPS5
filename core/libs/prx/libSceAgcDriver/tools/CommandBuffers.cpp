#include "CommandBuffers.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include <cstring>
#include <utility>

namespace AgcDriver {

namespace {

constexpr std::uint32_t IndirectBuffer = 0x3f;
constexpr std::size_t CallWords = 4;
constexpr std::size_t ConditionalCallWords = 14;
constexpr std::uint32_t Chain = 1u << 20u;
constexpr std::uint64_t MostWords = 1ull << 26u;

struct Nested {
    std::uint64_t address = 0;
    std::uint64_t words = 0;
    bool chain = false;
};

struct Open {
    std::uint64_t address = 0;
    std::vector<std::uint32_t> words;
    std::size_t next = 0;
};

std::optional<Nested> nestedIn(std::span<const std::uint32_t> packet) {
    if ((packet[0] >> 8u & 0xffu) != IndirectBuffer || (packet.size() != CallWords && packet.size() != ConditionalCallWords)) return std::nullopt;
    const auto target = packet.subspan(packet.size() == CallWords ? 1 : 8, 3);
    return Nested{(static_cast<std::uint64_t>(target[1] & 0xffffu) << 32u) | (target[0] & ~3u), target[2] & (Chain - 1u), packet.size() == CallWords && (target[2] & Chain) != 0};
}

}

std::string_view WalkCommands(std::uint64_t address, std::uint64_t words, const CommandMemory& read, const CommandVisitor& visit) {
    std::uint64_t left = MostWords;
    std::vector<Open> buffers;
    const auto open = [&](std::uint64_t begin, std::uint64_t count) -> std::string_view {
        if (count > left) return "endless command buffer";
        left -= count;
        const auto bytes = read(begin, static_cast<std::size_t>(count * sizeof(std::uint32_t)));
        if (!bytes) return "unreadable command buffer";
        Open buffer{begin, std::vector<std::uint32_t>(static_cast<std::size_t>(count))};
        if (count != 0) std::memcpy(buffer.words.data(), bytes->data(), bytes->size());
        buffers.push_back(std::move(buffer));
        return {};
    };
    auto problem = open(address, words);
    while (!buffers.empty()) {
        auto& buffer = buffers.back();
        if (buffer.next == buffer.words.size()) {
            buffers.pop_back();
            continue;
        }
        const auto rest = std::span<const std::uint32_t>(buffer.words).subspan(buffer.next);
        const auto length = Pm4::PacketWords(rest.front());
        if (length > rest.size()) {
            problem = "truncated packet";
            buffers.pop_back();
            continue;
        }
        const auto packet = rest.first(length);
        const CommandPlace place{buffer.address, buffer.next, buffers.size() - 1};
        buffer.next += length;
        if (Pm4::FillerPacket(packet[0]) || packet[0] >> 30u != 3u) continue;
        visit(packet, place);
        const auto nested = nestedIn(packet);
        if (!nested) continue;
        if (nested->chain) buffers.pop_back();
        if (nested->address == 0 || nested->words == 0) continue;
        if (const auto failure = open(nested->address, nested->words); !failure.empty()) problem = failure;
    }
    return problem;
}

}
