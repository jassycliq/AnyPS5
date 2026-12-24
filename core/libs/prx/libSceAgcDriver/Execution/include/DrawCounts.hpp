#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace AgcDriver {

struct DrawCounts {
    struct StencilFace {
        std::uint32_t compare = 0;
        std::uint32_t reference = 0;
        std::uint32_t compareMask = 0;
        std::uint32_t writeMask = 0;
    };
    struct Arguments {
        std::array<std::uint32_t, 5> direct{};
        std::uint32_t words = 0;
        std::uint64_t address = 0;
        std::uint32_t stride = 0;
        std::uint32_t records = 0;
        std::uint64_t countAddress = 0;
    };
    struct State {
        std::array<std::uint32_t, 2> extent{};
        std::array<float, 6> viewport{};
        std::array<std::int64_t, 4> scissor{};
        std::optional<std::uint32_t> depthCompare;
        bool depthWrite = false;
        std::optional<std::array<float, 2>> depthBounds;
        std::optional<std::array<StencilFace, 2>> stencil;
        std::uint32_t cullMode = 0;
        std::uint32_t frontFace = 0;
        std::vector<std::uint32_t> writeMasks;
    };
    std::uint32_t queue = 0;
    std::uint64_t submission = 0;
    std::uint64_t offset = 0;
    bool mesh = false;
    std::uint64_t hostDraws = 0;
    std::optional<std::uint64_t> invocations;
    std::optional<std::uint64_t> primitives;
    std::optional<std::uint64_t> afterClipping;
    std::optional<std::uint64_t> pixels;
    std::optional<std::uint64_t> samples;
    std::vector<std::optional<std::uint64_t>> covers;
    std::vector<std::optional<std::uint64_t>> passes;
    std::optional<Arguments> arguments;
    std::optional<State> state;
};

}
