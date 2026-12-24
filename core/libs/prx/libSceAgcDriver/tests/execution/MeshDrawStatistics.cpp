#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;

constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 64;
alignas(256) std::array<std::byte, Width * Height * 4> Pixels{};
alignas(256) constexpr std::array<std::uint16_t, 4> Indices{0, 1, 2, 0};
alignas(256) constexpr std::array<std::uint32_t, 4> PixelCode{0x7e0e02f2u, 0xf800180fu, 0x07070707u, 0xbf810000u};

constexpr std::uint32_t OneTriangle = 0x1003u;
constexpr std::uint32_t TriangleIndices = 0x00200400u;
constexpr std::uint32_t NullTriangle = 0x80000000u | TriangleIndices;

constexpr std::array<AgcDriver::DrawProbe, 4> Probes{{{0.02f, 0.02f}, {0.98f, 0.02f}, {0.02f, 0.98f}, {0.98f, 0.98f}}};

using MeshCode = std::array<std::uint32_t, 64>;

constexpr MeshCode MeshProgram(std::uint32_t triangle) {
    MeshCode code{
        0xbefc03ffu, OneTriangle, 0xbf900009u, 0xd7650000u, 0x000100c1u, 0xd7660000u, 0x000200c1u, 0xbefe0481u,
        0x7e0202ffu, triangle, 0xf8000941u, 0x00000001u, 0xbefe0487u, 0x7e000d00u, 0x080200f4u, 0x10020300u,
        0x100202f4u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x060404f3u, 0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u,
    };
    std::fill(code.begin() + 25, code.end(), 0xbf810000u);
    return code;
}

alignas(256) constexpr std::array<MeshCode, 2> MeshPrograms{MeshProgram(TriangleIndices), MeshProgram(NullTriangle)};

struct Header {
    Shader shader{};
    ShaderUserData users{};
};

std::array<Header, MeshPrograms.size()> MeshHeaders{};
Header PixelHeader{};

void Register(Header& header, const std::uint32_t* code, std::size_t size, std::uint8_t type) {
    header.shader.file_header = 0x34333231u;
    header.shader.version = 0x18u;
    header.shader.header_size = sizeof(header);
    header.shader.shader_size = static_cast<std::uint32_t>(size);
    header.shader.code = code;
    header.shader.type = type;
    header.shader.user_data = &header.users;
    AgcDriverRegisterShader_nid_postfix(&header.shader);
}

void Write(std::vector<std::uint32_t>& commands, std::uint32_t opcode, std::uint32_t offset, std::uint32_t value) {
    commands.insert(commands.end(), {0xc0010000u | (opcode << 8u), offset, value});
}

std::vector<std::uint32_t> Setup(const MeshCode& program, std::uint32_t rasterControl) {
    const auto color = reinterpret_cast<std::uintptr_t>(Pixels.data());
    const auto geometry = reinterpret_cast<std::uintptr_t>(program.data());
    const auto pixel = reinterpret_cast<std::uintptr_t>(PixelCode.data());
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> context{
        {0x2d5, 0x20}, {0x1ff, 12}, {0x2ce, 3}, {0x29b, 2}, {0x2ab, 4}, {0x260, 0},
        {0x1b6, 0}, {0x207, 0}, {0x200, 0}, {0x203, 0x800},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x292, 2}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff}, {0x8c, 0xa},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, rasterControl},
        {0x8e, 0xf}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 9}, {0x1c3, 4}, {0x31c, 0x28028},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((Height - 1u) << 14u) | (Width - 1u)},
        {0x3b8, 0x9000000}, {0x1e0, 0}, {0xc, 0}, {0xd, (Height << 16u) | Width},
        {0x81, 0x80000000}, {0x82, (Height << 16u) | Width},
        {0x90, 0x80000000}, {0x91, (Height << 16u) | Width},
        {0x94, 0x80000000}, {0x95, (Height << 16u) | Width},
        {0x318, static_cast<std::uint32_t>(color >> 8u)}, {0x390, static_cast<std::uint32_t>(color >> 40u)},
        {0x10f, std::bit_cast<std::uint32_t>(32.0f)}, {0x110, std::bit_cast<std::uint32_t>(32.0f)},
        {0x111, std::bit_cast<std::uint32_t>(32.0f)}, {0x112, std::bit_cast<std::uint32_t>(32.0f)},
        {0x113, std::bit_cast<std::uint32_t>(1.0f)}, {0x114, 0},
        {0xb4, 0}, {0xb5, std::bit_cast<std::uint32_t>(1.0f)}
    };
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> shaders{
        {0xc8, static_cast<std::uint32_t>(geometry >> 8u)}, {0xc9, static_cast<std::uint32_t>(geometry >> 40u)},
        {0x8a, 0x600c0000u}, {0x8b, (8u << 19u) | (3u << 16u)},
        {0x8, static_cast<std::uint32_t>(pixel >> 8u)}, {0x9, static_cast<std::uint32_t>(pixel >> 40u)}, {0xb, 0}
    };
    std::vector<std::uint32_t> commands;
    Write(commands, 0x79, 0x242, 4);
    Write(commands, 0x79, 0x25b, (12u << 9u) | 4u);
    for (const auto& [offset, value] : context) Write(commands, 0x69, offset, value);
    for (const auto& [offset, value] : shaders) Write(commands, 0x76, offset, value);
    commands.insert(commands.end(), {0xc0002a00u, 0u});
    return commands;
}

AgcDriver::DrawCounts Count(const MeshCode& program, std::uint32_t rasterControl, bool meshQueries) {
    Pixels.fill(std::byte{0});
    auto commands = Setup(program, rasterControl);
    const auto address = reinterpret_cast<std::uintptr_t>(Indices.data());
    commands.insert(commands.end(), {0xc0042700u, 3u, static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u), 3u, 0u});
    Packet packet{commands.data(), static_cast<std::uint32_t>(commands.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&packet) == 0, "mesh submission failed");
    AgcDriverWaitIdle_nid_postfix();
    std::vector<AgcDriver::DrawCounts> counts;
    std::exception_ptr failure;
    AgcDriverTakeDrawCounts_nid_no_patch(counts, &failure);
    if (failure) std::rethrow_exception(failure);
    Require(counts.size() == 1 && counts.front().mesh && counts.front().hostDraws == 1, "one mesh draw gave " + std::to_string(counts.size()) + " counted draws");
    const auto& draw = counts.front();
    Require(draw.pixels && draw.samples && draw.unculled && draw.untested && draw.tested, "a mesh draw has no count of its pixels or samples");
    Require(meshQueries || (!draw.invocations && !draw.primitives), "a mesh draw's invocations or primitives are counted without being asked for");
    Require(!draw.afterClipping, "a mesh draw has a count that Vulkan does not give for mesh draws");
    return draw;
}

std::uint64_t Covered() {
    std::uint64_t covered = 0;
    for (std::size_t pixel = 0; pixel < Pixels.size(); pixel += 4) covered += std::to_integer<unsigned>(Pixels[pixel]) > 200u;
    return covered;
}

std::vector<std::optional<std::uint64_t>> CoveredProbes() {
    std::vector<std::optional<std::uint64_t>> covered;
    for (const auto& probe : Probes) {
        const auto pixel = static_cast<std::size_t>(probe.y * Height) * Width + static_cast<std::size_t>(probe.x * Width);
        covered.emplace_back(std::to_integer<unsigned>(Pixels[pixel * 4]) > 200u ? 1 : 0);
    }
    return covered;
}

std::string Text(const std::optional<std::uint64_t>& count) {
    return count ? std::to_string(*count) : "unknown";
}

std::string Samples(const AgcDriver::DrawCounts& draw) {
    return Text(draw.unculled) + " samples without culling, " + Text(draw.untested) + " without tests, " + Text(draw.tested) + " with them and " + Text(draw.samples) + " drawn";
}

void CountsMeshDraws(bool meshQueries) {
    constexpr std::uint32_t DrawsBothFaces = 0x240;
    constexpr std::uint32_t DrawsNoFace = 0x243;
    const auto visible = Count(MeshPrograms[0], DrawsBothFaces, meshQueries);
    const auto covered = Covered();
    const auto probed = CoveredProbes();
    const std::vector<std::optional<std::uint64_t>> nowhere(Probes.size(), 0);
    Require(probed != nowhere && visible.covers == probed && visible.passes == probed, "the probes of a visible mesh draw do not match its picture");
    Require(covered != 0 && covered != Width * Height && visible.samples == covered && *visible.pixels >= covered, "the visible triangle covers " + std::to_string(covered) + " pixels, but its counts are " + Text(visible.pixels) + " pixels and " + Samples(visible));
    Require(visible.unculled == covered && visible.untested == covered && visible.tested == covered, "the visible triangle covers " + std::to_string(covered) + " pixels, but its counts are " + Samples(visible));
    Require(visible.primitives.has_value() == visible.invocations.has_value() && visible.primitives.value_or(1) == 1 && visible.invocations.value_or(1) != 0, "a visible triangle counts " + Text(visible.primitives) + " primitives and " + Text(visible.invocations) + " invocations");
    const auto culled = Count(MeshPrograms[0], DrawsNoFace, meshQueries);
    Require(Covered() == 0 && culled.samples == 0u && culled.pixels == 0u, "a culled mesh draw counts " + Text(culled.pixels) + " pixels and " + Samples(culled));
    Require(culled.unculled == covered && culled.untested == 0u && culled.tested == 0u, "a culled mesh draw would cover " + std::to_string(covered) + " pixels, but its counts are " + Samples(culled));
    Require(culled.covers == probed && culled.passes == nowhere, "the probes of a culled mesh draw do not show the places it would cover");
    const auto null = Count(MeshPrograms[1], DrawsBothFaces, meshQueries);
    Require(null.covers == nowhere && null.passes == nowhere, "the probes of a null primitive cover something");
    Require(Covered() == 0 && null.samples == 0u && null.unculled == 0u && null.untested == 0u && null.tested == 0u && null.pixels == 0u && null.invocations.value_or(1) != 0, "a null primitive counts " + Text(null.pixels) + " pixels and " + Samples(null));
    std::cout << "Primitives counted on this device: visible " << Text(visible.primitives) << ", culled " << Text(culled.primitives) << ", null " << Text(null.primitives) << '\n';
}

}

int main(int argc, char** argv) {
    try {
        const bool meshQueries = argc == 2 && std::string_view(argv[1]) == "--mesh-queries";
        Require(argc == 1 || meshQueries, "usage: agc_driver_mesh_draw_statistics_tests [--mesh-queries]");
        AgcDriverCountDraws_nid_no_patch(Probes, meshQueries);
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
            if (!TargetHasCapability(device->Target(), spv::CapabilityMeshShadingEXT)) {
                std::puts("skipped, the device has no VK_EXT_mesh_shader");
                return VulkanTestSkipped;
            }
        }
        for (std::size_t index = 0; index < MeshPrograms.size(); ++index) Register(MeshHeaders[index], MeshPrograms[index].data(), sizeof(MeshCode), 2);
        Register(PixelHeader, PixelCode.data(), sizeof(PixelCode), 1);
        CountsMeshDraws(meshQueries);
        AgcDriverShutdown_nid_postfix();
        std::cout << "Mesh draws are counted like the pixels they cover\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        AgcDriverShutdown_nid_postfix();
        return 1;
    }
}
