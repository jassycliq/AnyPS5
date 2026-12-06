#include "VulkanTestDevice.hpp"
#include "SceShaders.hpp"
#include "prx/libSceAgc/Shader/include/ShaderRelocation.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using AgcDriver::DriverDetail::ShaderSnapshot;

void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<typename TAction>
void ExpectFailure(TAction action, const char* expected) {
    try { action(); }
    catch (const std::exception& error) {
        Require(std::string(error.what()).find(expected) != std::string::npos, error.what());
        return;
    }
    throw std::runtime_error(std::string("a malformed shader image was accepted: expected ") + expected);
}

// A synthetic compute program: v_mov_b32 v0, 1.0 then s_endpgm, entered one block in.
alignas(256) const std::array<std::uint32_t, 128> ComputeCode = [] {
    std::array<std::uint32_t, 128> code{};
    code.fill(0xbf810000u);
    code[64] = 0x7e0002f2u;
    code[65] = 0xbf810000u;
    return code;
}();
constexpr std::uint32_t EntryOffset = 256;

// A stored compute header as a shader binary carries it: every pointer self-relative, no code.
struct ComputeImage {
    Shader shader{};
    std::array<ShaderRegister, 7> registers{};
    ShaderSpecialRegs specials{};
    ShaderUserData users{};
    std::array<ShaderSharp, 2> sharps{};
    std::array<std::uint16_t, 2> direct{};
};

template<typename T, typename TTarget>
void SetRelative(T*& field, const TTarget& target) {
    const auto relative = reinterpret_cast<std::uintptr_t>(&target) - reinterpret_cast<std::uintptr_t>(&field);
    std::memcpy(&field, &relative, sizeof(relative));
}

ComputeImage StoredCompute() {
    ComputeImage image;
    image.shader.file_header = 0x34333231u;
    image.shader.version = 0x18;
    image.shader.header_size = sizeof(ComputeImage);
    image.shader.shader_size = sizeof(ComputeCode);
    image.shader.type = 0;
    image.registers = {{{0x20c, EntryOffset >> 8u}, {0x20d, 0}, {0x207, 64}, {0x208, 1}, {0x209, 1}, {0x212, 0}, {0x213, 2u << 1u}}};
    image.shader.num_sh_registers = image.registers.size();
    image.specials.dispatch_modifier = 0x8000;
    image.users.sharp_resource_count[0] = image.sharps.size();
    image.users.direct_resource_count = image.direct.size();
    image.sharps = {{{0, 0}, {4, 1}}};
    image.direct = {2, 3};
    SetRelative(image.shader.sh_registers, image.registers);
    SetRelative(image.shader.specials, image.specials);
    SetRelative(image.shader.user_data, image.users);
    SetRelative(image.users.sharp_resource_offset[0], image.sharps);
    SetRelative(image.users.direct_resource_offset, image.direct);
    return image;
}

std::vector<std::byte> ImageBytes(const ComputeImage& image) {
    std::vector<std::byte> bytes(sizeof(ComputeImage) + sizeof(ComputeCode));
    std::memcpy(bytes.data(), &image, sizeof(ComputeImage));
    std::memcpy(bytes.data() + sizeof(ComputeImage), ComputeCode.data(), sizeof(ComputeCode));
    return bytes;
}

std::uint64_t ProgramAddress(std::uint32_t low, std::uint32_t high) {
    return (static_cast<std::uint64_t>(low) << 8u) | (static_cast<std::uint64_t>(high & 0xffu) << 40u);
}

// A snapshot's header with every pointer made an offset from the header and the program address an
// offset from the code, so a header placed anywhere compares equal to the same header placed
// elsewhere.
std::vector<std::byte> Unplaced(const ShaderSnapshot& snapshot) {
    auto bytes = snapshot.header;
    Shader header;
    std::memcpy(&header, bytes.data(), sizeof(Shader));
    const auto offset = [&](auto*& field) {
        const auto address = reinterpret_cast<std::uintptr_t>(field);
        field = reinterpret_cast<std::remove_reference_t<decltype(field)>>(address == 0 ? 0 : address - snapshot.headerAddress);
    };
    if (header.sh_registers != nullptr) {
        const auto at = reinterpret_cast<std::uintptr_t>(header.sh_registers) - snapshot.headerAddress;
        std::vector<ShaderRegister> registers(header.num_sh_registers);
        std::memcpy(registers.data(), bytes.data() + at, registers.size() * sizeof(ShaderRegister));
        for (std::size_t i = 0; i + 1 < registers.size(); ++i) {
            if (registers[i].offset != 0x20c || registers[i + 1].offset != 0x20d) continue;
            const auto entry = ProgramAddress(registers[i].value, registers[i + 1].value) - snapshot.codeAddress;
            registers[i].value = static_cast<std::uint32_t>(entry >> 8u);
            registers[i + 1].value = (registers[i + 1].value & ~0xffu) | static_cast<std::uint32_t>((entry >> 40u) & 0xffu);
        }
        std::memcpy(bytes.data() + at, registers.data(), registers.size() * sizeof(ShaderRegister));
    }
    if (header.user_data != nullptr) {
        const auto at = reinterpret_cast<std::uintptr_t>(header.user_data) - snapshot.headerAddress;
        ShaderUserData users;
        std::memcpy(&users, bytes.data() + at, sizeof(users));
        offset(users.direct_resource_offset);
        for (auto*& sharps : users.sharp_resource_offset) offset(sharps);
        std::memcpy(bytes.data() + at, &users, sizeof(users));
    }
    offset(header.cx_registers);
    offset(header.sh_registers);
    offset(header.user_data);
    offset(header.specials);
    offset(header.input_semantics);
    offset(header.output_semantics);
    header.code = nullptr;
    std::memcpy(bytes.data(), &header, sizeof(Shader));
    return bytes;
}

// The registered shader registers with the program address made an offset from the code.
std::vector<std::pair<std::uint32_t, std::uint32_t>> UnplacedRegisters(const ShaderSnapshot& snapshot) {
    const auto& state = *snapshot.registeredState;
    const auto entry = ProgramAddress(state.shader.at(0x20c), state.shader.at(0x20d)) - snapshot.codeAddress;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> registers(state.shader.begin(), state.shader.end());
    for (auto& [offset, value] : registers) {
        if (offset == 0x20c) value = static_cast<std::uint32_t>(entry >> 8u);
        if (offset == 0x20d) value = (value & ~0xffu) | static_cast<std::uint32_t>((entry >> 40u) & 0xffu);
    }
    return registers;
}

std::shared_ptr<const ShaderSnapshot> RegisterPlaced(ComputeImage& placed) {
    Require(RelocateShader(&placed.shader, ComputeCode.data()) == 0, "the synthetic compute header could not be placed");
    AgcDriverRegisterShader_nid_postfix(&placed.shader);
    const auto registry = AgcDriver::DriverDetail::Driver::Get().RegisteredShaders();
    Require(registry != nullptr, "registering the synthetic compute header published no registry");
    auto registered = AgcDriver::DriverDetail::RegisteredHeader(*registry, &placed.shader);
    Require(registered != nullptr && registered->registeredState != nullptr, "the synthetic compute header was not registered");
    return registered;
}

void SnapshotMatchesRegistration() {
    const auto stored = StoredCompute();
    const auto bytes = ImageBytes(stored);
    const auto image = AgcDriver::DriverDetail::SnapshotOfShaderImage(bytes);
    auto placed = stored;
    const auto registered = RegisterPlaced(placed);

    Require(image.codeAddress % 256u == 0 && image.codeAddress != registered->codeAddress, "the image was not placed at its own aligned host code address");
    Require(image.type == registered->type && image.code == registered->code, "the image snapshot's type or code differ from the registered shader's");
    Require(Unplaced(image) == Unplaced(*registered), "the image snapshot's header differs from the registered header");
    Require(image.registeredState != nullptr, "the image snapshot carries no registered state");
    const auto& state = *image.registeredState;
    Require(ProgramAddress(state.shader.at(0x20c), state.shader.at(0x20d)) == image.codeAddress + EntryOffset, "the image's program address does not enter its placed code at the stored entry");
    Require(UnplacedRegisters(image) == UnplacedRegisters(*registered), "the image's shader registers differ from the registered shader's");
    Require(state.context == registered->registeredState->context && state.userConfig == registered->registeredState->userConfig, "the image's context or user config registers differ from the registered shader's");
}

void MalformedImagesRefused() {
    const auto stored = StoredCompute();
    ExpectFailure([&] {
        auto bytes = ImageBytes(stored);
        bytes.pop_back();
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(bytes));
    }, "header and code sizes");
    ExpectFailure([&] {
        auto image = stored;
        image.shader.version = 0x17;
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "invalid shader header");
    ExpectFailure([&] {
        auto image = stored;
        image.shader.code = ComputeCode.data();
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "already placed");
    ExpectFailure([&] {
        auto image = stored;
        image.shader.num_sh_registers = 64;
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "outside its header");
    ExpectFailure([&] {
        auto image = stored;
        image.users.sharp_resource_count[0] = 0x4000;
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "outside its header");
    ExpectFailure([&] {
        auto image = stored;
        SetRelative(image.shader.user_data, image.direct[1]);
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "outside its header");
}

}

int main() {
    try {
        if (!OpenVulkanTestDevice()) return VulkanTestSkipped;
        SnapshotMatchesRegistration();
        MalformedImagesRefused();
        AgcDriverShutdown_nid_postfix();
        std::cout << "shader image import checked\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try {
            AgcDriverShutdown_nid_postfix();
        } catch (const std::exception& shutdownError) {
            std::cerr << shutdownError.what() << '\n';
        }
        return 1;
    }
}
