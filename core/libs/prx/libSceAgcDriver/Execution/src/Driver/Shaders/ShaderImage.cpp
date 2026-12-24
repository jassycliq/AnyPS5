#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libSceAgc/Shader/include/ShaderRelocation.hpp"
#include "SceShaders.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <span>

namespace AgcDriver::DriverDetail {

namespace {

constexpr std::size_t ImageCodeAlignment = 256;

struct AlignedFree {
    void operator()(std::byte* bytes) const { ::operator delete[](bytes, std::align_val_t{ImageCodeAlignment}); }
};

// Requires the self-relative pointer `field` of a stored header that starts at `begin` and spans
// `size` bytes to be null or to name `bytes` bytes inside it, aligned for `T`, so placing the
// header neither reads nor writes outside it.
template<typename T>
void RequireInsideHeader(T* const& field, std::size_t bytes, std::uintptr_t begin, std::size_t size) {
    std::uintptr_t relative = 0;
    std::memcpy(&relative, &field, sizeof(relative));
    if (relative == 0) return;
    const auto target = reinterpret_cast<std::uintptr_t>(&field) + relative;
    require(target >= begin && target - begin <= size && bytes <= size - (target - begin), "shader image metadata is outside its header");
    require(target % alignof(T) == 0, "shader image metadata is misaligned");
}

} // namespace

ShaderSnapshot SnapshotOfShaderImage(std::span<const std::byte> image) {
    require(image.size() >= sizeof(Shader), "shader image is smaller than a shader header");
    Shader stored;
    std::memcpy(&stored, image.data(), sizeof(Shader));
    RequireShaderFields(stored);
    require(stored.code == nullptr, "shader image header was already placed at a code address");
    require(image.size() == static_cast<std::size_t>(stored.header_size) + stored.shader_size, "shader image size is not its header and code sizes");

    const std::size_t headerSize = stored.header_size;
    const std::size_t codeOffset = (headerSize + ImageCodeAlignment - 1u) & ~(ImageCodeAlignment - 1u);
    std::unique_ptr<std::byte[], AlignedFree> placed(static_cast<std::byte*>(::operator new[](codeOffset + stored.shader_size, std::align_val_t{ImageCodeAlignment})));
    std::memset(placed.get(), 0, codeOffset);
    std::memcpy(placed.get(), image.data(), headerSize);
    std::memcpy(placed.get() + codeOffset, image.data() + headerSize, stored.shader_size);

    auto* header = reinterpret_cast<Shader*>(placed.get());
    const auto begin = reinterpret_cast<std::uintptr_t>(placed.get());
    RequireInsideHeader(header->cx_registers, std::size_t{stored.num_cx_registers} * sizeof(ShaderRegister), begin, headerSize);
    RequireInsideHeader(header->sh_registers, std::size_t{stored.num_sh_registers} * sizeof(ShaderRegister), begin, headerSize);
    RequireInsideHeader(header->specials, sizeof(ShaderSpecialRegs), begin, headerSize);
    RequireInsideHeader(header->input_semantics, std::size_t{stored.num_input_semantics} * sizeof(ShaderSemantic), begin, headerSize);
    RequireInsideHeader(header->output_semantics, std::size_t{stored.num_output_semantics} * sizeof(ShaderSemantic), begin, headerSize);
    RequireInsideHeader(header->user_data, sizeof(ShaderUserData), begin, headerSize);
    if (header->user_data != nullptr) {
        std::uintptr_t relative = 0;
        std::memcpy(&relative, &header->user_data, sizeof(relative));
        const auto* userData = reinterpret_cast<const ShaderUserData*>(reinterpret_cast<std::uintptr_t>(&header->user_data) + relative);
        RequireInsideHeader(userData->direct_resource_offset, std::size_t{userData->direct_resource_count} * sizeof(std::uint16_t), begin, headerSize);
        for (std::size_t set = 0; set < 4; ++set) {
            RequireInsideHeader(userData->sharp_resource_offset[set], std::size_t{userData->sharp_resource_count[set]} * sizeof(ShaderSharp), begin, headerSize);
        }
    }

    const int placedResult = RelocateShader(header, placed.get() + codeOffset);
    require(placedResult == 0, "shader image program address could not be placed");
    Shader fields;
    std::memcpy(&fields, header, sizeof(Shader));
    auto snapshot = SnapshotOfPlacedShader(fields, header);
    snapshot.registeredState = DecodeRegistration(snapshot);
    return snapshot;
}

} // namespace AgcDriver::DriverDetail
