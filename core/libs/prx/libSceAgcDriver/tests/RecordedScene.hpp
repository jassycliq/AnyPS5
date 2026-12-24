#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TESTS_RECORDEDSCENE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TESTS_RECORDEDSCENE_HPP

#include "PassRecordFixture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include <cstring>

namespace AgcDriver::RecordTests {

inline constexpr std::uint32_t Width = 256;
inline constexpr std::uint32_t Height = 144;
inline constexpr std::uint32_t FloatFormat = 22;
inline constexpr std::uint32_t ColorSurface2D = 0x09000000u;

struct SceneLayout {
    std::uint64_t base;
    std::uint64_t lights;
    std::uint64_t shade;
    std::uint64_t color;
    std::uint64_t sums;

    static constexpr std::size_t Bytes = 1024 * 1024;

    template <class Value>
    void Store(std::span<std::byte> memory, std::uint64_t address, const Value& value) const {
        std::memcpy(memory.data() + (address - base), &value, sizeof(value));
    }
};

template <class Value>
void StoreImage(const SceneLayout& layout, std::span<std::byte> memory, const Value& value) {
    for (std::uint32_t y = 0; y < Height; ++y) {
        for (std::uint32_t x = 0; x < Width; ++x) layout.Store(memory, layout.shade + (static_cast<std::uint64_t>(y) * Width + x) * 4u, value(x, y));
    }
}

template <class Value>
void StoreTarget(const SceneLayout& layout, std::span<std::byte> memory, const Value& value) {
    const auto axes = Graphics::ColorTargetLayout(Width, Height, Graphics::ColorTileMode::RenderTarget, 4).AxisOffsets();
    for (std::uint32_t y = 0; y < Height; ++y) {
        for (std::uint32_t x = 0; x < Width; ++x) layout.Store(memory, layout.color + axes.Offset(x, y), value(x, y));
    }
}

inline std::array<std::uint32_t, 8> ImageAt(std::uint64_t address) {
    const auto width = Width - 1u;
    return {static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>(address >> 40u) | (FloatFormat << 20u) | (width << 30u), (width >> 2u) | ((Height - 1u) << 14u), 0xfacu | (9u << 28u), 0, 0, 0, 0};
}

template <class Words>
std::string NumberList(const Words& words) {
    std::string text;
    for (const auto word : words) text += (text.empty() ? "" : ",") + std::to_string(word);
    return text;
}

inline std::string BufferAt(std::uint64_t address, std::uint32_t bytes, std::uint32_t access) {
    return "[" + NumberList(std::array<std::uint64_t, 4>{address & 0xffffffffu, address >> 32u, bytes, 0}) + "," + std::to_string(access) + ",0,0]";
}

inline std::string ProgramFields(const std::string& stage, const std::string& hash) {
    return ",\"work\":1,\"skipped\":0,\"programs\":[{\"stage\":\"" + stage + "\",\"address\":4096,\"uses\":1,\"hash\":\"" + hash + "\",\"bytes\":16}]";
}

inline std::string WorkLine(const std::string& pass, const std::string& stage, const std::string& hash) {
    return "{\"pass\":\"" + pass + "\",\"offset\":" + pass.substr(pass.rfind('.') + 1) + ",\"programs\":{\"" + stage + "\":\"" + hash + "\"},\"sets\":[\"" + hash + "\"]" + (stage == "pixel" ? ",\"draw\":[3,1,0,0]" : "") + "}";
}

inline std::string TargetFields(std::uint64_t address) {
    const auto size = (Height - 1u) | ((Width - 1u) << 14u);
    const auto layout = (static_cast<std::uint32_t>(Graphics::ColorTileMode::RenderTarget) << 14u) | ColorSurface2D;
    return ",\"targets\":[[792," + std::to_string(static_cast<std::uint32_t>(address >> 8u)) + "],[795,0],[796," + std::to_string((4u << 2u) | (7u << 8u)) + "],[797,0],[912," + std::to_string(address >> 40u) + "],[944," + std::to_string(size) + "],[952," + std::to_string(layout) + "]]";
}

}

#endif
