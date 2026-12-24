#ifndef CORE_SHADER_REFERENCE_SRC_IMAGEVIEW_HPP
#define CORE_SHADER_REFERENCE_SRC_IMAGEVIEW_HPP

#include "ImageDescriptor.hpp"
#include "SurfaceLayout.hpp"
#include "TexelFormat.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <unordered_map>

namespace ShaderReference {

enum class ViewState : std::uint8_t { Ready, Null, Reserved, NoFormat, UnknownFormat, UnknownLayout };

struct TexelPosition {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t slice = 0;
    std::uint32_t sample = 0;
};

struct TexelPlace {
    std::uint64_t address = 0;
    std::uint32_t texel = 0;
};

struct LevelExtent {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t slices = 0;
};

class ImageView {
public:
    explicit ImageView(const ImageWords& words);

    [[nodiscard]] ViewState State() const { return state; }
    [[nodiscard]] const ImageDescriptor& Descriptor() const { return image; }
    [[nodiscard]] const TexelFormat& Format() const { return format; }
    [[nodiscard]] std::uint32_t Levels() const { return levels; }
    [[nodiscard]] std::uint32_t Samples() const { return 1u << image.samplesLog2; }
    [[nodiscard]] LevelExtent Extent(std::uint32_t mip) const;
    [[nodiscard]] TexelPlace At(std::uint32_t mip, const TexelPosition& position) const;
    [[nodiscard]] std::optional<TexelPlace> Find(std::uint32_t mip, TexelPosition position) const;

private:
    [[nodiscard]] ViewState describe();
    [[nodiscard]] SurfaceShape shapeOf(std::uint32_t level) const;

    ImageDescriptor image;
    TexelFormat format;
    SurfaceLayout layout;
    std::uint32_t levels = 0;
    bool ownSurface = false;
    ViewState state = ViewState::Null;
};

class ImageViews {
public:
    [[nodiscard]] const ImageView& At(const ImageWords& words);

private:
    struct Hash {
        std::size_t operator()(const ImageWords& words) const;
    };

    std::unordered_map<ImageWords, ImageView, Hash> views;
};

}

#endif
