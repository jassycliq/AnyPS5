#ifndef CORE_SHADER_REFERENCE_INCLUDE_SHADERREFERENCE_IMAGEREADER_HPP
#define CORE_SHADER_REFERENCE_INCLUDE_SHADERREFERENCE_IMAGEREADER_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace ShaderReference {

enum class ImageState : std::uint8_t { Ready, Null, Unknown };

struct ImageExtent {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t slices = 0;
};

struct ImageElement {
    std::uint64_t address = 0;
    std::uint32_t texel = 0;
};

class ImageReader {
public:
    explicit ImageReader(const std::array<std::uint32_t, 8>& descriptor);
    ~ImageReader();
    ImageReader(ImageReader&&) noexcept;
    ImageReader& operator=(ImageReader&&) noexcept;

    [[nodiscard]] ImageState State() const;
    [[nodiscard]] std::uint32_t Format() const;
    [[nodiscard]] std::uint32_t Components() const;
    [[nodiscard]] std::uint32_t ElementBytes() const;
    [[nodiscard]] bool Integer() const;
    [[nodiscard]] bool Compressed() const;
    [[nodiscard]] std::uint32_t Levels() const;
    [[nodiscard]] std::uint32_t LargestLevel() const;
    [[nodiscard]] ImageExtent Extent(std::uint32_t level) const;
    [[nodiscard]] std::optional<ImageElement> Find(std::uint32_t level, std::uint32_t x, std::uint32_t y, std::uint32_t slice) const;
    [[nodiscard]] std::array<std::uint32_t, 4> Decode(const std::byte* element, std::uint32_t texel) const;

private:
    struct Details;

    std::unique_ptr<Details> details;
};

}

#endif
