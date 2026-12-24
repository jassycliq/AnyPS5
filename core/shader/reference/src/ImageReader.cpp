#include "ShaderReference/ImageReader.hpp"
#include "ImageView.hpp"
#include <algorithm>
#include <cstring>

namespace ShaderReference {

namespace {

constexpr std::uint32_t LodSteps = 256;

}

struct ImageReader::Details {
    ImageView view;
};

ImageReader::ImageReader(const std::array<std::uint32_t, 8>& descriptor) : details(std::make_unique<Details>(ImageView(descriptor))) {}

ImageReader::~ImageReader() = default;

ImageReader::ImageReader(ImageReader&&) noexcept = default;

ImageReader& ImageReader::operator=(ImageReader&&) noexcept = default;

ImageState ImageReader::State() const {
    switch (details->view.State()) {
    case ViewState::Ready: return ImageState::Ready;
    case ViewState::Null: return ImageState::Null;
    default: return ImageState::Unknown;
    }
}

std::uint32_t ImageReader::Format() const { return details->view.Descriptor().format; }

std::uint32_t ImageReader::Components() const { return details->view.Format().fields.components; }

std::uint32_t ImageReader::ElementBytes() const { return details->view.Format().fields.bytes; }

bool ImageReader::Integer() const { return details->view.Format().Integer(); }

bool ImageReader::Compressed() const { return details->view.Descriptor().compressed; }

std::uint32_t ImageReader::Levels() const { return details->view.Levels(); }

std::uint32_t ImageReader::LargestLevel() const {
    const auto& image = details->view.Descriptor();
    const auto smallest = image.smallestLod / LodSteps;
    return std::min(smallest > image.firstLevel ? smallest - image.firstLevel : 0u, std::max(Levels(), 1u) - 1u);
}

ImageExtent ImageReader::Extent(std::uint32_t level) const {
    const auto extent = details->view.Extent(level);
    return {extent.width, extent.height, extent.slices};
}

std::optional<ImageElement> ImageReader::Find(std::uint32_t level, std::uint32_t x, std::uint32_t y, std::uint32_t slice) const {
    const auto place = details->view.Find(level, {x, y, slice, 0});
    return place ? std::optional(ImageElement{place->address, place->texel}) : std::nullopt;
}

std::array<std::uint32_t, 4> ImageReader::Decode(const std::byte* element, std::uint32_t texel) const {
    const auto& format = details->view.Format();
    ElementWords words{};
    std::memcpy(words.data(), element, format.fields.bytes);
    return DecodeTexel(format, words, texel, false).channels;
}

}
