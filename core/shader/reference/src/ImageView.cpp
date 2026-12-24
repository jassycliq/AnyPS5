#include "ImageView.hpp"
#include <algorithm>

namespace ShaderReference {

namespace {

constexpr std::uint32_t UnsetFormat = 0x1ff;
constexpr std::uint32_t AbsentLevel = 15;

std::uint32_t atLevel(std::uint32_t size, std::uint32_t level) { return std::max(size >> level, 1u); }

}

ImageView::ImageView(const ImageWords& words) : image(DecodeImageDescriptor(words)) { state = describe(); }

ViewState ImageView::describe() {
    if (image.kind == ImageKind::Null || image.kind == ImageKind::ReservedNull) return ViewState::Null;
    if (image.kind < ImageKind::Line) return ViewState::Reserved;
    if (image.format == 0 || image.format == UnsetFormat) return ViewState::NoFormat;
    const auto known = ImageTexelFormat(image.format);
    if (!known) return ViewState::UnknownFormat;
    format = *known;
    layout = SurfaceLayout(shapeOf(0));
    const bool pastChain = image.firstLevel >= image.chainLevels;
    ownSurface = pastChain && !layout.TailHolds(image.firstLevel);
    if (ownSurface) layout = SurfaceLayout(shapeOf(image.firstLevel));
    const auto last = std::min(image.lastLevel, pastChain ? image.firstLevel : image.chainLevels - 1u);
    levels = last < image.firstLevel ? 1u : last - image.firstLevel + 1u;
    return layout.Known() ? ViewState::Ready : ViewState::UnknownLayout;
}

SurfaceShape ImageView::shapeOf(std::uint32_t level) const {
    const auto edge = format.BlockEdge();
    SurfaceShape shape;
    shape.swizzleMode = image.swizzleMode;
    shape.volume = image.kind == ImageKind::Volume;
    shape.elementBytes = format.fields.bytes;
    shape.samplesLog2 = image.samplesLog2;
    shape.width = (atLevel(image.width, level) + edge - 1u) / edge;
    shape.height = image.IsLine() ? 1u : (atLevel(image.height, level) + edge - 1u) / edge;
    shape.levels = level == 0 ? image.chainLevels : 1u;
    shape.linearPitch = image.kind == ImageKind::Plane && edge == 1u ? image.lastSlice + 1u : 0u;
    return shape;
}

LevelExtent ImageView::Extent(std::uint32_t mip) const {
    const auto level = image.firstLevel + mip;
    if (mip >= levels || level >= AbsentLevel) return {};
    const auto slices = image.kind == ImageKind::Volume ? atLevel(image.lastSlice + 1u, level) : !image.HasSlices() ? 1u : image.lastSlice >= image.firstSlice ? image.lastSlice - image.firstSlice + 1u : 0u;
    return {atLevel(image.width, level), image.IsLine() ? 1u : atLevel(image.height, level), slices};
}

TexelPlace ImageView::At(std::uint32_t mip, const TexelPosition& position) const {
    const auto edge = format.BlockEdge();
    const auto slice = position.slice + (image.HasSlices() ? image.firstSlice : 0u);
    const auto level = ownSurface ? 0u : image.firstLevel + mip;
    return {layout.Address(image.base, level, position.x / edge, position.y / edge, slice, image.HasSamples() ? position.sample : 0u), (position.y % edge) * edge + position.x % edge};
}

std::optional<TexelPlace> ImageView::Find(std::uint32_t mip, TexelPosition position) const {
    if (image.IsLine()) position.y = 0;
    const auto extent = Extent(mip);
    if (position.x >= extent.width || position.y >= extent.height || position.slice >= extent.slices) return std::nullopt;
    return At(mip, position);
}

std::size_t ImageViews::Hash::operator()(const ImageWords& words) const {
    std::uint64_t value = 0xcbf29ce484222325ull;
    for (const auto word : words) value = (value ^ word) * 0x100000001b3ull;
    return static_cast<std::size_t>(value ^ (value >> 32u));
}

const ImageView& ImageViews::At(const ImageWords& words) {
    const auto found = views.find(words);
    return found != views.end() ? found->second : views.emplace(words, ImageView(words)).first->second;
}

}
