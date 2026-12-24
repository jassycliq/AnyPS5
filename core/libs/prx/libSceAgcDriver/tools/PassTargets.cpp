#include "PassTargets.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureSwizzleEquations.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureTiling.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <optional>
#include <string_view>

namespace AgcDriver {

namespace {

using RegisterMap = std::map<std::uint32_t, std::uint32_t>;

constexpr std::uint32_t PanelWidth = 1280;
constexpr std::uint32_t PanelGap = 8;
constexpr std::uint32_t DccEnabled = 1u << 28u;
constexpr std::uint32_t HtileEnabled = 1u << 29u;
constexpr std::uint64_t DccKeyedBytes = 256;
constexpr std::uint32_t HtileBlockWidth = 1024;
constexpr std::uint32_t HtileBlockHeight = 512;
constexpr std::uint64_t HtileBlockBytes = 32 * 1024;

std::uint32_t valueOf(const RegisterMap& registers, std::uint32_t offset) {
    const auto found = registers.find(offset);
    return found == registers.end() ? 0u : found->second;
}

std::uint64_t addressOf(const RegisterMap& registers, std::uint32_t low, std::uint32_t high) {
    return (static_cast<std::uint64_t>(valueOf(registers, high) & 0xffu) << 40u) | (static_cast<std::uint64_t>(valueOf(registers, low)) << 8u);
}

std::string_view nameOf(ChannelKind kind) {
    switch (kind) {
    case ChannelKind::Unorm: return "unorm";
    case ChannelKind::Snorm: return "snorm";
    case ChannelKind::Uint: return "uint";
    case ChannelKind::Sint: return "sint";
    case ChannelKind::Srgb: return "srgb";
    case ChannelKind::Float: return "float";
    }
    return "unknown";
}

TexelFormat describe(ChannelKind kind, std::vector<std::uint8_t> channelBits) {
    TexelFormat format;
    format.kind = kind;
    std::uint32_t bits = 0;
    for (const auto channel : channelBits) {
        format.name += (bits == 0 ? "" : "_") + std::to_string(channel);
        bits += channel;
    }
    format.name += " " + std::string(nameOf(kind));
    format.bytes = bits / 8u;
    format.channelBits = std::move(channelBits);
    return format;
}

std::optional<TexelFormat> colorFormat(std::uint32_t format, std::uint32_t number) {
    static const std::map<std::uint32_t, std::vector<std::uint8_t>> layouts{
        {1, {8}}, {2, {16}}, {3, {8, 8}}, {4, {32}}, {5, {16, 16}}, {6, {11, 11, 10}}, {7, {10, 11, 11}}, {8, {2, 10, 10, 10}}, {9, {10, 10, 10, 2}}, {10, {8, 8, 8, 8}},
        {11, {32, 32}}, {12, {16, 16, 16, 16}}, {14, {32, 32, 32, 32}}, {16, {5, 6, 5}}, {17, {5, 5, 5, 1}}, {18, {1, 5, 5, 5}}, {19, {4, 4, 4, 4}},
    };
    static const std::map<std::uint32_t, ChannelKind> kinds{{0, ChannelKind::Unorm}, {1, ChannelKind::Snorm}, {4, ChannelKind::Uint}, {5, ChannelKind::Sint}, {6, ChannelKind::Srgb}, {7, ChannelKind::Float}};
    const auto layout = layouts.find(format);
    const auto kind = kinds.find(number);
    if (layout == layouts.end() || kind == kinds.end()) return std::nullopt;
    if (kind->second == ChannelKind::Float && std::ranges::min(layout->second) < 10) return std::nullopt;
    return describe(kind->second, layout->second);
}

std::uint32_t sliceSwizzle(Graphics::ColorTileMode mode, std::uint32_t elementBytes, std::uint32_t slice) {
    const auto* const equation = Graphics::ColorTileModeIsXor(mode) ? Graphics::FindTextureSwizzleEquation(static_cast<std::uint32_t>(mode), elementBytes) : nullptr;
    if (equation == nullptr) return 0;
    std::uint32_t swizzle = 0;
    for (std::uint32_t bit = 0; bit < equation->bits.size(); ++bit) swizzle ^= (static_cast<std::uint32_t>(std::popcount(equation->bits[bit] & (slice << 24u))) & 1u) << bit;
    return swizzle;
}

struct SurfaceView {
    std::string name;
    TexelFormat format;
    std::uint32_t componentSwap = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t levels = 1;
    std::uint32_t level = 0;
    std::uint32_t slice = 0;
    std::uint64_t base = 0;
    Graphics::ColorTileMode mode = Graphics::ColorTileMode::Linear;
};

std::vector<Graphics::TileMipLayout> levelsOf(const SurfaceView& view) {
    return Graphics::ComputeElementMipLayout(Graphics::ColorTextureTileMode(view.mode), view.format.bytes, view.width, view.height, view.levels);
}

std::uint64_t dccBytes(const SurfaceView& view) {
    return (view.slice + 1u) * Graphics::ComputeSurfaceSize(levelsOf(view), 1) / DccKeyedBytes;
}

std::uint64_t htileBytes(const SurfaceView& view) {
    const auto blocks = static_cast<std::uint64_t>((view.width + HtileBlockWidth - 1u) / HtileBlockWidth) * ((view.height + HtileBlockHeight - 1u) / HtileBlockHeight);
    return (view.slice + 1u) * (blocks + view.levels - 1u) * HtileBlockBytes;
}

TargetSurface place(const SurfaceView& view) {
    const auto mips = levelsOf(view);
    const auto& mip = mips.at(view.level);
    if (mip.tail) throw std::runtime_error("its level lies in the packed mip tail");
    const auto swizzle = Graphics::ColorTileModeIsXor(view.mode) ? static_cast<std::uint32_t>(view.base & (Graphics::ColorTileModeBlockBytes(view.mode) - 1u)) : 0u;
    const auto address = view.base - swizzle + view.slice * Graphics::ComputeSurfaceSize(mips, 1) + mip.tiledOffset;
    return {view.name, view.format, view.componentSwap, mip.width, mip.height, address, Graphics::ColorTargetLayout(mip.width, mip.height, view.mode, view.format.bytes, swizzle ^ sliceSwizzle(view.mode, view.format.bytes, view.slice))};
}

SurfaceView colorView(const RegisterMap& registers, std::uint32_t slot) {
    const auto stride = slot * 0xfu;
    const auto info = valueOf(registers, 0x31cu + stride);
    const auto format = colorFormat((info >> 2u) & 0x1fu, (info >> 8u) & 7u);
    if (!format) throw std::runtime_error("format " + std::to_string((info >> 2u) & 0x1fu) + " with number type " + std::to_string((info >> 8u) & 7u) + " is not decoded");
    const auto attributes = valueOf(registers, 0x31du + stride);
    if (((attributes >> 15u) & 3u) != 0) throw std::runtime_error("it is multisampled");
    const auto extent = valueOf(registers, 0x3b0u + slot);
    const auto layout = valueOf(registers, 0x3b8u + slot);
    if (((layout >> 24u) & 3u) == 2u) throw std::runtime_error("it is a 3D surface");
    const auto view = valueOf(registers, 0x31bu + stride);
    SurfaceView result;
    result.name = "color" + std::to_string(slot);
    result.format = *format;
    result.componentSwap = (info >> 11u) & 3u;
    result.width = ((extent >> 14u) & 0x3fffu) + 1u;
    result.height = (extent & 0x3fffu) + 1u;
    result.levels = (extent >> 28u) + 1u;
    result.level = (view >> 26u) & 0xfu;
    result.slice = view & 0x1fffu;
    result.base = addressOf(registers, 0x318u + stride, 0x390u + slot);
    result.mode = Graphics::DecodeColorTileMode(layout);
    return result;
}

SurfaceView depthView(const RegisterMap& registers, bool stencil) {
    const auto info = valueOf(registers, 0x010u);
    if (((info >> 2u) & 3u) != 0) throw std::runtime_error("it is multisampled");
    if (((info >> 4u) & 0x1fu) != static_cast<std::uint32_t>(Graphics::ColorTileMode::Z64KBX)) throw std::runtime_error("swizzle mode " + std::to_string((info >> 4u) & 0x1fu) + " is not decoded");
    const auto extent = valueOf(registers, 0x007u);
    const auto view = valueOf(registers, 0x002u);
    SurfaceView result;
    result.name = stencil ? "stencil" : "depth";
    result.format = stencil ? describe(ChannelKind::Uint, {8}) : (info & 3u) == 1u ? describe(ChannelKind::Unorm, {16}) : describe(ChannelKind::Float, {32});
    result.width = (extent & 0x3fffu) + 1u;
    result.height = ((extent >> 16u) & 0x3fffu) + 1u;
    result.levels = ((info >> 16u) & 0xfu) + 1u;
    result.level = result.levels == 1u ? 0u : (view >> 26u) & 0xfu;
    result.slice = view & 0x1fffu;
    result.base = stencil ? addressOf(registers, 0x013u, 0x01bu) : addressOf(registers, 0x012u, 0x01au);
    result.mode = Graphics::ColorTileMode::Z64KBX;
    return result;
}

std::int64_t ordered(ChannelKind kind, std::uint32_t bits, std::uint32_t code) {
    if (kind == ChannelKind::Unorm || kind == ChannelKind::Uint || kind == ChannelKind::Srgb) return code;
    if (kind == ChannelKind::Float && bits < 16) return code;
    const auto sign = 1ull << (bits - 1u);
    if (kind == ChannelKind::Float) return (code & sign) != 0 ? -static_cast<std::int64_t>(code & (sign - 1u)) : static_cast<std::int64_t>(code);
    return (code & sign) != 0 ? static_cast<std::int64_t>(code) - static_cast<std::int64_t>(2u * sign) : static_cast<std::int64_t>(code);
}

struct FloatShape {
    std::uint32_t mantissa;
    std::uint32_t exponent;
};

FloatShape shapeOf(std::uint32_t bits) {
    if (bits == 32) return {23, 8};
    if (bits == 16) return {10, 5};
    return {bits - 5u, 5};
}

bool notNumber(std::uint32_t bits, std::uint32_t code) {
    const auto shape = shapeOf(bits);
    const auto exponent = (code >> shape.mantissa) & ((1u << shape.exponent) - 1u);
    return exponent == (1u << shape.exponent) - 1u && (code & ((1u << shape.mantissa) - 1u)) != 0;
}

double floatValue(std::uint32_t bits, std::uint32_t code) {
    if (bits == 32) return std::bit_cast<float>(code);
    const auto shape = shapeOf(bits);
    const auto fraction = static_cast<double>(code & ((1u << shape.mantissa) - 1u));
    const auto exponent = static_cast<int>((code >> shape.mantissa) & 31u);
    const auto sign = bits == 16 && (code & 0x8000u) != 0 ? -1.0 : 1.0;
    if (exponent == 31) return fraction != 0 ? std::nan("") : sign * HUGE_VAL;
    const auto scaled = exponent == 0 ? fraction : fraction + static_cast<double>(1u << shape.mantissa);
    return sign * std::ldexp(scaled, std::max(exponent, 1) - 15 - static_cast<int>(shape.mantissa));
}

double valueAs(ChannelKind kind, std::uint32_t bits, std::uint32_t code) {
    const auto most = static_cast<double>((1ull << bits) - 1u);
    switch (kind) {
    case ChannelKind::Unorm:
    case ChannelKind::Srgb: return code / most;
    case ChannelKind::Snorm: return std::max(-1.0, static_cast<double>(ordered(kind, bits, code)) / static_cast<double>((1ull << (bits - 1u)) - 1u));
    case ChannelKind::Float: return floatValue(bits, code);
    default: return static_cast<double>(ordered(kind, bits, code));
    }
}

void count(StepCounts& counts, std::uint64_t steps) {
    ++counts[static_cast<std::size_t>(std::ranges::lower_bound(StepLimits, steps) - StepLimits.begin())];
}

struct TexelReader {
    explicit TexelReader(const TexelFormat& format) : bytes(format.bytes) {
        std::uint32_t at = 0;
        for (const auto bits : format.channelBits) {
            shifts.push_back(at);
            at += bits;
        }
    }

    std::array<std::uint64_t, 2> Load(const std::byte* texel) const {
        std::array<std::uint64_t, 2> words{};
        std::memcpy(words.data(), texel, bytes);
        return words;
    }

    std::uint32_t Code(const std::array<std::uint64_t, 2>& words, std::size_t channel, std::uint32_t bits) const {
        return static_cast<std::uint32_t>((words[shifts[channel] / 64u] >> (shifts[channel] % 64u)) & ((1ull << bits) - 1u));
    }

    std::uint32_t bytes;
    std::vector<std::uint32_t> shifts;
};

std::array<std::size_t, 3> colorOrder(std::size_t channels, std::uint32_t swap) {
    if (channels < 3) return {0, channels - 1, channels - 1};
    if (channels == 3) return swap == 0 ? std::array<std::size_t, 3>{0, 1, 2} : std::array<std::size_t, 3>{2, 1, 0};
    switch (swap) {
    case 1: return {2, 1, 0};
    case 2: return {3, 2, 1};
    case 3: return {1, 2, 3};
    default: return {0, 1, 2};
    }
}

std::byte shade(double value) {
    return static_cast<std::byte>(static_cast<int>(std::lround(std::clamp(value, 0.0, 1.0) * 255.0)));
}

struct Exposure {
    double low = 0.0;
    double high = 1.0;
    bool encode = false;

    std::byte Shade(double value) const {
        if (std::isnan(value)) return std::byte{0xff};
        const auto scaled = std::clamp((value - low) / (high - low), 0.0, 1.0);
        return shade(!encode ? scaled : scaled <= 0.0031308 ? 12.92 * scaled : 1.055 * std::pow(scaled, 1.0 / 2.4) - 0.055);
    }
};

Exposure exposureOf(const TargetSurface& surface, const Graphics::ColorAxisOffsets& axes, std::span<const std::byte> bytes, std::uint32_t stride) {
    const auto& format = surface.format;
    if (format.kind == ChannelKind::Unorm || format.kind == ChannelKind::Srgb) return {};
    if (format.kind == ChannelKind::Snorm) return {-1.0, 1.0, false};
    const TexelReader reader(format);
    const auto channels = std::min<std::size_t>(format.channelBits.size(), 3);
    std::vector<double> values;
    for (std::uint32_t y = 0; y < surface.height; y += stride) {
        for (std::uint32_t x = 0; x < surface.width; x += stride) {
            const auto words = reader.Load(bytes.data() + axes.Offset(x, y));
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const auto value = valueAs(format.kind, format.channelBits[channel], reader.Code(words, channel, format.channelBits[channel]));
                if (std::isfinite(value)) values.push_back(value);
            }
        }
    }
    if (values.empty()) return {};
    const auto at = [&](double share) {
        const auto position = values.begin() + static_cast<std::ptrdiff_t>(share * static_cast<double>(values.size() - 1));
        std::ranges::nth_element(values, position);
        return *position;
    };
    const auto low = surface.name == "depth" ? at(0.0) : std::min(at(0.0), 0.0);
    const auto high = at(0.995);
    return {low, high > low ? high : low + 1.0, format.kind == ChannelKind::Float && surface.name != "depth"};
}

void drawPreview(const TargetSurface& surface, const Graphics::ColorAxisOffsets& axes, std::span<const std::byte> reference, std::span<const std::byte> tested, std::span<const std::uint64_t> steps, std::uint32_t stride, SurfacePreview& preview) {
    const auto panelWidth = (surface.width + stride - 1u) / stride;
    const auto panelHeight = (surface.height + stride - 1u) / stride;
    preview.width = 3u * panelWidth + 2u * PanelGap;
    preview.height = panelHeight;
    preview.pixels.assign(static_cast<std::size_t>(preview.width) * preview.height * 4u, std::byte{0x40});
    const TexelReader reader(surface.format);
    const auto order = colorOrder(surface.format.channelBits.size(), surface.componentSwap);
    const auto exposure = exposureOf(surface, axes, reference, stride);
    const auto put = [&](std::uint32_t x, std::uint32_t y, const std::array<std::byte, 3>& color) {
        auto* const pixel = preview.pixels.data() + (static_cast<std::size_t>(y) * preview.width + x) * 4u;
        pixel[0] = color[2];
        pixel[1] = color[1];
        pixel[2] = color[0];
    };
    const auto color = [&](std::span<const std::byte> bytes, std::size_t offset) {
        const auto words = reader.Load(bytes.data() + offset);
        std::array<std::byte, 3> result;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto bits = surface.format.channelBits[order[channel]];
            result[channel] = exposure.Shade(valueAs(surface.format.kind, bits, reader.Code(words, order[channel], bits)));
        }
        return result;
    };
    for (std::uint32_t y = 0; y < panelHeight; ++y) {
        for (std::uint32_t x = 0; x < panelWidth; ++x) {
            const auto offset = axes.Offset(x * stride, y * stride);
            put(x, y, color(reference, offset));
            put(panelWidth + PanelGap + x, y, color(tested, offset));
            const auto most = steps[static_cast<std::size_t>(y) * panelWidth + x];
            const auto level = most == 0 ? std::byte{0} : shade(0.25 + 0.75 * std::min(1.0, std::log2(static_cast<double>(most)) / 16.0));
            put(2u * (panelWidth + PanelGap) + x, y, {level, level, level});
        }
    }
}

std::uint64_t apart(std::int64_t first, std::int64_t second) {
    return static_cast<std::uint64_t>(first > second ? first - second : second - first);
}

}

std::function<std::array<float, 4>(const std::byte* texel)> TexelDecoder(const TexelFormat& format) {
    return [format, reader = TexelReader(format)](const std::byte* texel) {
        const auto words = reader.Load(texel);
        std::array<float, 4> values{};
        for (std::size_t channel = 0; channel < format.channelBits.size(); ++channel) values[channel] = static_cast<float>(valueAs(format.kind, format.channelBits[channel], reader.Code(words, channel, format.channelBits[channel])));
        return values;
    };
}

BoundTargets DecodeTargets(std::span<const std::pair<std::uint32_t, std::uint32_t>> registers) {
    const RegisterMap known(registers.begin(), registers.end());
    BoundTargets result;
    const auto add = [&](const std::string& name, const auto& decode, const auto& metadata) {
        try {
            const auto view = decode();
            metadata(view);
            result.surfaces.push_back(place(view));
        } catch (const std::exception& error) {
            result.skipped.push_back(name + ": " + error.what());
        }
    };
    for (std::uint32_t slot = 0; slot < 8; ++slot) {
        const auto info = valueOf(known, 0x31cu + slot * 0xfu);
        if (((info >> 2u) & 0x1fu) == 0) continue;
        add("color" + std::to_string(slot), [&] { return colorView(known, slot); }, [&](const SurfaceView& view) {
            if ((info & DccEnabled) != 0) result.metadata.push_back({view.name + " dcc", addressOf(known, 0x325u + slot * 0xfu, 0x3a8u + slot), dccBytes(view)});
        });
    }
    if ((valueOf(known, 0x010u) & 3u) != 0) {
        add("depth", [&] { return depthView(known, false); }, [&](const SurfaceView& view) {
            if ((valueOf(known, 0x010u) & HtileEnabled) != 0) result.metadata.push_back({"htile", addressOf(known, 0x005u, 0x01eu), htileBytes(view)});
        });
    }
    if ((valueOf(known, 0x011u) & 1u) != 0) add("stencil", [&] { return depthView(known, true); }, [](const SurfaceView&) {});
    return result;
}

TexelDifference CompareSurface(const TargetSurface& surface, std::span<const std::byte> reference, std::span<const std::byte> tested, SurfacePreview* preview) {
    const auto& format = surface.format;
    const auto axes = surface.layout.AxisOffsets();
    const TexelReader reader(format);
    const auto stride = (surface.width + PanelWidth - 1u) / PanelWidth;
    const auto panelWidth = (surface.width + stride - 1u) / stride;
    std::vector<std::uint64_t> shown(preview == nullptr ? 0 : static_cast<std::size_t>(panelWidth) * ((surface.height + stride - 1u) / stride));
    TexelDifference result;
    result.texels = static_cast<std::uint64_t>(surface.width) * surface.height;
    double squares = 0.0;
    std::uint64_t compared = 0;
    for (std::uint32_t y = 0; y < surface.height; ++y) {
        for (std::uint32_t x = 0; x < surface.width; ++x) {
            const auto offset = axes.Offset(x, y);
            if (std::memcmp(reference.data() + offset, tested.data() + offset, format.bytes) == 0) {
                compared += format.channelBits.size();
                continue;
            }
            const auto expected = reader.Load(reference.data() + offset);
            const auto found = reader.Load(tested.data() + offset);
            std::uint64_t most = 0;
            for (std::size_t channel = 0; channel < format.channelBits.size(); ++channel) {
                const auto bits = format.channelBits[channel];
                const auto expectedCode = reader.Code(expected, channel, bits);
                const auto foundCode = reader.Code(found, channel, bits);
                if (format.kind == ChannelKind::Float && (notNumber(bits, expectedCode) || notNumber(bits, foundCode))) {
                    if (notNumber(bits, expectedCode) != notNumber(bits, foundCode)) {
                        ++result.notNumbers;
                        most = std::max(most, StepLimits.back() + 1);
                    }
                    continue;
                }
                most = std::max(most, apart(ordered(format.kind, bits, expectedCode), ordered(format.kind, bits, foundCode)));
                const auto difference = std::abs(valueAs(format.kind, bits, expectedCode) - valueAs(format.kind, bits, foundCode));
                if (!std::isfinite(difference)) continue;
                result.mostValue = std::max(result.mostValue, difference);
                squares += difference * difference;
                ++compared;
            }
            if (most == 0) continue;
            if (result.different == 0) result.bounds = {x, y, x, y};
            result.bounds = {std::min(result.bounds[0], x), std::min(result.bounds[1], y), std::max(result.bounds[2], x), std::max(result.bounds[3], y)};
            ++result.different;
            result.mostSteps = std::max(result.mostSteps, most);
            count(result.steps, most);
            if (preview != nullptr) {
                auto& seen = shown[static_cast<std::size_t>(y / stride) * panelWidth + x / stride];
                seen = std::max(seen, most);
            }
        }
    }
    result.rootMeanSquare = compared == 0 ? 0.0 : std::sqrt(squares / static_cast<double>(compared));
    if (preview != nullptr) drawPreview(surface, axes, reference, tested, shown, stride, *preview);
    return result;
}

void CompareWords(std::span<const std::byte> reference, std::span<const std::byte> tested, WordDifference& difference) {
    const auto bytes = std::min(reference.size(), tested.size());
    difference.bytes += bytes;
    for (std::size_t at = 0; at < bytes; at += sizeof(std::uint32_t)) {
        std::uint32_t expected = 0;
        std::uint32_t found = 0;
        const auto size = std::min(sizeof(expected), bytes - at);
        std::memcpy(&expected, reference.data() + at, size);
        std::memcpy(&found, tested.data() + at, size);
        if (expected == found) continue;
        ++difference.differentWords;
        count(difference.readings[0].steps, notNumber(32, expected) || notNumber(32, found) ? StepLimits.back() + 1 : apart(ordered(ChannelKind::Float, 32, expected), ordered(ChannelKind::Float, 32, found)));
        for (std::uint32_t shift = 0; shift < 32; shift += 16) {
            const auto first = (expected >> shift) & 0xffffu;
            const auto second = (found >> shift) & 0xffffu;
            if (first != second) count(difference.readings[1].steps, notNumber(16, first) || notNumber(16, second) ? StepLimits.back() + 1 : apart(ordered(ChannelKind::Float, 16, first), ordered(ChannelKind::Float, 16, second)));
        }
        for (std::uint32_t shift = 0; shift < 32; shift += 8) {
            const auto first = (expected >> shift) & 0xffu;
            const auto second = (found >> shift) & 0xffu;
            if (first == second) continue;
            ++difference.differentBytes;
            count(difference.readings[2].steps, apart(first, second));
        }
    }
}

}
