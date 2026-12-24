#include "ComparisonReport.hpp"
#include "prx/libSceAgcDriver/Execution/include/FrameDumpIo.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <span>
#include <stdexcept>

namespace AgcDriver {

namespace {

constexpr std::size_t ListedPrograms = 8;
constexpr std::uint32_t PictureWidth = 960;
constexpr std::uint32_t PictureGap = 8;
constexpr double ExposedShare = 0.995;

float exposureOf(const std::array<GridTexels, 2>& sides) {
    std::vector<float> values;
    for (const auto& side : sides) {
        for (const auto& texel : side) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                if (std::isfinite(texel[channel])) values.push_back(std::abs(texel[channel]));
            }
        }
    }
    if (values.empty()) return 1.0f;
    const auto bright = values.begin() + static_cast<std::ptrdiff_t>(ExposedShare * static_cast<double>(values.size() - 1));
    std::ranges::nth_element(values, bright);
    return *bright > 0.0f ? *bright : 1.0f;
}

std::byte shadeOf(float value) {
    return std::isfinite(value) ? static_cast<std::byte>(std::lround(255.0f * std::sqrt(std::min(std::abs(value), 1.0f)))) : std::byte{0xff};
}

}

std::string JsonQuoted(std::string_view text) {
    std::string result = "\"";
    for (const auto letter : text) {
        if (letter == '"' || letter == '\\') result += '\\';
        result += letter;
    }
    return result + "\"";
}

std::string JsonReal(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.4g", value);
    return text;
}

std::string JsonCounts(std::initializer_list<std::uint64_t> values) {
    return JsonList(values, [](std::uint64_t value) { return std::to_string(value); });
}

std::string JsonPrograms(const std::set<std::string>& programs) {
    const auto shown = std::next(programs.begin(), static_cast<std::ptrdiff_t>(std::min(programs.size(), ListedPrograms)));
    return "\"program_count\":" + std::to_string(programs.size()) + ",\"programs\":" + JsonList(std::vector<std::string>(programs.begin(), shown), JsonQuoted);
}

std::string JsonState(const SlotState& state) {
    if (state.null) return "null";
    std::string text = "{\"address\":" + std::to_string(state.address);
    if (state.format.empty()) text += ",\"bytes\":" + std::to_string(state.bytes);
    else text += ",\"size\":" + JsonCounts({state.size[0], state.size[1], state.size[2]}) + ",\"format\":" + JsonQuoted(state.format);
    if (state.surface != nullptr) {
        const auto& surface = *state.surface;
        text += ",\"mean\":" + JsonList(std::span(surface.mean).first(surface.channels), JsonReal);
        text += ",\"zeros\":" + JsonReal(surface.zeros) + ",\"not_numbers\":" + JsonReal(surface.notNumbers) + ",\"flat_blocks\":" + JsonCounts({surface.flatBlocks, surface.blocks});
    } else if (state.words != nullptr) {
        text += ",\"words\":" + std::to_string(state.words->words) + ",\"zeros\":" + std::to_string(state.words->zeros) + ",\"not_numbers\":" + std::to_string(state.words->notNumbers);
    }
    return text + "}";
}

GridSize PictureSize(const SlotState& state) {
    const auto columns = std::min(state.size[0], PictureWidth);
    return {columns, std::max(1u, static_cast<std::uint32_t>(static_cast<std::uint64_t>(state.size[1]) * columns / state.size[0]))};
}

void WriteSideBySide(const std::filesystem::path& path, const GridSize& size, std::uint32_t channels, const std::array<GridTexels, 2>& sides) {
    const auto brightest = exposureOf(sides);
    const auto width = 2u * size.columns + PictureGap;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * size.rows * 4u, std::byte{0x40});
    for (std::size_t side = 0; side < sides.size(); ++side) {
        for (std::size_t at = 0; at < sides[side].size(); ++at) {
            auto* const pixel = pixels.data() + (at / size.columns * width + side * (size.columns + PictureGap) + at % size.columns) * 4u;
            for (std::uint32_t color = 0; color < 3; ++color) pixel[2u - color] = shadeOf(sides[side][at][std::min(color, channels - 1u)] / brightest);
        }
    }
    std::FILE* const file = std::fopen(path.string().c_str(), "wb");
    const auto failure = file != nullptr ? WriteBmpAndClose_nid_no_patch(file, width, size.rows, pixels) : FrameDumpIoFailure{"open", errno};
    if (failure) throw std::runtime_error("cannot write " + path.string() + ": " + failure.operation + " failed");
}

}
