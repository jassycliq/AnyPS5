#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_COMPARISONREPORT_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_COMPARISONREPORT_HPP

#include "CaptureSide.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace AgcDriver {

std::string JsonQuoted(std::string_view text);
std::string JsonReal(double value);

template <class Items, class Text>
std::string JsonList(const Items& items, const Text& text) {
    std::string result = "[";
    for (const auto& item : items) result += (result.size() == 1 ? "" : ",") + text(item);
    return result + "]";
}

std::string JsonCounts(std::initializer_list<std::uint64_t> values);
std::string JsonPrograms(const std::set<std::string>& programs);
std::string JsonState(const SlotState& state);

using GridTexels = std::vector<std::array<float, 4>>;

struct GridSize {
    std::uint32_t columns = 0;
    std::uint32_t rows = 0;
};

GridSize PictureSize(const SlotState& state);
void WriteSideBySide(const std::filesystem::path& path, const GridSize& size, std::uint32_t channels, const std::array<GridTexels, 2>& sides);

}

#endif
