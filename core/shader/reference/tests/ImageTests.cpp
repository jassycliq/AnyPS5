#include "../src/BlockCompression.hpp"
#include "../src/SurfaceLayout.hpp"
#include "../src/TexelFormat.hpp"
#include "ProgramFixture.hpp"
#include "ShaderReference/ImageReader.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ProgramFixture;
using ShaderReference::BlockCode;
using ShaderReference::ElementWords;
using ShaderReference::SurfaceLayout;
using ShaderReference::SurfaceShape;

constexpr std::array<std::uint32_t, 2> LoadPlane{0xf0001308, 0x00010804};
constexpr std::array<std::uint32_t, 2> LoadPlaneHigh{0xf0001c08, 0x00010804};
constexpr std::array<std::uint32_t, 2> LoadLevel{0xf0041128, 0x00010804};
constexpr std::array<std::uint32_t, 4> StoreAndLoad{0xf0203308, 0x00010604, 0xf0001308, 0x00010804};
constexpr std::array<std::uint32_t, 5> AddAndLoad{0x7e100306, 0xf0443108, 0x00010804, 0xf0001108, 0x00010904};
constexpr std::array<std::uint32_t, 2> SizeLow{0xf0381328, 0x00010804};
constexpr std::array<std::uint32_t, 2> SizeHigh{0xf0381c28, 0x00010804};
constexpr std::array<std::uint32_t, 2> SamplePlane{0xf09c0308, 0x00610804};
constexpr std::array<std::uint32_t, 2> SampleLevel{0xf0900108, 0x00610804};
constexpr std::array<std::uint32_t, 2> SampleCompare{0xf0bc0108, 0x00610804};
constexpr std::array<std::uint32_t, 2> SampleQuad{0xf0800108, 0x00610804};
constexpr std::array<std::uint32_t, 5> SampleSlopes{0x7e1402f0, 0xf088010c, 0x00610804, 0x0a070605, 0x0000000a};
constexpr std::array<std::uint32_t, 2> SampleCube{0xf09c0118, 0x00610804};
constexpr std::array<std::uint32_t, 2> GatherPlane{0xf11c0108, 0x80610804};

constexpr std::uint32_t Plane = 9;
constexpr std::uint32_t Cube = 11;
constexpr std::uint32_t PlaneArray = 13;
constexpr std::uint32_t RenderTiles = 27;
constexpr std::uint32_t SingleUnsigned = 20;
constexpr std::uint32_t SingleFloat = 22;
constexpr std::uint32_t PairFloat = 64;
constexpr std::uint32_t UnsetFormat = 0x1ff;
constexpr std::uint32_t IdentitySelects = 0xfac;
constexpr std::uint32_t PairSelects = 0x22c;

struct Image {
    std::uint32_t kind = Plane;
    std::uint32_t format = SingleFloat;
    std::uint32_t width = 4;
    std::uint32_t height = 4;
    std::uint32_t slices = 1;
    std::uint32_t levels = 1;
    std::uint32_t selects = IdentitySelects;
    bool compressed = false;
};

struct Sampler {
    std::uint32_t clamp = 2;
    std::uint32_t filter = 1;
    std::uint32_t mipFilter = 0;
    std::uint32_t compare = 0;
    std::uint32_t smallestLod = 0;
    std::uint32_t largestLod = 0xfff;
    std::int32_t bias = 0;
    std::uint32_t border = 0;
    bool truncates = false;
};

constexpr std::uint32_t bits(float value) { return std::bit_cast<std::uint32_t>(value); }

constexpr float number(std::uint32_t value) { return std::bit_cast<float>(value); }

std::vector<std::uint32_t> describe(const Image& image, const Sampler& sampler = {}) {
    constexpr auto base = ResourceAddress >> 8u;
    const auto width = image.width - 1u;
    return {
        static_cast<std::uint32_t>(base),
        static_cast<std::uint32_t>(base >> 32u) | (image.format << 20u) | (width << 30u),
        (width >> 2u) | ((image.height - 1u) << 14u),
        image.selects | ((image.levels - 1u) << 16u) | (RenderTiles << 20u) | (image.kind << 28u),
        image.slices - 1u,
        (image.levels - 1u) << 4u,
        image.compressed ? 1u << 21u : 0u,
        0u,
        sampler.clamp * 0x49u | (sampler.compare << 12u) | (sampler.truncates ? 1u << 27u : 0u),
        sampler.smallestLod | (sampler.largestLod << 12u),
        (static_cast<std::uint32_t>(sampler.bias) & 0x3fffu) | (sampler.filter << 20u) | (sampler.filter << 22u) | (sampler.mipFilter << 26u),
        sampler.border << 30u,
    };
}

using TexelValue = std::function<std::uint32_t(std::uint32_t level, std::uint32_t slice, std::uint32_t x, std::uint32_t y)>;

PagedMemory paint(const Image& image, const TexelValue& value) {
    const std::uint32_t bytes = ShaderReference::ImageTexelFormat(image.format)->fields.bytes;
    const SurfaceLayout layout({RenderTiles, false, bytes, 0, image.width, image.height, image.levels, 0});
    PagedMemory memory;
    memory.Map(ResourceAddress, layout.SliceBytes() * image.slices);
    for (std::uint32_t level = 0; level < image.levels; ++level) {
        for (std::uint32_t slice = 0; slice < image.slices; ++slice) {
            for (std::uint32_t y = 0; y < std::max(image.height >> level, 1u); ++y) {
                for (std::uint32_t x = 0; x < std::max(image.width >> level, 1u); ++x) {
                    const std::array<std::uint32_t, 1> texel{value(level, slice, x, y)};
                    memory.Write(layout.Address(ResourceAddress, level, x, y, slice, 0), texel);
                }
            }
        }
    }
    return memory;
}

std::uint32_t mix(std::uint32_t hash, std::uint64_t value) {
    for (std::uint32_t shift = 0; shift < 64u; shift += 16u) hash = (hash ^ static_cast<std::uint32_t>((value >> shift) & 0xffffu)) * 0x01000193u;
    return hash;
}

constexpr std::uint32_t HashStart = 0x811c9dc5u;

struct LayoutRow {
    std::uint32_t mode;
    bool volume;
    std::uint32_t samplesLog2;
    std::uint32_t addressLibraryHash;
};

void checkLayouts() {
    constexpr std::array rows{
        LayoutRow{0, false, 0, 0x16c00e40}, LayoutRow{1, false, 0, 0xa1274fb1}, LayoutRow{2, false, 0, 0x6b5014dc}, LayoutRow{5, false, 0, 0xd2039bee}, LayoutRow{6, false, 0, 0xb0fa4839},
        LayoutRow{9, false, 0, 0x6eb04c4f}, LayoutRow{10, false, 0, 0x515ba774}, LayoutRow{17, false, 0, 0x1da41ea1}, LayoutRow{18, false, 0, 0x63080a63}, LayoutRow{21, false, 0, 0x700a31a0},
        LayoutRow{22, false, 0, 0xac939d1d}, LayoutRow{24, false, 0, 0xe821316f}, LayoutRow{25, false, 0, 0x314716ec}, LayoutRow{26, false, 0, 0x6659a7dc}, LayoutRow{27, false, 0, 0x69ed8782},
        LayoutRow{24, false, 1, 0xfa4c54d7}, LayoutRow{24, false, 2, 0x88c4cc9a}, LayoutRow{24, false, 3, 0xb7030e15}, LayoutRow{27, false, 1, 0xad33d0f7}, LayoutRow{27, false, 2, 0xc569242e},
        LayoutRow{27, false, 3, 0x1745dc3d}, LayoutRow{0, true, 0, 0xf252cc8b}, LayoutRow{5, true, 0, 0x88f365f2}, LayoutRow{9, true, 0, 0xc026d8ea}, LayoutRow{17, true, 0, 0x9394073b},
        LayoutRow{21, true, 0, 0xb852e586}, LayoutRow{24, true, 0, 0xd68fadfc}, LayoutRow{25, true, 0, 0xa587e952}, LayoutRow{26, true, 0, 0x25e35360}, LayoutRow{27, true, 0, 0xa23cc968},
    };
    for (const auto& row : rows) {
        std::mt19937 random(row.mode);
        const auto below = [&](std::uint32_t end) { return static_cast<std::uint32_t>(random() % end); };
        std::uint32_t hash = HashStart;
        for (std::uint32_t surface = 0; surface < 60u; ++surface) {
            const std::uint32_t most = row.volume ? 300u : 2000u;
            SurfaceShape shape;
            shape.swizzleMode = row.mode;
            shape.volume = row.volume;
            shape.samplesLog2 = row.samplesLog2;
            shape.elementBytes = 1u << (surface % 5u);
            shape.width = 1u + below(most);
            shape.height = 1u + below(most);
            shape.levels = row.samplesLog2 != 0 ? 1u : 1u + below(static_cast<std::uint32_t>(std::bit_width(std::max(shape.width, shape.height))));
            const std::uint32_t slices = 1u + below(40);
            const SurfaceLayout layout(shape);
            hash = mix(hash, layout.Known() ? 1u : 0u);
            if (!layout.Known()) continue;
            for (std::uint32_t point = 0; point < 16u; ++point) {
                const auto level = below(shape.levels);
                const auto x = below(std::max(shape.width >> level, 1u));
                const auto y = below(std::max(shape.height >> level, 1u));
                const auto z = below(row.volume ? std::max(slices >> level, 1u) : slices);
                hash = mix(hash, layout.Address(0, level, x, y, z, below(1u << row.samplesLog2)));
            }
        }
        Require(hash == row.addressLibraryHash, "tile mode " + std::to_string(row.mode) + (row.volume ? " volume" : " plane") + " with " + std::to_string(1u << row.samplesLog2) + " samples hashes to " + Hexadecimal(hash));
    }
}

void checkBlockHash(BlockCode code, bool isSigned, std::uint32_t mesaHash) {
    std::mt19937 random(1);
    std::uint32_t hash = HashStart;
    for (std::uint32_t count = 0; count < 4000u; ++count) {
        ElementWords block{};
        for (auto& word : block) word = static_cast<std::uint32_t>(random());
        const std::uint32_t mode = 1u << (count % 8u);
        if (code == BlockCode::Bc7) block[0] = (block[0] & ~(mode * 2u - 1u)) | mode;
        for (std::uint32_t texel = 0; texel < 16u; ++texel) {
            const auto decoded = ShaderReference::DecodeBlockTexel(code, isSigned, block, texel);
            for (std::size_t channel = 0; channel < (code == BlockCode::Bc7 ? 4u : 3u); ++channel) hash = mix(hash, static_cast<std::uint16_t>(decoded.values[channel]));
        }
    }
    Require(hash == mesaHash, "block code " + std::to_string(static_cast<int>(code)) + (isSigned ? " signed" : "") + " hashes to " + Hexadecimal(hash));
}

struct TexelRow {
    std::uint32_t format;
    ElementWords element;
    std::uint32_t texel;
    std::array<float, 4> channels;
};

void checkTexelFormats() {
    checkBlockHash(BlockCode::Bc7, false, 0x52783f5b);
    checkBlockHash(BlockCode::Bc6, false, 0xf36c3562);
    checkBlockHash(BlockCode::Bc6, true, 0x434acfb7);
    constexpr std::array rows{
        TexelRow{169, {0x001ff800, 0x000000e4}, 1, {0.0f, 0.0f, 1.0f, 1.0f}},
        TexelRow{169, {0x001ff800, 0x000000e4}, 2, {171.0f / 255.0f, 0.0f, 84.0f / 255.0f, 1.0f}},
        TexelRow{169, {0xf800001f, 0x000000e4}, 2, {128.0f / 255.0f, 0.0f, 128.0f / 255.0f, 1.0f}},
        TexelRow{169, {0xf800001f, 0x000000e4}, 3, {0.0f, 0.0f, 0.0f, 0.0f}},
        TexelRow{171, {0x00007000, 0, 0x001ff800, 0}, 3, {1.0f, 0.0f, 0.0f, 7.0f / 15.0f}},
        TexelRow{173, {0x000246d2, 0, 0x001ff800, 0}, 0, {1.0f, 0.0f, 0.0f, 190.0f / 255.0f}},
        TexelRow{176, {0x00007f80, 0}, 0, {-1.0f}},
        TexelRow{178, {0x00004081, 0, 0x0000c07f, 1}, 0, {-1.0f, 1.0f}},
        TexelRow{130, {0x80ff0a00}, 0, {0.0f, number(0x3b470000), 1.0f, 128.0f / 255.0f}},
        TexelRow{131, {0x5c003dc0}, 0, {1.0f, number(0x3b700000), 1.0f, 1.0f / 3.0f}},
        TexelRow{132, {0x80000401}, 0, {1.0f / 256.0f, 2.0f / 256.0f, 0.0f}},
        TexelRow{133, {0x0000fc1f}, 0, {1.0f, 32.0f / 63.0f, 1.0f}},
        TexelRow{134, {0x00008010}, 0, {16.0f / 31.0f, 0.0f, 0.0f, 1.0f}},
    };
    for (const auto& row : rows) {
        const auto decoded = ShaderReference::DecodeTexel(*ShaderReference::ImageTexelFormat(row.format), row.element, row.texel, false);
        for (std::size_t channel = 0; channel < 4u; ++channel) Require(decoded.channels[channel] == bits(row.channels[channel]), "format " + std::to_string(row.format) + " texel " + std::to_string(row.texel) + " channel " + std::to_string(channel) + " is " + Hexadecimal(decoded.channels[channel]) + ", not " + Hexadecimal(bits(row.channels[channel])));
    }
}

Result single(const std::string& name, std::span<const std::uint32_t> body, const Row& input, PagedMemory& memory, const std::vector<std::uint32_t>& descriptors) { return ComputeWithoutFaults(name, body, std::span(&input, 1), {}, memory, descriptors).results.front(); }

void requireResult(const std::string& name, const Result& result, const Result& expected) { Require(result == expected, name + " gives " + Hexadecimal(result[0]) + " " + Hexadecimal(result[1]) + ", not " + Hexadecimal(expected[0]) + " " + Hexadecimal(expected[1])); }

void checkLoads() {
    const Image layered{PlaneArray, SingleUnsigned, 8, 6, 3, 4};
    auto memory = paint(layered, [](auto level, auto slice, auto x, auto y) { return 1u + level * 1000u + slice * 100u + y * 10u + x; });
    std::vector<Row> places;
    for (std::uint32_t index = 0; index < 5u * 4u * 9u * 7u; ++index) places.push_back({index % 9u, index / 9u % 7u, index / 63u % 4u, index / 252u});
    const auto loaded = ComputeWithoutFaults("image_load_mip", LoadLevel, places, {}, memory, describe(layered)).results;
    for (std::size_t index = 0; index < places.size(); ++index) {
        const auto [x, y, slice, level] = places[index];
        const bool inside = level < 4u && slice < 3u && x < std::max(8u >> level, 1u) && y < std::max(6u >> level, 1u);
        requireResult("image_load_mip of texel " + std::to_string(x) + " " + std::to_string(y) + " slice " + std::to_string(slice) + " level " + std::to_string(level), loaded[index], {inside ? 1u + level * 1000u + slice * 100u + y * 10u + x : 0u, 0u});
    }
    requireResult("size of level 1", single("size", SizeLow, {1}, memory, describe(layered)), {4, 3});
    requireResult("slices and levels", single("size", SizeHigh, {1}, memory, describe(layered)), {3, 4});
    requireResult("size of a missing level", single("size", SizeLow, {4}, memory, describe(layered)), {0, 0});

    Image plane{Plane, SingleUnsigned};
    memory = paint(plane, [](auto, auto, auto x, auto y) { return 16u + y * 4u + x; });
    requireResult("missing channels", single("image_load", LoadPlane, {3, 2}, memory, describe(plane)), {27, 27});
    plane.selects = 0x201;
    requireResult("constant selects", single("image_load", LoadPlane, {3, 2}, memory, describe(plane)), {1, 0});
    requireResult("remaining channel selects", single("image_load", LoadPlaneHigh, {3, 2}, memory, describe(plane)), {0, 1});
    plane.format = UnsetFormat;
    requireResult("unset format", single("image_load", LoadPlane, {3, 2}, memory, describe(plane)), {1, 0});
    plane.kind = 0;
    requireResult("null image", single("image_load", LoadPlane, {3, 2}, memory, describe(plane)), {0, 0});
}

void checkStores() {
    Image pair{Plane, PairFloat};
    const std::array<Row, 1> stored{{{2, 1, bits(5.0f), bits(7.0f)}}};
    auto memory = paint(pair, [](auto, auto, auto, auto) { return 0u; });
    requireResult("store through x, y, z, w", single("image_store", StoreAndLoad, stored[0], memory, describe(pair)), {bits(5.0f), 0});
    pair.selects = PairSelects;
    requireResult("store through x, y, 0, 1", single("image_store", StoreAndLoad, stored[0], memory, describe(pair)), {bits(5.0f), bits(7.0f)});

    const Image counters{Plane, SingleUnsigned};
    memory = paint(counters, [](auto, auto, auto x, auto y) { return 100u * y + x; });
    std::vector<Row> additions;
    for (std::uint32_t index = 0; index < 16u; ++index) additions.push_back({index % 4u, index / 4u, 1000u + index});
    const auto added = ComputeWithoutFaults("image_atomic_add", AddAndLoad, additions, {}, memory, describe(counters)).results;
    for (std::uint32_t index = 0; index < additions.size(); ++index) {
        const auto before = 100u * (index / 4u) + index % 4u;
        requireResult("image_atomic_add of lane " + std::to_string(index), added[index], {before, before + 1000u + index});
    }
}

void checkReports() {
    const std::array<Row, 3> places{{{0, 0}, {1, 0}, {4, 0}}};
    PagedMemory unmapped;
    const auto faulted = Compute(LoadPlane, places, {}, unmapped, describe({}));
    Require(faulted.report.stop == StopReason::Completed && faulted.report.faultCount == 2u && faulted.results[0] == Result{}, "loads of an unmapped image: " + std::to_string(faulted.report.faultCount) + " faults");
    Image image;
    image.compressed = true;
    auto memory = paint(image, [](auto, auto, auto, auto) { return 0u; });
    const auto uses = [&](std::span<const std::uint32_t> body, UnmeasuredRule rule) { return ComputeWithoutFaults("compressed image", body, places, {}, memory, describe(image)).report.unmeasured[static_cast<std::size_t>(rule)].count; };
    Require(uses(LoadPlane, UnmeasuredRule::CompressionKeys) == 3u && uses(SamplePlane, UnmeasuredRule::CompressionKeys) == 3u, "accesses to a compressed image are not counted");
    Require(uses(SizeLow, UnmeasuredRule::CompressionKeys) == 0, "a size query counts as an access to a compressed image");
    image.format = 127;
    const auto stopped = Compute(LoadPlane, places, {}, memory, describe(image)).report;
    Require(stopped.stop == StopReason::UnsupportedInstruction && stopped.stopDetail.find("image format 127") != std::string::npos, "an unknown image format does not stop the program: " + stopped.stopDetail);
}

void checkClamps() {
    const Image row{Plane, SingleFloat, 4, 1};
    auto memory = paint(row, [](auto, auto, auto x, auto) { return bits(static_cast<float>(2u << x)); });
    constexpr std::array<std::array<float, 2>, 8> expected{{{10.0f, 2.5f}, {3.5f, 14.0f}, {2.0f, 16.0f}, {3.5f, 16.0f}, {1.5f, 8.5f}, {3.5f, 8.5f}, {1.0f, 1.0f}, {3.5f, 1.0f}}};
    for (std::uint32_t clamp = 0; clamp < expected.size(); ++clamp) {
        Sampler sampler;
        sampler.clamp = clamp;
        sampler.border = 2;
        for (std::size_t side = 0; side < 2u; ++side) {
            const auto sampled = single("image_sample_lz", SamplePlane, {bits(side == 0 ? -0.3125f : 1.1875f), bits(0.5f)}, memory, describe(row, sampler));
            Require(number(sampled[0]) == expected[clamp][side], "clamp mode " + std::to_string(clamp) + (side == 0 ? " before" : " past") + " the image gives " + std::to_string(number(sampled[0])));
        }
    }
    Sampler nearest;
    nearest.filter = 0;
    const Row justBelow{bits(0.25f - 1.0f / 4096.0f), bits(0.5f)};
    Require(number(single("image_sample_lz", SamplePlane, justBelow, memory, describe(row, nearest))[0]) == 4.0f, "a position is not rounded to 1/256 of a texel");
    nearest.truncates = true;
    Require(number(single("image_sample_lz", SamplePlane, justBelow, memory, describe(row, nearest))[0]) == 2.0f, "TRUNC_COORD does not truncate the position");
}

void checkBlends() {
    const Image image{Plane, SingleFloat, 16, 16};
    std::mt19937 random(7);
    std::array<float, 256> texels{};
    for (auto& texel : texels) texel = static_cast<float>(random() % 4096u) * (random() % 2u != 0 ? 1.0f : -1.0f);
    auto memory = paint(image, [&](auto, auto, auto x, auto y) { return bits(texels[y * 16u + x]); });
    std::vector<Row> places;
    std::vector<double> expected;
    for (std::uint32_t index = 0; index < 512u; ++index) {
        const std::uint32_t x = 128u + random() % (15u * 256u);
        const std::uint32_t y = 128u + random() % (15u * 256u);
        places.push_back({bits(static_cast<float>(x) / 4096.0f), bits(static_cast<float>(y) / 4096.0f)});
        const auto texel = [&](std::uint32_t column, std::uint32_t line) { return static_cast<double>(texels[std::min(line, 15u) * 16u + std::min(column, 15u)]); };
        const std::uint32_t left = (x - 128u) / 256u;
        const std::uint32_t top = (y - 128u) / 256u;
        const double right = ((x - 128u) % 256u) / 256.0;
        const double down = ((y - 128u) % 256u) / 256.0;
        expected.push_back((texel(left, top) * (1.0 - right) + texel(left + 1u, top) * right) * (1.0 - down) + (texel(left, top + 1u) * (1.0 - right) + texel(left + 1u, top + 1u) * right) * down);
    }
    const auto sampled = ComputeWithoutFaults("image_sample_lz", SamplePlane, places, {}, memory, describe(image)).results;
    for (std::size_t index = 0; index < places.size(); ++index) Require(number(sampled[index][0]) == static_cast<float>(expected[index]), "blend " + std::to_string(index) + " gives " + std::to_string(number(sampled[index][0])) + ", not " + std::to_string(expected[index]));
}

struct LevelRow {
    float level;
    std::uint32_t mipFilter;
    std::uint32_t smallestLod;
    std::uint32_t largestLod;
    std::int32_t bias;
    float expected;
};

void checkLevels() {
    const Image chain{Plane, SingleFloat, 8, 8, 1, 4};
    auto memory = paint(chain, [](auto level, auto, auto, auto) { return bits(static_cast<float>(1u << level)); });
    constexpr std::array rows{
        LevelRow{0.25f, 2, 0, 0xfff, 0, 1.25f}, LevelRow{0.25f, 2, 0, 0xfff, 256, 2.5f}, LevelRow{0.25f, 2, 0, 0xfff, -512, 1.0f}, LevelRow{7.0f, 2, 0, 0xfff, 0, 8.0f},
        LevelRow{2.5f, 2, 0, 0x180, 0, 3.0f},   LevelRow{0.0f, 2, 0x280, 0xfff, 0, 6.0f}, LevelRow{0.0f, 2, 0x280, 0x100, 0, 6.0f}, LevelRow{0.5f, 1, 0, 0xfff, 0, 2.0f},
        LevelRow{0.49f, 1, 0, 0xfff, 0, 1.0f},  LevelRow{2.0f, 0, 0, 0xfff, 0, 1.0f},
    };
    for (const auto& row : rows) {
        Sampler sampler;
        sampler.mipFilter = row.mipFilter;
        sampler.smallestLod = row.smallestLod;
        sampler.largestLod = row.largestLod;
        sampler.bias = row.bias;
        const auto sampled = number(single("image_sample_l", SampleLevel, {bits(0.5f), bits(0.5f), bits(row.level)}, memory, describe(chain, sampler))[0]);
        Require(sampled == row.expected, "level " + std::to_string(row.level) + " with mip filter " + std::to_string(row.mipFilter) + " gives " + std::to_string(sampled) + ", not " + std::to_string(row.expected));
    }
    Sampler sampler;
    sampler.mipFilter = 2;
    Require(number(single("image_sample_d", SampleSlopes, {bits(0.25f), 0, 0, bits(0.125f)}, memory, describe(chain, sampler))[0]) == 2.0f, "the longer slope does not choose the level");
    const std::array<Row, 4> quad{{{bits(0.0f), bits(0.5f)}, {bits(0.5f), bits(0.5f)}, {bits(0.0f), bits(0.5f)}, {bits(0.5f), bits(0.5f)}}};
    const auto implicit = ComputeWithoutFaults("image_sample", SampleQuad, quad, {}, memory, describe(chain, sampler));
    for (const auto& result : implicit.results) Require(number(result[0]) == 4.0f, "the quad's step does not choose the level: " + std::to_string(number(result[0])));
    Require(implicit.report.unmeasured[static_cast<std::size_t>(UnmeasuredRule::QuadLevel)].count == 4u, "levels taken from the quad are not counted");
}

void checkComparisonsAndGathers() {
    const Image image{Plane, SingleFloat, 2, 2};
    auto memory = paint(image, [](auto, auto, auto x, auto y) { return bits(0.25f * static_cast<float>(1u + y * 2u + x)); });
    constexpr std::array<float, 8> passed{0.0f, 0.5f, 0.25f, 0.75f, 0.25f, 0.75f, 0.5f, 1.0f};
    for (std::uint32_t function = 0; function < passed.size(); ++function) {
        Sampler sampler;
        sampler.compare = function;
        const auto result = number(single("image_sample_c_lz", SampleCompare, {bits(0.5f), bits(0.5f), bits(0.5f)}, memory, describe(image, sampler))[0]);
        Require(result == passed[function], "comparison " + std::to_string(function) + " passes " + std::to_string(result));
    }
    requireResult("image_gather4_lz", single("image_gather4_lz", GatherPlane, {bits(0.5f), bits(0.5f)}, memory, describe(image)), {0x3c003a00u, 0x34003800u});
}

void checkCubes() {
    const Image cube{Cube, SingleFloat, 4, 4, 6};
    auto memory = paint(cube, [](auto, auto slice, auto, auto) { return bits(static_cast<float>(1u << slice)); });
    const auto sample = [&](float across, float down, float face) { return number(single("cube sample", SampleCube, {bits(1.0f + across), bits(1.0f + down), bits(face)}, memory, describe(cube))[0]); };
    for (std::uint32_t face = 0; face < 6u; ++face) Require(sample(0.5f, 0.5f, static_cast<float>(face)) == static_cast<float>(1u << face), "center of face " + std::to_string(face));
    Require(sample(0.0f, 0.5f, 0.0f) == 8.5f, "left edge of face 0 gives " + std::to_string(sample(0.0f, 0.5f, 0.0f)));
    Require(sample(0.0f, 0.0f, 0.0f) == 7.0f, "corner of face 0 gives " + std::to_string(sample(0.0f, 0.0f, 0.0f)));
}

void checkReader() {
    using ShaderReference::ImageReader;
    using ShaderReference::ImageState;
    const Image chain{PlaneArray, SingleFloat, 8, 8, 2, 4};
    auto memory = paint(chain, [](auto level, auto slice, auto x, auto y) { return bits(static_cast<float>(1000u * level + 100u * slice + 10u * y + x)); });
    const auto words = describe(chain);
    std::array<std::uint32_t, 8> descriptor{};
    std::copy_n(words.begin(), descriptor.size(), descriptor.begin());
    descriptor[1] |= 0x180u << 8u;
    const ImageReader reader(descriptor);
    Require(reader.State() == ImageState::Ready && reader.Format() == SingleFloat && reader.Components() == 1u && reader.ElementBytes() == 4u && !reader.Integer() && !reader.Compressed(), "the reader does not know the image's format");
    Require(reader.Levels() == 4u && reader.LargestLevel() == 1u, "the reader gives " + std::to_string(reader.Levels()) + " levels from " + std::to_string(reader.LargestLevel()));
    const auto extent = reader.Extent(1);
    Require(extent.width == 4u && extent.height == 4u && extent.slices == 2u && !reader.Find(1, 4, 0, 0), "the reader gives another size for level 1");
    const auto element = reader.Find(1, 3, 2, 1);
    Require(element.has_value(), "the reader does not find a texel of level 1");
    const auto page = element->address & ~(ShaderReference::GuestPageBytes - 1u);
    const auto texel = number(reader.Decode(memory.ReadablePage(page) + (element->address - page), element->texel)[0]);
    Require(texel == 1123.0f, "the reader decodes " + std::to_string(texel) + " in level 1");
    Require(ImageReader({}).State() == ImageState::Null, "an empty descriptor is not a null image");
    descriptor[1] = (descriptor[1] & ~(0x1ffu << 20u)) | (UnsetFormat << 20u);
    Require(ImageReader(descriptor).State() == ImageState::Unknown, "an image without a format can be read");
}

}

int main() {
    try {
        checkLayouts();
        checkTexelFormats();
        checkLoads();
        checkStores();
        checkReports();
        checkClamps();
        checkBlends();
        checkLevels();
        checkComparisonsAndGathers();
        checkCubes();
        checkReader();
        std::puts("shader reference image tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
