#include "../tools/FrameAlignment.hpp"
#include "../tools/SurfaceSummary.hpp"
#include "PassRecordFixture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>

namespace {

using namespace AgcDriver;
using namespace AgcDriver::RecordTests;
using Graphics::ColorTileMode;

constexpr int Skipped = 77;
constexpr std::uint32_t Width = 256;
constexpr std::uint32_t Height = 144;
constexpr std::uint32_t FloatFormat = 22;
constexpr std::uint32_t ColorSurface2D = 0x09000000u;

using TexelValue = std::function<std::array<float, 4>(std::uint32_t x, std::uint32_t y, std::uint32_t slice)>;

SurfaceSummary summaryOf(std::uint32_t width, std::uint32_t height, std::uint32_t slices, const TexelValue& value) {
    constexpr std::uint64_t Address = 0x10000;
    std::vector<std::byte> memory(static_cast<std::size_t>(width) * height * slices * 16u);
    SampledSurface surface{width, height, slices, 16, 4, {}, {}};
    const auto offset = [&](std::uint32_t x, std::uint32_t y, std::uint32_t slice) { return ((static_cast<std::uint64_t>(slice) * height + y) * width + x) * 16u; };
    for (std::uint32_t slice = 0; slice < slices; ++slice) {
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                const auto texel = value(x, y, slice);
                std::memcpy(memory.data() + offset(x, y, slice), texel.data(), 16);
            }
        }
    }
    surface.find = [&](std::uint32_t x, std::uint32_t y, std::uint32_t slice) { return std::optional(SurfaceTexel{Address + offset(x, y, slice), 0}); };
    surface.decode = [](const std::byte* element, std::uint32_t) {
        std::array<float, 4> texel{};
        std::memcpy(texel.data(), element, 16);
        return texel;
    };
    const auto summary = SummarizeSurface(surface, [&](std::uint64_t address, std::size_t bytes) -> std::optional<std::vector<std::byte>> {
        if (address < Address || address + bytes > Address + memory.size()) return std::nullopt;
        const auto begin = memory.begin() + static_cast<std::ptrdiff_t>(address - Address);
        return std::vector<std::byte>(begin, begin + static_cast<std::ptrdiff_t>(bytes));
    });
    Require(summary.has_value(), "a surface that is held whole has no summary");
    return *summary;
}

std::string textOf(const std::vector<Finding>& findings) {
    std::string text;
    for (const auto& finding : findings) text += std::string(finding.name) + (finding.inSecond ? " in b " : " in a ") + std::to_string(static_cast<int>(finding.share * 100.0 + 0.5)) + ";";
    return text;
}

void requireFindings(const std::string& name, const std::vector<Finding>& findings, const std::string& expected) {
    Require(textOf(findings) == expected, name + " gives \"" + textOf(findings) + "\", not \"" + expected + "\"");
}

void testSurfaces() {
    const TexelValue scene = [](std::uint32_t x, std::uint32_t y, std::uint32_t) { return std::array{0.2f + 0.001f * static_cast<float>(x % 97u), 0.3f + 0.002f * static_cast<float>(y % 53u), 0.1f, 1.0f}; };
    const auto good = summaryOf(320, 180, 1, scene);
    const auto brighter = summaryOf(640, 360, 1, [&](auto x, auto y, auto slice) {
        auto texel = scene(x, y, slice);
        for (auto& channel : texel) channel *= 6.0f;
        return texel;
    });
    requireFindings("another exposure and size", CompareSummaries(good, brighter), "");
    const auto black = summaryOf(320, 180, 1, [&](auto x, auto y, auto slice) {
        auto texel = scene(x, y, slice);
        for (std::uint32_t channel = 0; channel < 3; ++channel) texel[channel] *= y < 120 ? 1.0f : 0.05f;
        return texel;
    });
    requireFindings("a black lower third", CompareSummaries(good, black), "dark in b 33;");
    requireFindings("a black lower third on the other side", CompareSummaries(black, good), "dark in a 33;");
    const TexelValue edge = [&](std::uint32_t x, std::uint32_t y, std::uint32_t slice) { return x < 160 ? scene(x, y, slice) : std::array{0.0f, 0.0f, 0.0f, 1.0f}; };
    requireFindings("an edge one cell further", CompareSummaries(summaryOf(320, 180, 1, edge), summaryOf(320, 180, 1, [&](auto x, auto y, auto slice) { return edge(x + 9, y, slice); })), "");
    requireFindings("an empty surface", CompareSummaries(summaryOf(320, 180, 1, [](auto, auto, auto) { return std::array<float, 4>{}; }), good), "empty in a 100;");
    requireFindings("values that are not numbers", CompareSummaries(good, summaryOf(320, 180, 1, [&](auto x, auto y, auto slice) { return x < 160 ? scene(x, y, slice) : std::array{0.2f, std::numeric_limits<float>::quiet_NaN(), 0.1f, 1.0f}; })), "not_numbers in b 50;dark in b 50;");
    const TexelValue noise = [&](std::uint32_t x, std::uint32_t y, std::uint32_t slice) {
        auto texel = scene(x, y, slice);
        texel[2] = 0.1f + 0.001f * static_cast<float>((x * 7u + y * 13u) % 31u);
        return texel;
    };
    requireFindings("blocks of one color", CompareSummaries(summaryOf(512, 128, 1, noise), summaryOf(512, 128, 1, [&](auto x, auto y, auto slice) { return y / 8u % 2u == 0 ? std::array{0.3f, 0.3f, 0.1f, 1.0f} : noise(x, y, slice); })), "flat in b 50;");
    const auto layers = [&](std::uint32_t dark) {
        return summaryOf(64, 64, 32, [&, dark](auto x, auto y, auto slice) { return slice < dark ? std::array{0.0f, 0.0f, 0.0f, 0.0f} : scene(x, y, slice); });
    };
    requireFindings("dark slices", CompareSummaries(layers(0), layers(8)), "dark in b 25;");
}

void testBuffers() {
    const auto summary = [](const std::vector<std::uint32_t>& pattern, std::uint64_t bytes) {
        std::uint64_t most = 0;
        const auto result = SummarizeWords(0x1000, bytes, [&](std::uint64_t address, std::size_t size) {
            most = std::max(most, address + size);
            std::vector<std::byte> data(size);
            for (std::size_t at = 0; at + 4 <= size; at += 4) std::memcpy(data.data() + at, &pattern[(address + at) / 4u % pattern.size()], 4);
            return std::optional(data);
        });
        Require(result.has_value() && most == 0x1000 + bytes, "the words of a buffer are not read to its end");
        return *result;
    };
    const auto filled = summary({1, 2, 3, 0}, 4096);
    Require(filled.words == 1024 && filled.zeros == 256 && filled.notNumbers == 0, "a buffer's words are not counted");
    Require(summary({1, 2, 3, 0}, 64ull << 20u).words == 256u * 1024u, "a large buffer is not read in pieces");
    requireFindings("a buffer of zeros", CompareSummaries(filled, summary({0}, 4096)), "empty in b 75;");
    requireFindings("a buffer of nearly only zeros", CompareSummaries(summary({0, 0, 0, 0, 0, 0, 0, 5}, 4096), filled), "zeros in a 63;");
    requireFindings("words that are not numbers", CompareSummaries(filled, summary({1, 0x7fc00000u, 3, 0xffffffffu}, 4096)), "not_numbers in b 25;");
}

void testSequences() {
    const std::string first = "abcaadeb", second = "xabcadeeb";
    const auto pairs = AlignSequences(first.size(), second.size(), [&](std::size_t left, std::size_t right) { return first[left] == second[right] ? 1 : 0; });
    std::string shared;
    for (const auto& [left, right] : pairs) shared += first[left];
    Require(shared == "abcadeb", "the aligned part of two sequences is \"" + shared + "\"");
    Require(AlignSequences(0, 3, [](std::size_t, std::size_t) { return 1; }).empty(), "an empty sequence has aligned items");
}

struct Layout {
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

constexpr Layout Good{0x300000000ull, 0x300000000ull, 0x300010000ull, 0x300040000ull, 0x300080000ull};
constexpr Layout Other{0x500000000ull, 0x5000c0000ull, 0x500080000ull, 0x500000000ull, 0x500050000ull};

std::array<std::uint32_t, 8> imageAt(std::uint64_t address) {
    const auto width = Width - 1u;
    return {static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>(address >> 40u) | (FloatFormat << 20u) | (width << 30u), (width >> 2u) | ((Height - 1u) << 14u), 0xfacu | (9u << 28u), 0, 0, 0, 0};
}

template <class Words>
std::string listOf(const Words& words) {
    std::string text;
    for (const auto word : words) text += (text.empty() ? "" : ",") + std::to_string(word);
    return text;
}

std::string bufferAt(std::uint64_t address, std::uint32_t bytes, std::uint32_t access) {
    return "[" + listOf(std::array<std::uint64_t, 4>{address & 0xffffffffu, address >> 32u, bytes, 0}) + "," + std::to_string(access) + ",0,0]";
}

std::string programsOf(const std::string& stage, const std::string& hash) {
    return ",\"work\":1,\"skipped\":0,\"programs\":[{\"stage\":\"" + stage + "\",\"address\":4096,\"uses\":1,\"hash\":\"" + hash + "\",\"bytes\":16}]";
}

std::string workOf(const std::string& pass, const std::string& stage, const std::string& hash) {
    return "{\"pass\":\"" + pass + "\",\"offset\":" + pass.substr(pass.rfind('.') + 1) + ",\"programs\":{\"" + stage + "\":\"" + hash + "\"},\"sets\":[\"" + hash + "\"]" + (stage == "pixel" ? ",\"draw\":[3,1,0,0]" : "") + "}";
}

std::string targetAt(std::uint64_t address) {
    const auto size = (Height - 1u) | ((Width - 1u) << 14u);
    const auto layout = (static_cast<std::uint32_t>(ColorTileMode::RenderTarget) << 14u) | ColorSurface2D;
    return ",\"targets\":[[792," + std::to_string(static_cast<std::uint32_t>(address >> 8u)) + "],[795,0],[796," + std::to_string((4u << 2u) | (7u << 8u)) + "],[797,0],[912," + std::to_string(address >> 40u) + "],[944," + std::to_string(size) + "],[952," + std::to_string(layout) + "]]";
}

struct Scene {
    float lights = 2.0f;
    float written = 0.0f;
    std::uint32_t darkFrom = Height;
    std::uint32_t constant = 5;
    std::string shading = "00000000000000aa";
    bool extraPass = false;
};

float shadeAt(std::uint32_t x, std::uint32_t y, float light) {
    return light * (0.25f + 0.001f * static_cast<float>(x + y));
}

struct Side {
    std::filesystem::path capture;
    std::filesystem::path record;
};

Side writeSide(const std::filesystem::path& root, const std::string& name, const Layout& layout, const Scene& scene) {
    const Side side{root / (name + " capture"), root / name};
    std::filesystem::create_directories(side.record);
    std::vector<std::byte> snapshot(Layout::Bytes);
    for (std::uint32_t light = 0; light < 64; ++light) layout.Store(snapshot, layout.lights + light * 4u, scene.lights);
    WriteCapture(side.capture, layout.base, snapshot);
    RecordWriter record(side.record, layout.base, snapshot);
    const auto shade = imageAt(layout.shade);
    const std::string offset = scene.extraPass ? "2" : "0";
    record.Inputs("{\"set\":\"" + scene.shading + "\",\"stage\":\"compute\",\"buffers\":[" + bufferAt(layout.lights, 256, 1) + "],\"images\":[[" + listOf(shade) + ",2]],\"constants\":[7," + std::to_string(scene.constant) + "]}");
    record.Inputs("{\"set\":\"00000000000000bb\",\"stage\":\"pixel\",\"images\":[[" + listOf(shade) + ",1]]}");
    record.Inputs("{\"set\":\"00000000000000cc\",\"stage\":\"compute\",\"images\":[[" + listOf(shade) + ",1]],\"buffers\":[" + bufferAt(layout.sums, 4096, 2) + "]}");
    record.Inputs(workOf("0.0.1" + offset, "compute", scene.shading));
    record.Inputs(workOf("0.0.2" + offset, "pixel", "00000000000000bb"));
    record.Inputs(workOf("0.0.3" + offset, "compute", "00000000000000cc"));
    auto light = scene.lights;
    if (scene.written != 0.0f) {
        light = scene.written;
        record.Pass("cpu.0", "cpu", "", [&](std::span<std::byte> memory) {
            for (std::uint32_t index = 0; index < 64; ++index) layout.Store(memory, layout.lights + index * 4u, light);
        });
    }
    const auto valueAt = [&](std::uint32_t x, std::uint32_t y) { return y < scene.darkFrom ? shadeAt(x, y, light) : 0.0f; };
    record.Pass("0.0.1" + offset, "dispatch", programsOf("compute", scene.shading) + ",\"groups\":[32,18,1]", [&](std::span<std::byte> memory) {
        for (std::uint32_t y = 0; y < Height; ++y) {
            for (std::uint32_t x = 0; x < Width; ++x) layout.Store(memory, layout.shade + (static_cast<std::uint64_t>(y) * Width + x) * 4u, valueAt(x, y));
        }
    });
    if (scene.extraPass) record.Pass("0.0.15", "dispatch", programsOf("compute", "00000000000000dd") + ",\"groups\":[1,1,1]", [](std::span<std::byte>) {});
    record.Pass("0.0.2" + offset, "draw", programsOf("pixel", "00000000000000bb") + targetAt(layout.color), [&](std::span<std::byte> memory) {
        const auto axes = Graphics::ColorTargetLayout(Width, Height, ColorTileMode::RenderTarget, 4).AxisOffsets();
        for (std::uint32_t y = 0; y < Height; ++y) {
            for (std::uint32_t x = 0; x < Width; ++x) layout.Store(memory, layout.color + axes.Offset(x, y), 3.0f * valueAt(x, y));
        }
    });
    record.Pass("0.0.3" + offset, "dispatch", programsOf("compute", "00000000000000cc") + ",\"groups\":[1,1,1]", [&](std::span<std::byte> memory) {
        for (std::uint32_t row = 0; row < Height; ++row) layout.Store(memory, layout.sums + row * 4u, 1.0f + valueAt(0, row));
    });
    record.Pass("0.0.4" + offset, "flip", "", [](std::span<std::byte>) {});
    record.Finish(name);
    return side;
}

ToolOutput compareSides(const std::filesystem::path& tool, const std::filesystem::path& root, const Side& first, const Side& second, const std::string& options = {}) {
    return RunTool(tool, root, QuotedPath(first.record) + " " + QuotedPath(second.record) + " --capture-a " + QuotedPath(first.capture) + " --capture-b " + QuotedPath(second.capture) + options);
}

void requireLines(const std::string& name, const ToolOutput& output, int code, std::size_t lines) {
    Require(output.code == code && output.lines.size() == lines, name + " exited with " + std::to_string(output.code) + " and " + std::to_string(output.lines.size()) + " lines: " + (output.errors.empty() && !output.lines.empty() ? output.lines.back() : output.errors));
}

void testCaptures(const std::filesystem::path& tool, const std::filesystem::path& root) {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto good = writeSide(root, "good", Good, {});
    const auto alike = compareSides(tool, root, good, writeSide(root, "alike", Other, {.lights = 3.0f, .extraPass = true}));
    requireLines("two captures of one scene", alike, 0, 3);
    Expect(alike.lines[0], {"{\"kind\":\"alignment\",\"submissions\":[{\"a\":\"0.0\",\"b\":\"0.0\",\"passes\":[4,5,4],\"likeness\":", "],\"only_in\":[0,0]}"});
    Expect(alike.lines[1], {"{\"kind\":\"unmatched\",\"only_in\":\"b\",\"passes\":1,\"first\":\"0.0.15\",\"last\":\"0.0.15\",\"kinds\":{\"dispatch\":1},\"program_count\":1,\"programs\":[\"compute:00000000000000dd\"]}"});
    Expect(alike.lines[2], {"{\"kind\":\"summary\",\"compared\":4,\"alike\":4,\"introduces\":0,\"outside\":0,\"other_pass\":0,\"inherits\":0,\"not_listed\":0,\"only_in\":[0,1],\"results\":3,\"unread\":0,\"first\":\"\"}"});

    const auto images = root / "images";
    const auto dark = compareSides(tool, root, good, writeSide(root, "dark", Other, {.darkFrom = Height / 2, .constant = 0, .extraPass = true}), " --images " + QuotedPath(images));
    requireLines("a capture whose shading turns dark", dark, 1, 4);
    Expect(dark.lines[1], {"{\"kind\":\"pass\",\"a\":\"0.0.10\",\"b\":\"0.0.12\",\"does\":\"dispatch\",\"role\":\"introduces\",\"work\":[1,1],\"skipped\":[0,0],", "\"results\":[{\"name\":\"compute image 0\",\"findings\":[{\"is\":\"dark\",\"in\":\"b\",\"share\":0.5}],\"a\":{\"address\":" + std::to_string(Good.shade) + ",\"size\":[256,144,1],\"format\":\"format 22\"", "\"read_count\":0,\"reads\":[],\"constants\":{\"words\":2,\"zero_only_in\":[0,1],\"not_number_only_in\":[0,0]},\"table_images\":[0,0],\"null_table_images\":[0,0],\"images\":[\"0.0.10-compute-image-0.bmp\"]}"});
    Expect(dark.lines[3], {"\"compared\":4,\"alike\":2,\"introduces\":1,\"outside\":0,\"other_pass\":0,\"inherits\":1,", "\"first\":\"0.0.10\"}"});
    const auto picture = TextOf(images / "0.0.10-compute-image-0.bmp");
    constexpr std::size_t PictureWidth = 2 * Width + 8;
    const auto shown = [&](std::size_t x, std::size_t y) { return static_cast<int>(static_cast<unsigned char>(picture.at(54 + (y * PictureWidth + x) * 4))); };
    Require(picture.size() == 54 + PictureWidth * Height * 4 && shown(10, 100) > 100 && shown(Width + 8 + 10, 40) > 100 && shown(Width + 8 + 10, 100) == 0, "the picture does not show both captures");

    const auto replaced = compareSides(tool, root, good, writeSide(root, "replaced", Other, {.darkFrom = Height / 2, .shading = "00000000000000ee"}), " --all");
    requireLines("a capture whose shading ran another program", replaced, 1, 5);
    Expect(replaced.lines[1], {"\"a\":\"0.0.20\"", "\"role\":\"other_pass\"", "\"results\":[{\"name\":\"color0\",\"findings\":[{\"is\":\"dark\",\"in\":\"b\"", "\"reads\":[{\"name\":\"pixel image 0\",\"findings\":[{\"is\":\"dark\",\"in\":\"b\"", "\"written_by\":[{\"pass\":\"0.0.10\",\"is\":\"unmatched\"},{\"pass\":\"0.0.10\",\"is\":\"unmatched\"}]"});
    Expect(replaced.lines[4], {"\"compared\":3,\"alike\":2,", "\"other_pass\":1,", "\"only_in\":[1,1],", "\"first\":\"0.0.20\"}"});
    const auto everything = compareSides(tool, root, good, {root / "dark capture", root / "dark"}, " --all");
    requireLines("a list of every differing pass", everything, 1, 5);
    Expect(everything.lines[2], {"\"a\":\"0.0.20\",\"b\":\"0.0.22\",\"does\":\"draw\",\"role\":\"inherits\"", "\"written_by\":[{\"pass\":\"0.0.10\",\"is\":\"differs\"},{\"pass\":\"0.0.12\",\"is\":\"differs\"}]"});

    const auto unlit = compareSides(tool, root, good, writeSide(root, "unlit", Other, {.lights = 0.0f}));
    requireLines("a capture whose lights are empty", unlit, 1, 3);
    Expect(unlit.lines[1], {"\"role\":\"outside\"", "\"results\":[{\"name\":\"compute image 0\",\"findings\":[{\"is\":\"empty\",\"in\":\"b\",\"share\":1}]", "\"reads\":[{\"name\":\"compute buffer 0\",\"findings\":[{\"is\":\"empty\",\"in\":\"b\",\"share\":1}]", "\"written_by\":[null,null]}],\"constants\""});
    const auto overwritten = compareSides(tool, root, writeSide(root, "unlit first", Good, {.lights = 0.0f, .written = 2.0f}), writeSide(root, "broken", Other, {.written = std::numeric_limits<float>::quiet_NaN()}));
    requireLines("a capture whose lights the CPU breaks", overwritten, 1, 3);
    Expect(overwritten.lines[1], {"\"role\":\"outside\"", "\"is\":\"not_numbers\",\"in\":\"b\"", "\"written_by\":[{\"pass\":\"cpu.0\",\"is\":\"cpu\"},{\"pass\":\"cpu.0\",\"is\":\"cpu\"}]}],"});

    const auto limited = compareSides(tool, root, good, {root / "dark capture", root / "dark"}, " --limit 0");
    requireLines("a comparison that lists nothing", limited, 1, 3);
    Expect(limited.lines[2], {"\"introduces\":0,\"outside\":0,\"other_pass\":0,\"inherits\":0,\"not_listed\":2,"});
    const auto late = compareSides(tool, root, good, good, " --frame-b 1");
    Require(late.code == 2 && late.errors.find("record b holds no pass of frame 1") != std::string::npos, "a frame the record lacks exited with " + std::to_string(late.code) + ": " + late.errors);
    Require(RunTool(tool, root, QuotedPath(good.record) + " " + QuotedPath(good.record)).code == 2, "a comparison without captures did not fail");
    auto text = TextOf(good.record / "passes.jsonl");
    for (auto at = text.find(",\"content_before\""); at != std::string::npos; at = text.find(",\"content_before\"")) text.erase(at, text.find(",\"pages\"", at) - at);
    std::ofstream(good.record / "passes.jsonl", std::ios::binary | std::ios::trunc) << text;
    const auto empty = compareSides(tool, root, good, good);
    Require(empty.code == 2 && empty.errors.find("--pass-content all") != std::string::npos, "a record without content exited with " + std::to_string(empty.code) + ": " + empty.errors);
}

int testReplays(const std::filesystem::path& tool, const std::filesystem::path& replay, const std::filesystem::path& capture, const std::filesystem::path& root) {
    if (!std::filesystem::exists(capture / "calls.bin")) return Skipped;
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto record = [&](const std::string& name) {
        const auto log = root / (name + ".log");
        const auto code = ExitCode(QuotedPath(replay) + " " + QuotedPath(capture) + " --passes " + QuotedPath(root / name) + " --pass-size draw --pass-content all > " + QuotedPath(root / (name + ".json")) + " 2> " + QuotedPath(log));
        Require(code == 0, "the replay exited with " + std::to_string(code) + ": " + TextOf(log));
        return Side{capture, root / name};
    };
    const auto good = record("good");
    const auto alike = compareSides(tool, root, good, good);
    requireLines("one replay beside itself", alike, 0, 2);
    const auto text = TextOf(good.record / "passes.jsonl");
    constexpr std::string_view Vertex = "{\"stage\":\"vertex\",\"address\":";
    const auto at = text.find(Vertex);
    Require(at != std::string::npos, "the record names no vertex program");
    char program[17];
    std::snprintf(program, sizeof(program), "%llx", std::stoull(text.substr(at + Vertex.size(), 20)));
#ifdef _WIN32
    _putenv_s("APS5_SKIP_SHADER", program);
#else
    setenv("APS5_SKIP_SHADER", program, 1);
#endif
    const auto skipped = compareSides(tool, root, good, record("without draws"));
    Require(skipped.code == 1 && skipped.lines.size() >= 3, "a replay without draws exited with " + std::to_string(skipped.code) + ": " + skipped.errors);
    Expect(skipped.lines[1], {"\"does\":\"draw\",\"role\":\"introduces\"", "\"name\":\"color0\""});
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 5) return testReplays(argv[1], argv[2], argv[3], argv[4]);
        if (argc != 3) return 2;
        testSurfaces();
        testBuffers();
        testSequences();
        testCaptures(argv[1], argv[2]);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    return 1;
}
