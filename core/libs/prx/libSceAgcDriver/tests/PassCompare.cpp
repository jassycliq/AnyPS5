#include "../tools/PassRecord.hpp"
#include "../tools/PassTargets.hpp"
#include "prx/libSceAgcDriver/Execution/include/PageDigest.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace {

using namespace AgcDriver;
using Graphics::ColorTileMode;

constexpr std::uint64_t PageBytes = GuestMemory::DigestPageBytes;
constexpr std::uint64_t Base = 0x300000000ull;
constexpr std::size_t Bytes = 1024 * 1024;
constexpr std::uint64_t ColorAt = Base;
constexpr std::uint64_t DepthAt = Base + 256 * 1024;
constexpr std::uint64_t HtileAt = Base + 448 * 1024;
constexpr std::uint64_t BufferAt = Base + 640 * 1024;
constexpr std::uint32_t Width = 200;
constexpr std::uint32_t Height = 100;
constexpr std::uint32_t ColorSurface2D = 0x09000000u;
constexpr int Skipped = 77;

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::string quotedPath(const std::filesystem::path& path) {
    return "\"" + path.string() + "\"";
}

int exitCode(std::string command) {
#ifdef _WIN32
    command = "\"" + command + "\"";
    return std::system(command.c_str());
#else
    const auto status = std::system(command.c_str());
    return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

std::string textOf(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

struct Output {
    int code;
    std::vector<std::string> lines;
    std::string errors;
};

Output runTool(const std::filesystem::path& tool, const std::filesystem::path& directory, const std::string& arguments) {
    const auto out = directory / "compare.jsonl";
    const auto errors = directory / "compare.log";
    Output result{exitCode(quotedPath(tool) + " " + arguments + " > " + quotedPath(out) + " 2> " + quotedPath(errors)), {}, textOf(errors)};
    std::ifstream file(out);
    for (std::string line; std::getline(file, line);) result.lines.push_back(line);
    return result;
}

void expect(const std::string& line, std::initializer_list<std::string_view> parts) {
    for (const auto part : parts) check(line.find(part) != std::string::npos, "expected " + std::string(part) + " in " + line);
}

class RecordWriter {
public:
    using Change = std::function<void(std::span<std::byte>)>;

    RecordWriter(const std::filesystem::path& directory, const std::string& reference = {}) : memory(Bytes), content(directory / "content") {
        lines.open(directory / "passes.jsonl", std::ios::trunc);
        pages.open(directory / "pages.bin", std::ios::trunc | std::ios::binary);
        lines << "{\"kind\":\"start\",\"version\":1,\"page_bytes\":4096,\"ranges\":1,\"range_bytes\":" << Bytes << ",\"range_pages\":" << Bytes / PageBytes << ",\"size\":\"draw\",\"digest\":\"0123456789abcdef\"" << (reference.empty() ? "" : ",\"reference\":\"" + reference + "\"") << "}\n";
    }

    void Pass(const std::string& id, const std::string& kind, const std::string& fields, const Change& change) {
        const auto before = memory;
        change(memory);
        const auto group = store(before, memory);
        write(id, kind, fields + ",\"content_before\":" + std::to_string(group.first) + ",\"content_after\":" + std::to_string(group.second), before, memory);
    }

    void Step(const std::string& id, const std::string& kind, const std::string& fields, std::span<const std::byte> before, std::span<const std::byte> after, std::span<const std::byte> expected) {
        const auto group = store(expected, after);
        write(id, kind, fields + (group.first == group.second ? "" : ",\"content_differing\":" + std::to_string(group.second)), before, after);
    }

    void Finish(const std::string& digest) {
        lines << "{\"kind\":\"end\",\"frames\":1,\"digest\":\"" << digest << "\"}\n";
        content.Finish("{\"pass_content\":1}\n");
        lines.close();
        pages.close();
    }

private:
    std::pair<std::uint64_t, std::uint64_t> store(std::span<const std::byte> before, std::span<const std::byte> after) {
        const auto previous = groups;
        for (std::size_t offset = 0; offset < Bytes; offset += PageBytes) {
            if (std::ranges::equal(before.subspan(offset, PageBytes), after.subspan(offset, PageBytes))) continue;
            groups = previous + 1;
            content.WriteDelta(groups, 0, Base + offset, after.subspan(offset, PageBytes));
        }
        return {previous, groups};
    }

    void write(const std::string& id, const std::string& kind, const std::string& fields, std::span<const std::byte> before, std::span<const std::byte> after) {
        std::uint64_t count = 0;
        for (std::size_t offset = 0; offset < Bytes; offset += PageBytes) {
            const std::array<std::uint64_t, 3> words{Base + offset, GuestMemory::PageDigest(before.data() + offset, PageBytes), GuestMemory::PageDigest(after.data() + offset, PageBytes)};
            if (words[1] == words[2]) continue;
            pages.write(reinterpret_cast<const char*>(words.data()), sizeof(words));
            ++count;
        }
        lines << "{\"pass\":\"" << id << "\",\"kind\":\"" << kind << "\",\"frame\":0" << fields << ",\"pages\":" << count << ",\"pages_at\":" << listed << ",\"digest\":\"0\"}\n";
        listed += count;
    }

    std::vector<std::byte> memory;
    FrameCaptureWriter content;
    std::ofstream lines;
    std::ofstream pages;
    std::uint64_t groups = 0;
    std::uint64_t listed = 0;
};

std::string colorTarget() {
    const auto size = (Height - 1u) | ((Width - 1u) << 14u);
    const auto layout = (static_cast<std::uint32_t>(ColorTileMode::RenderTarget) << 14u) | ColorSurface2D;
    return ",\"work\":1,\"skipped\":0,\"programs\":[{\"stage\":\"pixel\",\"address\":4096,\"uses\":1,\"hash\":\"00000000000000aa\",\"bytes\":16}],\"targets\":[[792," + std::to_string(ColorAt >> 8u) + "],[795,0],[796,40],[797,0],[912,0],[944," + std::to_string(size) + "],[952," + std::to_string(layout) + "]]";
}

std::string depthTarget() {
    const auto size = (Width - 1u) | ((Height - 1u) << 16u);
    const auto info = 3u | (static_cast<std::uint32_t>(ColorTileMode::Z64KBX) << 4u) | (1u << 29u);
    return ",\"work\":1,\"skipped\":0,\"programs\":[],\"targets\":[[2,0],[5," + std::to_string(HtileAt >> 8u) + "],[7," + std::to_string(size) + "],[16," + std::to_string(info) + "],[17,0],[18," + std::to_string(DepthAt >> 8u) + "],[26,0],[30,0]]";
}

template <class Value>
void storeAt(std::span<std::byte> memory, std::uint64_t address, Value value) {
    std::memcpy(memory.data() + (address - Base), &value, sizeof(value));
}

struct Surfaces {
    Graphics::ColorAxisOffsets color = Graphics::ColorTargetLayout(Width, Height, ColorTileMode::RenderTarget, 4).AxisOffsets();
    Graphics::ColorAxisOffsets depth = Graphics::ColorTargetLayout(Width, Height, ColorTileMode::Z64KBX, 4).AxisOffsets();

    void Fill(std::span<std::byte> memory, std::uint32_t red) const {
        for (std::uint32_t y = 0; y < Height; ++y) {
            for (std::uint32_t x = 0; x < Width; ++x) storeAt(memory, ColorAt + color.Offset(x, y), red | (x << 8u) | (y << 16u) | 0xff000000u);
        }
    }

    void FillDepth(std::span<std::byte> memory) const {
        for (std::uint32_t y = 0; y < Height; ++y) {
            for (std::uint32_t x = 0; x < Width; ++x) storeAt(memory, DepthAt + depth.Offset(x, y), 0.25f + 0.5f * static_cast<float>(x) / Width);
        }
    }
};

std::filesystem::path writeCapture(const std::filesystem::path& root) {
    const auto capture = root / "capture";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    FrameCaptureWriter writer(capture);
    writer.WriteRange(Base, Bytes, FrameRangeKind::Watched, 3, FrameRangeAccess::Readable | FrameRangeAccess::Writable | FrameRangeAccess::Gpu | FrameRangeAccess::GpuWritable);
    writer.WriteSnapshot(Base, std::vector<std::byte>(Bytes));
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\"}\n");
    return capture;
}

struct Scene {
    RecordWriter::Change color;
    RecordWriter::Change depth;
    RecordWriter::Change buffer;
    RecordWriter::Change again;
};

std::filesystem::path writeRecord(const std::filesystem::path& directory, const Scene& scene, const std::string& digest) {
    std::filesystem::create_directories(directory);
    RecordWriter record(directory);
    record.Pass("0.0.10", "draw", colorTarget(), scene.color);
    record.Pass("0.0.20", "draw", depthTarget(), scene.depth);
    record.Pass("0.0.30", "dispatch", ",\"work\":1,\"skipped\":0,\"programs\":[]", scene.buffer);
    record.Pass("0.0.40", "draw", colorTarget(), scene.again);
    record.Pass("0.1.0", "flip", "", [](std::span<std::byte>) {});
    record.Finish(digest);
    return directory;
}

Scene plainScene(const Surfaces& surfaces) {
    return {[&](std::span<std::byte> memory) { surfaces.Fill(memory, 100); }, [&](std::span<std::byte> memory) { surfaces.FillDepth(memory); },
            [](std::span<std::byte> memory) {
                for (std::uint32_t index = 0; index < 2048; ++index) storeAt(memory, BufferAt + index * 4u, 1.0f + static_cast<float>(index));
            },
            [&](std::span<std::byte> memory) { storeAt(memory, ColorAt + surfaces.color.Offset(132, 5), 0xff000000u); }};
}

void testDifferences(const std::filesystem::path& tool, const std::filesystem::path& root) {
    const Surfaces surfaces;
    const auto capture = writeCapture(root);
    const auto plain = plainScene(surfaces);
    const auto reference = writeRecord(root / "reference", plain, "aa");
    const auto same = writeRecord(root / "same", plain, "aa");
    const auto equal = runTool(tool, root, quotedPath(reference) + " " + quotedPath(same) + " --capture " + quotedPath(capture));
    check(equal.code == 0 && equal.lines.size() == 1, "two equal records exited with " + std::to_string(equal.code) + ": " + equal.errors);
    expect(equal.lines[0], {"\"passes\":5,\"same\":5,\"introducing\":0,\"only_inheriting\":0,", "\"first\":\"\",\"first_unmatched\":\"\",\"first_out_of_order\":\"\"", "\"same_final_memory\":true"});

    auto changed = plain;
    changed.color = [&](std::span<std::byte> memory) {
        plain.color(memory);
        storeAt(memory, ColorAt + surfaces.color.Offset(3, 5), 101u | (3u << 8u) | (5u << 16u) | 0xff000000u);
        storeAt(memory, ColorAt + surfaces.color.Offset(130, 5), 100u | (142u << 8u) | (5u << 16u) | 0xff000000u);
        storeAt(memory, ColorAt + surfaces.color.Offset(199, 99), 100u | (199u << 8u) | (99u << 16u));
    };
    changed.depth = [&](std::span<std::byte> memory) {
        plain.depth(memory);
        storeAt(memory, DepthAt + surfaces.depth.Offset(100, 50), std::nextafter(0.5f, 1.0f));
        storeAt(memory, DepthAt + surfaces.depth.Offset(101, 50), std::numeric_limits<float>::quiet_NaN());
        storeAt(memory, HtileAt + 16u, 0xffffffffu);
    };
    changed.buffer = [&](std::span<std::byte> memory) {
        plain.buffer(memory);
        storeAt(memory, BufferAt + 5u * 4u, std::bit_cast<float>(std::bit_cast<std::uint32_t>(6.0f) + 3u));
        storeAt(memory, BufferAt + 8192u, 1u);
    };
    const auto tested = writeRecord(root / "tested", changed, "bb");
    const auto images = root / "images";
    const auto result = runTool(tool, root, quotedPath(reference) + " " + quotedPath(tested) + " --capture " + quotedPath(capture) + " --images " + quotedPath(images));
    check(result.code == 1 && result.lines.size() == 4, "the changed record exited with " + std::to_string(result.code) + " and " + std::to_string(result.lines.size()) + " lines: " + result.errors);
    expect(result.lines[0], {"\"pass\":\"0.0.10\",\"kind\":\"draw\"", "\"unwritten\":0,\"unexpected\":0,\"inherited\":0,\"programs\":[\"pixel:00000000000000aa\"]", "\"surfaces\":[{\"name\":\"color0\",\"address\":" + std::to_string(ColorAt) + ",\"width\":200,\"height\":100,\"format\":\"8_8_8_8 unorm\",\"different_texels\":3,", "\"steps\":[1,0,1,1,0,0],\"most_steps\":255,\"most_difference\":1,", "\"not_numbers\":0,\"bounds\":[3,5,199,99]"});
    check(result.lines[0].find("other_memory") == std::string::npos, "the pages of a decoded target are also listed as other memory: " + result.lines[0]);
    expect(result.lines[1], {"\"pass\":\"0.0.20\"", "\"name\":\"depth\"", "\"format\":\"32 float\",\"different_texels\":2,", "\"steps\":[1,0,0,0,0,1]", "\"not_numbers\":1,\"bounds\":[100,50,101,50]", "\"metadata\":[{\"name\":\"htile\",\"first_page\":" + std::to_string(HtileAt) + ",\"runs\":1,\"pages\":1,\"bytes\":4096,\"different_bytes\":4,\"different_words\":1"});
    expect(result.lines[2], {"\"pass\":\"0.0.30\",\"kind\":\"dispatch\"", "\"introduced\":2,\"unwritten\":0,\"unexpected\":1,", "\"other_memory\":{\"first_page\":" + std::to_string(BufferAt) + ",\"runs\":2,\"pages\":2,", "\"different_words\":2,\"steps\":{\"f32\":[1,1,0,0,0,0]"});
    expect(result.lines[3], {"\"passes\":5,\"same\":1,\"introducing\":3,\"only_inheriting\":1,\"introduced_pages\":7,\"inherited_pages\":1,", "\"first\":\"0.0.10\"", "\"content\":\"0.0.10,0.0.20,0.0.30\"", "\"same_final_memory\":false"});

    const auto image = textOf(images / ("0.0.10-color0-300000000.bmp"));
    constexpr std::uint32_t PreviewWidth = 3 * Width + 16;
    const auto pixel = [&](std::uint32_t x, std::uint32_t y) { return std::array<int, 3>{static_cast<unsigned char>(image.at(54 + (y * PreviewWidth + x) * 4 + 2)), static_cast<unsigned char>(image.at(54 + (y * PreviewWidth + x) * 4 + 1)), static_cast<unsigned char>(image.at(54 + (y * PreviewWidth + x) * 4))}; };
    check(image.size() == 54 + PreviewWidth * Height * 4, "the preview holds " + std::to_string(image.size()) + " bytes");
    check(pixel(130, 5) == std::array{100, 130, 5} && pixel(Width + 8 + 130, 5) == std::array{100, 142, 5}, "the preview does not show the reference beside the tested texels");
    check(pixel(2 * (Width + 8) + 130, 5)[0] > 64 && pixel(2 * (Width + 8) + 131, 5)[0] == 0, "the preview does not mark the texels that differ");
}

void testUnmatched(const std::filesystem::path& tool, const std::filesystem::path& root) {
    const auto capture = writeCapture(root);
    const Surfaces surfaces;
    const auto reference = writeRecord(root / "reference", plainScene(surfaces), "aa");
    const auto shorter = root / "shorter";
    std::filesystem::create_directories(shorter);
    RecordWriter record(shorter);
    record.Pass("0.0.10", "draw", colorTarget(), [](std::span<std::byte>) {});
    record.Pass("7.0.0", "dispatch", "", [](std::span<std::byte>) {});
    record.Finish("bb");
    const auto result = runTool(tool, root, quotedPath(reference) + " " + quotedPath(shorter));
    check(result.code == 1 && result.lines.size() == 2, "a record with other passes exited with " + std::to_string(result.code) + ": " + result.errors);
    expect(result.lines[0], {"\"pass\":\"0.0.10\"", "\"introduced\":28,\"unwritten\":28,\"unexpected\":0,\"inherited\":0"});
    expect(result.lines[1], {"\"passes\":1,\"same\":0,\"introducing\":1,", "\"only_in_reference\":4,\"only_in_tested\":1,\"first\":\"0.0.10\",\"first_unmatched\":\"0.0.20\",\"first_out_of_order\":\"0.0.20\""});

    const auto other = root / "other";
    std::filesystem::copy(reference, other, std::filesystem::copy_options::recursive);
    auto text = textOf(other / "passes.jsonl");
    text.replace(text.find("0123456789abcdef"), 16, "fedcba9876543210");
    std::ofstream(other / "passes.jsonl", std::ios::binary | std::ios::trunc) << text;
    const auto refused = runTool(tool, root, quotedPath(reference) + " " + quotedPath(other));
    check(refused.code == 2 && refused.errors.find("start from different memory") != std::string::npos, "records of two captures exited with " + std::to_string(refused.code) + ": " + refused.errors);
    std::ofstream(other / "passes.jsonl", std::ios::binary | std::ios::trunc) << text.substr(0, text.rfind("{\"kind\":\"end\""));
    const auto unfinished = runTool(tool, root, quotedPath(reference) + " " + quotedPath(other));
    check(unfinished.code == 2 && unfinished.errors.find("did not finish") != std::string::npos, "an unfinished record exited with " + std::to_string(unfinished.code) + ": " + unfinished.errors);
    check(runTool(tool, root, quotedPath(reference)).code == 2 && runTool(tool, root, quotedPath(reference) + " " + quotedPath(shorter) + " --images " + quotedPath(root / "images")).code == 2, "a command without a second record or without the images' capture did not fail");
}

void testStepped(const std::filesystem::path& tool, const std::filesystem::path& root) {
    const auto capture = writeCapture(root);
    const Surfaces surfaces;
    const auto reference = writeRecord(root / "reference", plainScene(surfaces), "aa");
    const auto directory = root / "stepped";
    std::filesystem::create_directories(directory);
    RecordWriter record(directory, "aa");
    std::vector<std::byte> before(Bytes);
    auto expected = before;
    surfaces.Fill(expected, 100);
    auto after = expected;
    storeAt(after, ColorAt + surfaces.color.Offset(60, 60), 104u | (60u << 8u) | (60u << 16u) | 0xff000000u);
    record.Step("0.0.10", "draw", colorTarget(), before, after, expected);
    before = expected;
    surfaces.FillDepth(expected);
    record.Step("0.0.20", "draw", depthTarget(), before, expected, expected);
    before = expected;
    plainScene(surfaces).buffer(expected);
    after = expected;
    std::memcpy(after.data() + (BufferAt - Base), before.data() + (BufferAt - Base), PageBytes);
    record.Step("0.0.30", "dispatch", ",\"work\":1,\"skipped\":0,\"programs\":[],\"out_of_step\":[[" + std::to_string(BufferAt) + ",4096]]", before, after, after);
    before = expected;
    plainScene(surfaces).again(expected);
    record.Step("0.0.40", "draw", colorTarget(), before, expected, expected);
    record.Step("0.1.0", "flip", "", expected, expected, expected);
    record.Finish("aa");
    const auto result = runTool(tool, root, quotedPath(reference) + " " + quotedPath(directory) + " --capture " + quotedPath(capture));
    check(result.code == 1 && result.lines.size() == 2, "the stepped record exited with " + std::to_string(result.code) + ": " + result.errors);
    expect(result.lines[0], {"\"pass\":\"0.0.10\"", "\"introduced\":1,\"unwritten\":0,\"unexpected\":0,\"inherited\":0", "\"different_texels\":1,", "\"steps\":[0,1,0,0,0,0],\"most_steps\":4,", "\"bounds\":[60,60,60,60]"});
    expect(result.lines[1], {"\"passes\":5,\"same\":3,\"introducing\":1,\"only_inheriting\":1,\"introduced_pages\":1,\"inherited_pages\":1,"});
    const auto unrelated = writeRecord(root / "unrelated", plainScene(surfaces), "bb");
    const auto refused = runTool(tool, root, quotedPath(unrelated) + " " + quotedPath(directory));
    check(refused.code == 2 && refused.errors.find("stepped from another reference") != std::string::npos, "a record stepped from another reference exited with " + std::to_string(refused.code) + ": " + refused.errors);
}

using Registers = std::vector<std::pair<std::uint32_t, std::uint32_t>>;

Registers colorRegisters(std::uint32_t format, std::uint32_t number, std::uint32_t swap, ColorTileMode mode, std::uint32_t width, std::uint32_t height, std::uint32_t levels = 1, std::uint32_t level = 0) {
    return {{0x318, static_cast<std::uint32_t>(ColorAt >> 8u)}, {0x31b, level << 26u}, {0x31c, (format << 2u) | (number << 8u) | (swap << 11u)}, {0x31d, 0}, {0x3b0, (height - 1u) | ((width - 1u) << 14u) | ((levels - 1u) << 28u)}, {0x3b8, (static_cast<std::uint32_t>(mode) << 14u) | ColorSurface2D}};
}

TexelDifference compareTexel(const Registers& registers, const std::array<std::uint32_t, 4>& reference, const std::array<std::uint32_t, 4>& tested) {
    const auto decoded = DecodeTargets(registers);
    check(decoded.surfaces.size() == 1 && decoded.skipped.empty(), "a color target was not decoded" + (decoded.skipped.empty() ? std::string() : ": " + decoded.skipped[0]));
    const auto& surface = decoded.surfaces[0];
    std::vector<std::byte> left(surface.layout.Bytes()), right(surface.layout.Bytes());
    const auto offset = surface.layout.AxisOffsets().Offset(surface.width - 1u, surface.height - 1u);
    std::memcpy(left.data() + offset, reference.data(), surface.format.bytes);
    std::memcpy(right.data() + offset, tested.data(), surface.format.bytes);
    SurfacePreview preview;
    const auto result = CompareSurface(surface, left, right, &preview);
    check(result.texels == static_cast<std::uint64_t>(surface.width) * surface.height && preview.pixels.size() == static_cast<std::size_t>(preview.width) * preview.height * 4u, "a surface's size and its preview do not match");
    return result;
}

void testFormats() {
    struct Row {
        std::uint32_t format, number;
        std::array<std::uint32_t, 4> reference, tested;
        std::uint64_t steps;
        double value;
    };
    const std::vector<Row> rows{
        {1, 0, {10}, {12}, 2, 2.0 / 255.0},
        {3, 1, {0x80ff}, {0x8001}, 2, 2.0 / 127.0},
        {5, 4, {0x00050003}, {0x00090003}, 4, 4.0},
        {5, 5, {0x0001ffff}, {0x00010002}, 3, 3.0},
        {5, 7, {0x3c00}, {0x3c01}, 1, 1.0 / 1024.0},
        {5, 7, {0x8000}, {0x0000}, 0, 0.0},
        {6, 7, {0x3c0u}, {0x3c0u | (0x1e0u << 22u)}, 0x1e0, 1.0},
        {7, 7, {0x1e0u}, {0x1e1u}, 1, 1.0 / 32.0},
        {9, 0, {0x3ffu << 20u}, {0x3feu << 20u}, 1, 1.0 / 1023.0},
        {10, 6, {0x00ff0000}, {0x00fe0000}, 1, 1.0 / 255.0},
        {11, 7, {0, 0x3f800000}, {0, 0x3f800010}, 16, 16.0 * std::ldexp(1.0, -23)},
        {12, 7, {0, 0x3c000000}, {0, 0xbc000000}, 0x7800, 2.0},
        {14, 4, {0, 0, 0, 7}, {0, 0, 0, 9}, 2, 2.0},
        {16, 0, {0x07e0}, {0x07c0}, 1, 1.0 / 63.0},
        {17, 0, {0x8000}, {0x0000}, 1, 1.0},
        {19, 0, {0x1000}, {0x3000}, 2, 2.0 / 15.0},
    };
    for (const auto& row : rows) {
        for (const auto mode : {ColorTileMode::Linear, ColorTileMode::RenderTarget}) {
            const auto name = "format " + std::to_string(row.format) + " number type " + std::to_string(row.number);
            const auto difference = compareTexel(colorRegisters(row.format, row.number, 0, mode, 70, 37), row.reference, row.tested);
            check(difference.mostSteps == row.steps && std::abs(difference.mostValue - row.value) < 1e-9, name + " differs by " + std::to_string(difference.mostSteps) + " steps and " + std::to_string(difference.mostValue) + ", expected " + std::to_string(row.steps) + " and " + std::to_string(row.value));
            check(difference.different == (row.steps == 0 ? 0u : 1u) && (row.steps == 0 || difference.bounds == std::array<std::uint32_t, 4>{69, 36, 69, 36}), name + " does not place the texel that differs");
        }
    }
    const auto level = DecodeTargets(colorRegisters(10, 0, 0, ColorTileMode::RenderTarget, 1024, 512, 4, 2)).surfaces.at(0);
    const auto mips = Graphics::ComputeElementMipLayout(Graphics::TextureTileMode::kR64KBX, 4, 1024, 512, 4);
    check(level.width == 256 && level.height == 128 && level.address == ColorAt + mips[2].tiledOffset, "a color target's mip level is not placed in its chain");
    const auto refused = [](Registers registers, std::uint32_t offset, std::uint32_t bits) {
        for (auto& [known, value] : registers) value |= known == offset ? bits : 0u;
        const auto decoded = DecodeTargets(registers);
        return decoded.surfaces.empty() && decoded.skipped.size() == 1;
    };
    const auto plain = colorRegisters(10, 0, 0, ColorTileMode::RenderTarget, 64, 64);
    check(refused(plain, 0x31d, 2u << 15u) && refused(plain, 0x31c, 7u << 8u) && refused(colorRegisters(10, 0, 0, ColorTileMode::RenderTarget, 64, 64, 7, 6), 0x31b, 0), "a multisampled target, an unknown format or a level in the mip tail was decoded");
}

int testReplays(const std::filesystem::path& tool, const std::filesystem::path& replay, const std::filesystem::path& capture, const std::filesystem::path& root) {
    if (!std::filesystem::exists(capture / "calls.bin")) return Skipped;
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto record = [&](const std::string& name, const std::string& options = " --pass-size draw --pass-content all") {
        const auto directory = root / name;
        const auto log = root / (name + ".log");
        const auto code = exitCode(quotedPath(replay) + " " + quotedPath(capture) + " --gpu-passes " + quotedPath(directory) + options + " > " + quotedPath(root / (name + ".json")) + " 2> " + quotedPath(log));
        check(code == 0, "the replay exited with " + std::to_string(code) + ": " + textOf(log));
        return directory;
    };
    const auto reference = record("reference");
    const auto equal = runTool(tool, root, quotedPath(reference) + " " + quotedPath(record("again")) + " --capture " + quotedPath(capture));
    check(equal.code == 0, "two replays of one capture differ: " + (equal.lines.empty() ? equal.errors : equal.lines[0]));

    const auto text = textOf(reference / "passes.jsonl");
    constexpr std::string_view Vertex = "{\"stage\":\"vertex\",\"address\":";
    const auto at = text.find(Vertex);
    check(at != std::string::npos, "the record names no vertex program");
    char program[17];
    std::snprintf(program, sizeof(program), "%llx", std::stoull(text.substr(at + Vertex.size(), 20)));
#ifdef _WIN32
    _putenv_s("APS5_SKIP_SHADER", program);
#else
    setenv("APS5_SKIP_SHADER", program, 1);
#endif
    const auto images = root / "images";
    for (const auto& tested : {record("without draws"), record("stepped without draws", " --pass-reference " + quotedPath(reference))}) {
        const auto result = runTool(tool, root, quotedPath(reference) + " " + quotedPath(tested) + " --capture " + quotedPath(capture) + " --images " + quotedPath(images));
        check(result.code == 1 && result.lines.size() == 4, tested.string() + " exited with " + std::to_string(result.code) + " and " + std::to_string(result.lines.size()) + " lines: " + result.errors);
        expect(result.lines[0], {"\"surfaces\":[{\"name\":\"color0\"", "\"different_texels\":4096,\"share\":0.5,", "\"bounds\":[0,0,126,63]"});
        expect(result.lines[1], {"\"surfaces\":[{\"name\":\"depth\"", "\"different_texels\":4096,\"share\":0.5,", "\"bounds\":[0,0,126,63]", "\"metadata\":[{\"name\":\"htile\""});
        expect(result.lines[3], {"\"introducing\":3,", tested.filename() == "without draws" ? "\"same_final_memory\":false" : "\"same_final_memory\":true"});
    }
    std::size_t shapes = 0;
    for (const auto& image : std::filesystem::directory_iterator(images)) {
        const auto bytes = textOf(image.path());
        constexpr std::uint32_t PanelWidth = 128, PreviewWidth = 3 * PanelWidth + 16, Rows = 64;
        check(bytes.size() == 54 + PreviewWidth * Rows * 4, image.path().string() + " holds " + std::to_string(bytes.size()) + " bytes");
        for (std::uint32_t y = 0; y < Rows; ++y) {
            for (std::uint32_t x = 0; x < PanelWidth; ++x) check((bytes[54 + (y * PreviewWidth + x) * 4] != 0) == (x < 2 * y + 1), image.path().string() + " does not show the drawn triangle at " + std::to_string(x) + ", " + std::to_string(y));
        }
        ++shapes;
    }
    check(shapes == 3, "the comparison wrote " + std::to_string(shapes) + " images");
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 5) {
            const auto code = testReplays(argv[1], argv[2], argv[3], argv[4]);
            std::puts(code == Skipped ? "skipped, the capture was not made" : "pass compare replay tests passed");
            return code;
        }
        if (argc != 3) {
            std::fprintf(stderr, "usage: agc_pass_compare_tests <agc_pass_compare> [<agc_frame_replay> <capture>] <work directory>\n");
            return 2;
        }
        const std::filesystem::path root(argv[2]);
        testFormats();
        testDifferences(argv[1], root / "differences");
        testUnmatched(argv[1], root / "unmatched");
        testStepped(argv[1], root / "stepped");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        return 1;
    }
    std::puts("pass compare tests passed");
    return 0;
}
