#include "RecordedScene.hpp"
#include <cstdio>
#include <exception>
#include <set>

namespace {

using namespace AgcDriver;
using namespace AgcDriver::RecordTests;

constexpr SceneLayout Memory{0x300000000ull, 0x300000000ull, 0x300010000ull, 0x300040000ull, 0x300080000ull};
constexpr std::uint64_t Heap = 0x3000f0000ull;
constexpr std::uint64_t BlockBytes = 65536;
constexpr std::uint64_t ShadePages = Width * Height * 4u / PageBytes;
constexpr std::uint64_t ShadeExtent = (ShadePages * PageBytes + BlockBytes - 1u) / BlockBytes * BlockBytes / PageBytes;

float gradientAt(std::uint32_t x, std::uint32_t y) {
    return static_cast<float>(1u + x + y);
}

std::uint64_t drawnPages() {
    const auto axes = Graphics::ColorTargetLayout(Width, Height, Graphics::ColorTileMode::RenderTarget, 4).AxisOffsets();
    std::set<std::uint64_t> pages;
    for (std::uint32_t y = 0; y < Height; ++y) {
        for (std::uint32_t x = 0; x < Width; ++x) pages.insert(axes.Offset(x, y) / PageBytes);
    }
    return pages.size();
}

void writeRun(const std::filesystem::path& root) {
    std::vector<std::byte> snapshot(SceneLayout::Bytes);
    WriteCapture(root / "capture", Memory.base, snapshot);
    std::filesystem::create_directories(root / "record");
    RecordWriter record(root / "record", Memory.base, snapshot);
    const auto shade = NumberList(ImageAt(Memory.shade));
    record.Inputs("{\"set\":\"00000000000000aa\",\"stage\":\"compute\",\"raw\":1,\"buffers\":[" + BufferAt(Memory.lights, 256, 1) + "," + BufferAt(Memory.sums, 4096, 2) + "],\"images\":[[" + shade + ",2]]}");
    record.Inputs("{\"set\":\"00000000000000bb\",\"stage\":\"pixel\",\"buffers\":[" + BufferAt(Heap, 32u << 20u, 1) + "],\"images\":[[" + shade + ",1]]}");
    for (const auto& line : {WorkLine("0.0.10", "pixel", "00000000000000bb"), WorkLine("0.0.20", "compute", "00000000000000aa"), WorkLine("0.0.30", "pixel", "00000000000000bb"), WorkLine("0.1.10", "compute", "00000000000000aa")}) record.Inputs(line);
    const auto store = [](float value) { return [value](std::span<std::byte> memory) { StoreImage(Memory, memory, [value](auto, auto) { return value; }); }; };
    const auto draw = ProgramFields("pixel", "00000000000000bb") + TargetFields(Memory.color);
    const auto dispatch = ProgramFields("compute", "00000000000000aa");
    record.Pass("cpu.0", "cpu", "", [](std::span<std::byte> memory) { Memory.Store(memory, Memory.lights, 2.0f); });
    record.Pass("0.0.10", "draw", draw, [](std::span<std::byte> memory) { StoreTarget(Memory, memory, gradientAt); });
    record.Pass("0.0.20", "dispatch", dispatch + ",\"arguments\":" + std::to_string(Memory.sums) + ",\"groups\":[4,3,1]", store(1.0f));
    record.Pass("0.0.30", "draw", draw, [](std::span<std::byte>) {});
    record.Pass("0.0.40", "flip", "", [](std::span<std::byte>) {});
    record.NextFrame();
    record.Pass("0.1.10", "dispatch", dispatch + ",\"empty\":1,\"groups\":[64,64,1]", store(2.0f));
    record.Finish("census");
}

std::string memoryLine(const std::string& frame, std::uint64_t unit, const std::vector<std::uint64_t>& counts) {
    static constexpr std::array Names{"touched", "read", "read_only_as_large_buffers", "bound_for_stores", "changed_by_gpu", "changed_by_cpu", "cpu_to_gpu", "gpu_only", "gpu_to_cpu_at_most"};
    auto line = "{\"kind\":\"memory\",\"frame\":" + frame + ",\"unit_bytes\":" + std::to_string(unit) + ",\"gpu_visible\":" + std::to_string(SceneLayout::Bytes);
    for (std::size_t name = 0; name < Names.size(); ++name) line += ",\"" + std::string(Names[name]) + "\":" + std::to_string(counts.at(name) * unit);
    return line + "}";
}

void requireLine(const ToolOutput& output, std::size_t index, const std::string& expected) {
    Require(output.lines.at(index) == expected, "expected " + expected + " but line " + std::to_string(index) + " is " + output.lines.at(index));
}

void testCensus(const std::filesystem::path& tool, const std::filesystem::path& root) {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    writeRun(root);
    const auto output = RunTool(tool, root, QuotedPath(root / "record") + " --capture " + QuotedPath(root / "capture"));
    Require(output.code == 0 && output.lines.size() == 8, "the census exited with " + std::to_string(output.code) + " and " + std::to_string(output.lines.size()) + " lines: " + output.errors);

    const std::string rest = ",\"skipped\":0,\"target_changes\":";
    requireLine(output, 0, "{\"kind\":\"work\",\"frame\":0,\"passes\":4,\"programs\":2,\"draws\":2,\"indexed\":0,\"instanced\":0,\"indirect_draws\":0,\"dispatches\":1,\"indirect_dispatches\":1,\"groups\":12,\"dispatches_up_to\":[[1,0],[8,0],[64,1],[512,0],[4096,0],[32768,0],[null,0]],\"empty\":0" + rest + "1,\"kind_changes\":2,\"through_pointers\":1}");
    requireLine(output, 1, "{\"kind\":\"work\",\"frame\":1,\"passes\":1,\"programs\":1,\"draws\":0,\"indexed\":0,\"instanced\":0,\"indirect_draws\":0,\"dispatches\":1,\"indirect_dispatches\":0,\"groups\":4096,\"dispatches_up_to\":[[1,0],[8,0],[64,0],[512,0],[4096,1],[32768,0],[null,0]],\"empty\":1" + rest + "0,\"kind_changes\":1,\"through_pointers\":1}");

    const auto drawn = drawnPages();
    const auto target = Graphics::ColorTargetLayout(Width, Height, Graphics::ColorTileMode::RenderTarget, 4).Bytes() / PageBytes;
    const std::uint64_t heap = 16;
    requireLine(output, 2, memoryLine("0", PageBytes, {2 + ShadeExtent + target + heap, 1 + ShadeExtent + heap, heap, 1 + ShadeExtent + target, drawn + ShadePages, 1, 1, 1 + ShadeExtent + target + heap, drawn + ShadePages}));
    requireLine(output, 3, memoryLine("0", BlockBytes, {10, 5, 1, 8, 7, 1, 1, 9, 7}));
    requireLine(output, 4, memoryLine("1", PageBytes, {2 + ShadeExtent, 1, 0, 1 + ShadeExtent, ShadePages, 0, 0, 1 + ShadeExtent, ShadePages}));
    requireLine(output, 5, memoryLine("1", BlockBytes, {5, 1, 0, 4, 3, 0, 0, 4, 3}));
    requireLine(output, 7, memoryLine("null", BlockBytes, {10, 5, 1, 8, 7, 1, 1, 9, 7}));
    Require(RunTool(tool, root, QuotedPath(root / "record")).code == 2, "a call without a capture was taken");
}

}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        testCensus(argv[1], argv[2]);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    return 1;
}
