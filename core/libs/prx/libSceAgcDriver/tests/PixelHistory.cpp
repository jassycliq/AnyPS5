#include "RecordedScene.hpp"
#include <cstdio>
#include <exception>

namespace {

using namespace AgcDriver;
using namespace AgcDriver::RecordTests;

constexpr SceneLayout Memory{0x300000000ull, 0x300000000ull, 0x300010000ull, 0x300040000ull, 0x300080000ull};
constexpr std::uint32_t ShadowFrom = 128;

float litAt(std::uint32_t x, std::uint32_t) {
    return x < ShadowFrom ? 0.5f : 0.0f;
}

void writeRun(const std::filesystem::path& root) {
    std::vector<std::byte> snapshot(SceneLayout::Bytes);
    StoreImage(Memory, snapshot, [](auto, auto) { return 0.25f; });
    StoreTarget(Memory, snapshot, [](auto, auto) { return 1.0f; });
    for (std::uint32_t light = 0; light < 64; ++light) Memory.Store(snapshot, Memory.lights + light * 4u, 2.0f);
    WriteCapture(root / "capture", Memory.base, snapshot);
    std::filesystem::create_directories(root / "record");
    RecordWriter record(root / "record", Memory.base, snapshot);
    const auto shade = NumberList(ImageAt(Memory.shade));
    record.Inputs("{\"set\":\"00000000000000aa\",\"stage\":\"compute\",\"buffers\":[" + BufferAt(Memory.lights, 256, 1) + "],\"images\":[[" + shade + ",2]]}");
    record.Inputs("{\"set\":\"00000000000000bb\",\"stage\":\"pixel\",\"images\":[[" + shade + ",1]]}");
    for (const auto& line : {WorkLine("0.0.10", "compute", "00000000000000aa"), WorkLine("0.0.20", "pixel", "00000000000000bb"), WorkLine("0.1.10", "pixel", "00000000000000bb")}) record.Inputs(line);
    record.Pass("0.0.10", "dispatch", ProgramFields("compute", "00000000000000aa"), [](std::span<std::byte> memory) { StoreImage(Memory, memory, litAt); });
    record.Pass("0.0.20", "draw", ProgramFields("pixel", "00000000000000bb") + TargetFields(Memory.color), [](std::span<std::byte> memory) { StoreTarget(Memory, memory, [](auto x, auto y) { return 3.0f * litAt(x, y); }); });
    record.Pass("0.0.30", "flip", "", [](std::span<std::byte>) {});
    record.NextFrame();
    record.Pass("0.1.10", "draw", ProgramFields("pixel", "00000000000000bb") + TargetFields(Memory.color), [](std::span<std::byte> memory) { StoreTarget(Memory, memory, [](auto x, auto y) { return x < ShadowFrom ? 3.0f * litAt(x, y) : 7.0f; }); });
    record.Finish("history");
}

ToolOutput follow(const std::filesystem::path& tool, const std::filesystem::path& root, const std::string& options) {
    return RunTool(tool, root, QuotedPath(root / "record") + " --capture " + QuotedPath(root / "capture") + options);
}

void requireLines(const std::string& name, const ToolOutput& output, int code, std::size_t lines) {
    Require(output.code == code && output.lines.size() == lines, name + " exited with " + std::to_string(output.code) + " and " + std::to_string(output.lines.size()) + " lines: " + (output.lines.empty() ? output.errors : output.lines.front()));
}

void testHistory(const std::filesystem::path& tool, const std::filesystem::path& root) {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    writeRun(root);

    const auto places = follow(tool, root, " --frame 0 --at 0.25,0.5 --at 0.75,0.5");
    requireLines("a lit and a shadowed place", places, 0, 6);
    Expect(places.lines[0], {"{\"kind\":\"change\",\"at\":[0.25,0.5],\"pass\":\"0.0.10\",\"does\":\"dispatch\",\"work\":1,", "\"name\":\"compute image 0\",\"address\":" + std::to_string(Memory.shade) + ",\"size\":[256,144,1],",
                             "\"texel\":[64,72],\"start\":{\"value\":[0.25],\"bits\":\"3e800000\"},\"before\":{\"value\":[0.25],\"bits\":\"3e800000\"},\"after\":{\"value\":[0.5],\"bits\":\"3f000000\"}",
                             "\"reads\":[{\"name\":\"compute buffer 0\",\"holds\":{\"address\":" + std::to_string(Memory.lights) + ",\"bytes\":256,", "\"written_by\":null}]}"});
    Expect(places.lines[1], {"\"at\":[0.75,0.5],\"pass\":\"0.0.10\"", "\"after\":{\"value\":[0],\"bits\":\"00000000\"}"});
    Expect(places.lines[2], {"\"at\":[0.25,0.5],\"pass\":\"0.0.20\",\"does\":\"draw\"", "\"name\":\"color0\"", "\"start\":{\"value\":[1],", "\"after\":{\"value\":[1.5],",
                             "\"reads\":[{\"name\":\"pixel image 0\",\"address\":" + std::to_string(Memory.shade), "\"holds\":{\"value\":[0.5],\"bits\":\"3f000000\"},\"changed_by\":\"0.0.10\"}]}"});
    Expect(places.lines[3], {"\"at\":[0.75,0.5],\"pass\":\"0.0.20\"", "\"after\":{\"value\":[0],", "\"holds\":{\"value\":[0],\"bits\":\"00000000\"},\"changed_by\":\"0.0.10\"}]}"});
    Require(places.lines[4] == "{\"kind\":\"place\",\"at\":[0.25,0.5],\"passes\":3,\"changes\":2}", "the first place ends with " + places.lines[4]);

    const auto second = follow(tool, root, " --frame 1 --at 0.25,0.5 --at 0.75,0.5 --reads 0");
    requireLines("the frame that only changes the shadow", second, 0, 3);
    Expect(second.lines[0], {"\"at\":[0.75,0.5],\"pass\":\"0.1.10\"", "\"before\":{\"value\":[0],", "\"after\":{\"value\":[7],\"bits\":\"40e00000\"}}"});
    requireLines("a place that no pass changes", follow(tool, root, " --frame 1 --at 0.25,0.5"), 1, 1);
    requireLines("surfaces of another shape", follow(tool, root, " --shape 1:1 --at 0.25,0.5"), 1, 1);
    Require(follow(tool, root, " --at 1.5,0.5").code == 2, "a place outside the picture was taken");
    Require(follow(tool, root, "").code == 2, "a history without a place did not fail");
}

}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        testHistory(argv[1], argv[2]);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    return 1;
}
