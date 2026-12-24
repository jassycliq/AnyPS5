#include "RecordedScene.hpp"
#include <cstdio>
#include <exception>

namespace {

using namespace AgcDriver;
using namespace AgcDriver::RecordTests;

constexpr SceneLayout Memory{0x300000000ull, 0x300000000ull, 0x300010000ull, 0x300040000ull, 0x300080000ull};
constexpr std::uint32_t SumsBytes = 1024;

float gradientAt(std::uint32_t x, std::uint32_t y) {
    return static_cast<float>(1u + x + y);
}

void writeRun(const std::filesystem::path& root) {
    std::vector<std::byte> snapshot(SceneLayout::Bytes);
    StoreImage(Memory, snapshot, gradientAt);
    Memory.Store(snapshot, Memory.lights + 60u, 2.0f);
    WriteCapture(root / "capture", Memory.base, snapshot);
    std::filesystem::create_directories(root / "record");
    RecordWriter record(root / "record", Memory.base, snapshot);
    const auto shade = NumberList(ImageAt(Memory.shade));
    record.Inputs("{\"set\":\"00000000000000aa\",\"stage\":\"compute\",\"buffers\":[" + BufferAt(Memory.lights, 256, 1) + "," + BufferAt(Memory.sums, SumsBytes, 1) + "],\"images\":[[" + shade + ",2]]}");
    record.Inputs("{\"set\":\"00000000000000bb\",\"stage\":\"pixel\",\"images\":[[" + shade + ",1],[0,0,0,0,0,0,0,0,1]]}");
    for (const auto& line : {WorkLine("0.0.10", "pixel", "00000000000000bb"), WorkLine("0.0.20", "compute", "00000000000000aa"), WorkLine("0.0.30", "pixel", "00000000000000bb"), WorkLine("0.1.10", "compute", "00000000000000aa"), WorkLine("0.1.20", "pixel", "00000000000000bb")}) record.Inputs(line);
    record.Pass("0.0.10", "draw", ProgramFields("pixel", "00000000000000bb") + TargetFields(Memory.color), [](std::span<std::byte> memory) {
        StoreTarget(Memory, memory, gradientAt);
        Memory.Store(memory, Memory.sums + SumsBytes, 9.0f);
    });
    record.Pass("0.0.20", "dispatch", ProgramFields("compute", "00000000000000aa"), [](std::span<std::byte> memory) { StoreImage(Memory, memory, [](auto, auto) { return 0.0f; }); });
    record.Pass("0.0.30", "draw", ProgramFields("pixel", "00000000000000bb") + TargetFields(Memory.color), [](std::span<std::byte>) {});
    record.Pass("0.0.40", "flip", "", [](std::span<std::byte>) {});
    record.NextFrame();
    record.Pass("0.1.10", "dispatch", ProgramFields("compute", "00000000000000aa"), [](std::span<std::byte> memory) { StoreImage(Memory, memory, [](auto, auto) { return 0.5f; }); });
    record.Pass("0.1.20", "draw", ProgramFields("pixel", "00000000000000bb") + TargetFields(Memory.color), [](std::span<std::byte>) {});
    record.Finish("empty");
}

ToolOutput list(const std::filesystem::path& tool, const std::filesystem::path& root, const std::string& options) {
    return RunTool(tool, root, QuotedPath(root / "record") + " --capture " + QuotedPath(root / "capture") + options);
}

void requireLines(const std::string& name, const ToolOutput& output, int code, std::size_t lines) {
    Require(output.code == code && output.lines.size() == lines, name + " exited with " + std::to_string(output.code) + " and " + std::to_string(output.lines.size()) + " lines: " + (output.lines.empty() ? output.errors : output.lines.front()));
}

void testInputs(const std::filesystem::path& tool, const std::filesystem::path& root) {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    writeRun(root);

    const auto first = list(tool, root, " --frame 0");
    requireLines("the frame that clears the shade", first, 0, 4);
    Expect(first.lines[0], {"{\"kind\":\"empty\",\"holds\":\"zeros\",\"address\":" + std::to_string(Memory.sums) + ",\"bytes\":" + std::to_string(SumsBytes) + ",\"written_by\":null,\"empty_for\":1,\"read_by\":1,\"first_pass\":\"0.0.20\",\"does\":\"dispatch\",\"name\":\"compute buffer 1\","});
    Expect(first.lines[1], {"\"holds\":\"zeros\",\"address\":" + std::to_string(Memory.shade), "\"size\":[256,144,1]", "\"written_by\":\"0.0.20\",\"empty_for\":1,\"read_by\":2,\"first_pass\":\"0.0.30\",\"does\":\"draw\",\"name\":\"pixel image 0\","});
    Expect(first.lines[2], {"{\"kind\":\"null\",\"passes\":2,\"first_pass\":\"0.0.10\",\"does\":\"draw\",\"name\":\"pixel image 1\",\"program_count\":1,\"programs\":[\"pixel:00000000000000bb\"]}"});
    Require(first.lines[3] == "{\"kind\":\"inputs\",\"passes\":4,\"read\":3,\"empty\":2,\"null\":1,\"unread\":0}", "the first frame ends with " + first.lines[3]);

    const auto second = list(tool, root, " --frame 1 --least 8192");
    requireLines("the frame that gives the shade one value", second, 0, 3);
    Expect(second.lines[0], {"\"holds\":[0.5],\"address\":" + std::to_string(Memory.shade), "\"written_by\":\"0.1.10\",\"empty_for\":1,\"read_by\":1,\"first_pass\":\"0.1.20\""});
    Require(second.lines[2] == "{\"kind\":\"inputs\",\"passes\":2,\"read\":1,\"empty\":1,\"null\":1,\"unread\":0}", "the second frame ends with " + second.lines[2]);
    Require(list(tool, root, " --frame 7").code == 2, "a frame that the record does not hold was taken");
    Require(list(tool, root, " --least many").code == 2, "a size that is no number was taken");
}

}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        testInputs(argv[1], argv[2]);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    return 1;
}
