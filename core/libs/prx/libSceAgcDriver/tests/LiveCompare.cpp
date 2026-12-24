#include "../tools/SurfaceSummary.hpp"
#include "RecordedScene.hpp"
#include <cmath>
#include <cstdio>
#include <optional>

namespace {

using namespace AgcDriver;
using namespace AgcDriver::RecordTests;

constexpr int Skipped = 77;
constexpr SceneLayout Memory{0x300000000ull, 0x300000000ull, 0x300010000ull, 0x300040000ull, 0x300080000ull};
constexpr std::uint64_t History = Memory.base + 0xc0000u;
constexpr std::uint64_t Scratch = Memory.base + 0xd0000u;
constexpr std::uint64_t Total = Memory.base + 0xe0000u;
constexpr std::uint64_t Unrecorded = Memory.base + SceneLayout::Bytes;
constexpr std::uint32_t WallFrom = 176;

float litAt(std::uint32_t x, std::uint32_t y) {
    return 0.5f + 0.001f * static_cast<float>(x + y);
}

float wallAt(std::uint32_t x, std::uint32_t y) {
    return litAt(x, y) * (x < WallFrom ? 1.02f : 0.1f);
}

SurfaceSummary summaryOf(const std::function<float(std::uint32_t, std::uint32_t)>& value) {
    SampledSurface surface{Width, Height, 1, 4, 1, {}, {}};
    std::vector<std::byte> memory(static_cast<std::size_t>(Width) * Height * 4u);
    for (std::uint32_t at = 0; at < Width * Height; ++at) {
        const auto texel = value(at % Width, at / Width);
        std::memcpy(memory.data() + at * 4u, &texel, 4);
    }
    surface.find = [](std::uint32_t x, std::uint32_t y, std::uint32_t) { return std::optional(SurfaceTexel{(static_cast<std::uint64_t>(y) * Width + x) * 4u, 0}); };
    surface.decode = [](const std::byte* element, std::uint32_t) {
        std::array<float, 4> texel{};
        std::memcpy(texel.data(), element, 4);
        return texel;
    };
    const auto summary = SummarizeSurface(surface, [&](std::uint64_t address, std::size_t bytes) -> std::optional<std::vector<std::byte>> {
        if (address + bytes > memory.size()) return std::nullopt;
        const auto begin = memory.begin() + static_cast<std::ptrdiff_t>(address);
        return std::vector<std::byte>(begin, begin + static_cast<std::ptrdiff_t>(bytes));
    }, {8, 8});
    Require(summary.has_value(), "a surface that is held whole has no summary");
    return *summary;
}

void testViews() {
    const auto lit = summaryOf(litAt);
    const auto wall = CompareViews(summaryOf(wallAt), lit, 2.0f);
    Require(std::abs(wall.share - 10.0 / 32.0) < 0.001 && wall.brighterInSecond == 1.0, "a dark wall covers " + std::to_string(wall.share) + " of the view, brighter " + std::to_string(wall.brighterInSecond));
    Require(wall.box == std::array{22.0 / 32.0, 0.0, 1.0, 1.0}, "a dark wall begins at " + std::to_string(wall.box[0]));
    Require(std::abs(wall.means[1][0] / wall.means[0][0] - 10.0) < 0.01, "the means of a dark wall are " + std::to_string(wall.means[0][0]) + " and " + std::to_string(wall.means[1][0]));
    Require(CompareViews(lit, summaryOf(wallAt), 2.0f).brighterInSecond == 0.0, "a wall that turns dark counts as brighter");
    Require(CompareViews(lit, summaryOf([](auto x, auto y) { return 1.9f * litAt(x, y); }), 2.0f).share == 0.0, "a view that is not twice as bright differs");
    Require(CompareViews(summaryOf([](auto x, auto y) { return x < WallFrom ? litAt(x, y) : 0.001f; }), summaryOf([](auto x, auto y) { return x < WallFrom ? litAt(x, y) : 0.008f; }), 2.0f).share == 0.0, "a view differs where it is dark on both sides");
}

void testWords() {
    const auto bytesOf = [](const std::vector<float>& values) {
        std::vector<std::byte> bytes(values.size() * 4u);
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return bytes;
    };
    WordsApart words;
    words.Add(bytesOf({1.0f, 2.0f, 0.0f, 1.0f, 1e-30f, -4.0f}), bytesOf({1.0f, 2.5f, 0.5f, 3.0f, 1e-20f, -1.0f}), 2.0f);
    Require(words.words == 6 && words.changed == 5 && words.apart == 3, "words are counted as " + std::to_string(words.words) + ", " + std::to_string(words.changed) + " changed and " + std::to_string(words.apart) + " apart");
}

struct Scene {
    bool darkWall = false;
    bool reused = false;
    bool secondFrame = false;
    bool heldByHost = false;
};

struct Run {
    std::filesystem::path capture;
    std::filesystem::path stepped;
    std::filesystem::path whole;
};

void reuseMemory(std::span<std::byte> memory) {
    std::ranges::fill(memory.subspan(Memory.shade - Memory.base, Width * Height * 4u), std::byte{0x3f});
    std::ranges::fill(memory.subspan(Scratch - Memory.base, PageBytes), std::byte{0x3f});
}

void storeTotal(std::span<std::byte> memory, std::uint64_t address, float value) {
    for (std::uint64_t at = 0; at < PageBytes; at += sizeof(value)) Memory.Store(memory, address + at, value);
}

void drawFrame(RecordWriter& record, std::uint32_t submission, bool reused) {
    const auto id = [&](std::uint32_t offset) { return "0." + std::to_string(submission) + "." + std::to_string(offset); };
    for (const auto& line : {WorkLine(id(10), "compute", "00000000000000aa"), WorkLine(id(20), "pixel", "00000000000000bb"), WorkLine(id(30), "compute", "00000000000000cc")}) record.Inputs(line);
    record.Pass(id(10), "dispatch", ProgramFields("compute", "00000000000000aa"), [](std::span<std::byte> memory) { StoreImage(Memory, memory, litAt); });
    record.Pass(id(20), "draw", ProgramFields("pixel", "00000000000000bb") + TargetFields(Memory.color), [](std::span<std::byte> memory) { StoreTarget(Memory, memory, [](auto x, auto y) { return 3.0f * litAt(x, y); }); });
    record.Pass(id(30), "dispatch", ProgramFields("compute", "00000000000000cc"), [](std::span<std::byte> memory) {
        for (std::uint32_t row = 0; row < Height; ++row) Memory.Store(memory, Memory.sums + row * 4u, litAt(0, row));
    });
    if (reused) {
        record.Inputs(WorkLine(id(32), "compute", "00000000000000dd"));
        record.Inputs(WorkLine(id(34), "compute", "00000000000000ee"));
        record.Pass(id(32), "dispatch", ProgramFields("compute", "00000000000000dd"), [](std::span<std::byte> memory) { storeTotal(memory, Scratch, 7.0f); });
        record.Pass(id(34), "dispatch", ProgramFields("compute", "00000000000000ee"), [](std::span<std::byte> memory) { storeTotal(memory, Total, 8.0f); });
        record.Pass(id(40), "copy", "", reuseMemory);
    }
    record.Pass(id(50), "flip", "", [](std::span<std::byte>) {});
}

void writeCapture(const std::filesystem::path& directory, std::span<const std::byte> snapshot, bool withUnrecorded, std::span<const std::byte> held) {
    const auto access = FrameRangeAccess::Readable | FrameRangeAccess::Writable | FrameRangeAccess::Gpu | FrameRangeAccess::GpuWritable;
    FrameCaptureWriter writer(directory);
    writer.WriteRange(Memory.base, snapshot.size(), FrameRangeKind::Watched, 0x04, access);
    if (withUnrecorded) writer.WriteRange(Unrecorded, PageBytes, FrameRangeKind::Unwatched, 0x01, access);
    writer.WriteSnapshot(Memory.base, snapshot);
    if (!held.empty()) writer.WriteDelta(1, 0, Memory.color, held);
    writer.Finish(std::string("{\"magic\":\"aps5-frame-capture 1\",\"depth_plane_group\":") + (held.empty() ? "0" : "1") + "}\n");
}

void dropContent(const std::filesystem::path& record) {
    auto text = TextOf(record / "passes.jsonl");
    for (auto at = text.find(",\"content_before\""); at != std::string::npos; at = text.find(",\"content_before\"")) text.erase(at, text.find(",\"pages\"", at) - at);
    std::ofstream(record / "passes.jsonl", std::ios::binary | std::ios::trunc) << text;
}

Run writeRun(const std::filesystem::path& root, const std::string& name, const Scene& scene) {
    Run run{root / (name + " capture"), root / name, root / (name + " whole")};
    std::vector<std::byte> snapshot(SceneLayout::Bytes);
    const auto live = [&](std::uint32_t x, std::uint32_t y) { return scene.darkWall ? wallAt(x, y) : 1.01f * litAt(x, y); };
    StoreImage(Memory, snapshot, live);
    StoreTarget(Memory, snapshot, [&](auto x, auto y) { return 3.0f * live(x, y); });
    for (std::uint32_t row = 0; row < Height; ++row) Memory.Store(snapshot, Memory.sums + row * 4u, live(0, row));
    for (std::uint32_t light = 0; light < 64; ++light) Memory.Store(snapshot, Memory.lights + light * 4u, 2.0f);
    if (scene.reused) {
        reuseMemory(snapshot);
        storeTotal(snapshot, Total, 2.0f);
    }
    std::vector<std::byte> held;
    if (scene.heldByHost) {
        const auto drawn = std::span(snapshot).subspan(static_cast<std::size_t>(Memory.color - Memory.base), static_cast<std::size_t>(Memory.sums - Memory.color));
        held.assign(drawn.begin(), drawn.end());
        std::ranges::fill(drawn, std::byte{0});
    }
    writeCapture(run.capture, snapshot, scene.reused, held);
    for (const auto& directory : {run.stepped, run.whole}) std::filesystem::create_directories(directory);
    RecordWriter record(run.stepped, Memory.base, snapshot);
    const auto shade = NumberList(ImageAt(Memory.shade));
    record.Inputs("{\"set\":\"00000000000000aa\",\"stage\":\"compute\",\"buffers\":[" + BufferAt(Memory.lights, 256, 1) + "," + BufferAt(History, 512, 1) + "],\"images\":[[" + shade + ",2]]}");
    record.Inputs("{\"set\":\"00000000000000bb\",\"stage\":\"pixel\",\"images\":[[" + shade + ",1]]}");
    record.Inputs("{\"set\":\"00000000000000cc\",\"stage\":\"compute\",\"images\":[[" + shade + ",1]],\"buffers\":[" + (scene.reused ? BufferAt(Memory.sums, 4096, 2) : BufferAt(Memory.sums, 1024, 2) + "," + BufferAt(Memory.sums + 1024, 1024, 2)) + "]}");
    if (scene.reused) {
        record.Inputs("{\"set\":\"00000000000000dd\",\"stage\":\"compute\",\"buffers\":[" + BufferAt(Memory.color, Width * Height * 4u, 1) + "," + BufferAt(Scratch, 4096, 2) + "]}");
        record.Inputs("{\"set\":\"00000000000000ee\",\"stage\":\"compute\",\"buffers\":[" + BufferAt(Scratch, 4096, 1) + "," + BufferAt(Unrecorded + 128, 128, 1) + "," + BufferAt(Total, 4096, 2) + "]}");
    }
    record.Pass("cpu.0", "cpu", "", [](std::span<std::byte> memory) { Memory.Store(memory, Memory.lights, 2.5f); });
    drawFrame(record, 0, scene.reused);
    if (scene.secondFrame) {
        record.NextFrame();
        drawFrame(record, 1, scene.reused);
    }
    record.Finish(name);
    RecordWriter whole(run.whole, Memory.base, snapshot);
    whole.Pass("replay", "replay", "", [&](std::span<std::byte> memory) {
        if (scene.reused) {
            reuseMemory(memory);
            storeTotal(memory, Total, 8.0f);
        } else {
            StoreImage(Memory, memory, litAt);
        }
        StoreTarget(Memory, memory, [](auto x, auto y) { return 3.0f * litAt(x, y); });
    });
    whole.Finish(name);
    return run;
}

ToolOutput compareRun(const std::filesystem::path& tool, const std::filesystem::path& root, const Run& run, const std::string& options = {}) {
    return RunTool(tool, root, QuotedPath(run.stepped) + " --capture " + QuotedPath(run.capture) + options);
}

void requireLines(const std::string& name, const ToolOutput& output, int code, std::size_t lines) {
    Require(output.code == code && output.lines.size() == lines, name + " exited with " + std::to_string(output.code) + " and " + std::to_string(output.lines.size()) + " lines: " + (output.errors.empty() && !output.lines.empty() ? output.lines.back() : output.errors));
}

void testRuns(const std::filesystem::path& tool, const std::filesystem::path& root) {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto same = compareRun(tool, root, writeRun(root, "same", {}));
    requireLines("a replay that draws what the title drew", same, 0, 1);
    Require(same.lines[0] == "{\"kind\":\"summary\",\"passes\":4,\"results\":3,\"alike\":3,\"introduces\":0,\"inherits\":0,\"overwritten\":0,\"unread\":0,\"not_listed\":0,\"first\":\"\"}", "a replay that draws what the title drew gives " + same.lines[0]);

    requireLines("a replay that draws what only the host held in the title", compareRun(tool, root, writeRun(root, "held", {.heldByHost = true})), 0, 1);

    const auto images = root / "images";
    const auto wall = writeRun(root, "wall", {.darkWall = true, .secondFrame = true});
    const auto first = compareRun(tool, root, wall, " --frame 0 --images " + QuotedPath(images));
    requireLines("a wall that only the replay lights", first, 1, 2);
    Expect(first.lines[0], {"{\"kind\":\"result\",\"pass\":\"0.0.10\",\"name\":\"compute image 0\",\"role\":\"introduces\",\"does\":\"dispatch\",\"writers\":1,\"first_writer\":\"0.0.10\",\"work\":1,\"skipped\":0,\"program_count\":1,\"programs\":[\"compute:00000000000000aa\"],\"kept\":1,\"share\":0.3125,\"brighter_in_replay\":1,\"box\":[0.6875,0,1,1],\"mean_there\":{\"live\":[", "\"findings\":[{\"is\":\"dark\",\"in\":\"live\",\"share\":", "\"live\":{\"address\":" + std::to_string(Memory.shade) + ",\"size\":[256,144,1]",
                            "\"gone\":{\"count\":0,\"last\":[]},\"read_count\":{\"differs\":0,\"behind\":0,\"gone\":0,\"cpu\":1,\"older\":1,\"alike\":0,\"empty\":1},\"reads\":[{\"name\":\"compute buffer 1\",\"is\":\"older\",\"written_by\":null,\"empty\":true,\"holds\":{\"address\":" + std::to_string(History) + ",\"bytes\":512,\"words\":128,\"zeros\":128,\"not_numbers\":0}},{\"name\":\"compute buffer 0\",\"is\":\"cpu\",\"written_by\":\"cpu.0\",\"holds\":{\"address\":" + std::to_string(Memory.lights) + ",\"bytes\":256,\"words\":64,\"zeros\":0,\"not_numbers\":0}}],\"image\":\"0.0.10-compute-image-0.bmp\"}"});
    Expect(first.lines[1], {"\"passes\":4,\"results\":3,\"alike\":1,\"introduces\":1,\"inherits\":1,\"overwritten\":0,", "\"first\":\"0.0.10\"}"});
    Require(std::filesystem::file_size(images / "0.0.10-compute-image-0.bmp") == 54 + (2 * Width + 8) * Height * 4u, "the picture does not show both sides");
    const auto everything = compareRun(tool, root, wall, " --frame 0 --all");
    requireLines("every result", everything, 1, 4);
    Expect(everything.lines[1], {"\"pass\":\"0.0.20\",\"name\":\"color0\",\"role\":\"inherits\",\"does\":\"draw\"", "\"reads\":[{\"name\":\"pixel image 0\",\"is\":\"differs\",\"written_by\":\"0.0.10\",\"holds\":{", "\"size\":[256,144,1],\"format\":\"format 22\",\"mean\":["});
    Expect(everything.lines[2], {"\"pass\":\"0.0.30\",\"name\":\"compute buffer 0\",\"role\":\"alike\"", "\"live\":{\"address\":" + std::to_string(Memory.sums) + ",\"bytes\":1024,", "\"replay\":{\"address\":"});
    requireLines("a frame that repeats the one before", compareRun(tool, root, wall, " --frame 1"), 0, 1);
    requireLines("a wall under the asked ratio", compareRun(tool, root, wall, " --frame 0 --ratio 20 --limit 0"), 1, 1);

    auto reused = writeRun(root, "reused", {.darkWall = true, .reused = true});
    dropContent(reused.stepped);
    const auto bare = compareRun(tool, root, reused);
    Require(bare.code == 2 && bare.errors.find("--pass-content all") != std::string::npos, "a record without content exited with " + std::to_string(bare.code) + ": " + bare.errors);
    const auto whole = compareRun(tool, root, reused, " --all --after " + QuotedPath(reused.whole));
    requireLines("a wall whose shading was overwritten", whole, 1, 8);
    Expect(whole.lines[0], {"\"pass\":\"0.0.10\",\"name\":\"compute image 0\",\"role\":\"overwritten\"", "\"live\":{\"address\":" + std::to_string(Memory.shade) + ",\"size\":[256,144,1],\"format\":\"format 22\"},\"replay\":null}"});
    Expect(whole.lines[1], {"\"pass\":\"0.0.20\",\"name\":\"color0\",\"role\":\"introduces\"", "\"gone\":{\"count\":1,\"last\":[\"0.0.10\"]},\"read_count\":{\"differs\":0,\"behind\":0,\"gone\":1,\"cpu\":1,\"older\":1,\"alike\":0,\"empty\":1},\"reads\":[{\"name\":\"compute buffer 1\",\"is\":\"older\",\"in\":\"0.0.10\",\"written_by\":null,\"empty\":true,", "{\"name\":\"pixel image 0\",\"is\":\"gone\",\"written_by\":\"0.0.10\",\"holds\":{\"address\":" + std::to_string(Memory.shade) + ",\"size\":[256,144,1],\"format\":\"format 22\"}}", "{\"name\":\"compute buffer 0\",\"is\":\"cpu\",\"in\":\"0.0.10\",\"written_by\":\"cpu.0\""});
    Expect(whole.lines[4], {"\"pass\":\"0.0.34\",\"name\":\"compute buffer 2\",\"role\":\"inherits\"", "\"words\":[1024,1024,1024]", "\"read_count\":{\"differs\":0,\"behind\":1,\"gone\":0,\"cpu\":0,\"older\":1,\"alike\":0,\"empty\":1},\"reads\":[{\"name\":\"compute buffer 0\",\"is\":\"behind\",\"written_by\":\"0.0.32\""});
    Expect(whole.lines[6], {"{\"kind\":\"unrecorded\",\"address\":" + std::to_string(Unrecorded) + ",\"bytes\":4096,\"read_as\":[\"compute buffer 1\"],\"readers\":{\"count\":1,\"last\":[\"0.0.34\"]},\"first_reader\":\"0.0.34\",\"passes_with_raw_pointers\":0}"});
    Expect(whole.lines[7], {"\"introduces\":1,\"inherits\":1,\"overwritten\":2,", "\"first\":\"0.0.20\"}"});
    const auto stepped = compareRun(tool, root, wall, " --after " + QuotedPath(wall.stepped));
    Require(stepped.code == 2 && stepped.errors.find("--pass-size replay") != std::string::npos, "a record of passes given as the whole replay exited with " + std::to_string(stepped.code) + ": " + stepped.errors);
    Require(RunTool(tool, root, QuotedPath(wall.stepped)).code == 2, "a comparison without a capture did not fail");
}

int testReplays(const std::filesystem::path& tool, const std::filesystem::path& replay, const std::filesystem::path& capture, const std::filesystem::path& root) {
    if (!std::filesystem::exists(capture / "calls.bin")) return Skipped;
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto record = [&](const std::string& name, const std::string& options) {
        const auto log = root / (name + ".log");
        const auto code = ExitCode(QuotedPath(replay) + " " + QuotedPath(capture) + " --passes " + QuotedPath(root / name) + options + " > " + QuotedPath(root / (name + ".json")) + " 2> " + QuotedPath(log));
        Require(code == 0, "the replay exited with " + std::to_string(code) + ": " + TextOf(log));
        return root / name;
    };
    const Run run{capture, record("stepped", " --pass-size draw"), record("whole", " --pass-size replay --pass-content all")};
    const auto output = compareRun(tool, root, run, " --after " + QuotedPath(run.whole));
    Require(output.code == 1 && output.lines.size() >= 2, "a frame drawn over a cleared one exited with " + std::to_string(output.code) + ": " + output.errors);
    Expect(output.lines[0], {"\"name\":\"color0\",\"role\":\"introduces\",\"does\":\"draw\"", "\"share\":0.5,\"brighter_in_replay\":0,", "{\"is\":\"dark\",\"in\":\"replay\""});
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 5) return testReplays(argv[1], argv[2], argv[3], argv[4]);
        if (argc != 3) return 2;
        testViews();
        testWords();
        testRuns(argv[1], argv[2]);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    return 1;
}
