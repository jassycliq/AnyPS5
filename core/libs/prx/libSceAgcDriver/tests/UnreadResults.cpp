#include "RecordedScene.hpp"
#include <algorithm>
#include <cstdio>
#include <exception>

namespace {

using namespace AgcDriver;
using namespace AgcDriver::RecordTests;

constexpr SceneLayout Memory{0x300000000ull, 0x300000000ull, 0x300010000ull, 0x300040000ull, 0x300080000ull};
constexpr std::uint64_t Feedback = 0x300082000ull;
constexpr std::uint64_t Copied = 0x300084000ull;
constexpr std::uint64_t Copy = 0x300086000ull;
constexpr std::uint64_t Pointed = 0x300088000ull;
constexpr std::uint64_t Counters = 0x30008a000ull;
constexpr std::uint64_t LevelReport = 0x30008c000ull;
constexpr std::uint64_t History = 0x30008e000ull;
constexpr std::uint64_t Heap = 0x3000a0000ull;
constexpr std::uint64_t HeapStore = 0x3000a4000ull;
constexpr std::uint64_t Commands = 0x3000f0000ull;
constexpr std::uint64_t CalledCommands = 0x3000f1000ull;
constexpr std::uint64_t ChainedCommands = 0x3000f2000ull;
constexpr std::uint32_t ChainedBuffer = 1u << 20u;
constexpr std::uint32_t HeapBytes = 32u << 20u;
constexpr std::uint32_t LevelReportBytes = 0x840;
constexpr std::uint64_t CounterReady = 1ull << 63u;

std::uint32_t low(std::uint64_t address) { return static_cast<std::uint32_t>(address); }
std::uint32_t high(std::uint64_t address) { return static_cast<std::uint32_t>(address >> 32u); }

using Words = std::vector<std::uint32_t>;

void addPacket(Words& words, std::uint32_t opcode, std::initializer_list<std::uint32_t> body) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(body.size() - 1u) << 16u) | (opcode << 8u));
    words.insert(words.end(), body);
}

Words calledWords() {
    Words words;
    for (int report = 0; report < 2; ++report) addPacket(words, 0x8e, {LevelReportBytes, low(LevelReport), high(LevelReport), 1u << 19u});
    return words;
}

Words chainedWords() {
    Words words;
    addPacket(words, 0x20, {1u << 16u, low(Counters), high(Counters)});
    return words;
}

Words commandWords() {
    Words words;
    addPacket(words, 0x50, {0, low(Copied), high(Copied), low(Copy), high(Copy), 512});
    addPacket(words, 0x3f, {low(CalledCommands), high(CalledCommands), static_cast<std::uint32_t>(calledWords().size())});
    addPacket(words, 0x46, {0x139, low(Counters), high(Counters)});
    addPacket(words, 0x2d, {3, 2});
    addPacket(words, 0x46, {0x139, low(Counters + 8), high(Counters + 8)});
    addPacket(words, 0x3f, {low(ChainedCommands), high(ChainedCommands), static_cast<std::uint32_t>(chainedWords().size()) | ChainedBuffer});
    return words;
}

void writeCapture(const std::filesystem::path& directory, std::span<const std::byte> snapshot) {
    FrameCaptureWriter writer(directory);
    writer.WriteRange(Memory.base, snapshot.size(), FrameRangeKind::Watched, 3, FrameRangeAccess::Readable | FrameRangeAccess::Writable | FrameRangeAccess::Gpu | FrameRangeAccess::GpuWritable);
    writer.WriteSnapshot(Memory.base, snapshot);
    FrameCall submit;
    submit.kind = FrameCallKind::Submit;
    submit.address = Commands;
    submit.size = commandWords().size();
    writer.WriteCall(submit);
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\"}\n");
}

void writeRun(const std::filesystem::path& root) {
    std::vector<std::byte> snapshot(SceneLayout::Bytes);
    for (const auto& [address, words] : {std::pair(Commands, commandWords()), std::pair(CalledCommands, calledWords()), std::pair(ChainedCommands, chainedWords())}) std::memcpy(snapshot.data() + (address - Memory.base), words.data(), words.size() * sizeof(std::uint32_t));
    Memory.Store(snapshot, Counters, CounterReady | 3u);
    Memory.Store(snapshot, Counters + 8u, CounterReady | 7u);
    writeCapture(root / "capture", snapshot);
    std::filesystem::create_directories(root / "record");
    RecordWriter record(root / "record", Memory.base, snapshot);
    const auto shade = NumberList(ImageAt(Memory.shade));
    record.Inputs("{\"set\":\"00000000000000aa\",\"stage\":\"compute\",\"buffers\":[" + BufferAt(Memory.lights, 256, 1) + "," + BufferAt(Memory.sums, 1024, 2) + "," + BufferAt(Feedback, 1024, 4) + "," + BufferAt(Copied, 512, 2) + "," + BufferAt(Heap, HeapBytes, 2) + "],\"images\":[[" + shade + ",2]]}");
    record.Inputs("{\"set\":\"00000000000000bb\",\"stage\":\"pixel\",\"buffers\":[" + BufferAt(Feedback, 1024, 4) + "],\"images\":[[" + shade + ",1]]}");
    record.Inputs("{\"set\":\"00000000000000cc\",\"stage\":\"compute\",\"raw\":1,\"buffers\":[" + BufferAt(History, 256, 1) + "]}");
    record.Inputs("{\"set\":\"00000000000000dd\",\"stage\":\"compute\",\"buffers\":[" + BufferAt(History, 256, 2) + "]}");
    for (const auto& line : {WorkLine("0.0.10", "compute", "00000000000000cc"), WorkLine("0.0.20", "compute", "00000000000000aa"), WorkLine("0.0.30", "pixel", "00000000000000bb"), WorkLine("0.0.50", "compute", "00000000000000dd")}) record.Inputs(line);
    record.Pass("0.0.10", "dispatch", ProgramFields("compute", "00000000000000cc"), [](std::span<std::byte> memory) { Memory.Store(memory, Pointed, 5.0f); });
    record.Pass("0.0.20", "dispatch", ProgramFields("compute", "00000000000000aa"), [](std::span<std::byte> memory) {
        StoreImage(Memory, memory, [](auto x, auto y) { return static_cast<float>(1u + x + y); });
        Memory.Store(memory, Memory.sums, 1.0f);
        Memory.Store(memory, Feedback, 2.0f);
        Memory.Store(memory, Copied, 3.0f);
        Memory.Store(memory, HeapStore, 4.0f);
    });
    record.Pass("0.0.30", "draw", ProgramFields("pixel", "00000000000000bb") + TargetFields(Memory.color), [](std::span<std::byte> memory) {
        StoreTarget(Memory, memory, [](auto, auto) { return 1.0f; });
        Memory.Store(memory, Feedback + 4u, 2.0f);
    });
    record.Pass("0.0.40", "copy", ",\"stores\":[[" + std::to_string(Copy) + ",512],[" + std::to_string(Counters) + ",8],[" + std::to_string(Counters + 8) + ",8]]", [](std::span<std::byte> memory) {
        Memory.Store(memory, Copy, 3.0f);
        Memory.Store(memory, Counters, CounterReady | 10u);
        Memory.Store(memory, Counters + 8u, CounterReady | 25u);
    });
    record.NextFrame();
    record.Pass("0.0.50", "dispatch", ProgramFields("compute", "00000000000000dd"), [](std::span<std::byte> memory) { Memory.Store(memory, History, 6.0f); });
    record.Pass("0.0.60", "flip", "", [](std::span<std::byte>) {});
    record.Finish("unread");
}

const std::string& lineOf(const ToolOutput& output, std::initializer_list<std::string_view> parts) {
    const auto found = std::ranges::find_if(output.lines, [&](const std::string& line) { return std::ranges::all_of(parts, [&](std::string_view part) { return line.find(part) != std::string::npos; }); });
    std::string wanted;
    for (const auto part : parts) wanted += std::string(part) + " ";
    Require(found != output.lines.end(), "no line holds " + wanted);
    return *found;
}

std::string at(std::uint64_t address) {
    return "\"address\":" + std::to_string(address) + ",";
}

std::size_t resultsIn(const ToolOutput& output) {
    return static_cast<std::size_t>(std::ranges::count_if(output.lines, [](const std::string& line) { return line.starts_with("{\"kind\":\"result\""); }));
}

void testResults(const std::filesystem::path& tool, const std::filesystem::path& root) {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    writeRun(root);
    const auto arguments = QuotedPath(root / "record") + " --capture " + QuotedPath(root / "capture");
    const auto output = RunTool(tool, root, arguments);
    Require(output.code == 0, "the tool exited with " + std::to_string(output.code) + ": " + output.errors);
    Require(resultsIn(output) == 8, "expected 8 unread results, not " + std::to_string(resultsIn(output)));

    Expect(output.lines.at(0), {"\"read\":\"never\",\"hand_over\":\"at_label_if_seldom_written\",\"name\":\"color0\"", "\"size\":[256,144,1]", "\"zeros\":0,", "\"does\":\"draw\"", "\"last_pass\":\"0.0.30\"", "\"pixel:00000000000000bb\""});
    Expect(lineOf(output, {at(Memory.sums)}), {"\"read\":\"never\",\"hand_over\":\"in_place\",\"name\":\"compute buffer 1\"", "\"bytes\":1024,", "\"atomic\":false", "\"changed_pages\":1", "\"compute:00000000000000aa\""});
    Expect(lineOf(output, {at(Feedback)}), {"\"read\":\"only_updated\",\"hand_over\":\"in_place\"", "\"atomic\":true", "\"passes\":2", "\"first_pass\":\"0.0.20\",\"last_pass\":\"0.0.30\""});
    Expect(lineOf(output, {at(Copied)}), {"\"read\":\"only_copied\",\"hand_over\":\"in_place\""});
    Expect(lineOf(output, {at(Copy)}), {"\"read\":\"never\",\"hand_over\":\"in_place\",\"name\":\"packet store\"", "\"bytes\":512,", "\"does\":\"copy\""});
    Expect(lineOf(output, {at(HeapStore)}), {"\"read\":\"never\"", "\"name\":\"compute buffer 4 in part\"", "\"bytes\":4096,"});
    Expect(lineOf(output, {at(Pointed)}), {"\"read\":\"never\"", "\"name\":\"other pages\"", "\"compute:00000000000000cc\""});
    Expect(lineOf(output, {at(History)}), {"\"read\":\"only_before\"", "\"frame\":1,"});
    Expect(lineOf(output, {"\"kind\":\"total\",\"read\":\"read\",\"hand_over\":\"at_label\""}), {"\"results\":1}"});
    Expect(lineOf(output, {"\"kind\":\"passes\""}), {"\"passes\":6,\"reading_through_pointers\":1"});
    Expect(lineOf(output, {"\"kind\":\"packets\""}), {"\"submissions\":1", "\"DMA_DATA\":1", "\"EVENT_WRITE\":2", "\"GET_LOD_STATS\":2", "\"INDIRECT_BUFFER\":2", "\"SET_PREDICATION\":1"});
    Expect(lineOf(output, {"\"kind\":\"level_report\""}), {at(LevelReport), "\"bytes\":2112,\"packets\":2,\"written_by\":null"});
    Expect(lineOf(output, {"\"kind\":\"sample_count\""}), {at(Counters), "\"draws\":1,\"samples\":15,\"ready_blocks\":1,\"captured_samples\":4,\"captured_ready_blocks\":1,\"tested_by_the_card\":true"});
    Expect(lineOf(output, {"\"kind\":\"sample_counts\""}), {"\"places\":2,\"pairs\":1,\"with_samples\":1,\"not_ready\":0,\"tested_by_the_card\":1"});

    const auto all = RunTool(tool, root, arguments + " --all");
    Require(resultsIn(all) == 9, "--all lists " + std::to_string(resultsIn(all)) + " results, not 9");
    Expect(lineOf(all, {"\"read\":\"read\""}), {"\"hand_over\":\"at_label\",\"name\":\"compute image 0\"", "\"size\":[256,144,1]"});
    const auto second = RunTool(tool, root, arguments + " --frame 1");
    Require(second.code == 0 && resultsIn(second) == 1, "--frame 1 lists " + std::to_string(resultsIn(second)) + " results, not 1");
    Require(RunTool(tool, root, QuotedPath(root / "record")).code == 2, "a call without a capture was taken");
    Require(RunTool(tool, root, arguments + " --frame one").code == 2, "a frame that is no number was taken");
}

}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        testResults(argv[1], argv[2]);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    return 1;
}
