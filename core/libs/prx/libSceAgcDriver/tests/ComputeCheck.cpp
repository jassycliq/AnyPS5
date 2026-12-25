#include "RecordedScene.hpp"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <exception>
#include <set>

namespace {

using namespace AgcDriver;
using namespace AgcDriver::RecordTests;

using Words = std::vector<std::uint32_t>;

constexpr std::uint64_t Memory = 0x300000000ull;
constexpr std::uint64_t Output = Memory + 0x10000u;
constexpr std::uint64_t Label = Output + 0x1800u;
constexpr std::uint64_t Program = Memory + 0x30000u;
constexpr std::uint64_t Unknown = Memory + 0x31000u;
constexpr std::uint32_t Groups = 8;
constexpr std::uint32_t GroupThreads = 32;
constexpr std::uint32_t Threads = Groups * GroupThreads;
constexpr std::uint32_t LastGroupThreads = 20;
constexpr std::uint32_t FullGroups = 0x8005;
constexpr std::uint32_t PartialGroups = 0x8007;
constexpr std::uint32_t WrittenBuffer = 2;
constexpr std::uint32_t ReadWrittenBuffer = 3;
constexpr std::uint32_t AtomicBuffer = 4;
constexpr std::uint32_t ValueStep = 1u << 12u;

const Words StoreValues{
    0x8f038503u,
    0x4a000003u,
    0x34020082u,
    0x3406008cu,
    0x4a040602u,
    0xdc708000u,
    0x00000201u,
    0xbf810000u,
};
const Words UnknownInstruction{0xbf7e0000u, 0xbf810000u};

std::uint32_t low(std::uint64_t address) { return static_cast<std::uint32_t>(address); }
std::uint32_t high(std::uint64_t address) { return static_cast<std::uint32_t>(address >> 32u); }

std::uint32_t firstValue(std::uint32_t pass) { return std::bit_cast<std::uint32_t>(1.0f) + (pass << 23u); }

std::uint32_t valueOf(std::uint32_t pass, std::uint32_t thread) { return firstValue(pass) + thread * ValueStep; }

std::uint64_t wordAt(std::uint32_t thread) { return Output + thread * sizeof(std::uint32_t); }

void storeWord(std::span<std::byte> memory, std::uint64_t address, std::uint32_t value) {
    std::memcpy(memory.data() + (address - Memory), &value, sizeof(value));
}

struct Step {
    std::string pass;
    std::string program;
    RecordWriter::Change card;
    std::uint64_t code = Program;
    std::uint32_t initiator = FullGroups;
    std::uint32_t outputAccess = WrittenBuffer;
    std::string fields;
    bool packet = true;
    bool nextFrame = false;
};

std::uint32_t numberOf(const std::string& pass) { return static_cast<std::uint32_t>(std::stoul(pass.substr(pass.rfind('.') + 1))); }

RecordWriter::Change storing(std::uint32_t pass, std::uint32_t threads = Threads, const RecordWriter::Change& after = {}) {
    return [=](std::span<std::byte> memory) {
        for (std::uint32_t thread = 0; thread < threads; ++thread) storeWord(memory, wordAt(thread), valueOf(pass, thread));
        if (after) after(memory);
    };
}

std::string packetLine(const Step& step) {
    const std::array<std::pair<std::uint32_t, std::uint32_t>, 9> registers{{{0x207, GroupThreads | (LastGroupThreads << 16u)}, {0x208, 1}, {0x209, 1}, {0x20c, low(step.code >> 8u)}, {0x20d, high(step.code >> 8u)}, {0x213, (3u << 1u) | (1u << 7u)}, {0x240, low(Output)}, {0x241, high(Output)}, {0x242, firstValue(numberOf(step.pass))}}};
    std::string text;
    for (const auto& [offset, value] : registers) text += (text.empty() ? "[" : ",[") + std::to_string(offset) + "," + std::to_string(value) + "]";
    return "{\"pass\":\"" + step.pass + "\",\"offset\":0,\"words\":[" + NumberList(Words{0xc0031500u, Groups, 1, 1, step.initiator}) + "],\"shader\":[" + text + "],\"context\":[],\"user_config\":[]}";
}

void writeRun(const std::filesystem::path& root, const std::vector<Step>& steps) {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "record");
    std::vector<std::byte> snapshot(256u * 1024u);
    std::memcpy(snapshot.data() + (Program - Memory), StoreValues.data(), StoreValues.size() * sizeof(std::uint32_t));
    std::memcpy(snapshot.data() + (Unknown - Memory), UnknownInstruction.data(), UnknownInstruction.size() * sizeof(std::uint32_t));
    WriteCapture(root / "capture", Memory, snapshot);
    RecordWriter record(root / "record", Memory, snapshot);
    std::ofstream packets(root / "record" / "packets.jsonl");
    std::set<std::string> programs;
    for (const auto& step : steps) {
        if (step.nextFrame) record.NextFrame();
        if (programs.insert(step.program).second) record.Inputs("{\"set\":\"" + step.program + "\",\"stage\":\"compute\",\"buffers\":[" + BufferAt(Output, Threads * sizeof(std::uint32_t), step.outputAccess) + "]}");
        record.Inputs(WorkLine(step.pass, "compute", step.program));
        if (step.packet) packets << packetLine(step) << "\n";
        record.Pass(step.pass, "dispatch", ProgramFields("compute", step.program) + ",\"groups\":[" + std::to_string(Groups) + ",1,1]" + step.fields, step.card);
    }
    record.Finish("check");
}

const std::string& lineOf(const ToolOutput& output, const std::string& part) {
    const auto found = std::ranges::find_if(output.lines, [&](const std::string& line) { return line.find(part) != std::string::npos; });
    Require(found != output.lines.end(), "no line holds " + part);
    return *found;
}

ToolOutput check(const std::filesystem::path& tool, const std::filesystem::path& root, const std::string& options = {}) {
    return RunTool(tool, root, QuotedPath(root / "record") + " --capture " + QuotedPath(root / "capture") + options);
}

RecordWriter::Change storingWrong(std::uint32_t pass, std::uint32_t thread, std::uint32_t value) {
    return storing(pass, Threads, [=](std::span<std::byte> memory) { storeWord(memory, wordAt(thread), value); });
}

RecordWriter::Change storingLabel(std::uint32_t pass) {
    return storing(pass, Threads, [=](std::span<std::byte> memory) { storeWord(memory, Label, pass); });
}

std::string placed(std::uint64_t address, std::uint32_t before, std::uint32_t interpreter, std::uint32_t card) {
    return "\"first\":{\"address\":" + std::to_string(address) + ",\"before\":" + std::to_string(before) + ",\"interpreter\":" + std::to_string(interpreter) + ",\"card\":" + std::to_string(card) + "}";
}

void testVerdicts(const std::filesystem::path& tool, const std::filesystem::path& root) {
    constexpr std::uint32_t Wrong = 7;
    writeRun(root, {
        {"0.0.1", "00000000000000a1", storing(1)},
        {"0.0.2", "00000000000000a1", storingWrong(2, 10, Wrong)},
        {"0.0.3", "00000000000000a2", storingWrong(3, 5, valueOf(3, 5) + 1u)},
        {"0.0.4", "00000000000000a2", storing(4, Threads, [](std::span<std::byte> memory) {
            storeWord(memory, wordAt(8), valueOf(4, 9));
            storeWord(memory, wordAt(9), valueOf(4, 8));
        })},
        {"0.0.5", "00000000000000b1", storing(5), Unknown},
        {"0.0.6", "00000000000000a1", storing(6, Threads - GroupThreads + LastGroupThreads), Program, PartialGroups},
        {"0.0.7", "00000000000000a1", storing(7), Program, FullGroups, WrittenBuffer, {}, false},
        {"0.0.8", "00000000000000a1", storingLabel(8), Program, FullGroups, WrittenBuffer, ",\"stores\":[[" + std::to_string(Label) + ",4]]"},
        {"0.0.9", "00000000000000a1", storingLabel(9)},
    });
    const auto output = check(tool, root, " --all --jobs 1");
    Require(output.code == 1 && output.lines.size() == 13, "the check of nine dispatches ended with " + std::to_string(output.code) + ": " + output.errors);
    Expect(output.lines[0], {"\"pass\":\"0.0.1\"", "\"program\":\"00000000000000a1\"", "\"verdict\":\"agrees\"", "\"groups\":[8,1,1],\"groups_run\":8", "\"changed_words\":256,\"equal\":256,\"close\":0,\"different\":0"});
    Expect(output.lines[1], {"\"pass\":\"0.0.2\"", "\"verdict\":\"differs\"", "\"equal\":255,\"close\":0,\"different\":1", placed(wordAt(10), valueOf(1, 10), valueOf(2, 10), Wrong), "\"places\":{\"compute buffer 0\":1}"});
    Expect(output.lines[2], {"\"pass\":\"0.0.3\"", "\"verdict\":\"close\"", "\"equal\":255,\"close\":1,\"different\":0"});
    Expect(output.lines[3], {"\"pass\":\"0.0.4\"", "\"verdict\":\"reordered\"", "\"equal\":254,\"close\":0,\"different\":2"});
    Expect(output.lines[4], {"\"pass\":\"0.0.5\"", "\"verdict\":\"stopped\"", "\"stop_offset\":0,\"stop_group\":[4,0,0]"});
    Expect(output.lines[5], {"\"pass\":\"0.0.6\"", "\"verdict\":\"agrees\"", "\"changed_words\":" + std::to_string(Threads - GroupThreads + LastGroupThreads)});
    Expect(output.lines[6], {"\"pass\":\"0.0.7\"", "\"verdict\":\"unknown\""});
    Expect(output.lines[7], {"\"pass\":\"0.0.8\"", "\"verdict\":\"agrees\"", "\"changed_words\":256"});
    Expect(output.lines[8], {"\"pass\":\"0.0.9\"", "\"verdict\":\"differs\"", placed(Label, 8, 8, 9), "\"places\":{\"elsewhere\":1}"});
    Expect(output.lines[9], {"{\"kind\":\"program\",\"program\":\"00000000000000a1\",\"agrees\":3,\"differs\":2,\"unknown\":1}"});
    Expect(output.lines[10], {"{\"kind\":\"program\",\"program\":\"00000000000000a2\",\"close\":1,\"reordered\":1}"});
    Expect(output.lines[11], {"{\"kind\":\"program\",\"program\":\"00000000000000b1\",\"stopped\":1}"});
    Expect(output.lines[12], {"{\"kind\":\"checked\",\"dispatches\":9,\"agrees\":3,\"close\":1,\"differs\":2,\"reordered\":1,\"stopped\":1,\"unknown\":1}"});
    Require(check(tool, root, " --all --jobs 3").lines == output.lines, "three threads list something else than one");

    const auto some = check(tool, root, " --program 00000000000000a2");
    Require(some.code == 0 && some.lines.size() == 4, "a close and a reordered result count as a fault");
    const auto quiet = check(tool, root, " --pass 0.0.1,0.0.6");
    Require(quiet.code == 0 && quiet.lines.size() == 2, "dispatches that agree are listed without --all");
    Expect(quiet.lines[1], {"\"dispatches\":2,\"agrees\":2}"});
}

void testSamples(const std::filesystem::path& tool, const std::filesystem::path& root) {
    constexpr std::uint32_t Wrong = 7;
    constexpr std::uint32_t InSampledGroup = 2 * GroupThreads + 6;
    writeRun(root, {
        {"0.0.1", "00000000000000a1", storingWrong(1, 6, Wrong)},
        {"0.0.2", "00000000000000a1", storingWrong(2, InSampledGroup, Wrong)},
        {"0.0.3", "00000000000000c1", storingWrong(3, InSampledGroup, Wrong), Program, FullGroups, AtomicBuffer},
    });
    const auto sampled = check(tool, root, " --all --most 14 --groups 2");
    Require(sampled.code == 1 && sampled.lines.size() == 6, "the sampled check ended with " + std::to_string(sampled.code) + ": " + sampled.errors);
    Expect(sampled.lines[0], {"\"verdict\":\"agrees\"", "\"groups_run\":2", "\"changed_words\":64"});
    Expect(sampled.lines[1], {"\"verdict\":\"differs\"", "\"groups_run\":2", placed(wordAt(InSampledGroup), valueOf(1, InSampledGroup), valueOf(2, InSampledGroup), Wrong)});
    Expect(sampled.lines[2], {"\"verdict\":\"unsettled\"", "\"groups_run\":2"});
    const auto whole = check(tool, root);
    Expect(whole.lines.back(), {"\"dispatches\":3,\"differs\":3}"});
}

void testChoice(const std::filesystem::path& tool, const std::filesystem::path& root) {
    writeRun(root, {
        {"0.0.1", "00000000000000a1", storing(1)},
        {"0.0.2", "00000000000000a1", storing(2)},
        {"0.0.3", "00000000000000a1", storing(3)},
        {"0.0.4", "00000000000000a1", storing(4)},
        {"0.0.5", "00000000000000a1", storing(5)},
        {"0.0.6", "00000000000000b1", storing(6), Program, FullGroups, WrittenBuffer, {}, true, true},
    });
    const auto spread = check(tool, root, " --all --per-program 2");
    Require(spread.code == 0 && spread.lines.size() == 6, "two dispatches of each program are " + std::to_string(spread.lines.size()) + " lines: " + spread.errors);
    Expect(spread.lines[0], {"\"pass\":\"0.0.2\""});
    Expect(spread.lines[1], {"\"pass\":\"0.0.4\""});
    Expect(spread.lines[2], {"\"pass\":\"0.0.6\"", "\"frame\":1"});
    Expect(check(tool, root, " --frame 1").lines.back(), {"\"dispatches\":1,\"agrees\":1}"});
    Expect(check(tool, root, " --program 00000000000000b,ff").lines.back(), {"\"dispatches\":1,\"agrees\":1}"});
    const auto none = check(tool, root, " --program ff");
    Require(none.code == 2 && none.errors.find("holds no such dispatch") != std::string::npos, "a check of nothing ended with " + std::to_string(none.code));
    for (const std::string options : {" --jobs 0", " --groups 0", " --most 0", " --per-program 0", " --unknown"}) {
        const auto refused = check(tool, root, options);
        Require(refused.code == 2 && refused.errors.starts_with("usage:"), "the check took" + options);
    }
    Require(RunTool(tool, root, QuotedPath(root / "record")).code == 2, "the check ran without a capture");
}

void testMemoryOfTheCard(const std::filesystem::path& tool, const std::filesystem::path& root) {
    writeRun(root, {
        {"0.0.1", "00000000000000d1", storingWrong(1, 3, 7), Program, FullGroups, ReadWrittenBuffer, ",\"gpu_only\":[[" + std::to_string(Output) + "," + std::to_string(wordAt(64)) + "]]"},
        {"0.0.2", "00000000000000d1", storingWrong(2, 80, 7), Program, FullGroups, ReadWrittenBuffer},
    });
    const auto output = check(tool, root, " --all");
    Expect(lineOf(output, "\"pass\":\"0.0.1\""), {"\"verdict\":\"agrees\"", "\"changed_words\":192", "\"reads_what_only_the_card_held\":true"});
    Expect(lineOf(output, "\"pass\":\"0.0.2\""), {"\"verdict\":\"differs\"", "\"changed_words\":192"});
}

void testRecordWithoutContent(const std::filesystem::path& tool, const std::filesystem::path& root) {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "record");
    const std::vector<std::byte> snapshot(256u * 1024u);
    WriteCapture(root / "capture", Memory, snapshot);
    RecordWriter record(root / "record", Memory, snapshot);
    std::ofstream(root / "record" / "packets.jsonl");
    record.Step("0.0.1", "dispatch", ProgramFields("compute", "00000000000000a1") + ",\"groups\":[8,1,1]", snapshot, snapshot, snapshot);
    record.Finish("check");
    const auto output = check(tool, root);
    Require(output.code == 2 && output.errors.find("--pass-content all") != std::string::npos, "a record without content ended with " + std::to_string(output.code) + ": " + output.errors);
}

}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        testVerdicts(argv[1], argv[2]);
        testSamples(argv[1], argv[2]);
        testChoice(argv[1], argv[2]);
        testMemoryOfTheCard(argv[1], argv[2]);
        testRecordWithoutContent(argv[1], argv[2]);
        std::puts("compute check tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    return 1;
}
