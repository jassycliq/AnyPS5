#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TESTS_PASSRECORDFIXTURE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TESTS_PASSRECORDFIXTURE_HPP

#include "../tools/PassRecord.hpp"
#include "prx/libSceAgcDriver/Execution/include/PageDigest.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace AgcDriver::RecordTests {

inline constexpr std::uint64_t PageBytes = GuestMemory::DigestPageBytes;

inline void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

inline std::string QuotedPath(const std::filesystem::path& path) {
    return "\"" + path.string() + "\"";
}

inline int ExitCode(std::string command) {
#ifdef _WIN32
    command = "\"" + command + "\"";
    return std::system(command.c_str());
#else
    const auto status = std::system(command.c_str());
    return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

inline std::string TextOf(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

struct ToolOutput {
    int code;
    std::vector<std::string> lines;
    std::string errors;
};

inline ToolOutput RunTool(const std::filesystem::path& tool, const std::filesystem::path& directory, const std::string& arguments) {
    const auto out = directory / "compare.jsonl";
    const auto errors = directory / "compare.log";
    ToolOutput result{ExitCode(QuotedPath(tool) + " " + arguments + " > " + QuotedPath(out) + " 2> " + QuotedPath(errors)), {}, TextOf(errors)};
    std::ifstream file(out);
    for (std::string line; std::getline(file, line);) result.lines.push_back(line);
    return result;
}

inline void Expect(const std::string& line, std::initializer_list<std::string_view> parts) {
    for (const auto part : parts) Require(line.find(part) != std::string::npos, "expected " + std::string(part) + " in " + line);
}

class RecordWriter {
public:
    using Change = std::function<void(std::span<std::byte>)>;

    RecordWriter(const std::filesystem::path& directory, std::uint64_t base, std::vector<std::byte> snapshot, const std::string& reference = {}) : base(base), memory(std::move(snapshot)), content(directory / "content") {
        lines.open(directory / "passes.jsonl", std::ios::trunc);
        pages.open(directory / "pages.bin", std::ios::trunc | std::ios::binary);
        inputs.open(directory / "inputs.jsonl", std::ios::trunc);
        lines << "{\"kind\":\"start\",\"version\":1,\"page_bytes\":4096,\"ranges\":1,\"range_bytes\":" << memory.size() << ",\"range_pages\":" << memory.size() / PageBytes << ",\"size\":\"draw\",\"digest\":\"0123456789abcdef\"" << (reference.empty() ? "" : ",\"reference\":\"" + reference + "\"") << "}\n";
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

    void Inputs(std::string_view line) { inputs << line << "\n"; }
    void NextFrame() { ++frame; }

    void Finish(const std::string& digest) {
        lines << "{\"kind\":\"end\",\"frames\":1,\"digest\":\"" << digest << "\"}\n";
        content.Finish("{\"pass_content\":1}\n");
        lines.close();
        pages.close();
        inputs.close();
    }

private:
    std::pair<std::uint64_t, std::uint64_t> store(std::span<const std::byte> before, std::span<const std::byte> after) {
        const auto previous = groups;
        for (std::size_t offset = 0; offset < before.size(); offset += PageBytes) {
            if (std::ranges::equal(before.subspan(offset, PageBytes), after.subspan(offset, PageBytes))) continue;
            groups = previous + 1;
            content.WriteDelta(groups, 0, base + offset, after.subspan(offset, PageBytes));
        }
        return {previous, groups};
    }

    void write(const std::string& id, const std::string& kind, const std::string& fields, std::span<const std::byte> before, std::span<const std::byte> after) {
        std::uint64_t count = 0;
        for (std::size_t offset = 0; offset < before.size(); offset += PageBytes) {
            const std::array<std::uint64_t, 3> words{base + offset, GuestMemory::PageDigest(before.data() + offset, PageBytes), GuestMemory::PageDigest(after.data() + offset, PageBytes)};
            if (words[1] == words[2]) continue;
            pages.write(reinterpret_cast<const char*>(words.data()), sizeof(words));
            ++count;
        }
        lines << "{\"pass\":\"" << id << "\",\"kind\":\"" << kind << "\",\"frame\":" << frame << fields << ",\"pages\":" << count << ",\"pages_at\":" << listed << ",\"digest\":\"0\"}\n";
        listed += count;
    }

    std::uint64_t base;
    std::vector<std::byte> memory;
    FrameCaptureWriter content;
    std::ofstream lines;
    std::ofstream pages;
    std::ofstream inputs;
    std::uint64_t frame = 0;
    std::uint64_t groups = 0;
    std::uint64_t listed = 0;
};

inline void WriteCapture(const std::filesystem::path& directory, std::uint64_t base, std::span<const std::byte> snapshot) {
    FrameCaptureWriter writer(directory);
    writer.WriteRange(base, snapshot.size(), FrameRangeKind::Watched, 3, FrameRangeAccess::Readable | FrameRangeAccess::Writable | FrameRangeAccess::Gpu | FrameRangeAccess::GpuWritable);
    writer.WriteSnapshot(base, snapshot);
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\"}\n");
}

}

#endif
