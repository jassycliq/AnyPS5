#include "MemoryCensus.hpp"
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

constexpr const char* Usage = "usage: agc_memory_census <capture directory> [--out <file>]\n";

std::string_view rangeName(AgcDriver::FrameRangeKind kind) {
    switch (kind) {
    case AgcDriver::FrameRangeKind::Watched: return "watched";
    case AgcDriver::FrameRangeKind::Unwatched: return "unwatched";
    case AgcDriver::FrameRangeKind::Section: return "section";
    case AgcDriver::FrameRangeKind::Alias: return "alias";
    case AgcDriver::FrameRangeKind::File: return "file";
    case AgcDriver::FrameRangeKind::Host: return "host";
    }
    return "unknown";
}

std::string number(std::uint64_t value) {
    return std::to_string(value);
}

std::string describe(const AgcDriverTools::CensusRange& range) {
    return "{\"kind\":\"range\",\"address\":" + number(range.address) + ",\"bytes\":" + number(range.bytes) + ",\"stored\":" + number(range.storedBytes) + ",\"type\":\"" + std::string(rangeName(range.kind)) +
           "\",\"protection\":" + number(range.protection) + ",\"access\":" + number(range.access) + ",\"late\":" + number(range.late ? 1 : 0) + "}\n";
}

std::string describe(const AgcDriverTools::CensusSubmit& submit) {
    return "{\"kind\":\"submit\",\"ordinal\":" + number(submit.ordinal) + ",\"frame\":" + number(submit.frame) + ",\"queue\":" + number(submit.queue) + ",\"address\":" + number(submit.address) + ",\"dwords\":" + number(submit.dwords) +
           ",\"accepted\":" + number(submit.accepted) + ",\"completed\":" + number(submit.completed) + ",\"time_ns\":" + number(submit.timeNs) + ",\"flip\":" + number(submit.flip ? 1 : 0) + "}\n";
}

std::string describe(const AgcDriverTools::CensusWrites& writes) {
    auto text = "{\"kind\":\"writes\",\"group\":" + number(writes.group) + ",\"ordinal\":" + number(writes.ordinal) + ",\"frame\":" + number(writes.frame) + ",\"accepted\":" + number(writes.accepted) + ",\"completed\":" + number(writes.completed) +
                ",\"time_ns\":" + number(writes.timeNs) + ",\"waits\":" + number(writes.waits) + ",\"pages\":[";
    bool first = true;
    for (const auto& [address, page] : writes.pages) {
        text += (first ? "[" : ",[") + number(address) + "," + number(page.bytes) + "," + number(page.changedBytes) + "," + number(page.changedLines) + "," + (page.fresh ? "1" : "0") + "]";
        first = false;
    }
    return text + "]}\n";
}

int run(const std::vector<std::filesystem::path>& arguments) {
    std::filesystem::path capture;
    std::filesystem::path output;
    bool valid = true;
    for (std::size_t index = 0; index < arguments.size(); ++index) {
        if (arguments[index] == "--out" && index + 1 < arguments.size()) output = arguments[++index];
        else if (capture.empty() && !arguments[index].empty() && !arguments[index].string().starts_with("--")) capture = arguments[index];
        else valid = false;
    }
    if (!valid || capture.empty()) {
        std::fputs(Usage, stderr);
        return 2;
    }
    const AgcDriver::FrameCaptureReader reader(capture);
    const auto census = AgcDriverTools::TakeMemoryCensus(reader);
    std::ofstream file;
    if (!output.empty()) {
        file.open(output, std::ios::binary | std::ios::trunc);
        if (!file) throw std::runtime_error("memory census: cannot open " + output.string());
    }
    const auto write = [&](const std::string& text) {
        if (output.empty()) std::fwrite(text.data(), 1, text.size(), stdout);
        else file.write(text.data(), static_cast<std::streamsize>(text.size()));
    };
    auto header = reader.Header().empty() ? std::string("null") : reader.Header();
    std::erase(header, '\n');
    write("{\"kind\":\"capture\",\"frames\":" + number(census.frames) + ",\"truncated\":" + (reader.Truncated() ? "1" : "0") + ",\"header\":" + header + "}\n");
    for (const auto& range : census.ranges) write(describe(range));
    for (const auto& submit : census.submits) write(describe(submit));
    for (const auto& writes : census.writes) write(describe(writes));
    if (!output.empty()) {
        file.close();
        if (!file) throw std::runtime_error("memory census: cannot write " + output.string());
    }
    std::fprintf(stderr, "{\"frames\":%llu,\"ranges\":%zu,\"submits\":%zu,\"unfinished_submits\":%llu,\"write_groups\":%zu}\n", static_cast<unsigned long long>(census.frames), census.ranges.size(), census.submits.size(),
                 static_cast<unsigned long long>(census.unfinishedSubmits), census.writes.size());
    return 0;
}

std::vector<std::filesystem::path> arguments(int argc, char** argv) {
    std::vector<std::filesystem::path> result;
#ifdef _WIN32
    int count = 0;
    auto** wide = CommandLineToArgvW(GetCommandLineW(), &count);
    if (wide != nullptr) {
        for (int index = 1; index < count; ++index) result.emplace_back(wide[index]);
        LocalFree(wide);
        return result;
    }
#endif
    for (int index = 1; index < argc; ++index) result.emplace_back(argv[index]);
    return result;
}

}

int main(int argc, char** argv) {
    try {
        return run(arguments(argc, argv));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
