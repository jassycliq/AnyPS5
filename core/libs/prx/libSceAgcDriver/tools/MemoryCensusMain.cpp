#include "CaptureClocks.hpp"
#include "MemoryCensus.hpp"
#include <array>
#include <cmath>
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

constexpr const char* Usage = "usage: agc_memory_census <capture directory> [--clocks] [--out <file>]\n";
constexpr std::size_t ClocksPerKind = 16;
constexpr std::uint64_t RepeatedCopies = 4;
constexpr std::array<const char*, AgcDriverTools::ClockPaces> PaceNames{"steady", "timed", "uneven"};
constexpr std::array<const char*, 4> FormatNames{"f32", "f64", "u32", "u64"};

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

std::string real(double value, int digits = 9) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.*g", digits, value);
    return text;
}

std::string describe(const AgcDriverTools::CaptureClock& clock) {
    const bool whole = clock.format == AgcDriverTools::ClockFormat::Unsigned32 || clock.format == AgcDriverTools::ClockFormat::Unsigned64;
    auto text = "{\"kind\":\"clock\",\"pace\":\"" + std::string(PaceNames[static_cast<std::size_t>(clock.pace)]) + "\",\"format\":\"" + FormatNames[static_cast<std::size_t>(clock.format)] + "\",\"copies\":" + number(clock.copies) +
                ",\"address\":" + number(clock.address) + ",\"rate\":" + real(clock.rate) + ",\"lag\":" + number(clock.lag) + ",\"skipped\":" + number(clock.skipped) + ",\"steady_error\":" + real(clock.steadyError, 3) + ",\"timed_error\":" + (std::isfinite(clock.timedError) ? real(clock.timedError, 3) : "null") + ",\"before\":" + (clock.before ? real(*clock.before, 17) : "null") + ",\"readings\":[";
    bool first = true;
    for (const auto& reading : clock.readings) {
        text += (first ? "[" : ",[") + number(reading.frame) + "," + (whole ? number(reading.bits) : real(reading.value, clock.format == AgcDriverTools::ClockFormat::Float32 ? 9 : 17)) + "]";
        first = false;
    }
    return text + "]}\n";
}

std::string describe(const AgcDriverTools::FrameSignature& signature) {
    auto text = "{\"kind\":\"signature\",\"frame\":" + number(signature.frame) + ",\"values\":[";
    bool first = true;
    for (const auto& [value, copies] : signature.values) {
        text += (first ? "[" : ",[") + real(value) + "," + number(copies) + "]";
        first = false;
    }
    return text + "]}\n";
}

template <typename Write>
void writeClocks(const AgcDriver::FrameCaptureReader& reader, const Write& write) {
    const auto found = AgcDriverTools::FindCaptureClocks(reader);
    std::string seconds;
    for (const auto time : found.seconds) seconds += (seconds.empty() ? "" : ",") + real(time, 7);
    std::array<std::uint64_t, AgcDriverTools::ClockPaces> sequences{};
    std::array<std::uint64_t, AgcDriverTools::ClockPaces> repeated{};
    for (const auto& clock : found.clocks) {
        ++sequences[static_cast<std::size_t>(clock.pace)];
        if (clock.copies >= RepeatedCopies) ++repeated[static_cast<std::size_t>(clock.pace)];
    }
    auto summary = "{\"kind\":\"clocks\",\"time\":\"" + std::string(found.guestTime ? "title" : "host") + "\",\"seconds\":[" + seconds + "],\"changed_lines\":" + number(found.changedLines);
    for (std::size_t pace = 0; pace < PaceNames.size(); ++pace) summary += ",\"" + std::string(PaceNames[pace]) + "\":{\"sequences\":" + number(sequences[pace]) + ",\"repeated\":" + number(repeated[pace]) + "}";
    summary += "}\n";
    write(summary);
    for (const auto& signature : found.signatures) write(describe(signature));
    std::array<std::array<std::size_t, FormatNames.size()>, PaceNames.size()> shown{};
    for (const auto& clock : found.clocks) {
        if (++shown[static_cast<std::size_t>(clock.pace)][static_cast<std::size_t>(clock.format)] <= ClocksPerKind) write(describe(clock));
    }
    std::fputs(summary.c_str(), stderr);
}

int run(const std::vector<std::filesystem::path>& arguments) {
    std::filesystem::path capture;
    std::filesystem::path output;
    bool clocks = false;
    bool valid = true;
    for (std::size_t index = 0; index < arguments.size(); ++index) {
        if (arguments[index] == "--out" && index + 1 < arguments.size()) output = arguments[++index];
        else if (arguments[index] == "--clocks") clocks = true;
        else if (capture.empty() && !arguments[index].empty() && !arguments[index].string().starts_with("--")) capture = arguments[index];
        else valid = false;
    }
    if (!valid || capture.empty()) {
        std::fputs(Usage, stderr);
        return 2;
    }
    const AgcDriver::FrameCaptureReader reader(capture);
    std::ofstream file;
    if (!output.empty()) {
        file.open(output, std::ios::binary | std::ios::trunc);
        if (!file) throw std::runtime_error("memory census: cannot open " + output.string());
    }
    const auto write = [&](const std::string& text) {
        if (output.empty()) std::fwrite(text.data(), 1, text.size(), stdout);
        else file.write(text.data(), static_cast<std::streamsize>(text.size()));
    };
    const auto finish = [&] {
        if (output.empty()) return;
        file.close();
        if (!file) throw std::runtime_error("memory census: cannot write " + output.string());
    };
    if (clocks) {
        writeClocks(reader, write);
        finish();
        return 0;
    }
    const auto census = AgcDriverTools::TakeMemoryCensus(reader);
    auto header = reader.Header().empty() ? std::string("null") : reader.Header();
    std::erase(header, '\n');
    write("{\"kind\":\"capture\",\"frames\":" + number(census.frames) + ",\"truncated\":" + (reader.Truncated() ? "1" : "0") + ",\"header\":" + header + "}\n");
    for (const auto& range : census.ranges) write(describe(range));
    for (const auto& submit : census.submits) write(describe(submit));
    for (const auto& writes : census.writes) write(describe(writes));
    finish();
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
