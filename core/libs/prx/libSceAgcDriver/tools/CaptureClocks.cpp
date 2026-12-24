#include "CaptureClocks.hpp"
#include "MemoryCensus.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace AgcDriverTools {

namespace {

constexpr std::size_t MinimumReadings = 3;
constexpr std::uint32_t MaximumLag = 3;
constexpr std::uint32_t MaximumSkipped = 2;
constexpr double SteadyLimit = 0.02;
constexpr double TimedLimit = 0.25;
constexpr double PrecisionLimit = 0.25;
constexpr std::size_t SignatureCopies = 8;
constexpr std::size_t SignatureValues = 12;
constexpr double SmallestFloat = 0x1p-20;
constexpr double LargestFloat = 0x1p40;
constexpr std::uint64_t LargestUnsigned = std::uint64_t{1} << 62u;
constexpr std::string_view GuestClockKey = "\"guest_clock_us\":[";

struct ChangedLine {
    std::uint64_t address;
    std::uint64_t frame;
    std::array<std::byte, CensusLineBytes> bytes;
};

struct Fit {
    double rate = 0;
    double error = std::numeric_limits<double>::infinity();
};

template <typename Value>
Value load(const ChangedLine& line, std::size_t offset) {
    Value value;
    std::memcpy(&value, line.bytes.data() + offset, sizeof(value));
    return value;
}

bool plausible(double value) {
    return value >= SmallestFloat && value <= LargestFloat;
}

ClockReading reading(const ChangedLine& line, std::size_t offset, ClockFormat format) {
    ClockReading result;
    result.frame = line.frame;
    if (format == ClockFormat::Float32 || format == ClockFormat::Unsigned32) result.bits = load<std::uint32_t>(line, offset);
    else result.bits = load<std::uint64_t>(line, offset);
    if (format == ClockFormat::Float32) result.value = std::bit_cast<float>(static_cast<std::uint32_t>(result.bits));
    else if (format == ClockFormat::Float64) result.value = std::bit_cast<double>(result.bits);
    else result.value = static_cast<double>(result.bits);
    return result;
}

bool accepted(ClockFormat format, const ClockReading& reading) {
    if (format == ClockFormat::Float32 || format == ClockFormat::Float64) return plausible(reading.value);
    if (format == ClockFormat::Unsigned64) return reading.bits > std::numeric_limits<std::uint32_t>::max() && reading.bits < LargestUnsigned && !plausible(std::bit_cast<double>(reading.bits));
    return reading.bits != 0 && !plausible(std::bit_cast<float>(static_cast<std::uint32_t>(reading.bits)));
}

std::optional<std::vector<ClockReading>> risingReadings(std::span<const ChangedLine> versions, std::size_t offset, ClockFormat format, std::size_t minimum) {
    std::vector<ClockReading> readings;
    readings.reserve(versions.size());
    for (const auto& line : versions) {
        const auto next = reading(line, offset, format);
        if (!accepted(format, next)) return std::nullopt;
        if (!readings.empty() && next.bits == readings.back().bits) continue;
        if (!readings.empty() && !(next.value > readings.back().value)) return std::nullopt;
        readings.push_back(next);
    }
    if (readings.size() < minimum) return std::nullopt;
    return readings;
}

double elapsed(const std::vector<ClockReading>& readings, std::size_t index, ClockFormat format) {
    if (format == ClockFormat::Float32 || format == ClockFormat::Float64) return readings[index].value - readings.front().value;
    return static_cast<double>(readings[index].bits - readings.front().bits);
}

Fit fitLine(const std::vector<double>& times, const std::vector<double>& values, double step) {
    const auto count = static_cast<double>(times.size());
    double meanTime = 0;
    double meanValue = 0;
    for (std::size_t index = 0; index < times.size(); ++index) {
        meanTime += times[index] / count;
        meanValue += values[index] / count;
    }
    double spread = 0;
    double product = 0;
    for (std::size_t index = 0; index < times.size(); ++index) {
        spread += (times[index] - meanTime) * (times[index] - meanTime);
        product += (times[index] - meanTime) * (values[index] - meanValue);
    }
    if (!(spread > 0) || !(product > 0) || !(step > 0)) return {};
    Fit fit{product / spread, 0};
    for (std::size_t index = 0; index < times.size(); ++index) {
        const auto distance = std::abs(values[index] - meanValue - fit.rate * (times[index] - meanTime));
        fit.error = std::max(fit.error, distance / (fit.rate * step));
    }
    return fit;
}

bool judge(CaptureClock& clock, const std::vector<double>& seconds, std::size_t first, std::size_t minimum) {
    std::vector<double> frames;
    std::vector<double> values;
    for (auto index = first; index < clock.readings.size(); ++index) {
        frames.push_back(static_cast<double>(clock.readings[index].frame));
        values.push_back(elapsed(clock.readings, index, clock.format));
    }
    const auto steady = fitLine(frames, values, 1);
    Fit timed;
    std::uint32_t timedLag = 0;
    const auto step = seconds.size() < 2 ? 0 : (seconds.back() - seconds.front()) / static_cast<double>(seconds.size() - 1);
    for (std::uint32_t lag = 0; lag <= MaximumLag; ++lag) {
        std::vector<double> times;
        std::vector<double> matched;
        for (auto index = first; index < clock.readings.size(); ++index) {
            const auto frame = clock.readings[index].frame;
            if (frame < lag || frame - lag >= seconds.size()) continue;
            times.push_back(seconds[frame - lag]);
            matched.push_back(values[index - first]);
        }
        if (times.size() < minimum) break;
        const auto fit = fitLine(times, matched, step);
        if (fit.error >= timed.error) continue;
        timed = fit;
        timedLag = lag;
    }
    const auto rounding = clock.format == ClockFormat::Float32 ? clock.readings.back().value * std::numeric_limits<float>::epsilon() / steady.rate : 0;
    const bool isSteady = steady.error <= SteadyLimit + rounding && rounding <= PrecisionLimit;
    const bool isTimed = !isSteady && timed.error <= TimedLimit && timed.error < steady.error / 2;
    if (first != 0 && !isSteady && !isTimed) return false;
    clock.pace = isSteady ? ClockPace::Steady : isTimed ? ClockPace::Timed : ClockPace::Uneven;
    clock.rate = isTimed ? timed.rate : steady.rate;
    clock.lag = isTimed ? timedLag : 0;
    clock.skipped = static_cast<std::uint32_t>(first);
    clock.steadyError = steady.error;
    clock.timedError = timed.error;
    return isSteady || isTimed;
}

std::vector<FrameSignature> frameSignatures(const std::vector<ChangedLine>& lines, std::size_t frames) {
    std::vector<std::vector<std::uint32_t>> written(frames);
    for (const auto& line : lines) {
        for (std::size_t offset = 0; offset < CensusLineBytes; offset += sizeof(std::uint32_t)) {
            const auto bits = load<std::uint32_t>(line, offset);
            if (plausible(std::bit_cast<float>(bits))) written[line.frame].push_back(bits);
        }
    }
    for (auto& values : written) std::ranges::sort(values);
    std::vector<FrameSignature> signatures;
    for (std::size_t frame = 0; frame < frames; ++frame) {
        FrameSignature signature{frame, {}};
        for (auto first = written[frame].begin(); first != written[frame].end();) {
            const auto bits = *first;
            const auto next = std::upper_bound(first, written[frame].end(), bits);
            const auto copies = static_cast<std::size_t>(next - first);
            first = next;
            if (copies < SignatureCopies) continue;
            bool own = true;
            for (std::size_t other = 0; own && other < frames; ++other) {
                if (other == frame) continue;
                const auto elsewhere = std::ranges::equal_range(written[other], bits).size();
                const bool beside = other + 1 == frame || other == frame + 1;
                own = beside ? elsewhere < copies : elsewhere * SignatureCopies <= copies;
            }
            if (own) signature.values.emplace_back(std::bit_cast<float>(bits), copies);
        }
        std::ranges::stable_sort(signature.values, std::ranges::greater{}, [](const auto& value) { return value.second; });
        if (signature.values.size() > SignatureValues) signature.values.resize(SignatureValues);
        signatures.push_back(std::move(signature));
    }
    return signatures;
}

std::vector<double> guestSeconds(std::string_view header, std::size_t count) {
    std::vector<double> seconds;
    const auto key = header.find(GuestClockKey);
    if (key == std::string_view::npos) return seconds;
    const auto* at = header.data() + key + GuestClockKey.size();
    const auto* const end = header.data() + header.size();
    std::uint64_t first = 0;
    while (at != end) {
        std::uint64_t value = 0;
        const auto [next, error] = std::from_chars(at, end, value);
        if (error != std::errc{}) break;
        if (seconds.empty()) first = value;
        seconds.push_back(static_cast<double>(value - first) / 1e6);
        at = next;
        if (at == end || *at != ',') break;
        ++at;
    }
    if (seconds.size() != count) seconds.clear();
    return seconds;
}

}

CaptureClocks FindCaptureClocks(const AgcDriver::FrameCaptureReader& reader) {
    std::vector<ChangedLine> lines;
    std::vector<ChangedLine> held;
    std::unordered_map<std::uint64_t, std::uint64_t> seen;
    const auto census = TakeMemoryCensus(reader, [&](std::uint64_t frame, std::uint64_t page, std::uint64_t changed, const CapturedPages::Content& before, const CapturedPages::Content& after) {
        auto& known = seen[page];
        for (; changed != 0; changed &= changed - 1) {
            const auto bit = changed & (~changed + 1);
            const auto offset = static_cast<std::size_t>(std::countr_zero(changed)) * CensusLineBytes;
            if ((known & bit) == 0) std::memcpy(held.emplace_back(ChangedLine{page + offset, 0, {}}).bytes.data(), before.data() + offset, CensusLineBytes);
            std::memcpy(lines.emplace_back(ChangedLine{page + offset, frame, {}}).bytes.data(), after.data() + offset, CensusLineBytes);
            known |= bit;
        }
    });
    CaptureClocks result;
    result.changedLines = lines.size();
    result.seconds = guestSeconds(reader.Header(), census.frameTimes.size());
    result.guestTime = !result.seconds.empty();
    if (!result.guestTime) {
        for (const auto time : census.frameTimes) result.seconds.push_back(static_cast<double>(time - census.frameTimes.front()) / 1e9);
    }
    result.signatures = frameSignatures(lines, census.frames + 1);
    std::ranges::stable_sort(lines, {}, [](const ChangedLine& line) { return std::pair(line.address, line.frame); });
    std::ranges::sort(held, {}, &ChangedLine::address);
    const auto minimum = std::max<std::size_t>(MinimumReadings, census.frames / 3 + 1);
    std::map<std::tuple<ClockFormat, std::vector<std::pair<std::uint64_t, std::uint64_t>>>, std::size_t> known;
    std::vector<ChangedLine> versions;
    auto original = held.begin();
    for (std::size_t first = 0; first < lines.size(); ++original) {
        versions.clear();
        auto next = first;
        for (; next < lines.size() && lines[next].address == lines[first].address; ++next) {
            if (!versions.empty() && versions.back().frame == lines[next].frame) versions.back() = lines[next];
            else versions.push_back(lines[next]);
        }
        first = next;
        if (versions.size() < minimum) continue;
        for (const auto format : {ClockFormat::Float32, ClockFormat::Float64, ClockFormat::Unsigned32, ClockFormat::Unsigned64}) {
            const std::size_t size = format == ClockFormat::Float32 || format == ClockFormat::Unsigned32 ? sizeof(std::uint32_t) : sizeof(std::uint64_t);
            for (std::size_t offset = 0; offset < CensusLineBytes; offset += size) {
                auto readings = risingReadings(versions, offset, format, minimum);
                if (!readings) continue;
                const auto before = reading(*original, offset, format);
                const bool earlier = accepted(format, before) && before.value <= readings->front().value;
                std::vector<std::pair<std::uint64_t, std::uint64_t>> key;
                for (const auto& entry : *readings) key.emplace_back(entry.frame, entry.bits);
                const auto [found, inserted] = known.try_emplace({format, std::move(key)}, result.clocks.size());
                if (inserted) result.clocks.push_back({.format = format, .address = versions.front().address + offset, .readings = std::move(*readings)});
                auto& clock = result.clocks[found->second];
                ++clock.copies;
                if (earlier) clock.before = std::max(clock.before.value_or(before.value), before.value);
            }
        }
    }
    for (auto& clock : result.clocks) {
        if (judge(clock, result.seconds, 0, minimum)) continue;
        for (std::size_t skipped = 1; skipped <= MaximumSkipped && clock.readings.size() > skipped + minimum; ++skipped) {
            if (judge(clock, result.seconds, skipped, minimum)) break;
        }
    }
    std::ranges::stable_sort(result.clocks, std::ranges::greater{}, &CaptureClock::copies);
    return result;
}

}
