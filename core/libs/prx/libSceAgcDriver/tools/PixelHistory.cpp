#include "CaptureSlots.hpp"
#include "ComparisonReport.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace {

using AgcDriver::CaptureSide;
using AgcDriver::JsonCounts;
using AgcDriver::JsonList;
using AgcDriver::JsonPrograms;
using AgcDriver::JsonQuoted;
using AgcDriver::JsonReal;
using AgcDriver::JsonState;
using AgcDriver::Moment;
using AgcDriver::PassInputs;
using AgcDriver::Place;
using AgcDriver::RecordedPass;
using AgcDriver::Recording;
using AgcDriver::Slot;
using AgcDriver::SlotCollector;
using AgcDriver::SlotSource;
using AgcDriver::SlotState;
using AgcDriver::TexelState;

constexpr AgcDriver::SurfaceDetail ReadDetail{2, 4};
constexpr std::uint64_t PageBytes = 4096;
constexpr std::uint32_t LeastWidth = 64;
constexpr double ShapeTolerance = 0.03;
constexpr std::array ShapeStretches{1.0, 2.0, 0.5};

struct Options {
    std::filesystem::path record;
    std::filesystem::path capture;
    std::vector<Place> places;
    double shape = 16.0 / 9.0;
    std::optional<std::uint64_t> frame;
    std::uint64_t reads = 4;
};

int usage() {
    std::fprintf(stderr, "usage: agc_pixel_history <record> --capture <directory> --at <x>,<y> [--at <x>,<y>]... [--frame <n>]\n"
                         "       [--shape <width>:<height>] [--reads <n>]\n"
                         "  follows places of the picture through the passes of a frame and prints one JSON line for each surface texel\n"
                         "  that a pass changed there, with its value before and after the pass and what the pass read at the same place\n"
                         "  <record>     made with agc_frame_replay --passes <directory> --pass-content all\n"
                         "  --capture    the capture the record replayed\n"
                         "  --at         a place as shares of the width and height, from the top left: 0.5,0.5 is the middle\n"
                         "  --frame <n>  only the passes between flip n and the next one\n"
                         "  --shape      the shape of the picture (16:9); surfaces of this shape, or twice or half as wide, are followed\n"
                         "  --reads <n>  lists what a pass read when it holds at most n draws or dispatches (4)\n");
    return 2;
}

template <class Value>
bool readNumber(std::string_view text, Value& value) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}

std::optional<std::pair<double, double>> readPair(std::string_view text, char separator) {
    std::pair<double, double> values;
    const auto middle = text.find(separator);
    if (middle == std::string_view::npos || !readNumber(text.substr(0, middle), values.first) || !readNumber(text.substr(middle + 1), values.second)) return std::nullopt;
    return values;
}

std::optional<Options> parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        const bool more = index + 1 < argc;
        if (argument == "--capture" && more) options.capture = argv[++index];
        else if (argument == "--at" && more) {
            const auto place = readPair(argv[++index], ',');
            if (!place || !(place->first >= 0.0 && place->first < 1.0 && place->second >= 0.0 && place->second < 1.0)) return std::nullopt;
            options.places.push_back({place->first, place->second});
        } else if (argument == "--shape" && more) {
            const auto shape = readPair(argv[++index], ':');
            if (!shape || !(shape->first > 0.0 && shape->second > 0.0)) return std::nullopt;
            options.shape = shape->first / shape->second;
        } else if (argument == "--frame" && more) {
            if (!readNumber(std::string_view(argv[++index]), options.frame.emplace())) return std::nullopt;
        } else if (argument == "--reads" && more) {
            if (!readNumber(std::string_view(argv[++index]), options.reads)) return std::nullopt;
        } else if (argument.starts_with("-") || !options.record.empty()) return std::nullopt;
        else options.record = argument;
    }
    if (options.record.empty() || options.capture.empty() || options.places.empty()) return std::nullopt;
    return options;
}

std::string describe(const std::optional<TexelState>& texel) {
    if (!texel) return "null";
    const auto number = [](float value) { return std::isfinite(value) ? JsonReal(value) : JsonQuoted(std::isnan(value) ? "nan" : value > 0.0f ? "inf" : "-inf"); };
    std::string bits;
    for (auto byte = texel->bits.rbegin(); byte != texel->bits.rend(); ++byte) {
        char digits[3];
        std::snprintf(digits, sizeof(digits), "%02x", std::to_integer<unsigned>(*byte));
        bits += digits;
    }
    return "{\"value\":" + JsonList(std::span(texel->values).first(texel->channels), number) + ",\"bits\":" + JsonQuoted(bits) + "}";
}

class History {
public:
    explicit History(const Options& options) : options(options), recording(std::make_shared<const Recording>(options.record, options.capture)), start(recording, options.record, ReadDetail), side(recording, options.record, ReadDetail), changes(options.places.size()), lastChange(options.places.size()) {
        start.ApplyDepthPlanes();
    }

    bool Run() {
        std::size_t passes = 0;
        for (const auto& pass : recording->passes.Passes()) {
            if (pass.kind == "cpu" || (options.frame && pass.frame != *options.frame)) continue;
            if (!pass.contentBefore || !pass.contentAfter) throw std::runtime_error(options.record.string() + " holds no content; make it with --pass-content all");
            ++passes;
            follow(pass);
        }
        if (passes == 0) throw std::runtime_error(options.record.string() + " holds no such pass");
        std::size_t found = 0;
        for (std::size_t place = 0; place < options.places.size(); ++place) {
            std::printf("{\"kind\":\"place\",\"at\":%s,\"passes\":%zu,\"changes\":%zu}\n", placeOf(place).c_str(), passes, changes[place]);
            found += changes[place];
        }
        return found != 0;
    }

private:
    std::string placeOf(std::size_t place) const {
        const auto& at = options.places[place];
        return "[" + JsonReal(at.x) + "," + JsonReal(at.y) + "]";
    }

    bool followed(const SlotState& shape) const {
        const auto& [width, height, slices] = shape.size;
        if (width < LeastWidth || height == 0) return false;
        const auto ratio = static_cast<double>(width) / height / options.shape;
        return std::ranges::any_of(ShapeStretches, [&](double stretch) { return std::abs(ratio / stretch - 1.0) <= ShapeTolerance; });
    }

    void follow(const RecordedPass& pass) {
        const auto works = recording->inputs.Of(pass.id);
        SlotCollector collector(true);
        if (pass.kind == "draw") {
            const auto targets = AgcDriver::DecodeTargets(pass.targets);
            collector.Targets(targets.surfaces, targets.surfaces);
        }
        for (const auto& work : works) collector.Work(work, work);
        for (const auto& slot : collector.Take()) {
            const auto shape = side.Shape(slot.sources[0]);
            if (!followed(shape)) continue;
            for (std::size_t place = 0; place < options.places.size(); ++place) {
                const auto address = side.TexelAddress(slot.sources[0], options.places[place]);
                if (!address || !CaptureSide::ChangesPages(pass, {*address / PageBytes * PageBytes, PageBytes})) continue;
                const auto before = side.Texel(slot.sources[0], CaptureSide::Before(pass), options.places[place]);
                const auto after = side.Texel(slot.sources[0], CaptureSide::After(pass), options.places[place]);
                if (!before || !after || before->bits == after->bits) continue;
                print(pass, slot, shape, place, *before, *after);
                ++changes[place];
                lastChange[place][*address] = &pass;
            }
        }
    }

    void print(const RecordedPass& pass, const Slot& slot, const SlotState& shape, std::size_t place, const TexelState& before, const TexelState& after) {
        auto line = "{\"kind\":\"change\",\"at\":" + placeOf(place) + ",\"pass\":" + JsonQuoted(pass.id) + ",\"does\":" + JsonQuoted(pass.kind) + ",\"work\":" + std::to_string(pass.work) + "," + JsonPrograms({pass.programs.begin(), pass.programs.end()}) +
                    ",\"name\":" + JsonQuoted(slot.name) + "," + surfaceOf(shape, after) + ",\"start\":" + describe(start.Texel(slot.sources[0], Moment{}, options.places[place])) + ",\"before\":" + describe(before) + ",\"after\":" + describe(after);
        const auto works = recording->inputs.Of(pass.id);
        if (!works.empty() && works.size() <= options.reads) {
            SlotCollector collector(false);
            for (const auto& work : works) collector.Work(work, work);
            line += ",\"reads\":" + JsonList(collector.Take(), [&](const Slot& read) { return describeRead(pass, read, place); });
        }
        std::printf("%s}\n", line.c_str());
        std::fflush(stdout);
    }

    static std::string surfaceOf(const SlotState& shape, const TexelState& texel) {
        return "\"address\":" + std::to_string(shape.address) + ",\"size\":" + JsonCounts({shape.size[0], shape.size[1], shape.size[2]}) + ",\"format\":" + JsonQuoted(shape.format) + ",\"texel\":" + JsonCounts({texel.at[0], texel.at[1]});
    }

    std::string describeRead(const RecordedPass& pass, const Slot& read, std::size_t place) {
        const auto& source = read.sources[0];
        const auto named = "{\"name\":" + JsonQuoted(read.name);
        const auto shape = side.Shape(source);
        const auto texel = followed(shape) ? side.Texel(source, CaptureSide::Before(pass), options.places[place]) : std::nullopt;
        if (texel) {
            const auto change = lastChange[place].find(texel->address);
            return named + "," + surfaceOf(shape, *texel) + ",\"holds\":" + describe(texel) + ",\"changed_by\":" + (change == lastChange[place].end() ? "null" : JsonQuoted(change->second->id)) + "}";
        }
        const auto state = side.State(source, CaptureSide::Before(pass));
        return named + ",\"holds\":" + JsonState(state) + ",\"written_by\":" + (state.writer ? JsonQuoted(recording->passes.Passes()[*state.writer].id) : "null") + "}";
    }

    const Options& options;
    std::shared_ptr<const Recording> recording;
    CaptureSide start;
    CaptureSide side;
    std::vector<std::size_t> changes;
    std::vector<std::unordered_map<std::uint64_t, const RecordedPass*>> lastChange;
};

}

int main(int argc, char** argv) {
    const auto options = parse(argc, argv);
    if (!options) return usage();
    try {
        return History(*options).Run() ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_pixel_history: %s\n", error.what());
    }
    return 2;
}
