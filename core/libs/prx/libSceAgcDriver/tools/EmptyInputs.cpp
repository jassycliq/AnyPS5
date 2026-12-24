#include "CaptureSlots.hpp"
#include "ComparisonReport.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using AgcDriver::CaptureSide;
using AgcDriver::JsonCounts;
using AgcDriver::JsonList;
using AgcDriver::JsonPrograms;
using AgcDriver::JsonQuoted;
using AgcDriver::JsonReal;
using AgcDriver::Moment;
using AgcDriver::Place;
using AgcDriver::RecordedPass;
using AgcDriver::Recording;
using AgcDriver::Slot;
using AgcDriver::SlotCollector;
using AgcDriver::SlotSource;
using AgcDriver::SlotState;

constexpr AgcDriver::SurfaceDetail FlatDetail{2, 8};
constexpr std::uint64_t WindowBytes = 1024 * 1024;
constexpr std::uint64_t ProbeBytes = 4096;
constexpr std::uint64_t Probes = 16;

struct Options {
    std::filesystem::path record;
    std::filesystem::path capture;
    std::optional<std::uint64_t> frame;
    std::uint64_t least = 256;
};

int usage() {
    std::fprintf(stderr, "usage: agc_empty_inputs <record> --capture <directory> [--frame <n>] [--least <bytes>]\n"
                         "  lists the images and buffers that passes read while they held nothing: only zero bytes, one value\n"
                         "  everywhere, or a null descriptor, with the pass that wrote them last and the passes that read them\n"
                         "  <record>         made with agc_frame_replay --passes <directory> --pass-content all\n"
                         "  --capture        the capture the record replayed\n"
                         "  --frame <n>      only the passes between flip n and the next one\n"
                         "  --least <bytes>  leaves out anything smaller (256)\n");
    return 2;
}

bool readNumber(std::string_view text, std::uint64_t& value) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}

std::optional<Options> parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        const bool more = index + 1 < argc;
        if (argument == "--capture" && more) options.capture = argv[++index];
        else if (argument == "--frame" && more) {
            if (!readNumber(argv[++index], options.frame.emplace())) return std::nullopt;
        } else if (argument == "--least" && more) {
            if (!readNumber(argv[++index], options.least)) return std::nullopt;
        } else if (argument.starts_with("-") || !options.record.empty()) return std::nullopt;
        else options.record = argument;
    }
    if (options.record.empty() || options.capture.empty()) return std::nullopt;
    return options;
}

enum class Content { Unread, Varied, Flat, Zeros };

struct Verdict {
    Content content = Content::Unread;
    std::vector<double> value;
};

struct Input {
    std::string name;
    SlotState shape;
    std::uint64_t passes = 0;
    std::uint64_t emptyPasses = 0;
    const RecordedPass* firstEmpty = nullptr;
    std::optional<std::size_t> writer;
    Verdict verdict;
    std::map<std::optional<std::size_t>, Verdict> verdicts;
};

struct NullInput {
    std::uint64_t passes = 0;
    const RecordedPass* first = nullptr;
};

class EmptyInputs {
public:
    explicit EmptyInputs(const Options& options) : options(options), recording(std::make_shared<const Recording>(options.record, options.capture)), side(recording, options.record, FlatDetail) {}

    bool Run() {
        std::size_t passes = 0;
        for (const auto& pass : recording->passes.Passes()) {
            if (pass.kind == "cpu" || (options.frame && pass.frame != *options.frame)) continue;
            if (!pass.contentBefore) throw std::runtime_error(options.record.string() + " holds no content; make it with --pass-content all");
            ++passes;
            visit(pass);
        }
        if (passes == 0) throw std::runtime_error(options.record.string() + " holds no such pass");
        return print(passes);
    }

private:
    void visit(const RecordedPass& pass) {
        SlotCollector collector(false);
        for (const auto& work : recording->inputs.Of(pass.id)) collector.Work(work, work);
        for (const auto& slot : collector.Take()) {
            const auto shape = side.Shape(slot.sources[0]);
            if (shape.null) {
                auto& input = nulls[{JsonPrograms({pass.programs.begin(), pass.programs.end()}), slot.name}];
                if (input.passes++ == 0) input.first = &pass;
                continue;
            }
            if (shape.bytes != 0 && shape.bytes < options.least) continue;
            look(pass, slot, shape);
        }
    }

    void look(const RecordedPass& pass, const Slot& slot, const SlotState& shape) {
        auto& input = inputs[AgcDriver::KeyOf(slot.sources[0])];
        if (input.passes++ == 0) {
            input.name = slot.name;
            input.shape = shape;
            input.shape.bytes = side.Held({shape.address, shape.bytes});
        }
        const auto moment = CaptureSide::Before(pass);
        const auto writer = side.Writer({input.shape.address, input.shape.bytes}, moment.entries);
        const auto [known, added] = input.verdicts.try_emplace(writer);
        if (added) known->second = judge(slot.sources[0], input.shape, moment);
        const auto& verdict = known->second;
        if (verdict.content != Content::Zeros && verdict.content != Content::Flat) return;
        if (input.emptyPasses++ != 0) return;
        input.firstEmpty = &pass;
        input.writer = writer;
        input.verdict = verdict;
    }

    Verdict judge(const SlotSource& source, const SlotState& shape, const Moment& moment) {
        const auto zeros = onlyZeros(shape, moment);
        if (!zeros) return {};
        if (*zeros) return {Content::Zeros, {}};
        if (shape.format.empty() || !probesAgree(source, moment)) return {Content::Varied, {}};
        const auto surface = side.State(source, moment).surface;
        if (surface == nullptr) return {};
        Verdict verdict{Content::Flat, {}};
        for (std::uint32_t channel = 0; channel < surface->channels; ++channel) {
            const auto value = surface->Cell(0, 0, channel);
            for (std::uint32_t slice = 0; slice < surface->slices; ++slice) {
                for (std::uint32_t cell = 0; cell < AgcDriver::SurfaceSummary::Cells; ++cell) {
                    if (surface->Cell(slice, cell, channel) != value) return {Content::Varied, {}};
                }
            }
            verdict.value.push_back(value);
        }
        return verdict;
    }

    std::optional<bool> onlyZeros(const SlotState& shape, const Moment& moment) {
        if (shape.bytes == 0) return std::nullopt;
        const auto read = side.ReaderAt(moment.group);
        const auto empty = [&](std::uint64_t offset, std::uint64_t bytes) -> std::optional<bool> {
            const auto data = read(shape.address + offset, static_cast<std::size_t>(bytes));
            if (!data) return std::nullopt;
            return std::ranges::all_of(*data, [](std::byte byte) { return byte == std::byte{0}; });
        };
        if (shape.bytes > Probes * ProbeBytes) {
            for (std::uint64_t probe = 0; probe < Probes; ++probe) {
                const auto zeros = empty(shape.bytes / Probes * probe, ProbeBytes);
                if (!zeros || !*zeros) return zeros;
            }
        }
        for (std::uint64_t offset = 0; offset < shape.bytes; offset += WindowBytes) {
            const auto zeros = empty(offset, std::min(WindowBytes, shape.bytes - offset));
            if (!zeros || !*zeros) return zeros;
        }
        return true;
    }

    bool probesAgree(const SlotSource& source, const Moment& moment) {
        static constexpr std::array Shares{0.02, 0.23, 0.51, 0.74, 0.97};
        std::optional<AgcDriver::TexelState> first;
        for (const auto y : Shares) {
            for (const auto x : Shares) {
                const auto texel = side.Texel(source, moment, Place{x, y});
                if (!texel) return false;
                if (!first) first = texel;
                else if (texel->values != first->values) return false;
            }
        }
        return true;
    }

    std::string idOf(const std::optional<std::size_t>& pass) const {
        return pass ? JsonQuoted(recording->passes.Passes()[*pass].id) : "null";
    }

    bool print(std::size_t passes) const {
        std::vector<const Input*> empty;
        std::size_t unread = 0;
        for (const auto& [key, input] : inputs) {
            if (input.emptyPasses != 0) empty.push_back(&input);
            unread += std::ranges::any_of(input.verdicts, [](const auto& verdict) { return verdict.second.content == Content::Unread; }) ? 1u : 0u;
        }
        std::ranges::sort(empty, [](const Input* first, const Input* second) {
            return std::tuple(first->writer.has_value(), second->shape.bytes, first->shape.address, first->name) < std::tuple(second->writer.has_value(), first->shape.bytes, second->shape.address, second->name);
        });
        for (const auto* const input : empty) {
            const auto& shape = input->shape;
            const auto holds = input->verdict.content == Content::Zeros ? std::string("\"zeros\"") : JsonList(input->verdict.value, JsonReal);
            const auto picture = shape.format.empty() ? std::string() : ",\"size\":" + JsonCounts({shape.size[0], shape.size[1], shape.size[2]}) + ",\"format\":" + JsonQuoted(shape.format);
            const auto& pass = *input->firstEmpty;
            std::printf("{\"kind\":\"empty\",\"holds\":%s,\"address\":%llu,\"bytes\":%llu%s,\"written_by\":%s,\"empty_for\":%llu,\"read_by\":%llu,\"first_pass\":%s,\"does\":%s,\"name\":%s,%s}\n", holds.c_str(), static_cast<unsigned long long>(shape.address), static_cast<unsigned long long>(shape.bytes), picture.c_str(), idOf(input->writer).c_str(),
                        static_cast<unsigned long long>(input->emptyPasses), static_cast<unsigned long long>(input->passes), JsonQuoted(pass.id).c_str(), JsonQuoted(pass.kind).c_str(), JsonQuoted(input->name).c_str(), JsonPrograms({pass.programs.begin(), pass.programs.end()}).c_str());
        }
        for (const auto& [place, input] : nulls) {
            std::printf("{\"kind\":\"null\",\"passes\":%llu,\"first_pass\":%s,\"does\":%s,\"name\":%s,%s}\n", static_cast<unsigned long long>(input.passes), JsonQuoted(input.first->id).c_str(), JsonQuoted(input.first->kind).c_str(), JsonQuoted(place.second).c_str(), place.first.c_str());
        }
        std::printf("{\"kind\":\"inputs\",\"passes\":%zu,\"read\":%zu,\"empty\":%zu,\"null\":%zu,\"unread\":%zu}\n", passes, inputs.size(), empty.size(), nulls.size(), unread);
        return !empty.empty() || !nulls.empty();
    }

    const Options& options;
    std::shared_ptr<const Recording> recording;
    CaptureSide side;
    std::unordered_map<std::string, Input> inputs;
    std::map<std::pair<std::string, std::string>, NullInput> nulls;
};

}

int main(int argc, char** argv) {
    const auto options = parse(argc, argv);
    if (!options) return usage();
    try {
        return EmptyInputs(*options).Run() ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_empty_inputs: %s\n", error.what());
    }
    return 2;
}
