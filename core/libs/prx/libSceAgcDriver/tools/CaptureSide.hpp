#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_CAPTURESIDE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_CAPTURESIDE_HPP

#include "PassInputs.hpp"
#include "PassRecord.hpp"
#include "PassTargets.hpp"
#include "SurfaceSummary.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace AgcDriver {

struct MemoryPiece {
    std::uint64_t address = 0;
    std::uint64_t bytes = 0;
};

using ImageWords = std::array<std::uint32_t, 8>;
using PageList = std::vector<std::uint64_t>;
using SlotSource = std::variant<ImageWords, TargetSurface, MemoryPiece, PageList>;

struct Moment {
    std::size_t entries = 0;
    std::uint64_t group = 0;
};

struct SlotState {
    std::uint64_t address = 0;
    std::uint64_t bytes = 0;
    std::array<std::uint32_t, 3> size{};
    std::string format;
    bool null = false;
    std::optional<std::size_t> writer;
    std::shared_ptr<const SurfaceSummary> surface;
    std::shared_ptr<const WordSummary> words;

    bool Unread() const { return !null && surface == nullptr && words == nullptr; }
};

class CaptureSide {
public:
    CaptureSide(const std::filesystem::path& record, const std::filesystem::path& captureDirectory);

    const PassRecord& Record() const { return record; }
    const PassInputs& Inputs() const { return inputs; }
    static Moment Before(const RecordedPass& pass) { return {pass.index, pass.contentBefore.value()}; }
    static Moment After(const RecordedPass& pass) { return {pass.index + 1, pass.contentAfter.value()}; }
    bool Changes(const RecordedPass& pass, const SlotSource& source);
    PageList OtherPages(const RecordedPass& pass, const std::vector<SlotSource>& known);
    SlotState State(const SlotSource& source, const Moment& moment);
    std::optional<std::vector<std::array<float, 4>>> Picture(const SlotSource& source, const Moment& moment, std::uint32_t columns, std::uint32_t rows);

private:
    struct KnownSurface {
        SlotState shape;
        SampledSurface texels;
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        std::map<std::optional<std::size_t>, std::shared_ptr<const SurfaceSummary>> summaries;
    };

    KnownSurface* surfaceOf(const SlotSource& source);
    MemoryPiece extentOf(const SlotSource& source);
    std::optional<std::size_t> writerOf(std::uint64_t address, std::uint64_t bytes, std::size_t entries) const;
    SlotState stateOf(const MemoryPiece& piece, const Moment& moment);
    SlotState stateOf(const PageList& pages, const Moment& moment);
    ReadMemory readerAt(std::uint64_t group);

    PassRecord record;
    PassInputs inputs;
    FrameCaptureReader capture;
    RecordedMemory memory;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> writers;
    std::map<std::string, KnownSurface> surfaces;
    std::map<std::tuple<std::uint64_t, std::uint64_t, std::optional<std::size_t>>, std::shared_ptr<const WordSummary>> pieces;
};

}

#endif
