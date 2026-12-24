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

std::string KeyOf(const SlotSource& source);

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

struct Place {
    double x = 0.0;
    double y = 0.0;
};

struct TexelState {
    std::uint64_t address = 0;
    std::array<std::uint32_t, 2> at{};
    std::uint32_t channels = 0;
    std::vector<std::byte> bits;
    std::array<float, 4> values{};
};

struct Recording {
    Recording(const std::filesystem::path& record, const std::filesystem::path& captureDirectory);

    std::filesystem::path directory;
    PassRecord passes;
    PassInputs inputs;
    FrameCaptureReader capture;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> writers;
};

class CaptureSide {
public:
    CaptureSide(std::shared_ptr<const Recording> source, const std::filesystem::path& content, const SurfaceDetail& detail = {});
    CaptureSide(const std::filesystem::path& record, const std::filesystem::path& captureDirectory) : CaptureSide(std::make_shared<const Recording>(record, captureDirectory), record) {}

    void ApplyDepthPlanes() { memory.ApplyDepthPlanes(); }
    const PassRecord& Record() const { return recording->passes; }
    const PassInputs& Inputs() const { return recording->inputs; }
    static Moment Before(const RecordedPass& pass) { return {pass.index, pass.contentBefore.value()}; }
    static Moment After(const RecordedPass& pass) { return {pass.index + 1, pass.contentAfter.value()}; }
    static bool ChangesPages(const RecordedPass& pass, const MemoryPiece& piece);
    bool ChangesBytes(const RecordedPass& pass, const MemoryPiece& piece);
    bool Changes(const RecordedPass& pass, const SlotSource& source);
    PageList OtherPages(const RecordedPass& pass, const std::vector<SlotSource>& known);
    SlotState State(const SlotSource& source, const Moment& moment);
    SlotState Shape(const SlotSource& source);
    std::optional<std::vector<std::array<float, 4>>> Picture(const SlotSource& source, const Moment& moment, std::uint32_t columns, std::uint32_t rows);
    std::optional<TexelState> Texel(const SlotSource& source, const Moment& moment, const Place& place);
    std::optional<std::uint64_t> TexelAddress(const SlotSource& source, const Place& place);
    MemoryPiece Extent(const SlotSource& source);
    std::optional<std::size_t> Writer(const MemoryPiece& piece, std::size_t entries);
    std::uint64_t Held(const MemoryPiece& piece) const { return memory.Held(piece.address, piece.bytes); }
    ReadMemory ReaderAt(std::uint64_t group);

private:
    struct KnownSurface {
        SlotState shape;
        SampledSurface texels;
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        std::map<std::optional<std::size_t>, std::shared_ptr<const SurfaceSummary>> summaries;
    };

    KnownSurface* surfaceOf(const SlotSource& source);
    static std::pair<TexelState, std::optional<SurfaceTexel>> locate(const KnownSurface& known, const Place& place);
    SlotState stateOf(const MemoryPiece& piece, const Moment& moment);
    SlotState stateOf(const PageList& pages, const Moment& moment);

    std::shared_ptr<const Recording> recording;
    bool holdsPasses;
    RecordedMemory memory;
    SurfaceDetail detail;
    std::map<std::string, KnownSurface> surfaces;
    std::map<std::tuple<std::uint64_t, std::uint64_t, std::optional<std::size_t>>, std::shared_ptr<const WordSummary>> pieces;
    std::map<std::tuple<std::uint64_t, std::uint64_t, std::size_t>, bool> partChanges;
};

}

#endif
