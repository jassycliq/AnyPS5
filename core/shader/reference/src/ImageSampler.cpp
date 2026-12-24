#include "ImageAccess.hpp"
#include "TexelAddressing.hpp"
#include "WeightedSum.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

namespace ShaderReference {

namespace {

constexpr std::uint32_t LodSteps = 256;
constexpr std::int32_t FarLod = 1 << 16;
constexpr std::uint32_t FirstComponentSelect = 4;
constexpr std::uint32_t CubeFaces = 6;
constexpr std::uint32_t CornerShares = 3;
constexpr std::uint32_t MaxProbes = 16;
constexpr std::uint32_t CompareNormal16 = 7;
constexpr std::uint32_t CompareFloat32 = 22;
constexpr std::uint32_t BorderColorBytes = 16;

enum class LevelSource : std::uint8_t { Quad, Gradients, Address, Zero };

enum class SampleResult : std::uint8_t { Filtered, Gathered, Level, RowBits, Zeros };

struct SampleForm {
    LevelSource source = LevelSource::Quad;
    SampleResult result = SampleResult::Filtered;
    bool hasOffset = false;
    bool hasBias = false;
    bool hasClamp = false;
    bool compares = false;
    bool quadGradients = false;
    bool halfGradients = false;
};

std::optional<SampleForm> formOf(std::uint32_t opcode) {
    SampleForm form;
    form.halfGradients = (opcode & 0x80u) != 0;
    const auto base = opcode & 0x7fu;
    if (opcode == 96u) {
        form.result = SampleResult::Level;
        return form;
    }
    if (opcode == 98u || opcode == 99u) {
        form.result = opcode == 98u ? SampleResult::RowBits : SampleResult::Zeros;
        return form;
    }
    if (base >= 104u && base < 112u) {
        form.source = LevelSource::Gradients;
        form.quadGradients = true;
        form.hasClamp = (base & 1u) != 0;
        form.compares = (base & 2u) != 0;
        form.hasOffset = (base & 4u) != 0;
        return form;
    }
    if (base < 32u || base >= 96u) return std::nullopt;
    const auto variant = base & 7u;
    if (base >= 64u) {
        if (variant == 2u || variant == 3u) return std::nullopt;
        form.result = SampleResult::Gathered;
    }
    form.compares = (base & 8u) != 0;
    form.hasOffset = (base & 16u) != 0;
    form.hasBias = variant == 5u || variant == 6u;
    form.hasClamp = variant == 1u || variant == 3u || variant == 6u;
    if (variant == 2u || variant == 3u) form.source = LevelSource::Gradients;
    if (variant == 4u) form.source = LevelSource::Address;
    if (variant == 7u) form.source = LevelSource::Zero;
    if (form.halfGradients && form.source != LevelSource::Gradients) return std::nullopt;
    return form;
}

double number(std::uint32_t single) { return static_cast<double>(std::bit_cast<float>(single)); }

std::int32_t fixedLod(std::uint32_t single) {
    if (IsNan<Single>(single)) return 0;
    auto value = Expand<Single>(single);
    if (value.exponent > 0) return value.negative ? -FarLod : FarLod;
    const auto steps = RoundShift(value.significand * LodSteps, -value.exponent, Rounding::NearestEven, value.negative);
    const auto lod = static_cast<std::int32_t>(std::min<std::uint64_t>(steps, FarLod));
    return value.negative ? -lod : lod;
}

std::int32_t lodOfSquaredLength(double squared) {
    if (!(squared > 0.0)) return -FarLod;
    if (std::isinf(squared)) return FarLod;
    return static_cast<std::int32_t>(std::floor(std::log2(squared) * (LodSteps / 2.0) + 0.5));
}

std::uint32_t singleFromLod(std::int32_t lod) { return FromInteger<Single>(lod < 0, static_cast<std::uint64_t>(lod < 0 ? -lod : lod), {}) - (lod != 0 ? 8u << 23u : 0u); }

std::int64_t roundedInteger(std::uint32_t single, Rounding rounding) { return ToInteger<Single>(single, rounding, -(1ll << 31), 1ll << 31, {}); }

struct Point {
    std::array<std::uint32_t, 3> coordinates{};
    std::array<std::int32_t, 3> offsets{};
};

struct LevelChoice {
    std::uint32_t level = 0;
    std::uint32_t nextWeight = 0;
    bool magnified = true;
};

struct Footprint {
    std::int32_t lod = 0;
    std::uint32_t probes = 1;
    std::array<double, 3> spread{};
};

struct TexelSource {
    std::array<TexelPlace, CornerShares> places{};
    std::uint32_t count = 0;
};

struct Term {
    TexelSource source;
    std::uint64_t weight = 0;
};

class SampleUnit {
public:
    SampleUnit(const ImageAccess& access, const SampleForm& form)
        : access(access), context(access.context), form(form), sampler(DecodeSamplerDescriptor(access.SamplerRegisters())), view(context.images.At(access.ImageRegisters())), format(sampler.forceDegamma ? WithGammaColors(view.Format()) : view.Format()), kind(view.Descriptor().kind), unnormalized(access.unnormalized || sampler.unnormalized) {}

    bool Execute() {
        if (!access.Usable(view)) return false;
        access.CountCompressed(view);
        if (access.Is(AddressShape::PlaneSamples) || access.Is(AddressShape::PlaneSamplesArray)) return access.Stop("a multisampled address");
        if (view.State() != ViewState::Ready) {
            access.ForLanes([&](std::uint32_t lane) { finish(lane, {}); });
            return true;
        }
        if (needsRow() && (access.Is(AddressShape::Line) || access.Is(AddressShape::LineArray))) return access.Stop("a 1d address of an image with rows");
        if (form.compares && blendsByOrder()) return access.Stop("a comparison with a minimum or maximum filter");
        if (!readBorder()) return false;
        if (form.result == SampleResult::Gathered && std::popcount(access.mask) != 1) return access.Stop("a gather of several components");
        locateOperands();
        access.ForLanes([&](std::uint32_t lane) { sample(lane); });
        return true;
    }

private:
    [[nodiscard]] bool needsRow() const { return !view.Descriptor().IsLine(); }
    [[nodiscard]] bool isVolume() const { return kind == ImageKind::Volume; }
    [[nodiscard]] bool isCube() const { return kind == ImageKind::Cube; }
    [[nodiscard]] bool blendsByOrder() const { return sampler.reduction == 1u || sampler.reduction == 2u; }
    [[nodiscard]] bool filters() const { return !format.Integer() && !view.Descriptor().HasSamples(); }
    [[nodiscard]] std::uint32_t axes() const { return view.Descriptor().IsLine() ? 1u : isVolume() ? 3u : 2u; }

    bool readBorder() {
        for (std::uint32_t channel = 0; channel < border.size(); ++channel) {
            const bool one = sampler.border == BorderKind::OpaqueWhite || (sampler.border == BorderKind::OpaqueBlack && channel == 3u);
            border[channel] = format.fields.Constant(one ? 1u : 0u, false);
        }
        if (sampler.border != BorderKind::Table) return true;
        const bool reachable = std::any_of(sampler.clamps.begin(), sampler.clamps.begin() + axes(), [](AxisClamp clamp) { return clamp >= AxisClamp::ClampHalfBorder; });
        if (!reachable) return true;
        if (context.dispatch.borderColorTable == 0) return access.Stop("a border color from a table without an address");
        if (format.Integer()) return access.Stop("a border color from a table for an integer format");
        context.memory.Read(context.dispatch.borderColorTable + static_cast<std::uint64_t>(sampler.borderIndex) * BorderColorBytes, border.data(), BorderColorBytes);
        return true;
    }

    void locateOperands() {
        std::uint32_t next = form.hasOffset ? 1u : 0u;
        biasWord = next;
        next += form.hasBias ? 1u : 0u;
        referenceWord = next;
        next += form.compares ? 1u : 0u;
        gradientWord = next;
        const auto directions = access.Is(AddressShape::Line) || access.Is(AddressShape::LineArray) ? 1u : access.Is(AddressShape::Volume) ? 3u : 2u;
        gradientWords = form.halfGradients ? (directions + 1u) / 2u : directions;
        next += form.source == LevelSource::Gradients ? gradientWords * 2u : 0u;
        coordinateWord = next;
    }

    [[nodiscard]] std::uint32_t part(std::uint32_t lane, std::uint32_t firstWord, std::uint32_t index, bool halves) const {
        const auto bits = access.AddressPart(lane, firstWord, index, halves);
        return halves ? Convert<Single, Half>(bits, {}, {}) : bits;
    }

    [[nodiscard]] std::uint32_t coordinate(std::uint32_t lane, std::uint32_t index) const { return part(lane, coordinateWord, index, access.shortAddress); }

    [[nodiscard]] Point pointOf(std::uint32_t lane) const {
        Point point;
        point.coordinates[0] = coordinate(lane, 0);
        if (needsRow()) point.coordinates[1] = coordinate(lane, 1);
        if (access.Is(AddressShape::LineArray)) point.coordinates[2] = coordinate(lane, 1);
        else if (access.Coordinates() == 3u) point.coordinates[2] = coordinate(lane, 2);
        if (form.hasOffset && !isCube()) {
            const auto word = access.AddressWord(lane, 0);
            for (std::uint32_t axis = 0; axis < point.offsets.size(); ++axis) point.offsets[axis] = static_cast<std::int32_t>(word << (26u - 8u * axis)) >> 26;
        }
        return point;
    }

    [[nodiscard]] std::uint32_t scaleOf(std::uint32_t axis, std::uint32_t level) const {
        if (unnormalized) return 1;
        const auto extent = view.Extent(level);
        return axis == 0 ? extent.width : axis == 1 ? extent.height : extent.slices;
    }

    [[nodiscard]] double coordinateStep(std::uint32_t lane, std::uint32_t axis, bool vertical) const {
        if (form.source == LevelSource::Gradients) {
            const auto from = form.quadGradients ? lane & ~3u : lane;
            return number(part(from, gradientWord + (vertical ? gradientWords : 0u), axis, form.halfGradients));
        }
        const auto first = lane & ~3u;
        return number(coordinate(first + (vertical ? 2u : 1u), axis)) - number(coordinate(first, axis));
    }

    [[nodiscard]] Footprint footprintOf(std::uint32_t lane) const {
        std::array<std::array<double, 3>, 2> steps{};
        std::array<double, 2> squared{};
        for (std::uint32_t direction = 0; direction < steps.size(); ++direction) {
            for (std::uint32_t axis = 0; axis < axes(); ++axis) {
                steps[direction][axis] = coordinateStep(lane, axis, direction != 0);
                const auto texels = steps[direction][axis] * scaleOf(axis, 0);
                squared[direction] += texels * texels;
            }
            if (std::isnan(squared[direction])) squared[direction] = 0.0;
        }
        const std::uint32_t longest = squared[1] > squared[0] ? 1u : 0u;
        Footprint footprint;
        footprint.lod = lodOfSquaredLength(squared[longest]);
        const auto mostProbes = 1u << sampler.anisotropyLog2;
        const bool elongates = mostProbes > 1u && filters() && ((sampler.magnifyFilter | sampler.minifyFilter) & 2u) != 0;
        if (!elongates || !(squared[longest] > 1.0)) return footprint;
        const auto shortest = squared[1u - longest];
        const auto ratio = shortest > 0.0 ? std::sqrt(squared[longest] / shortest) : static_cast<double>(mostProbes);
        footprint.probes = static_cast<std::uint32_t>(std::clamp(std::ceil(ratio), 1.0, static_cast<double>(std::min(mostProbes, MaxProbes))));
        if (footprint.probes == 1u) return footprint;
        context.memory.Assume(UnmeasuredRule::AnisotropicFootprint);
        footprint.lod = lodOfSquaredLength(squared[longest] / (static_cast<double>(footprint.probes) * footprint.probes));
        footprint.spread = steps[longest];
        return footprint;
    }

    [[nodiscard]] bool levelMatters() const { return view.Levels() > 1u || (((sampler.magnifyFilter ^ sampler.minifyFilter) & 1u) != 0 && filters()) || (sampler.anisotropyLog2 != 0 && filters()) || form.result == SampleResult::Level; }

    [[nodiscard]] Footprint unclampedFootprint(std::uint32_t lane) const {
        Footprint footprint;
        if (form.source == LevelSource::Address) footprint.lod = fixedLod(coordinate(lane, access.Coordinates()));
        else if (form.source != LevelSource::Zero && levelMatters()) {
            if (form.source == LevelSource::Quad) context.memory.Assume(UnmeasuredRule::QuadLevel);
            footprint = footprintOf(lane);
        }
        if (form.hasBias) footprint.lod += fixedLod(part(lane, biasWord, 0, access.shortAddress));
        footprint.lod = std::clamp(footprint.lod + sampler.lodBias, -FarLod, FarLod);
        return footprint;
    }

    [[nodiscard]] std::int32_t lowestLevel(std::uint32_t lane) const {
        const auto& image = view.Descriptor();
        const auto ofView = static_cast<std::int32_t>(image.smallestLod) - static_cast<std::int32_t>(image.firstLevel * LodSteps);
        return std::max({0, ofView, form.hasClamp ? fixedLod(coordinate(lane, access.Coordinates())) : 0});
    }

    [[nodiscard]] std::int32_t clampedLod(std::uint32_t lane, std::int32_t lod) const {
        const auto ofSampler = std::max(std::min(lod, static_cast<std::int32_t>(sampler.largestLod)), static_cast<std::int32_t>(sampler.smallestLod));
        const auto lowest = lowestLevel(lane);
        return lowest > 0 ? std::max(ofSampler, lowest) : ofSampler;
    }

    [[nodiscard]] LevelChoice chooseLevel(std::uint32_t lane, std::int32_t unclamped) const {
        const auto last = static_cast<std::int32_t>(view.Levels()) - 1;
        const auto lod = clampedLod(lane, unclamped);
        LevelChoice choice;
        choice.magnified = lod <= 0;
        const auto mipFilter = sampler.mipFilter == MipFilter::Linear && !filters() ? MipFilter::Point : sampler.mipFilter;
        const auto steps = static_cast<std::int32_t>(LodSteps);
        if (mipFilter == MipFilter::None) choice.level = static_cast<std::uint32_t>(std::min(lowestLevel(lane) / steps, last));
        else if (mipFilter == MipFilter::Point) choice.level = static_cast<std::uint32_t>(std::clamp((std::max(lod, 0) + steps / 2) / steps, 0, last));
        else {
            choice.level = static_cast<std::uint32_t>(std::min(std::max(lod, 0) / steps, last));
            choice.nextWeight = static_cast<std::int32_t>(choice.level) < last ? static_cast<std::uint32_t>(std::max(lod, 0) % steps) : 0u;
        }
        return choice;
    }

    [[nodiscard]] AxisTexels texelsOn(std::uint32_t axis, std::uint32_t level, const Point& point, bool linear) const {
        const auto extent = view.Extent(level);
        const auto size = axis == 0 ? extent.width : axis == 1 ? extent.height : extent.slices;
        const auto clamp = unnormalized ? WithoutRepeat(sampler.clamps[axis]) : sampler.clamps[axis];
        const auto position = SubtexelPosition(point.coordinates[axis], scaleOf(axis, level), sampler.truncates, Repeats(clamp));
        return ClampedTexels(position + point.offsets[axis] * Subtexels, size, clamp, linear);
    }

    [[nodiscard]] AxisTexels faceTexelsOn(std::uint32_t axis, std::uint32_t level, const Point& point, bool linear) const {
        const auto size = view.Extent(level).width;
        const auto bits = point.coordinates[axis];
        if (IsNan<Single>(bits) || IsNegative<Single>(bits) || bits < One<Single>) return {{0, 0}, 0};
        const auto end = static_cast<std::int64_t>(size) * Subtexels;
        const auto position = SubtexelPosition(bits, size, sampler.truncates, false) - end;
        if (sampler.faceEdgesClamp) return ClampedTexels(position, size, sampler.clamps[axis], linear);
        return linear ? UnclampedTexels(std::min(position, end), true) : ClampedTexels(position, size, AxisClamp::ClampTexel, false);
    }

    [[nodiscard]] TexelSource planeSource(std::uint32_t level, std::int32_t x, std::int32_t y, std::int32_t slice) const {
        TexelSource source;
        if (x == BorderTexel || y == BorderTexel || slice == BorderTexel) return source;
        source.places[0] = view.At(level, {static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), static_cast<std::uint32_t>(slice), 0});
        source.count = 1;
        return source;
    }

    [[nodiscard]] TexelSource faceSource(std::uint32_t level, std::uint32_t firstFace, std::uint32_t face, std::int32_t x, std::int32_t y) const {
        const auto size = view.Extent(level).width;
        if (sampler.faceEdgesClamp) return planeSource(level, x, y, static_cast<std::int32_t>(firstFace + face));
        const auto edge = static_cast<std::int32_t>(size);
        const auto placeAt = [&](std::int32_t column, std::int32_t row) {
            const bool inside = column >= 0 && column < edge && row >= 0 && row < edge;
            const auto texel = inside ? FaceTexel{face, static_cast<std::uint32_t>(column), static_cast<std::uint32_t>(row)} : AcrossFaceEdge(face, column, row, size);
            return view.At(level, {texel.x, texel.y, firstFace + texel.face, 0});
        };
        const auto nearX = std::clamp(x, 0, edge - 1);
        const auto nearY = std::clamp(y, 0, edge - 1);
        TexelSource source;
        if (nearX == x || nearY == y) {
            source.places[0] = placeAt(x, y);
            source.count = 1;
            return source;
        }
        context.memory.Assume(UnmeasuredRule::CubeCornerBlend);
        source.places = {placeAt(nearX, nearY), placeAt(x, nearY), placeAt(nearX, y)};
        source.count = CornerShares;
        return source;
    }

    struct LevelTexels {
        std::array<std::array<TexelSource, 2>, 4> sources{};
        AxisTexels columns;
        AxisTexels rows;
        AxisTexels slices;
        bool face = false;
    };

    [[nodiscard]] std::uint32_t cubeFace(const Point& point, std::uint32_t& firstFace) const {
        const auto count = view.Extent(0).slices;
        const auto index = roundedInteger(point.coordinates[2], Rounding::TowardZero);
        const auto lastCube = static_cast<std::int64_t>(std::max(count / CubeFaces, 1u)) - 1;
        firstFace = static_cast<std::uint32_t>(std::clamp<std::int64_t>(index >> 3u, 0, lastCube)) * CubeFaces;
        return std::min(static_cast<std::uint32_t>(index & 7), CubeFaces - 1u);
    }

    [[nodiscard]] AxisTexels slicesOn(std::uint32_t level, const Point& point, bool linear) const {
        if (isVolume()) return texelsOn(2, level, point, linear);
        if (!view.Descriptor().HasSlices()) return {};
        const auto count = static_cast<std::int64_t>(view.Extent(level).slices);
        const auto layer = static_cast<std::int32_t>(std::clamp<std::int64_t>(roundedInteger(point.coordinates[2], Rounding::NearestEven), 0, std::max<std::int64_t>(count - 1, 0)));
        return {{layer, layer}, 0};
    }

    [[nodiscard]] LevelTexels texelsOf(std::uint32_t level, const Point& point, bool linear, bool linearSlices, bool needsAll) const {
        LevelTexels result;
        result.face = isCube();
        std::uint32_t firstFace = 0;
        const auto face = result.face ? cubeFace(point, firstFace) : 0u;
        const auto on = [&](std::uint32_t axis) { return result.face ? faceTexelsOn(axis, level, point, linear) : texelsOn(axis, level, point, linear); };
        result.columns = on(0);
        if (needsRow()) result.rows = on(1);
        if (!result.face) result.slices = slicesOn(level, point, linearSlices);
        for (std::uint32_t corner = 0; corner < result.sources.size(); ++corner) {
            const auto column = corner & 1u;
            const auto row = corner >> 1u;
            if (!needsAll && (result.columns.Weight(column) == 0 || result.rows.Weight(row) == 0)) continue;
            for (std::uint32_t slice = 0; slice < 2u; ++slice) {
                if (slice == 1u && result.slices.secondWeight == 0) continue;
                const auto x = result.columns.texels[column];
                const auto y = result.rows.texels[row];
                result.sources[corner][slice] = result.face ? faceSource(level, firstFace, face, x, y) : planeSource(level, x, y, result.slices.texels[slice]);
            }
        }
        return result;
    }

    void collect(std::vector<Term>& terms, std::uint32_t level, std::uint64_t levelWeight, const Point& point, bool magnified) const {
        const bool linear = filters() && ((magnified ? sampler.magnifyFilter : sampler.minifyFilter) & 1u) != 0;
        const bool linearSlices = filters() && (sampler.depthFilter == 1u ? false : sampler.depthFilter == 2u || linear);
        const auto texels = texelsOf(level, point, linear, linearSlices, false);
        for (std::uint32_t corner = 0; corner < texels.sources.size(); ++corner) {
            const auto weight = static_cast<std::uint64_t>(texels.columns.Weight(corner & 1u)) * texels.rows.Weight(corner >> 1u);
            for (std::uint32_t slice = 0; slice < 2u; ++slice) {
                const auto full = weight * texels.slices.Weight(slice) * levelWeight;
                if (full != 0) terms.push_back({texels.sources[corner][slice], full});
            }
        }
    }

    [[nodiscard]] ElementWords read(const TexelPlace& place, bool half) const { return access.Fetch(format, place, half); }

    [[nodiscard]] std::uint32_t normal16Reference(std::uint32_t reference) const {
        const auto limited = IsNegative<Single>(reference) ? 0u : std::min(reference, One<Single>);
        const auto value = Expand<Single>(limited);
        const auto code = static_cast<std::uint32_t>(RoundShift(value.significand * 0xffffu, -value.exponent, Rounding::NearestEven, false));
        if (code != static_cast<std::uint32_t>(ToInteger<Single>(Multiply<Single>(limited, 0x477fff00u, {}), Rounding::NearestEven, 0, 0xffff, {}))) context.memory.Assume(UnmeasuredRule::CompareReferenceTie);
        return code;
    }

    [[nodiscard]] bool passes(std::uint32_t texel, std::uint32_t reference) const {
        auto order = Order::Unordered;
        if (view.Descriptor().format != CompareNormal16) order = Compare<Single>(reference, texel, {});
        else if (!IsNan<Single>(reference)) {
            const auto code = normal16Reference(reference);
            order = code < texel ? Order::Less : code == texel ? Order::Equal : Order::Greater;
        }
        switch (sampler.compareFunction) {
        case 0: return false;
        case 1: return order == Order::Less;
        case 2: return order == Order::Equal;
        case 3: return order == Order::Less || order == Order::Equal;
        case 4: return order == Order::Greater;
        case 5: return order != Order::Equal;
        case 6: return order == Order::Greater || order == Order::Equal;
        default: return true;
        }
    }

    [[nodiscard]] std::uint32_t compared(const TexelPlace* place, std::uint32_t reference) const {
        const auto code = view.Descriptor().format;
        if (code != CompareNormal16 && code != CompareFloat32) return 0;
        std::uint32_t texel = border[0];
        if (place != nullptr) {
            texel = 0;
            context.memory.Read(place->address, &texel, format.fields.bytes);
        } else if (code == CompareNormal16) texel = texel >= One<Single> ? 0xffffu : 0u;
        return passes(texel, reference) ? One<Single> : 0u;
    }

    [[nodiscard]] ElementWords fetched(const TexelPlace* place, std::uint32_t reference) const {
        if (form.compares) return {compared(place, reference), 0, 0, 0};
        return place != nullptr ? read(*place, false) : border;
    }

    [[nodiscard]] std::uint32_t halfOf(std::uint32_t channel, std::uint32_t single) const {
        if (!form.compares && format.WideFloat()) return DecodeField(format.fields, channel, single, true);
        return Convert<Half, Single>(single, {}, {});
    }

    [[nodiscard]] std::uint32_t pointValue(std::uint32_t single) const {
        if (form.compares || format.fields.kind != NumberKind::Float) return single;
        if (IsNan<Single>(single)) return DefaultNan<Single>;
        return IsDenormal<Single>(single) ? single & SignBit<Single> : single;
    }

    [[nodiscard]] ElementWords single(const Term& term, std::uint32_t reference) const {
        const auto* place = term.source.count != 0 ? &term.source.places[0] : nullptr;
        if (access.half && !form.compares && place != nullptr) return read(*place, true);
        auto channels = fetched(place, reference);
        for (std::uint32_t channel = 0; channel < channels.size(); ++channel) {
            if (access.half) channels[channel] = format.Integer() ? channels[channel] : halfOf(channel, channels[channel]);
            else channels[channel] = pointValue(channels[channel]);
        }
        return channels;
    }

    [[nodiscard]] ElementWords ordered(const std::vector<Term>& terms) const {
        ElementWords result{};
        bool first = true;
        const auto merge = [&](const ElementWords& channels) {
            for (std::uint32_t channel = 0; channel < result.size(); ++channel) {
                const auto value = pointValue(channels[channel]);
                result[channel] = first ? value : sampler.reduction == 1u ? Minimum<Single>(result[channel], value, {}) : Maximum<Single>(result[channel], value, {});
            }
            first = false;
        };
        for (const auto& term : terms) {
            if (term.source.count == 0) merge(border);
            for (std::uint32_t index = 0; index < term.source.count; ++index) merge(read(term.source.places[index], false));
        }
        for (std::uint32_t channel = 0; access.half && channel < result.size(); ++channel) result[channel] = halfOf(channel, result[channel]);
        return result;
    }

    [[nodiscard]] ElementWords blended(const std::vector<Term>& terms, std::uint32_t reference) const {
        context.memory.Assume(UnmeasuredRule::FilteredLastBits);
        std::array<WeightedSum, 4> sums;
        std::uint64_t total = 0;
        const auto components = form.compares ? 1u : static_cast<std::uint32_t>(format.fields.components);
        const auto add = [&](const ElementWords& channels, std::uint64_t weight) {
            for (std::uint32_t channel = 0; channel < components; ++channel) sums[channel].Add(channels[channel], weight);
            total += weight;
        };
        const std::uint32_t shares = isCube() ? CornerShares : 1u;
        for (const auto& term : terms) {
            if (term.source.count == 0) add(fetched(nullptr, reference), term.weight * shares);
            const auto share = term.source.count == CornerShares ? term.weight : term.weight * shares;
            for (std::uint32_t index = 0; index < term.source.count; ++index) add(fetched(&term.source.places[index], reference), share);
        }
        ElementWords result{};
        const auto rounding = format.WideFloat() && !form.compares ? Rounding::TowardZero : Rounding::NearestEven;
        for (std::uint32_t channel = 0; channel < components; ++channel) result[channel] = access.half ? sums[channel].Mean<Half>(total, rounding) : sums[channel].Mean<Single>(total, Rounding::NearestEven);
        return result;
    }

    [[nodiscard]] Point probeOf(const Point& point, const Footprint& footprint, std::uint32_t probe) const {
        if (footprint.probes == 1u) return point;
        auto moved = point;
        const auto along = (probe + 0.5) / footprint.probes - 0.5;
        for (std::uint32_t axis = 0; axis < axes(); ++axis) moved.coordinates[axis] = std::bit_cast<std::uint32_t>(static_cast<float>(number(point.coordinates[axis]) + footprint.spread[axis] * along));
        return moved;
    }

    void sample(std::uint32_t lane) {
        if (form.result == SampleResult::RowBits) return rowBits(lane);
        if (form.result == SampleResult::Zeros) return finish(lane, {});
        const auto footprint = unclampedFootprint(lane);
        if (form.result == SampleResult::Level) return finish(lane, levels(lane, footprint.lod));
        const auto point = pointOf(lane);
        const auto reference = form.compares ? access.AddressWord(lane, referenceWord) : 0u;
        if (form.result == SampleResult::Gathered) return gather(lane, point, footprint.lod, reference);
        const auto choice = chooseLevel(lane, footprint.lod);
        terms.clear();
        for (std::uint32_t probe = 0; probe < footprint.probes; ++probe) {
            const auto moved = probeOf(point, footprint, probe);
            collect(terms, choice.level, LodSteps - choice.nextWeight, moved, choice.magnified);
            if (choice.nextWeight != 0) collect(terms, choice.level + 1u, choice.nextWeight, moved, choice.magnified);
        }
        if (terms.size() == 1u && terms.front().source.count != CornerShares) finish(lane, single(terms.front(), reference));
        else finish(lane, blendsByOrder() ? ordered(terms) : blended(terms, reference));
    }

    [[nodiscard]] ElementWords levels(std::uint32_t lane, std::int32_t unclamped) const {
        const auto last = static_cast<std::int32_t>((view.Levels() - 1u) * LodSteps);
        const auto choice = chooseLevel(lane, unclamped);
        const auto clamped = sampler.mipFilter == MipFilter::Linear ? std::clamp(clampedLod(lane, unclamped), 0, last) : static_cast<std::int32_t>(choice.level * LodSteps);
        const auto result = [&](std::int32_t lod) { return access.half ? Convert<Half, Single>(singleFromLod(lod), {}, {}) : singleFromLod(lod); };
        return {result(clamped), result(unclamped), 0, 0};
    }

    [[nodiscard]] std::uint32_t gatherLevel(std::uint32_t lane, std::int32_t unclamped) const {
        const auto choice = chooseLevel(lane, unclamped);
        const auto last = static_cast<std::int32_t>(view.Levels()) - 1;
        const auto steps = static_cast<std::int32_t>(LodSteps);
        const auto level = sampler.mipFilter == MipFilter::Linear ? static_cast<std::uint32_t>(std::clamp((std::max(clampedLod(lane, unclamped), 0) + steps / 2) / steps, 0, last)) : choice.level;
        if (form.source != LevelSource::Zero && !isVolume()) return level;
        if (level != 0) context.memory.Assume(UnmeasuredRule::GatherLevel);
        return 0;
    }

    void gather(std::uint32_t lane, const Point& point, std::int32_t lod, std::uint32_t reference) {
        const auto level = gatherLevel(lane, lod);
        const auto texels = texelsOf(level, point, true, false, true);
        const auto selected = static_cast<std::uint32_t>(std::countr_zero(access.mask));
        const auto select = form.compares ? FirstComponentSelect : (view.Descriptor().selects >> (selected * 3u)) & 7u;
        constexpr std::array<std::uint32_t, 4> corners{2, 3, 1, 0};
        ElementWords result{};
        for (std::uint32_t index = 0; index < corners.size(); ++index) {
            if (select < FirstComponentSelect) {
                result[index] = format.fields.Constant(select & 1u, access.half);
                continue;
            }
            const auto& source = texels.sources[corners[index]][0];
            const auto channel = form.compares ? 0u : (select - FirstComponentSelect) % format.fields.components;
            if (source.count == CornerShares) result[index] = blended(std::vector<Term>{{source, 1}}, reference)[channel];
            else result[index] = gathered(source, channel, reference);
        }
        for (std::uint32_t index = 0; index < result.size(); ++index) {
            if (!access.half) access.Write(lane, index, result[index]);
            else if (index % 2u != 0) access.Write(lane, index / 2u, (result[index - 1u] & 0xffffu) | (result[index] << 16u));
        }
    }

    [[nodiscard]] std::uint32_t gathered(const TexelSource& source, std::uint32_t channel, std::uint32_t reference) const {
        const auto* place = source.count != 0 ? &source.places[0] : nullptr;
        if (!form.compares && place != nullptr) return read(*place, access.half)[channel];
        const auto value = fetched(place, reference)[channel];
        return access.half && !format.Integer() ? halfOf(channel, value) : value;
    }

    void rowBits(std::uint32_t lane) {
        const auto extent = view.Extent(0);
        const auto start = UnclampedTexels(SubtexelPosition(coordinate(lane, 0), scaleOf(0, 0), true, false), true).texels[0];
        const auto row = std::max(UnclampedTexels(needsRow() ? SubtexelPosition(coordinate(lane, 1), scaleOf(1, 0), true, false) : 0, false).texels[0], 0);
        const std::uint32_t bytes = format.fields.bytes;
        ElementWords stream{};
        if (bytes <= 4u && static_cast<std::uint32_t>(row) < extent.height) {
            for (std::int32_t element = 0; element < 4; ++element) {
                const auto x = static_cast<std::uint32_t>(std::clamp<std::int64_t>(std::int64_t{start} - 1 + element, 0, extent.width - 1u));
                context.memory.Read(view.At(0, {x, static_cast<std::uint32_t>(row), 0, 0}).address, reinterpret_cast<std::byte*>(stream.data()) + static_cast<std::uint32_t>(element) * bytes, bytes);
            }
        }
        access.WriteChannels(lane, stream);
    }

    void finish(std::uint32_t lane, const ElementWords& channels) const {
        if (form.result == SampleResult::Gathered) {
            const auto selected = static_cast<std::uint32_t>(std::countr_zero(access.mask | 8u));
            const auto value = access.Selected(view, {})[selected];
            for (std::uint32_t index = 0; index < (access.half ? 2u : 4u); ++index) access.Write(lane, index, access.half ? value | (value << 16u) : value);
            return;
        }
        if (form.result == SampleResult::Level || form.result == SampleResult::RowBits || form.result == SampleResult::Zeros) access.WriteChannels(lane, channels);
        else access.WriteChannels(lane, access.Selected(view, channels, form.compares));
    }

    const ImageAccess& access;
    Context& context;
    SampleForm form;
    SamplerDescriptor sampler;
    const ImageView& view;
    TexelFormat format;
    ImageKind kind;
    bool unnormalized;
    ElementWords border{};
    std::uint32_t biasWord = 0;
    std::uint32_t referenceWord = 0;
    std::uint32_t gradientWord = 0;
    std::uint32_t gradientWords = 0;
    std::uint32_t coordinateWord = 0;
    std::vector<Term> terms;
};

}

bool ExecuteImageSample(const ImageAccess& access) {
    const auto form = formOf(access.instruction.opcode);
    return form && SampleUnit(access, *form).Execute();
}

}
