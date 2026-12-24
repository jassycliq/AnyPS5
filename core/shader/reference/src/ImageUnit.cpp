#include "Atomics.hpp"
#include "ImageAccess.hpp"
#include <bit>

namespace ShaderReference {

namespace {

constexpr std::uint32_t FirstComponentSelect = 4;
constexpr std::uint32_t FirstThreeSelects = 0x1ff;
constexpr std::uint32_t IdentityThreeSelects = 0x1ac;

constexpr std::uint32_t lowBits(std::uint32_t count) { return count >= 32u ? 0xffffffffu : (1u << count) - 1u; }

struct TexelAddress {
    TexelPosition position;
    std::uint32_t mip = 0;
};

class TexelUnit {
public:
    explicit TexelUnit(const ImageAccess& access) : access(access), context(access.context), opcode(access.instruction.opcode), view(context.images.At(access.ImageRegisters())) {}

    bool Execute() {
        if (!access.Usable(view)) return false;
        if (opcode != 14u) access.CountCompressed(view);
        switch (opcode) {
        case 0: return load(false);
        case 1: return load(true);
        case 2: return loadPacked(false, false);
        case 3: return loadPacked(false, true);
        case 4: return loadPacked(true, false);
        case 5: return loadPacked(true, true);
        case 8: return store(false);
        case 9: return store(true);
        case 10: return storePacked(false);
        case 11: return storePacked(true);
        case 14: return sizes();
        case 66: return loadRow(2, false);
        case 67: return loadRow(4, false);
        case 74: return loadRow(2, true);
        case 75: return loadRow(4, true);
        case 82: return storeRow(2, false);
        case 83: return storeRow(4, false);
        case 90: return storeRow(2, true);
        case 91: return storeRow(4, true);
        case 112: return loadRowBits(2, false);
        case 113: return loadRowBits(4, false);
        case 115: return loadRowBits(2, true);
        case 116: return loadRowBits(4, true);
        case 118: return storeRowBits(2, false);
        case 119: return storeRowBits(4, false);
        case 121: return storeRowBits(2, true);
        case 122: return storeRowBits(4, true);
        case 128: return load(false);
        default: return opcode >= 15u && opcode <= 31u && atomic();
        }
    }

private:
    [[nodiscard]] TexelAddress addressOf(std::uint32_t lane, bool hasMip) const {
        const auto part = [&](std::uint32_t index) { return access.AddressPart(lane, 0, index, access.shortAddress); };
        const auto count = access.Coordinates();
        const bool line = access.Is(AddressShape::Line) || access.Is(AddressShape::LineArray);
        TexelAddress result;
        result.position.x = part(0);
        if (!line) result.position.y = part(1);
        if (access.Is(AddressShape::PlaneSamples) || access.Is(AddressShape::PlaneSamplesArray)) result.position.sample = storedSample(part(count - 1u));
        if (access.AddressesSlices()) result.position.slice = part(line ? 1u : 2u);
        if (hasMip) result.mip = part(count);
        return result;
    }

    [[nodiscard]] std::uint32_t storedSample(std::uint32_t sample) const {
        if (!view.Descriptor().HasSamples() || sample < view.Samples()) return sample;
        context.memory.Assume(UnmeasuredRule::SampleIndexPastCount);
        return sample % view.Samples();
    }

    [[nodiscard]] std::optional<TexelPlace> placeOf(const TexelAddress& address) const { return view.Find(address.mip, address.position); }

    [[nodiscard]] bool readable() const { return view.State() == ViewState::Ready; }

    bool load(bool hasMip) const {
        access.ForLanes([&](std::uint32_t lane) {
            const auto place = readable() ? placeOf(addressOf(lane, hasMip)) : std::nullopt;
            access.WriteChannels(lane, access.Selected(view, place ? access.Fetch(view.Format(), *place, access.half) : ElementWords{}));
        });
        return true;
    }

    bool store(bool hasMip) const {
        if (!readable()) return true;
        if (view.Format().IgnoresStores()) return true;
        if (!view.Format().Writable()) return access.Stop("stores to image format " + std::to_string(view.Descriptor().format));
        const auto& fields = view.Format().fields;
        auto selection = fields;
        if (fields.components == 3u && (view.Descriptor().selects & FirstThreeSelects) != IdentityThreeSelects) {
            selection.components = 4;
            context.memory.Assume(UnmeasuredRule::ThreeChannelStoreOrder);
        }
        access.ForLanes([&](std::uint32_t lane) {
            const auto place = placeOf(addressOf(lane, hasMip));
            if (!place) return;
            const auto chosen = SelectStoredComponents(selection, view.Descriptor().selects, access.ReadChannels(lane), access.half);
            ElementWords encoded{};
            for (std::uint32_t component = 0; component < fields.components; ++component) encoded[component] = EncodeField(fields, component, chosen[component], access.half);
            const auto memory = JoinElement(fields, encoded);
            context.memory.Write(place->address, memory.data(), fields.bytes);
        });
        return true;
    }

    bool loadPacked(bool hasMip, bool extend) const {
        const std::uint32_t bytes = view.Format().fields.bytes;
        access.ForLanes([&](std::uint32_t lane) {
            ElementWords words{};
            const auto place = readable() ? placeOf(addressOf(lane, hasMip)) : std::nullopt;
            if (place) context.memory.Read(place->address, words.data(), bytes);
            if (extend && bytes < 4u) words[0] = static_cast<std::uint32_t>(static_cast<std::int32_t>(words[0] << (32u - bytes * 8u)) >> (32u - bytes * 8u));
            access.WriteChannels(lane, words);
        });
        return true;
    }

    bool storePacked(bool hasMip) const {
        if (!readable()) return true;
        access.ForLanes([&](std::uint32_t lane) {
            const auto place = placeOf(addressOf(lane, hasMip));
            const auto words = access.ReadChannels(lane);
            if (place) context.memory.Write(place->address, words.data(), view.Format().fields.bytes);
        });
        return true;
    }

    [[nodiscard]] bool narrowRow(std::uint32_t texels) const { return texels * view.Format().fields.bytes <= 4u && view.Format().coding == TexelCoding::Fields; }

    [[nodiscard]] bool rowInside(const TexelAddress& address, std::uint32_t texels) const {
        const auto extent = view.Extent(address.mip);
        return static_cast<std::uint64_t>(address.position.x) + texels <= extent.width && placeOf(address).has_value();
    }

    bool loadRow(std::uint32_t texels, bool hasMip) const {
        const std::uint32_t components = view.Format().fields.components;
        const bool complete = readable() && narrowRow(texels) && access.mask == lowBits(texels * components);
        access.ForLanes([&](std::uint32_t lane) {
            ElementWords values{};
            auto address = addressOf(lane, hasMip);
            if (complete && rowInside(address, texels)) {
                address.position.x &= ~(texels - 1u);
                for (std::uint32_t index = 0; index < texels * components; ++index) {
                    if (index != 0 && index % components == 0) ++address.position.x;
                    values[index] = access.Fetch(view.Format(), *placeOf(address), access.half)[index % components];
                }
            }
            access.WriteChannels(lane, values);
        });
        return true;
    }

    bool loadRowBits(std::uint32_t texels, bool hasMip) const {
        const std::uint32_t bytes = view.Format().fields.bytes;
        const bool complete = readable() && narrowRow(texels) && access.mask == 1u;
        access.ForLanes([&](std::uint32_t lane) {
            ElementWords values{};
            auto address = addressOf(lane, hasMip);
            if (complete && rowInside(address, texels)) {
                address.position.x &= ~(texels - 1u);
                for (std::uint32_t index = 0; index < texels; ++index, ++address.position.x) context.memory.Read(placeOf(address)->address, reinterpret_cast<std::byte*>(values.data()) + index * bytes, bytes);
            }
            access.WriteChannels(lane, values);
        });
        return true;
    }

    bool storeRow(std::uint32_t texels, bool hasMip) const {
        const auto& fields = view.Format().fields;
        if (!readable() || !narrowRow(texels) || access.mask != lowBits(texels * fields.components)) return true;
        const auto group = 4u / fields.bytes;
        access.ForLanes([&](std::uint32_t lane) {
            auto address = addressOf(lane, hasMip);
            if (!rowInside(address, texels)) return;
            const auto values = access.ReadChannels(lane);
            const auto first = address.position.x % group;
            for (std::uint32_t index = 0; index < texels && first + index < group; ++index, ++address.position.x) {
                ElementWords encoded{};
                for (std::uint32_t component = 0; component < fields.components; ++component) encoded[component] = EncodeField(fields, component, values[index * fields.components + component], access.half);
                const auto memory = JoinElement(fields, encoded);
                context.memory.Write(placeOf(address)->address, memory.data(), fields.bytes);
            }
        });
        return true;
    }

    bool storeRowBits(std::uint32_t texels, bool hasMip) const {
        const std::uint32_t bytes = view.Format().fields.bytes;
        if (!readable() || !narrowRow(texels) || access.mask != 1u) return true;
        access.ForLanes([&](std::uint32_t lane) {
            const auto address = addressOf(lane, hasMip);
            if (!rowInside(address, texels)) return;
            const auto start = placeOf(address)->address;
            const auto value = access.Data(lane, 0);
            const auto size = std::min<std::uint32_t>(texels * bytes, 4u - static_cast<std::uint32_t>(start % 4u));
            context.memory.Write(start, &value, size);
        });
        return true;
    }

    template <typename Word> bool atomicOn(AtomicFunction function, std::uint32_t bytes) const {
        const auto controls = sizeof(Word) == 8 ? context.wave.DoubleControls() : context.wave.SingleControls();
        constexpr auto words = static_cast<std::uint32_t>(sizeof(Word) / 4u);
        const auto unused = static_cast<std::uint32_t>(sizeof(Word) * 8u) - bytes * 8u;
        const bool isSigned = function == AtomicFunction::SignedMinimum || function == AtomicFunction::SignedMaximum;
        const auto fitted = [&](Word value) {
            value = static_cast<Word>(value << unused);
            return isSigned ? static_cast<Word>(static_cast<std::make_signed_t<Word>>(value) >> unused) : static_cast<Word>(value >> unused);
        };
        const auto read = [&](std::uint32_t lane, std::uint32_t first) {
            if constexpr (sizeof(Word) == 8) return access.Data(lane, first) | (static_cast<std::uint64_t>(access.Data(lane, first + 1u)) << 32u);
            else return fitted(access.Data(lane, first));
        };
        access.ForLanes([&](std::uint32_t lane) {
            const AtomicOperands<Word> operands{0, read(lane, 0), read(lane, words)};
            const auto place = placeOf(addressOf(lane, false));
            Word old = 0;
            if (place && context.memory.Read(place->address, &old, bytes)) {
                const auto stored = ApplyAtomic<Word>(function, {fitted(old), operands.data, operands.second}, controls);
                context.memory.Write(place->address, &stored, bytes);
            }
            if (!access.returns) return;
            access.Write(lane, 0, static_cast<std::uint32_t>(old));
            if constexpr (sizeof(Word) == 8) access.Write(lane, 1, static_cast<std::uint32_t>(old >> 32u));
        });
        return true;
    }

    bool atomic() const {
        const auto function = MemoryAtomicFunction(opcode - 15u);
        if (!function) return false;
        if (!readable()) return true;
        const bool compares = *function == AtomicFunction::CompareSwap || *function == AtomicFunction::FloatCompareSwap;
        const auto operands = static_cast<std::uint32_t>(std::popcount(access.mask)) / (compares ? 2u : 1u);
        const std::uint32_t bytes = view.Format().fields.bytes;
        if (operands * 4u < bytes || operands > 2u) return access.Stop("an atomic with " + std::to_string(operands) + " data words on " + std::to_string(bytes) + "-byte texels");
        return operands == 2u ? atomicOn<std::uint64_t>(*function, bytes) : atomicOn<std::uint32_t>(*function, bytes);
    }

    bool sizes() const {
        const auto kind = view.Descriptor().kind;
        access.ForLanes([&](std::uint32_t lane) {
            ElementWords result{};
            if (readable()) {
                const auto extent = view.Extent(access.AddressPart(lane, 0, 0, access.shortAddress));
                const bool slices = access.AddressesSlices();
                result = {extent.width, extent.height, 0, view.Levels()};
                if (view.Descriptor().IsLine()) result[1] = slices ? extent.slices : 0u;
                else if (slices || kind == ImageKind::Volume) result[2] = extent.slices;
            }
            access.WriteChannels(lane, result);
        });
        return true;
    }

    const ImageAccess& access;
    Context& context;
    std::uint32_t opcode;
    const ImageView& view;
};

}

ImageAccess::ImageAccess(Context& context, const Instruction& instruction)
    : context(context), instruction(instruction), mask(instruction.Bits(0, 8, 4)), half(instruction.Bits(1, 31, 1) != 0), shortAddress(instruction.Bits(1, 30, 1) != 0), returns(instruction.Bits(0, 13, 1) != 0), unnormalized(instruction.Bits(0, 12, 1) != 0), addressShape(static_cast<AddressShape>(instruction.Bits(0, 3, 3))), extraWords(instruction.Bits(0, 1, 2)), address(instruction.Bits(1, 0, 8)), data(instruction.Bits(1, 8, 8)) {}

std::uint32_t ImageAccess::AddressWord(std::uint32_t lane, std::uint32_t index) const {
    if (index == 0 || extraWords == 0) return context.wave.Vector(address + index, lane);
    const auto byte = index - 1u;
    return byte < extraWords * 4u ? context.wave.Vector(instruction.Bits(2u + byte / 4u, (byte % 4u) * 8u, 8), lane) : 0u;
}

std::uint32_t ImageAccess::AddressPart(std::uint32_t lane, std::uint32_t firstWord, std::uint32_t index, bool shortParts) const {
    if (!shortParts) return AddressWord(lane, firstWord + index);
    return (AddressWord(lane, firstWord + index / 2u) >> (index % 2u * 16u)) & 0xffffu;
}

std::uint32_t ImageAccess::Coordinates() const {
    constexpr std::array<std::uint8_t, 8> counts{1, 2, 3, 3, 2, 3, 3, 4};
    return counts[static_cast<std::size_t>(addressShape)];
}

bool ImageAccess::AddressesSlices() const { return !Is(AddressShape::Line) && !Is(AddressShape::Plane) && !Is(AddressShape::PlaneSamples); }

ImageWords ImageAccess::ImageRegisters() const {
    ImageWords words{};
    const auto first = instruction.Bits(1, 16, 5) * 4u;
    const auto count = instruction.Bits(0, 15, 1) != 0 ? 4u : 8u;
    for (std::uint32_t index = 0; index < count; ++index) words[index] = first + index < context.wave.scalars.size() ? context.wave.scalars[first + index] : 0u;
    return words;
}

SamplerWords ImageAccess::SamplerRegisters() const {
    SamplerWords words{};
    const auto first = instruction.Bits(1, 21, 5) * 4u;
    for (std::uint32_t index = 0; index < 4u; ++index) words[index] = first + index < context.wave.scalars.size() ? context.wave.scalars[first + index] : 0u;
    return words;
}

std::uint32_t ImageAccess::Data(std::uint32_t lane, std::uint32_t index) const { return context.wave.Vector(data + index, lane); }

void ImageAccess::Write(std::uint32_t lane, std::uint32_t index, std::uint32_t value) const { context.wave.Vector(data + index, lane) = value; }

void ImageAccess::WriteChannels(std::uint32_t lane, const ElementWords& channels) const {
    std::uint32_t next = 0;
    for (std::uint32_t channel = 0; channel < 4u; ++channel) {
        if (((mask >> channel) & 1u) == 0) continue;
        if (!half) Write(lane, next, channels[channel]);
        else if (next % 2u == 0) Write(lane, next / 2u, channels[channel] & 0xffffu);
        else Write(lane, next / 2u, Data(lane, next / 2u) | (channels[channel] << 16u));
        ++next;
    }
}

ElementWords ImageAccess::ReadChannels(std::uint32_t lane) const {
    ElementWords channels{};
    std::uint32_t next = 0;
    for (std::uint32_t channel = 0; channel < 4u; ++channel) {
        if (((mask >> channel) & 1u) == 0) continue;
        channels[channel] = half ? (Data(lane, next / 2u) >> (next % 2u * 16u)) & 0xffffu : Data(lane, next);
        ++next;
    }
    return channels;
}

ElementWords ImageAccess::Selected(const ImageView& view, const ElementWords& channels, bool comparison) const {
    if (view.State() == ViewState::Null || view.State() == ViewState::Reserved) return {};
    const auto& fields = view.Format().fields;
    const std::uint32_t components = comparison ? 1u : fields.components;
    ElementWords result{};
    for (std::uint32_t channel = 0; channel < 4u; ++channel) {
        const auto select = (view.Descriptor().selects >> (channel * 3u)) & 7u;
        if (select < FirstComponentSelect) result[channel] = fields.Constant(select & 1u, half);
        else if (components != 0) result[channel] = channels[(select - FirstComponentSelect) % components];
    }
    return result;
}

ElementWords ImageAccess::Fetch(const TexelFormat& format, const TexelPlace& place, bool halfResults) const {
    ElementWords element{};
    context.memory.Read(place.address, element.data(), format.fields.bytes);
    const auto texel = DecodeTexel(format, element, place.texel, halfResults);
    if (texel.assumed) context.memory.Assume(UnmeasuredRule::BlockAlphaInterpolation);
    return texel.channels;
}

bool ImageAccess::Stop(const std::string& reason) const {
    context.report.stopDetail = reason;
    return false;
}

bool ImageAccess::Usable(const ImageView& view) const {
    const auto& image = view.Descriptor();
    if (view.State() == ViewState::Reserved) context.memory.Fault(image.base, false);
    if (view.State() == ViewState::UnknownFormat) return Stop("image format " + std::to_string(image.format));
    if (view.State() == ViewState::UnknownLayout) return Stop("tile mode " + std::to_string(image.swizzleMode) + " with " + std::to_string(view.Format().fields.bytes) + "-byte elements and " + std::to_string(view.Samples()) + " samples");
    return true;
}

void ImageAccess::CountCompressed(const ImageView& view) const {
    if (view.Descriptor().compressed) ForLanes([&](std::uint32_t) { context.memory.Assume(UnmeasuredRule::CompressionKeys); });
}

bool ExecuteTexelAccess(const ImageAccess& access) { return TexelUnit(access).Execute(); }

bool ExecuteImage(Context& context, const Operation& operation) {
    const std::uint32_t opcode = operation.instruction.opcode;
    const ImageAccess access(context, operation.instruction);
    const bool rows = opcode == 66u || opcode == 67u || opcode == 74u || opcode == 75u || opcode == 82u || opcode == 83u || opcode == 90u || opcode == 91u;
    const bool rowBits = opcode >= 112u && opcode <= 122u;
    if (opcode == 230u || opcode == 231u) return ExecuteRayTest(access, operation.address);
    return opcode < 32u || opcode == 128u || rows || rowBits ? ExecuteTexelAccess(access) : ExecuteImageSample(access);
}

}
