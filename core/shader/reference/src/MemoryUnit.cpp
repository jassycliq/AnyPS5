#include "Atomics.hpp"
#include "ElementFormat.hpp"
#include "Execution.hpp"
#include <algorithm>
#include <optional>

namespace ShaderReference {

namespace {

constexpr std::uint64_t DwordMask = ~std::uint64_t{3};
constexpr std::uint32_t IdentitySelects = 0xfac;
constexpr std::uint32_t FirstAtomic = 48;
constexpr std::uint32_t FirstWideAtomic = 80;
constexpr std::uint32_t LastWideAtomic = 96;

std::optional<AtomicFunction> atomicFunction(std::uint32_t index) {
    constexpr std::array<AtomicFunction, 17> functions{
        AtomicFunction::Swap, AtomicFunction::CompareSwap, AtomicFunction::Add, AtomicFunction::Subtract, AtomicFunction::ClampedSubtract, AtomicFunction::SignedMinimum,
        AtomicFunction::UnsignedMinimum, AtomicFunction::SignedMaximum, AtomicFunction::UnsignedMaximum, AtomicFunction::And, AtomicFunction::Or, AtomicFunction::Xor,
        AtomicFunction::Increment, AtomicFunction::Decrement, AtomicFunction::FloatCompareSwap, AtomicFunction::FloatMinimum, AtomicFunction::FloatMaximum,
    };
    if (index >= functions.size()) return std::nullopt;
    return functions[index];
}

enum class Part : std::uint8_t { Whole, Low, High };

struct Transfer {
    bool store = false;
    bool signExtend = false;
    Part part = Part::Whole;
    std::uint32_t bytes = 4;
    std::uint32_t dwords = 1;
};

std::optional<Transfer> transferOf(std::uint32_t opcode) {
    switch (opcode) {
    case 8: return Transfer{false, false, Part::Whole, 1, 1};
    case 9: return Transfer{false, true, Part::Whole, 1, 1};
    case 10: return Transfer{false, false, Part::Whole, 2, 1};
    case 11: return Transfer{false, true, Part::Whole, 2, 1};
    case 12: return Transfer{false, false, Part::Whole, 4, 1};
    case 13: return Transfer{false, false, Part::Whole, 4, 2};
    case 14: return Transfer{false, false, Part::Whole, 4, 4};
    case 15: return Transfer{false, false, Part::Whole, 4, 3};
    case 24: return Transfer{true, false, Part::Low, 1, 1};
    case 25: return Transfer{true, false, Part::High, 1, 1};
    case 26: return Transfer{true, false, Part::Low, 2, 1};
    case 27: return Transfer{true, false, Part::High, 2, 1};
    case 28: return Transfer{true, false, Part::Whole, 4, 1};
    case 29: return Transfer{true, false, Part::Whole, 4, 2};
    case 30: return Transfer{true, false, Part::Whole, 4, 4};
    case 31: return Transfer{true, false, Part::Whole, 4, 3};
    case 32: return Transfer{false, false, Part::Low, 1, 1};
    case 33: return Transfer{false, false, Part::High, 1, 1};
    case 34: return Transfer{false, true, Part::Low, 1, 1};
    case 35: return Transfer{false, true, Part::High, 1, 1};
    case 36: return Transfer{false, false, Part::Low, 2, 1};
    case 37: return Transfer{false, false, Part::High, 2, 1};
    default: return std::nullopt;
    }
}

std::uint32_t extended(const Transfer& kind, std::uint32_t value) {
    const auto unused = 32u - kind.bytes * 8u;
    return kind.signExtend ? static_cast<std::uint32_t>(static_cast<std::int32_t>(value << unused) >> unused) : value;
}

enum class Space : std::uint8_t { Nowhere, Guest, Share, Scratch };

struct Place {
    Space space = Space::Nowhere;
    std::uint64_t address = 0;
    std::uint32_t lane = 0;
};

class VectorMemory {
public:
    explicit VectorMemory(Context& context) : context(context), wave(context.wave), exec(context.wave.Exec()) {}

protected:
    template <typename Function> bool forLanes(Function function) {
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (((exec >> lane) & 1u) != 0) function(lane);
        }
        return true;
    }

    [[nodiscard]] std::byte* local(const Place& place, std::uint32_t bytes) const {
        auto& storage = place.space == Space::Share ? context.share : wave.scratch;
        const std::uint64_t size = place.space == Space::Share ? storage.size() : context.dispatch.scratchBytesPerThread;
        if (place.address + bytes > size) return nullptr;
        return storage.data() + (place.space == Space::Share ? 0 : place.lane * size) + place.address;
    }

    bool fetch(const Place& place, void* data, std::uint32_t bytes) const {
        if (place.space == Space::Guest) return context.memory.Read(place.address, data, bytes);
        const auto* source = place.space == Space::Nowhere ? nullptr : local(place, bytes);
        if (source != nullptr) std::memcpy(data, source, bytes);
        else std::memset(data, 0, bytes);
        return source != nullptr;
    }

    void put(const Place& place, const void* data, std::uint32_t bytes) const {
        if (place.space == Space::Guest) {
            context.memory.Write(place.address, data, bytes);
            return;
        }
        auto* target = place.space == Space::Nowhere ? nullptr : local(place, bytes);
        if (target != nullptr) std::memcpy(target, data, bytes);
    }

    void storePart(std::uint32_t reg, std::uint32_t lane, Part part, std::uint32_t value) const {
        auto& target = wave.Vector(reg, lane);
        if (part == Part::Whole) target = value;
        else if (part == Part::Low) target = (target & 0xffff0000u) | (value & 0xffffu);
        else target = (target & 0xffffu) | (value << 16u);
    }

    template <typename Locate> bool transfer(const Transfer& kind, std::uint32_t source, std::uint32_t destination, Locate locate) {
        return forLanes([&](std::uint32_t lane) {
            std::array<Place, 4> places{};
            for (std::uint32_t index = 0; index < kind.dwords; ++index) places[index] = locate(lane, index * 4u, kind.bytes);
            std::array<std::uint32_t, 4> values{};
            if (kind.store) {
                for (std::uint32_t index = 0; index < kind.dwords; ++index) {
                    values[index] = wave.Vector(source + index, lane) >> (kind.part == Part::High ? 16u : 0u);
                    put(places[index], &values[index], kind.bytes);
                }
                return;
            }
            for (std::uint32_t index = 0; index < kind.dwords; ++index) fetch(places[index], &values[index], kind.bytes);
            values[0] = extended(kind, values[0]);
            if (kind.dwords == 1u) storePart(destination, lane, kind.part, values[0]);
            else for (std::uint32_t index = 0; index < kind.dwords; ++index) wave.Vector(destination + index, lane) = values[index];
        });
    }

    template <typename Word, typename Locate> bool atomic(AtomicFunction function, std::uint32_t source, std::uint32_t destination, bool returns, Locate locate) {
        const auto controls = sizeof(Word) == 8 ? wave.DoubleControls() : wave.SingleControls();
        const auto read = [&](std::uint32_t reg, std::uint32_t lane) {
            if constexpr (sizeof(Word) == 8) return wave.Vector(reg, lane) | (static_cast<std::uint64_t>(wave.Vector(reg + 1u, lane)) << 32u);
            else return wave.Vector(reg, lane);
        };
        return forLanes([&](std::uint32_t lane) {
            constexpr auto words = static_cast<std::uint32_t>(sizeof(Word) / 4u);
            const Place place = locate(lane, 0u, static_cast<std::uint32_t>(sizeof(Word)));
            AtomicOperands<Word> operands{0, read(source, lane), read(source + words, lane)};
            const bool aligned = place.address % sizeof(Word) == 0;
            if (!aligned && place.space == Space::Guest) context.memory.Fault(place.address, true);
            if (aligned && fetch(place, &operands.old, sizeof(Word))) {
                const auto stored = ApplyAtomic<Word>(function, operands, controls);
                put(place, &stored, sizeof(Word));
            }
            if (!returns) return;
            wave.Vector(destination, lane) = static_cast<std::uint32_t>(operands.old);
            if constexpr (sizeof(Word) == 8) wave.Vector(destination + 1u, lane) = static_cast<std::uint32_t>(operands.old >> 32u);
        });
    }

    template <typename Locate> bool access(std::uint32_t opcode, std::uint32_t source, std::uint32_t destination, bool returns, Locate locate) {
        if (const auto kind = transferOf(opcode)) return transfer(*kind, source, destination, locate);
        const bool wide = opcode >= FirstWideAtomic;
        if (opcode < FirstAtomic || opcode > LastWideAtomic) return false;
        const auto function = atomicFunction(opcode - (wide ? FirstWideAtomic : FirstAtomic));
        if (!function) return false;
        return wide ? atomic<std::uint64_t>(*function, source, destination, returns, locate) : atomic<std::uint32_t>(*function, source, destination, returns, locate);
    }

    Context& context;
    Wave& wave;
    std::uint64_t exec;
};

struct BufferDescriptor {
    std::uint64_t base = 0;
    std::uint32_t stride = 0;
    std::uint32_t records = 0;
    std::uint32_t selects = 0;
    std::uint32_t format = 0;
    std::uint32_t indexStride = 8;
    std::uint32_t rangeRule = 0;
    std::uint32_t type = 0;
    bool swizzle = false;
    bool addLane = false;
};

BufferDescriptor descriptorAt(const Wave& wave, std::uint32_t first) {
    std::array<std::uint32_t, 4> words{};
    for (std::uint32_t index = 0; index < 4u; ++index) words[index] = first + index < wave.scalars.size() ? wave.scalars[first + index] : 0u;
    BufferDescriptor descriptor;
    descriptor.base = words[0] | (static_cast<std::uint64_t>(words[1] & 0xffffu) << 32u);
    descriptor.stride = (words[1] >> 16u) & 0x3fffu;
    descriptor.swizzle = (words[1] >> 31u) != 0 && descriptor.stride != 0;
    descriptor.records = words[2];
    descriptor.selects = words[3] & 0xfffu;
    descriptor.format = (words[3] >> 12u) & 0x7fu;
    descriptor.indexStride = 8u << ((words[3] >> 21u) & 3u);
    descriptor.addLane = ((words[3] >> 23u) & 1u) != 0;
    descriptor.rangeRule = (words[3] >> 28u) & 3u;
    descriptor.type = words[3] >> 30u;
    return descriptor;
}

class BufferUnit : VectorMemory {
public:
    BufferUnit(Context& context, const Operation& operation)
        : VectorMemory(context), instruction(operation.instruction), typed(operation.instruction.encoding == Encoding::MTBUF), descriptor(descriptorAt(context.wave, operation.instruction.Bits(1, 16, 5) * 4u)), instructionOffset(instruction.Bits(0, 0, 12)), hasOffset(instruction.Bits(0, 12, 1) != 0), hasIndex(instruction.Bits(0, 13, 1) != 0), address(instruction.Bits(1, 0, 8)), data(instruction.Bits(1, 8, 8)), scalarOffset(ReadScalar32(context, instruction.Bits(1, 24, 8), 0)) {}

    bool Execute() {
        const std::uint32_t opcode = instruction.opcode;
        if (!typed && (opcode == 113u || opcode == 114u)) return true;
        if (instruction.Bits(1, 23, 1) != 0) return false;
        const bool toShare = !typed && instruction.Bits(0, 16, 1) != 0;
        if (toShare) return loadToShare(opcode);
        if (descriptor.type == 1u) {
            context.memory.Fault(descriptor.base, false);
            return true;
        }
        if (descriptor.type > 1u) return true;
        if (typed) return formatted(opcode < 8u ? opcode : opcode - 8u, opcode >= 8u, Part::Whole, instruction.Bits(0, 19, 7), IdentitySelects);
        if (opcode < 8u) return formatted(opcode, false, Part::Whole, descriptor.format, descriptor.selects);
        if (opcode >= 128u && opcode < 136u) return formatted(opcode - 128u, true, Part::Whole, descriptor.format, descriptor.selects);
        if (opcode == 38u || opcode == 39u) return formatted(opcode == 38u ? 0u : 4u, true, Part::High, descriptor.format, descriptor.selects);
        const auto alignment = alignmentOf(opcode);
        return access(opcode, data, data, instruction.Bits(0, 14, 1) != 0, [&](std::uint32_t lane, std::uint32_t component, std::uint32_t bytes) { return locate(lane, component, bytes, alignment); });
    }

private:
    enum class Alignment : std::uint8_t { None, Element, Separate, Together };

    static Alignment alignmentOf(std::uint32_t opcode) {
        if (opcode >= FirstAtomic) return Alignment::Together;
        return opcode == 12u || opcode == 28u ? Alignment::Separate : Alignment::None;
    }

    [[nodiscard]] std::uint32_t index(std::uint32_t lane) const { return (hasIndex ? wave.Vector(address, lane) : 0u) + (descriptor.addLane ? lane : 0u); }
    [[nodiscard]] std::uint32_t offset(std::uint32_t lane) const { return instructionOffset + (hasOffset ? wave.Vector(address + (hasIndex ? 1u : 0u), lane) : 0u); }

    [[nodiscard]] bool inRange(std::uint32_t where, std::uint32_t record, std::uint32_t bytes, bool element) const {
        if (descriptor.format == 0 || descriptor.records == 0) return false;
        const auto end = static_cast<std::uint64_t>(where) + bytes;
        switch (descriptor.rangeRule) {
        case 0: return record < descriptor.records && (element ? end <= descriptor.stride : where < descriptor.stride);
        case 1: return record < descriptor.records;
        case 2: return true;
        default: break;
        }
        if (scalarOffset > descriptor.records) return false;
        const auto left = descriptor.records - scalarOffset;
        return descriptor.swizzle ? record < left && end <= descriptor.stride : end <= left;
    }

    [[nodiscard]] Place locate(std::uint32_t lane, std::uint32_t component, std::uint32_t bytes, Alignment alignment) const {
        const auto record = index(lane);
        const auto where = offset(lane) + component;
        if (!inRange(where, record, bytes, alignment == Alignment::Element)) return {};
        std::uint32_t distance = record * descriptor.stride + where;
        if (descriptor.swizzle) distance = (record / descriptor.indexStride * descriptor.stride + (where & ~3u)) * descriptor.indexStride + (record % descriptor.indexStride) * 4u + (where & 3u);
        distance += scalarOffset;
        const auto misplaced = (descriptor.base & 3u) + (distance & 3u);
        if (alignment == Alignment::Separate && misplaced > 3u) context.memory.Assume(UnmeasuredRule::MisalignedBufferAccess);
        if (alignment == Alignment::None && misplaced % bytes != 0) context.memory.Assume(UnmeasuredRule::MisalignedBufferAccess);
        if (alignment == Alignment::Separate) return {Space::Guest, (descriptor.base & DwordMask) + (distance & ~3u), lane};
        const auto whole = descriptor.base + distance;
        return {Space::Guest, alignment == Alignment::Together ? whole & DwordMask : whole, lane};
    }

    bool formatted(std::uint32_t opcode, bool half, Part part, std::uint32_t code, std::uint32_t selects) {
        const auto format = BufferElementFormat(code);
        const auto components = (opcode & 3u) + 1u;
        if (opcode >= 4u) return !format || storeFormatted(*format, components, half, part, selects);
        return forLanes([&](std::uint32_t lane) {
            const auto values = format ? loadElement(*format, lane, components, half, selects) : ElementWords{};
            if (!half) {
                for (std::uint32_t component = 0; component < components; ++component) wave.Vector(data + component, lane) = values[component];
                return;
            }
            for (std::uint32_t component = 0; component + 1u < components; component += 2u) wave.Vector(data + component / 2u, lane) = (values[component] & 0xffffu) | (values[component + 1u] << 16u);
            if (components % 2u != 0) storePart(data + components / 2u, lane, part == Part::Whole ? Part::Low : part, values[components - 1u]);
        });
    }

    void noteElement(const ElementFormat& format, const Place& place) const {
        const auto size = std::min<std::uint32_t>(format.packed ? format.bytes : format.bytes / format.components, 4u);
        if (place.address % size != 0) context.memory.Assume(UnmeasuredRule::MisalignedBufferElement);
    }

    [[nodiscard]] ElementWords loadElement(const ElementFormat& format, std::uint32_t lane, std::uint32_t components, bool half, std::uint32_t selects) const {
        ElementWords values{};
        const auto source = [&](std::uint32_t component) { return ((selects >> (component * 3u)) & 3u) % format.components; };
        const auto constant = [&](std::uint32_t component) { return ((selects >> (component * 3u)) & 4u) == 0; };
        std::uint32_t fetched = 1;
        for (std::uint32_t component = 0; component < components; ++component) fetched = std::max(fetched, constant(component) ? 1u : source(component) + 1u);
        const auto bytes = format.packed ? format.bytes : fetched * format.bytes / format.components;
        const auto place = locate(lane, 0, bytes, Alignment::Element);
        if (place.space == Space::Nowhere) return values;
        if (selects != IdentitySelects && bytes < format.bytes && locate(lane, 0, format.bytes, Alignment::Element).space == Space::Nowhere) context.memory.Assume(UnmeasuredRule::PartialBufferElementRange);
        noteElement(format, place);
        ElementWords memory{};
        fetch(place, memory.data(), bytes);
        const auto fields = SplitElement(format, memory);
        for (std::uint32_t component = 0; component < components; ++component) {
            values[component] = constant(component) ? format.Constant((selects >> (component * 3u)) & 1u, half) : DecodeField(format, source(component), fields[source(component)], half);
        }
        return values;
    }

    bool storeFormatted(const ElementFormat& format, std::uint32_t components, bool half, Part part, std::uint32_t selects) {
        return forLanes([&](std::uint32_t lane) {
            const auto place = locate(lane, 0, format.bytes, Alignment::Element);
            if (place.space == Space::Nowhere) return;
            noteElement(format, place);
            ElementWords values{};
            for (std::uint32_t component = 0; component < components; ++component) {
                values[component] = half ? wave.Vector(data + component / 2u, lane) >> ((component & 1u) != 0 || part == Part::High ? 16u : 0u) : wave.Vector(data + component, lane);
            }
            const auto chosen = typed ? values : SelectStoredComponents(format, selects, values, half);
            ElementWords fields{};
            for (std::uint32_t component = 0; component < format.components; ++component) fields[component] = EncodeField(format, component, chosen[component], half);
            const auto memory = JoinElement(format, fields);
            put(place, memory.data(), format.bytes);
        });
    }

    bool loadToShare(std::uint32_t opcode) {
        const auto kind = transferOf(opcode);
        const bool narrow = kind && !kind->store && kind->dwords == 1u && kind->part == Part::Whole;
        if (opcode != 0 && !narrow) return false;
        const auto format = BufferElementFormat(descriptor.format);
        return forLanes([&](std::uint32_t lane) {
            const Place target{Space::Share, ((wave.scalars[ScalarCode::M0] & 0xffffu) + instructionOffset + lane * 4u) & ~3u, lane};
            if (local(target, 4) == nullptr) return;
            std::uint32_t value = 0;
            if (narrow) {
                fetch(locate(lane, 0, kind->bytes, alignmentOf(opcode)), &value, kind->bytes);
                value = extended(*kind, value);
            } else if (format) {
                value = loadElement(*format, lane, 1, false, descriptor.selects)[0];
            }
            put(target, &value, 4);
        });
    }

    const Instruction& instruction;
    bool typed;
    BufferDescriptor descriptor;
    std::uint32_t instructionOffset;
    bool hasOffset;
    bool hasIndex;
    std::uint32_t address;
    std::uint32_t data;
    std::uint32_t scalarOffset;
};

class FlatUnit : VectorMemory {
public:
    FlatUnit(Context& context, const Operation& operation)
        : VectorMemory(context), instruction(operation.instruction), address(instruction.Bits(1, 0, 8)), data(instruction.Bits(1, 8, 8)), scalar(instruction.Bits(1, 16, 7)), destination(instruction.Bits(1, 24, 8)), offset(static_cast<std::int32_t>(instruction.Bits(0, 0, 12) << 20u) >> 20) {}

    bool Execute() {
        if (instruction.Bits(0, 13, 1) != 0) return false;
        if (instruction.encoding == Encoding::FLAT && offset != 0) context.memory.Assume(UnmeasuredRule::FlatInstructionOffset);
        const auto place = [&](std::uint32_t lane, std::uint32_t component, std::uint32_t bytes) {
            const auto found = locate(lane, component);
            if (found.address % std::min(bytes, 4u) != 0) context.memory.Assume(found.space == Space::Guest ? UnmeasuredRule::MisalignedGuestAccess : UnmeasuredRule::MisalignedFlatLocalAccess);
            return found;
        };
        return access(instruction.opcode, data, destination, instruction.Bits(0, 16, 1) != 0, place);
    }

private:
    [[nodiscard]] bool hasScalar() const { return scalar != ScalarCode::Null && scalar != 0x7fu; }
    [[nodiscard]] std::uint64_t vectorPair(std::uint32_t lane) const { return wave.Vector(address, lane) | (static_cast<std::uint64_t>(wave.Vector(address + 1u, lane)) << 32u); }

    [[nodiscard]] Place locate(std::uint32_t lane, std::uint32_t component) const {
        const auto distance = static_cast<std::uint64_t>(static_cast<std::int64_t>(offset));
        if (instruction.encoding == Encoding::SCRATCH) {
            const auto base = hasScalar() ? ReadScalar32(context, scalar, 0) : wave.Vector(address, lane);
            return {Space::Scratch, static_cast<std::uint32_t>(base + static_cast<std::uint32_t>(offset) + component), lane};
        }
        if (instruction.encoding == Encoding::GLOBAL) {
            const auto base = hasScalar() ? ReadScalar64(context, scalar, 0) + wave.Vector(address, lane) : vectorPair(lane);
            return {Space::Guest, base + distance + component, lane};
        }
        const auto base = vectorPair(lane);
        const auto aperture = base & ~(ApertureBytes - 1u);
        if (aperture == SharedAperture) return {Space::Share, static_cast<std::uint32_t>(base + distance) + component, lane};
        if (aperture == PrivateAperture) return {Space::Scratch, static_cast<std::uint32_t>(base + distance) + component, lane};
        return {Space::Guest, base + distance + component, lane};
    }

    const Instruction& instruction;
    std::uint32_t address;
    std::uint32_t data;
    std::uint32_t scalar;
    std::uint32_t destination;
    std::int32_t offset;
};

class ScalarMemoryUnit {
public:
    ScalarMemoryUnit(Context& context, const Instruction& instruction) : context(context), wave(context.wave), instruction(instruction), base(instruction.Bits(0, 0, 6) * 2u), data(instruction.Bits(0, 6, 7)) {}

    bool Execute() {
        const std::uint32_t opcode = instruction.opcode;
        if (opcode <= 4u) return load(1u << opcode);
        if (opcode >= 8u && opcode <= 12u) return loadBuffer(1u << (opcode - 8u));
        if (opcode >= 16u && opcode <= 18u) return store(1u << (opcode - 16u));
        if (opcode >= 24u && opcode <= 26u) return storeBuffer(1u << (opcode - 24u));
        if (opcode >= 31u && opcode <= 33u) return true;
        if (opcode == 36u || opcode == 37u) {
            write(0, static_cast<std::uint32_t>(context.report.instructions));
            write(1, static_cast<std::uint32_t>(context.report.instructions >> 32u));
            return true;
        }
        if (opcode >= 38u && opcode <= 41u) return true;
        if (opcode == 42u) {
            write(0, wave.index);
            return true;
        }
        if (opcode >= 64u && opcode <= 76u) return atomic<std::uint32_t>(opcode - 64u, true);
        if (opcode >= 96u && opcode <= 108u) return atomic<std::uint64_t>(opcode - 96u, true);
        if (opcode >= 128u && opcode <= 140u) return atomic<std::uint32_t>(opcode - 128u, false);
        if (opcode >= 160u && opcode <= 172u) return atomic<std::uint64_t>(opcode - 160u, false);
        return false;
    }

private:
    void write(std::uint32_t index, std::uint32_t value) {
        if (data != ScalarCode::Null && data + index < wave.scalars.size()) wave.scalars[data + index] = value;
    }

    [[nodiscard]] std::uint64_t distance() const {
        const auto immediate = static_cast<std::int64_t>(static_cast<std::int32_t>(instruction.Bits(1, 0, 21) << 11u) >> 11);
        return static_cast<std::uint64_t>(immediate) + ReadScalar32(context, instruction.Bits(1, 25, 7), 0);
    }

    [[nodiscard]] std::uint64_t pointer() const { return (wave.Pair(base) & DwordMask) + (distance() & DwordMask); }

    [[nodiscard]] std::optional<std::uint64_t> bufferAddress(std::uint32_t dword, std::uint32_t bytes) const {
        const auto descriptor = descriptorAt(wave, base);
        const auto size = descriptor.stride == 0 ? descriptor.records : static_cast<std::uint64_t>(descriptor.stride) * descriptor.records;
        const auto offset = (distance() & DwordMask) + dword * 4u;
        if (offset + bytes > size || offset + bytes < offset) return std::nullopt;
        return (descriptor.base & DwordMask) + offset;
    }

    bool load(std::uint32_t dwords) {
        std::array<std::uint32_t, 16> values{};
        const auto address = pointer();
        for (std::uint32_t index = 0; index < dwords; ++index) values[index] = context.memory.Load<std::uint32_t>(address + index * 4u);
        for (std::uint32_t index = 0; index < dwords; ++index) write(index, values[index]);
        return true;
    }

    bool loadBuffer(std::uint32_t dwords) {
        std::array<std::uint32_t, 16> values{};
        for (std::uint32_t index = 0; index < dwords; ++index) {
            const auto address = bufferAddress(index, 4);
            if (address) values[index] = context.memory.Load<std::uint32_t>(*address);
        }
        for (std::uint32_t index = 0; index < dwords; ++index) write(index, values[index]);
        return true;
    }

    [[nodiscard]] std::uint32_t source(std::uint32_t index) const { return ReadScalar32(context, data + index, 0); }

    bool store(std::uint32_t dwords) {
        for (std::uint32_t index = 0; index < dwords; ++index) context.memory.Store(pointer() + index * 4u, source(index));
        return true;
    }

    bool storeBuffer(std::uint32_t dwords) {
        for (std::uint32_t index = 0; index < dwords; ++index) {
            const auto address = bufferAddress(index, 4);
            if (address) context.memory.Store(*address, source(index));
        }
        return true;
    }

    template <typename Word> bool atomic(std::uint32_t index, bool buffer) {
        constexpr auto words = static_cast<std::uint32_t>(sizeof(Word) / 4u);
        const auto function = atomicFunction(index < 4u ? index : index + 1u);
        const auto address = buffer ? bufferAddress(0, sizeof(Word)) : pointer();
        const auto read = [&](std::uint32_t first) {
            if constexpr (sizeof(Word) == 8) return source(first) | (static_cast<std::uint64_t>(source(first + 1u)) << 32u);
            else return source(first);
        };
        AtomicOperands<Word> operands{0, read(0), read(words)};
        if (!function) return false;
        if (address && context.memory.Read(*address, &operands.old, sizeof(Word))) context.memory.Store(*address, ApplyAtomic<Word>(*function, operands, {}));
        if (instruction.Bits(0, 16, 1) == 0) return true;
        write(0, static_cast<std::uint32_t>(operands.old));
        if constexpr (sizeof(Word) == 8) write(1, static_cast<std::uint32_t>(operands.old >> 32u));
        return true;
    }

    Context& context;
    Wave& wave;
    const Instruction& instruction;
    std::uint32_t base;
    std::uint32_t data;
};

}

bool ExecuteScalarMemory(Context& context, const Operation& operation) {
    return ScalarMemoryUnit(context, operation.instruction).Execute();
}

bool ExecuteBuffer(Context& context, const Operation& operation) {
    return BufferUnit(context, operation).Execute();
}

bool ExecuteFlat(Context& context, const Operation& operation) {
    return FlatUnit(context, operation).Execute();
}

}
