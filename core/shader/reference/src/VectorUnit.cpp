#include "VectorUnit.hpp"
#include "ApproximateMath.hpp"
#include "Division.hpp"
#include <algorithm>
#include <bit>

namespace ShaderReference {

using namespace LaneType;

namespace {

constexpr std::array<std::uint32_t, 9> HalfConstants{0x3800u, 0xb800u, 0x3c00u, 0xbc00u, 0x4000u, 0xc000u, 0x4400u, 0xc400u, 0x3118u};
constexpr std::uint32_t QuadLanes = 4;
constexpr std::uint32_t RowLanes = 16;
constexpr std::uint8_t InvalidLane = 0xff;

std::int32_t asSigned(std::uint32_t value) { return static_cast<std::int32_t>(value); }
std::int32_t signed16(std::uint32_t value) { return static_cast<std::int16_t>(value); }
std::int32_t signed24(std::uint32_t value) { return static_cast<std::int32_t>(value << 8u) >> 8; }
std::uint32_t unsigned24(std::uint32_t value) { return value & 0xffffffu; }

std::uint32_t clampUnsigned(std::int64_t value, std::uint32_t largest) {
    return static_cast<std::uint32_t>(std::clamp<std::int64_t>(value, 0, largest));
}

std::uint32_t clampSigned(std::int64_t value, std::int64_t largest) {
    return static_cast<std::uint32_t>(std::clamp<std::int64_t>(value, -largest - 1, largest));
}

std::uint32_t selectPart(std::uint32_t value, std::uint32_t select, bool signExtend) {
    if (select < 4u) {
        const auto part = (value >> (select * 8u)) & 0xffu;
        return signExtend ? static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int8_t>(part))) : part;
    }
    if (select < 6u) {
        const auto part = (value >> ((select - 4u) * 16u)) & 0xffffu;
        return signExtend ? static_cast<std::uint32_t>(signed16(part)) : part;
    }
    return value;
}

std::uint32_t placePart(std::uint32_t value, std::uint32_t old, std::uint32_t select, std::uint32_t unused) {
    if (select >= 6u) return value;
    const auto width = select < 4u ? 8u : 16u;
    const auto shift = select < 4u ? select * 8u : (select - 4u) * 16u;
    const auto mask = ((1u << width) - 1u) << shift;
    const auto placed = (value << shift) & mask;
    if (unused == 2u) return (old & ~mask) | placed;
    if (unused == 0u) return placed;
    const auto extended = static_cast<std::uint32_t>(static_cast<std::int32_t>((value << shift) << (32u - width - shift)) >> (32u - width - shift));
    return extended & ~((1u << shift) - 1u);
}

std::uint32_t bitFieldUnsigned(std::uint32_t value, std::uint32_t offset, std::uint32_t width) {
    return (value >> (offset & 31u)) & ((1u << (width & 31u)) - 1u);
}

std::uint32_t bitFieldSigned(std::uint32_t value, std::uint32_t offset, std::uint32_t width) {
    width &= 31u;
    if (width == 0) return 0;
    const auto field = static_cast<std::uint32_t>(asSigned(value) >> (offset & 31u));
    return static_cast<std::uint32_t>(static_cast<std::int32_t>(field << (32u - width)) >> (32u - width));
}

std::uint32_t reverseBits(std::uint32_t value) {
    std::uint32_t result = 0;
    for (std::uint32_t bit = 0; bit < 32u; ++bit) result |= ((value >> bit) & 1u) << (31u - bit);
    return result;
}

std::uint32_t firstDifferentBit(std::uint32_t value) {
    const auto flipped = asSigned(value) < 0 ? ~value : value;
    return flipped == 0 ? 0xffffffffu : static_cast<std::uint32_t>(std::countl_zero(flipped));
}

std::uint32_t permuteBytes(std::uint32_t high, std::uint32_t low, std::uint32_t selects) {
    std::uint32_t result = 0;
    for (std::uint32_t index = 0; index < 4u; ++index) {
        const auto select = (selects >> (index * 8u)) & 0xffu;
        std::uint32_t byte = 0xffu;
        if (select < 4u) byte = (low >> (select * 8u)) & 0xffu;
        else if (select < 8u) byte = (high >> ((select - 4u) * 8u)) & 0xffu;
        else if (select == 8u) byte = (low & 0x8000u) != 0 ? 0xffu : 0u;
        else if (select == 9u) byte = (low & 0x80000000u) != 0 ? 0xffu : 0u;
        else if (select == 10u) byte = (high & 0x8000u) != 0 ? 0xffu : 0u;
        else if (select == 11u) byte = (high & 0x80000000u) != 0 ? 0xffu : 0u;
        else if (select == 12u) byte = 0u;
        result |= byte << (index * 8u);
    }
    return result;
}

template <typename F> std::uint32_t signedNorm(typename F::Word bits, const FloatControls& controls) {
    bits = FlushInput<F>(bits, controls);
    if (IsNan<F>(bits)) return 0;
    if (Magnitude<F>(bits) >= One<F>) return IsNegative<F>(bits) ? 0x8001u : 0x7fffu;
    const auto value = Expand<F>(bits);
    const auto scaled = static_cast<std::uint32_t>(RoundShift(value.significand * 0x7fffu, -value.exponent, Rounding::NearestEven, value.negative));
    return (value.negative ? 0u - scaled : scaled) & 0xffffu;
}

template <typename F> std::uint32_t unsignedNorm(typename F::Word bits, const FloatControls& controls) {
    bits = FlushInput<F>(bits, controls);
    if (IsNan<F>(bits) || IsNegative<F>(bits)) return 0;
    if (Magnitude<F>(bits) >= One<F>) return 0xffffu;
    const auto value = Expand<F>(bits);
    return static_cast<std::uint32_t>(RoundShift(value.significand * 0xffffu, -value.exponent, Rounding::NearestEven, false));
}

std::uint32_t packUnsignedByte(std::uint32_t value, std::uint32_t select, std::uint32_t base, const FloatControls& controls) {
    const auto byte = static_cast<std::uint32_t>(ToInteger<Single>(value, controls.rounding, 0, 255, controls));
    const auto shift = (select & 3u) * 8u;
    return (base & ~(0xffu << shift)) | (byte << shift);
}

template <typename F> typename F::Word minimum3(typename F::Word a, typename F::Word b, typename F::Word c, const FloatControls& controls) {
    return Minimum<F>(Minimum<F>(a, b, controls), c, controls);
}

template <typename F> typename F::Word maximum3(typename F::Word a, typename F::Word b, typename F::Word c, const FloatControls& controls) {
    return Maximum<F>(Maximum<F>(a, b, controls), c, controls);
}

template <typename F> typename F::Word median(typename F::Word a, typename F::Word b, typename F::Word c, const FloatControls& controls) {
    if (IsNan<F>(a) || IsNan<F>(b) || IsNan<F>(c)) return minimum3<F>(a, b, c, controls);
    const auto larger = Maximum<F>(a, b, controls);
    const auto smaller = Minimum<F>(a, b, controls);
    return Maximum<F>(smaller, Minimum<F>(larger, c, controls), controls);
}

template <typename T> T median(T a, T b, T c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }

struct CubeFace {
    std::uint32_t id;
    std::uint32_t s;
    std::uint32_t t;
    std::uint32_t major;
};

CubeFace cubeFace(std::uint32_t x, std::uint32_t y, std::uint32_t z, FloatControls controls) {
    controls.keepInputs = false;
    controls.keepResults = false;
    const auto magnitude = [&](std::uint32_t value) { return Magnitude<Single>(FlushInput<Single>(value, controls)); };
    const auto atLeast = [&](std::uint32_t first, std::uint32_t second) {
        const auto order = Compare<Single>(magnitude(first), magnitude(second), controls);
        return order == Order::Greater || order == Order::Equal;
    };
    const auto below = [&](std::uint32_t value) { return IsNegative<Single>(value) && !IsZero<Single>(magnitude(value)) && !IsNan<Single>(value); };
    const auto passed = [&](std::uint32_t value, bool negated) {
        const auto bits = negated ? value ^ SignBit<Single> : value;
        return controls.ieee && IsNan<Single>(bits) ? bits | QuietBit<Single> : bits;
    };
    const auto twice = [&](std::uint32_t value) { return Add<Single>(Scale<Single>(FlushInput<Single>(value, controls), 1, controls), 0, controls); };
    if (atLeast(z, x) && atLeast(z, y)) return {below(z) ? 5u : 4u, passed(x, below(z)), passed(y, true), twice(z)};
    if (atLeast(y, x)) return {below(y) ? 3u : 2u, passed(x, false), passed(z, below(y)), twice(y)};
    return {below(x) ? 1u : 0u, passed(z, !below(x)), passed(y, true), twice(x)};
}

std::uint32_t multiplyLit(std::uint32_t a, std::uint32_t b, std::uint32_t c, const FloatControls& controls) {
    constexpr auto lowest = SignBit<Single> | LargestFinite<Single>;
    b = FlushInput<Single>(b, controls);
    c = FlushInput<Single>(c, controls);
    if (IsNan<Single>(b) || b == lowest || b == (SignBit<Single> | Infinity<Single>) || IsNan<Single>(c) || IsNegative<Single>(c) || IsZero<Single>(c)) return lowest;
    return MultiplyLegacy<Single>(a, b, controls);
}

std::uint32_t offsetFromNibble(std::uint32_t value) {
    const auto nibble = static_cast<std::int32_t>((value & 0xfu) ^ 8u) - 8;
    return Round<Single>(Real<std::uint64_t>{nibble < 0, -4, static_cast<std::uint64_t>(nibble < 0 ? -nibble : nibble)}, {});
}

}

VectorUnit::VectorUnit(Context& context, const Operation& operation) : context(context), wave(context.wave), operation(operation), vector(operation.vector), mask(context.wave.Exec()) {
    selectLanes();
}

void VectorUnit::selectLanes() {
    if (vector.laneSource == LaneSource::Own) return;
    const auto word = operation.instruction.extra;
    const auto exec = wave.Exec();
    const bool wide = vector.laneSource == LaneSource::Dpp16;
    const auto control = (word >> 8u) & 0x1ffu;
    const bool boundZero = wide && ((word >> 19u) & 1u) != 0;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        const auto row = lane & ~(RowLanes - 1u);
        const auto place = lane % RowLanes;
        const auto amount = control & 0xfu;
        std::uint32_t source = InvalidLane;
        if (!wide) source = (lane & ~7u) + ((word >> (8u + (lane & 7u) * 3u)) & 7u);
        else if (control <= 0xffu) source = (lane & ~(QuadLanes - 1u)) + ((control >> ((lane % QuadLanes) * 2u)) & 3u);
        else if (control <= 0x10fu) source = place + amount < RowLanes ? lane + amount : InvalidLane;
        else if (control <= 0x11fu) source = place >= amount ? lane - amount : InvalidLane;
        else if (control <= 0x12fu) source = row + ((place + RowLanes - amount) % RowLanes);
        else if (control == 0x140u) source = row + RowLanes - 1u - place;
        else if (control == 0x141u) source = (lane & ~7u) + 7u - (lane & 7u);
        else if (control >= 0x150u && control <= 0x15fu) source = row + amount;
        else if (control >= 0x160u && control <= 0x16fu) source = row + (place ^ amount);
        const bool readable = source != InvalidLane && (vector.fetchInactive || ((exec >> source) & 1u) != 0);
        const auto bit = 1ull << lane;
        sourceLanes[lane] = static_cast<std::uint8_t>(source == InvalidLane ? lane : source);
        if (!readable) (wide && !boundZero ? mask : zeroed) ^= wide && !boundZero ? mask & bit : bit;
        if (wide && (((word >> (24u + place / QuadLanes)) & 1u) == 0 || ((word >> (28u + lane / RowLanes)) & 1u) == 0)) mask &= ~bit;
    }
}

std::uint32_t VectorUnit::localDirect() const {
    const auto m0 = wave.scalars[ScalarCode::M0];
    const auto address = m0 & 0xffffu;
    const auto type = (m0 >> 16u) & 7u;
    constexpr std::array<std::uint32_t, 8> sizes{1, 2, 4, 0, 1, 2, 0, 0};
    std::uint32_t value = 0;
    if (sizes[type] != 0 && address + sizes[type] <= context.share.size()) std::memcpy(&value, context.share.data() + address, sizes[type]);
    if (type == 4u) return static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int8_t>(value)));
    if (type == 5u) return static_cast<std::uint32_t>(signed16(value));
    return value;
}

std::uint32_t VectorUnit::scalarLane(const Operand& operand) const {
    if (operand.code == ScalarCode::LocalDirect) return localDirect();
    return ReadScalar32(context, operand.code, operation.instruction.extra);
}

void VectorUnit::loadRaw(std::uint32_t index, Lanes<U32>& lanes) const {
    const auto& operand = vector.sources[index];
    if (operand.code < ScalarCode::FirstVector) {
        lanes.fill(scalarLane(operand));
        return;
    }
    const auto reg = operand.code - ScalarCode::FirstVector;
    const bool moved = index == vector.movedSource && vector.laneSource != LaneSource::Own;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        lanes[lane] = moved && ((zeroed >> lane) & 1u) != 0 ? 0u : wave.Vector(reg, moved ? sourceLanes[lane] : lane);
    }
}

template <typename T> typename T::Word VectorUnit::applyModifiers(typename T::Word value, const Operand& operand) const {
    constexpr bool narrow = std::is_same_v<T, U16> || std::is_same_v<T, F16>;
    constexpr auto sign = typename T::Word{1} << (narrow ? 15u : sizeof(typename T::Word) * 8u - 1u);
    if (operand.absolute) value &= ~sign;
    return operand.negate ? value ^ sign : value;
}

template <typename T> Lanes<T> VectorUnit::load(std::uint32_t index) const {
    const auto& operand = vector.sources[index];
    Lanes<T> lanes{};
    constexpr bool isFloat = requires { typename T::Format; };
    if constexpr (sizeof(typename T::Word) == 8) {
        if (operand.code < ScalarCode::FirstVector) {
            auto value = ReadScalar64(context, operand.code, operation.instruction.extra);
            if (operand.code == ScalarCode::Literal && isFloat) value <<= 32u;
            if (operand.code == ScalarCode::Literal && std::is_same_v<T, I64>) value = static_cast<std::uint64_t>(static_cast<std::int64_t>(asSigned(static_cast<std::uint32_t>(value))));
            lanes.fill(value);
        } else {
            const auto reg = operand.code - ScalarCode::FirstVector;
            for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) lanes[lane] = wave.Vector(reg, lane) | (static_cast<std::uint64_t>(wave.Vector(reg + 1u, lane)) << 32u);
        }
    } else {
        constexpr bool narrow = std::is_same_v<T, U16> || std::is_same_v<T, F16>;
        if constexpr (std::is_same_v<T, F16>) {
            if (operand.code >= ScalarCode::FirstFloat && operand.code <= ScalarCode::LastFloat) lanes.fill(HalfConstants[operand.code - ScalarCode::FirstFloat]);
            else loadRaw(index, lanes);
        } else {
            loadRaw(index, lanes);
        }
        if (operand.select != 6u) {
            for (auto& value : lanes) value = selectPart(value, operand.select, operand.signExtend);
        }
        if (operand.half) {
            for (auto& value : lanes) value >>= 16u;
        }
        if constexpr (narrow) {
            for (auto& value : lanes) value &= 0xffffu;
        }
    }
    if (operand.absolute || operand.negate) {
        for (auto& value : lanes) value = applyModifiers<T>(value, operand);
    }
    return lanes;
}

Lanes<U32> VectorUnit::loadWhole(std::uint32_t index) const {
    Lanes<U32> lanes{};
    loadRaw(index, lanes);
    for (auto& value : lanes) value = applyModifiers<U32>(value, vector.sources[index]);
    return lanes;
}

template <typename T> Lanes<T> VectorUnit::accumulator() const {
    constexpr bool narrow = std::is_same_v<T, F16>;
    auto operand = vector.sources[2];
    if (operation.instruction.encoding != Encoding::VOP3) operand = {};
    Lanes<T> lanes{};
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        auto value = wave.Vector(vector.destination, lane);
        if (operand.half) value >>= 16u;
        lanes[lane] = applyModifiers<T>(narrow ? value & 0xffffu : value, operand);
    }
    return lanes;
}

template <typename F> typename F::Word VectorUnit::finishFloat(typename F::Word bits) const {
    auto controls = wave.Controls<F>();
    if (flushesResults) controls.keepResults = false;
    if (roundsToNearest) controls.rounding = Rounding::NearestEven;
    if (vector.outputModifier != 0 && !controls.ieee && !controls.keepResults && !IsNan<F>(bits) && !IsInfinite<F>(bits)) {
        constexpr std::array<std::int32_t, 4> exponents{0, 1, 2, -1};
        bits = IsZero<F>(bits) || IsDenormal<F>(bits) ? 0 : Scale<F>(bits, exponents[vector.outputModifier], controls);
    }
    if (vector.clamp) {
        if (IsNan<F>(bits)) return (wave.mode & ModeBit::Dx10Clamp) != 0 ? 0 : bits;
        if (IsNegative<F>(bits)) return 0;
        return std::min(bits, One<F>);
    }
    return bits;
}

void VectorUnit::storeRaw(const Lanes<U32>& lanes) {
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        auto& target = wave.Vector(vector.destination, lane);
        target = vector.sdwa ? placePart(lanes[lane], target, vector.destinationSelect, vector.destinationUnused) : lanes[lane];
    }
}

template <typename T> void VectorUnit::store(Lanes<T> lanes) {
    if constexpr (requires { typename T::Format; }) {
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (active(lane)) lanes[lane] = finishFloat<typename T::Format>(lanes[lane]);
        }
    }
    if constexpr (sizeof(typename T::Word) == 8) {
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (!active(lane)) continue;
            wave.Vector(vector.destination, lane) = static_cast<std::uint32_t>(lanes[lane]);
            wave.Vector(vector.destination + 1u, lane) = static_cast<std::uint32_t>(lanes[lane] >> 32u);
        }
    } else if constexpr (std::is_same_v<T, U16> || std::is_same_v<T, F16>) {
        if (!vector.sdwa) {
            for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
                const auto old = wave.Vector(vector.destination, lane);
                const auto value = lanes[lane] & 0xffffu;
                lanes[lane] = vector.destinationHalf ? (old & 0xffffu) | (value << 16u) : (old & 0xffff0000u) | value;
            }
        } else {
            for (auto& value : lanes) value &= 0xffffu;
        }
        storeRaw(lanes);
    } else {
        if (vector.destinationHalf) {
            for (auto& value : lanes) value <<= 16u;
        }
        storeRaw(lanes);
    }
}

bool VectorUnit::Execute() {
    if (vector.function >= 0x400u) return executePacked();
    if (vector.function < 0x100u) return executeCompare();
    if (vector.function < 0x140u) return executeShort();
    if (vector.function >= 0x180u && vector.function < 0x200u) return executeUnary();
    return executeLong();
}

bool VectorUnit::finishCompare(std::uint64_t result, bool writesExec) {
    if (writesExec) wave.SetMask(ScalarCode::ExecLow, result);
    else wave.SetMask(vector.scalarDestination, result);
    return true;
}

template <typename T> bool VectorUnit::compareFormat(std::uint32_t predicate, bool writesExec) {
    using Format = typename T::Format;
    const auto controls = wave.Controls<Format>();
    const auto first = load<T>(0);
    const auto second = load<T>(1);
    std::uint64_t result = 0;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        const auto order = static_cast<std::uint32_t>(Compare<Format>(first[lane], second[lane], controls));
        result |= static_cast<std::uint64_t>((predicate >> order) & 1u) << lane;
    }
    return finishCompare(result, writesExec);
}

template <typename T> bool VectorUnit::compareClass(bool writesExec) {
    using Format = typename T::Format;
    const auto values = load<T>(0);
    const auto classes = load<U32>(1);
    std::uint64_t result = 0;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        const auto bits = values[lane];
        std::uint32_t index = 0;
        if (IsNan<Format>(bits)) index = IsSignalingNan<Format>(bits) ? 0u : 1u;
        else {
            const auto size = IsInfinite<Format>(bits) ? 0u : IsZero<Format>(bits) ? 3u : IsDenormal<Format>(bits) ? 2u : 1u;
            index = IsNegative<Format>(bits) ? 2u + size : 9u - size;
        }
        result |= static_cast<std::uint64_t>((classes[lane] >> index) & 1u) << lane;
    }
    return finishCompare(result, writesExec);
}

template <typename T, bool Signed> bool VectorUnit::compareIntegers(std::uint32_t predicate, bool writesExec) {
    const auto first = load<T>(0);
    const auto second = load<T>(1);
    std::uint64_t result = 0;
    constexpr std::uint32_t unused = std::is_same_v<T, U16> ? 16u : 0u;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        const auto a = static_cast<typename T::Word>(first[lane] << unused);
        const auto b = static_cast<typename T::Word>(second[lane] << unused);
        using Compared = std::conditional_t<Signed, std::make_signed_t<typename T::Word>, typename T::Word>;
        const auto order = static_cast<Compared>(a) < static_cast<Compared>(b) ? 0u : a == b ? 1u : 2u;
        result |= static_cast<std::uint64_t>((predicate >> order) & 1u) << lane;
    }
    return finishCompare(result, writesExec);
}

bool VectorUnit::executeCompare() {
    const auto function = vector.function;
    const bool writesExec = (function & 0x10u) != 0;
    const auto group = function & 0xe0u;
    const auto low = function & 0xfu;
    if (group == 0x00u) return compareFormat<F32>(low, writesExec);
    if (group == 0x20u) return compareFormat<F64>(low, writesExec);
    if (group == 0x80u) {
        if (low < 8u) return compareIntegers<U32, true>(low, writesExec);
        if (low == 8u) return compareClass<F32>(writesExec);
        if (low == 15u) return compareClass<F16>(writesExec);
        return compareIntegers<U16, true>(low - 8u, writesExec);
    }
    if (group == 0xa0u) {
        if (low < 8u) return compareIntegers<I64, true>(low, writesExec);
        if (low == 8u) return compareClass<F64>(writesExec);
        return low != 15u && compareIntegers<U16, false>(low - 8u, writesExec);
    }
    if (group == 0xc0u) return low < 8u ? compareIntegers<U32, false>(low, writesExec) : compareFormat<F16>(low - 8u, writesExec);
    if (group == 0xe0u) return low < 8u ? compareIntegers<U64, false>(low, writesExec) : compareFormat<F16>(low, writesExec);
    return false;
}

bool VectorUnit::conditionalMask() {
    const auto selected = wave.lanes == 64 ? ReadScalar64(context, vector.sources[2].code, 0) : ReadScalar32(context, vector.sources[2].code, 0);
    const auto first = load<F32>(0);
    const auto second = load<F32>(1);
    Lanes<U32> results{};
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) results[lane] = ((selected >> lane) & 1u) != 0 ? second[lane] : first[lane];
    store<U32>(results);
    return true;
}

bool VectorUnit::addWithCarry(bool subtract, bool reversed, bool carryIn) {
    const auto carries = !carryIn ? 0ull : wave.lanes == 64 ? ReadScalar64(context, vector.sources[2].code, 0) : ReadScalar32(context, vector.sources[2].code, 0);
    const auto first = load<U32>(reversed ? 1u : 0u);
    const auto second = load<U32>(reversed ? 0u : 1u);
    Lanes<U32> results{};
    std::uint64_t carryOut = 0;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        const auto carry = (carries >> lane) & 1u;
        const auto operand = static_cast<std::uint64_t>(second[lane]) + carry;
        const bool out = subtract ? operand > first[lane] : ((first[lane] + operand) >> 32u) != 0;
        results[lane] = static_cast<std::uint32_t>(subtract ? first[lane] - operand : first[lane] + operand);
        if (out && vector.clamp) results[lane] = subtract ? 0u : 0xffffffffu;
        carryOut |= static_cast<std::uint64_t>(out ? 1u : 0u) << lane;
    }
    store<U32>(results);
    wave.SetMask(vector.scalarDestination, carryOut);
    return true;
}

bool VectorUnit::executeShort() {
    const auto single = wave.SingleControls();
    const auto half = wave.HalfControls();
    const auto literal = operation.instruction.extra;
    const bool clamp = vector.clamp;
    constexpr auto sign = SignBit<Single>;
    constexpr auto halfSign = SignBit<Half>;
    switch (vector.function - 0x100u) {
    case 1: return conditionalMask();
    case 3: return apply<F32, F32, F32>([&](auto a, auto b) { return Add<Single>(a, b, single); });
    case 4: return apply<F32, F32, F32>([&](auto a, auto b) { return Add<Single>(a, b ^ sign, single); });
    case 5: return apply<F32, F32, F32>([&](auto a, auto b) { return Add<Single>(a ^ sign, b, single); });
    case 6:
    case 31: {
        const bool legacy = vector.function == 0x106u;
        const auto first = load<F32>(0);
        const auto second = load<F32>(1);
        const auto third = accumulator<F32>();
        Lanes<F32> results{};
        flushesResults = true;
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (active(lane)) results[lane] = MultiplyThenAdd<Single>(first[lane], second[lane], third[lane], legacy, single);
        }
        store<F32>(results);
        return true;
    }
    case 7: return apply<F32, F32, F32>([&](auto a, auto b) { return MultiplyLegacy<Single>(a, b, single); });
    case 8: return apply<F32, F32, F32>([&](auto a, auto b) { return Multiply<Single>(a, b, single); });
    case 9: return apply<U32, U32, U32>([&](auto a, auto b) {
        const auto product = static_cast<std::int64_t>(signed24(a)) * signed24(b);
        return clamp ? clampSigned(product, 0x7fffffff) : static_cast<std::uint32_t>(product);
    });
    case 10: return apply<U32, U32, U32>([](auto a, auto b) { return static_cast<std::uint32_t>((static_cast<std::int64_t>(signed24(a)) * signed24(b)) >> 32); });
    case 11: return apply<U32, U32, U32>([&](auto a, auto b) {
        const auto product = static_cast<std::int64_t>(static_cast<std::uint64_t>(unsigned24(a)) * unsigned24(b));
        return clamp ? clampUnsigned(product, 0xffffffffu) : static_cast<std::uint32_t>(product);
    });
    case 12: return apply<U32, U32, U32>([](auto a, auto b) { return static_cast<std::uint32_t>((static_cast<std::uint64_t>(unsigned24(a)) * unsigned24(b)) >> 32u); });
    case 15: return apply<F32, F32, F32>([&](auto a, auto b) { return Minimum<Single>(a, b, single); });
    case 16: return apply<F32, F32, F32>([&](auto a, auto b) { return Maximum<Single>(a, b, single); });
    case 17: return apply<U32, U32, U32>([](auto a, auto b) { return asSigned(a) < asSigned(b) ? a : b; });
    case 18: return apply<U32, U32, U32>([](auto a, auto b) { return asSigned(a) > asSigned(b) ? a : b; });
    case 19: return apply<U32, U32, U32>([](auto a, auto b) { return std::min(a, b); });
    case 20: return apply<U32, U32, U32>([](auto a, auto b) { return std::max(a, b); });
    case 22: return apply<U32, U32, U32>([](auto a, auto b) { return b >> (a & 31u); });
    case 24: return apply<U32, U32, U32>([](auto a, auto b) { return static_cast<std::uint32_t>(asSigned(b) >> (a & 31u)); });
    case 26: return apply<U32, U32, U32>([](auto a, auto b) { return b << (a & 31u); });
    case 27: return apply<U32, U32, U32>([](auto a, auto b) { return a & b; });
    case 28: return apply<U32, U32, U32>([](auto a, auto b) { return a | b; });
    case 29: return apply<U32, U32, U32>([](auto a, auto b) { return a ^ b; });
    case 30: return apply<U32, U32, U32>([](auto a, auto b) { return ~(a ^ b); });
    case 32: flushesResults = true; return apply<F32, F32, F32>([&](auto a, auto b) { return MultiplyThenAdd<Single>(a, literal, b, false, single); });
    case 33: flushesResults = true; return apply<F32, F32, F32>([&](auto a, auto b) { return MultiplyThenAdd<Single>(a, b, literal, false, single); });
    case 37: return apply<U32, U32, U32>([&](auto a, auto b) { return clamp && a + b < a ? 0xffffffffu : a + b; });
    case 38: return apply<U32, U32, U32>([&](auto a, auto b) { return clamp && b > a ? 0u : a - b; });
    case 39: return apply<U32, U32, U32>([&](auto a, auto b) { return clamp && a > b ? 0u : b - a; });
    case 40: return addWithCarry(false, false, true);
    case 41: return addWithCarry(true, false, true);
    case 42: return addWithCarry(true, true, true);
    case 43: {
        const auto first = load<F32>(0);
        const auto second = load<F32>(1);
        const auto third = accumulator<F32>();
        Lanes<F32> results{};
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (active(lane)) results[lane] = FusedMultiplyAdd<Single>(first[lane], second[lane], third[lane], single, Tininess::AfterSubnormalRounding);
        }
        store<F32>(results);
        return true;
    }
    case 44: return apply<F32, F32, F32>([&](auto a, auto b) { return FusedMultiplyAdd<Single>(a, literal, b, single, Tininess::AfterSubnormalRounding); });
    case 45: return apply<F32, F32, F32>([&](auto a, auto b) { return FusedMultiplyAdd<Single>(a, b, literal, single, Tininess::AfterSubnormalRounding); });
    case 47: return apply<U32, F32, F32>([&](auto a, auto b) {
        auto toward = half;
        toward.rounding = Rounding::TowardZero;
        toward.saturateOverflow = false;
        return Convert<Half, Single>(a, single, toward) | (Convert<Half, Single>(b, single, toward) << 16u);
    });
    case 50: return apply<F16, F16, F16>([&](auto a, auto b) { return Add<Half>(a, b, half); });
    case 51: return apply<F16, F16, F16>([&](auto a, auto b) { return Add<Half>(a, b ^ halfSign, half); });
    case 52: return apply<F16, F16, F16>([&](auto a, auto b) { return Add<Half>(a ^ halfSign, b, half); });
    case 53: return apply<F16, F16, F16>([&](auto a, auto b) { return Multiply<Half>(a, b, half); });
    case 54: {
        const auto first = load<F16>(0);
        const auto second = load<F16>(1);
        const auto third = accumulator<F16>();
        Lanes<F16> results{};
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (active(lane)) results[lane] = FusedMultiplyAdd<Half>(first[lane], second[lane], third[lane], half, Tininess::BeforeSubnormalRounding);
        }
        store<F16>(results);
        return true;
    }
    case 55: return apply<F16, F16, F16>([&](auto a, auto b) { return FusedMultiplyAdd<Half>(a, literal & 0xffffu, b, half, Tininess::BeforeSubnormalRounding); });
    case 56: return apply<F16, F16, F16>([&](auto a, auto b) { return FusedMultiplyAdd<Half>(a, b, literal & 0xffffu, half, Tininess::BeforeSubnormalRounding); });
    case 57: return apply<F16, F16, F16>([&](auto a, auto b) { return Maximum<Half>(a, b, half); });
    case 58: return apply<F16, F16, F16>([&](auto a, auto b) { return Minimum<Half>(a, b, half); });
    case 59: return apply<F16, F16, F16>([&](auto a, auto b) { return Scale<Half>(a, signed16(b), half); });
    case 60: return executePacked();
    default: return false;
    }
}

bool VectorUnit::readFirstLane() {
    const auto exec = wave.Exec();
    const auto lane = exec == 0 ? 0u : static_cast<std::uint32_t>(std::countr_zero(exec));
    const auto& operand = vector.sources[0];
    wave.SetScalar(vector.destination, operand.code >= ScalarCode::FirstVector ? wave.Vector(operand.code - ScalarCode::FirstVector, lane) : scalarLane(operand));
    return true;
}

bool VectorUnit::readLane() {
    const auto& operand = vector.sources[0];
    const auto lane = scalarLane(vector.sources[1]) & (wave.lanes - 1u);
    wave.SetScalar(vector.destination, operand.code >= ScalarCode::FirstVector ? wave.Vector(operand.code - ScalarCode::FirstVector, lane) : scalarLane(operand));
    return true;
}

bool VectorUnit::writeLane() {
    wave.Vector(vector.destination, scalarLane(vector.sources[1]) & (wave.lanes - 1u)) = scalarLane(vector.sources[0]);
    return true;
}

bool VectorUnit::swap() {
    if (vector.sources[0].code < ScalarCode::FirstVector) return false;
    const auto reg = vector.sources[0].code - ScalarCode::FirstVector;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (active(lane)) std::swap(wave.Vector(vector.destination, lane), wave.Vector(reg, lane));
    }
    return true;
}

bool VectorUnit::executeRelative() {
    const auto m0 = wave.scalars[ScalarCode::M0];
    const auto function = vector.function - 0x180u;
    const bool paired = function == 72u || function == 104u;
    const auto sourceIndex = function == 66u ? 0u : paired ? m0 & 0x3ffu : m0;
    const auto targetIndex = function == 67u ? 0u : paired ? (m0 >> 16u) & 0x3ffu : m0;
    const auto& operand = vector.sources[0];
    const bool fromVector = operand.code >= ScalarCode::FirstVector;
    const auto from = static_cast<std::uint64_t>(fromVector ? operand.code - ScalarCode::FirstVector : 0u) + sourceIndex;
    const auto to = static_cast<std::uint64_t>(vector.destination) + targetIndex;
    const bool readable = from < VectorRegisters;
    const bool writable = to < VectorRegisters;
    if (function == 104u && (!readable || !writable)) return true;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        const auto value = fromVector ? wave.Vector(readable ? static_cast<std::uint32_t>(from) : 0u, lane) : scalarLane(operand);
        if (function == 104u) wave.Vector(static_cast<std::uint32_t>(from), lane) = wave.Vector(static_cast<std::uint32_t>(to), lane);
        if (writable) wave.Vector(static_cast<std::uint32_t>(to), lane) = value;
    }
    return true;
}

bool VectorUnit::executeUnary() {
    const auto single = wave.SingleControls();
    const auto half = wave.HalfControls();
    const auto wide = wave.DoubleControls();
    constexpr std::int64_t int32Min = -0x80000000ll;
    constexpr std::int64_t int32Max = 0x7fffffffll;
    constexpr std::int64_t uint32Max = 0xffffffffll;
    const auto fromSigned = []<typename F>(F, std::int32_t value, const FloatControls& controls) {
        return FromInteger<F>(value < 0, static_cast<std::uint64_t>(value < 0 ? -static_cast<std::int64_t>(value) : value), controls);
    };
    const auto byte = [&](std::uint32_t index) { return apply<F32, U32>([&](auto a) { return FromInteger<Single>(false, (a >> (index * 8u)) & 0xffu, single); }); };
    const auto approximate32 = [&](Approximation kind) {
        flushesResults = true;
        roundsToNearest = true;
        context.report.approximateResults += static_cast<std::uint64_t>(std::popcount(mask));
        return apply<F32, F32>([&](auto a) { return Approximate<Single>(kind, a, single); });
    };
    const auto approximate16 = [&](Approximation kind) {
        roundsToNearest = true;
        context.report.approximateResults += static_cast<std::uint64_t>(std::popcount(mask));
        return apply<F16, F16>([&](auto a) { return Approximate<Half>(kind, a, half); });
    };
    const auto approximate64 = [&](Approximation kind) {
        roundsToNearest = true;
        context.report.approximateResults += static_cast<std::uint64_t>(std::popcount(mask));
        return apply<F64, F64>([&](auto a) { return Approximate<Double>(kind, a, wide); });
    };
    switch (vector.function - 0x180u) {
    case 0: return true;
    case 1: return apply<U32, F32>([](auto a) { return a; });
    case 2: return readFirstLane();
    case 3: return apply<U32, F64>([&](auto a) { return static_cast<std::uint32_t>(ToInteger<Double>(a, Rounding::TowardZero, int32Min, int32Max, wide)); });
    case 4: return apply<F64, U32>([&](auto a) { return fromSigned(Double{}, asSigned(a), wide); });
    case 5: return apply<F32, U32>([&](auto a) { return fromSigned(Single{}, asSigned(a), single); });
    case 6: return apply<F32, U32>([&](auto a) { return FromInteger<Single>(false, a, single); });
    case 7: return apply<U32, F32>([&](auto a) { return static_cast<std::uint32_t>(ToInteger<Single>(a, Rounding::TowardZero, 0, uint32Max, single)); });
    case 8: return apply<U32, F32>([&](auto a) { return static_cast<std::uint32_t>(ToInteger<Single>(a, Rounding::TowardZero, int32Min, int32Max, single)); });
    case 10: return apply<F16, F32>([&](auto a) { return Convert<Half, Single>(a, single, half); });
    case 11: return apply<F32, F16>([&](auto a) {
        auto kept = single;
        kept.keepResults = true;
        return Convert<Single, Half>(a, half, kept);
    });
    case 12: return apply<U32, F32>([&](auto a) {
        const auto value = FlushInput<Single>(a, single);
        if (IsNan<Single>(value) || IsInfinite<Single>(value)) return static_cast<std::uint32_t>(IsNegative<Single>(value) ? int32Min : int32Max);
        const auto sum = Sum(Expand<Single>(value), Real<std::uint64_t>{false, -1, 1}, Rounding::NearestEven);
        if (sum.significand == 0) return 0u;
        if (sum.exponent + TopBit(sum.significand) > 40) return static_cast<std::uint32_t>(sum.negative ? int32Min : int32Max);
        const auto magnitude = static_cast<std::int64_t>(RoundShift(sum.significand, -sum.exponent, Rounding::TowardNegative, sum.negative));
        return static_cast<std::uint32_t>(std::clamp(sum.negative ? -magnitude : magnitude, int32Min, int32Max));
    });
    case 13: return apply<U32, F32>([&](auto a) { return IsNan<Single>(a) ? static_cast<std::uint32_t>(IsNegative<Single>(a) ? int32Min : int32Max) : static_cast<std::uint32_t>(ToInteger<Single>(a, Rounding::TowardNegative, int32Min, int32Max, single)); });
    case 14: return apply<F32, U32>([](auto a) { return offsetFromNibble(a); });
    case 15: return apply<F32, F64>([&](auto a) { return Convert<Single, Double>(a, wide, single); });
    case 16: return apply<F64, F32>([&](auto a) { return Convert<Double, Single>(a, single, wide); });
    case 17: return byte(0);
    case 18: return byte(1);
    case 19: return byte(2);
    case 20: return byte(3);
    case 21: return apply<U32, F64>([&](auto a) { return static_cast<std::uint32_t>(ToInteger<Double>(a, Rounding::TowardZero, 0, uint32Max, wide)); });
    case 22: return apply<F64, U32>([&](auto a) { return FromInteger<Double>(false, a, wide); });
    case 23: return apply<F64, F64>([&](auto a) { return RoundToIntegral<Double>(a, Rounding::TowardZero, wide); });
    case 24: return apply<F64, F64>([&](auto a) { return RoundToIntegral<Double>(a, Rounding::TowardPositive, wide); });
    case 25: return apply<F64, F64>([&](auto a) { return RoundToIntegral<Double>(a, Rounding::NearestEven, wide); });
    case 26: return apply<F64, F64>([&](auto a) { return RoundToIntegral<Double>(a, Rounding::TowardNegative, wide); });
    case 27: return true;
    case 32: return apply<F32, F32>([&](auto a) { return Fraction<Single>(a, single); });
    case 33: return apply<F32, F32>([&](auto a) { return RoundToIntegral<Single>(a, Rounding::TowardZero, single); });
    case 34: return apply<F32, F32>([&](auto a) { return RoundToIntegral<Single>(a, Rounding::TowardPositive, single); });
    case 35: return apply<F32, F32>([&](auto a) { return RoundToIntegral<Single>(a, Rounding::NearestEven, single); });
    case 36: return apply<F32, F32>([&](auto a) { return RoundToIntegral<Single>(a, Rounding::TowardNegative, single); });
    case 37: return approximate32(Approximation::Exponential);
    case 39: return approximate32(Approximation::Logarithm);
    case 42:
    case 43: return approximate32(Approximation::Reciprocal);
    case 46: return approximate32(Approximation::ReciprocalSquareRoot);
    case 47: return approximate64(Approximation::Reciprocal);
    case 49: return approximate64(Approximation::ReciprocalSquareRoot);
    case 51: return approximate32(Approximation::SquareRoot);
    case 52: return approximate64(Approximation::SquareRoot);
    case 53: return approximate32(Approximation::Sine);
    case 54: return approximate32(Approximation::Cosine);
    case 55: return apply<U32, U32>([](auto a) { return ~a; });
    case 56: return apply<U32, U32>([](auto a) { return reverseBits(a); });
    case 57: return apply<U32, U32>([](auto a) { return a == 0 ? 0xffffffffu : static_cast<std::uint32_t>(std::countl_zero(a)); });
    case 58: return apply<U32, U32>([](auto a) { return a == 0 ? 0xffffffffu : static_cast<std::uint32_t>(std::countr_zero(a)); });
    case 59: return apply<U32, U32>([](auto a) { return firstDifferentBit(a); });
    case 60: return apply<U32, F64>([&](auto a) { return static_cast<std::uint32_t>(ExponentOf<Double>(a, wide)); });
    case 61: return apply<F64, F64>([&](auto a) { return SignificandOf<Double>(a, wide); });
    case 62: return apply<F64, F64>([&](auto a) { return Fraction<Double>(a, wide); });
    case 63: return apply<U32, F32>([&](auto a) { return static_cast<std::uint32_t>(ExponentOf<Single>(a, single)); });
    case 64: return apply<F32, F32>([&](auto a) { return SignificandOf<Single>(a, single); });
    case 65: return true;
    case 66:
    case 67:
    case 68:
    case 72:
    case 104: return executeRelative();
    case 80: return apply<F16, U16>([&](auto a) { return FromInteger<Half>(false, a, half); });
    case 81: return apply<F16, U16>([&](auto a) { return fromSigned(Half{}, signed16(a), half); });
    case 82: return apply<U16, F16>([&](auto a) { return static_cast<std::uint32_t>(ToInteger<Half>(a, Rounding::TowardZero, 0, 0xffff, half)); });
    case 83: return apply<U16, F16>([&](auto a) { return static_cast<std::uint32_t>(ToInteger<Half>(a, Rounding::TowardZero, -0x8000, 0x7fff, half)); });
    case 84: return approximate16(Approximation::Reciprocal);
    case 85: return approximate16(Approximation::SquareRoot);
    case 86: return approximate16(Approximation::ReciprocalSquareRoot);
    case 87: return approximate16(Approximation::Logarithm);
    case 88: return approximate16(Approximation::Exponential);
    case 89: return apply<F16, F16>([&](auto a) { return SignificandOf<Half>(a, half); });
    case 90: return apply<U16, F16>([&](auto a) { return static_cast<std::uint32_t>(ExponentOf<Half>(a, half)); });
    case 91: return apply<F16, F16>([&](auto a) { return RoundToIntegral<Half>(a, Rounding::TowardNegative, half); });
    case 92: return apply<F16, F16>([&](auto a) { return RoundToIntegral<Half>(a, Rounding::TowardPositive, half); });
    case 93: return apply<F16, F16>([&](auto a) { return RoundToIntegral<Half>(a, Rounding::TowardZero, half); });
    case 94: return apply<F16, F16>([&](auto a) { return RoundToIntegral<Half>(a, Rounding::NearestEven, half); });
    case 95: return apply<F16, F16>([&](auto a) { return Fraction<Half>(a, half); });
    case 96: return approximate16(Approximation::Sine);
    case 97: return approximate16(Approximation::Cosine);
    case 98: return apply<U32, U32>([](auto a) { return clampUnsigned(signed16(a), 255u) | (clampUnsigned(signed16(a >> 16u), 255u) << 8u); });
    case 99: return apply<U16, F16>([&](auto a) { return signedNorm<Half>(a, half); });
    case 100: return apply<U16, F16>([&](auto a) { return unsignedNorm<Half>(a, half); });
    case 101: return swap();
    default: return false;
    }
}

bool VectorUnit::multiplyAddWide(bool isSigned) {
    const auto first = load<U32>(0);
    const auto second = load<U32>(1);
    const auto third = isSigned ? load<I64>(2) : load<U64>(2);
    Lanes<U64> results{};
    std::uint64_t carries = 0;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        const auto product = isSigned ? static_cast<std::uint64_t>(static_cast<std::int64_t>(asSigned(first[lane])) * asSigned(second[lane])) : static_cast<std::uint64_t>(first[lane]) * second[lane];
        const auto sum = product + third[lane];
        const bool overflow = isSigned ? ((~(product ^ third[lane]) & (product ^ sum)) >> 63u) != 0 : sum < product;
        const bool negative = ((overflow ? product : sum) >> 63u) != 0;
        results[lane] = sum;
        if (overflow && vector.clamp) results[lane] = !isSigned ? ~0ull : negative ? 1ull << 63u : ~(1ull << 63u);
        carries |= static_cast<std::uint64_t>((isSigned ? negative : overflow) ? 1u : 0u) << lane;
    }
    store<U64>(results);
    wave.SetMask(vector.scalarDestination, carries);
    return true;
}

bool VectorUnit::permuteAcrossLanes(bool acrossRows) {
    if (vector.sources[0].code < ScalarCode::FirstVector) return false;
    const auto reg = vector.sources[0].code - ScalarCode::FirstVector;
    const auto low = scalarLane(vector.sources[1]);
    const auto high = scalarLane(vector.sources[2]);
    const bool fetchInactive = vector.sources[0].half;
    const bool boundZero = vector.sources[1].half;
    const auto exec = wave.Exec();
    Lanes<U32> results{};
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        const auto place = lane % RowLanes;
        const auto select = ((place < 8u ? low : high) >> ((place & 7u) * 4u)) & 0xfu;
        const auto row = (lane & ~(RowLanes - 1u)) ^ (acrossRows ? RowLanes : 0u);
        const auto source = row + select;
        if (fetchInactive || ((exec >> source) & 1u) != 0) results[lane] = wave.Vector(reg, source);
        else if (!boundZero) results[lane] = wave.Vector(vector.destination, lane);
    }
    store<U32>(results);
    return true;
}

bool VectorUnit::countMaskedBits(bool high) {
    const auto bits = load<U32>(0);
    const auto base = load<U32>(1);
    Lanes<U32> results{};
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        const auto below = (1ull << lane) - 1ull;
        const auto part = static_cast<std::uint32_t>(high ? below >> 32u : below);
        results[lane] = base[lane] + static_cast<std::uint32_t>(std::popcount(bits[lane] & part));
    }
    store<U32>(results);
    return true;
}

bool VectorUnit::executeByteSums() {
    const auto byteAt = [](std::uint32_t value, std::uint32_t index) { return static_cast<std::int32_t>((value >> (index * 8u)) & 0xffu); };
    const auto differences = [byteAt](std::uint32_t a, std::uint32_t b, bool masked) {
        std::uint32_t sum = 0;
        for (std::uint32_t index = 0; index < 4u; ++index) {
            const auto reference = byteAt(b, index);
            if (!masked || reference != 0) sum += static_cast<std::uint32_t>(std::abs(byteAt(a, index) - reference));
        }
        return sum;
    };
    const bool clamp = vector.clamp;
    const auto accumulate = [clamp](std::uint64_t sum) { return clamp ? static_cast<std::uint32_t>(std::min<std::uint64_t>(sum, 0xffffffffu)) : static_cast<std::uint32_t>(sum); };
    switch (vector.function) {
    case 346: return apply<U32, U32, U32, U32>([&](auto a, auto b, auto c) { return accumulate(static_cast<std::uint64_t>(differences(a, b, false)) + c); });
    case 347: return apply<U32, U32, U32, U32>([&](auto a, auto b, auto c) { return accumulate((static_cast<std::uint64_t>(differences(a, b, false)) << 16u) + c); });
    case 348: return apply<U32, U32, U32, U32>([&](auto a, auto b, auto c) {
        const auto low = std::abs(static_cast<std::int32_t>(a & 0xffffu) - static_cast<std::int32_t>(b & 0xffffu));
        const auto high = std::abs(static_cast<std::int32_t>(a >> 16u) - static_cast<std::int32_t>(b >> 16u));
        return accumulate(static_cast<std::uint64_t>(low) + static_cast<std::uint64_t>(high) + c);
    });
    case 349: return apply<U32, U32, U32, U32>([&](auto a, auto b, auto c) { return accumulate(static_cast<std::uint64_t>(a > b ? a - b : b - a) + c); });
    case 369: return apply<U32, U32, U32, U32>([&](auto a, auto b, auto c) { return accumulate(static_cast<std::uint64_t>(differences(a, b, true)) + c); });
    case 370:
    case 371: {
        const bool masked = vector.function == 371u;
        return apply<U64, U64, U32, U64>([&](auto a, auto b, auto c) {
            std::uint64_t result = 0;
            for (std::uint32_t index = 0; index < 4u; ++index) {
                const auto sum = differences(static_cast<std::uint32_t>(a >> (index * 8u)), b, masked) + static_cast<std::uint32_t>((c >> (index * 16u)) & 0xffffu);
                result |= static_cast<std::uint64_t>(clamp ? std::min(sum, 0xffffu) : sum & 0xffffu) << (index * 16u);
            }
            return result;
        });
    }
    case 373: {
        if (vector.sources[2].code < ScalarCode::FirstVector) return false;
        const auto first = load<U64>(0);
        const auto second = load<U32>(1);
        const auto reg = vector.sources[2].code - ScalarCode::FirstVector;
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (!active(lane)) continue;
            std::array<std::uint32_t, 4> results{};
            for (std::uint32_t index = 0; index < 4u; ++index) results[index] = accumulate(static_cast<std::uint64_t>(differences(static_cast<std::uint32_t>(first[lane] >> (index * 8u)), second[lane], true)) + wave.Vector(reg + index, lane));
            for (std::uint32_t index = 0; index < 4u; ++index) wave.Vector(vector.destination + index, lane) = results[index];
        }
        return true;
    }
    default: return false;
    }
}

bool VectorUnit::alignWords(bool bytes) {
    const auto high = loadWhole(0);
    const auto low = loadWhole(1);
    const auto shifts = loadWhole(2);
    const auto selected = ((vector.sources[0].half ? 1u : 0u) | (vector.sources[1].half ? 2u : 0u)) * 8u;
    Lanes<U32> results{};
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        const auto amount = shifts[lane] >> selected;
        results[lane] = static_cast<std::uint32_t>(((static_cast<std::uint64_t>(high[lane]) << 32u) | low[lane]) >> (bytes ? (amount & 3u) * 8u : amount & 31u));
    }
    store<U32>(results);
    return true;
}

template <typename T> bool VectorUnit::divideScale() {
    using F = typename T::Format;
    const auto controls = wave.Controls<F>();
    const auto values = load<T>(0);
    const auto denominators = load<T>(1);
    const auto numerators = load<T>(2);
    Lanes<T> results{};
    std::uint64_t rescaled = 0;
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        const auto scaled = DivideScale<F>(values[lane], denominators[lane], numerators[lane], controls);
        results[lane] = scaled.value;
        rescaled |= static_cast<std::uint64_t>(scaled.rescale ? 1u : 0u) << lane;
    }
    store<T>(results);
    wave.SetMask(vector.scalarDestination, rescaled);
    return true;
}

template <typename T> bool VectorUnit::divideFuse() {
    using F = typename T::Format;
    const auto controls = wave.Controls<F>();
    const auto rescaled = wave.Mask(ScalarCode::VccLow);
    const auto first = load<T>(0);
    const auto second = load<T>(1);
    const auto third = load<T>(2);
    Lanes<T> results{};
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (active(lane)) results[lane] = DivideFuse<F>(first[lane], second[lane], third[lane], ((rescaled >> lane) & 1u) != 0, controls);
    }
    store<T>(results);
    return true;
}

bool VectorUnit::executeDivide() {
    const auto single = wave.SingleControls();
    const auto half = wave.HalfControls();
    const auto wide = wave.DoubleControls();
    switch (vector.function) {
    case 351: return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return DivideFixup<Single>(a, b, c, single); });
    case 352: return apply<F64, F64, F64, F64>([&](auto a, auto b, auto c) { return DivideFixup<Double>(a, b, c, wide); });
    case 365: return divideScale<F32>();
    case 366: return divideScale<F64>();
    case 367: return divideFuse<F32>();
    case 368: return divideFuse<F64>();
    case 372: return apply<F64, F64, U32>([&](auto a, auto b) { return TwoOverPiSegment(a, b, wide); });
    case 863: return apply<F16, F16, F16, F16>([&](auto a, auto b, auto c) { return DivideFixup<Half>(a, b, c, half); });
    default: return false;
    }
}

bool VectorUnit::executeLong() {
    const auto single = wave.SingleControls();
    const auto half = wave.HalfControls();
    const auto wide = wave.DoubleControls();
    const bool clamp = vector.clamp;
    const auto unsigned16 = [clamp](std::int64_t value) { return clamp ? clampUnsigned(value, 0xffffu) : static_cast<std::uint32_t>(value) & 0xffffu; };
    const auto signedResult16 = [clamp](std::int64_t value) { return (clamp ? clampSigned(value, 0x7fff) : static_cast<std::uint32_t>(value)) & 0xffffu; };
    const auto unsigned32 = [clamp](std::int64_t value) { return clamp ? clampUnsigned(value, 0xffffffffu) : static_cast<std::uint32_t>(value); };
    const auto signedResult32 = [clamp](std::int64_t value) { return clamp ? clampSigned(value, 0x7fffffff) : static_cast<std::uint32_t>(value); };
    switch (vector.function) {
    case 320: flushesResults = true; return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return MultiplyThenAdd<Single>(a, b, c, true, single); });
    case 321: flushesResults = true; return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return MultiplyThenAdd<Single>(a, b, c, false, single); });
    case 322: return apply<U32, U32, U32, U32>([&](auto a, auto b, auto c) { return signedResult32(static_cast<std::int64_t>(signed24(a)) * signed24(b) + asSigned(c)); });
    case 323: return apply<U32, U32, U32, U32>([&](auto a, auto b, auto c) { return unsigned32(static_cast<std::int64_t>(static_cast<std::uint64_t>(unsigned24(a)) * unsigned24(b) + c)); });
    case 324: flushesResults = true; return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return FromInteger<Single>(false, cubeFace(a, b, c, single).id, single); });
    case 325: flushesResults = true; return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return cubeFace(a, b, c, single).s; });
    case 326: flushesResults = true; return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return cubeFace(a, b, c, single).t; });
    case 327: flushesResults = true; return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return cubeFace(a, b, c, single).major; });
    case 328: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return bitFieldUnsigned(a, b, c); });
    case 329: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return bitFieldSigned(a, b, c); });
    case 330: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return (a & b) | (~a & c); });
    case 331: return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return FusedMultiplyAdd<Single>(a, b, c, single, Tininess::AfterSubnormalRounding); });
    case 332: return apply<F64, F64, F64, F64>([&](auto a, auto b, auto c) { return FusedMultiplyAdd<Double>(a, b, c, wide, Tininess::BeforeSubnormalRounding); });
    case 333: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) {
        std::uint32_t result = 0;
        for (std::uint32_t shift = 0; shift < 32u; shift += 8u) result |= ((((a >> shift) & 0xffu) + ((b >> shift) & 0xffu) + ((c >> shift) & 1u)) >> 1u) << shift;
        return result;
    });
    case 334:
    case 335: return alignWords(vector.function == 335u);
    case 336: return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return multiplyLit(a, b, c, single); });
    case 337: return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return minimum3<Single>(a, b, c, single); });
    case 338: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return static_cast<std::uint32_t>(std::min({asSigned(a), asSigned(b), asSigned(c)})); });
    case 339: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return std::min({a, b, c}); });
    case 340: return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return maximum3<Single>(a, b, c, single); });
    case 341: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return static_cast<std::uint32_t>(std::max({asSigned(a), asSigned(b), asSigned(c)})); });
    case 342: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return std::max({a, b, c}); });
    case 343: return apply<F32, F32, F32, F32>([&](auto a, auto b, auto c) { return median<Single>(a, b, c, single); });
    case 344: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return static_cast<std::uint32_t>(median(asSigned(a), asSigned(b), asSigned(c))); });
    case 345: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return median(a, b, c); });
    case 350: return apply<U32, F32, U32, U32>([&](auto a, auto b, auto c) { return packUnsignedByte(a, b, c, single); });
    case 356: return apply<F64, F64, F64>([&](auto a, auto b) { return Add<Double>(a, b, wide); });
    case 357: return apply<F64, F64, F64>([&](auto a, auto b) { return Multiply<Double>(a, b, wide); });
    case 358: return apply<F64, F64, F64>([&](auto a, auto b) { return Minimum<Double>(a, b, wide); });
    case 359: return apply<F64, F64, F64>([&](auto a, auto b) { return Maximum<Double>(a, b, wide); });
    case 360: return apply<F64, F64, U32>([&](auto a, auto b) { return Scale<Double>(a, asSigned(b), wide); });
    case 361:
    case 363: return apply<U32, U32, U32>([](auto a, auto b) { return a * b; });
    case 362: return apply<U32, U32, U32>([](auto a, auto b) { return static_cast<std::uint32_t>((static_cast<std::uint64_t>(a) * b) >> 32u); });
    case 364: return apply<U32, U32, U32>([](auto a, auto b) { return static_cast<std::uint32_t>((static_cast<std::int64_t>(asSigned(a)) * asSigned(b)) >> 32); });
    case 351:
    case 352:
    case 365:
    case 366:
    case 367:
    case 368:
    case 372:
    case 863: return executeDivide();
    case 346:
    case 347:
    case 348:
    case 349:
    case 369:
    case 370:
    case 371:
    case 373: return executeByteSums();
    case 374: return multiplyAddWide(false);
    case 375: return multiplyAddWide(true);
    case 376: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return a ^ b ^ c; });
    case 767: return apply<U64, U32, U64>([](auto a, auto b) { return b << (a & 63u); });
    case 768: return apply<U64, U32, U64>([](auto a, auto b) { return b >> (a & 63u); });
    case 769: return apply<U64, U32, I64>([](auto a, auto b) { return static_cast<std::uint64_t>(static_cast<std::int64_t>(b) >> (a & 63u)); });
    case 771: return apply<U16, U16, U16>([&](auto a, auto b) { return unsigned16(static_cast<std::int64_t>(a) + b); });
    case 772: return apply<U16, U16, U16>([&](auto a, auto b) { return unsigned16(static_cast<std::int64_t>(a) - b); });
    case 773: return apply<U16, U16, U16>([](auto a, auto b) { return a * b; });
    case 775: return apply<U16, U16, U16>([](auto a, auto b) { return b >> (a & 15u); });
    case 776: return apply<U16, U16, U16>([](auto a, auto b) { return static_cast<std::uint32_t>(signed16(b) >> (a & 15u)); });
    case 777: return apply<U16, U16, U16>([](auto a, auto b) { return std::max(a, b); });
    case 778: return apply<U16, U16, U16>([](auto a, auto b) { return signed16(a) > signed16(b) ? a : b; });
    case 779: return apply<U16, U16, U16>([](auto a, auto b) { return std::min(a, b); });
    case 780: return apply<U16, U16, U16>([](auto a, auto b) { return signed16(a) < signed16(b) ? a : b; });
    case 781: return apply<U16, U16, U16>([&](auto a, auto b) { return signedResult16(signed16(a) + signed16(b)); });
    case 782: return apply<U16, U16, U16>([&](auto a, auto b) { return signedResult16(signed16(a) - signed16(b)); });
    case 783: return addWithCarry(false, false, false);
    case 784: return addWithCarry(true, false, false);
    case 785: return apply<U32, F16, F16>([&](auto a, auto b) {
        const auto pass = [&](std::uint32_t value) {
            value = FlushInput<Half>(value, half);
            return finishFloat<Half>(IsNan<Half>(value) ? NanResult<Half>(value, half) : value);
        };
        return pass(a) | (pass(b) << 16u);
    });
    case 786: return apply<U32, F16, F16>([&](auto a, auto b) { return signedNorm<Half>(a, half) | (signedNorm<Half>(b, half) << 16u); });
    case 787: return apply<U32, F16, F16>([&](auto a, auto b) { return unsignedNorm<Half>(a, half) | (unsignedNorm<Half>(b, half) << 16u); });
    case 788: return apply<U16, U16, U16>([](auto a, auto b) { return b << (a & 15u); });
    case 793: return addWithCarry(true, true, false);
    case 832: return apply<U16, U16, U16, U16>([&](auto a, auto b, auto c) { return unsigned16(static_cast<std::int64_t>(a) * b + c); });
    case 836: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return permuteBytes(a, b, c); });
    case 837: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return (a ^ b) + c; });
    case 838: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return (a << (b & 31u)) + c; });
    case 839: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return (a + b) << (c & 31u); });
    case 843: return apply<F16, F16, F16, F16>([&](auto a, auto b, auto c) { return FusedMultiplyAdd<Half>(a, b, c, half, Tininess::BeforeSubnormalRounding); });
    case 849: return apply<F16, F16, F16, F16>([&](auto a, auto b, auto c) { return minimum3<Half>(a, b, c, half); });
    case 850: return apply<U16, U16, U16, U16>([](auto a, auto b, auto c) { return static_cast<std::uint32_t>(std::min({signed16(a), signed16(b), signed16(c)})); });
    case 851: return apply<U16, U16, U16, U16>([](auto a, auto b, auto c) { return std::min({a, b, c}); });
    case 852: return apply<F16, F16, F16, F16>([&](auto a, auto b, auto c) { return maximum3<Half>(a, b, c, half); });
    case 853: return apply<U16, U16, U16, U16>([](auto a, auto b, auto c) { return static_cast<std::uint32_t>(std::max({signed16(a), signed16(b), signed16(c)})); });
    case 854: return apply<U16, U16, U16, U16>([](auto a, auto b, auto c) { return std::max({a, b, c}); });
    case 855: return apply<F16, F16, F16, F16>([&](auto a, auto b, auto c) { return median<Half>(a, b, c, half); });
    case 856: return apply<U16, U16, U16, U16>([](auto a, auto b, auto c) { return static_cast<std::uint32_t>(median(signed16(a), signed16(b), signed16(c))); });
    case 857: return apply<U16, U16, U16, U16>([](auto a, auto b, auto c) { return median(a, b, c); });
    case 862: return apply<U16, U16, U16, U16>([&](auto a, auto b, auto c) { return signedResult16(static_cast<std::int64_t>(signed16(a)) * signed16(b) + signed16(c)); });
    case 864: return readLane();
    case 865: return writeLane();
    case 866: return apply<F32, F32, U32>([&](auto a, auto b) { return Scale<Single>(a, asSigned(b), single); });
    case 867: return apply<U32, U32, U32>([](auto a, auto b) { return ((1u << (a & 31u)) - 1u) << (b & 31u); });
    case 868: return apply<U32, U32, U32>([](auto a, auto b) { return static_cast<std::uint32_t>(std::popcount(a)) + b; });
    case 869: return countMaskedBits(false);
    case 870: return countMaskedBits(true);
    case 872: return apply<U32, F32, F32>([&](auto a, auto b) { return signedNorm<Single>(a, single) | (signedNorm<Single>(b, single) << 16u); });
    case 873: return apply<U32, F32, F32>([&](auto a, auto b) { return unsignedNorm<Single>(a, single) | (unsignedNorm<Single>(b, single) << 16u); });
    case 874: return apply<U32, U32, U32>([](auto a, auto b) { return std::min(a, 0xffffu) | (std::min(b, 0xffffu) << 16u); });
    case 875: return apply<U32, U32, U32>([](auto a, auto b) { return (clampSigned(asSigned(a), 0x7fff) & 0xffffu) | (clampSigned(asSigned(b), 0x7fff) << 16u); });
    case 877: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return a + b + c; });
    case 879: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return (a << (b & 31u)) | c; });
    case 881: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return (a & b) | c; });
    case 882: return apply<U32, U32, U32, U32>([](auto a, auto b, auto c) { return a | b | c; });
    case 883: return apply<U32, U16, U16, U32>([&](auto a, auto b, auto c) { return unsigned32(static_cast<std::int64_t>(a) * b + c); });
    case 885: return apply<U32, U16, U16, U32>([&](auto a, auto b, auto c) { return signedResult32(static_cast<std::int64_t>(signed16(a)) * signed16(b) + asSigned(c)); });
    case 886: return apply<U32, U32, U32>([&](auto a, auto b) { return signedResult32(static_cast<std::int64_t>(asSigned(a)) - asSigned(b)); });
    case 887: return permuteAcrossLanes(false);
    case 888: return permuteAcrossLanes(true);
    case 895: return apply<U32, U32, U32>([&](auto a, auto b) { return signedResult32(static_cast<std::int64_t>(asSigned(a)) + asSigned(b)); });
    default: return false;
    }
}

template <typename Function> bool VectorUnit::packed(std::uint32_t sources, Function function, bool isFloat) {
    std::array<Lanes<U32>, 3> raw{};
    for (std::uint32_t index = 0; index < sources; ++index) {
        const auto code = vector.sources[index].code;
        if (isFloat && code >= ScalarCode::FirstFloat && code <= ScalarCode::LastFloat) raw[index].fill(HalfConstants[code - ScalarCode::FirstFloat]);
        else loadRaw(index, raw[index]);
    }
    Lanes<U32> results{};
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        std::array<std::uint32_t, 3> low{};
        std::array<std::uint32_t, 3> high{};
        for (std::uint32_t index = 0; index < sources; ++index) {
            const auto& operand = vector.sources[index];
            const auto value = raw[index][lane];
            low[index] = (operand.half ? value >> 16u : value) & 0xffffu;
            high[index] = (((vector.halfHigh >> index) & 1u) != 0 ? value >> 16u : value) & 0xffffu;
            if (operand.negate) low[index] ^= SignBit<Half>;
            if (((vector.negateHigh >> index) & 1u) != 0) high[index] ^= SignBit<Half>;
        }
        auto lowResult = function(low[0], low[1], low[2]);
        auto highResult = function(high[0], high[1], high[2]);
        if (isFloat) {
            lowResult = finishFloat<Half>(lowResult);
            highResult = finishFloat<Half>(highResult);
        }
        results[lane] = (lowResult & 0xffffu) | (highResult << 16u);
    }
    storeRaw(results);
    return true;
}

bool VectorUnit::fusedMix(std::uint32_t resultHalf) {
    const auto single = wave.SingleControls();
    const auto half = wave.HalfControls();
    std::array<Lanes<U32>, 3> sources{};
    for (std::uint32_t index = 0; index < 3u; ++index) {
        const auto& operand = vector.sources[index];
        const bool narrow = ((vector.halfHigh >> index) & 1u) != 0;
        const auto code = operand.code;
        if (narrow && code >= ScalarCode::FirstFloat && code <= ScalarCode::LastFloat) sources[index].fill(HalfConstants[code - ScalarCode::FirstFloat]);
        else loadRaw(index, sources[index]);
        for (auto& value : sources[index]) {
            if (narrow) {
                auto kept = single;
                kept.ieee = false;
                kept.keepResults = true;
                value = Convert<Single, Half>((operand.half ? value >> 16u : value) & 0xffffu, half, kept);
            } else {
                value = FlushInput<Single>(value, single);
            }
            if (((vector.negateHigh >> index) & 1u) != 0) value &= ~SignBit<Single>;
            if (operand.negate) value ^= SignBit<Single>;
        }
    }
    Lanes<U32> results{};
    for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
        if (!active(lane)) continue;
        const auto a = sources[0][lane];
        const auto b = sources[1][lane];
        const auto c = sources[2][lane];
        if (resultHalf == 0u) {
            auto kept = single;
            kept.keepInputs = true;
            results[lane] = finishFloat<Single>(FusedMultiplyAdd<Single>(a, b, c, kept, Tininess::AfterSubnormalRounding));
            continue;
        }
        const bool special = IsNan<Single>(a) || IsNan<Single>(b) || IsNan<Single>(c) || IsInfinite<Single>(a) || IsInfinite<Single>(b) || IsInfinite<Single>(c);
        std::uint32_t value = 0;
        if (special) {
            auto kept = single;
            kept.keepInputs = true;
            value = Convert<Half, Single>(FusedMultiplyAdd<Single>(a, b, c, kept, Tininess::AfterSubnormalRounding), kept, half);
        } else {
            value = Round<Half>(Sum(Product(Expand<Single>(a), Expand<Single>(b)), Expand<Single>(c), half.rounding), half);
        }
        value = finishFloat<Half>(value);
        const auto old = wave.Vector(vector.destination, lane);
        results[lane] = resultHalf == 1u ? (old & 0xffff0000u) | value : (old & 0xffffu) | (value << 16u);
    }
    storeRaw(results);
    return true;
}

bool VectorUnit::executePacked() {
    const auto half = wave.HalfControls();
    const bool clamp = vector.clamp;
    const auto wrap16 = [clamp](std::int64_t value, bool isSigned) {
        if (!clamp) return static_cast<std::uint32_t>(value) & 0xffffu;
        return (isSigned ? clampSigned(value, 0x7fff) : clampUnsigned(value, 0xffffu)) & 0xffffu;
    };
    if (vector.function == 0x100u + 60u) {
        const auto first = load<F32>(0);
        const auto second = load<F32>(1);
        Lanes<U32> results{};
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (!active(lane)) continue;
            const auto addend = wave.Vector(vector.destination, lane);
            const auto low = FusedMultiplyAdd<Half>(first[lane] & 0xffffu, second[lane] & 0xffffu, addend & 0xffffu, half, Tininess::BeforeSubnormalRounding);
            const auto high = FusedMultiplyAdd<Half>(first[lane] >> 16u, second[lane] >> 16u, addend >> 16u, half, Tininess::BeforeSubnormalRounding);
            results[lane] = low | (high << 16u);
        }
        store<U32>(results);
        return true;
    }
    switch (vector.function - 0x400u) {
    case 0: return packed(3, [&](auto a, auto b, auto c) { return wrap16(static_cast<std::int64_t>(signed16(a)) * signed16(b) + signed16(c), true); }, false);
    case 1: return packed(2, [](auto a, auto b, auto) { return a * b; }, false);
    case 2: return packed(2, [&](auto a, auto b, auto) { return wrap16(signed16(a) + signed16(b), true); }, false);
    case 3: return packed(2, [&](auto a, auto b, auto) { return wrap16(signed16(a) - signed16(b), true); }, false);
    case 4: return packed(2, [](auto a, auto b, auto) { return b << (a & 15u); }, false);
    case 5: return packed(2, [](auto a, auto b, auto) { return b >> (a & 15u); }, false);
    case 6: return packed(2, [](auto a, auto b, auto) { return static_cast<std::uint32_t>(signed16(b) >> (a & 15u)); }, false);
    case 7: return packed(2, [](auto a, auto b, auto) { return signed16(a) > signed16(b) ? a : b; }, false);
    case 8: return packed(2, [](auto a, auto b, auto) { return signed16(a) < signed16(b) ? a : b; }, false);
    case 9: return packed(3, [&](auto a, auto b, auto c) { return wrap16(static_cast<std::int64_t>(a) * b + c, false); }, false);
    case 10: return packed(2, [&](auto a, auto b, auto) { return wrap16(static_cast<std::int64_t>(a) + b, false); }, false);
    case 11: return packed(2, [&](auto a, auto b, auto) { return wrap16(static_cast<std::int64_t>(a) - b, false); }, false);
    case 12: return packed(2, [](auto a, auto b, auto) { return std::max(a, b); }, false);
    case 13: return packed(2, [](auto a, auto b, auto) { return std::min(a, b); }, false);
    case 14: return packed(3, [&](auto a, auto b, auto c) { return FusedMultiplyAdd<Half>(a, b, c, half, Tininess::BeforeSubnormalRounding); }, true);
    case 15: return packed(2, [&](auto a, auto b, auto) { return Add<Half>(a, b, half); }, true);
    case 16: return packed(2, [&](auto a, auto b, auto) { return Multiply<Half>(a, b, half); }, true);
    case 17: return packed(2, [&](auto a, auto b, auto) { return Minimum<Half>(a, b, half); }, true);
    case 18: return packed(2, [&](auto a, auto b, auto) { return Maximum<Half>(a, b, half); }, true);
    case 32: return fusedMix(0);
    case 33: return fusedMix(1);
    case 34: return fusedMix(2);
    default: return false;
    }
}

bool ExecuteVector(Context& context, const Operation& operation) {
    return VectorUnit(context, operation).Execute();
}

}
