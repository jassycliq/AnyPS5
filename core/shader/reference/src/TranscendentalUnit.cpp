// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Derived from ROCm/rocm-systems emulation/rocjitsu/lib/util/include/util/amdgpu_exp.h, amdgpu_log.h and amdgpu_trig.h@e7e27921f93b5db7ac038d15fb966d3cbdee1c8d

#include "ApproximateMath.hpp"
#include <algorithm>
#include <array>

namespace ShaderReference {

namespace {

constexpr std::array<std::array<std::uint32_t, 4>, 32> ExponentialRows{{
    {268435456u, 5814541u, 8060268u, 29u}, {274313427u, 5941862u, 8236765u, 29u}, {280320109u, 6071972u, 8417127u, 30u}, {286458319u, 6204931u, 8601438u, 31u},
    {292730941u, 6340801u, 8789785u, 31u}, {299140913u, 6479647u, 8982256u, 32u}, {305691246u, 6621533u, 9178942u, 33u}, {312385013u, 6766525u, 9379934u, 33u},
    {319225354u, 6914693u, 9585328u, 34u}, {326215479u, 7066105u, 9795219u, 35u}, {333358667u, 7220833u, 10009707u, 36u}, {340658273u, 7378948u, 10228891u, 36u},
    {348117717u, 7540526u, 10452874u, 37u}, {355740503u, 7705642u, 10681762u, 38u}, {363530205u, 7874374u, 10915663u, 39u}, {371490480u, 8046800u, 11154685u, 40u},
    {379625062u, 8223002u, 11398940u, 41u}, {387937769u, 8403062u, 11648545u, 42u}, {396432501u, 8587066u, 11903614u, 42u}, {405113242u, 8775098u, 12164270u, 43u},
    {413984066u, 8967247u, 12430633u, 44u}, {423049137u, 9163605u, 12702828u, 45u}, {432312707u, 9364261u, 12980984u, 46u}, {441779122u, 9569312u, 13265230u, 47u},
    {451452826u, 9778853u, 13555701u, 48u}, {461338356u, 9992982u, 13852532u, 49u}, {471440350u, 10211799u, 14155863u, 50u}, {481763549u, 10435409u, 14465836u, 52u},
    {492312797u, 10663914u, 14782597u, 53u}, {503093043u, 10897424u, 15106293u, 54u}, {514109347u, 11136046u, 15437078u, 55u}, {525366876u, 11379894u, 15775106u, 56u},
}};

constexpr std::array<std::array<std::uint32_t, 4>, 33> LogarithmRows{{
    {15u, 12102179u, 12095174u, 1925858u}, {47667825u, 11735468u, 11378345u, 1799053u}, {93912517u, 11390291u, 10714741u, 1610016u}, {138816594u, 11064855u, 10111507u, 1477533u},
    {182455591u, 10757500u, 9557803u, 1359325u}, {224898847u, 10466758u, 9048378u, 1253542u}, {266210154u, 10191316u, 8578611u, 1158417u}, {306448312u, 9930003u, 8144494u, 1072666u},
    {345667679u, 9681753u, 7742500u, 995087u}, {383918558u, 9445614u, 7369567u, 924970u}, {421247645u, 9220718u, 7022931u, 861214u}, {457698312u, 9006284u, 6700175u, 803096u},
    {493310964u, 8801596u, 6399165u, 750066u}, {528123258u, 8606005u, 6118007u, 701755u}, {562170399u, 8418918u, 5854955u, 657310u}, {595485263u, 8239793u, 5608532u, 616715u},
    {628098719u, 8068131u, 5377341u, 579376u}, {660039693u, 7903475u, 5160150u, 544955u}, {691335339u, 7745406u, 4955875u, 513361u}, {722011229u, 7593536u, 4763477u, 484038u},
    {752091435u, 7447506u, 4582059u, 456830u}, {781598650u, 7306987u, 4410807u, 431594u}, {810554297u, 7171673u, 4248984u, 408222u}, {838978616u, 7041279u, 4095937u, 386761u},
    {866890752u, 6915542u, 3950988u, 366593u}, {894308853u, 6794217u, 3813578u, 347636u}, {921250083u, 6677075u, 3683220u, 330396u}, {947730761u, 6563905u, 3559471u, 313859u},
    {973766367u, 6454506u, 3441820u, 298469u}, {999371610u, 6348694u, 3329908u, 284397u}, {1024560488u, 6246298u, 3223482u, 270890u}, {1049346329u, 6147160u, 3121894u, 258238u},
    {47667912u, 11735350u, 11363743u, 1719989u},
}};

constexpr std::array<std::array<std::int32_t, 4>, 32> SineRows{{
    {0, 3294200, 0, -1322}, {3292874, 3290232, -3968, -1320}, {6577818, 3278340, -7928, -1312}, {9846914, 3258548, -11864, -1304},
    {13092288, 3230908, -15778, -1290}, {16306122, 3195480, -19650, -1274}, {19480674, 3152356, -23476, -1256}, {22608294, 3101636, -27246, -1234},
    {25681450, 3043444, -30948, -1210}, {28692736, 2977924, -34576, -1182}, {31634898, 2905224, -38122, -1152}, {34500850, 2825532, -41576, -1118},
    {37283686, 2739032, -44928, -1082}, {39976702, 2645928, -48176, -1042}, {42573412, 2546452, -51304, -1002}, {45067558, 2440844, -54310, -958},
    {67108864, 0, -80872, 32}, {67028028, -161636, -80774, 98}, {66785716, -322884, -80482, 162}, {66382510, -483352, -79996, 226},
    {65819384, -642664, -79318, 290}, {65097694, -800416, -78448, 352}, {64219178, -956248, -77390, 414}, {63185952, -1109776, -76144, 476},
    {62000504, -1260628, -74716, 536}, {60665694, -1408448, -73104, 594}, {59184734, -1552872, -71320, 652}, {57561192, -1693552, -69364, 708},
    {55798980, -1830152, -67242, 762}, {53902344, -1962348, -64956, 814}, {51875852, -2089812, -62514, 864}, {49724388, -2212244, -59922, 912},
}};

constexpr std::uint32_t FractionBits = Single::Precision - 1;
constexpr std::uint32_t Hidden = HiddenBit<Single>;
constexpr std::uint32_t Fraction23 = FractionMask<Single>;

std::uint32_t word(std::uint64_t value) { return static_cast<std::uint32_t>(value); }
std::uint64_t wide(std::uint32_t first, std::uint32_t second) { return static_cast<std::uint64_t>(first) * second; }

std::uint32_t roundShift(std::uint64_t value, std::uint32_t shift) {
    const auto floor = word(value >> shift);
    const auto half = 1ull << (shift - 1u);
    const auto remainder = value & ((1ull << shift) - 1u);
    return floor + (remainder > half || (remainder == half && (floor & 1u) != 0) ? 1u : 0u);
}

std::uint32_t roundQuadratic(std::uint64_t product) {
    return (product >> 47u) != 0 ? roundShift(product, 24) << 1u : roundShift(product, 23);
}

std::uint32_t assemble(int lead, std::uint32_t mantissa, int unit) {
    if (mantissa == Hidden << 1u) {
        mantissa >>= 1u;
        ++lead;
    }
    return (static_cast<std::uint32_t>(lead - unit + Single::Bias) << FractionBits) | (mantissa & Fraction23);
}

std::uint32_t logarithmCurve(std::uint32_t curve, std::uint32_t cubic, std::uint32_t step, bool subtract) {
    const auto scaled = static_cast<std::uint64_t>(curve) << 22u;
    const auto term = wide(cubic, step);
    return roundShift(subtract ? scaled - term : scaled + term, 22);
}

std::uint32_t logarithmBelowOne(std::uint32_t bits) {
    const auto distance = One<Single> - bits;
    const bool upper = distance >= 0x20000u;
    const auto width = static_cast<std::uint32_t>(std::bit_width(distance));
    const auto zeros = width < 18u ? (18u - width) & ~3u : 0u;
    const auto linearShift = zeros < 14u ? 14u - zeros : 0u;
    const auto squareShift = zeros < 12u ? 12u - zeros : 0u;
    const auto linear = (wide((upper ? 12102221u : 12102203u) << 1u, distance) >> linearShift) << linearShift;
    const auto square = (wide(distance, distance) >> squareShift) << squareShift;
    const auto inner = logarithmCurve(upper ? 12097323u : 12101979u, upper ? 2088428u : 2035248u, distance - 1u, false);
    const auto productShift = 38u - zeros;
    const auto quadratic = (inner * square + (1ull << productShift) - 1u) >> productShift;
    const std::uint64_t fixed = (linear << 2u) + (quadratic << (16u - zeros)) - (upper ? 100u << 16u : 0u);
    const int lead = TopBit(fixed);
    const auto shift = static_cast<std::uint32_t>(lead) - FractionBits;
    return SignBit<Single> | assemble(lead, word((fixed + (1ull << shift) - 1u) >> shift), 50);
}

std::uint32_t logarithmAboveOne(std::uint32_t bits) {
    const auto step = bits - One<Single>;
    const auto row = step < 0x10000u ? std::array{0u, 12102203u, 12102094u, 1999052u} : step < 0x20000u ? std::array{192u, 12102186u, 12097614u, 1948887u} : std::array{2856u, 12102072u, 12084310u, 1883467u};
    const auto zeros = step < 0x10000u ? (18u - static_cast<std::uint32_t>(std::bit_width(step))) & ~3u : 0u;
    const auto normalized = step << zeros;
    const auto linear = word(wide(row[1], normalized) >> 13u) << 2u;
    const auto square = word(wide(normalized, step) >> 12u);
    const auto inner = logarithmCurve(row[2], row[3], (step << 1u) + 1u, true);
    const auto fixed = row[0] + linear - roundQuadratic(wide(inner, square));
    const int lead = TopBit(std::uint64_t{fixed});
    return assemble(lead, (fixed >> (static_cast<std::uint32_t>(lead) - FractionBits)) + 1u, 35 + static_cast<int>(zeros));
}

std::uint32_t logarithmOrdinary(std::uint32_t bits) {
    const auto fraction = bits & 0x3ffffu;
    const auto segment = (bits >> 18u) & 31u;
    const auto& row = LogarithmRows[segment == 1u && fraction >= 0x20000u ? 32u : segment];
    const auto linear = word(wide(row[1], fraction) >> 16u);
    const auto inner = logarithmCurve(row[2], row[3], (fraction << 1u) + 1u, true);
    const auto square = word(wide(fraction, fraction) >> 12u);
    const auto quadratic = roundQuadratic(wide(inner, square));
    const auto exponent = static_cast<std::int64_t>(bits >> FractionBits) - Single::Bias;
    const auto fixed = exponent * (std::int64_t{1} << 35u) + static_cast<std::int64_t>((static_cast<std::uint64_t>(row[0] + linear) << 5u) - quadratic);
    const auto magnitude = static_cast<std::uint64_t>(fixed < 0 ? -fixed : fixed);
    const int lead = TopBit(magnitude);
    const auto shift = static_cast<std::uint32_t>(lead) - FractionBits;
    return (fixed < 0 ? SignBit<Single> : 0u) | assemble(lead, word((magnitude + (fixed < 0 ? (1ull << shift) - 1u : 0u)) >> shift), 35);
}

std::uint32_t singleFromFixed(std::uint64_t value, int fractionBits) {
    const int lead = TopBit(value);
    const int shift = lead - static_cast<int>(FractionBits);
    const auto mantissa = word(shift >= 0 ? value >> shift : value << -shift);
    return (static_cast<std::uint32_t>(lead - fractionBits + Single::Bias) << FractionBits) | (mantissa & Fraction23);
}

std::uint32_t linearFraction(std::uint32_t fraction, std::uint32_t shift, std::uint32_t reflected) {
    const auto value = fraction - reflected;
    const auto block = value >> (20u + shift);
    const auto rounded = (value + (1u << (shift - 1u))) >> shift;
    return std::min(rounded, ((block + 1u) << 20u) - 1u) << shift;
}

std::uint32_t smallSine(std::uint32_t bits) {
    constexpr std::uint32_t turn = 0xc90fd5u;
    const auto value = Expand<Single>(bits);
    const auto product = wide(static_cast<std::uint32_t>(value.significand), turn);
    return Round<Single>(Real<std::uint64_t>{value.negative, value.exponent - 21, product}, {});
}

}

std::uint32_t HardwareExponential32(std::uint32_t bits) {
    const auto magnitude = Magnitude<Single>(bits);
    const bool negative = IsNegative<Single>(bits);
    if (negative && magnitude > 0x42fc0000u) return 0;
    if (!negative && magnitude >= 0x43000000u) return Infinity<Single>;
    if (magnitude < 0x33800000u) return One<Single>;
    const auto mantissa = static_cast<std::uint64_t>((magnitude & Fraction23) | Hidden);
    const int shift = static_cast<int>(magnitude >> FractionBits) - Single::Bias + 6;
    const auto scaled = shift >= 0 ? mantissa << shift : mantissa >> -shift;
    const auto phase = negative ? ~scaled : scaled;
    const auto fraction = word(phase) & 0xffffffu;
    const auto& row = ExponentialRows[(phase >> 24u) & 31u];
    const auto product = wide(row[1], fraction);
    const auto linear = (product >> 47u) != 0 ? roundShift(product, 24) : roundShift(product, 23) >> 1u;
    const auto coarse = fraction >> 6u;
    const auto square = word(wide(coarse, coarse) >> 12u);
    const auto inner = roundShift((row[2] << 7u) + row[3] * coarse, 7);
    const auto sum = (static_cast<std::uint64_t>(row[0] + linear) << 8u) + roundQuadratic(wide(inner, square));
    return ((word(phase >> 29u) + 126u) << FractionBits) + roundShift(sum, 13);
}

std::uint32_t HardwareLogarithm32(std::uint32_t bits) {
    if (bits == One<Single>) return 0;
    if (bits >= 0x3f7c0000u && bits < One<Single>) return logarithmBelowOne(bits);
    if (bits > One<Single> && bits < 0x3f840000u) return logarithmAboveOne(bits);
    return logarithmOrdinary(bits);
}

std::uint32_t HardwareSine32(std::uint32_t bits, bool cosine) {
    const auto magnitude = Magnitude<Single>(bits);
    if (magnitude == 0) return cosine ? One<Single> : bits;
    if (!cosine && magnitude < 0x39c00000u) return smallSine(bits);
    const int exponent = static_cast<int>(magnitude >> FractionBits) - Single::Bias;
    if (exponent >= static_cast<int>(FractionBits)) return cosine ? One<Single> : 0u;
    const auto mantissa = (magnitude & Fraction23) | Hidden;
    const int shift = exponent + 8;
    const auto phase = shift >= 0 ? word(static_cast<std::uint64_t>(mantissa) << shift) & 0x7fffffffu : shift > -32 ? mantissa >> -shift : 0u;
    const auto quadrant = phase >> 29u;
    const auto within = phase & 0x1fffffffu;
    const auto reflected = within >= 0x10000000u ? 1u : 0u;
    const auto reduced = reflected != 0 ? 0x20000000u - within : within;
    const auto table = (cosine ? 1u : 0u) ^ (quadrant & 1u) ^ reflected;
    const auto start = reduced - reflected;
    const bool negative = ((quadrant >> 1u) ^ (cosine ? quadrant & 1u : bits >> 31u)) != 0;
    const auto sign = negative ? SignBit<Single> : 0u;
    if (table == 0 && reduced == 0) return 0;
    if (table != 0 && start < 46592u) return sign | One<Single>;
    const auto index = start >> 24u;
    const auto fraction = reduced - (index << 24u);
    const auto& row = SineRows[table * 16u + index];
    const auto offset = fraction - reflected;
    const auto squareInput = std::uint64_t{offset >> 7u};
    const bool rising = row[3] > 0;
    const auto cubicStep = static_cast<std::int64_t>((rising ? (1u << 24u) - fraction + reflected - 1u : offset) & ~63u);
    const auto curve = -(static_cast<std::int64_t>(rising ? row[2] + row[3] : row[2]) * (std::int64_t{1} << 24u));
    const auto inner = roundShift(static_cast<std::uint64_t>(rising ? curve + row[3] * cubicStep : curve - row[3] * cubicStep), 17);
    if (table == 0 && index < 2u) {
        const bool first = index == 0;
        const auto width = static_cast<std::uint32_t>(std::bit_width(fraction));
        const auto zeros = first && width < 24u ? (24u - width) & ~3u : 0u;
        const auto outerZeros = first && width < 25u ? (25u - width) & ~3u : 0u;
        const bool exact = first && reflected != 0 && ((fraction << zeros) & 0xfffffu) == 0;
        const auto input = first ? (fraction << outerZeros) - (exact ? 1u : 0u) : linearFraction(fraction, 2, reflected);
        const auto linearPrecision = first ? 32u + zeros : 30u;
        const auto quadraticPrecision = 34u + zeros;
        const auto linear = word(wide(static_cast<std::uint32_t>(row[1]), input) >> (50u + outerZeros - linearPrecision));
        const auto squarePrecision = std::min(24u + zeros, 34u);
        const auto square = (squareInput * squareInput) >> (34u - squarePrecision);
        const auto quadratic = roundShift(inner * square, 33u + squarePrecision - quadraticPrecision);
        const auto sum = (static_cast<std::uint64_t>(row[0]) << (quadraticPrecision - 26u)) + (static_cast<std::uint64_t>(linear) << (quadraticPrecision - linearPrecision)) - quadratic;
        return sign | singleFromFixed(sum, static_cast<int>(quadraticPrecision));
    }
    const auto product = static_cast<std::int64_t>(row[1]) * linearFraction(fraction, 4, reflected);
    const auto absolute = static_cast<std::uint64_t>(product < 0 ? -product : product);
    const auto linear = (absolute >> 45u) != 0 ? roundShift(absolute, 22) << 1u : roundShift(absolute, 21);
    const auto square = word((squareInput * squareInput) >> 10u);
    const auto curved = wide(inner, square);
    const auto bias = (curved >> 47u) != 0 ? 1ull << 23u : 1ull << 22u;
    const auto quadratic = curved <= bias ? 0u : word((curved - bias + (1ull << 29u) - 1u) >> 29u);
    const auto sum = (static_cast<std::uint32_t>(row[0]) << 3u) + (product < 0 ? 0u - linear : linear) - (quadratic << 1u);
    return sign | singleFromFixed(sum, 29);
}

}
