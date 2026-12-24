#include "ApproximateMath.hpp"
#include <array>

namespace ShaderReference {

namespace {

struct Row {
    std::int64_t base;
    std::int32_t slope;
    std::int32_t curve;
    std::int32_t cubic;
    std::uint32_t cubicShift;
};

struct Unit {
    std::uint32_t segmentBits;
    std::uint32_t squareShift;
    std::uint32_t coarseLog;
    std::uint32_t narrowLog;
    std::uint32_t wideLog;
    std::uint32_t switchBits;
    std::uint32_t extensionBits;
    std::uint32_t cubicBits;
};

constexpr Unit ReciprocalUnit{18, 1, 6, 5, 6, 29, 6, 2};
constexpr Unit RootReciprocalUnit{18, 1, 7, 5, 6, 29, 6, 2};
constexpr Unit RootUnit{19, 2, 6, 6, 7, 30, 5, 1};

constexpr std::array<Row, 32> ReciprocalRows{{
    {34359738337ll, -1073734656, 33516544, -1925, 10u}, {33318534369ll, -1009646592, 30562816, -1705, 10u}, {32338577121ll, -951129088, 27945984, -379, 8u},
    {31414617825ll, -897555968, 25619968, -169, 7u}, {30541989601ll, -848384512, 23544832, -605, 9u}, {29716530401ll, -803145728, 21687808, -543, 9u},
    {28934516449ll, -761431552, 20021248, -977, 10u}, {28192605921ll, -722884608, 18521088, -441, 9u}, {27487790817ll, -687192064, 17166848, -399, 9u},
    {26817356513ll, -654079488, 15941632, -181, 8u}, {26178848481ll, -623303680, 14830592, -329, 9u}, {25570037985ll, -594650112, 13819904, -599, 10u},
    {24988900577ll, -567927808, 12899328, -547, 10u}, {24433591521ll, -542967296, 12058624, -501, 10u}, {23902426849ll, -519616512, 11289600, -459, 10u},
    {23393864417ll, -497740288, 10584576, -421, 10u}, {22906492129ll, -477217280, 9936896, -97, 8u}, {22439012577ll, -457937920, 9340928, -357, 10u},
    {21990232289ll, -439803392, 8791552, -165, 9u}, {21559051489ll, -422725632, 8284672, -305, 10u}, {21144454369ll, -406623232, 7816192, -141, 9u},
    {20745502433ll, -391424000, 7382016, -131, 9u}, {20361326305ll, -377060864, 6979584, -243, 10u}, {19991120609ll, -363474432, 6605824, -113, 9u},
    {19634136289ll, -350608896, 6258176, -105, 9u}, {19289677537ll, -338414592, 5934592, -49, 8u}, {18957097185ll, -326845952, 5633024, -183, 10u},
    {18635790049ll, -315860480, 5351424, -171, 10u}, {18325193953ll, -305419264, 5088256, -10, 6u}, {18024780513ll, -295487488, 4842496, -75, 9u},
    {17734058721ll, -286032896, 4611584, -35, 8u}, {17452565729ll, -277024256, 4395520, -131, 10u},
}};

constexpr std::array<Row, 64> RootReciprocalRows{{
    {68719476673ll, -1073737728, 25144320, -303, 8u}, {67670263233ll, -1025303552, 23283712, -545, 9u}, {66667685313ll, -980404224, 21610496, -491, 9u},
    {65708387777ll, -938688512, 20100096, -445, 9u}, {64789343681ll, -899849216, 18734080, -403, 9u}, {63907814849ll, -863617024, 17494016, -367, 9u},
    {63061317057ll, -829752320, 16366592, -335, 9u}, {62247588289ll, -798044160, 15337472, -153, 8u}, {61464568257ll, -768305152, 14397440, -35, 6u},
    {60710373825ll, -740368384, 13536256, -257, 9u}, {59983276481ll, -714085376, 12744704, -237, 9u}, {59281694145ll, -689320960, 12016640, -109, 8u},
    {58604166593ll, -665955328, 11345920, -201, 9u}, {57949351361ll, -643879936, 10726400, -93, 8u}, {57316005313ll, -622998528, 10152960, -173, 9u},
    {56702982593ll, -603222016, 9621504, -20, 6u}, {56109218241ll, -584469504, 9127936, -149, 9u}, {55533723073ll, -566669312, 8670208, -139, 9u},
    {54975581633ll, -549754880, 8243200, -129, 9u}, {54433936833ll, -533664768, 7844864, -121, 9u}, {53907993025ll, -518344704, 7473152, -113, 9u},
    {53397004737ll, -503744512, 7126016, -105, 9u}, {52900277697ll, -489816064, 6800384, -99, 9u}, {52417159617ll, -476518400, 6495232, -93, 9u},
    {51947041217ll, -463811584, 6209536, -87, 9u}, {51489349057ll, -451659776, 5941248, -41, 8u}, {51043545537ll, -440030208, 5688320, -77, 9u},
    {50609124801ll, -428890112, 5449728, -73, 9u}, {50185609665ll, -418212864, 5225472, -17, 7u}, {49772552641ll, -407970816, 5014528, -65, 9u},
    {49369529793ll, -398140416, 4814848, -61, 9u}, {48976140737ll, -388699136, 4625408, -29, 8u}, {48592007105ll, -759246848, 17779712, -107, 7u},
    {47850101185ll, -724999168, 16463872, -385, 9u}, {47141171649ll, -693250048, 15280128, -347, 9u}, {46462846401ll, -663752704, 14213120, -157, 8u},
    {45812984257ll, -636289024, 13246464, -285, 9u}, {45189649857ll, -610668544, 12369920, -259, 9u}, {44591084993ll, -586723328, 11572224, -59, 7u},
    {44015691201ll, -564301824, 10845184, -27, 6u}, {43462013377ll, -543273984, 10180608, -99, 8u}, {42928716225ll, -523520000, 9571328, -91, 8u},
    {42414582209ll, -504934400, 9012224, -167, 9u}, {41918488001ll, -487422976, 8497152, -77, 8u}, {41439403457ll, -470900736, 8023040, -71, 8u},
    {40976379329ll, -455291904, 7584768, -33, 7u}, {40528536001ll, -440526848, 7179264, -61, 8u}, {40095063489ll, -426542080, 6803456, -113, 9u},
    {39675208129ll, -413282304, 6454272, -105, 9u}, {39268272577ll, -400695296, 6130688, -49, 8u}, {38873606593ll, -388734976, 5828608, -91, 9u},
    {38490606017ll, -377358336, 5547008, -85, 9u}, {38118707649ll, -366525440, 5283840, -10, 6u}, {37757384129ll, -356200448, 5038080, -37, 8u},
    {37406144961ll, -346352640, 4808704, -35, 8u}, {37064529345ll, -336949248, 4592640, -65, 9u}, {36732105153ll, -327964672, 4390912, -61, 9u},
    {36408467905ll, -319372288, 4200448, -29, 8u}, {36093237697ll, -311147520, 4022272, -27, 8u}, {35786055105ll, -303270912, 3853312, -51, 9u},
    {35486585281ll, -295720960, 3695616, -6, 6u}, {35194509761ll, -288479232, 3545088, -45, 9u}, {34909529537ll, -281528320, 3404800, -43, 9u},
    {34631360961ll, -274851840, 3270656, -41, 9u},
}};

constexpr std::array<Row, 32> RootRows{{
    {34359738848ll, 1073737216, -16753664, 237, 9u}, {35417207264ll, 1041678848, -15299584, 409, 10u}, {36444005856ll, 1012330496, -14044672, 89, 8u},
    {37442656736ll, 985330688, -12952064, 39, 7u}, {38415355360ll, 960381440, -11993600, 275, 10u}, {39364025824ll, 937236992, -11148288, 61, 8u},
    {40290364896ll, 915688448, -10397696, 109, 9u}, {41195878880ll, 895561216, -9727488, 195, 10u}, {42081913312ll, 876705280, -9126400, 11, 6u},
    {42949673440ll, 858992128, -8584704, 159, 10u}, {43800243680ll, 842311168, -8094720, 145, 10u}, {44634609120ll, 826566144, -7649280, 33, 8u},
    {45453661664ll, 811671552, -7243264, 15, 7u}, {46258213344ll, 797554688, -6872064, 55, 9u}, {47049009632ll, 784149504, -6531584, 51, 9u},
    {47826730976ll, 771398144, -6218240, 47, 9u}, {48592007648ll, 1518494208, -23693312, 335, 9u}, {50087495136ll, 1473156608, -21637120, 289, 9u},
    {51539608032ll, 1431651328, -19862016, 503, 10u}, {52951912928ll, 1393467904, -18316800, 441, 10u}, {54327516640ll, 1358184960, -16962048, 389, 10u},
    {55669138912ll, 1325453312, -15766016, 173, 9u}, {56979180000ll, 1294979072, -14704640, 77, 8u}, {58259770848ll, 1266514944, -13756928, 277, 10u},
    {59512813024ll, 1239848448, -12906496, 249, 10u}, {60740010464ll, 1214798848, -12140544, 225, 10u}, {61942899168ll, 1191208448, -11447296, 205, 10u},
    {63122869728ll, 1168941056, -10818048, 93, 9u}, {64281184736ll, 1147877376, -10244096, 171, 10u}, {65418993120ll, 1127912448, -9718784, 39, 8u},
    {66537347552ll, 1108954624, -9237504, 9, 6u}, {67637212128ll, 1090921984, -8794112, 133, 10u},
}};

std::int64_t roundShift(std::int64_t value, std::uint32_t shift) {
    const auto floor = value >> shift;
    const auto remainder = value - (floor << shift);
    const auto half = std::int64_t{1} << (shift - 1u);
    return floor + (remainder > half || (remainder == half && (floor & 1) != 0) ? 1 : 0);
}

std::uint32_t highMagnitude(std::int64_t value) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(value < 0 ? -value : value) >> 32u);
}

std::int64_t interpolate(const Row& row, const Unit& unit, std::uint32_t step, std::uint32_t extension, std::uint32_t linearExtension) {
    const auto linear = std::int64_t{row.slope} * ((step << unit.extensionBits) | linearExtension);
    const bool narrow = highMagnitude(linear) < (1u << (unit.switchBits + unit.segmentBits + unit.extensionBits - 32u));
    const auto quantum = narrow ? unit.narrowLog : unit.wideLog;
    const auto sum = row.base + (roundShift(linear, quantum + unit.segmentBits + unit.extensionBits) << quantum);
    const auto coarse = roundShift(sum, unit.coarseLog) << unit.coarseLog;
    const auto root = std::uint64_t{step >> unit.squareShift};
    const auto square = static_cast<std::int64_t>((root * root) >> 10u);
    const auto cubicStep = std::int64_t{((step << unit.extensionBits) | extension) >> (unit.extensionBits - unit.cubicBits)};
    const auto weight = row.curve + 2 * roundShift(row.cubic * (cubicStep + 1), row.cubicShift + unit.cubicBits);
    const auto product = weight * square;
    const auto magnitude = highMagnitude(product);
    const auto shift = magnitude >= (1u << 16u) ? static_cast<std::uint32_t>(TopBit(std::uint64_t{magnitude})) + 9u : 24u;
    return coarse + (roundShift(product, shift) << (shift - 24u));
}

struct WideInput {
    std::uint64_t fraction;
    int exponent;
    std::uint32_t top;
    bool lowOnly;
};

WideInput wideInput(std::uint64_t bits) {
    const auto value = Expand<Double>(bits);
    const int lead = TopBit(static_cast<std::uint64_t>(value.significand));
    const auto fraction = (static_cast<std::uint64_t>(value.significand) << (Double::Precision - 1 - lead)) & FractionMask<Double>;
    return {fraction, value.exponent + lead, static_cast<std::uint32_t>(fraction >> 29u), fraction != 0 && fraction < (1ull << 23u)};
}

std::uint64_t scaleTruncated(std::uint64_t sign, std::int64_t value, int power) {
    const auto unsignedValue = static_cast<std::uint64_t>(value);
    const int lead = TopBit(unsignedValue);
    const int exponent = lead + power;
    if (exponent > Double::Bias) return sign | Infinity<Double>;
    if (exponent > -Double::Bias) return sign | (static_cast<std::uint64_t>(exponent + Double::Bias) << 52u) | ((unsignedValue << (52 - lead)) & FractionMask<Double>);
    const int shift = -1074 - power;
    if (shift >= 64) return sign;
    return sign | (shift > 0 ? unsignedValue >> shift : unsignedValue << -shift);
}

std::uint64_t nudge(std::uint64_t bits, int step) {
    return IsZero<Double>(bits) || IsInfinite<Double>(bits) ? bits : bits + static_cast<std::uint64_t>(static_cast<std::int64_t>(step));
}

int parity(int exponent) { return exponent & 1; }
int halfExponent(int exponent) { return (exponent - parity(exponent)) / 2; }

std::uint32_t assembleSingle(std::uint32_t sign, std::int64_t value, std::uint32_t roundBits, int power) {
    const auto rounded = static_cast<std::uint32_t>(roundShift(value, roundBits));
    const auto carry = rounded >> 24u;
    const int biased = power + static_cast<int>(carry) + Single::Bias;
    if (biased <= 0) return sign;
    return sign | (static_cast<std::uint32_t>(biased) << 23u) | ((rounded >> carry) & FractionMask<Single>);
}

}

std::uint32_t HardwareReciprocal32(std::uint32_t bits) {
    const auto mantissa = bits & FractionMask<Single>;
    const int exponent = static_cast<int>(Magnitude<Single>(bits) >> 23u) - Single::Bias;
    const auto segment = mantissa >> ReciprocalUnit.segmentBits;
    const auto step = mantissa & ((1u << ReciprocalUnit.segmentBits) - 1u);
    const auto value = mantissa == 0 ? std::int64_t{8} << 32u : interpolate(ReciprocalRows[segment], ReciprocalUnit, step, 0, 0);
    return assembleSingle(bits & SignBit<Single>, value - (segment == 0 ? 0 : 256), 11, -exponent - 1);
}

std::uint32_t HardwareRootReciprocal32(std::uint32_t bits) {
    const auto mantissa = bits & FractionMask<Single>;
    const int exponent = static_cast<int>(bits >> 23u) - Single::Bias;
    const auto segment = mantissa >> RootReciprocalUnit.segmentBits;
    const auto step = mantissa & ((1u << RootReciprocalUnit.segmentBits) - 1u);
    const auto& row = RootReciprocalRows[static_cast<std::uint32_t>(parity(exponent)) * 32u + segment];
    const auto value = mantissa == 0 && parity(exponent) == 0 ? std::int64_t{16} << 32u : interpolate(row, RootReciprocalUnit, step, 0, 0);
    return assembleSingle(0, value - (segment == 0 ? 0 : 512), 12, -halfExponent(exponent) - 1);
}

std::uint32_t HardwareRoot32(std::uint32_t bits) {
    const auto mantissa = bits & FractionMask<Single>;
    const int exponent = static_cast<int>(bits >> 23u) - Single::Bias;
    const auto segment = mantissa >> RootUnit.segmentBits;
    const auto step = mantissa & ((1u << RootUnit.segmentBits) - 1u);
    const auto value = interpolate(RootRows[static_cast<std::uint32_t>(parity(exponent)) * 16u + segment], RootUnit, step, 0, 0);
    return assembleSingle(0, value - (segment == 15u ? 0 : 512), 12, halfExponent(exponent));
}

std::uint64_t HardwareReciprocal64(std::uint64_t bits) {
    const auto input = wideInput(bits);
    const auto sign = bits & SignBit<Double>;
    if (input.fraction == FractionMask<Double>) return nudge(scaleTruncated(sign, 1, -input.exponent - 1), 1);
    if (input.lowOnly) return nudge(scaleTruncated(sign, 1, -input.exponent), -1);
    const auto extension = static_cast<std::uint32_t>(input.fraction >> 23u) & 63u;
    const auto value = input.fraction == 0 ? std::int64_t{8} << 32u : interpolate(ReciprocalRows[input.top >> 18u], ReciprocalUnit, input.top & 0x3ffffu, extension, extension);
    return scaleTruncated(sign, value, -35 - input.exponent);
}

std::uint64_t HardwareRootReciprocal64(std::uint64_t bits) {
    const auto input = wideInput(bits);
    const bool even = parity(input.exponent) == 0;
    const int half = halfExponent(input.exponent);
    if (even && input.lowOnly) return nudge(scaleTruncated(0, 1, -half), -1);
    const auto segment = input.top >> 18u;
    const auto extension = static_cast<std::uint32_t>(input.fraction >> 23u) & 63u;
    const auto linearExtension = segment == 31u ? extension & 15u : extension;
    const auto value = even && input.fraction == 0 ? std::int64_t{16} << 32u : interpolate(RootReciprocalRows[(even ? 0u : 32u) + segment], RootReciprocalUnit, input.top & 0x3ffffu, extension, linearExtension);
    return scaleTruncated(0, value, -36 - half);
}

std::uint64_t HardwareRoot64(std::uint64_t bits) {
    const auto input = wideInput(bits);
    const auto extension = static_cast<std::uint32_t>(input.fraction >> 24u) & 31u;
    const auto& row = RootRows[static_cast<std::uint32_t>(parity(input.exponent)) * 16u + (input.top >> 19u)];
    return scaleTruncated(0, interpolate(row, RootUnit, input.top & 0x7ffffu, extension, extension), -35 + halfExponent(input.exponent));
}

}
