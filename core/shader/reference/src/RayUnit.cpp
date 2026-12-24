#include "ImageAccess.hpp"
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace ShaderReference {

namespace {

constexpr std::uint32_t Invalid = 0xffffffffu;
constexpr std::uint32_t TriangleTypes = 4;
constexpr std::uint32_t HalfBoxes = 4;
constexpr std::uint32_t Boxes = 5;
constexpr std::uint32_t FirstImageType = 8;
constexpr std::uint32_t Children = 4;
constexpr float Infinity = std::numeric_limits<float>::infinity();

using Vector3 = std::array<float, 3>;
using NodeWords = std::array<std::uint32_t, 28>;
using RayWords = std::array<std::uint32_t, 4>;

constexpr RayWords NothingHit{Invalid, Invalid, Invalid, Invalid};

struct Tree {
    explicit Tree(const RayWords& words)
        : base((static_cast<std::uint64_t>(words[0]) << 8u) | (static_cast<std::uint64_t>(words[1] & 0xffu) << 40u)), lastNode(words[2] | (static_cast<std::uint64_t>(words[3] & 0x3ffu) << 32u)), growth(1.0f + static_cast<float>((words[1] >> 23u) & 0xffu) * 0x1p-24f), sorted((words[1] >> 31u) != 0), barycentrics(((words[3] >> 24u) & 1u) != 0), usable((words[3] >> 28u) >= FirstImageType) {}

    std::uint64_t base;
    std::uint64_t lastNode;
    float growth;
    bool sorted;
    bool barycentrics;
    bool usable;
};

float number(std::uint32_t bits) { return std::bit_cast<float>(bits); }
std::uint32_t bitsOf(float value) { return std::bit_cast<std::uint32_t>(value); }

float fromHalf(std::uint32_t bits) {
    const auto exponent = (bits >> 10u) & 0x1fu;
    const auto mantissa = bits & 0x3ffu;
    const auto sign = (bits & 0x8000u) << 16u;
    if (exponent == 0x1fu) return number(sign | 0x7f800000u | (mantissa << 13u));
    const auto size = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -24) : std::ldexp(static_cast<float>(mantissa | 0x400u), static_cast<int>(exponent) - 25);
    return number(sign | bitsOf(size));
}

Vector3 minus(const Vector3& a, const Vector3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vector3 cross(const Vector3& a, const Vector3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
float dot(const Vector3& a, const Vector3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

RayWords testTriangle(const NodeWords& node, std::uint32_t type, const RayTest& ray, bool barycentrics) {
    constexpr std::array<std::array<std::uint8_t, 3>, TriangleTypes> corners{{{0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {2, 4, 0}}};
    const auto corner = [&](std::uint32_t index) {
        const auto first = corners[type][index] * 3u;
        return Vector3{number(node[first]), number(node[first + 1u]), number(node[first + 2u])};
    };
    const auto first = corner(0);
    const auto edge = minus(corner(1), first);
    const auto otherEdge = minus(corner(2), first);
    const auto fromCorner = minus(ray.origin, first);
    const auto normalToOther = cross(ray.direction, otherEdge);
    const auto normalToEdge = cross(fromCorner, edge);
    const auto distance = dot(otherEdge, normalToEdge);
    const auto denominator = dot(normalToOther, edge);
    const auto i = dot(fromCorner, normalToOther);
    const auto j = dot(ray.direction, normalToEdge);
    const auto u = i / denominator;
    const auto v = j / denominator;
    const bool missed = u < 0.0f || u > 1.0f || v < 0.0f || u + v > 1.0f || distance / denominator < 0.0f;
    const auto id = node[15];
    if (!barycentrics) return {bitsOf(missed ? Infinity : distance), bitsOf(missed ? 1.0f : denominator), id + type, missed ? 0u : 1u};
    const auto weight = [&](std::uint32_t shift) {
        const auto source = (id >> (type * 8u + shift)) & 3u;
        return bitsOf(source == 1u ? i : source == 2u ? j : denominator - i - j);
    };
    return {bitsOf(missed ? std::copysign(Infinity, denominator) : distance), bitsOf(denominator), weight(0), weight(2)};
}

RayWords testBoxes(const NodeWords& node, bool half, const Tree& tree, const RayTest& ray) {
    const auto bound = [&](std::uint32_t index) {
        if (!half) return number(node[Children + index]);
        return fromHalf((node[Children + index / 2u] >> (index % 2u * 16u)) & 0xffffu);
    };
    const auto larger = [](float a, float b) { return std::isnan(b) || a > b ? a : b; };
    const auto smaller = [](float a, float b) { return std::isnan(b) || a < b ? a : b; };
    bool usable = true;
    for (std::uint32_t axis = 0; axis < 3u; ++axis) usable = usable && !std::isnan(ray.origin[axis]) && !std::isnan(ray.inverse[axis]);
    auto children = NothingHit;
    std::array<float, Children> entries{};
    for (std::uint32_t child = 0; child < Children; ++child) {
        float enter = std::numeric_limits<float>::quiet_NaN();
        float leave = enter;
        for (std::uint32_t axis = 0; axis < 3u; ++axis) {
            const auto low = (bound(child * 6u + axis) - ray.origin[axis]) * ray.inverse[axis];
            const auto high = (bound(child * 6u + axis + 3u) - ray.origin[axis]) * ray.inverse[axis];
            const bool forward = ray.inverse[axis] >= 0.0f;
            enter = larger(enter, forward ? low : high);
            leave = smaller(leave, forward ? high : low);
        }
        const bool numbers = usable && !std::isnan(enter) && !std::isnan(leave);
        entries[child] = !numbers ? Infinity : enter > 0.0f ? enter : 0.0f;
        const auto exit = !numbers ? -Infinity : leave < ray.extent ? leave : ray.extent;
        if (entries[child] <= exit * tree.growth) children[child] = node[child];
    }
    if (!tree.sorted) return children;
    for (const auto [a, b] : std::array<std::pair<std::uint8_t, std::uint8_t>, 5>{{{0, 2}, {1, 3}, {0, 1}, {2, 3}, {1, 2}}}) {
        if (children[a] != Invalid && (children[b] == Invalid || !(entries[b] < entries[a]))) continue;
        std::swap(children[a], children[b]);
        std::swap(entries[a], entries[b]);
    }
    return children;
}

RayWords testNode(MemoryPort& memory, const Tree& tree, bool shortPointer, const RayTest& ray) {
    if (!tree.usable) return {};
    const auto type = static_cast<std::uint32_t>(ray.node & 7u);
    const auto index = ray.node >> 3u;
    const bool triangle = type < TriangleTypes;
    if (index > tree.lastNode && triangle) return {bitsOf(Infinity), bitsOf(1.0f), tree.barycentrics ? 0u : Invalid, 0u};
    if (type > Boxes || index > tree.lastNode || (type == Boxes && index == tree.lastNode)) return NothingHit;
    if (shortPointer && tree.base == 0) {
        memory.Fault(ray.address, false);
        return NothingHit;
    }
    NodeWords node{};
    memory.Read(ray.address, node.data(), type == Boxes ? 112u : 64u);
    if (!triangle) return testBoxes(node, type == HalfBoxes, tree, ray);
    memory.Assume(UnmeasuredRule::RayTriangleLastBits);
    return testTriangle(node, type, ray, tree.barycentrics);
}

}

bool ExecuteRayTest(const ImageAccess& access, std::uint64_t instructionAddress) {
    constexpr std::uint32_t wideOpcode = 231;
    const bool shortPointer = access.instruction.opcode != wideOpcode;
    const auto registers = access.ImageRegisters();
    RayTest ray;
    ray.instructionAddress = instructionAddress;
    std::copy_n(registers.begin(), ray.descriptor.size(), ray.descriptor.begin());
    const Tree tree(ray.descriptor);
    const std::uint32_t firstWord = shortPointer ? 1u : 2u;
    access.ForLanes([&](std::uint32_t lane) {
        const auto single = [&](std::uint32_t word) { return number(access.AddressWord(lane, firstWord + word)); };
        const auto half = [&](std::uint32_t index) { return fromHalf(access.AddressPart(lane, firstWord + 4u, index, true)); };
        ray.thread = access.context.wave.index * access.context.wave.lanes + lane;
        ray.node = access.AddressWord(lane, 0) | (shortPointer ? 0ull : static_cast<std::uint64_t>(access.AddressWord(lane, 1)) << 32u);
        ray.address = tree.base + ((ray.node & ~7ull) << 3u);
        ray.extent = single(0);
        for (std::uint32_t axis = 0; axis < 3u; ++axis) {
            ray.origin[axis] = single(1u + axis);
            ray.direction[axis] = access.shortAddress ? half(axis) : single(4u + axis);
            ray.inverse[axis] = access.shortAddress ? half(3u + axis) : single(7u + axis);
        }
        ray.result = testNode(access.context.memory, tree, shortPointer, ray);
        for (std::uint32_t word = 0; word < ray.result.size(); ++word) access.Write(lane, word, ray.result[word]);
        if (access.context.rays != nullptr) access.context.rays->Tested(ray);
    });
    return true;
}

}
