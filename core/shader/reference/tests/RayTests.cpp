#include "ProgramFixture.hpp"
#include <algorithm>
#include <bit>
#include <iostream>
#include <limits>

namespace {

using namespace ProgramFixture;
using ShaderReference::RayTest;

constexpr std::uint32_t Threads = 32;
constexpr std::uint32_t Record = 16;
constexpr std::uint32_t Forms = 4;
constexpr std::uint64_t NodeBytes = 64;
constexpr std::uint32_t LastNode = 9;
constexpr std::uint32_t Invalid = 0xffffffffu;
constexpr std::uint32_t TriangleId = 0x00abc123u;
constexpr std::uint32_t ImageType = 8;
constexpr float Infinity = std::numeric_limits<float>::infinity();
constexpr float NotANumber = std::numeric_limits<float>::quiet_NaN();
constexpr std::array<const char*, Forms> FormNames{"image_bvh64_intersect_ray", "image_bvh_intersect_ray", "image_bvh64_intersect_ray a16", "image_bvh_intersect_ray a16"};

using Words = std::array<std::uint32_t, 4>;
using Vector = std::array<float, 3>;

struct Ray {
    float extent;
    Vector origin;
    Vector direction;
    Vector inverse;
};

struct Case {
    std::uint32_t node;
    Ray ray;
    Words expected;
    Words barycentric;
};

constexpr Words Box32Children{0x1000u, 0x1001u, 0x1002u, 0x1003u};
constexpr Words Box16Children{0x2000u, 0x2001u, 0x2002u, 0x2003u};
constexpr Words BrokenChildren{0x3000u, 0x3001u, 0x3002u, 0x3003u};
constexpr Words Missed{Invalid, Invalid, Invalid, Invalid};
constexpr Words PastEndTriangle{0x7f800000u, 0x3f800000u, Invalid, 0u};
constexpr Words PastEndBarycentrics{0x7f800000u, 0x3f800000u, 0u, 0u};
constexpr Vector Diagonal{0.25f, 0.5f, 1.0f};
constexpr Vector DiagonalInverse{4.0f, 2.0f, 1.0f};
constexpr Vector Ahead{0.0f, 0.0f, 1.0f};
constexpr Vector AheadInverse{Infinity, Infinity, 1.0f};
constexpr Ray Long{100.0f, {}, Diagonal, DiagonalInverse};
constexpr Ray Short{2.0f, {}, Diagonal, DiagonalInverse};
constexpr Ray Forward{100.0f, {0.25f, 0.25f, 0.0f}, Ahead, AheadInverse};
constexpr Ray Grazing{100.0f, {0.25f, 0.75f, 0.0f}, Ahead, AheadInverse};
constexpr Ray Inside{100.0f, {0.375f, 0.75f, 0.0f}, Ahead, AheadInverse};
constexpr Ray BrokenOrigin{100.0f, {NotANumber, 0.75f, 0.0f}, Ahead, AheadInverse};
constexpr Ray BrokenInverse{100.0f, {0.375f, 0.75f, 0.0f}, Ahead, {NotANumber, Infinity, 1.0f}};

constexpr std::uint32_t pointer(std::uint32_t node, std::uint32_t type) { return (node << 3u) | type; }
constexpr Words firstOnly(std::uint32_t child) { return {child, Invalid, Invalid, Invalid}; }

constexpr std::array Cases{
    Case{pointer(2, 5), Long, {Box32Children[2], Box32Children[0], Invalid, Invalid}, {Box32Children[2], Box32Children[0], Invalid, Invalid}},
    Case{pointer(4, 4), Long, {Box16Children[2], Box16Children[0], Invalid, Invalid}, {Box16Children[2], Box16Children[0], Invalid, Invalid}},
    Case{pointer(1, 0), Forward, {0xc0a00000u, 0xbf800000u, TriangleId, 1u}, {0xc0a00000u, 0xbf800000u, 0xbf000000u, 0xbf000000u}},
    Case{pointer(1, 1), Forward, {0x7f800000u, 0x3f800000u, TriangleId + 1u, 0u}, {0xff800000u, 0xbf800000u, 0x3f000000u, 0xbf400000u}},
    Case{pointer(1, 2), Forward, {0x7f800000u, 0x3f800000u, TriangleId + 2u, 0u}, {0x7f800000u, 0x3f800000u, 0x3fc00000u, 0x3f400000u}},
    Case{pointer(1, 3), Forward, {0x41200000u, 0x40000000u, TriangleId + 3u, 1u}, {0x41200000u, 0x40000000u, 0x3f000000u, 0x3f000000u}},
    Case{pointer(2, 5), Short, firstOnly(Box32Children[2]), firstOnly(Box32Children[2])},
    Case{pointer(1, 6), Long, Missed, Missed},
    Case{pointer(1, 7), Long, Missed, Missed},
    Case{pointer(LastNode, 5), Long, Missed, Missed},
    Case{pointer(10, 5), Long, Missed, Missed},
    Case{pointer(10, 4), Long, Missed, Missed},
    Case{pointer(10, 0), Forward, PastEndTriangle, PastEndBarycentrics},
    Case{pointer(10, 3), Long, PastEndTriangle, PastEndBarycentrics},
    Case{pointer(0x100000, 2), Forward, PastEndTriangle, PastEndBarycentrics},
    Case{pointer(2, 5), Inside, firstOnly(Box32Children[2]), firstOnly(Box32Children[2])},
    Case{pointer(2, 5), Grazing, firstOnly(Box32Children[2]), firstOnly(Box32Children[2])},
    Case{pointer(4, 4), Grazing, firstOnly(Box16Children[2]), firstOnly(Box16Children[2])},
    Case{pointer(6, 5), Inside, firstOnly(BrokenChildren[2]), firstOnly(BrokenChildren[2])},
    Case{pointer(6, 5), Grazing, firstOnly(BrokenChildren[2]), firstOnly(BrokenChildren[2])},
    Case{pointer(2, 5), BrokenOrigin, Missed, Missed},
    Case{pointer(4, 4), BrokenOrigin, Missed, Missed},
    Case{pointer(2, 5), BrokenInverse, Missed, Missed},
    Case{pointer(4, 4), BrokenInverse, Missed, Missed},
};

constexpr std::array<std::array<float, 6>, 4> Bounds{{
    {1.0f, 2.0f, 4.0f, 2.0f, 4.0f, 8.0f},
    {10.0f, 0.0f, 0.0f, 11.0f, 1.0f, 1.0f},
    {0.25f, 0.5f, 1.0f, 0.5f, 1.0f, 2.0f},
    {-2.0f, -4.0f, -8.0f, -1.0f, -2.0f, -4.0f},
}};

constexpr std::array<float, 15> Corners{0.0f, 0.0f, 5.0f, 1.0f, 0.0f, 5.0f, 0.0f, 1.0f, 5.0f, 1.0f, 1.0f, 5.0f, 2.0f, 0.0f, 5.0f};

std::vector<std::uint32_t> testProgram() {
    std::vector<std::uint32_t> code{0x34020086u};
    for (std::uint32_t word = 0; word < Record; ++word) code.insert(code.end(), {0xe0301000u | (word * 4u), 0x80000001u | ((4u + word) << 8u)});
    code.insert(code.end(), {0xbf8c3f70u, 0xf19c9f01u, 0x00031405u, 0xf1989f07u, 0x00021804u, 0x0a090807u, 0x0e0d0c0bu, 0x0000100fu});
    code.insert(code.end(), {0xf19c9f05u, 0x40031c05u, 0x09080706u, 0x1312110au, 0xf1989f05u, 0x40022004u, 0x0a090807u, 0x00131211u});
    for (std::uint32_t word = 0; word < Record; ++word) code.insert(code.end(), {0xe0701000u | (word * 4u), 0x80010001u | ((20u + word) << 8u)});
    code.push_back(0xbf810000u);
    return code;
}

std::uint32_t bitsOf(float value) { return std::bit_cast<std::uint32_t>(value); }

std::uint32_t half(float value) {
    const auto bits = bitsOf(value);
    const auto sign = (bits >> 16u) & 0x8000u;
    const auto exponent = (bits >> 23u) & 0xffu;
    const auto mantissa = bits & 0x7fffffu;
    if (exponent == 0u) return sign;
    if (exponent == 0xffu) return sign | 0x7c00u | (mantissa >> 13u);
    return sign | ((exponent - 112u) << 10u) | (mantissa >> 13u);
}

void writeBoxes(PagedMemory& memory, std::uint32_t node, const Words& children, bool halves, bool broken = false) {
    std::vector<std::uint32_t> words(children.begin(), children.end());
    for (std::uint32_t child = 0; child < 4u; ++child) {
        for (std::uint32_t index = 0; index < 6u; ++index) {
            const auto bound = broken && child == 2u && index == 0u ? NotANumber : Bounds[child][index];
            if (!halves) words.push_back(bitsOf(bound));
            else if (index % 2u == 0u) words.push_back(half(bound));
            else words.back() |= half(bound) << 16u;
        }
    }
    memory.Write(ResourceAddress + node * NodeBytes, words);
}

class Observer : public ShaderReference::RayObserver {
public:
    void Tested(const RayTest& test) override { tests.push_back(test); }

    std::vector<RayTest> tests;
};

Words bufferDescriptor(std::uint64_t address) { return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u), Threads * Record * 4u, 0x31016facu}; }

Words treeDescriptor(std::uint64_t base, std::uint64_t lastNode, bool barycentrics, std::uint32_t type) {
    return {static_cast<std::uint32_t>(base >> 8u), static_cast<std::uint32_t>(base >> 40u) | 0x80000000u, static_cast<std::uint32_t>(lastNode), static_cast<std::uint32_t>(lastNode >> 32u) | (barycentrics ? 1u << 24u : 0u) | (type << 28u)};
}

ComputeDispatch dispatchWith(const Words& narrow, const Words& wide) {
    ComputeDispatch dispatch;
    dispatch.programAddress = CodeAddress;
    dispatch.groupThreads = {Threads, 1, 1};
    for (const auto& words : {bufferDescriptor(InputAddress), bufferDescriptor(OutputAddress), narrow, wide}) {
        for (const auto word : words) dispatch.userData.push_back(word);
    }
    return dispatch;
}

void fillRays(PagedMemory& memory, std::uint32_t firstCase, std::uint64_t firstNode) {
    std::vector<std::uint32_t> words;
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        const auto& test = Cases[(firstCase + thread) % Cases.size()];
        const auto wide = firstNode + test.node;
        words.insert(words.end(), {test.node, static_cast<std::uint32_t>(wide), static_cast<std::uint32_t>(wide >> 32u), bitsOf(test.ray.extent)});
        for (const auto& vector : {test.ray.origin, test.ray.direction, test.ray.inverse}) {
            for (const auto value : vector) words.push_back(bitsOf(value));
        }
        const auto& [x, y, z] = test.ray.direction;
        const auto& [i, j, k] = test.ray.inverse;
        words.insert(words.end(), {half(x) | (half(y) << 16u), half(z) | (half(i) << 16u), half(j) | (half(k) << 16u)});
    }
    memory.Write(InputAddress, words);
}

void checkNodes(PagedMemory& memory, std::span<const std::uint32_t> code, std::uint32_t firstCase, bool addressInPointer, bool barycentrics, std::uint32_t type) {
    fillRays(memory, firstCase, addressInPointer ? ResourceAddress >> 3u : 0u);
    memory.Map(OutputAddress, Threads * Record * 4u);
    memory.Write(CodeAddress, code);
    const auto narrow = treeDescriptor(ResourceAddress, LastNode, barycentrics, type);
    const auto wide = addressInPointer ? treeDescriptor(0, ResourceAddress / NodeBytes + LastNode, barycentrics, type) : narrow;
    Observer observer;
    const auto report = ShaderReference::RunCompute(dispatchWith(narrow, wide), memory, {}, &observer);
    RequireCompleted(report, "the ray tests");
    Require(observer.tests.size() == Threads * Forms, "the observer saw " + std::to_string(observer.tests.size()) + " tests");
    const std::string mode = std::string(addressInPointer ? ", address in the node pointer" : ", base in the descriptor") + (barycentrics ? ", barycentrics" : ", triangle ids") + ", type " + std::to_string(type) + ", thread ";
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        const auto& test = Cases[(firstCase + thread) % Cases.size()];
        const auto expected = type < ImageType ? Words{} : barycentrics ? test.barycentric : test.expected;
        for (std::uint32_t form = 0; form < Forms; ++form) {
            const auto name = FormNames[form] + mode + std::to_string(thread);
            for (std::uint32_t word = 0; word < 4u; ++word) {
                const auto actual = memory.Word(OutputAddress + (thread * Record + form * 4u + word) * 4u);
                Require(actual == expected[word], name + " word " + std::to_string(word) + " is " + Hexadecimal(actual) + ", not " + Hexadecimal(expected[word]));
            }
        }
    }
    for (std::uint32_t index = 0; index < observer.tests.size(); ++index) {
        const auto& seen = observer.tests[index];
        const auto& test = Cases[(firstCase + index % Threads) % Cases.size()];
        Require(seen.thread == index % Threads && seen.address == ResourceAddress + (test.node >> 3u) * NodeBytes && seen.extent == test.ray.extent && seen.direction == test.ray.direction, "the observer saw another ray in test " + std::to_string(index));
        Require(seen.result == (type < ImageType ? Words{} : barycentrics ? test.barycentric : test.expected), "the observer saw another result in test " + std::to_string(index));
    }
}

void checkUnmappedNodes(PagedMemory& memory, std::span<const std::uint32_t> code) {
    fillRays(memory, 0, 0);
    memory.Write(CodeAddress, code);
    const auto nowhere = treeDescriptor(ResourceAddress + (1ull << 32u), LastNode, false, ImageType);
    const auto report = ShaderReference::RunCompute(dispatchWith(nowhere, nowhere), memory);
    Require(report.stop == StopReason::Completed && report.faultCount != 0, "nodes outside the memory gave no fault");
}

}

int main() {
    try {
        PagedMemory memory;
        std::vector<std::uint32_t> triangles;
        for (const auto value : Corners) triangles.push_back(bitsOf(value));
        triangles.push_back(TriangleId);
        memory.Map(ResourceAddress, 16u * NodeBytes);
        memory.Write(ResourceAddress + NodeBytes, triangles);
        writeBoxes(memory, 2, Box32Children, false);
        writeBoxes(memory, 4, Box16Children, true);
        writeBoxes(memory, 6, BrokenChildren, false, true);
        const auto code = testProgram();
        for (const bool barycentrics : {false, true}) {
            for (const bool addressInPointer : {false, true}) {
                for (const std::uint32_t type : {8u, 15u, 7u, 0u}) checkNodes(memory, code, 0, addressInPointer, barycentrics, type);
                checkNodes(memory, code, 12, addressInPointer, barycentrics, ImageType);
            }
        }
        checkUnmappedNodes(memory, code);
        std::puts("ray tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
