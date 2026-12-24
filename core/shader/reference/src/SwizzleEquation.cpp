// Copyright (c) 2007-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "SwizzleEquation.hpp"
#include <algorithm>
#include <span>
#include <string_view>
#include <vector>

namespace ShaderReference {

namespace {

struct EquationText {
    bool volume;
    std::uint8_t mode;
    std::uint8_t elementBytesLog2;
    std::uint8_t samplesLog2;
    std::uint8_t blockWidthLog2;
    std::uint8_t blockHeightLog2;
    std::uint8_t blockDepthLog2;
    std::string_view offsetBits;
};

constexpr auto Equations = std::to_array<EquationText>({
    {false, 1, 0, 0, 4, 4, 0, "x0 x1 x2 x3 y0 y1 y2 y3"},
    {false, 1, 1, 0, 4, 3, 0, "x0 x1 x2 y0 y1 y2 x3"},
    {false, 1, 2, 0, 3, 3, 0, "x0 x1 y0 y1 y2 x2"},
    {false, 1, 3, 0, 3, 2, 0, "x0 y0 y1 x1 x2"},
    {false, 1, 4, 0, 2, 2, 0, "y0 y1 x0 x1"},
    {false, 2, 0, 0, 4, 4, 0, "x0 x1 x2 y1 y0 y2 x3 y3"},
    {false, 2, 1, 0, 4, 3, 0, "x0 x1 x2 y0 y1 y2 x3"},
    {false, 2, 2, 0, 3, 3, 0, "x0 x1 y0 y1 y2 x2"},
    {false, 2, 3, 0, 3, 2, 0, "x0 y0 x1 x2 y1"},
    {false, 2, 4, 0, 2, 2, 0, "x0 y0 x1 y1"},
    {false, 5, 0, 0, 6, 6, 0, "x0 x1 x2 x3 y0 y1 y2 y3 y4 x4 y5 x5"},
    {false, 5, 1, 0, 6, 5, 0, "x0 x1 x2 y0 y1 y2 x3 y3 x4 y4 x5"},
    {false, 5, 2, 0, 5, 5, 0, "x0 x1 y0 y1 y2 x2 y3 x3 y4 x4"},
    {false, 5, 3, 0, 5, 4, 0, "x0 y0 y1 x1 x2 y2 x3 y3 x4"},
    {false, 5, 4, 0, 4, 4, 0, "y0 y1 x0 x1 y2 x2 y3 x3"},
    {false, 6, 0, 0, 6, 6, 0, "x0 x1 x2 y1 y0 y2 x3 y3 y4 x4 y5 x5"},
    {false, 6, 1, 0, 6, 5, 0, "x0 x1 x2 y0 y1 y2 x3 y3 x4 y4 x5"},
    {false, 6, 2, 0, 5, 5, 0, "x0 x1 y0 y1 y2 x2 y3 x3 y4 x4"},
    {false, 6, 3, 0, 5, 4, 0, "x0 y0 x1 x2 y1 y2 x3 y3 x4"},
    {false, 6, 4, 0, 4, 4, 0, "x0 y0 x1 y1 y2 x2 y3 x3"},
    {false, 9, 0, 0, 8, 8, 0, "x0 x1 x2 x3 y0 y1 y2 y3 y4 x4 y5 x5 y6 x6 y7 x7"},
    {false, 9, 1, 0, 8, 7, 0, "x0 x1 x2 y0 y1 y2 x3 y3 x4 y4 x5 y5 x6 y6 x7"},
    {false, 9, 2, 0, 7, 7, 0, "x0 x1 y0 y1 y2 x2 y3 x3 y4 x4 y5 x5 y6 x6"},
    {false, 9, 3, 0, 7, 6, 0, "x0 y0 y1 x1 x2 y2 x3 y3 x4 y4 x5 y5 x6"},
    {false, 9, 4, 0, 6, 6, 0, "y0 y1 x0 x1 y2 x2 y3 x3 y4 x4 y5 x5"},
    {false, 10, 0, 0, 8, 8, 0, "x0 x1 x2 y1 y0 y2 x3 y3 y4 x4 y5 x5 y6 x6 y7 x7"},
    {false, 10, 1, 0, 8, 7, 0, "x0 x1 x2 y0 y1 y2 x3 y3 x4 y4 x5 y5 x6 y6 x7"},
    {false, 10, 2, 0, 7, 7, 0, "x0 x1 y0 y1 y2 x2 y3 x3 y4 x4 y5 x5 y6 x6"},
    {false, 10, 3, 0, 7, 6, 0, "x0 y0 x1 x2 y1 y2 x3 y3 x4 y4 x5 y5 x6"},
    {false, 10, 4, 0, 6, 6, 0, "x0 y0 x1 y1 y2 x2 y3 x3 y4 x4 y5 x5"},
    {false, 17, 0, 0, 8, 8, 0, "x0 x1 x2 x3 y0 y1 y2 y3 x7^y4 x4^y7 x6^y5 x5^y6 y6 x6 y7 x7"},
    {false, 17, 1, 0, 8, 7, 0, "x0 x1 x2 y0 y1 y2 x3 x7^y3 x4^y6 x6^y4 x5^y5 y5 x6 y6 x7"},
    {false, 17, 2, 0, 7, 7, 0, "x0 x1 y0 y1 y2 x2 x6^y3 x3^y6 x5^y4 x4^y5 y5 x5 y6 x6"},
    {false, 17, 3, 0, 7, 6, 0, "x0 y0 y1 x1 x2 x6^y2 x3^y5 x5^y3 x4^y4 y4 x5 y5 x6"},
    {false, 17, 4, 0, 6, 6, 0, "y0 y1 x0 x1 x5^y2 x2^y5 x4^y3 x3^y4 y4 x4 y5 x5"},
    {false, 18, 0, 0, 8, 8, 0, "x0 x1 x2 y1 y0 y2 x3 y3 x7^y4 x4^y7 x6^y5 x5^y6 y6 x6 y7 x7"},
    {false, 18, 1, 0, 8, 7, 0, "x0 x1 x2 y0 y1 y2 x3 x7^y3 x4^y6 x6^y4 x5^y5 y5 x6 y6 x7"},
    {false, 18, 2, 0, 7, 7, 0, "x0 x1 y0 y1 y2 x2 x6^y3 x3^y6 x5^y4 x4^y5 y5 x5 y6 x6"},
    {false, 18, 3, 0, 7, 6, 0, "x0 y0 x1 x2 y1 x6^y2 x3^y5 x5^y3 x4^y4 y4 x5 y5 x6"},
    {false, 18, 4, 0, 6, 6, 0, "x0 y0 x1 y1 x5^y2 x2^y5 x4^y3 x3^y4 y4 x4 y5 x5"},
    {false, 21, 0, 0, 6, 6, 0, "x0 x1 x2 x3 y0 y1 y2 y3 x7^y4^z3 x4^y7^z2 x6^y5^z1 x5^y6^z0"},
    {false, 21, 1, 0, 6, 5, 0, "x0 x1 x2 y0 y1 y2 x3 x7^y3^z3 x4^y6^z2 x6^y4^z1 x5^y5^z0"},
    {false, 21, 2, 0, 5, 5, 0, "x0 x1 y0 y1 y2 x2 x6^y3^z3 x3^y6^z2 x5^y4^z1 x4^y5^z0"},
    {false, 21, 3, 0, 5, 4, 0, "x0 y0 y1 x1 x2 x6^y2^z3 x3^y5^z2 x5^y3^z1 x4^y4^z0"},
    {false, 21, 4, 0, 4, 4, 0, "y0 y1 x0 x1 x5^y2^z3 x2^y5^z2 x4^y3^z1 x3^y4^z0"},
    {false, 22, 0, 0, 6, 6, 0, "x0 x1 x2 y1 y0 y2 x3 y3 x7^y4^z3 x4^y7^z2 x6^y5^z1 x5^y6^z0"},
    {false, 22, 1, 0, 6, 5, 0, "x0 x1 x2 y0 y1 y2 x3 x7^y3^z3 x4^y6^z2 x6^y4^z1 x5^y5^z0"},
    {false, 22, 2, 0, 5, 5, 0, "x0 x1 y0 y1 y2 x2 x6^y3^z3 x3^y6^z2 x5^y4^z1 x4^y5^z0"},
    {false, 22, 3, 0, 5, 4, 0, "x0 y0 x1 x2 y1 x6^y2^z3 x3^y5^z2 x5^y3^z1 x4^y4^z0"},
    {false, 22, 4, 0, 4, 4, 0, "x0 y0 x1 y1 x5^y2^z3 x2^y5^z2 x4^y3^z1 x3^y4^z0"},
    {false, 24, 0, 0, 8, 8, 0, "x0 y0 x1 y1 x2 y2 x3 y4 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y6 x6 y7 x7"},
    {false, 24, 1, 0, 8, 7, 0, "x0 y0 x1 y1 x2 y2 x3 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y4 x6 y6 x7"},
    {false, 24, 2, 0, 7, 7, 0, "x0 y0 x1 y1 x2 y2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y6 x6"},
    {false, 24, 3, 0, 7, 6, 0, "x0 y0 x1 y1 x2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y2 x3 y4 x6"},
    {false, 24, 0, 1, 7, 8, 0, "s0 x0 y0 x1 y1 x2 y2 x3 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y4 y6 x6 y7"},
    {false, 24, 1, 1, 7, 7, 0, "s0 x0 y0 x1 y1 x2 y2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y6 x6"},
    {false, 24, 2, 1, 6, 7, 0, "s0 x0 y0 x1 y1 x2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y6 y2^y7"},
    {false, 24, 0, 2, 7, 7, 0, "s0 s1 x0 y0 x1 y1 x2 y2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y6 x6"},
    {false, 24, 1, 2, 7, 6, 0, "s0 s1 x0 y0 x1 y1 x2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 x3 y4 x6 y2^y6"},
    {false, 24, 2, 2, 6, 6, 0, "s0 s1 x0 y0 x1 y1 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y2^y6 x2^y7"},
    {false, 24, 0, 3, 6, 7, 0, "s0 s1 s2 x0 y0 x1 y1 x2 x3^y3^z2 x4^y4^z1 x6^y5^z0 x5^y6^z3 y3 x4 y6 y2^y7"},
    {false, 24, 1, 3, 6, 6, 0, "s0 s1 s2 x0 y0 x1 y1 x3^y3^z2 x4^y4^z1 x6^y5^z0 x5^y6^z3 y3 x4 y2^y6 x2^y7"},
    {false, 24, 2, 3, 5, 6, 0, "s0 s1 s2 x0 y0 x1 x3^y3^z2 x4^y4^z1 x6^y5^z0 x5^y2^y6 x3 y4 x2^y6 y1^y7"},
    {false, 25, 0, 0, 8, 8, 0, "x0 x1 x2 x3 y0 y1 y2 y3 x7^y4^z3 x4^y7^z2 x6^y5^z1 x5^y6^z0 y6 x6 y7 x7"},
    {false, 25, 1, 0, 8, 7, 0, "x0 x1 x2 y0 y1 y2 x3 x7^y3^z3 x4^y6^z2 x6^y4^z1 x5^y5^z0 y5 x6 y6 x7"},
    {false, 25, 2, 0, 7, 7, 0, "x0 x1 y0 y1 y2 x2 x6^y3^z3 x3^y6^z2 x5^y4^z1 x4^y5^z0 y5 x5 y6 x6"},
    {false, 25, 3, 0, 7, 6, 0, "x0 y0 y1 x1 x2 x6^y2^z3 x3^y5^z2 x5^y3^z1 x4^y4^z0 y4 x5 y5 x6"},
    {false, 25, 4, 0, 6, 6, 0, "y0 y1 x0 x1 x5^y2^z3 x2^y5^z2 x4^y3^z1 x3^y4^z0 y4 x4 y5 x5"},
    {false, 26, 0, 0, 8, 8, 0, "x0 x1 x2 y1 y0 y2 x3 y3 x7^y4^z3 x4^y7^z2 x6^y5^z1 x5^y6^z0 y6 x6 y7 x7"},
    {false, 26, 1, 0, 8, 7, 0, "x0 x1 x2 y0 y1 y2 x3 x7^y3^z3 x4^y6^z2 x6^y4^z1 x5^y5^z0 y5 x6 y6 x7"},
    {false, 26, 2, 0, 7, 7, 0, "x0 x1 y0 y1 y2 x2 x6^y3^z3 x3^y6^z2 x5^y4^z1 x4^y5^z0 y5 x5 y6 x6"},
    {false, 26, 3, 0, 7, 6, 0, "x0 y0 x1 x2 y1 x6^y2^z3 x3^y5^z2 x5^y3^z1 x4^y4^z0 y4 x5 y5 x6"},
    {false, 26, 4, 0, 6, 6, 0, "x0 y0 x1 y1 x5^y2^z3 x2^y5^z2 x4^y3^z1 x3^y4^z0 y4 x4 y5 x5"},
    {false, 27, 0, 0, 8, 8, 0, "x0 x1 x2 y1 y0 y2 x3 y4 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y6 x6 y7 x7"},
    {false, 27, 1, 0, 8, 7, 0, "x0 x1 x2 y0 y1 y2 x3 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y4 x6 y6 x7"},
    {false, 27, 2, 0, 7, 7, 0, "x0 x1 y0 y1 y2 x2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y6 x6"},
    {false, 27, 3, 0, 7, 6, 0, "x0 y0 x1 x2 y1 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y2 x3 y4 x6"},
    {false, 27, 4, 0, 6, 6, 0, "x0 y0 x1 y1 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y2 x2 y3 x4"},
    {false, 27, 0, 1, 7, 8, 0, "x0 x1 x2 y1 y0 y2 x3 y4 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y6 x6 y7 y8^s0"},
    {false, 27, 1, 1, 7, 7, 0, "x0 x1 x2 y0 y1 y2 x3 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y4 x6 y6 y7^s0"},
    {false, 27, 2, 1, 6, 7, 0, "x0 x1 y0 y1 y2 x2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y6 y7^s0"},
    {false, 27, 3, 1, 6, 6, 0, "x0 y0 x1 x2 y1 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y2 x3 y4 y6^s0"},
    {false, 27, 4, 1, 5, 6, 0, "x0 y0 x1 y1 x3^y3^z2 x4^y4^z1 x6^y5^z0 x5^y6^s0 y2 x2 y3 x4"},
    {false, 27, 0, 2, 7, 7, 0, "x0 x1 x2 y1 y0 y2 x3 y4 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y6 x6 y7^s0 y8^s1"},
    {false, 27, 1, 2, 7, 6, 0, "x0 x1 x2 y0 y1 y2 x3 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y4 x6 y6^s0 y7^s1"},
    {false, 27, 2, 2, 6, 6, 0, "x0 x1 y0 y1 y2 x2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y6^s0 y7^s1"},
    {false, 27, 3, 2, 6, 5, 0, "x0 y0 x1 x2 y1 x3^y3^z2 x4^y4^z1 x6^y5^s1 x5^y6^z0 y2 x3 y4 y6^s0"},
    {false, 27, 4, 2, 5, 5, 0, "x0 y0 x1 y1 x3^y3^z1 x4^y4^z0 x6^y5^s1 x5^y6^s0 y2 x2 y3 x4"},
    {false, 27, 0, 3, 6, 7, 0, "x0 x1 x2 y1 y0 y2 x3 y4 x3^y3^z2 x4^y4^z1 x6^y5^z0 x5^y6^z3 y6 y7^s0 y8^s1 y9^s2"},
    {false, 27, 1, 3, 6, 6, 0, "x0 x1 x2 y0 y1 y2 x3 x3^y3^z2 x4^y4^z1 x6^y5^z0 x5^y6^z3 y4 y6^s0 y7^s1 y8^s2"},
    {false, 27, 2, 3, 5, 6, 0, "x0 x1 y0 y1 y2 x2 x3^y3^z2 x4^y4^z1 x6^y5^z0 x5^y6^s2 y3 x4 y6^s0 y7^s1"},
    {false, 27, 3, 3, 5, 5, 0, "x0 y0 x1 x2 y1 x3^y3^z1 x4^y4^z0 x6^y5^s2 x5^y6^s1 y2 x3 y4 y6^s0"},
    {false, 27, 4, 3, 4, 5, 0, "x0 y0 x1 y1 x3^y3^z1 x4^y4^z0 x6^y5^s2 x5^y6^s1 x2 y2 x3 y6^s0"},
    {true, 5, 0, 0, 4, 4, 4, "x0 x1 z0 y0 z1 y1 x2 z2 y2 x3 z3 y3"},
    {true, 5, 1, 0, 3, 4, 4, "x0 z0 y0 z1 y1 x1 z2 y2 x2 z3 y3"},
    {true, 5, 2, 0, 3, 4, 3, "x0 y0 z0 y1 x1 z1 y2 x2 z2 y3"},
    {true, 5, 3, 0, 3, 3, 3, "x0 z0 y0 x1 z1 y1 x2 z2 y2"},
    {true, 5, 4, 0, 2, 3, 3, "z0 y0 x0 z1 y1 x1 z2 y2"},
    {true, 9, 0, 0, 6, 5, 5, "x0 x1 z0 y0 z1 y1 x2 z2 y2 x3 z3 y3 x4 z4 y4 x5"},
    {true, 9, 1, 0, 5, 5, 5, "x0 z0 y0 z1 y1 x1 z2 y2 x2 z3 y3 x3 z4 y4 x4"},
    {true, 9, 2, 0, 5, 5, 4, "x0 y0 z0 y1 x1 z1 y2 x2 z2 y3 x3 z3 y4 x4"},
    {true, 9, 3, 0, 5, 4, 4, "x0 z0 y0 x1 z1 y1 x2 z2 y2 x3 z3 y3 x4"},
    {true, 9, 4, 0, 4, 4, 4, "z0 y0 x0 z1 y1 x1 z2 y2 x2 z3 y3 x3"},
    {true, 17, 0, 0, 6, 5, 5, "x0 x1 z0 y0 z1 y1 x2 z2 y2 x3 x5^y4^z3 x4^y3^z4 x4 z4 y4 x5"},
    {true, 17, 1, 0, 5, 5, 5, "x0 z0 y0 z1 y1 x1 z2 y2 x2 x4^y4^z3 x3^y3^z4 x3 z4 y4 x4"},
    {true, 17, 2, 0, 5, 5, 4, "x0 y0 z0 y1 x1 z1 y2 x2 x4^y4^z2 x3^y3^z3 x3 z3 y4 x4"},
    {true, 17, 3, 0, 5, 4, 4, "x0 z0 y0 x1 z1 y1 x2 x4^y3^z2 x3^y2^z3 x3 z3 y3 x4"},
    {true, 17, 4, 0, 4, 4, 4, "z0 y0 x0 z1 y1 x1 x3^y3^z2 x2^y2^z3 x2 z3 y3 x3"},
    {true, 21, 0, 0, 4, 4, 4, "x0 x1 z0 y0 z1 y1 x2 z2 x6^y2^z6 x3^y5^z5 x5^y4^z3 x4^y3^z4"},
    {true, 21, 1, 0, 3, 4, 4, "x0 z0 y0 z1 y1 x1 z2 x5^y2^z6 x2^y5^z5 x4^y4^z3 x3^y3^z4"},
    {true, 21, 2, 0, 3, 4, 3, "x0 y0 z0 y1 x1 z1 x5^y2^z5 x2^y5^z4 x4^y4^z2 x3^y3^z3"},
    {true, 21, 3, 0, 3, 3, 3, "x0 z0 y0 x1 z1 x5^y1^z5 x2^y4^z4 x4^y3^z2 x3^y2^z3"},
    {true, 21, 4, 0, 2, 3, 3, "z0 y0 x0 z1 x4^y1^z5 x1^y4^z4 x3^y3^z2 x2^y2^z3"},
    {true, 24, 0, 0, 8, 8, 0, "x0 y0 x1 y1 x2 y2 x3 y4 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y6 x6 y7 x7"},
    {true, 24, 1, 0, 8, 7, 0, "x0 y0 x1 y1 x2 y2 x3 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y4 x6 y6 x7"},
    {true, 24, 2, 0, 7, 7, 0, "x0 y0 x1 y1 x2 y2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y6 x6"},
    {true, 24, 3, 0, 7, 6, 0, "x0 y0 x1 y1 x2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y2 x3 y4 x6"},
    {true, 25, 0, 0, 6, 5, 5, "x0 x1 z0 y0 z1 y1 x2 z2 x6^y2^z6 x3^y5^z5 x5^y4^z3 x4^y3^z4 x4 z4 y4 x5"},
    {true, 25, 1, 0, 5, 5, 5, "x0 z0 y0 z1 y1 x1 z2 x5^y2^z6 x2^y5^z5 x4^y4^z3 x3^y3^z4 x3 z4 y4 x4"},
    {true, 25, 2, 0, 5, 5, 4, "x0 y0 z0 y1 x1 z1 x5^y2^z5 x2^y5^z4 x4^y4^z2 x3^y3^z3 x3 z3 y4 x4"},
    {true, 25, 3, 0, 5, 4, 4, "x0 z0 y0 x1 z1 x5^y1^z5 x2^y4^z4 x4^y3^z2 x3^y2^z3 x3 z3 y3 x4"},
    {true, 25, 4, 0, 4, 4, 4, "z0 y0 x0 z1 x4^y1^z5 x1^y4^z4 x3^y3^z2 x2^y2^z3 x2 z3 y3 x3"},
    {true, 26, 0, 0, 6, 5, 5, "x0 x1 z0 y0 y1 z1 x2 z2 x3^y3 x4^y4 x6^y2^y5 x5^y6 z3 y3 x4 z4"},
    {true, 26, 1, 0, 5, 5, 5, "x0 z0 y0 x1 z1 y1 z2 x3^y3 x4^y4 x6^y5^z3 x5^y2^y6 x2 z4 y3 x4"},
    {true, 26, 2, 0, 5, 5, 4, "x0 y0 x1 z0 y1 z1 x3^y3 x4^y4 x6^y5^z2 x5^y2^y6 x2 z3 y3 x4"},
    {true, 26, 3, 0, 5, 4, 4, "x0 y0 z0 x1 z1 x3^y3 x4^y4 x6^y5^z2 x5^y1^y6 x2 z3 y2 x3"},
    {true, 26, 4, 0, 4, 4, 4, "x0 z0 y0 z1 x3^y3 x1^x4^y4 x6^y5^z2 x5^y1^y6 x2 z3 y2 x3"},
    {true, 27, 0, 0, 8, 8, 0, "x0 x1 x2 y1 y0 y2 x3 y4 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y6 x6 y7 x7"},
    {true, 27, 1, 0, 8, 7, 0, "x0 x1 x2 y0 y1 y2 x3 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y4 x6 y6 x7"},
    {true, 27, 2, 0, 7, 7, 0, "x0 x1 y0 y1 y2 x2 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y3 x4 y6 x6"},
    {true, 27, 3, 0, 7, 6, 0, "x0 y0 x1 x2 y1 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y2 x3 y4 x6"},
    {true, 27, 4, 0, 6, 6, 0, "x0 y0 x1 y1 x3^y3^z3 x4^y4^z2 x6^y5^z1 x5^y6^z0 y2 x2 y3 x4"},
});

void addCoordinateBit(std::span<std::uint16_t> steps, std::uint32_t coordinateBit, std::uint32_t offsetBit) {
    for (std::size_t value = 0; value < steps.size(); ++value) {
        if (((value >> coordinateBit) & 1u) != 0) steps[value] = static_cast<std::uint16_t>(steps[value] ^ (1u << offsetBit));
    }
}

SwizzleEquation expand(const EquationText& text) {
    SwizzleEquation equation;
    equation.blockWidthLog2 = text.blockWidthLog2;
    equation.blockHeightLog2 = text.blockHeightLog2;
    equation.blockDepthLog2 = text.blockDepthLog2;
    std::uint32_t offsetBit = text.elementBytesLog2;
    for (std::size_t at = 0; at < text.offsetBits.size(); ++at) {
        const char symbol = text.offsetBits[at];
        if (symbol == ' ') ++offsetBit;
        if (symbol == ' ' || symbol == '^') continue;
        const auto coordinateBit = static_cast<std::uint32_t>(text.offsetBits[++at] - '0');
        const auto steps = symbol == 'x' ? std::span<std::uint16_t>(equation.columns) : symbol == 'y' ? std::span<std::uint16_t>(equation.rows) : symbol == 'z' ? std::span<std::uint16_t>(equation.slices) : std::span<std::uint16_t>(equation.samples);
        addCoordinateBit(steps, coordinateBit, offsetBit);
    }
    equation.blockBytesLog2 = offsetBit + 1u;
    return equation;
}

}

const SwizzleEquation* FindSwizzleEquation(bool volume, std::uint32_t mode, std::uint32_t elementBytesLog2, std::uint32_t samplesLog2) {
    static const auto expanded = [] {
        std::vector<SwizzleEquation> result;
        result.reserve(Equations.size());
        for (const auto& text : Equations) result.push_back(expand(text));
        return result;
    }();
    const auto found = std::find_if(Equations.begin(), Equations.end(), [&](const EquationText& text) { return text.volume == volume && text.mode == mode && text.elementBytesLog2 == elementBytesLog2 && text.samplesLog2 == samplesLog2; });
    return found == Equations.end() ? nullptr : &expanded[static_cast<std::size_t>(found - Equations.begin())];
}

}
