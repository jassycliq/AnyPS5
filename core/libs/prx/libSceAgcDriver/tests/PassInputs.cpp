#include "../tools/PassInputWriter.hpp"
#include "../tools/PassInputs.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace AgcDriver;
using ShaderRecompiler::DescriptorRole;
using ShaderRecompiler::ShaderStage;

constexpr std::uint64_t PixelHash = 0x0123456789abcdefull;

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<std::uint32_t> countingFrom(std::uint32_t first, std::size_t words) {
    std::vector<std::uint32_t> result(words);
    for (std::size_t word = 0; word < words; ++word) result[word] = first + static_cast<std::uint32_t>(word);
    return result;
}

ShaderRecompiler::DescriptorBinding bindingOf(DescriptorRole role, std::uint32_t count, std::vector<std::uint32_t> words) {
    ShaderRecompiler::DescriptorBinding binding{};
    binding.role = role;
    binding.count = count;
    binding.guestDescriptor = std::move(words);
    return binding;
}

template <std::size_t Count>
bool counts(const std::array<std::uint32_t, Count>& words, std::uint32_t first) {
    const auto expected = countingFrom(first, Count);
    return std::equal(words.begin(), words.end(), expected.begin());
}

ShaderRecompiler::RecompileResult pixelProgram() {
    ShaderRecompiler::RecompileResult program;
    auto buffers = bindingOf(DescriptorRole::GuestBuffers, 3, countingFrom(0x100, 12));
    for (const bool read : {true, false}) buffers.bufferRead.push_back(read);
    for (const bool written : {false, true}) buffers.bufferWritten.push_back(written);
    for (const bool atomic : {false, true}) buffers.bufferAtomic.push_back(atomic);
    buffers.bufferReadBound = {64, 0};
    buffers.bufferReadExtent = {16};
    auto images = bindingOf(DescriptorRole::GuestImages, 2, countingFrom(0x200, 16));
    for (const bool written : {false, true}) images.imageWritten.push_back(written);
    program.bindings = {buffers, images, bindingOf(DescriptorRole::GuestSamplers, 1, countingFrom(0x300, 4)), bindingOf(DescriptorRole::ImageTable, 2, countingFrom(0x400, 16)), bindingOf(DescriptorRole::SamplerTable, 1, countingFrom(0x500, 4)),
        bindingOf(DescriptorRole::FlattenedSrt, 1, {0x3f800000u, 0u, 0x7fc00000u}), bindingOf(DescriptorRole::BdaPagetable, 1, {}), bindingOf(DescriptorRole::Gds, 1, {})};
    program.bdaWrites = true;
    program.shaderDataUserWords = {3, 5};
    program.pushConstants.resize(3 * sizeof(std::uint32_t));
    const std::array<std::uint32_t, 3> data{0x11u, 0x22u, 0x33u};
    std::memcpy(program.pushConstants.data(), data.data(), program.pushConstants.size());
    program.bindlessTables.push_back({0x7000000000ull, 512, 32, {}, 8});
    return program;
}

void testRoundTrip(const std::filesystem::path& directory) {
    const auto path = directory / "inputs.jsonl";
    const auto pixel = pixelProgram();
    ShaderRecompiler::RecompileResult vertex;
    vertex.vertexAttributes.push_back({7, 3, {{1u, 2u, 3u, 4u}}, 1});
    auto userWords = bindingOf(DescriptorRole::ShaderData, 1, {0x44u});
    vertex.bindings = {userWords};
    vertex.shaderDataUserWords = {9};
    std::vector<ShaderRecompiler::RegisteredImageView> views(1);
    std::ranges::copy(countingFrom(0x600, 8), views[0].effective.dwords.begin());
    views[0].address = 0x123456789ull;
    const std::array<Graphics::CompiledShader, 2> stages{Graphics::CompiledShader{ShaderStage::Vertex, &vertex, 0}, Graphics::CompiledShader{ShaderStage::Fragment, &pixel, 0, &views}};
    const std::array<std::byte, 64> memory{};
    const std::array<Graphics::GuestMemorySnapshot, 4> walked{Graphics::GuestMemorySnapshot{0x2000, std::span(memory).first(16)}, Graphics::GuestMemorySnapshot{0x1000, std::span(memory).first(16)}, Graphics::GuestMemorySnapshot{0x1008, std::span(memory).first(24)},
        Graphics::GuestMemorySnapshot{0x3000, {}}};
    Pm4::DrawParameters draw{0x9000, 36, 2, 4, 0};
    draw.firstVertex = 5;
    draw.firstInstance = 6;
    auto records = draw;
    records.indexed = false;
    records.indirect.emplace();
    records.indirect->arguments = 0xa000;
    records.indirect->recordBytes = 16;
    records.indirect->stride = 20;
    records.indirect->count = 3;
    records.indirect->countIndirect = true;
    records.indirect->countAddress = 0xb000;
    {
        PassInputWriter writer(path);
        const ProgramHashes programs{{"vertex", std::nullopt}, {"pixel", PixelHash}};
        writer.Write("0.0.4", 12, programs, {stages, walked, &draw});
        writer.Write("0.0.4", 20, programs, {stages, walked, &records});
        const Graphics::CompiledShader compute{ShaderStage::Compute, &pixel, 0};
        for (int round = 0; round < 3; ++round) writer.Write("32.1.0", 0, {{"compute", 0xfeull}}, {std::span(&compute, 1), {}, nullptr});
        writer.Finish();
    }

    std::ifstream file(path);
    std::size_t lines = 0;
    for (std::string line; std::getline(file, line);) ++lines;
    check(lines == 8, "the file holds " + std::to_string(lines) + " lines, expected two tables, three sets and three works");

    const PassInputs inputs(path);
    check(inputs.Work().size() == 3 && inputs.Of("0.0.4").size() == 2 && inputs.Of("32.1.0").size() == 1 && inputs.Of("0.0.0").empty(), "the works are not listed under their passes, or a repeated round was written again");
    const auto& first = inputs.Of("0.0.4")[0];
    const auto& second = inputs.Of("0.0.4")[1];
    check(first.offset == 12 && second.offset == 20 && first.sets.size() == 2 && first.sets == second.sets, "two draws with the same bindings do not share their sets");
    check(first.programs == std::vector<std::pair<std::string, std::string>>{{"vertex", "unregistered"}, {"pixel", "0123456789abcdef"}}, "the works do not name their programs");
    check(first.walked == std::vector<std::pair<std::uint64_t, std::uint64_t>>{{0x1000, 32}, {0x2000, 16}}, "the walked memory is not merged and sorted");
    check(first.index && first.index->address == 0x9000 && first.index->count == 36 && first.index->size == 2 && !first.indirect, "the index range is wrong");
    check(first.draw && first.draw->count == 36 && first.draw->instances == 4 && first.draw->first == 5 && first.draw->firstInstance == 6, "the draw's amounts are wrong");
    check(!second.index && second.indirect && second.indirect->address == 0xa000 && second.indirect->recordBytes == 16 && second.indirect->stride == 20 && second.indirect->count == 3 && second.indirect->countAddress == 0xb000, "the indirect records are wrong");

    const auto& front = *first.sets[0];
    check(front.stage == "vertex" && front.vertices.size() == 1 && front.vertices[0].words == std::array<std::uint32_t, 4>{1, 2, 3, 4} && front.vertices[0].location == 7 && front.vertices[0].fetchIndex == 1, "the vertex buffer is wrong");
    check(front.userData == std::vector<std::pair<std::uint32_t, std::uint32_t>>{{9, 0x44}} && !front.raw.read, "the user data of the shader data buffer is wrong");
    const auto& back = *first.sets[1];
    check(back.stage == "pixel" && back.buffers.size() == 3 && back.images.size() == 2 && back.samplers.size() == 1, "the pixel stage's resources are incomplete");
    const auto is = [](const ElementAccess& access, bool read, bool written, bool atomic) { return access.read == read && access.written == written && access.atomic == atomic; };
    check(counts(back.buffers[0].words, 0x100) && is(back.buffers[0].access, true, false, false) && back.buffers[0].readBound == 64 && back.buffers[0].readExtent == 16, "the read buffer is wrong");
    check(counts(back.buffers[1].words, 0x104) && is(back.buffers[1].access, false, true, true) && back.buffers[1].readBound == 0 && back.buffers[1].readExtent == 0, "the updated buffer is wrong");
    check(is(back.buffers[2].access, false, true, false), "a buffer that the translator did not classify is not listed as written");
    check(counts(back.images[0].words, 0x200) && is(back.images[0].access, true, false, false) && counts(back.images[1].words, 0x208) && is(back.images[1].access, false, true, false), "the images are wrong");
    check(counts(back.samplers[0], 0x300), "the sampler is wrong");
    check(back.tables.size() == 2 && inputs.Images(back.tables[0]) != nullptr && inputs.Images(back.tables[0])->size() == 2 && counts(inputs.Images(back.tables[0])->at(1), 0x408) && inputs.Images("0") == nullptr, "the image table is wrong");
    check(back.heapTables.size() == 1 && back.heapTables[0].base == 0x7000000000ull && back.heapTables[0].records == 512 && back.heapTables[0].stride == 32 && back.heapTables[0].dwords == 8, "the heap table is wrong");
    check(back.registered.size() == 1 && counts(back.registered[0].words, 0x600) && back.registered[0].descriptorAddress == 0x123456789ull, "the registered image is wrong");
    check(back.constants == std::vector<std::uint32_t>{0x3f800000u, 0u, 0x7fc00000u}, "the constants are wrong");
    check(back.userData == std::vector<std::pair<std::uint32_t, std::uint32_t>>{{3, 0x11}, {5, 0x22}}, "the user data of the push constants is wrong");
    check(is(back.raw, true, true, false), "the use of raw addresses is wrong");
    check(inputs.Of("32.1.0")[0].sets.at(0)->stage == "compute" && !inputs.Of("32.1.0")[0].draw, "the dispatch is wrong");
}

void testRefusals(const std::filesystem::path& directory) {
    const auto refused = [&](const std::string& text, const std::string& reason) {
        const auto path = directory / "refused.jsonl";
        std::ofstream(path, std::ios::trunc) << text;
        try {
            const PassInputs inputs(path);
        } catch (const std::exception& error) {
            check(std::string(error.what()).find(reason) != std::string::npos, std::string("the wrong reason was given: ") + error.what());
            return;
        }
        throw std::runtime_error("a damaged file was accepted: " + text);
    };
    refused("{\"pass\":\"0.0.0\",\"offset\":0,\"programs\":{},\"sets\":[\"00\"]}\n", "line 1: the work names a set that no earlier line holds");
    refused("{\"set\":\"00\",\"stage\":\"compute\",\"images\":[[1,2,3,4,5,6,7,4294967296,1]]}\n", "more than 32 bits");
    const std::string one = "{\"pass\":\"0.0.0\",\"offset\":0,\"programs\":{}}\n";
    refused(one + "{\"pass\":\"0.0.4\",\"offset\":4,\"programs\":{}}\n" + one, "line 3: the work of pass 0.0.0 is not listed in one piece");

    ShaderRecompiler::RecompileResult broken;
    broken.bindings = {bindingOf(DescriptorRole::GuestImages, 2, countingFrom(0, 8))};
    const Graphics::CompiledShader compute{ShaderStage::Compute, &broken, 0};
    PassInputWriter writer(directory / "broken.jsonl");
    try {
        writer.Write("0.0.0", 0, {}, {std::span(&compute, 1), {}, nullptr});
    } catch (const std::exception& error) {
        check(std::string(error.what()).find("shorter than its count") != std::string::npos, std::string("the wrong reason was given: ") + error.what());
        return;
    }
    throw std::runtime_error("a binding without its last descriptor was accepted");
}

}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::filesystem::path directory(argv[1]);
    std::filesystem::create_directories(directory);
    const std::vector<std::pair<const char*, std::function<void()>>> tests{{"round trip", [&] { testRoundTrip(directory); }}, {"refusals", [&] { testRefusals(directory); }}};
    int failures = 0;
    for (const auto& [name, test] : tests) {
        try {
            test();
        } catch (const std::exception& error) {
            std::fprintf(stderr, "FAILED: %s: %s\n", name, error.what());
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
