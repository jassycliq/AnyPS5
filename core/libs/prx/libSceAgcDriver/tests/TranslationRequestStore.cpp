#include "prx/libSceAgcDriver/Execution/include/TranslationRecorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TranslationRequestStore.hpp"
#include "CacheKey.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <stdlib.h>
#endif

namespace {

namespace Store = AgcDriver::Graphics::TranslationStore;
namespace Recorder = AgcDriver::TranslationRecorder;
using ShaderRecompiler::RecompileRequest;
using ShaderRecompiler::ShaderStage;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void setPathEnvironment(const char* name, const std::filesystem::path& value) {
#ifdef _WIN32
    require(_wputenv_s(std::filesystem::path(name).wstring().c_str(), value.wstring().c_str()) == 0, std::string("cannot set ") + name);
#else
    require(setenv(name, value.c_str(), 1) == 0, std::string("cannot set ") + name);
#endif
}

void setEnvironment(const char* name, const char* value) {
#ifdef _WIN32
    require(_putenv_s(name, value) == 0, std::string("cannot set ") + name);
#else
    require(setenv(name, value, 1) == 0, std::string("cannot set ") + name);
#endif
}

std::filesystem::path temporary(std::string_view what) {
    auto path = std::filesystem::temp_directory_path() / (std::string("aps5-") + std::string(what) + "-" + std::to_string(std::random_device{}()));
    std::filesystem::remove_all(path);
    return path;
}

struct Fixture {
    std::vector<std::uint32_t> code{0x7e020204u, 0xf800180fu, 0x01010101u, 0xbf810000u};
    std::array<std::uint32_t, 4> userData{0x10000000u, 0x00000000u, 0x40u, 0x00027facu};
    std::array<std::uint32_t, 4> capabilities{1u, 11u, 5347u, 4448u};
    std::array<std::string_view, 2> extensions{"SPV_KHR_physical_storage_buffer", "SPV_KHR_8bit_storage"};
    std::vector<std::uint32_t> fallbacks{0x40u, 0x80u};
    std::vector<std::uint32_t> splitState{3u, 7u};
    std::array<std::byte, 8> header{std::byte{1}, std::byte{2}};
    RecompileRequest request{};

    explicit Fixture(ShaderStage stage) {
        request.shader = {stage, 0x31000u, code, 0x30f00u, header};
        request.context.waveSize = 64;
        request.context.userData = userData;
        request.target.vulkanVersion = 0x00401000u;
        request.target.spirvVersion = 0x00010300u;
        request.target.subgroupSize = 32;
        request.target.supportedCapabilities = capabilities;
        request.target.supportedExtensions = extensions;
        request.target.bdaAbiVersion = 1u;
        request.layout.pushConstantSizeBytes = 128;
        if (stage == ShaderStage::Compute) {
            code = {0xe0700000u, 0x80000000u, 0xbf810000u};
            request.shader.code = code;
            request.context.compute = ShaderRecompiler::ShaderComputeStageInfo{{64u, 1u, 1u}, 0u, {false, false, false}, false, 1u};
            return;
        }
        request.graphics.emplace();
        request.graphics->firstUserSgpr = 6u;
        request.graphics->draw = {0x5000u, 36u, 2u, 1u};
        if (stage == ShaderStage::Fragment) {
            ShaderRecompiler::ShaderPixelStageInfo pixel{};
            pixel.inputAddr = ShaderRecompiler::PixelInputBit(ShaderRecompiler::PixelInput::PerspectiveCenter);
            pixel.hasPerspectiveCenterVgpr = true;
            pixel.targetOutputMode[0] = 9u;
            pixel.targetExportMapping.fill(0xe4u);
            pixel.depthExportEnable = true;
            pixel.depthExportMax = 0.5f;
            ShaderRecompiler::TargetMerge merge;
            merge.target = 1u;
            merge.mask = 0xf0u;
            merge.descriptor = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
            merge.blend.enabled = true;
            merge.blend.colorSource = 4u;
            merge.blend.constants = {9u, 8u, 7u, 6u};
            pixel.targetMerges = {merge};
            request.context.pixel = pixel;
            request.graphics->emulateBarycentrics = true;
        } else if (stage == ShaderStage::Vertex) {
            ShaderRecompiler::ShaderVertexStageInfo vertex{};
            vertex.resourcesNum = 2u;
            vertex.resources[0].fields = {0x10000u, 16u << 16u, 64u, (20u << 12u) | 0xfacu};
            vertex.resources[1].fields = {0x20000u, 8u << 16u, 64u, (22u << 12u) | 0xfacu};
            vertex.resourcesDst[0] = {0, 4, 0, 0u};
            vertex.resourcesDst[1] = {4, 2, 1, 1u};
            vertex.pointSize = 3.0f;
            request.context.vertex = vertex;
        } else if (stage == ShaderStage::Mesh) {
            request.graphics->mesh = ShaderRecompiler::MeshConfiguration{4u, 4u, 12u, 12u, 4u, 64u, 1024u, 0u, 4u, 3u, 5u};
            request.graphics->tessellation = ShaderRecompiler::TessellationConfiguration{3u, 3u, 1u, 2u, 2u};
            request.graphics->meshBarycentrics = ShaderRecompiler::MeshBarycentricLayout{{true, true, false, true}, {ShaderRecompiler::FragmentParameter{0, 2, true, true, true}, ShaderRecompiler::FragmentParameter{3, 3, false, false}}};
        }
        request.context.floatMode = ShaderRecompiler::ShaderFloatMode{3u, true, false, true};
        request.context.linkedCallFallbacks = fallbacks;
        request.context.splitState = splitState;
        request.context.convertedSamples = true;
    }

    [[nodiscard]] std::vector<std::byte> Key() const {
        std::vector<std::byte> key;
        ShaderRecompiler::ShaderDiskCache::BuildKey(request, ShaderRecompiler::HostSubgroupSizeOf(request), key);
        return key;
    }
};

void verifyCodec() {
    for (const auto stage : {ShaderStage::Compute, ShaderStage::Fragment, ShaderStage::Vertex, ShaderStage::Mesh}) {
        const Fixture fixture(stage);
        const auto what = "a " + std::to_string(static_cast<unsigned>(stage)) + "-stage request";
        const auto compact = Store::EncodeCompactRequest(fixture.request);
        const auto decoded = Store::DecodeCompactRequest(compact, Store::CompactCodecVersion, fixture.code, fixture.request.shader.codeAddress, fixture.request.target);
        require(decoded != nullptr, what + " does not decode");
        require(ShaderRecompiler::ShaderDiskCache::RebuildsKey(decoded->request, fixture.Key()), what + ": the decoded request does not build the disk key");
        const auto& request = decoded->request;
        require(std::ranges::equal(request.context.userData, fixture.request.context.userData) && std::ranges::equal(request.shader.header, fixture.request.shader.header) && request.shader.headerAddress == fixture.request.shader.headerAddress, what + ": user data values or the header were lost");
        require(request.context.memory.size() == 1u && request.context.memory[0].guestAddress == fixture.request.shader.codeAddress, what + ": the code is not the one memory region at its address");
        if (fixture.request.graphics) {
            require(request.graphics.has_value() && request.graphics->firstUserSgpr == 6u && request.graphics->draw.indexAddress == 0x5000u && request.graphics->draw.indexElementBytes == 2u, what + ": the graphics context lost unkeyed fields");
        }
        if (stage == ShaderStage::Fragment) {
            const auto& pixel = *request.context.pixel;
            require(pixel.targetExportMapping == fixture.request.context.pixel->targetExportMapping && pixel.targetMerges.size() == 1u && pixel.targetMerges[0].descriptor == fixture.request.context.pixel->targetMerges[0].descriptor && pixel.targetMerges[0].blend == fixture.request.context.pixel->targetMerges[0].blend, what + ": pixel fields were lost");
        }
        if (stage == ShaderStage::Vertex) require(request.context.vertex->resources[1].fields == fixture.request.context.vertex->resources[1].fields && request.context.vertex->pointSize == 3.0f, what + ": the V# words were lost");
        if (stage == ShaderStage::Mesh) require(request.graphics->meshBarycentrics == fixture.request.graphics->meshBarycentrics && request.graphics->tessellation->outputTopology == 2u && request.graphics->mesh->verticesPerPrimitive == 5u, what + ": the mesh barycentrics, tessellation or output vertex count were lost");
        require(Store::DecodeCompactRequest(compact, Store::CompactCodecVersion + 1u, fixture.code, 0x31000u, fixture.request.target) == nullptr, what + " of a newer codec decodes");
        auto unknown = compact;
        const std::array<std::byte, 6> field{std::byte{0xff}, std::byte{0x7f}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}};
        unknown.insert(unknown.end(), field.begin(), field.end());
        require(Store::DecodeCompactRequest(unknown, Store::CompactCodecVersion, fixture.code, 0x31000u, fixture.request.target) == nullptr, what + " with an unknown field decodes");
        auto cut = compact;
        cut.pop_back();
        require(Store::DecodeCompactRequest(cut, Store::CompactCodecVersion, fixture.code, 0x31000u, fixture.request.target) == nullptr, what + " cut short decodes");
    }
}

void appendRaw(const std::filesystem::path& path, std::uint32_t kind, std::span<const std::byte> payload) {
    std::vector<Store::Record> records{Store::Record{static_cast<Store::Kind>(kind), std::vector<std::byte>(payload.begin(), payload.end())}};
    require(Store::Append(path, records), "cannot append a raw record");
}

void verifyStore() {
    const auto directory = temporary("translation-store");
    std::filesystem::create_directories(directory);
    const auto path = directory / std::string(Store::FileName);
    const Fixture compute(ShaderStage::Compute);
    const Fixture fragment(ShaderStage::Fragment);
    Store::TargetRecord target;
    target.vendorId = 0x10de;
    target.deviceId = 0x2204;
    target.deviceName = "a device";
    target.driver = "617.14";
    target.sourceVersion = 0x1234u;
    target.switches = {std::byte{1}, std::byte{2}};
    target.targetId = Recorder::TargetIdOf(target);
    const auto codeId = Store::CodeIdOf(fragment.code);
    Store::RequestRecord request;
    request.id = Store::RequestIdOf(fragment.Key());
    request.sourceVersion = 0x1234u;
    request.targetId = target.targetId;
    request.code = codeId;
    request.entryAddress = 0x31000u;
    request.planAddress = 0x30000u;
    request.stage = static_cast<std::uint32_t>(ShaderStage::Fragment);
    request.compact = Store::EncodeCompactRequest(fragment.request);
    const std::vector<Store::Record> records{Store::Encode(target), Store::EncodeCode(codeId, fragment.code), Store::Encode(request), Store::Encode(Store::SeenRecord{request.id, 0x1234u, 7u, 1u, 250u, false}), Store::Encode(Store::AliasRecord{request.id, {1u, 2u}}), Store::Encode(Store::FolderRecord{0x99u, 10u, 1234, 9u, {{"no address", 1u}}})};
    require(Store::Append(path, records), "cannot append to a new store");
    auto full = Store::Read(path, Store::ReadMode::Full);
    require(full.targets.size() == 1u && full.targets[0].targetId == target.targetId && full.targets[0].deviceName == "a device" && full.targets[0].switches == target.switches, "the target record did not come back");
    require(full.requests.size() == 1u && full.requests[0].id == request.id && full.requests[0].entryAddress == 0x31000u && full.requests[0].planAddress == 0x30000u && full.requests[0].compact == request.compact, "the request record did not come back");
    require(full.seen.size() == 1u && full.seen[0].milliseconds == 250u && !full.seen[0].hit && full.aliases.size() == 1u && full.folders.size() == 1u && full.folders[0].refused.size() == 1u, "the seen, alias or folder record did not come back");
    require(full.code.contains(codeId), "the code record is not indexed");
    const auto words = Store::ReadCode(path, full.code.at(codeId), codeId);
    require(words.has_value() && *words == fragment.code, "the code record does not give its words back");
    require(!Store::ReadCode(path, full.code.at(codeId), Store::CodeIdOf(compute.code)).has_value(), "a code record gave its words to another id");
    const auto index = Store::Read(path, Store::ReadMode::Index);
    require(index.requests.size() == 1u && index.requests[0].compact.empty() && index.requests[0].id == request.id, "the index read kept the compact request or lost the id");

    // A record of a kind this build does not know is skipped, and kept by later appends.
    const std::array<std::byte, 5> later{std::byte{9}, std::byte{8}, std::byte{7}, std::byte{6}, std::byte{5}};
    appendRaw(path, 42u, later);
    require(Store::Append(path, std::vector<Store::Record>{Store::Encode(Store::SeenRecord{request.id, 0x1234u, 8u, 1u, 10u, true})}), "cannot append after an unknown record");
    full = Store::Read(path, Store::ReadMode::Full);
    require(full.unknownRecords == 1u && full.seen.size() == 2u, "a record of an unknown kind was not skipped and kept");

    // A torn tail is cut by the next append; the records before it stay.
    const auto size = std::filesystem::file_size(path);
    require(Store::Append(path, std::vector<Store::Record>{Store::Encode(Store::SeenRecord{request.id, 0x1234u, 9u, 1u, 11u, true})}), "cannot append the record to tear");
    std::filesystem::resize_file(path, size + 20u);
    require(Store::Read(path, Store::ReadMode::Full).seen.size() == 2u, "a torn record was read");
    {
        // Another process's view: the store changed under this one.
        std::ofstream touch(path, std::ios::binary | std::ios::app);
        touch.write("x", 1);
    }
    require(Store::Append(path, std::vector<Store::Record>{Store::Encode(Store::SeenRecord{request.id, 0x1234u, 10u, 1u, 12u, true})}), "cannot append after a torn tail");
    full = Store::Read(path, Store::ReadMode::Full);
    require(full.seen.size() == 3u && full.requests.size() == 1u && full.validBytes == std::filesystem::file_size(path), "a torn tail was not cut or the records before it were lost");

    // Appends from several threads all land.
    std::vector<std::thread> threads;
    for (std::uint64_t thread = 0; thread < 4u; ++thread) {
        threads.emplace_back([&, thread] {
            for (std::uint64_t record = 0; record < 25u; ++record) static_cast<void>(Store::Append(path, std::vector<Store::Record>{Store::Encode(Store::SeenRecord{request.id, 0x1234u, thread, record, 0u, true})}));
        });
    }
    for (auto& thread : threads) thread.join();
    require(Store::Read(path, Store::ReadMode::Index).seen.size() == 103u, "concurrent appends were lost");

    // A file that is not a store is never appended to.
    const auto other = directory / "not-a-store";
    {
        std::ofstream file(other, std::ios::binary);
        file << "this is not a translation request store, and it is long enough to have a header";
    }
    require(!Store::Append(other, records), "a file that is not a store was appended to");
    std::filesystem::remove_all(directory);
}

int runRecord(const std::filesystem::path& store, bool second) {
    Recorder::StartForTest(store);
    const Fixture compute(ShaderStage::Compute);
    static_cast<void>(ShaderRecompiler::Recompile(compute.request));
    Recorder::Flush();
    const auto totals = Recorder::Totals();
    const auto contents = Store::Read(store, Store::ReadMode::Full);
    const auto id = Store::RequestIdOf(compute.Key());
    const auto requests = std::ranges::count_if(contents.requests, [&](const Store::RequestRecord& record) { return record.id == id; });
    require(totals.roundTripRefusals == 0u && totals.errors == 0u, "the recorder refused or failed to record the compute request");
    if (!second) {
        require(requests == 1 && totals.requests == 1u, "a stored variant was not recorded once (" + std::to_string(requests) + " records)");
        const auto& record = *std::ranges::find_if(contents.requests, [&](const Store::RequestRecord& found) { return found.id == id; });
        require(record.origin == Store::Origin::Recorded && record.entryAddress == compute.request.shader.codeAddress && record.planAddress == compute.request.shader.codeAddress && record.expectedEntryBytes != 0u, "the recorded request lost its addresses or size");
        require(contents.code.contains(record.code), "the recorded request's code was not stored");
        require(std::ranges::count_if(contents.seen, [&](const Store::SeenRecord& seen) { return seen.id == id && !seen.hit; }) == 1, "the miss was not noted");
        const auto decoded = Store::DecodeCompactRequest(record.compact, record.codecVersion, *Store::ReadCode(store, contents.code.at(record.code), record.code), record.entryAddress, compute.request.target);
        require(decoded != nullptr && ShaderRecompiler::ShaderDiskCache::RebuildsKey(decoded->request, compute.Key()), "the recorded request does not rebuild its key");
    } else {
        require(requests == 1 && totals.requests == 0u, "a hit on a recorded request recorded it again");
        require(std::ranges::count_if(contents.seen, [&](const Store::SeenRecord& seen) { return seen.id == id && seen.hit; }) == 1, "the hit was not noted");
    }
    std::cout << (second ? "a hit on a recorded request is only noted\n" : "a stored variant is recorded once with its addresses\n");
    return 0;
}

int RunSelf(const char* self, const char* mode, const std::filesystem::path& store) {
    auto command = "\"" + std::string(self) + "\" " + mode + " \"" + store.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    return std::system(command.c_str());
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 3 && (std::string_view(argv[1]) == "--record" || std::string_view(argv[1]) == "--record-hit")) return runRecord(argv[2], std::string_view(argv[1]) == "--record-hit");
        verifyCodec();
        verifyStore();
        const auto directory = temporary("translation-record");
        setEnvironment("ANYPS5_NO_SHADER_CACHE", "0");
        setPathEnvironment("ANYPS5_SHADER_CACHE_DIR", directory);
        const auto store = directory / std::string(Store::FileName);
        require(RunSelf(argv[0], "--record", store) == 0, "the recording process failed");
        require(RunSelf(argv[0], "--record-hit", store) == 0, "the second recording process failed");
        std::filesystem::remove_all(directory);
        std::cout << "translation request store, compact requests and recorder tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
