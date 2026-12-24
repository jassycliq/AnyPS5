#include "VulkanTestDevice.hpp"
#include "SceShaders.hpp"
#include "prx/libSceAgc/Shader/include/ShaderRelocation.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/Retranslate.hpp"
#include "prx/libSceAgcDriver/Execution/include/TranslationRecorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TranslationRequestStore.hpp"
#include "ShaderDiskCache.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using AgcDriver::DriverDetail::ShaderSnapshot;
namespace Store = AgcDriver::Graphics::TranslationStore;
namespace Recorder = AgcDriver::TranslationRecorder;

void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<typename TAction>
void ExpectFailure(TAction action, const char* expected) {
    try { action(); }
    catch (const std::exception& error) {
        Require(std::string(error.what()).find(expected) != std::string::npos, error.what());
        return;
    }
    throw std::runtime_error(std::string("a malformed shader image was accepted: expected ") + expected);
}

// A synthetic compute program: v_mov_b32 v0, 1.0 then s_endpgm, entered one block in.
alignas(256) const std::array<std::uint32_t, 128> ComputeCode = [] {
    std::array<std::uint32_t, 128> code{};
    code.fill(0xbf810000u);
    code[64] = 0x7e0002f2u;
    code[65] = 0xbf810000u;
    return code;
}();
constexpr std::uint32_t EntryOffset = 256;

// A stored compute header as a shader binary carries it: every pointer self-relative, no code.
struct ComputeImage {
    Shader shader{};
    std::array<ShaderRegister, 7> registers{};
    ShaderSpecialRegs specials{};
    ShaderUserData users{};
    std::array<ShaderSharp, 2> sharps{};
    std::array<std::uint16_t, 2> direct{};
};

template<typename T, typename TTarget>
void SetRelative(T*& field, const TTarget& target) {
    const auto relative = reinterpret_cast<std::uintptr_t>(&target) - reinterpret_cast<std::uintptr_t>(&field);
    std::memcpy(&field, &relative, sizeof(relative));
}

ComputeImage StoredCompute() {
    ComputeImage image;
    image.shader.file_header = 0x34333231u;
    image.shader.version = 0x18;
    image.shader.header_size = sizeof(ComputeImage);
    image.shader.shader_size = sizeof(ComputeCode);
    image.shader.type = 0;
    image.registers = {{{0x20c, EntryOffset >> 8u}, {0x20d, 0}, {0x207, 64}, {0x208, 1}, {0x209, 1}, {0x212, 0}, {0x213, 2u << 1u}}};
    image.shader.num_sh_registers = image.registers.size();
    image.specials.dispatch_modifier = 0x8000;
    image.users.sharp_resource_count[0] = image.sharps.size();
    image.users.direct_resource_count = image.direct.size();
    image.sharps = {{{0, 0}, {4, 1}}};
    image.direct = {2, 3};
    SetRelative(image.shader.sh_registers, image.registers);
    SetRelative(image.shader.specials, image.specials);
    SetRelative(image.shader.user_data, image.users);
    SetRelative(image.users.sharp_resource_offset[0], image.sharps);
    SetRelative(image.users.direct_resource_offset, image.direct);
    return image;
}

std::vector<std::byte> ImageBytes(const ComputeImage& image) {
    std::vector<std::byte> bytes(sizeof(ComputeImage) + sizeof(ComputeCode));
    std::memcpy(bytes.data(), &image, sizeof(ComputeImage));
    std::memcpy(bytes.data() + sizeof(ComputeImage), ComputeCode.data(), sizeof(ComputeCode));
    return bytes;
}

std::uint64_t ProgramAddress(std::uint32_t low, std::uint32_t high) {
    return (static_cast<std::uint64_t>(low) << 8u) | (static_cast<std::uint64_t>(high & 0xffu) << 40u);
}

// A snapshot's header with every pointer made an offset from the header and the program address an
// offset from the code, so a header placed anywhere compares equal to the same header placed
// elsewhere.
std::vector<std::byte> Unplaced(const ShaderSnapshot& snapshot) {
    auto bytes = snapshot.header;
    Shader header;
    std::memcpy(&header, bytes.data(), sizeof(Shader));
    const auto offset = [&](auto*& field) {
        const auto address = reinterpret_cast<std::uintptr_t>(field);
        field = reinterpret_cast<std::remove_reference_t<decltype(field)>>(address == 0 ? 0 : address - snapshot.headerAddress);
    };
    if (header.sh_registers != nullptr) {
        const auto at = reinterpret_cast<std::uintptr_t>(header.sh_registers) - snapshot.headerAddress;
        std::vector<ShaderRegister> registers(header.num_sh_registers);
        std::memcpy(registers.data(), bytes.data() + at, registers.size() * sizeof(ShaderRegister));
        for (std::size_t i = 0; i + 1 < registers.size(); ++i) {
            if (registers[i].offset != 0x20c || registers[i + 1].offset != 0x20d) continue;
            const auto entry = ProgramAddress(registers[i].value, registers[i + 1].value) - snapshot.codeAddress;
            registers[i].value = static_cast<std::uint32_t>(entry >> 8u);
            registers[i + 1].value = (registers[i + 1].value & ~0xffu) | static_cast<std::uint32_t>((entry >> 40u) & 0xffu);
        }
        std::memcpy(bytes.data() + at, registers.data(), registers.size() * sizeof(ShaderRegister));
    }
    if (header.user_data != nullptr) {
        const auto at = reinterpret_cast<std::uintptr_t>(header.user_data) - snapshot.headerAddress;
        ShaderUserData users;
        std::memcpy(&users, bytes.data() + at, sizeof(users));
        offset(users.direct_resource_offset);
        for (auto*& sharps : users.sharp_resource_offset) offset(sharps);
        std::memcpy(bytes.data() + at, &users, sizeof(users));
    }
    offset(header.cx_registers);
    offset(header.sh_registers);
    offset(header.user_data);
    offset(header.specials);
    offset(header.input_semantics);
    offset(header.output_semantics);
    header.code = nullptr;
    std::memcpy(bytes.data(), &header, sizeof(Shader));
    return bytes;
}

// The registered shader registers with the program address made an offset from the code.
std::vector<std::pair<std::uint32_t, std::uint32_t>> UnplacedRegisters(const ShaderSnapshot& snapshot) {
    const auto& state = *snapshot.registeredState;
    const auto entry = ProgramAddress(state.shader.at(0x20c), state.shader.at(0x20d)) - snapshot.codeAddress;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> registers(state.shader.begin(), state.shader.end());
    for (auto& [offset, value] : registers) {
        if (offset == 0x20c) value = static_cast<std::uint32_t>(entry >> 8u);
        if (offset == 0x20d) value = (value & ~0xffu) | static_cast<std::uint32_t>((entry >> 40u) & 0xffu);
    }
    return registers;
}

std::shared_ptr<const ShaderSnapshot> RegisterPlaced(ComputeImage& placed) {
    Require(RelocateShader(&placed.shader, ComputeCode.data()) == 0, "the synthetic compute header could not be placed");
    AgcDriverRegisterShader_nid_postfix(&placed.shader);
    const auto registry = AgcDriver::DriverDetail::Driver::Get().RegisteredShaders();
    Require(registry != nullptr, "registering the synthetic compute header published no registry");
    auto registered = AgcDriver::DriverDetail::RegisteredHeader(*registry, &placed.shader);
    Require(registered != nullptr && registered->registeredState != nullptr, "the synthetic compute header was not registered");
    return registered;
}

void SnapshotMatchesRegistration() {
    const auto stored = StoredCompute();
    const auto bytes = ImageBytes(stored);
    const auto image = AgcDriver::DriverDetail::SnapshotOfShaderImage(bytes);
    auto placed = stored;
    const auto registered = RegisterPlaced(placed);

    Require(image.codeAddress % 256u == 0 && image.codeAddress != registered->codeAddress, "the image was not placed at its own aligned host code address");
    Require(image.type == registered->type && image.code == registered->code, "the image snapshot's type or code differ from the registered shader's");
    Require(Unplaced(image) == Unplaced(*registered), "the image snapshot's header differs from the registered header");
    Require(image.registeredState != nullptr, "the image snapshot carries no registered state");
    const auto& state = *image.registeredState;
    Require(ProgramAddress(state.shader.at(0x20c), state.shader.at(0x20d)) == image.codeAddress + EntryOffset, "the image's program address does not enter its placed code at the stored entry");
    Require(UnplacedRegisters(image) == UnplacedRegisters(*registered), "the image's shader registers differ from the registered shader's");
    Require(state.context == registered->registeredState->context && state.userConfig == registered->registeredState->userConfig, "the image's context or user config registers differ from the registered shader's");
}

// Registers the synthetic compute header with translations recorded into `store`.
int RecordRegistration(const std::filesystem::path& store) {
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    Recorder::StartForTest(store);
    auto placed = StoredCompute();
    static_cast<void>(RegisterPlaced(placed));
    AgcDriver::DriverDetail::AwaitRegistrationPreparation();
    ShaderRecompiler::ShaderDiskCache::Flush();
    Recorder::Flush();
    const auto totals = Recorder::Totals();
    Require(totals.roundTripRefusals == 0u && totals.errors == 0u, "the registration's translations were not recorded");
    AgcDriverShutdown_nid_postfix();
    return 0;
}

std::set<Store::RequestId> IdsOf(const AgcDriver::DriverDetail::RegistrationRequests& planned) {
    std::set<Store::RequestId> ids;
    for (const auto& request : planned.requests) {
        std::vector<std::byte> key;
        ShaderRecompiler::ShaderDiskCache::BuildKey(request, ShaderRecompiler::HostSubgroupSizeOf(request), key);
        ids.insert(Store::RequestIdOf(key));
    }
    return ids;
}

// Plans the image's registration without the title: its requests must be the ones the
// registration recorded, and translating them must hit the entries the registration stored for
// its own code address.
int CheckImageRequests(const std::filesystem::path& store) {
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    const auto image = AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(StoredCompute()));
    const auto planned = AgcDriver::DriverDetail::PlanRegistrationRequests(image, *device);
    Require(planned.refusal.empty() && planned.requests.size() == 2u && planned.owner != nullptr, ("the image's registration was not planned: " + planned.refusal).c_str());
    Require(planned.requests.front().context.compute.has_value() && planned.requests.back().context.compute->partialThreads == std::array<std::uint32_t, 3>{1, 1, 1}, "the image's second request is not the partial-workgroup variant");
    const auto ids = IdsOf(planned);
    std::set<Store::RequestId> recorded;
    for (const auto& record : Store::Read(store, Store::ReadMode::Full).requests) {
        // The registration also prepares the driver's null pixel program; only compute is the image's.
        if (record.origin == Store::Origin::Recorded && record.stage == static_cast<std::uint32_t>(ShaderRecompiler::ShaderStage::Compute)) recorded.insert(record.id);
    }
    Require(ids.size() == 2u && ids == recorded, "the image's request ids are not the ids its registration recorded");

    Recorder::StartForTest(store);
    for (const auto& request : planned.requests) static_cast<void>(ShaderRecompiler::PrepareShader(request));
    Recorder::Flush();
    const auto contents = Store::Read(store, Store::ReadMode::Full);
    for (const auto& id : ids) {
        Require(std::ranges::any_of(contents.seen, [&](const Store::SeenRecord& seen) { return seen.id == id && seen.hit; }), "an image request missed the entry its registration stored at another code address");
    }
    std::cout << "image requests match the recorded registration and hit its entries\n";
    return 0;
}

void WriteFile(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    Require(static_cast<bool>(file), "cannot write a test image file");
}

// Imports a folder holding the image, a truncated image and an unrelated file: the registration's
// store already holds both requests, a fresh store gets them once, as imported-image records, and
// verifying the folder against the registration's store compares equal entries.
int CheckImageImport(const std::filesystem::path& store) {
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    const auto folder = store.parent_path() / "images";
    const auto bytes = ImageBytes(StoredCompute());
    WriteFile(folder / "nested" / "compute.bin", bytes);
    auto truncated = bytes;
    truncated.pop_back();
    WriteFile(folder / "truncated.bin", truncated);
    const std::array<std::byte, 16> unrelated{};
    WriteFile(folder / "unrelated.bin", unrelated);
    const auto planned = AgcDriver::DriverDetail::PlanRegistrationRequests(AgcDriver::DriverDetail::SnapshotOfShaderImage(bytes), *device);
    const auto ids = IdsOf(planned);

    const auto known = AgcDriver::Retranslate::ImportImages(*device, folder, store);
    Require(known.images == 2u && known.otherFiles == 1u && known.planned == 1u, "the image folder was not walked as two images and one other file");
    Require(known.imported == 0u && known.alreadyStored == 2u && !known.storeFailed, "requests the registration recorded were imported again");
    Require(known.refused.size() == 1u && known.refused.begin()->first.starts_with("unreadable image: ") && known.refused.begin()->second == 1u, "the truncated image was not refused as unreadable");

    const auto fresh = store.parent_path() / "fresh" / std::string(Store::FileName);
    std::filesystem::create_directories(fresh.parent_path());
    const auto first = AgcDriver::Retranslate::ImportImages(*device, folder, fresh);
    Require(first.imported == 2u && first.importedByStage[0] == 2u && first.alreadyStored == 0u && !first.storeFailed, "the image's requests were not imported into a fresh store");
    const auto again = AgcDriver::Retranslate::ImportImages(*device, folder, fresh);
    Require(again.imported == 0u && again.alreadyStored == 2u, "importing the same images twice stored their requests twice");
    std::set<Store::RequestId> imported;
    for (const auto& record : Store::Read(fresh, Store::ReadMode::Full).requests) {
        if (record.origin == Store::Origin::ImportedImage) imported.insert(record.id);
    }
    Require(imported == ids, "the fresh store's imported-image records are not the image's requests");

    // Translated at the registration's own code and plan addresses, the image's requests must give
    // the registration's entries byte for byte.
    const auto verified = AgcDriver::Retranslate::VerifyImages(*device, folder, store, 8u);
    Require(verified.images == 2u && verified.requests == 2u && verified.titleEntries == 2u, "the image's requests were not matched with the registration's recorded entries");
    Require(verified.compare.compared == 2u && verified.compare.matched == 2u && verified.compare.mismatched == 0u && verified.compare.failed == 0u, "the image's translations differ from the registration's entries");
    Require(verified.compare.planMismatched == 0u, "the image's resource plans differ from the registration's");
    std::cout << "image folder import stores the image's requests once, and they translate to the registration's entries\n";
    return 0;
}

void SetEnvironment(const char* name, const std::string& value) {
#ifdef _WIN32
    Require(_putenv_s(name, value.c_str()) == 0, "cannot set a test environment variable");
#else
    Require(setenv(name, value.c_str(), 1) == 0, "cannot set a test environment variable");
#endif
}

int RunSelf(const char* self, const char* mode, const std::filesystem::path& store) {
    auto command = "\"" + std::string(self) + "\" " + mode + " \"" + store.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    return std::system(command.c_str());
}

void MalformedImagesRefused() {
    const auto stored = StoredCompute();
    ExpectFailure([&] {
        auto bytes = ImageBytes(stored);
        bytes.pop_back();
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(bytes));
    }, "header and code sizes");
    ExpectFailure([&] {
        auto image = stored;
        image.shader.version = 0x17;
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "invalid shader header");
    ExpectFailure([&] {
        auto image = stored;
        image.shader.code = ComputeCode.data();
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "already placed");
    ExpectFailure([&] {
        auto image = stored;
        image.shader.num_sh_registers = 64;
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "outside its header");
    ExpectFailure([&] {
        auto image = stored;
        image.users.sharp_resource_count[0] = 0x4000;
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "outside its header");
    ExpectFailure([&] {
        auto image = stored;
        SetRelative(image.shader.user_data, image.direct[1]);
        static_cast<void>(AgcDriver::DriverDetail::SnapshotOfShaderImage(ImageBytes(image)));
    }, "outside its header");
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--register") return RecordRegistration(argv[2]);
        if (argc == 3 && std::string_view(argv[1]) == "--image") return CheckImageRequests(argv[2]);
        if (argc == 3 && std::string_view(argv[1]) == "--import") return CheckImageImport(argv[2]);
        if (!OpenVulkanTestDevice()) return VulkanTestSkipped;
        SnapshotMatchesRegistration();
        MalformedImagesRefused();
        AgcDriverShutdown_nid_postfix();
        const auto directory = std::filesystem::temp_directory_path() / ("aps5-shader-image-" + std::to_string(std::random_device{}()));
        std::filesystem::remove_all(directory);
        SetEnvironment("ANYPS5_NO_SHADER_CACHE", "0");
        SetEnvironment("ANYPS5_SHADER_CACHE_DIR", directory.string());
        const auto store = directory / std::string(Store::FileName);
        Require(RunSelf(argv[0], "--register", store) == 0, "the registering process failed");
        Require(RunSelf(argv[0], "--image", store) == 0, "the image process failed");
        Require(RunSelf(argv[0], "--import", store) == 0, "the image import process failed");
        std::filesystem::remove_all(directory);
        std::cout << "shader image import checked\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try {
            AgcDriverShutdown_nid_postfix();
        } catch (const std::exception& shutdownError) {
            std::cerr << shutdownError.what() << '\n';
        }
        return 1;
    }
}
