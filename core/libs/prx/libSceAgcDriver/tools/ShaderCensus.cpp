#include "CapturedMemory.hpp"
#include "SceShaders.hpp"
#include "ShaderReference/Instruction.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

using AgcDriver::CapturedMemory;
using AgcDriver::ContentHash;
using AgcDriver::FrameCallKind;
using AgcDriver::FrameCaptureReader;
using AgcDriver::FrameMemoryChunk;
using AgcDriver::FrameMemoryKind;

constexpr const char* Usage = "usage: agc_shader_census [--out <file>] <capture directory | program .bin>...\n";

struct ProgramHeader {
    std::uint32_t type = 0;
    std::uint32_t scratchDwords = 0;
    std::uint32_t embeddedQuadDwords = 0;
    std::uint32_t target = 0;
    std::uint32_t inputs = 0;
    std::uint32_t outputs = 0;
    std::vector<ShaderRegister> shaderRegisters;
    std::vector<ShaderRegister> contextRegisters;
    std::optional<ShaderSpecialRegs> specials;
    std::optional<ShaderUserData> userData;
};

struct Program {
    std::vector<std::uint32_t> code;
    std::uint64_t bytes = 0;
    std::uint64_t registrations = 0;
    std::uint64_t inWindow = 0;
    std::optional<ProgramHeader> header;
};

using Programs = std::map<std::uint64_t, Program>;

struct Totals {
    std::uint64_t registrations = 0;
    std::uint64_t unreadable = 0;
};

std::vector<std::uint32_t> words(std::span<const std::byte> bytes) {
    std::vector<std::uint32_t> result(bytes.size() / sizeof(std::uint32_t));
    if (!result.empty()) std::memcpy(result.data(), bytes.data(), result.size() * sizeof(std::uint32_t));
    return result;
}

std::uint64_t guestAddress(const volatile void* pointer) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

template<typename T>
std::vector<T> readArray(CapturedMemory& memory, std::uint64_t address, std::size_t count) {
    std::vector<T> result;
    if (address == 0 || count == 0) return result;
    const auto bytes = memory.Read(address, count * sizeof(T));
    if (!bytes) return result;
    result.resize(count);
    std::memcpy(result.data(), bytes->data(), bytes->size());
    return result;
}

template<typename T>
std::optional<T> readOne(CapturedMemory& memory, std::uint64_t address) {
    const auto values = readArray<T>(memory, address, 1);
    return values.empty() ? std::nullopt : std::optional<T>(values.front());
}

void addCapture(const std::filesystem::path& directory, Programs& programs, Totals& totals) {
    const FrameCaptureReader reader(directory);
    CapturedMemory memory(reader);
    std::map<std::uint64_t, std::vector<const FrameMemoryChunk*>> groups;
    for (const auto& chunk : reader.Chunks()) {
        if (chunk.kind == FrameMemoryKind::Delta) groups[chunk.group].push_back(&chunk);
    }
    bool window = false;
    for (const auto& call : reader.Calls()) {
        if (call.kind == FrameCallKind::Memory) {
            if (const auto found = groups.find(call.values.at(0)); found != groups.end()) memory.Apply(found->second);
            continue;
        }
        if (call.kind == FrameCallKind::FrameStart) window = true;
        if (call.kind != FrameCallKind::RegisterShader) continue;
        ++totals.registrations;
        const auto fields = readOne<Shader>(memory, call.address);
        const auto code = fields && fields->shader_size != 0 ? memory.Read(guestAddress(fields->code), fields->shader_size) : std::nullopt;
        if (!code) {
            ++totals.unreadable;
            continue;
        }
        auto& program = programs[ContentHash(code->data(), code->size())];
        ++program.registrations;
        program.inWindow += window ? 1 : 0;
        if (program.header) continue;
        program.code = words(*code);
        program.bytes = code->size();
        ProgramHeader header;
        header.type = fields->type;
        header.scratchDwords = fields->scratch_size_dw_per_thread;
        header.embeddedQuadDwords = fields->embedded_constant_buffer_size_dqw;
        header.target = fields->target;
        header.inputs = fields->num_input_semantics;
        header.outputs = fields->num_output_semantics;
        header.shaderRegisters = readArray<ShaderRegister>(memory, guestAddress(fields->sh_registers), fields->num_sh_registers);
        header.contextRegisters = readArray<ShaderRegister>(memory, guestAddress(fields->cx_registers), fields->num_cx_registers);
        header.specials = readOne<ShaderSpecialRegs>(memory, guestAddress(fields->specials));
        header.userData = readOne<ShaderUserData>(memory, guestAddress(fields->user_data));
        program.header = std::move(header);
    }
}

void addFile(const std::filesystem::path& path, Programs& programs, Totals& totals) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("shader census: cannot open " + path.string());
    const auto size = static_cast<std::size_t>(file.tellg());
    std::vector<std::byte> bytes(size);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!file) throw std::runtime_error("shader census: cannot read " + path.string());
    ++totals.registrations;
    auto& program = programs[ContentHash(bytes.data(), bytes.size())];
    ++program.registrations;
    if (program.header) return;
    program.code = words(bytes);
    program.bytes = size;
    ProgramHeader header;
    const auto name = path.filename().string();
    if (name.starts_with("type") && name.size() > 4 && name[4] >= '0' && name[4] <= '9') header.type = static_cast<std::uint32_t>(name[4] - '0');
    program.header = std::move(header);
}

std::string number(std::uint64_t value) {
    return std::to_string(value);
}

std::string registers(std::span<const ShaderRegister> values) {
    std::string text = "{";
    for (const auto& value : values) text += (text.size() > 1 ? ",\"" : "\"") + number(value.offset) + "\":" + number(value.value);
    return text + "}";
}

std::string describe(std::uint64_t hash, const Program& program) {
    const auto decoded = ShaderReference::DecodeProgram(program.code);
    std::map<std::string, std::uint64_t> forms;
    std::uint64_t backward = 0;
    std::uint64_t indirect = 0;
    for (const auto& instruction : decoded.instructions) {
        ++forms[ShaderReference::FormName(instruction)];
        if (const auto target = ShaderReference::BranchTarget(instruction)) backward += *target <= instruction.pc ? 1 : 0;
        if (instruction.encoding == ShaderReference::Encoding::SOP1 && (instruction.opcode == 32 || instruction.opcode == 33)) ++indirect;
    }
    char name[24];
    std::snprintf(name, sizeof(name), "%016llx", static_cast<unsigned long long>(hash));
    const auto& header = *program.header;
    std::string text = std::string("{\"hash\":\"") + name + "\",\"type\":" + number(header.type) + ",\"bytes\":" + number(program.bytes) + ",\"code_words\":" + number(decoded.codeWords) + ",\"instructions\":" + number(decoded.instructions.size());
    text += ",\"failure\":\"" + std::string(ShaderReference::DecodeFailureName(decoded.failure)) + "\"";
    if (decoded.failure == ShaderReference::DecodeFailure::UnknownEncoding) text += ",\"failure_bits\":" + number(program.code[decoded.failureWord] >> 23u);
    text += ",\"registrations\":" + number(program.registrations) + ",\"in_window\":" + number(program.inWindow) + ",\"backward_branches\":" + number(backward) + ",\"indirect_jumps\":" + number(indirect) + ",\"ends_in_call\":" + number(decoded.endsInCall ? 1 : 0);
    text += ",\"scratch_dwords\":" + number(header.scratchDwords) + ",\"embedded_dqw\":" + number(header.embeddedQuadDwords) + ",\"target\":" + number(header.target) + ",\"inputs\":" + number(header.inputs) + ",\"outputs\":" + number(header.outputs);
    text += ",\"sh\":" + registers(header.shaderRegisters) + ",\"cx\":" + registers(header.contextRegisters);
    if (header.specials) {
        text += ",\"stages_en\":" + number(header.specials->vgt_shader_stages_en.value) + ",\"dispatch_modifier\":" + number(header.specials->dispatch_modifier) + ",\"gs_out\":" + number(header.specials->vgt_gs_out_prim_type.value);
    }
    if (header.userData) {
        const auto& user = *header.userData;
        text += ",\"eud_dwords\":" + number(user.eud_size_dw) + ",\"srt_dwords\":" + number(user.srt_size_dw) + ",\"direct_resources\":" + number(user.direct_resource_count) + ",\"sharp_resources\":[";
        for (std::size_t index = 0; index < 4; ++index) text += (index != 0 ? "," : "") + number(user.sharp_resource_count[index]);
        text += "]";
    }
    text += ",\"forms\":{";
    bool first = true;
    for (const auto& [form, count] : forms) {
        text += (first ? "\"" : ",\"") + form + "\":" + number(count);
        first = false;
    }
    return text + "}}\n";
}

int run(const std::vector<std::filesystem::path>& arguments) {
    std::filesystem::path output;
    std::vector<std::filesystem::path> inputs;
    for (std::size_t index = 0; index < arguments.size(); ++index) {
        if (arguments[index] == "--out" && index + 1 < arguments.size()) output = arguments[++index];
        else inputs.push_back(arguments[index]);
    }
    if (inputs.empty() || std::any_of(inputs.begin(), inputs.end(), [](const auto& input) { return input.native().empty() || input.string().starts_with("--"); })) {
        std::fputs(Usage, stderr);
        return 2;
    }
    Programs programs;
    Totals totals;
    for (const auto& input : inputs) {
        if (std::filesystem::is_directory(input)) addCapture(input, programs, totals);
        else addFile(input, programs, totals);
    }
    std::ofstream file;
    if (!output.empty()) {
        file.open(output, std::ios::binary | std::ios::trunc);
        if (!file) throw std::runtime_error("shader census: cannot open " + output.string());
    }
    std::uint64_t failed = 0;
    std::string text;
    for (const auto& [hash, program] : programs) {
        text = describe(hash, program);
        failed += text.find("\"failure\":\"none\"") == std::string::npos ? 1 : 0;
        if (output.empty()) std::fwrite(text.data(), 1, text.size(), stdout);
        else file.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    if (!output.empty()) {
        file.close();
        if (!file) throw std::runtime_error("shader census: cannot write " + output.string());
    }
    std::fprintf(stderr, "{\"registrations\":%llu,\"unreadable\":%llu,\"programs\":%zu,\"not_decoded\":%llu}\n", static_cast<unsigned long long>(totals.registrations), static_cast<unsigned long long>(totals.unreadable), programs.size(), static_cast<unsigned long long>(failed));
    return failed == 0 ? 0 : 3;
}

std::vector<std::filesystem::path> arguments(int argc, char** argv) {
    std::vector<std::filesystem::path> result;
#ifdef _WIN32
    int count = 0;
    auto** wide = CommandLineToArgvW(GetCommandLineW(), &count);
    if (wide != nullptr) {
        for (int index = 1; index < count; ++index) result.emplace_back(wide[index]);
        LocalFree(wide);
        return result;
    }
#endif
    for (int index = 1; index < argc; ++index) result.emplace_back(argv[index]);
    return result;
}

}

int main(int argc, char** argv) {
    try {
        return run(arguments(argc, argv));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
