#ifndef CORE_LIBS_PRX_LIBSCEAGC_SHADER_INCLUDE_SHADERRELOCATION_HPP
#define CORE_LIBS_PRX_LIBSCEAGC_SHADER_INCLUDE_SHADERRELOCATION_HPP

#include <cstdint>
#include <stdexcept>
#include <string>
#include "SceShaders.hpp"
#include "prx/libSceAgc/Shader/include/ShaderConstants.hpp"

// How sceAgcCreateShader places a shader binary at its code address: the header's self-relative
// pointers become absolute and the program address registers point into the code. Inline, so the
// AGC driver places a stored shader image the same way without linking libSceAgc.

template <typename T>
void ResolveRelativePtr(T*& field) {
    if (field == nullptr) {
        return;
    }
    field = reinterpret_cast<T*>(
        reinterpret_cast<std::uintptr_t>(field) + reinterpret_cast<std::uintptr_t>(&field)
    );
}

inline bool GetProgramAddressRegisterOffset(std::uint8_t type, std::uint32_t& loOffset) {
    using namespace ShaderRegs;
    switch (static_cast<ShaderBinaryType>(type)) {
        case ShaderBinaryType::Cs: loOffset = COMPUTE_PGM_LO; return true;
        case ShaderBinaryType::Ps: loOffset = SPI_SHADER_PGM_LO_PS; return true;
        case ShaderBinaryType::Gs: loOffset = SPI_SHADER_PGM_LO_ES; return true;
        case ShaderBinaryType::Hs: loOffset = SPI_SHADER_PGM_LO_LS; return true;
        case ShaderBinaryType::GsBack: loOffset = SPI_SHADER_PGM_LO_GS; return true;
        case ShaderBinaryType::HsBack: loOffset = SPI_SHADER_PGM_LO_HS; return true;
        case ShaderBinaryType::GsFront:
        case ShaderBinaryType::HsFront:
        case ShaderBinaryType::Fs:
            return false;
        default:
            throw std::runtime_error(std::string(__func__) + ": invalid shader binary type");
    }
}

inline int PatchProgramAddressRegister(ShaderRegister* regs, std::uint32_t numRegs, std::uint8_t type, std::uint64_t base, std::uint64_t previousBase = 0) {
    std::uint32_t loOffset = 0;
    if (!GetProgramAddressRegisterOffset(type, loOffset)) {
        return 0;
    }
    if (regs == nullptr || numRegs == 0) {
        throw std::runtime_error("sceAgcCreateShader: sh_registers missing for shader type requiring program address patch");
    }
    for (std::uint32_t i = 0; i < numRegs; ++i) {
        if (regs[i].offset != loOffset) {
            continue;
        }
        const std::uint32_t hiIndex = i + 1u;
        if (hiIndex >= numRegs || regs[hiIndex].offset != loOffset + 1u) {
            throw std::runtime_error("sceAgcCreateShader: shader program address hi register missing");
        }
        const std::uint64_t patched =
            (static_cast<std::uint64_t>(regs[i].value) << 8u) |
            ((static_cast<std::uint64_t>(regs[hiIndex].value) & 0xFFu) << 40u);
        if (patched < previousBase) {
            throw std::runtime_error("PatchProgramAddressRegister: shader program address below the previous code address");
        }
        const std::uint64_t shaderOffset = patched - previousBase;
        if (base > 0xffffffffffffull || shaderOffset > 0xffffffffffffull - base) {
            throw std::runtime_error("PatchProgramAddressRegister: shader program address overflow");
        }
        const std::uint64_t addr = base + shaderOffset;
        regs[i].value = static_cast<std::uint32_t>((addr >> 8u) & 0xFFFFFFFFu);
        regs[hiIndex].value &= 0xFFFFFF00u;
        regs[hiIndex].value |= static_cast<std::uint32_t>((addr >> 40u) & 0xFFu);
        return 0;
    }
    throw std::runtime_error("sceAgcCreateShader: shader program address lo register not found");
}

// Places the shader whose header is at `header` at code address `code`, as sceAgcCreateShader does:
// a header not placed before (its code pointer null) has its self-relative pointers resolved, and a
// header placed before keeps its pointers and moves its program address from its earlier code.
// Returns PatchProgramAddressRegister's result.
inline int RelocateShader(Shader* header, const volatile void* code) {
    const auto base = reinterpret_cast<std::uint64_t>(code);
    const auto previousBase = reinterpret_cast<std::uint64_t>(header->code);
    if (previousBase == 0) {
        ResolveRelativePtr(header->cx_registers);
        ResolveRelativePtr(header->sh_registers);
        ResolveRelativePtr(header->user_data);
        ResolveRelativePtr(header->specials);
        ResolveRelativePtr(header->input_semantics);
        ResolveRelativePtr(header->output_semantics);

        if (header->user_data != nullptr) {
            ResolveRelativePtr(header->user_data->direct_resource_offset);
            ResolveRelativePtr(header->user_data->sharp_resource_offset[0]);
            ResolveRelativePtr(header->user_data->sharp_resource_offset[1]);
            ResolveRelativePtr(header->user_data->sharp_resource_offset[2]);
            ResolveRelativePtr(header->user_data->sharp_resource_offset[3]);
        }
    }

    header->code = code;

    return PatchProgramAddressRegister(header->sh_registers, header->num_sh_registers, header->type, base, previousBase);
}

#endif
