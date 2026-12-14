#ifndef CORE_SHADER_RECOMPILER_CACHEKEY_HPP
#define CORE_SHADER_RECOMPILER_CACHEKEY_HPP

#include "Recompiler.hpp"
#include "RdnaDecoder/RdnaDescriptorFormat.hpp"
#include "prx/libc/include/HostThreadLocal.hpp"
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace ShaderRecompiler {

struct ParsedComputeRequest {
    std::vector<std::uint32_t> code;
    std::vector<std::uint32_t> userData;
    std::vector<std::uint32_t> fallbacks;
    std::vector<std::uint32_t> splitState;
    std::array<MemoryRegion, 1> memory{};
    RecompileRequest request{};
};

// A request rebuilt from the words of a variant key; the request's spans point into it.
struct ParsedRequest {
    std::vector<std::uint32_t> code;
    std::vector<std::uint32_t> userData;
    std::vector<std::uint32_t> fallbacks;
    std::vector<std::uint32_t> splitState;
    std::array<MemoryRegion, 1> memory{};
    RecompileRequest request{};
};

// The device targets a rebuilt request takes: graphics stages take the graphics target, compute
// the compute target of its wave size.
struct RequestTargets {
    const SpirvTarget* graphics = nullptr;
    const SpirvTarget* compute32 = nullptr;
    const SpirvTarget* compute64 = nullptr;
};

class RecompileCacheKey {
public:
    // The version of what Build, ShaderDiskCache::BuildKey and BuildPlanKey append and in what order.
    // Raise it with every change to them: the shader_cache_key_layout test pins the keys of a fixed
    // set of requests to it. Requests are rebuilt from keys (ParseRequest) only under the layout they
    // were written with, so a raise ends the import of every older version folder; do it only once
    // the translation request store holds their requests.
    static constexpr std::uint32_t LayoutVersion = 2;

    static constexpr std::uint64_t NanMarker = 0x6e616e73757070ull;
    static constexpr std::uint64_t LoopGuardMarker = 0x6c6f6f7067756172ull;
    static constexpr std::uint64_t BarycentricMarker = 0x62617279ull;
    static constexpr std::uint64_t CapturedInputMarker = 0x63617074ull;
    static constexpr std::uint64_t SmoothOffsetMarker = 0x736d6f6666ull;

    static void Build(const RecompileRequest& request, std::vector<std::uint64_t>& key) {
        key.clear();
        append(key, RuntimeAbi::Version);
        append(key, request.shader.stage);
        // The code enters as a hash rather than word by word: the key is built, hashed and compared
        // on every dispatch and draw. The cache verifies a match against the code it stored.
        // Debug aid: APS5_NO_CODE_HASH_KEY=1 appends every code word, as before.
        static const bool hashedCode = std::getenv("APS5_NO_CODE_HASH_KEY") == nullptr;
        if (hashedCode) {
            append(key, request.shader.code.size());
            append(key, HashCode(request.shader.code));
        } else {
            append(key, request.shader.code);
        }
        appendInterface(key, request);
    }

    static void BuildInterface(const RecompileRequest& request, std::vector<std::uint64_t>& key) {
        key.clear();
        append(key, RuntimeAbi::Version);
        append(key, request.shader.stage);
        appendInterface(key, request);
    }

    // A hash over every field Build appends except the code, the target and the probe flag: the
    // key of a source memo whose owner fixes the code (a registered shader at an offset) and the
    // device itself, and which is bypassed while the probe is active.
    static std::uint64_t ContextHash(const RecompileRequest& request) {
        struct ContextKeyStorage {};
        auto& key = HostThreadLocal<std::vector<std::uint64_t>, ContextKeyStorage>();
        key.clear();
        append(key, RuntimeAbi::Version);
        append(key, request.shader.stage);
        append(key, request.context.waveSize);
        append(key, request.context.userDataBaseRegister);
        append(key, request.context.userData.size());
        append(key, request.context.compute);
        append(key, request.context.pixel);
        append(key, request.context.vertex);
        append(key, request.context.floatMode);
        append(key, request.context.convertedSamples);
        append(key, request.context.layerRowSamples);
        appendFallbacks(key, request);
        appendMesh(key, request);
        appendTessellation(key, request);
        std::uint64_t hash = 0xcbf29ce484222325ull;
        for (const auto value : key) {
            hash ^= value;
            hash *= 0x100000001b3ull;
        }
        return hash;
    }

    static void SealFeatureDigest(SpirvTarget& target) {
        target.featureDigest = digestFeatures(target.supportedCapabilities, target.supportedExtensions);
        target.featureDigestSpans = featureSpans(target);
        target.featureDigestSealed = true;
    }

    static std::array<std::uint64_t, 2> FeatureDigest(const SpirvTarget& target) {
        return target.featureDigestSealed && target.featureDigestSpans == featureSpans(target) ? target.featureDigest : digestFeatures(target.supportedCapabilities, target.supportedExtensions);
    }

    // A 64-bit hash of the code, two dwords per step; collisions are resolved by comparing the code.
    static std::uint64_t HashCode(std::span<const std::uint32_t> code) {
        std::uint64_t hash = 0x9e3779b97f4a7c15ull ^ (static_cast<std::uint64_t>(code.size()) * 0x100000001b3ull);
        const auto mix = [&](std::uint64_t chunk) {
            hash = (hash ^ chunk) * 0x9e3779b97f4a7c15ull;
            hash ^= hash >> 29u;
        };
        std::size_t index = 0;
        for (; index + 2 <= code.size(); index += 2) mix(code[index] | (static_cast<std::uint64_t>(code[index + 1]) << 32u));
        if (index < code.size()) mix(code[index]);
        return hash;
    }

    static std::unique_ptr<ParsedComputeRequest> ParseCompute(std::span<const std::uint64_t> words, std::span<const std::uint32_t> code, const SpirvTarget& target, const BindingLayout& layout) {
        std::size_t position = 0;
        bool ok = true;
        const auto take = [&]() -> std::uint64_t {
            if (!ok || position >= words.size()) {
                ok = false;
                return 0;
            }
            return words[position++];
        };
        const auto narrow = [&](std::uint64_t value) -> std::uint32_t {
            if (value > 0xffffffffull) ok = false;
            return static_cast<std::uint32_t>(value);
        };
        const auto flag = [&](std::uint64_t value) {
            if (value > 1u) ok = false;
            return value == 1u;
        };
        if (take() != RuntimeAbi::Version || take() != static_cast<std::uint64_t>(ShaderStage::Compute)) return nullptr;
        if (take() != code.size() || take() != HashCode(code) || !ok) return nullptr;
        if (position < words.size() && (words[position] == NanMarker || words[position] == LoopGuardMarker)) return nullptr;
        auto parsed = std::make_unique<ParsedComputeRequest>();
        parsed->code.assign(code.begin(), code.end());
        auto& context = parsed->request.context;
        context.waveSize = narrow(take());
        context.userDataBaseRegister = narrow(take());
        const auto userData = take();
        if (!ok || userData > 0x10000u) return nullptr;
        parsed->userData.assign(static_cast<std::size_t>(userData), 0u);
        if (!flag(take())) return nullptr;
        ShaderComputeStageInfo compute{};
        for (auto& threads : compute.numThreads) threads = narrow(take());
        compute.ldsSizeDwords = narrow(take());
        for (auto& enabled : compute.groupIdEnable) enabled = flag(take());
        compute.tgSizeEnable = flag(take());
        compute.threadIdComponentCount = narrow(take());
        compute.partialThreads = flag(take()) ? std::array<std::uint32_t, 3>{1u, 1u, 1u} : std::array<std::uint32_t, 3>{};
        compute.scratchDwords = narrow(take());
        compute.granulatedVgprCount = narrow(take());
        compute.sharedVgprBlocks = narrow(take());
        context.compute = compute;
        if (flag(take()) || flag(take())) return nullptr;
        if (flag(take())) {
            ShaderFloatMode mode;
            mode.floatMode = narrow(take());
            mode.dx10Clamp = flag(take());
            mode.ieeeMode = flag(take());
            mode.fp16Overflow = flag(take());
            context.floatMode = mode;
        }
        context.convertedSamples = flag(take());
        context.layerRowSamples = flag(take());
        const auto fallbacks = take();
        if (!ok || fallbacks > words.size() - position) return nullptr;
        for (std::uint64_t index = 0; index < fallbacks; ++index) parsed->fallbacks.push_back(narrow(take()));
        const auto splitState = take();
        if (!ok || splitState > words.size() - position) return nullptr;
        for (std::uint64_t index = 0; index < splitState; ++index) parsed->splitState.push_back(narrow(take()));
        if (!ok) return nullptr;
        parsed->memory[0] = {0u, std::as_bytes(std::span<const std::uint32_t>(parsed->code))};
        parsed->request.shader = {ShaderStage::Compute, 0u, parsed->code, 0u, {}};
        context.userData = parsed->userData;
        context.memory = std::span<const MemoryRegion>(parsed->memory);
        context.linkedCallFallbacks = parsed->fallbacks;
        context.splitState = parsed->splitState;
        parsed->request.target = target;
        parsed->request.layout = layout;
        std::vector<std::uint64_t> rebuilt;
        Build(parsed->request, rebuilt);
        if (!std::ranges::equal(rebuilt, words)) return nullptr;
        return parsed;
    }

    // Rebuilds the request a variant key was built from, with the code at `address`, for every stage
    // whose keyed fields are all the translation reads. Fields the key does not hold take defaults:
    // user data are zeros of the keyed count, a vertex V# carries only its numeric class, and the
    // graphics context only what the key holds. The request is returned only when Build gives back
    // `words` exactly; otherwise `refusal` names why. Keys written before format 103 did not hold a
    // mesh program's barycentric offset, so `keyFormat` below 103 refuses a mesh key with per-vertex
    // emulated parameters. Tessellation stages and Local are not rebuilt: their translation reads
    // configuration the key does not hold.
    static std::unique_ptr<ParsedRequest> ParseRequest(std::span<const std::uint64_t> words, std::span<const std::uint32_t> code, std::uint64_t address, const RequestTargets& targets, const BindingLayout& layout, std::uint32_t keyFormat, const char** refusal = nullptr) {
        const char* reason = nullptr;
        std::size_t merges = 0;
        auto parsed = parseRequest(words, code, address, targets, layout, keyFormat, 0u, merges, reason);
        // A merge that blends holds more words, so a parse that took it as not blending can fail on
        // any later field: every choice is tried when the key holds merges.
        if (parsed == nullptr && merges != 0u) {
            const auto choices = std::uint32_t{1} << merges;
            for (std::uint32_t blendMask = 1; blendMask < choices && parsed == nullptr; ++blendMask) {
                std::size_t ignored = 0;
                const char* attempt = nullptr;
                parsed = parseRequest(words, code, address, targets, layout, keyFormat, blendMask, ignored, attempt);
            }
            if (parsed == nullptr) reason = "the key does not rebuild";
        }
        if (parsed == nullptr && reason == nullptr) reason = "the key does not rebuild";
        if (refusal != nullptr) *refusal = parsed != nullptr ? nullptr : reason;
        return parsed;
    }

private:
    // One parse of ParseRequest with the merges whose bit is set in blendMask blending: the key holds
    // a merge's blend only when it blends, so each choice is tried and the rebuild decides. Sets
    // `reason` to null when the parse got through the fields but the rebuild differs.
    static std::unique_ptr<ParsedRequest> parseRequest(std::span<const std::uint64_t> words, std::span<const std::uint32_t> code, std::uint64_t address, const RequestTargets& targets, const BindingLayout& layout, std::uint32_t keyFormat, std::uint32_t blendMask, std::size_t& merges, const char*& reason) {
        std::size_t position = 0;
        bool ok = true;
        const auto take = [&]() -> std::uint64_t {
            if (!ok || position >= words.size()) {
                ok = false;
                return 0;
            }
            return words[position++];
        };
        const auto peek = [&]() -> std::optional<std::uint64_t> { return ok && position < words.size() ? std::optional(words[position]) : std::nullopt; };
        const auto narrow = [&](std::uint64_t value) -> std::uint32_t {
            if (value > 0xffffffffull) ok = false;
            return static_cast<std::uint32_t>(value);
        };
        const auto narrow8 = [&](std::uint64_t value) -> std::uint8_t {
            if (value > 0xffu) ok = false;
            return static_cast<std::uint8_t>(value);
        };
        const auto narrow16 = [&](std::uint64_t value) -> std::uint16_t {
            if (value > 0xffffu) ok = false;
            return static_cast<std::uint16_t>(value);
        };
        const auto signedWord = [&](std::uint64_t value) -> std::int32_t {
            const auto signedValue = static_cast<std::int64_t>(value);
            if (signedValue < std::numeric_limits<std::int32_t>::min() || signedValue > std::numeric_limits<std::int32_t>::max()) ok = false;
            return static_cast<std::int32_t>(signedValue);
        };
        const auto flag = [&](std::uint64_t value) {
            if (value > 1u) ok = false;
            return value == 1u;
        };
        const auto bits = [&](std::uint64_t value) { return std::bit_cast<float>(narrow(value)); };
        const auto fail = [&](const char* why) -> std::unique_ptr<ParsedRequest> {
            reason = why;
            return nullptr;
        };
        if (take() != RuntimeAbi::Version) return fail("another runtime ABI");
        const auto stageWord = take();
        if (!ok || stageWord > static_cast<std::uint64_t>(ShaderStage::Mesh)) return fail("the key does not parse");
        const auto stage = static_cast<ShaderStage>(stageWord);
        switch (stage) {
            case ShaderStage::Compute:
            case ShaderStage::Vertex:
            case ShaderStage::Fragment:
            case ShaderStage::Mesh: break;
            case ShaderStage::TessellationControl: return fail("stage TessellationControl is not rebuilt");
            case ShaderStage::TessellationEvaluation: return fail("stage TessellationEvaluation is not rebuilt");
            case ShaderStage::Geometry: return fail("stage Geometry is not rebuilt");
            case ShaderStage::Local: return fail("stage Local is not rebuilt");
        }
        if (take() != code.size()) return fail("the key does not hold this code");
        if (const auto next = peek(); next.has_value() && *next == HashCode(code)) {
            ++position;
        } else {
            for (const auto word : code) {
                if (take() != word) return fail("the key does not hold this code");
            }
        }
        if (peek() == NanMarker) return fail("runtime state");
        if (peek() == LoopGuardMarker) {
            ++position;
            if (narrow(take()) != LoopGuardLimit(address)) return fail("the loop guard differs at this address");
        } else if (LoopGuardLimit(address) != 0u) {
            return fail("the loop guard differs at this address");
        }
        auto parsed = std::make_unique<ParsedRequest>();
        parsed->code.assign(code.begin(), code.end());
        auto& request = parsed->request;
        auto& context = request.context;
        context.waveSize = narrow(take());
        context.userDataBaseRegister = narrow(take());
        const auto userData = take();
        if (!ok || userData > 0x10000u) return fail("the key does not parse");
        parsed->userData.assign(static_cast<std::size_t>(userData), 0u);
        if (flag(take())) {
            ShaderComputeStageInfo compute{};
            for (auto& threads : compute.numThreads) threads = narrow(take());
            compute.ldsSizeDwords = narrow(take());
            for (auto& enabled : compute.groupIdEnable) enabled = flag(take());
            compute.tgSizeEnable = flag(take());
            compute.threadIdComponentCount = narrow(take());
            compute.partialThreads = flag(take()) ? std::array<std::uint32_t, 3>{1u, 1u, 1u} : std::array<std::uint32_t, 3>{};
            compute.scratchDwords = narrow(take());
            compute.granulatedVgprCount = narrow(take());
            compute.sharedVgprBlocks = narrow(take());
            context.compute = compute;
        }
        if (flag(take())) {
            ShaderPixelStageInfo pixel{};
            pixel.interpolatorCount = narrow(take());
            if (!ok || pixel.interpolatorCount > pixel.interpolatorSettings.size()) return fail("the key does not parse");
            for (std::uint32_t index = 0; index < pixel.interpolatorCount; ++index) pixel.interpolatorSettings[index] = narrow(take());
            pixel.wave32 = flag(take());
            pixel.inputAddr = narrow(take());
            pixel.hasPerspectiveCenterVgpr = flag(take());
            pixel.perspectiveCentroid = flag(take());
            pixel.posX = flag(take());
            pixel.posY = flag(take());
            pixel.posZ = flag(take());
            pixel.posW = flag(take());
            pixel.frontFace = flag(take());
            pixel.frontFaceAllBits = flag(take());
            pixel.ancillary = flag(take());
            pixel.sampleShading = flag(take());
            pixel.noPerspective = flag(take());
            pixel.linearCentroid = flag(take());
            pixel.pixelKillEnable = flag(take());
            pixel.depthExportEnable = flag(take());
            if (pixel.depthExportEnable) {
                pixel.depthExportMin = bits(take());
                pixel.depthExportMax = bits(take());
            }
            pixel.sampleMaskExportEnable = flag(take());
            pixel.earlyZ = flag(take());
            pixel.executeOnNoop = flag(take());
            pixel.conservativeZExport = static_cast<ConservativeZExport>(narrow8(take()));
            pixel.orderedPixelShader = flag(take());
            pixel.alphaToCoverage = flag(take());
            pixel.stencilRefExportEnable = flag(take());
            pixel.stencilOperationValueExport = flag(take());
            pixel.ditheredAlphaToCoverage = flag(take());
            pixel.ditheredAlphaSamples = narrow8(take());
            pixel.singleSampleDither = static_cast<SingleSampleDither>(narrow8(take()));
            pixel.quadPixelMask = narrow8(take());
            for (auto& mask : pixel.quadSampleMask) mask = narrow16(take());
            pixel.iteratesSamples = flag(take());
            pixel.positionLocation = static_cast<PixelPositionLocation>(narrow8(take()));
            for (auto& location : pixel.sampleLocations) location = narrow8(take());
            for (auto& mode : pixel.targetOutputMode) mode = narrow8(take());
            const auto mergeCount = take();
            if (!ok || mergeCount > 8u) return fail("the key does not parse");
            merges = static_cast<std::size_t>(mergeCount);
            for (std::size_t index = 0; index < merges; ++index) {
                auto& merge = pixel.targetMerges.emplace_back();
                merge.target = narrow8(take());
                merge.mask = narrow(take());
                merge.samples = narrow8(take());
                merge.packing = static_cast<ColorExportPacking>(narrow8(take()));
                merge.blendControl = narrow(take());
                merge.layered = flag(take());
                merge.firstSlice = narrow(take());
                merge.lastSlice = narrow(take());
                merge.depthStencilWrites = flag(take());
                merge.depthStencilTests = flag(take());
                if ((blendMask & (1u << index)) == 0u) continue;
                auto& blend = merge.blend;
                blend.enabled = true;
                blend.snorm = flag(take());
                blend.colorSource = narrow8(take());
                blend.colorDestination = narrow8(take());
                blend.colorOperation = narrow8(take());
                blend.alphaSource = narrow8(take());
                blend.alphaDestination = narrow8(take());
                blend.alphaOperation = narrow8(take());
                blend.writeMask = narrow8(take());
                for (auto& constant : blend.constants) constant = narrow(take());
            }
            for (auto& order : pixel.sampleOrder) order = narrow(take());
            context.pixel = std::move(pixel);
        }
        if (flag(take())) {
            ShaderVertexStageInfo vertex{};
            vertex.fetchAttribReg = narrow(take());
            vertex.fetchBufferReg = narrow(take());
            vertex.fetchEmbedded = flag(take());
            vertex.paClVsOutCntl = narrow(take());
            vertex.depthRemapMode = narrow(take());
            vertex.pointList = flag(take());
            vertex.pointSize = bits(take());
            vertex.pointSizeMin = bits(take());
            vertex.pointSizeMax = bits(take());
            vertex.resourcesNum = narrow(take());
            if (!ok || vertex.resourcesNum > vertex.resources.size()) return fail("the key does not parse");
            for (std::uint32_t index = 0; index < vertex.resourcesNum; ++index) {
                if (!vertex.fetchEmbedded) {
                    switch (static_cast<IrTextureNumericClass>(take())) {
                        case IrTextureNumericClass::Float: vertex.resources[index].fields[3] = 0u; break;
                        case IrTextureNumericClass::Uint: vertex.resources[index].fields[3] = static_cast<std::uint32_t>(IrBufferFormat::Format32UInt) << 12u; break;
                        case IrTextureNumericClass::Sint: vertex.resources[index].fields[3] = static_cast<std::uint32_t>(IrBufferFormat::Format32SInt) << 12u; break;
                        default: return fail("the key does not parse");
                    }
                }
                auto& destination = vertex.resourcesDst[index];
                destination.registerStart = signedWord(take());
                destination.registersNum = signedWord(take());
                destination.attrId = signedWord(take());
                destination.fetchIndex = narrow(take());
            }
            context.vertex = vertex;
        }
        if (flag(take())) {
            ShaderFloatMode mode;
            mode.floatMode = narrow(take());
            mode.dx10Clamp = flag(take());
            mode.ieeeMode = flag(take());
            mode.fp16Overflow = flag(take());
            context.floatMode = mode;
        }
        context.convertedSamples = flag(take());
        context.layerRowSamples = flag(take());
        const auto fallbacks = take();
        if (!ok || fallbacks > words.size() - position) return fail("the key does not parse");
        for (std::uint64_t index = 0; index < fallbacks; ++index) parsed->fallbacks.push_back(narrow(take()));
        const auto splitState = take();
        if (!ok || splitState > words.size() - position) return fail("the key does not parse");
        for (std::uint64_t index = 0; index < splitState; ++index) parsed->splitState.push_back(narrow(take()));
        if (stage == ShaderStage::Compute) {
            if (!context.compute.has_value() || context.pixel.has_value() || context.vertex.has_value()) return fail("the key does not parse");
        } else {
            request.graphics.emplace();
            request.graphics->firstUserSgpr = 0u;
            request.graphics->draw = {};
        }
        if (stage == ShaderStage::Fragment) {
            if (flag(take())) request.graphics->mesh = MeshConfiguration{};
            if (peek() == BarycentricMarker) {
                ++position;
                request.graphics->emulateBarycentrics = true;
            }
        }
        if (stage == ShaderStage::Mesh && flag(take())) {
            MeshConfiguration mesh{};
            for (auto* value : {&mesh.inputPrimitive, &mesh.primitivesPerGroup, &mesh.verticesPerGroup, &mesh.maxVertices, &mesh.maxPrimitives, &mesh.threadsPerGroup, &mesh.ldsSizeDwords, &mesh.provokingVertex, &mesh.esgsItemSize, &mesh.outputPrimitiveSize}) *value = narrow(take());
            if (keyFormat > 104u) mesh.verticesPerPrimitive = narrow(take());
            request.graphics->mesh = mesh;
            if (peek() == CapturedInputMarker) {
                ++position;
                request.graphics->tessellation = TessellationConfiguration{};
            }
            if (flag(take())) {
                MeshBarycentricLayout barycentrics;
                barycentrics.emulation.active = flag(take());
                barycentrics.emulation.smooth = flag(take());
                barycentrics.emulation.linear = flag(take());
                if (peek() == SmoothOffsetMarker) {
                    ++position;
                    barycentrics.emulation.smoothOffset = true;
                }
                const auto parameters = take();
                if (!ok || parameters > 64u) return fail("the key does not parse");
                for (std::uint64_t index = 0; index < parameters; ++index) {
                    FragmentParameter parameter{};
                    parameter.location = narrow(take());
                    parameter.sourceLocation = narrow(take());
                    parameter.flat = false;
                    parameter.perVertex = flag(take());
                    barycentrics.parameters.push_back(parameter);
                }
                if (keyFormat < 103u && barycentrics.emulation.active && std::ranges::any_of(barycentrics.parameters, &FragmentParameter::perVertex)) return fail("a mesh barycentric offset the key did not hold");
                request.graphics->meshBarycentrics = std::move(barycentrics);
            }
        }
        if (!ok) return fail("the key does not parse");
        const auto* target = stage != ShaderStage::Compute ? targets.graphics : context.waveSize == 32u ? targets.compute32 : targets.compute64;
        if (target == nullptr) return fail("no target for this stage");
        parsed->memory[0] = {address, std::as_bytes(std::span<const std::uint32_t>(parsed->code))};
        request.shader = {stage, address, parsed->code, 0u, {}};
        context.userData = parsed->userData;
        context.memory = std::span<const MemoryRegion>(parsed->memory);
        context.linkedCallFallbacks = parsed->fallbacks;
        context.splitState = parsed->splitState;
        request.target = *target;
        request.layout = layout;
        std::vector<std::uint64_t> rebuilt;
        Build(request, rebuilt);
        if (!std::ranges::equal(rebuilt, words)) {
            reason = nullptr;
            return nullptr;
        }
        reason = nullptr;
        return parsed;
    }

    static void appendInterface(std::vector<std::uint64_t>& key, const RecompileRequest& request) {
        if (NanSpeculationSuppressed(request.shader.codeAddress)) append(key, NanMarker);
        if (const auto limit = LoopGuardLimit(request.shader.codeAddress); limit != 0u) {
            append(key, LoopGuardMarker);
            append(key, limit);
        }
        append(key, request.context.waveSize);
        append(key, request.context.userDataBaseRegister);
        append(key, request.context.userData.size());
        append(key, request.context.compute);
        append(key, request.context.pixel);
        append(key, request.context.vertex);
        append(key, request.context.floatMode);
        append(key, request.context.convertedSamples);
        append(key, request.context.layerRowSamples);
        appendFallbacks(key, request);
        appendMesh(key, request);
        appendTessellation(key, request);
        append(key, request.target);
        append(key, DebugProbeActive());
        append(key, RayTracingStrict());
        append(key, RayTracingMiss());
    }

    static void appendFallbacks(std::vector<std::uint64_t>& key, const RecompileRequest& request) {
        append(key, request.context.linkedCallFallbacks.size());
        for (const auto programCounter : request.context.linkedCallFallbacks) append(key, programCounter);
        append(key, request.context.splitState.size());
        for (const auto word : request.context.splitState) append(key, word);
    }

    static void appendMesh(std::vector<std::uint64_t>& key, const RecompileRequest& request) {
        if (request.shader.stage == ShaderStage::Fragment) {
            append(key, request.graphics && request.graphics->mesh);
            if (request.graphics && request.graphics->emulateBarycentrics) append(key, BarycentricMarker);
            return;
        }
        const auto* mesh = request.graphics && request.graphics->mesh ? &*request.graphics->mesh : nullptr;
        if (request.shader.stage == ShaderStage::TessellationEvaluation && mesh != nullptr) {
            append(key, mesh->esgsItemSize);
            return;
        }
        if (request.shader.stage != ShaderStage::Mesh) return;
        append(key, mesh != nullptr);
        if (mesh == nullptr) return;
        for (const auto value : {mesh->inputPrimitive, mesh->primitivesPerGroup, mesh->verticesPerGroup, mesh->maxVertices, mesh->maxPrimitives, mesh->threadsPerGroup, mesh->ldsSizeDwords, mesh->provokingVertex, mesh->esgsItemSize, mesh->outputPrimitiveSize, mesh->verticesPerPrimitive}) append(key, value);
        if (request.graphics->tessellation) append(key, CapturedInputMarker);
        const auto& barycentrics = request.graphics->meshBarycentrics;
        append(key, barycentrics.has_value());
        if (!barycentrics.has_value()) return;
        append(key, barycentrics->emulation.active);
        append(key, barycentrics->emulation.smooth);
        append(key, barycentrics->emulation.linear);
        // The paired pixel shader's reciprocal W moves every per-vertex output up a location.
        if (barycentrics->emulation.smoothOffset) append(key, SmoothOffsetMarker);
        append(key, barycentrics->parameters.size());
        for (const auto& parameter : barycentrics->parameters) {
            append(key, parameter.location);
            append(key, parameter.sourceLocation);
            append(key, parameter.perVertex);
        }
    }

    static void appendTessellation(std::vector<std::uint64_t>& key, const RecompileRequest& request) {
        if (request.shader.stage != ShaderStage::Local && request.shader.stage != ShaderStage::TessellationControl && request.shader.stage != ShaderStage::TessellationEvaluation) return;
        const auto* tessellation = request.graphics && request.graphics->tessellation ? &*request.graphics->tessellation : nullptr;
        append(key, tessellation != nullptr);
        if (tessellation == nullptr) return;
        for (const auto value : {tessellation->inputControlPoints, tessellation->outputControlPoints, tessellation->domain, tessellation->partitioning, tessellation->outputTopology}) append(key, value);
        if (request.shader.stage != ShaderStage::TessellationEvaluation) append(key, tessellation->mergedHull);
        if (request.shader.stage == ShaderStage::Local) return;
        append(key, tessellation->patchesPerGroup);
        append(key, tessellation->primitiveGroupSize);
        append(key, TessellationInstancePatches(request));
    }

    template<typename TValue>
    static void append(std::vector<std::uint64_t>& key, TValue value) requires (std::is_integral_v<TValue> || std::is_enum_v<TValue>) {
        key.push_back(static_cast<std::uint64_t>(value));
    }

    template<typename TValue, std::size_t TSize>
    static void append(std::vector<std::uint64_t>& key, const std::array<TValue, TSize>& values) {
        for (const auto value : values) append(key, value);
    }

    template<typename TValue>
    static void append(std::vector<std::uint64_t>& key, std::span<TValue> values) {
        append(key, values.size());
        for (const auto value : values) append(key, value);
    }

    template<typename TValue>
    static void append(std::vector<std::uint64_t>& key, const std::optional<TValue>& value) {
        append(key, value.has_value());
        if (value) append(key, *value);
    }

    static void append(std::vector<std::uint64_t>& key, std::string_view value) {
        append(key, value.size());
        for (const unsigned char byte : value) append(key, byte);
    }

    static void append(std::vector<std::uint64_t>& key, const ShaderFloatMode& value) {
        append(key, value.floatMode);
        append(key, value.dx10Clamp);
        append(key, value.ieeeMode);
        append(key, value.fp16Overflow);
    }

    static void append(std::vector<std::uint64_t>& key, const ShaderComputeStageInfo& value) {
        append(key, value.numThreads);
        append(key, value.ldsSizeDwords);
        append(key, value.groupIdEnable);
        append(key, value.tgSizeEnable);
        append(key, value.threadIdComponentCount);
        append(key, value.PartialGroups());
        append(key, value.scratchDwords);
        append(key, value.granulatedVgprCount);
        append(key, value.sharedVgprBlocks);
    }

    static void append(std::vector<std::uint64_t>& key, const ShaderPixelStageInfo& value) {
        append(key, value.interpolatorCount);
        if (value.interpolatorCount > value.interpolatorSettings.size()) throw std::runtime_error("Shader cache: invalid interpolator count");
        for (std::uint32_t i = 0; i < value.interpolatorCount; ++i) append(key, value.interpolatorSettings[i]);
        append(key, value.wave32);
        append(key, value.inputAddr);
        append(key, value.hasPerspectiveCenterVgpr);
        append(key, value.perspectiveCentroid);
        append(key, value.posX);
        append(key, value.posY);
        append(key, value.posZ);
        append(key, value.posW);
        append(key, value.frontFace);
        append(key, value.frontFaceAllBits);
        append(key, value.ancillary);
        append(key, value.sampleShading);
        append(key, value.noPerspective);
        append(key, value.linearCentroid);
        append(key, value.pixelKillEnable);
        append(key, value.depthExportEnable);
        if (value.depthExportEnable) {
            append(key, std::bit_cast<std::uint32_t>(value.depthExportMin));
            append(key, std::bit_cast<std::uint32_t>(value.depthExportMax));
        }
        append(key, value.sampleMaskExportEnable);
        append(key, value.earlyZ);
        append(key, value.executeOnNoop);
        append(key, value.conservativeZExport);
        append(key, value.orderedPixelShader);
        append(key, value.alphaToCoverage);
        append(key, value.stencilRefExportEnable);
        append(key, value.stencilOperationValueExport);
        append(key, value.ditheredAlphaToCoverage);
        append(key, value.ditheredAlphaSamples);
        append(key, static_cast<std::uint8_t>(value.singleSampleDither));
        append(key, value.quadPixelMask);
        append(key, value.quadSampleMask);
        append(key, value.iteratesSamples);
        append(key, value.positionLocation);
        append(key, value.sampleLocations);
        append(key, value.targetOutputMode);
        append(key, value.targetMerges.size());
        for (const auto& merge : value.targetMerges) {
            append(key, merge.target);
            append(key, merge.mask);
            append(key, merge.samples);
            append(key, merge.packing);
            append(key, merge.blendControl);
            append(key, merge.layered);
            append(key, merge.firstSlice);
            append(key, merge.lastSlice);
            append(key, merge.depthStencilWrites);
            append(key, merge.depthStencilTests);
            if (!merge.blend.enabled) continue;
            const auto& blend = merge.blend;
            append(key, blend.snorm);
            append(key, blend.colorSource);
            append(key, blend.colorDestination);
            append(key, blend.colorOperation);
            append(key, blend.alphaSource);
            append(key, blend.alphaDestination);
            append(key, blend.alphaOperation);
            append(key, blend.writeMask);
            append(key, blend.constants);
        }
        append(key, value.sampleOrder);
    }

    static void append(std::vector<std::uint64_t>& key, const ShaderVertexResourceDestination& value) {
        append(key, value.registerStart);
        append(key, value.registersNum);
        append(key, value.attrId);
        append(key, value.fetchIndex);
    }

    static void append(std::vector<std::uint64_t>& key, const ShaderVertexStageInfo& value) {
        append(key, value.fetchAttribReg);
        append(key, value.fetchBufferReg);
        append(key, value.fetchEmbedded);
        append(key, value.paClVsOutCntl);
        append(key, value.depthRemapMode);
        append(key, value.pointList);
        append(key, std::bit_cast<std::uint32_t>(value.pointSize));
        append(key, std::bit_cast<std::uint32_t>(value.pointSizeMin));
        append(key, std::bit_cast<std::uint32_t>(value.pointSizeMax));
        if (value.resourcesNum > value.resources.size()) throw std::runtime_error("Shader cache: invalid vertex resource count");
        append(key, value.resourcesNum);
        for (std::uint32_t i = 0; i < value.resourcesNum; ++i) {
            if (!value.fetchEmbedded) append(key, VertexInputNumericClass(static_cast<IrBufferFormat>((value.resources[i].fields[3] >> 12u) & 0x7fu)));
            auto destination = value.resourcesDst[i];
            if (value.fetchEmbedded) destination.fetchIndex = 0;
            append(key, destination);
        }
    }

    static void append(std::vector<std::uint64_t>& key, const MeshTargetLimits& value) {
        append(key, value.maxWorkgroupSize);
        append(key, value.maxWorkgroupInvocations);
        append(key, value.maxSharedMemoryBytes);
        append(key, value.maxOutputVertices);
        append(key, value.maxOutputPrimitives);
        append(key, value.maxOutputComponents);
        append(key, value.maxOutputMemoryBytes);
        append(key, value.outputPerVertexGranularity);
        append(key, value.outputPerPrimitiveGranularity);
    }

    static void append(std::vector<std::uint64_t>& key, const TessellationTargetLimits& value) {
        append(key, value.maxPatchSize);
        append(key, value.maxControlPerVertexInputComponents);
        append(key, value.maxControlPerVertexOutputComponents);
        append(key, value.maxControlPerPatchOutputComponents);
        append(key, value.maxControlTotalOutputComponents);
        append(key, value.maxEvaluationInputComponents);
        append(key, value.maxEvaluationOutputComponents);
    }

    static std::array<std::uintptr_t, 4> featureSpans(const SpirvTarget& target) {
        return {reinterpret_cast<std::uintptr_t>(target.supportedCapabilities.data()), target.supportedCapabilities.size(), reinterpret_cast<std::uintptr_t>(target.supportedExtensions.data()), target.supportedExtensions.size()};
    }

    static std::array<std::uint64_t, 2> digestFeatures(std::span<const std::uint32_t> capabilities, std::span<const std::string_view> extensions) {
        std::uint64_t low = 0xcbf29ce484222325ull;
        std::uint64_t high = 0x6a09e667f3bcc909ull;
        const auto mix = [&](std::uint64_t value) {
            low = (low ^ value) * 0x100000001b3ull;
            high = (high ^ (value * 0x9e3779b97f4a7c15ull)) * 0xff51afd7ed558ccdull;
            high ^= high >> 29u;
        };
        mix(capabilities.size());
        for (const auto capability : capabilities) mix(capability);
        mix(extensions.size());
        for (const auto extension : extensions) {
            mix(extension.size());
            for (std::size_t offset = 0; offset < extension.size(); offset += sizeof(std::uint64_t)) {
                std::uint64_t chunk = 0;
                std::memcpy(&chunk, extension.data() + offset, std::min(sizeof(std::uint64_t), extension.size() - offset));
                mix(chunk);
            }
        }
        return {low, high};
    }

    static void appendFeatureDigest(std::vector<std::uint64_t>& key, const SpirvTarget& target) {
        const auto digest = FeatureDigest(target);
        key.push_back(digest[0]);
        key.push_back(digest[1]);
    }

    static void append(std::vector<std::uint64_t>& key, const SpirvTarget& value) {
        append(key, value.vulkanVersion);
        append(key, value.spirvVersion);
        append(key, value.subgroupSize);
        append(key, value.bdaAbiVersion);
        appendFeatureDigest(key, value);
        append(key, value.fragmentShaderBarycentricEnabled);
        append(key, value.maxWorkgroupSize);
        append(key, value.maxWorkgroupInvocations);
        append(key, value.maxWorkgroupSharedMemoryBytes);
        append(key, value.mesh);
        append(key, value.tessellation);
        append(key, value.nonConstantImageOffsets);
        append(key, value.srgbDecodeFormats);
        append(key, value.storageReadFormats);
        append(key, value.maxImageArrayLayers);
        append(key, value.narrowSubgroupClock);
        append(key, value.fragmentBarycentricBuiltins);
        append(key, value.float64DenormPreserve);
        append(key, value.depthRangeRemap);
        append(key, value.registrationModules);
        append(key, value.registrationWordLimit);
        append(key, value.vertexSubgroups);
        append(key, value.tessellationEvaluationSubgroups);
        append(key, value.pixelWave32Subgroups);
        append(key, value.float16DenormPreserve);
        append(key, value.spannedWaves);
        append(key, value.spannedAnySubgroup);
        append(key, value.windowSelects);
        append(key, value.splitWaveGroups);
        append(key, value.robustBufferAccess2);
        append(key, value.float32FlushToZero);
        append(key, value.waveLdsMemoryBarriers);
        append(key, value.float32DenormPreserve);
        append(key, value.exactRobustLoads);
        append(key, value.fusedExactArithmetic);
        append(key, value.largePixelFunctionLdsBuffer);
        append(key, value.pixelFunctionStorageDwords);
        append(key, value.deviceScopeLdsMemoryBarriers);
        append(key, value.ldsLockFences);
        append(key, value.deviceAtomicWorkgroupMemoryBarriers);
        append(key, value.meshWindowBuffer);
        append(key, value.hostInterpolationFirst);
        append(key, value.shaderImageMinLod);
        append(key, value.float16WidenNans);
        append(key, value.float16NarrowNans);
        append(key, value.float16HostNans);
        append(key, value.meshInlineFunctions);
        append(key, value.spannedShuffleThroughMemory);
        append(key, value.spannedUnreachableStays);
        append(key, value.spannedUnreachableVerify);
        append(key, value.bindlessImages);
        append(key, value.twoLaneSpanReadInline);
        append(key, value.allowBdaLookupUnroll);
    }
};

}

#endif
