#ifndef CORE_SHADER_RECOMPILER_OPTIMIZATION_RESOURCEPROGRAM_HPP
#define CORE_SHADER_RECOMPILER_OPTIMIZATION_RESOURCEPROGRAM_HPP

#include "Recompiler.hpp"
#include "IntermediateRepresentation/IrProgram.hpp"
#include "Optimization/SrtWalker.hpp"
#include <cstdint>
#include <memory>

namespace ShaderRecompiler {

struct PreparedControlFlow;
struct SourceEntry;
class ShaderPreparationContext {
public:
    [[nodiscard]] std::shared_ptr<const PreparedControlFlow> AcquireFrontend(const RecompileRequest& request);
    [[nodiscard]] std::uint32_t ResourcePrograms() const;

private:
    friend IrProgram PrepareResourceProgram(const RecompileRequest& request, ShaderPreparationContext* preparation);
    friend struct PreparedInterface;
    std::shared_ptr<const PreparedControlFlow> frontend;
    std::shared_ptr<SourceEntry> interfaceSource;
    std::unique_ptr<IrProgram> interfaceProgram;
    std::uint32_t resourcePrograms = 0;
};

[[nodiscard]] IrProgram PrepareResourceProgram(const RecompileRequest& request);
[[nodiscard]] IrProgram PrepareResourceProgram(const RecompileRequest& request, ShaderPreparationContext* preparation);
[[nodiscard]] std::uint64_t FrontEndBuilds();
[[nodiscard]] std::shared_ptr<const IrResourcePlan> GetResourcePlan(const RecompileRequest& request);
[[nodiscard]] std::uint64_t ResourcePlanBytes(const IrResourcePlan& plan);

struct ResourceCapture {
    std::shared_ptr<const IrResourcePlan> plan;
    ResourceSnapshot snapshot;
    // The cache entry the plan belongs to; null when the request bypasses the cache.
    std::shared_ptr<SourceEntry> source;
    // The walk's read addresses when the plan has pure flat slots (the leaf of each pure slot,
    // and every other read sorted and deduplicated); empty otherwise.
    SrtReadTrace readTrace;
    SrtUserDataUse userDataUse;
    // APS5_PROFILE_DRAW: what CaptureResources spent resolving the source (the stage inputs, the
    // key over the code, the plan) before the walk.
    std::uint64_t sourceNanoseconds = 0;
    bool runtimeBufferDescriptors = false;
};
[[nodiscard]] std::shared_ptr<const ResourceCapture> CaptureResources(const RecompileRequest& request, const SrtRuntime& runtime);

// The resolved source of a request (its cache entry with the plan built), for a driver that
// memoizes it per registered shader: ResolveSource is what CaptureResources does before the walk
// (the stage input validation, the key over the code, the lookup, the first-sight plan build), and
// the overload below captures over a handle without repeating it. A handle stays valid for every
// request with the same code and the same cache key fields (RecompileCacheKey::ContextHash plus
// the target); the vertex stages' input validation is repeated per capture because it reads V#
// fields the key does not cover. Null for a request that bypasses the cache (useCache false).
struct CompiledVariant;
struct SourceHandle {
    std::shared_ptr<SourceEntry> source;
    std::shared_ptr<const CompiledVariant> artifact;
    std::vector<std::uint64_t> staticKey;
    bool gcnGuestShaders = false;
};
class PreparedShaderInvocation {
public:
    static std::optional<PreparedShaderInvocation> TryCreate(const RecompileRequest& request, const std::shared_ptr<const SourceHandle>& handle);
    static std::optional<PreparedShaderInvocation> TryCreate(const RecompileRequest& request, const std::shared_ptr<const SourceHandle>& handle, std::span<const std::uint64_t> key);
    const RecompileRequest& Request() const { return request; }
    std::shared_ptr<const ResourceCapture> Capture(const SrtRuntime& runtime) const;
    std::shared_ptr<const RecompileResult> Materialize(const ResourceCapture& capture) const;
    [[nodiscard]] std::shared_ptr<const RecompileResult> MaterializeIfMemoized(const ResourceCapture& capture, bool* contended = nullptr) const;
    [[nodiscard]] PreparedShaderInvocation Rebound(const RecompileRequest& request) const;
    [[nodiscard]] std::uint64_t SnapshotKey(const ResourceCapture& capture) const;

private:
    PreparedShaderInvocation(const RecompileRequest& request, const std::shared_ptr<const SourceHandle>& handle);
    RecompileRequest request;
    std::shared_ptr<const SourceHandle> handle;
};
[[nodiscard]] std::span<const std::uint32_t> GetPreparedCode(const SourceHandle& handle);
[[nodiscard]] std::shared_ptr<const SourceHandle> PrepareShader(const RecompileRequest& request);
[[nodiscard]] std::shared_ptr<const SourceHandle> PrepareShader(const RecompileRequest& request, ShaderPreparationContext* preparation);
[[nodiscard]] bool MatchesPreparedShader(const RecompileRequest& request, const SourceHandle& handle);
void BuildPreparedShaderKey(const RecompileRequest& request, std::vector<std::uint64_t>& key);
[[nodiscard]] bool MatchesPreparedShader(const RecompileRequest& request, const SourceHandle& handle, std::span<const std::uint64_t> key);
[[nodiscard]] const CompiledShaderArtifact& GetPreparedArtifact(const SourceHandle& handle);
[[nodiscard]] std::shared_ptr<const RecompileResult> RegistrationResult(const RecompileRequest& request, const SourceHandle& handle);
[[nodiscard]] std::shared_ptr<const RecompileResult> MaterializeShader(const RecompileRequest& request, const ResourceCapture& capture, const SourceHandle& handle);
struct RecordedBinding {
    std::uint32_t descriptorSet = 0;
    std::uint32_t binding = 0;
    DescriptorKind kind{};
    DescriptorRole role{};
    std::uint32_t count = 0;
    bool operator==(const RecordedBinding&) const = default;
};
// The numbering of the constants and image modes a recorded specialization uses. 0 is the numbering of the builds
// before layouts were recorded (128 descriptor slots per binding kind, no unnormalized-scaled, gather-border or
// descriptor-query constants, fewer image modes); such a record is renumbered before it is used.
inline constexpr std::uint32_t RecordedConstantLayout = 1u;
struct RecordedSpecialization {
    std::shared_ptr<const ModuleSpecialization> module;
    std::vector<RecordedBinding> bindings;
    std::uint32_t pushConstantBytes = 0;
    std::uint32_t layout = RecordedConstantLayout;
};
enum class RecordedRefusal : std::uint8_t {
    None,
    NotCompute,
    SpecializationIds,
    BindingShape,
    PushConstants,
    Classes
};
struct RecordedMaterialization {
    std::shared_ptr<const RecompileResult> result;
    RecordedRefusal refusal = RecordedRefusal::None;
    // Set for a record of an earlier constant layout; filledIds counts the constants that build had no value for, given 0.
    bool renumbered = false;
    std::uint32_t filledIds = 0;
};
[[nodiscard]] std::vector<RecordedBinding> RecordedBindingsOf(const RecompileResult& result);
[[nodiscard]] RecordedMaterialization MaterializeRecordedSpecialization(const RecompileRequest& request, const SourceHandle& handle, const RecordedSpecialization& recorded);
[[nodiscard]] std::shared_ptr<const SourceHandle> ResolveSource(const RecompileRequest& request);
void ReleaseUndrawnResourcePlan(const SourceHandle& handle);
[[nodiscard]] std::shared_ptr<const ResourceCapture> CaptureResources(const RecompileRequest& request, const SrtRuntime& runtime, const SourceHandle& handle);

}

#endif
