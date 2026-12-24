#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <cstddef>
#include <exception>
#include <functional>
#include <optional>
#include <utility>
#include <vector>
#include "SceTypes.hpp"
#include "SceShaders.hpp"

namespace AgcDriver {

void Submit(const Packet* packet, std::uint32_t queue);

class IPacketObserver;

struct AwaitedWait {
    std::uint64_t address = 0;
    std::uint64_t reference = 0;
    std::uint64_t mask = 0;
    std::uint32_t function = 0;
    std::uint32_t bytes = 0;
    std::uint32_t queue = 0;
};

struct StoredLabel {
    std::uint64_t address = 0;
    std::uint32_t value = 0;
};

struct RetiredOwners {
    std::uint64_t color = 0;
    std::uint64_t depthOwners = 0;
    std::uint64_t depthSurfaces = 0;
    std::uint64_t depthPlanes = 0;
};

struct WorkCounters {
    std::uint64_t draws = 0;
    std::uint64_t dispatches = 0;
    std::uint64_t stampedBatches = 0;
    std::uint64_t stampedNanoseconds = 0;
    bool batchStamps = false;
};

struct DrawProbe {
    float x = 0;
    float y = 0;
};

struct DrawCounts {
    struct StencilFace {
        std::uint32_t compare = 0;
        std::uint32_t reference = 0;
        std::uint32_t compareMask = 0;
        std::uint32_t writeMask = 0;
    };
    struct Arguments {
        std::array<std::uint32_t, 5> direct{};
        std::uint32_t words = 0;
        std::uint64_t address = 0;
        std::uint32_t stride = 0;
        std::uint32_t records = 0;
        std::uint64_t countAddress = 0;
    };
    struct State {
        std::array<std::uint32_t, 2> extent{};
        std::array<float, 6> viewport{};
        std::array<std::int64_t, 4> scissor{};
        std::optional<std::uint32_t> depthCompare;
        bool depthWrite = false;
        std::optional<std::array<float, 2>> depthBounds;
        std::optional<std::array<StencilFace, 2>> stencil;
        std::uint32_t cullMode = 0;
        std::uint32_t frontFace = 0;
        std::vector<std::uint32_t> writeMasks;
    };
    std::uint32_t queue = 0;
    std::uint64_t submission = 0;
    std::uint64_t offset = 0;
    bool mesh = false;
    std::uint64_t hostDraws = 0;
    std::optional<std::uint64_t> invocations;
    std::optional<std::uint64_t> primitives;
    std::optional<std::uint64_t> afterClipping;
    std::optional<std::uint64_t> pixels;
    std::optional<std::uint64_t> samples;
    std::vector<std::optional<std::uint64_t>> covers;
    std::vector<std::optional<std::uint64_t>> passes;
    std::optional<Arguments> arguments;
    std::optional<State> state;
};

struct DrawProfileTotals {
    static constexpr std::size_t MaxPhases = 16;
    bool enabled = false;
    std::uint64_t draws = 0;
    std::uint64_t drawPacketNanoseconds = 0;
    std::uint64_t dispatchPacketNanoseconds = 0;
    std::size_t phases = 0;
    std::array<const char*, MaxPhases> phaseNames{};
    std::array<double, MaxPhases> phaseMicroseconds{};
};

struct UnsettledQueue {
    std::uint32_t queue = 0;
    bool executing = false;
    std::uint64_t dword = 0;
    std::uint32_t opcode = 0;
    std::array<char, 32> packet{};
    std::uint64_t pending = 0;
};

struct PipelineBuildInFlight {
    std::uint64_t program = 0;
    std::uint64_t words = 0;
    std::uint64_t milliseconds = 0;
    bool ahead = false;
};

struct UnsettledState {
    static constexpr std::size_t MaxQueues = 16;
    static constexpr std::size_t MaxBuilds = 8;
    std::array<UnsettledQueue, MaxQueues> running{};
    std::size_t runningCount = 0;
    std::array<PipelineBuildInFlight, MaxBuilds> builds{};
    std::size_t buildCount = 0;
    std::uint64_t uncommittedQueue0 = 0;
    std::uint32_t runningWorkers = 0;
    std::uint32_t orderHolders = 0;
    bool drawPipelineBusy = false;
    bool drawFinisherBusy = false;
    bool queuedLabelsPending = false;
    bool completionsPending = false;
};

}

extern "C" void AgcDriverPrepareCommandWrite_nid_no_patch(std::uint64_t address, std::size_t bytes);
extern "C" void AgcDriverFlushGuestMemory_nid_no_patch(std::uint64_t address, std::size_t bytes, std::exception_ptr* failure);
extern "C" void AgcDriverFinishReadsOver_nid_no_patch(const std::pair<std::uint64_t, std::uint64_t>* ranges, std::size_t count, bool* waited, std::exception_ptr* failure);
extern "C" void AgcDriverObserveAcceptance_nid_no_patch(void (*accepted)(void* context), void* context);
extern "C" void AgcDriverLoadDepthPlanes_nid_no_patch(const std::pair<std::uint64_t, std::uint64_t>* planes, std::size_t count, std::exception_ptr* failure);
extern "C" std::uint64_t AgcDriverDepthPlanesLoaded_nid_no_patch();
extern "C" void AgcDriverReadDrawnDepth16_nid_no_patch(std::uint64_t* after, const std::function<void(std::uint64_t address, std::span<const std::byte> bytes)>* visit, std::exception_ptr* failure);
extern "C" void AgcDriverGpuOwnedRanges_nid_no_patch(std::uint64_t address, std::size_t bytes, std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges, std::exception_ptr* failure);
extern "C" void AgcDriverResidentOwnersOver_nid_no_patch(std::uint64_t address, std::size_t bytes, bool gpuOnly, std::size_t* owners, std::exception_ptr* failure);
extern "C" void AgcDriverGuestMemoryChangedSince_nid_no_patch(std::uint64_t address, std::size_t bytes, std::uint64_t since, std::vector<std::pair<std::uint64_t, std::uint64_t>>& changed, std::uint64_t* generation, std::exception_ptr* failure);
extern "C" void AgcDriverRetireGpuOwners_nid_no_patch(std::uint64_t address, std::size_t bytes, AgcDriver::RetiredOwners* retired, std::exception_ptr* failure);
extern "C" void AgcDriverOmitGpuOwnersForTest_nid_no_patch(bool omit);
extern "C" void AgcDriverGuestMemoryTransaction_nid_no_patch(void (*body)(void* context), void* context, std::exception_ptr* failure);
extern "C" void AgcDriverSetGuestMemoryTransactionHookForTest_nid_no_patch(void (*hook)());
extern "C" void AgcDriverWaitIdle_nid_postfix();
extern "C" void AgcDriverResetReplayQueueState_nid_no_patch();
extern "C" void AgcDriverSetPacketObserver_nid_no_patch(AgcDriver::IPacketObserver* observer, std::exception_ptr* failure);
extern "C" void AgcDriverFinishObservedWork_nid_no_patch(std::uint32_t queue, std::exception_ptr* failure);
extern "C" void AgcDriverCountDraws_nid_no_patch(std::span<const AgcDriver::DrawProbe> probes);
extern "C" void AgcDriverTakeDrawCounts_nid_no_patch(std::vector<AgcDriver::DrawCounts>& counts, std::exception_ptr* failure);
extern "C" void AgcDriverWaitSubmissionPaced_nid_postfix(std::uint32_t milliseconds);
extern "C" void AgcDriverSubmitGraphics_nid_postfix(std::uint32_t* commands, std::uint32_t dwords);
extern "C" void AgcDriverUseGcnShaders_nid_postfix();
extern "C" void AgcDriverRaiseWorkerThreadPriority_nid_postfix(const char* role);
extern "C" void AgcDriverLockVulkanLoader_nid_postfix();
extern "C" void AgcDriverUnlockVulkanLoader_nid_postfix();
extern "C" void AgcDriverShutdown_nid_postfix();
extern "C" void AgcDriverRequestScreenshot_nid_postfix();
extern "C" void AgcDriverTracePresent_nid_postfix(std::uint32_t width, std::uint32_t height);
extern "C" void AgcDriverWaitForVideoOutReopen_nid_no_patch(std::uint32_t handle, std::uint64_t address, std::size_t bytes);
extern "C" void AgcDriverSuspendPoint_nid_postfix();
extern "C" void AgcDriverWaitGnmSubmissionPaced_nid_postfix(std::uint32_t milliseconds);
extern "C" void AgcDriverSerialProgress_nid_postfix(std::uint64_t* accepted, std::uint64_t* completed);
extern "C" bool AgcDriverHoldSettled_nid_postfix(std::int64_t milliseconds);
extern "C" void AgcDriverReleaseSettled_nid_postfix();
extern "C" bool AgcDriverSettledHeld_nid_postfix();
extern "C" bool AgcDriverSettled_nid_postfix();
extern "C" void AgcDriverUnsettledState_nid_postfix(AgcDriver::UnsettledState* state);
extern "C" std::size_t AgcDriverAwaitedWaits_nid_postfix(AgcDriver::AwaitedWait* waits, std::size_t capacity);
extern "C" bool AgcDriverAwaitedStorePending_nid_no_patch(const AgcDriver::AwaitedWait& wait);
extern "C" void AgcDriverTrackLabelStores_nid_no_patch();
extern "C" void AgcDriverTakeLabelStores_nid_no_patch(std::vector<AgcDriver::StoredLabel>& stores);
extern "C" void AgcDriverTrackRewindTails_nid_postfix();
extern "C" bool AgcDriverRewindTailsUnread_nid_postfix();
extern "C" void AgcDriverCheckFailure_nid_postfix();
extern "C" void AgcDriverWaitForPipelineJournal_nid_postfix();
extern "C" void AgcDriverPipelineBuildProgress_nid_no_patch(std::uint64_t* building, std::uint64_t* built, std::uint64_t* replayDone, std::uint64_t* replayTotal);
extern "C" std::uint64_t AgcDriverDispatchesAdoptedAhead_nid_postfix();
extern "C" std::uint64_t AgcDriverDispatchesRejectedAhead_nid_postfix();
extern "C" void AgcDriverWorkCounters_nid_postfix(AgcDriver::WorkCounters* counters);
extern "C" void AgcDriverRequestBatchStamps_nid_postfix();
extern "C" void AgcDriverDrawProfileTotals_nid_no_patch(AgcDriver::DrawProfileTotals* totals);
extern "C" void AgcDriverSetAheadAdoptHook_nid_postfix(void (*hook)());
extern "C" void AgcDriverRegisterShader_nid_postfix(const Shader* shader);
extern "C" std::uint32_t AgcDriverInstructionWords_nid_postfix(std::span<const std::uint32_t> code, std::uint32_t index);
extern "C" void AgcDriverResolveShaderAbi_nid_postfix(const Shader* shader, std::span<const ShaderRegister> context, std::span<const ShaderRegister> primitive);
extern "C" void AgcDriverResolveGraphicsStagesAbi_nid_postfix(std::span<const Shader* const> stages, std::span<const ShaderRegister> context, std::span<const ShaderRegister> primitive);
extern "C" void AgcDriverResolveGraphicsAbi_nid_postfix(const Shader* vertex, const Shader* pixel, std::uint32_t primitiveType);
extern "C" void* AgcDriverStaticTable_nid_postfix();

#endif
