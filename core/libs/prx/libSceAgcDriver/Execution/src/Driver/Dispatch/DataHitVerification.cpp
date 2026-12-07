#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace AgcDriver::DriverDetail {

void Driver::verifyDataHit(const ShaderSnapshot& snapshot, std::size_t codeOffset, ShaderRecompiler::RecompileRequest request, std::span<const ShaderRecompiler::MemoryRegion> memory, std::uint64_t address, const DispatchVariant& variant, std::span<const std::uint32_t> liveWords, const ShaderRecompiler::RecompileResult& patched) {
    const auto fail = [&](const char* what, std::size_t position, std::size_t slot) {
        std::fprintf(stderr, "[dispatch-cache] APS5_VERIFY_DATA_HITS: %s disagrees (program 0x%llx, position %zu, slot %zu)\n", what, static_cast<unsigned long long>(address), position, slot);
        std::fflush(stderr);
        std::abort();
    };
    auto verifyMemory = std::make_shared<ShaderMemory>(memory, &queryPendingWrite, &observePendingWrite, hookWaitCounter(), &QueryPendingSpan);
    std::shared_ptr<const PreparedShaderState::UserDataLink> linking;
    auto invocation = InvocationFor(snapshot, codeOffset, request, false, &linking);
    const auto capture = CaptureInvocation(*verifyMemory, snapshot, codeOffset, request, invocation, &linking);
    const auto regions = verifyMemory->Regions();
    request.context.memory = regions;
    const auto result = invocation.Materialize(*capture);
    std::vector<std::pair<std::uint64_t, std::uint32_t>> fresh, reused;
    for (const auto& region : dispatchRegions(memory, regions, linking.get())) {
        for (std::size_t word = 0; (word + 1) * sizeof(std::uint32_t) <= region.bytes.size(); ++word) {
            std::uint32_t value = 0;
            std::memcpy(&value, region.bytes.data() + word * sizeof(std::uint32_t), sizeof(value));
            fresh.emplace_back(region.guestAddress + word * sizeof(std::uint32_t), value);
        }
    }
    std::size_t position = 0;
    for (std::size_t run = 0; run < variant.runs.size(); ++run) {
        for (auto at = variant.runs[run].first; at < variant.runs[run].second; at += sizeof(std::uint32_t), ++position) {
            if (position >= liveWords.size()) fail("the read set", position, run);
            reused.emplace_back(at, liveWords[position]);
        }
    }
    if (position != liveWords.size()) fail("the read set", position, variant.runs.size());
    std::sort(fresh.begin(), fresh.end());
    fresh.erase(std::unique(fresh.begin(), fresh.end()), fresh.end());
    std::sort(reused.begin(), reused.end());
    reused.erase(std::unique(reused.begin(), reused.end()), reused.end());
    if (fresh.size() != reused.size()) fail("the read set", fresh.size(), reused.size());
    for (std::size_t word = 0; word < fresh.size(); ++word) {
        if (fresh[word].first != reused[word].first) fail("the read set", word, 0);
        if (fresh[word].second != reused[word].second) fail("the captured bytes", word, 0);
    }
    if (result->variantId != patched.variantId) fail("the variant", 0, 0);
    if (result->bindings.size() != patched.bindings.size() || result->pushConstants != patched.pushConstants) fail("the bindings", 0, 0);
    for (std::size_t b = 0; b < result->bindings.size(); ++b) {
        const auto& fresh = result->bindings[b];
        const auto& reused = patched.bindings[b];
        if (fresh.kind != reused.kind || fresh.role != reused.role || fresh.binding != reused.binding || fresh.count != reused.count || fresh.guestDescriptor != reused.guestDescriptor) fail("the bindings", b, 0);
    }
    std::lock_guard cacheLock(dispatchCacheMutex);
    ++entryCounters.dataVerified;
}

}
