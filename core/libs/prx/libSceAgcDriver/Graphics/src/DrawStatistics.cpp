#include "prx/libSceAgcDriver/Graphics/include/DrawStatistics.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include <algorithm>
#include <atomic>
#include <map>
#include <tuple>

namespace AgcDriver::Graphics {

namespace {

constexpr std::uint32_t BlockQueries = 256;
constexpr std::size_t DrawsAhead = 64;
constexpr std::size_t WholeRepeats = 3;
constexpr std::size_t ProbeRepeats = 2;
constexpr VkQueryPipelineStatisticFlags VertexDrawStatistics = VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT | VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT | VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT | VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;

std::atomic<bool> requested{false};
bool requestedMeshQueries = false;
std::vector<DrawProbe> requestedProbes;

void add(std::optional<std::uint64_t>& sum, const std::optional<std::uint64_t>& value) {
    if (value) sum = sum.value_or(0) + *value;
}

DrawCounts::StencilFace stencilFace(const VkStencilOpState& face) {
    return {static_cast<std::uint32_t>(face.compareOp), face.reference, face.compareMask, face.writeMask};
}

DrawCounts::State stateOf(const State& state) {
    DrawCounts::State described;
    described.extent = {state.renderExtent.width, state.renderExtent.height};
    described.viewport = {state.viewport.x, state.viewport.y, state.viewport.width, state.viewport.height, state.viewport.minDepth, state.viewport.maxDepth};
    described.scissor = {state.scissor.offset.x, state.scissor.offset.y, state.scissor.extent.width, state.scissor.extent.height};
    described.cullMode = state.cullMode;
    described.frontFace = static_cast<std::uint32_t>(state.frontFace);
    for (const auto& blend : state.blends) described.writeMasks.push_back(blend.colorWriteMask);
    if (!state.depth.has_value()) return described;
    if (state.depthTest) described.depthCompare = static_cast<std::uint32_t>(state.depthCompare);
    described.depthWrite = state.depthTest && state.depthWrite;
    if (state.depthBoundsTest) described.depthBounds = {state.minDepthBounds, state.maxDepthBounds};
    if (state.stencilTest) described.stencil = {stencilFace(state.stencilFront), stencilFace(state.stencilBack)};
    return described;
}

DrawCounts::Arguments argumentsOf(const Pm4::DrawParameters& parameters) {
    DrawCounts::Arguments arguments;
    if (const auto& indirect = parameters.indirect) {
        arguments.words = indirect->recordBytes / static_cast<std::uint32_t>(sizeof(std::uint32_t));
        arguments.address = indirect->arguments;
        arguments.stride = indirect->stride;
        arguments.records = indirect->count;
        if (indirect->countIndirect) arguments.countAddress = indirect->countAddress;
        return arguments;
    }
    arguments.records = 1;
    if (parameters.indexed) {
        arguments.words = 5;
        arguments.direct = {parameters.indexCount, parameters.instanceCount, 0, parameters.firstVertex, parameters.firstInstance};
        return arguments;
    }
    arguments.words = 4;
    arguments.direct = {parameters.indexCount, parameters.instanceCount, parameters.firstVertex, parameters.firstInstance};
    return arguments;
}

}

void DrawStatistics::Request(std::span<const DrawProbe> probes, bool meshQueries) {
    requestedProbes.assign(probes.begin(), probes.end());
    requestedMeshQueries = meshQueries;
    requested.store(true, std::memory_order_release);
}

bool DrawStatistics::Requested() {
    return requested.load(std::memory_order_acquire);
}

bool DrawStatistics::WithMeshQueries() {
    return Requested() && requestedMeshQueries;
}

std::span<const DrawProbe> DrawStatistics::Probes() {
    return Requested() ? std::span<const DrawProbe>(requestedProbes) : std::span<const DrawProbe>{};
}

DrawStatistics::DrawStatistics(const Context& context, bool pipelineStatistics, bool meshQueries) : device(context.device), pipelineStatistics(pipelineStatistics), meshQueries(meshQueries), precise(context.occlusionQueryPrecise),
    create(context.Function<PFN_vkCreateQueryPool>("vkCreateQueryPool")), destroy(context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")),
    results(context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")), begin(context.Function<PFN_vkCmdBeginQuery>("vkCmdBeginQuery")), end(context.Function<PFN_vkCmdEndQuery>("vkCmdEndQuery")) {}

DrawStatistics::~DrawStatistics() {
    for (const auto& pools : blocks) {
        for (const auto pool : pools) destroy(device, pool, nullptr);
    }
    for (const auto pool : repeatPools) destroy(device, pool, nullptr);
}

VkQueryPool DrawStatistics::createPool(VkQueryType type, VkQueryPipelineStatisticFlags statistics) const {
    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType = type;
    info.queryCount = BlockQueries;
    info.pipelineStatistics = statistics;
    VkQueryPool pool = VK_NULL_HANDLE;
    Check(create(device, &info, nullptr, &pool), "vkCreateQueryPool draw statistics");
    return pool;
}

DrawStatistics::Pools DrawStatistics::createPools() const {
    Pools pools{};
    if (pipelineStatistics) {
        pools[VertexDraws] = createPool(VK_QUERY_TYPE_PIPELINE_STATISTICS, VertexDrawStatistics);
        pools[MeshDraws] = createPool(VK_QUERY_TYPE_PIPELINE_STATISTICS, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT | (meshQueries ? VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT : 0u));
    }
    if (meshQueries) pools[MeshPrimitives] = createPool(VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT, 0);
    pools[Samples] = createPool(VK_QUERY_TYPE_OCCLUSION, 0);
    return pools;
}

void DrawStatistics::reset(const Context& context, std::span<const VkQueryPool> pools) {
    if (pools.empty()) return;
    CommandBatch batch(context);
    const auto resetPool = context.Function<PFN_vkCmdResetQueryPool>("vkCmdResetQueryPool");
    for (const auto pool : pools) {
        if (pool != VK_NULL_HANDLE) resetPool(batch.Handle(), pool, 0, BlockQueries);
    }
    batch.SubmitAndWait();
}

void DrawStatistics::reserve(const Context& context) {
    const auto blocksFor = [](std::size_t queries) { return (queries + BlockQueries - 1) / BlockQueries; };
    std::unique_lock lock(mutex);
    const auto wantedBlocks = blocksFor(hostDraws.size() + DrawsAhead);
    const auto wantedRepeatPools = blocksFor(repeatedDraws.size() + DrawsAhead * (WholeRepeats + ProbeRepeats * Probes().size()));
    if (wantedBlocks <= blocks.size() && wantedRepeatPools <= repeatPools.size()) return;
    const auto knownRepeatPools = repeatPools.size();
    const auto knownBlocks = blocks.size();
    lock.unlock();
    std::vector<Pools> addedBlocks;
    std::vector<VkQueryPool> added;
    for (auto repeatPool = knownRepeatPools; repeatPool < wantedRepeatPools; ++repeatPool) added.push_back(createPool(VK_QUERY_TYPE_OCCLUSION, 0));
    const auto addedRepeatPools = added.size();
    for (auto block = knownBlocks; block < wantedBlocks; ++block) {
        const auto& pools = addedBlocks.emplace_back(createPools());
        added.insert(added.end(), pools.begin(), pools.end());
    }
    reset(context, added);
    lock.lock();
    repeatPools.insert(repeatPools.end(), added.begin(), added.begin() + static_cast<std::ptrdiff_t>(addedRepeatPools));
    blocks.insert(blocks.end(), addedBlocks.begin(), addedBlocks.end());
}

DrawStatistics::Scope::Scope(const Context& context, VkCommandBuffer commands, const DrawTraceContext* draw, bool mesh) : commands(commands) {
    if (context.drawStatistics == nullptr || draw == nullptr) return;
    auto& owner = *context.drawStatistics;
    {
        std::lock_guard lock(owner.mutex);
        const auto index = owner.hostDraws.size();
        if (index < owner.blocks.size() * BlockQueries) {
            const auto& block = owner.blocks[index / BlockQueries];
            const bool titleCounts = context.recorder != nullptr && context.recorder->CountingSamples();
            query = static_cast<std::uint32_t>(index % BlockQueries);
            pools = {block[mesh ? MeshDraws : VertexDraws], mesh ? block[MeshPrimitives] : VK_NULL_HANDLE, titleCounts ? VK_NULL_HANDLE : block[Samples]};
        }
        HostDraw host;
        host.draw.queue = draw->queue;
        host.draw.submission = draw->submission;
        host.draw.offset = draw->offset;
        host.draw.mesh = mesh;
        host.pools = pools;
        host.query = query;
        owner.hostDraws.push_back(std::move(host));
    }
    statistics = &owner;
    begin();
}

DrawStatistics::Scope::Scope(DrawStatistics& owner, VkCommandBuffer commands, const DrawTraceContext& draw, Repeat repeat, std::size_t probe) : statistics(&owner), commands(commands) {
    {
        std::lock_guard lock(owner.mutex);
        const auto index = owner.repeatedDraws.size();
        if (index < owner.repeatPools.size() * BlockQueries) {
            query = static_cast<std::uint32_t>(index % BlockQueries);
            pools[2] = owner.repeatPools[index / BlockQueries];
        }
        owner.repeatedDraws.push_back({draw.queue, draw.submission, draw.offset, repeat, probe, pools[2], query});
    }
    begin();
}

void DrawStatistics::Scope::begin() {
    for (std::size_t pool = 0; pool < pools.size(); ++pool) {
        if (pools[pool] != VK_NULL_HANDLE) statistics->begin(commands, pools[pool], query, pool == 2 && statistics->precise ? VK_QUERY_CONTROL_PRECISE_BIT : 0u);
    }
}

DrawStatistics::Scope::~Scope() {
    if (statistics == nullptr) return;
    for (const auto pool : pools) {
        if (pool != VK_NULL_HANDLE) statistics->end(commands, pool, query);
    }
}

std::optional<std::vector<std::uint64_t>> DrawStatistics::read(VkQueryPool pool, std::uint32_t query, std::size_t values) const {
    if (pool == VK_NULL_HANDLE) return std::nullopt;
    std::vector<std::uint64_t> words(values + 1);
    const auto status = results(device, pool, query, 1, words.size() * sizeof(std::uint64_t), words.data(), words.size() * sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (status != VK_NOT_READY) Check(status, "vkGetQueryPoolResults draw statistics");
    if (words.back() == 0) return std::nullopt;
    return words;
}

void DrawStatistics::Note(const Context& context, std::uint32_t queue, std::uint64_t submission, std::uint64_t offset, const State& state, const Pm4::DrawParameters& parameters) {
    reserve(context);
    DrawCounts draw;
    draw.queue = queue;
    draw.submission = submission;
    draw.offset = offset;
    draw.mesh = state.stages.mesh.has_value();
    draw.arguments = argumentsOf(parameters);
    draw.state = stateOf(state);
    std::lock_guard lock(mutex);
    notedDraws.push_back(std::move(draw));
}

std::vector<DrawCounts> DrawStatistics::Take(const Context& context) {
    std::unique_lock lock(mutex);
    std::vector<DrawCounts> taken;
    std::map<std::tuple<std::uint32_t, std::uint64_t, std::uint64_t>, std::size_t> known;
    const auto place = [&](const DrawCounts& draw) -> DrawCounts& {
        const auto [found, added] = known.try_emplace({draw.queue, draw.submission, draw.offset}, taken.size());
        if (added) taken.push_back(draw);
        return taken[found->second];
    };
    for (const auto& noted : notedDraws) place(noted);
    for (const auto& host : hostDraws) {
        auto& draw = place(host.draw);
        ++draw.hostDraws;
        if (host.draw.mesh) {
            if (const auto counts = read(host.pools[0], host.query, meshQueries ? 2 : 1)) {
                add(draw.pixels, counts->at(0));
                if (meshQueries) add(draw.invocations, counts->at(1));
            }
            if (const auto counts = read(host.pools[1], host.query, 1)) add(draw.primitives, counts->at(0));
        } else if (const auto counts = read(host.pools[0], host.query, 4)) {
            add(draw.invocations, counts->at(0));
            add(draw.primitives, counts->at(1));
            add(draw.afterClipping, counts->at(2));
            add(draw.pixels, counts->at(3));
        }
        if (const auto counts = read(host.pools[2], host.query, 1)) add(draw.samples, counts->at(0));
    }
    for (auto& draw : taken) {
        draw.covers.resize(Probes().size());
        draw.passes.resize(Probes().size());
    }
    const auto sumOf = [](DrawCounts& draw, const RepeatedDraw& repeated) -> std::optional<std::uint64_t>& {
        switch (repeated.repeat) {
            case Repeat::Unculled: return draw.unculled;
            case Repeat::Untested: return draw.untested;
            case Repeat::Tested: return draw.tested;
            case Repeat::Covers: return draw.covers[repeated.probe];
            case Repeat::Passes: break;
        }
        return draw.passes[repeated.probe];
    };
    for (const auto& repeated : repeatedDraws) {
        const auto found = known.find({repeated.queue, repeated.submission, repeated.offset});
        if (found == known.end()) continue;
        if (const auto counts = read(repeated.pool, repeated.query, 1)) add(sumOf(taken[found->second], repeated), counts->at(0));
    }
    std::vector<VkQueryPool> used;
    for (std::size_t block = 0; block < blocks.size() && block * BlockQueries < hostDraws.size(); ++block) used.insert(used.end(), blocks[block].begin(), blocks[block].end());
    for (std::size_t pool = 0; pool < repeatPools.size() && pool * BlockQueries < repeatedDraws.size(); ++pool) used.push_back(repeatPools[pool]);
    notedDraws.clear();
    hostDraws.clear();
    repeatedDraws.clear();
    lock.unlock();
    reset(context, used);
    return taken;
}

}
