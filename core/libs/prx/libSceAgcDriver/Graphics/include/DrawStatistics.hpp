#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_DRAWSTATISTICS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_DRAWSTATISTICS_HPP

#include "Context.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace AgcDriver::Pm4 {

struct DrawParameters;

}

namespace AgcDriver::Graphics {

struct DrawTraceContext;
struct State;

class DrawStatistics {
public:
    class Scope {
    public:
        Scope(const Context& context, VkCommandBuffer commands, const DrawTraceContext* draw, bool mesh);
        Scope(DrawStatistics& statistics, VkCommandBuffer commands, const DrawTraceContext& draw, std::size_t probe, bool tested);
        ~Scope();
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        void begin();

        DrawStatistics* statistics = nullptr;
        VkCommandBuffer commands;
        std::array<VkQueryPool, 3> pools{};
        std::uint32_t query = 0;
    };

    static void Request(std::span<const DrawProbe> probes);
    static bool Requested();
    static std::span<const DrawProbe> Probes();

    DrawStatistics(const Context& context, bool meshQueries);
    ~DrawStatistics();
    DrawStatistics(const DrawStatistics&) = delete;
    DrawStatistics& operator=(const DrawStatistics&) = delete;

    void Note(std::uint32_t queue, std::uint64_t submission, std::uint64_t offset, const State& state, const Pm4::DrawParameters& parameters);
    std::vector<DrawCounts> Take();

private:
    enum Kind : std::size_t { VertexDraws, MeshDraws, MeshPrimitives, Samples, Kinds };
    using Pools = std::array<VkQueryPool, Kinds>;

    struct HostDraw {
        DrawCounts draw;
        std::array<VkQueryPool, 3> pools{};
        std::uint32_t query = 0;
    };

    struct ProbedDraw {
        std::uint32_t queue = 0;
        std::uint64_t submission = 0;
        std::uint64_t offset = 0;
        std::size_t probe = 0;
        bool tested = false;
        VkQueryPool pool = VK_NULL_HANDLE;
        std::uint32_t query = 0;
    };

    VkQueryPool createPool(VkQueryType type, VkQueryPipelineStatisticFlags statistics) const;
    void addPools();
    std::optional<std::vector<std::uint64_t>> read(VkQueryPool pool, std::uint32_t query, std::size_t values) const;

    VkDevice device;
    bool meshQueries;
    bool precise;
    PFN_vkCreateQueryPool create;
    PFN_vkDestroyQueryPool destroy;
    PFN_vkResetQueryPoolEXT reset;
    PFN_vkGetQueryPoolResults results;
    PFN_vkCmdBeginQuery begin;
    PFN_vkCmdEndQuery end;
    std::mutex mutex;
    std::vector<Pools> blocks;
    std::vector<DrawCounts> notedDraws;
    std::vector<HostDraw> hostDraws;
    std::vector<VkQueryPool> probePools;
    std::vector<ProbedDraw> probedDraws;
};

}

#endif
