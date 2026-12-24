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
#include <vector>

namespace AgcDriver::Graphics {

struct DrawTraceContext;

class DrawStatistics {
public:
    class Scope {
    public:
        Scope(const Context& context, VkCommandBuffer commands, const DrawTraceContext* draw, bool mesh);
        ~Scope();
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        DrawStatistics* statistics = nullptr;
        VkCommandBuffer commands;
        std::array<VkQueryPool, 3> pools{};
        std::uint32_t query = 0;
    };

    static void Request();
    static bool Requested();

    DrawStatistics(const Context& context, bool meshQueries);
    ~DrawStatistics();
    DrawStatistics(const DrawStatistics&) = delete;
    DrawStatistics& operator=(const DrawStatistics&) = delete;

    std::vector<DrawCounts> Take();

private:
    enum Kind : std::size_t { VertexDraws, MeshDraws, MeshPrimitives, Samples, Kinds };
    using Pools = std::array<VkQueryPool, Kinds>;

    struct HostDraw {
        DrawCounts draw;
        std::array<VkQueryPool, 3> pools{};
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
    std::vector<HostDraw> hostDraws;
};

}

#endif
