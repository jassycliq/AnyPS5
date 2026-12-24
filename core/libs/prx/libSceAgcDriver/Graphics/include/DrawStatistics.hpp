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
    enum class Repeat : std::uint8_t { Unculled, Untested, Tested, Covers, Passes };

    class Scope {
    public:
        Scope(const Context& context, VkCommandBuffer commands, const DrawTraceContext* draw, bool mesh);
        Scope(DrawStatistics& statistics, VkCommandBuffer commands, const DrawTraceContext& draw, Repeat repeat, std::size_t probe);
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

    static void Request(std::span<const DrawProbe> probes, bool meshQueries);
    static bool Requested();
    static bool WithMeshQueries();
    static std::span<const DrawProbe> Probes();

    DrawStatistics(const Context& context, bool pipelineStatistics, bool meshQueries);
    ~DrawStatistics();
    DrawStatistics(const DrawStatistics&) = delete;
    DrawStatistics& operator=(const DrawStatistics&) = delete;

    void Note(const Context& context, std::uint32_t queue, std::uint64_t submission, std::uint64_t offset, const State& state, const Pm4::DrawParameters& parameters);
    std::vector<DrawCounts> Take(const Context& context);

private:
    enum Kind : std::size_t { VertexDraws, MeshDraws, MeshPrimitives, Samples, Kinds };
    using Pools = std::array<VkQueryPool, Kinds>;

    struct HostDraw {
        DrawCounts draw;
        std::array<VkQueryPool, 3> pools{};
        std::uint32_t query = 0;
    };

    struct RepeatedDraw {
        std::uint32_t queue = 0;
        std::uint64_t submission = 0;
        std::uint64_t offset = 0;
        Repeat repeat = Repeat::Tested;
        std::size_t probe = 0;
        VkQueryPool pool = VK_NULL_HANDLE;
        std::uint32_t query = 0;
    };

    VkQueryPool createPool(VkQueryType type, VkQueryPipelineStatisticFlags statistics) const;
    Pools createPools() const;
    void reserve(const Context& context);
    static void reset(const Context& context, std::span<const VkQueryPool> pools);
    std::optional<std::vector<std::uint64_t>> read(VkQueryPool pool, std::uint32_t query, std::size_t values) const;

    VkDevice device;
    bool pipelineStatistics;
    bool meshQueries;
    bool precise;
    PFN_vkCreateQueryPool create;
    PFN_vkDestroyQueryPool destroy;
    PFN_vkGetQueryPoolResults results;
    PFN_vkCmdBeginQuery begin;
    PFN_vkCmdEndQuery end;
    std::mutex mutex;
    std::vector<Pools> blocks;
    std::vector<DrawCounts> notedDraws;
    std::vector<HostDraw> hostDraws;
    std::vector<VkQueryPool> repeatPools;
    std::vector<RepeatedDraw> repeatedDraws;
};

}

#endif
