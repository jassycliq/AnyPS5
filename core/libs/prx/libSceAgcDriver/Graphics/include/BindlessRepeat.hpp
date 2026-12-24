#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_BINDLESSREPEAT_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_BINDLESSREPEAT_HPP

#include "prx/libSceAgcDriver/Graphics/include/Context.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Shaders.hpp"
#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace AgcDriver::Graphics {

class Recorder;
class ShaderResources;

class BindlessRepeat {
public:
    enum class Mode { Off, Count, Repeat, All };
    enum class Reason : std::size_t { None, Counting, SplitPart, Atomics, AddressStores, ReadsItsStores, BlendsInShader, FixedMasks, SampleCount, Runs, Kinds };
    static constexpr std::uint32_t MaxRuns = 8;
    static constexpr double MaxWaitedMs = 30'000.0;

    static Mode Requested();
    static void NameProgramsWith(std::function<std::uint64_t(std::uint64_t)> content);
    static void NoteSynchronousDraw();
    static std::uint64_t RunsAgain();
    static std::uint64_t JobsLeft();

    BindlessRepeat(const Context& context, Recorder& recorder, std::span<const CompiledShader> shaders, std::string work);
    ~BindlessRepeat();
    BindlessRepeat(const BindlessRepeat&) = delete;
    BindlessRepeat& operator=(const BindlessRepeat&) = delete;

    void Refuse(Reason refusal);
    void NoteStores(const ShaderResources& resources);
    bool Repeats() const { return reason == Reason::None; }
    void Wait();
    bool Again();

private:
    void open();

    const Context& context;
    Recorder& recorder;
    std::span<const CompiledShader> shaders;
    std::string work;
    std::string stores;
    Reason reason = Reason::None;
    std::uint64_t batch = 0;
    std::uint64_t first = 0;
    std::uint64_t last = 0;
    std::uint64_t images = 0;
    std::uint32_t runs = 0;
    double waitedMs = 0;
    double firstMs = 0;
    double lastMs = 0;
};

State WithoutWrites(const State& state);
std::string DescribeTargets(const State& state);

}

#endif
