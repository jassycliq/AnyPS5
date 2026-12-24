#include "prx/libSceAgcDriver/Graphics/include/BindlessRepeat.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BindlessTable.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureService.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace AgcDriver::Graphics {

namespace {

constexpr std::array<const char*, static_cast<std::size_t>(BindlessRepeat::Reason::Kinds)> ReasonNames{
    "repeated", "counting only", "part of a split table call", "atomics", "stores through raw addresses", "reads what it stores", "blends inside its pixel shader", "fixed write masks", "samples counted", "out of runs or time"};
constexpr std::uint32_t LinesPerProgram = 8;
constexpr std::uint32_t LinesPerProcess = 4096;
constexpr auto TotalsPeriod = std::chrono::seconds(10);
constexpr double SlowJobMs = 250.0;

struct Statistics {
    std::mutex mutex;
    std::function<std::uint64_t(std::uint64_t)> content;
    std::unordered_map<std::uint64_t, std::uint32_t> lines;
    std::uint32_t printed = 0;
    std::uint64_t jobs = 0;
    std::uint64_t incomplete = 0;
    std::uint64_t images = 0;
    std::uint64_t runsAgain = 0;
    std::uint64_t synchronousDraws = 0;
    std::array<std::uint64_t, static_cast<std::size_t>(BindlessRepeat::Reason::Kinds)> left{};
    double waitedMs = 0;
    std::chrono::steady_clock::time_point reported = std::chrono::steady_clock::now();
};

Statistics& statistics() {
    static auto& values = *new Statistics;
    return values;
}

const char* stageName(ShaderRecompiler::ShaderStage stage) {
    switch (stage) {
        case ShaderRecompiler::ShaderStage::Compute: return "compute";
        case ShaderRecompiler::ShaderStage::Fragment: return "pixel";
        case ShaderRecompiler::ShaderStage::Vertex: return "vertex";
        case ShaderRecompiler::ShaderStage::Mesh: return "mesh";
        default: return "stage";
    }
}

bool updatesAtomically(const ShaderRecompiler::RecompileResult& program) {
    const auto any = [](const ShaderRecompiler::ElementFlags& flags) { return std::any_of(flags.begin(), flags.end(), [](bool flag) { return flag; }); };
    return std::ranges::any_of(program.bindings, [&](const ShaderRecompiler::DescriptorBinding& binding) { return any(binding.bufferAtomic) || any(binding.imageAtomic) || any(binding.imageAtomic64); });
}

std::string names(std::span<const CompiledShader> shaders, const std::function<std::uint64_t(std::uint64_t)>& content) {
    std::string text;
    for (const auto& shader : shaders) {
        if (shader.program == nullptr) continue;
        const auto hash = content ? content(shader.programAddress) : 0u;
        char part[96];
        std::snprintf(part, sizeof(part), "%s%s 0x%llx", text.empty() ? "" : ", ", stageName(shader.stage), static_cast<unsigned long long>(shader.programAddress));
        text += part;
        if (hash != 0u) {
            std::snprintf(part, sizeof(part), " %016llx", static_cast<unsigned long long>(hash));
            text += part;
        }
        if (shader.program->bindlessHeap) text += " with tables";
    }
    return text;
}

void reportTotals(Statistics& values, std::uint64_t frame) {
    const auto now = std::chrono::steady_clock::now();
    if (now - values.reported < TotalsPeriod) return;
    values.reported = now;
    std::string left;
    for (std::size_t reason = 1; reason < values.left.size(); ++reason) {
        if (values.left[reason] != 0u) left += (left.empty() ? " (" : ", ") + std::string(ReasonNames[reason]) + " " + std::to_string(values.left[reason]);
    }
    if (!left.empty()) left += ")";
    const auto unrepaired = values.incomplete - values.left[0];
    std::fprintf(stderr, "[bindless-repeat] frame %llu, since the start: %llu jobs with image tables, %llu met missing images (%llu images), %llu runs again, %llu jobs left with missing images%s, %llu synchronous draws not covered, waited %.1f s\n", static_cast<unsigned long long>(frame), static_cast<unsigned long long>(values.jobs), static_cast<unsigned long long>(values.incomplete), static_cast<unsigned long long>(values.images), static_cast<unsigned long long>(values.runsAgain), static_cast<unsigned long long>(unrepaired), left.c_str(), static_cast<unsigned long long>(values.synchronousDraws), values.waitedMs / 1000.0);
}

}

BindlessRepeat::Mode BindlessRepeat::Requested() {
    static const auto requested = [] {
        const char* value = std::getenv("APS5_BINDLESS_REPEAT");
        const std::string_view text = value != nullptr ? value : "";
        if (text.empty() || text == "0") return Mode::Off;
        const auto mode = text == "count" ? Mode::Count : text == "1" ? Mode::Repeat : text == "all" ? Mode::All : Mode::Off;
        Require(mode != Mode::Off, "APS5_BINDLESS_REPEAT must be 0, count, 1 or all");
        std::fprintf(stderr, "[bindless-repeat] mode %s: every draw and dispatch with image tables %s\n", value, mode == Mode::Count ? "is waited for and its missing images are counted" : "runs until it meets no missing image");
        return mode;
    }();
    return requested;
}

void BindlessRepeat::NameProgramsWith(std::function<std::uint64_t(std::uint64_t)> content) {
    auto& values = statistics();
    std::lock_guard lock(values.mutex);
    values.content = std::move(content);
}

void BindlessRepeat::NoteSynchronousDraw() {
    auto& values = statistics();
    std::lock_guard lock(values.mutex);
    ++values.synchronousDraws;
}

std::uint64_t BindlessRepeat::RunsAgain() {
    auto& values = statistics();
    std::lock_guard lock(values.mutex);
    return values.runsAgain;
}

std::uint64_t BindlessRepeat::JobsLeft() {
    auto& values = statistics();
    std::lock_guard lock(values.mutex);
    return values.incomplete - values.left[0];
}

BindlessRepeat::BindlessRepeat(const Context& context, Recorder& recorder, std::span<const CompiledShader> shaders, std::string work) : context(context), recorder(recorder), shaders(shaders), work(std::move(work)) {
    Require(context.bindlessTable != nullptr, "a job is repeated for its image tables on a device without them");
    if (Requested() == Mode::Count) Refuse(Reason::Counting);
    for (const auto& shader : shaders) {
        if (shader.program == nullptr) continue;
        if (shader.program->splitStateLanes != 0u) Refuse(Reason::SplitPart);
        if (Requested() == Mode::All) continue;
        if (shader.program->bdaWrites) Refuse(Reason::AddressStores);
        if (updatesAtomically(*shader.program)) Refuse(Reason::Atomics);
    }
    open();
}

BindlessRepeat::~BindlessRepeat() {
    auto& values = statistics();
    const auto frame = context.textureService != nullptr ? context.textureService->Frame() : 0u;
    std::lock_guard lock(values.mutex);
    ++values.jobs;
    values.waitedMs += waitedMs;
    if (runs > 1u) values.runsAgain += runs - 1u;
    const auto outcome = last == 0u ? Reason::None : reason;
    if (images != 0u) {
        ++values.incomplete;
        values.images += images;
        ++values.left[static_cast<std::size_t>(outcome)];
    }
    const bool slow = waitedMs >= SlowJobMs;
    std::uint64_t key = slow ? 1u : 0u;
    for (const auto& shader : shaders) key = (key ^ shader.programAddress) * 0x100000001b3ull;
    if ((images != 0u || slow) && values.printed < LinesPerProcess && values.lines[key]++ < LinesPerProgram) {
        ++values.printed;
        const auto text = names(shaders, values.content);
        std::string result = "no image missing";
        if (images != 0u) result = std::to_string(first) + " images missing at first, " + (outcome == Reason::None ? "none after " + std::to_string(runs) + " runs" : "left with " + std::to_string(last));
        if (reason != Reason::None) result += std::string(" (") + ReasonNames[static_cast<std::size_t>(reason)] + ")";
        char waits[96] = "";
        if (runs > 1u) std::snprintf(waits, sizeof(waits), ", the first run %.1f ms and the last %.1f ms", firstMs, lastMs);
        std::fprintf(stderr, "[bindless-repeat] frame %llu %s, %s%s: %s, waited %.1f ms%s\n", static_cast<unsigned long long>(frame), text.c_str(), work.c_str(), stores.c_str(), result.c_str(), waitedMs, waits);
    }
    reportTotals(values, frame);
}

void BindlessRepeat::open() {
    recorder.Submit();
    batch = recorder.OpenSerial();
}

void BindlessRepeat::Refuse(Reason refusal) {
    if (reason == Reason::None) reason = refusal;
}

void BindlessRepeat::NoteStores(const ShaderResources& resources) {
    if (!stores.empty()) return;
    const auto stored = resources.Stores();
    if (stored.readBack && Requested() != Mode::All) Refuse(Reason::ReadsItsStores);
    char text[192];
    stores = stored.images == 0u && stored.buffers == 0u ? ", stores nothing" : ", stores";
    if (stored.images != 0u) {
        std::snprintf(text, sizeof(text), " %zu images from 0x%llx %ux%u format %u", stored.images, static_cast<unsigned long long>(stored.image.baseAddress), stored.image.width, stored.image.height, stored.image.format);
        stores += text;
    }
    if (stored.buffers != 0u) {
        std::snprintf(text, sizeof(text), "%s %zu buffers from 0x%llx %llu bytes", stored.images != 0u ? " and" : "", stored.buffers, static_cast<unsigned long long>(stored.buffer.first), static_cast<unsigned long long>(stored.buffer.second - stored.buffer.first));
        stores += text;
    }
}

void BindlessRepeat::Wait() {
    const auto started = std::chrono::steady_clock::now();
    recorder.Sync();
    lastMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

bool BindlessRepeat::Again() {
    Wait();
    last = context.bindlessTable->MissesSince(batch);
    waitedMs += lastMs;
    if (runs++ == 0u) {
        first = last;
        firstMs = lastMs;
    }
    images += last;
    if (last == 0u || !Repeats()) return false;
    if (runs == MaxRuns || waitedMs >= MaxWaitedMs) {
        Refuse(Reason::Runs);
        return false;
    }
    lastMs = 0;
    open();
    return true;
}

State WithoutWrites(const State& state) {
    auto masked = state;
    masked.depthWrite = false;
    masked.stencilFront.writeMask = 0;
    masked.stencilBack.writeMask = 0;
    for (auto& blend : masked.blends) blend.colorWriteMask = 0;
    return masked;
}

std::string DescribeTargets(const State& state) {
    char text[192];
    std::string described = "to";
    if (!state.colors.empty()) {
        const auto& color = state.colors.front();
        std::snprintf(text, sizeof(text), " %zu colors from 0x%llx %ux%u format %d mip %u slice %u", state.colors.size(), static_cast<unsigned long long>(color.address), color.extent.width, color.extent.height, static_cast<int>(color.format), color.mip, color.arraySlice);
        described += text;
    }
    if (state.depth.has_value()) {
        std::snprintf(text, sizeof(text), "%s depth 0x%llx %ux%u", state.colors.empty() ? "" : " and", static_cast<unsigned long long>(state.depth->address), state.depth->extent.width, state.depth->extent.height);
        described += text;
    }
    if (state.colors.empty() && !state.depth.has_value()) described += " no target";
    return described;
}

}
