#include "PassRecorder.hpp"
#include "CapturedMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/PageDigest.hpp"
#include "prx/libSceAgcDriver/Execution/include/VideoOutput.hpp"
#include "SceShaders.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <future>
#include <iterator>
#include <stdexcept>
#include <thread>

namespace AgcDriver {

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::uint64_t PageBytes = GuestMemory::DigestPageBytes;
constexpr std::uint64_t PiecePages = 256;
constexpr std::uint64_t CopyPassBytes = PageBytes;
constexpr std::size_t ListedPages = 64;
constexpr std::uint64_t ListedRecords = 1024;
constexpr std::chrono::milliseconds FailureInterval{100};

constexpr std::uint32_t TargetMask = 0x08e;
constexpr std::uint32_t DepthControl = 0x200;
constexpr std::uint32_t ShaderStages = 0x2d5;
constexpr std::array<std::uint32_t, 5> ColorRegisters{0x318, 0x31b, 0x31c, 0x31d, 0x325};
constexpr std::array<std::uint32_t, 4> ColorExtensions{0x390, 0x3a8, 0x3b0, 0x3b8};
constexpr std::array<std::uint32_t, 14> DepthRegisters{0x002, 0x005, 0x007, 0x010, 0x011, 0x012, 0x013, 0x014, 0x015, 0x01a, 0x01b, 0x01c, 0x01d, 0x01e};

void rethrow(const std::exception_ptr& failure) {
    if (failure) std::rethrow_exception(failure);
}

std::string_view nameOf(PassSize size) {
    switch (size) {
    case PassSize::Draw: return "draw";
    case PassSize::Targets: return "targets";
    case PassSize::Replay: return "replay";
    }
    throw std::runtime_error("pass record: unknown pass size");
}

PassSize sizeNamed(std::string_view name) {
    for (const auto size : {PassSize::Draw, PassSize::Targets}) {
        if (nameOf(size) == name) return size;
    }
    throw std::runtime_error("pass record: the reference record has no passes");
}

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

std::string hexadecimal(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
    return text;
}

template <class Pairs>
std::string pairList(const Pairs& pairs) {
    std::string text = "[";
    for (const auto& [first, second] : pairs) text += (text.size() == 1 ? "[" : ",[") + std::to_string(first) + "," + std::to_string(second) + "]";
    return text + "]";
}

std::string wordList(std::span<const std::uint32_t> words) {
    std::string text = "[";
    for (const auto word : words) text += (text.size() == 1 ? "" : ",") + std::to_string(word);
    return text + "]";
}

std::string changedRegisters(const Registers& before, const Registers& now) {
    std::string text = "[";
    const auto separate = [&] { return text.size() == 1 ? "[" : ",["; };
    now.ForEach([&](std::uint32_t offset, std::uint32_t value) {
        if (const auto known = before.find(offset); known != before.end() && known->second == value) return;
        text += separate() + std::to_string(offset) + "," + std::to_string(value) + "]";
    });
    before.ForEach([&](std::uint32_t offset, std::uint32_t) {
        if (!now.contains(offset)) text += separate() + std::to_string(offset) + ",null]";
    });
    return text + "]";
}

std::uint32_t valueOf(const Registers& registers, std::uint32_t offset) {
    const auto found = registers.find(offset);
    return found == registers.end() ? 0u : found->second;
}

std::uint64_t programAddress(const Registers& shader, std::uint32_t low) {
    return (static_cast<std::uint64_t>(valueOf(shader, low)) << 8u) | (static_cast<std::uint64_t>(valueOf(shader, low + 1u) & 0xffu) << 40u);
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> boundTargets(const Registers& context) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> targets;
    const auto add = [&](std::uint32_t offset) {
        if (const auto found = context.find(offset); found != context.end()) targets.emplace_back(offset, found->second);
    };
    const auto mask = valueOf(context, TargetMask);
    for (std::uint32_t slot = 0; slot < 8; ++slot) {
        if (((mask >> (4u * slot)) & 0xfu) == 0) continue;
        for (const auto offset : ColorRegisters) add(offset + 0xfu * slot);
        for (const auto offset : ColorExtensions) add(offset + slot);
    }
    if ((valueOf(context, DepthControl) & 3u) != 0) {
        for (const auto offset : DepthRegisters) add(offset);
    }
    return targets;
}

bool waits(std::uint32_t header) {
    const auto opcode = (header >> 8u) & 0xffu;
    return header == RenderingWaitPacketHeader || opcode == 0x3c || opcode == 0x93 || opcode == 0x39;
}

bool storesClock(std::span<const std::uint32_t> packet) {
    const auto opcode = (packet[0] >> 8u) & 0xffu;
    if (opcode == 0x49) return (packet[2] >> 29u) >= 3u;
    return opcode == 0x40 && Pm4::CopyDataSource(packet) == Pm4::CopyDataGpuClockSource;
}

template <class Work>
void inParallel(std::size_t count, const Work& work) {
    const auto width = std::min<std::size_t>(std::max(1u, std::thread::hardware_concurrency()), count);
    if (width <= 1) {
        for (std::size_t index = 0; index < count; ++index) work(index);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::vector<std::future<void>> workers;
    for (std::size_t worker = 0; worker < width; ++worker) {
        workers.push_back(std::async(std::launch::async, [&] {
            for (auto index = next.fetch_add(1); index < count; index = next.fetch_add(1)) work(index);
        }));
    }
    for (auto& worker : workers) worker.get();
}

MemoryRuns merged(MemoryRuns runs) {
    std::sort(runs.begin(), runs.end());
    MemoryRuns result;
    for (const auto& [begin, end] : runs) {
        if (begin >= end) continue;
        if (!result.empty() && begin <= result.back().second) result.back().second = std::max(result.back().second, end);
        else result.emplace_back(begin, end);
    }
    return result;
}

std::ofstream create(const std::filesystem::path& path, std::ios::openmode mode = std::ios::out) {
    std::ofstream file(path, mode | std::ios::trunc);
    if (!file.is_open()) throw std::runtime_error("pass record: cannot create " + path.string());
    return file;
}

std::string countText(const std::optional<std::uint64_t>& value) {
    return value ? std::to_string(*value) : "null";
}

std::string floatText(float value) {
    if (!std::isfinite(value)) return "null";
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", static_cast<double>(value));
    return text;
}

template <class Values, class Text>
std::string listOf(const Values& values, const Text& text) {
    std::string list = "[";
    for (const auto& value : values) list += (list.size() == 1 ? "" : ",") + std::string(text(value));
    return list + "]";
}

template <std::size_t Names>
std::string nameOf(const std::array<const char*, Names>& names, std::uint32_t value) {
    return value < Names ? std::string("\"") + names[value] + "\"" : std::to_string(value);
}

std::string drawState(const DrawCounts::State& draw) {
    constexpr std::array<const char*, 8> Compares{"never", "less", "equal", "less_or_equal", "greater", "not_equal", "greater_or_equal", "always"};
    constexpr std::array<const char*, 4> Culled{"none", "front", "back", "both"};
    constexpr std::array<const char*, 2> Fronts{"counter_clockwise", "clockwise"};
    const auto number = [](auto value) { return std::to_string(value); };
    std::string state = "{\"extent\":" + listOf(draw.extent, number) + ",\"viewport\":" + listOf(draw.viewport, floatText) + ",\"scissor\":" + listOf(draw.scissor, number);
    state += ",\"depth_test\":" + (draw.depthCompare ? nameOf(Compares, *draw.depthCompare) : std::string("null")) + ",\"depth_write\":" + (draw.depthWrite ? "true" : "false");
    state += ",\"depth_bounds\":" + (draw.depthBounds ? listOf(*draw.depthBounds, floatText) : std::string("null"));
    state += ",\"stencil_test\":" + (draw.stencil ? listOf(*draw.stencil, [&](const DrawCounts::StencilFace& face) {
        return "{\"compare\":" + nameOf(Compares, face.compare) + ",\"reference\":" + std::to_string(face.reference) + ",\"compare_mask\":" + std::to_string(face.compareMask) + ",\"write_mask\":" + std::to_string(face.writeMask) + "}";
    }) : std::string("null"));
    return state + ",\"cull\":" + nameOf(Culled, draw.cullMode) + ",\"front_face\":" + nameOf(Fronts, draw.frontFace) + ",\"write_masks\":" + listOf(draw.writeMasks, number) + "}";
}

void requireWritten(std::ofstream& file, const char* name) {
    file.flush();
    if (!file.good()) throw std::runtime_error(std::string("pass record: cannot write ") + name);
}

}

struct PassRecorder::Timing {
    double idle = 0.0;
    double flush = 0.0;
    double list = 0.0;
    double hash = 0.0;
    std::uint64_t hashedPages = 0;
};

void PassRecorder::Step::Acquire() {
    std::unique_lock lock(mutex);
    const auto ticket = issued++;
    while (serving != ticket) {
        if (freed.wait_for(lock, FailureInterval) == std::cv_status::no_timeout) continue;
        lock.unlock();
        AgcDriverCheckFailure_nid_postfix();
        lock.lock();
    }
}

void PassRecorder::Step::Release() {
    {
        std::lock_guard lock(mutex);
        ++serving;
    }
    freed.notify_all();
}

PassRecorder::PassRecorder(PassRecorderOptions requested, MemoryRuns captured, const FrameCaptureReader& capture) : options(std::move(requested)) {
    std::size_t firstPage = 0;
    for (const auto& [first, last] : merged(std::move(captured))) {
        ranges.push_back({first, last, firstPage});
        firstPage += GuestMemory::DigestPages(first, static_cast<std::size_t>(last - first));
    }
    digests.resize(firstPage);
    memoryDigests.resize(firstPage);
    gpuWritten.resize(firstPage);
    if (!options.reference.empty()) {
        reference = std::make_unique<PassRecord>(options.reference);
        const bool complete = std::ranges::all_of(reference->Passes(), [](const RecordedPass& pass) { return pass.kind == "cpu" || pass.contentAfter; });
        if (!complete || !reference->SteppedFrom().empty()) throw std::runtime_error("pass record: " + options.reference.string() + " does not hold the memory of every pass; record it with --pass-content all");
        referenceMemory = std::make_unique<RecordedMemory>(capture, options.reference);
        options.size = sizeNamed(reference->PassSize());
        if (const auto limit = reference->FrameLimit()) options.frames = static_cast<std::size_t>(*limit);
    }
    std::filesystem::create_directories(options.directory);
    passes = create(options.directory / "passes.jsonl");
    packets = create(options.directory / "packets.jsonl");
    inputs = std::make_unique<PassInputWriter>(options.directory / "inputs.jsonl");
    pages = create(options.directory / "pages.bin", std::ios::out | std::ios::binary);
    timings = create(options.directory / "timings.jsonl");
    if (options.countDraws) draws = create(options.directory / "draws.jsonl");
    if (options.everyContent || !options.content.empty() || reference != nullptr) content = std::make_unique<FrameCaptureWriter>(options.directory / "content");
}

PassRecorder::~PassRecorder() = default;

const PassRecorder::Range* PassRecorder::rangeOf(std::uint64_t address, std::uint64_t bytes) const {
    const auto next = std::upper_bound(ranges.begin(), ranges.end(), address, [](std::uint64_t value, const Range& range) { return value < range.begin; });
    if (next == ranges.begin()) return nullptr;
    const auto& range = *std::prev(next);
    return address < range.end && bytes <= range.end - address ? &range : nullptr;
}

std::pair<std::uint64_t, std::uint64_t> PassRecorder::pageSpan(const Range& range, std::uint64_t page) const {
    const auto first = (range.begin & ~(PageBytes - 1)) + page * PageBytes;
    return {std::max(first, range.begin), std::min(first + PageBytes, range.end)};
}

void PassRecorder::RegisterProgram(std::uint64_t header) {
    if (rangeOf(header, sizeof(Shader)) == nullptr) return;
    Shader fields{};
    std::memcpy(&fields, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(header)), sizeof(fields));
    const auto code = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(const_cast<const void*>(fields.code)));
    if (fields.shader_size == 0 || rangeOf(code, fields.shader_size) == nullptr) return;
    const auto hash = ContentHash(reinterpret_cast<const std::byte*>(static_cast<std::uintptr_t>(code)), fields.shader_size);
    std::lock_guard lock(programsMutex);
    programs.insert_or_assign(code, Program{fields.shader_size, fields.type, hash});
}

void PassRecorder::Start() {
    flush();
    std::uint64_t bytes = 0;
    for (const auto& range : ranges) bytes += range.end - range.begin;
    Timing timing;
    static_cast<void>(scan(timing, true));
    if (content != nullptr) stored = digests;
    const auto digest = hexadecimal(GuestMemory::PageDigest(reinterpret_cast<const std::byte*>(digests.data()), digests.size() * sizeof(std::uint64_t)));
    passes << "{\"kind\":\"start\",\"version\":" << PassRecord::Version << ",\"page_bytes\":" << PageBytes << ",\"ranges\":" << ranges.size() << ",\"range_bytes\":" << bytes << ",\"range_pages\":" << digests.size() << ",\"size\":\"" << nameOf(options.size) << "\"";
    if (options.frames != PassRecorderOptions{}.frames) passes << ",\"pass_frames\":" << options.frames;
    if (reference != nullptr) {
        if (reference->StartDigest() != digest) throw std::runtime_error("pass record: " + options.reference.string() + " starts from different memory; it must record the same capture");
        startDigests = digests;
        passes << ",\"reference\":\"" << reference->EndDigest() << "\"";
    }
    passes << ",\"digest\":\"" << digest << "\"}\n";
    requireWritten(passes, "passes.jsonl");
    stopped.store(false, std::memory_order_release);
}

PassRecorder::Lane& PassRecorder::laneOf(std::uint32_t queue) {
    std::lock_guard lock(lanesMutex);
    return lanes[queue];
}

void PassRecorder::release(Lane& lane) {
    if (!std::exchange(lane.holds, false)) return;
    step.Release();
}

void PassRecorder::watch(const ObservedPacket& packet) {
    const auto stores = Pm4::DecodeStores(packet.words);
    std::lock_guard lock(lanesMutex);
    if (packet.flips) ++totals.frames;
    for (const auto& store : stores) noteStore(store.address, store.bytes, storesClock(packet.words));
}

void PassRecorder::BeforePacket(const ObservedPacket& packet) {
    if (stopped.load(std::memory_order_acquire)) return;
    if (options.size == PassSize::Replay) return watch(packet);
    auto& lane = laneOf(packet.queue);
    const auto header = packet.words[0];
    const auto opcode = (header >> 8u) & 0xffu;
    if (!lane.holds) {
        if (!packet.flips && waits(header)) return;
        step.Acquire();
        lane.holds = true;
        if (stopped.load(std::memory_order_acquire)) return release(lane);
    }
    const auto stores = Pm4::DecodeStores(packet.words);
    if (packet.flips) {
        end(packet.queue, lane);
        if (stopped.load(std::memory_order_acquire)) return release(lane);
        begin(lane, packet, "flip");
    } else if (waits(header)) {
        end(packet.queue, lane);
        return release(lane);
    } else if (Pm4::DrawOpcode(opcode)) {
        auto targets = boundTargets(packet.state.context);
        if (options.size == PassSize::Draw || !lane.open || lane.open->kind != "draw" || lane.open->targets != targets) {
            end(packet.queue, lane);
            begin(lane, packet, "draw");
            lane.open->targets = std::move(targets);
        }
        addWork(lane, packet, graphicsPrograms(packet.state.shader, packet.state.context));
    } else if (opcode == 0x15 || opcode == 0x16) {
        end(packet.queue, lane);
        begin(lane, packet, "dispatch");
        lane.open->groups = dispatchGroups(packet);
        addWork(lane, packet, {{"compute", programAddress(packet.state.shader, 0x20c)}});
    } else if (opcode == 0x50 && !stores.empty() && stores.front().bytes >= CopyPassBytes) {
        end(packet.queue, lane);
        begin(lane, packet, "copy");
    }
    addStores(lane, packet, stores);
    if (lane.open) lane.open->last = packet.offset;
}

void PassRecorder::WorkInputs(std::uint32_t queue, const ObservedWork& work) {
    if (options.size == PassSize::Replay || stopped.load(std::memory_order_acquire)) return;
    const auto& lane = laneOf(queue);
    if (lane.open) inputs->Write(lane.open->id, lane.open->last, programHashes(lane.open->bound), work);
}

void PassRecorder::AfterWork(std::uint32_t queue, WorkOutcome outcome) {
    if (stopped.load(std::memory_order_acquire)) return;
    if (options.size == PassSize::Replay) {
        std::lock_guard lock(lanesMutex);
        totals.skipped += outcome == WorkOutcome::Skipped ? 1 : 0;
        return;
    }
    auto& lane = laneOf(queue);
    if (!lane.open) return;
    lane.open->empty += outcome == WorkOutcome::Empty ? 1 : 0;
    lane.open->skipped += outcome == WorkOutcome::Skipped ? 1 : 0;
}

void PassRecorder::EndSubmission(std::uint32_t queue, std::uint64_t) {
    auto& lane = laneOf(queue);
    if (lane.holds) {
        end(queue, lane);
        release(lane);
    }
    ++lane.submissions;
}

void PassRecorder::begin(Lane& lane, const ObservedPacket& packet, std::string_view kind) {
    auto& pass = lane.open.emplace();
    pass.id = std::to_string(packet.queue) + "." + std::to_string(lane.submissions) + "." + std::to_string(packet.offset);
    pass.kind = kind;
    pass.last = packet.offset;
    if (content != nullptr && (options.everyContent || options.content.contains(pass.id))) pass.contentBefore = storeContent();
}

void PassRecorder::addWork(Lane& lane, const ObservedPacket& packet, const StagePrograms& stages) {
    auto& pass = *lane.open;
    ++pass.work;
    for (const auto& stage : stages) ++pass.programs[stage];
    pass.bound = stages;
    writePacket(lane, packet);
}

void PassRecorder::addStores(Lane& lane, const ObservedPacket& packet, std::span<const Pm4::PacketStore> stores) {
    const auto opcode = (packet.words[0] >> 8u) & 0xffu;
    if (stores.empty() && opcode != 0x47 && opcode != 0x48) return;
    if (!lane.open) begin(lane, packet, "stores");
    auto& listed = lane.open->stores;
    for (const auto& store : stores) {
        noteStore(store.address, store.bytes, storesClock(packet.words));
        if (!listed.empty() && listed.back().first + listed.back().second == store.address) listed.back().second += store.bytes;
        else listed.emplace_back(store.address, store.bytes);
    }
}

void PassRecorder::noteStore(std::uint64_t address, std::uint64_t bytes, bool clock) {
    const auto last = address + bytes;
    bool altered = clock;
    auto at = clocks.upper_bound(address);
    if (at != clocks.begin() && std::prev(at)->second > address) --at;
    while (at != clocks.end() && at->first < last) {
        const auto [maskBegin, maskEnd] = *at;
        at = clocks.erase(at);
        if (maskBegin < address) clocks.emplace(maskBegin, address);
        if (maskEnd > last) clocks.emplace(last, maskEnd);
        altered = true;
    }
    if (clock) clocks.insert_or_assign(address, last);
    if (altered) remasked.emplace_back(address, last);
}

void PassRecorder::writePacket(Lane& lane, const ObservedPacket& packet) {
    const auto& state = packet.state;
    packets << "{\"pass\":\"" << lane.open->id << "\",\"offset\":" << packet.offset << ",\"words\":" << wordList(packet.words) << ",\"shader\":" << changedRegisters(lane.shader, state.shader) << ",\"context\":" << changedRegisters(lane.context, state.context)
            << ",\"user_config\":" << changedRegisters(lane.userConfig, state.userConfig) << ",\"index_base\":" << state.indexBase << ",\"index_type\":" << state.indexType << ",\"index_buffer_size\":";
    if (state.indexBufferSize) packets << *state.indexBufferSize;
    else packets << "null";
    packets << ",\"instances\":" << state.instanceCount << ",\"draw_indirect_base\":" << state.drawIndirectBase << ",\"dispatch_indirect_base\":" << state.dispatchIndirectBase << "}\n";
    lane.shader = state.shader;
    lane.context = state.context;
    lane.userConfig = state.userConfig;
}

std::string PassRecorder::dispatchGroups(const ObservedPacket& packet) const {
    if (((packet.words[0] >> 8u) & 0xffu) == 0x15) return ",\"groups\":" + wordList(packet.words.subspan(1, 3));
    const auto arguments = Pm4::DispatchArgumentAddress(packet.words, packet.state);
    std::array<std::uint32_t, 3> groups{};
    if (rangeOf(arguments, sizeof(groups)) == nullptr) return ",\"arguments\":" + std::to_string(arguments);
    std::memcpy(groups.data(), reinterpret_cast<const void*>(static_cast<std::uintptr_t>(arguments)), sizeof(groups));
    return ",\"arguments\":" + std::to_string(arguments) + ",\"groups\":" + wordList(groups);
}

PassRecorder::StagePrograms PassRecorder::graphicsPrograms(const Registers& shader, const Registers& context) {
    const auto stages = valueOf(context, ShaderStages);
    const bool hull = (stages & 0x04u) != 0;
    const bool geometry = (stages & 0x20u) != 0;
    const bool primitives = (stages & 0x2000u) != 0;
    const auto typeAt = [&](std::uint64_t address) -> std::uint32_t {
        const auto found = programs.find(address);
        return found == programs.end() ? ~0u : found->second.type;
    };
    StagePrograms result;
    const auto add = [&](std::string_view stage, std::uint32_t low) {
        const auto address = programAddress(shader, low);
        if (address != 0) result.emplace_back(stage, address);
        return address;
    };
    std::lock_guard lock(programsMutex);
    if (hull && typeAt(add("local", 0x148)) != 3u) add("hull", 0x108);
    const auto front = add("vertex", hull || geometry || primitives ? 0x0c8u : 0x048u);
    if (geometry && typeAt(front) == 4u) add("geometry", 0x088);
    add("pixel", 0x008);
    return result;
}

std::string PassRecorder::programList(const Pass& pass) {
    std::string text = "[";
    std::lock_guard lock(programsMutex);
    for (const auto& [use, count] : pass.programs) {
        text += text.size() == 1 ? "{\"stage\":\"" : ",{\"stage\":\"";
        text += use.first;
        text += "\",\"address\":" + std::to_string(use.second) + ",\"uses\":" + std::to_string(count);
        if (const auto found = programs.find(use.second); found != programs.end()) text += ",\"hash\":\"" + hexadecimal(found->second.hash) + "\",\"bytes\":" + std::to_string(found->second.bytes);
        text += "}";
    }
    return text + "]";
}

ProgramHashes PassRecorder::programHashes(const StagePrograms& stages) {
    ProgramHashes hashes;
    std::lock_guard lock(programsMutex);
    for (const auto& [stage, address] : stages) {
        const auto found = programs.find(address);
        hashes.emplace_back(stage, found == programs.end() ? std::nullopt : std::optional(found->second.hash));
    }
    return hashes;
}

void PassRecorder::flush() const {
    std::exception_ptr failure;
    for (const auto& range : ranges) {
        AgcDriverFlushGuestMemory_nid_no_patch(range.begin, static_cast<std::size_t>(range.end - range.begin), &failure);
        rethrow(failure);
    }
}

std::uint64_t PassRecorder::digestOf(std::uint64_t begin, std::uint64_t end) const {
    const auto* const data = reinterpret_cast<const std::byte*>(static_cast<std::uintptr_t>(begin));
    const auto bytes = static_cast<std::size_t>(end - begin);
    auto at = clocks.upper_bound(begin);
    if (at != clocks.begin() && std::prev(at)->second > begin) --at;
    if (at == clocks.end() || at->first >= end) return GuestMemory::PageDigest(data, bytes);
    std::array<std::byte, PageBytes> masked;
    std::memcpy(masked.data(), data, bytes);
    for (; at != clocks.end() && at->first < end; ++at) {
        const auto first = std::max(at->first, begin);
        std::memset(masked.data() + (first - begin), 0, static_cast<std::size_t>(std::min(at->second, end) - first));
    }
    return GuestMemory::PageDigest(masked.data(), bytes);
}

std::vector<PassRecorder::PageChange> PassRecorder::scan(Timing& timing, bool whole) {
    const auto start = Clock::now();
    std::vector<MemoryRuns> perRange(ranges.size());
    std::optional<std::uint64_t> baseline;
    std::exception_ptr failure;
    for (std::size_t index = 0; index < ranges.size(); ++index) {
        const auto& range = ranges[index];
        std::uint64_t generation = 0;
        AgcDriverGuestMemoryChangedSince_nid_no_patch(range.begin, static_cast<std::size_t>(range.end - range.begin), since, perRange[index], &generation, &failure);
        rethrow(failure);
        if (!baseline) baseline = generation;
        if (whole) perRange[index] = {{range.begin, range.end}};
    }
    since = baseline.value_or(since);
    for (const auto& [first, last] : std::exchange(remasked, {})) {
        const auto* const range = rangeOf(first, last - first);
        if (range != nullptr) perRange[static_cast<std::size_t>(range - ranges.data())].emplace_back(first, last);
    }
    timing.list += milliseconds(Clock::now() - start);
    return compare(perRange, timing);
}

std::vector<PassRecorder::PageChange> PassRecorder::compare(std::vector<MemoryRuns>& perRange, Timing& timing) {
    const auto start = Clock::now();
    struct Piece {
        const Range* range;
        std::uint64_t first;
        std::uint64_t last;
    };
    std::vector<Piece> pieces;
    for (std::size_t index = 0; index < ranges.size(); ++index) {
        const auto& range = ranges[index];
        const auto base = range.begin & ~(PageBytes - 1);
        MemoryRuns listed;
        for (const auto& [first, last] : perRange[index]) {
            if (first < last) listed.emplace_back((first - base) / PageBytes, (last - 1 - base) / PageBytes + 1);
        }
        for (const auto& [first, last] : merged(std::move(listed))) {
            timing.hashedPages += last - first;
            for (auto page = first; page < last; page += PiecePages) pieces.push_back({&range, page, std::min(last, page + PiecePages)});
        }
    }
    std::vector<std::vector<PageChange>> found(pieces.size());
    inParallel(pieces.size(), [&](std::size_t index) {
        const auto& piece = pieces[index];
        for (auto page = piece.first; page < piece.last; ++page) {
            const auto [first, last] = pageSpan(*piece.range, page);
            const auto digest = digestOf(first, last);
            const auto at = piece.range->firstPage + static_cast<std::size_t>(page);
            if (std::exchange(memoryDigests[at], digest) == digest) continue;
            auto& known = digests[at];
            if (known == digest) continue;
            found[index].push_back({first, known, digest});
            known = digest;
        }
    });
    std::vector<PageChange> changes;
    for (const auto& part : found) changes.insert(changes.end(), part.begin(), part.end());
    timing.hash += milliseconds(Clock::now() - start);
    return changes;
}

void PassRecorder::addDrawnDepth(std::vector<PageChange>& changes) {
    std::vector<DepthPlane> drawn;
    const std::function<void(std::uint64_t, std::span<const std::byte>)> visit = [&](std::uint64_t address, std::span<const std::byte> bytes) { drawn.push_back({address, {bytes.begin(), bytes.end()}}); };
    std::exception_ptr failure;
    AgcDriverReadDrawnDepth16_nid_no_patch(&depthRead, &visit, &failure);
    rethrow(failure);
    if (drawn.empty()) return;
    for (auto& plane : drawn) {
        for (const auto& range : ranges) {
            const auto begin = std::max(plane.begin, range.begin);
            const auto end = std::min(plane.End(), range.end);
            for (auto page = begin; page < end; page = (page & ~(PageBytes - 1)) + PageBytes) {
                const auto last = std::min((page & ~(PageBytes - 1)) + PageBytes, end);
                const auto digest = GuestMemory::PageDigest(plane.bytes.data() + (page - plane.begin), static_cast<std::size_t>(last - page));
                const auto before = std::exchange(digests[digestIndex(page)], digest);
                if (before != digest) changes.push_back({page, before, digest});
            }
        }
        std::erase_if(depthPlanes, [&](const DepthPlane& older) { return plane.begin <= older.begin && older.End() <= plane.End(); });
        depthPlanes.push_back(std::move(plane));
    }
    std::ranges::stable_sort(changes, {}, &PageChange::address);
    std::vector<PageChange> joined;
    for (const auto& change : changes) {
        if (!joined.empty() && joined.back().address == change.address) joined.back().after = change.after;
        else joined.push_back(change);
    }
    std::erase_if(joined, [](const PageChange& change) { return change.before == change.after; });
    changes = std::move(joined);
}

const std::byte* PassRecorder::contentOf(std::uint64_t address, std::size_t index) const {
    if (digests[index] != memoryDigests[index]) {
        const auto plane = std::find_if(depthPlanes.rbegin(), depthPlanes.rend(), [&](const DepthPlane& held) { return held.begin <= address && address < held.End(); });
        if (plane != depthPlanes.rend()) return plane->bytes.data() + (address - plane->begin);
    }
    return reinterpret_cast<const std::byte*>(static_cast<std::uintptr_t>(address));
}

std::string PassRecorder::gpuOnly() {
    if (ranges.empty()) return {};
    MemoryRuns owned;
    std::exception_ptr failure;
    AgcDriverGpuOwnedRanges_nid_no_patch(ranges.front().begin, static_cast<std::size_t>(ranges.back().end - ranges.front().begin), owned, &failure);
    rethrow(failure);
    if (owned == ownedByGpu) return {};
    ownedByGpu = std::move(owned);
    auto unread = ownedByGpu;
    std::erase_if(unread, [&](const auto& run) { return std::ranges::any_of(depthPlanes, [&](const DepthPlane& plane) { return plane.begin <= run.first && run.second <= plane.End(); }); });
    return ",\"gpu_only\":" + pairList(unread);
}

std::uint64_t PassRecorder::storeContent() {
    struct Piece {
        std::uint64_t begin;
        std::span<const std::byte> bytes;
    };
    std::vector<Piece> pieces;
    for (const auto& range : ranges) {
        const auto count = GuestMemory::DigestPages(range.begin, static_cast<std::size_t>(range.end - range.begin));
        for (std::size_t page = 0; page < count; ++page) {
            const auto index = range.firstPage + page;
            if (stored[index] == digests[index]) continue;
            stored[index] = digests[index];
            const auto [first, last] = pageSpan(range, page);
            const std::span bytes(contentOf(first, index), static_cast<std::size_t>(last - first));
            if (!pieces.empty() && pieces.back().begin + pieces.back().bytes.size() == first && pieces.back().bytes.data() + pieces.back().bytes.size() == bytes.data()) pieces.back().bytes = {pieces.back().bytes.data(), pieces.back().bytes.size() + bytes.size()};
            else pieces.push_back({first, bytes});
        }
    }
    if (pieces.empty()) return contentGroup;
    ++contentGroup;
    for (const auto& piece : pieces) content->WriteDelta(contentGroup, 0, piece.begin, piece.bytes);
    return contentGroup;
}

std::size_t PassRecorder::digestIndex(std::uint64_t page) const {
    const auto* const range = rangeOf(page, 1);
    if (range == nullptr) throw std::runtime_error("pass record: the reference record lists a page outside the captured memory");
    return range->firstPage + static_cast<std::size_t>((page - (range->begin & ~(PageBytes - 1))) / PageBytes);
}

std::string PassRecorder::followReference(const std::string& id, const std::vector<PageChange>& changes) {
    const auto* const expected = reference->Find(id);
    if (expected == nullptr) {
        ++totals.unmatchedPasses;
        return {};
    }
    std::map<std::uint64_t, std::uint64_t> held;
    for (const auto& change : changes) held.emplace(change.address, change.before);
    for (const auto& page : expected->pages) held.emplace(page.address, digests[digestIndex(page.address)]);
    const auto pageEnd = [&](std::uint64_t page) { return std::min((page & ~(PageBytes - 1)) + PageBytes, rangeOf(page, 1)->end); };
    const auto owned = [&](std::uint64_t page) { return std::ranges::any_of(ownedByGpu, [&](const auto& run) { return page < run.second && run.first < pageEnd(page); }); };
    MemoryRuns differing;
    MemoryRuns outOfStep;
    for (const auto& [page, before] : held) {
        const auto index = digestIndex(page);
        const auto listed = std::ranges::lower_bound(expected->pages, page, {}, &RecordedPage::address);
        const bool written = listed != expected->pages.end() && listed->address == page;
        const auto wantedBefore = written ? listed->before : reference->DigestBefore(*expected, page).value_or(startDigests[index]);
        if (digests[index] == (written ? listed->after : wantedBefore)) continue;
        const bool compared = before == wantedBefore && !owned(page);
        ++(compared ? totals.differingPages : totals.outOfStepPages);
        auto& runs = compared ? differing : outOfStep;
        if (!runs.empty() && runs.back().second == page) runs.back().second = pageEnd(page);
        else runs.emplace_back(page, pageEnd(page));
    }
    std::string text;
    if (!outOfStep.empty()) {
        for (auto& [first, last] : outOfStep) last -= first;
        text = ",\"out_of_step\":" + pairList(outOfStep);
    }
    if (differing.empty()) return text;
    ++totals.differingPasses;
    ++contentGroup;
    for (const auto& [first, last] : differing) {
        const std::span memory(reinterpret_cast<std::byte*>(static_cast<std::uintptr_t>(first)), static_cast<std::size_t>(last - first));
        content->WriteDelta(contentGroup, 0, first, memory);
        const auto wanted = referenceMemory->Read(*expected->contentAfter, first, memory.size());
        std::memcpy(memory.data(), wanted.data(), wanted.size());
        for (auto page = first; page < last; page = pageEnd(page)) digests[digestIndex(page)] = memoryDigests[digestIndex(page)] = digestOf(page, pageEnd(page));
    }
    return text + ",\"content_differing\":" + std::to_string(contentGroup);
}

void PassRecorder::writeEntry(std::string entry, const std::vector<PageChange>& changes) {
    static_assert(sizeof(PageChange) == 24);
    const auto bytes = std::as_bytes(std::span(changes));
    entry += ",\"pages\":" + std::to_string(changes.size()) + ",\"pages_at\":" + std::to_string(pagesWritten) + ",\"digest\":\"" + hexadecimal(GuestMemory::PageDigest(bytes.data(), bytes.size())) + "\"}\n";
    passes << entry;
    pages.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    pagesWritten += changes.size();
    ++totals.entries;
    totals.changedPages += changes.size();
}

void PassRecorder::end(std::uint32_t queue, Lane& lane) {
    if (!lane.open) return;
    const auto pass = std::move(*lane.open);
    lane.open.reset();
    Timing timing;
    const auto start = Clock::now();
    std::exception_ptr failure;
    AgcDriverFinishObservedWork_nid_no_patch(queue, &failure);
    rethrow(failure);
    const auto idle = Clock::now();
    flush();
    timing.idle = milliseconds(idle - start);
    timing.flush = milliseconds(Clock::now() - idle);
    auto changes = scan(timing, false);
    addDrawnDepth(changes);
    for (const auto& change : changes) gpuWritten[digestIndex(change.address)] = 1;
    std::string entry = "{\"pass\":\"" + pass.id + "\",\"kind\":\"";
    entry += pass.kind;
    entry += "\",\"frame\":" + std::to_string(totals.frames) + ",\"last\":" + std::to_string(pass.last);
    if (pass.work != 0) entry += ",\"work\":" + std::to_string(pass.work) + ",\"empty\":" + std::to_string(pass.empty) + ",\"skipped\":" + std::to_string(pass.skipped) + ",\"programs\":" + programList(pass);
    entry += pass.groups;
    if (pass.kind == "draw") entry += ",\"targets\":" + pairList(pass.targets);
    if (!pass.stores.empty()) entry += ",\"stores\":" + pairList(pass.stores);
    entry += gpuOnly();
    if (pass.contentBefore) entry += ",\"content_before\":" + std::to_string(*pass.contentBefore) + ",\"content_after\":" + std::to_string(storeContent());
    if (reference != nullptr) entry += followReference(pass.id, changes);
    writeEntry(std::move(entry), changes);
    totals.skipped += pass.skipped;
    char text[256];
    std::snprintf(text, sizeof(text), "{\"pass\":\"%s\",\"idle_ms\":%.3f,\"flush_ms\":%.3f,\"list_ms\":%.3f,\"hash_ms\":%.3f,\"hashed_pages\":%llu}\n", pass.id.c_str(), timing.idle, timing.flush, timing.list, timing.hash, static_cast<unsigned long long>(timing.hashedPages));
    timings << text;
    if (options.countDraws) writeDraws(pass.id);
    if (pass.kind != "flip") return;
    ++totals.frames;
    if (options.flipped) options.flipped(totals.frames);
    if (totals.frames == options.frames) finishRecord();
}

bool PassRecorder::holds(std::uint64_t address, std::uint64_t bytes) const {
    const auto range = std::partition_point(ranges.begin(), ranges.end(), [&](const Range& candidate) { return candidate.end <= address; });
    return range != ranges.end() && range->begin <= address && bytes <= range->end - address;
}

std::string PassRecorder::argumentList(const DrawCounts::Arguments& arguments) const {
    if (arguments.address == 0) return ",\"records\":1,\"arguments\":[" + wordList(std::span(arguments.direct).first(arguments.words)) + "],\"arguments_at\":null";
    std::uint64_t records = arguments.records;
    if (arguments.countAddress != 0 && holds(arguments.countAddress, sizeof(std::uint32_t))) {
        std::uint32_t count = 0;
        std::memcpy(&count, reinterpret_cast<const void*>(arguments.countAddress), sizeof(count));
        records = std::min<std::uint64_t>(records, count);
    }
    std::string text = ",\"records\":" + std::to_string(records) + ",\"arguments\":[";
    const auto listed = std::min(records, ListedRecords);
    for (std::uint64_t record = 0; record < listed; ++record) {
        std::vector<std::uint32_t> words(arguments.words);
        const auto at = arguments.address + record * arguments.stride;
        if (holds(at, words.size() * sizeof(std::uint32_t))) std::memcpy(words.data(), reinterpret_cast<const void*>(at), words.size() * sizeof(std::uint32_t));
        else words.clear();
        text += (record == 0 ? "" : ",") + wordList(words);
    }
    return text + "],\"arguments_at\":" + std::to_string(arguments.address);
}

void PassRecorder::writeDraws(const std::string& pass) {
    std::vector<DrawCounts> counted;
    std::exception_ptr failure;
    AgcDriverTakeDrawCounts_nid_no_patch(counted, &failure);
    rethrow(failure);
    for (const auto& draw : counted) {
        const auto given = draw.arguments ? argumentList(*draw.arguments) : std::string(",\"records\":null,\"arguments\":null,\"arguments_at\":null");
        std::string entry = "{\"pass\":\"" + pass + "\",\"offset\":" + std::to_string(draw.offset) + ",\"stage\":\"" + (draw.mesh ? "mesh" : "vertex") + "\",\"host_draws\":" + std::to_string(draw.hostDraws);
        entry += ",\"invocations\":" + countText(draw.invocations) + ",\"primitives\":" + countText(draw.primitives) + ",\"after_clipping\":" + countText(draw.afterClipping);
        entry += ",\"pixels\":" + countText(draw.pixels) + ",\"samples\":" + countText(draw.samples);
        entry += ",\"unculled\":" + countText(draw.unculled) + ",\"untested\":" + countText(draw.untested) + ",\"tested\":" + countText(draw.tested);
        if (!options.probes.empty()) entry += ",\"covers\":" + listOf(draw.covers, countText) + ",\"passes\":" + listOf(draw.passes, countText);
        draws << entry << given << ",\"state\":" << (draw.state ? drawState(*draw.state) : "null") << "}\n";
    }
}

void PassRecorder::Write(std::string_view cause, const MemoryRuns& written, const std::function<void()>& write) {
    if (stopped.load(std::memory_order_acquire)) return write();
    if (options.size == PassSize::Replay) {
        write();
        std::lock_guard lock(lanesMutex);
        for (const auto& [begin, last] : written) noteStore(begin, last - begin, false);
        return;
    }
    step.Acquire();
    struct Held {
        Step& step;
        ~Held() { step.Release(); }
    } held{step};
    write();
    if (stopped.load(std::memory_order_acquire)) return;
    std::vector<MemoryRuns> perRange(ranges.size());
    for (const auto& run : written) {
        noteStore(run.first, run.second - run.first, false);
        for (auto range = std::partition_point(ranges.begin(), ranges.end(), [&](const Range& candidate) { return candidate.end <= run.first; }); range != ranges.end() && range->begin < run.second; ++range) {
            perRange[static_cast<std::size_t>(range - ranges.begin())].emplace_back(std::max(run.first, range->begin), std::min(run.second, range->end));
        }
    }
    Timing timing;
    const auto changes = compare(perRange, timing);
    std::uint64_t overwritten = 0;
    for (const auto& change : changes) overwritten += std::exchange(gpuWritten[digestIndex(change.address)], std::uint8_t{0});
    totals.overwrittenPages += overwritten;
    std::string entry = "{\"pass\":\"cpu." + std::to_string(writes++) + "\",\"kind\":\"cpu\",\"cause\":\"";
    entry += cause;
    writeEntry(entry + "\",\"frame\":" + std::to_string(totals.frames) + ",\"overwritten_gpu_pages\":" + std::to_string(overwritten), changes);
}

void PassRecorder::finishRecord() {
    flush();
    Timing timing;
    auto unattributed = scan(timing, true);
    addDrawnDepth(unattributed);
    if (options.size == PassSize::Replay) {
        std::string entry = "{\"pass\":\"replay\",\"kind\":\"replay\",\"frame\":0,\"skipped\":" + std::to_string(totals.skipped);
        if (options.everyContent) entry += ",\"content_before\":0,\"content_after\":" + std::to_string(storeContent());
        writeEntry(std::move(entry), std::exchange(unattributed, {}));
    }
    totals.unattributedPages = unattributed.size();
    std::vector<std::uint64_t> first;
    for (std::size_t index = 0; index < std::min(unattributed.size(), ListedPages); ++index) first.push_back(unattributed[index].address);
    std::string listed = "[";
    for (const auto address : first) listed += (listed.size() == 1 ? "" : ",") + std::to_string(address);
    MemoryRuns masks;
    for (const auto& [begin, last] : clocks) masks.emplace_back(begin, last - begin);
    passes << "{\"kind\":\"end\",\"frames\":" << totals.frames << ",\"entries\":" << totals.entries << ",\"changed_pages\":" << totals.changedPages << ",\"skipped\":" << totals.skipped << ",\"overwritten_gpu_pages\":" << totals.overwrittenPages << ",\"unattributed_pages\":" << totals.unattributedPages << ",\"unattributed\":" << listed << "]"
           << ",\"clocks\":" << pairList(masks) << ",\"digest\":\"" << hexadecimal(GuestMemory::PageDigest(reinterpret_cast<const std::byte*>(digests.data()), digests.size() * sizeof(std::uint64_t))) << "\"}\n";
    requireWritten(passes, "passes.jsonl");
    requireWritten(packets, "packets.jsonl");
    inputs->Finish();
    requireWritten(pages, "pages.bin");
    requireWritten(timings, "timings.jsonl");
    if (options.countDraws) requireWritten(draws, "draws.jsonl");
    if (content != nullptr) content->Finish("{\"pass_content\":1}\n");
    stopped.store(true, std::memory_order_release);
}

PassRecorderTotals PassRecorder::Finish() {
    step.Acquire();
    struct Held {
        Step& step;
        ~Held() { step.Release(); }
    } held{step};
    if (!stopped.load(std::memory_order_acquire)) finishRecord();
    return totals;
}

}
