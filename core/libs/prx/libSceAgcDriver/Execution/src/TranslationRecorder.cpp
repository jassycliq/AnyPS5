#include "prx/libSceAgcDriver/Execution/include/TranslationRecorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TranslationRequestStore.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "CacheKey.hpp"
#include "RdnaDecoder/RdnaInstructionDecoder.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace AgcDriver::TranslationRecorder {

namespace {

namespace Store = Graphics::TranslationStore;

constexpr std::uint64_t QueueLimitBytes = std::uint64_t{64} << 20u;
constexpr std::uint64_t ErrorsBeforeOff = 4u;

struct Pending {
    std::optional<Store::RequestRecord> request;
    std::vector<std::uint32_t> code;
    std::optional<Store::SeenRecord> seen;
    std::uint64_t bytes = 0;
};

struct State {
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable drained;
    bool started = false;
    bool disabled = false;
    bool writing = false;
    std::atomic<bool> recording{false};
    std::filesystem::path store;
    Store::TargetRecord target;
    std::unordered_set<Store::RequestId, Store::RequestIdHash> metThisProcess;
    std::unordered_set<Store::RequestId, Store::RequestIdHash> recorded;
    std::unordered_set<Store::CodeId, Store::CodeIdHash> knownCode;
    bool indexLoaded = false;
    std::deque<Pending> queue;
    std::uint64_t queuedBytes = 0;
    std::uint64_t rank = 0;
    std::uint64_t runId = 0;
    std::chrono::steady_clock::time_point started_at = std::chrono::steady_clock::now();
    std::atomic<std::uint64_t> requests{0};
    std::atomic<std::uint64_t> seen{0};
    std::atomic<std::uint64_t> code{0};
    std::atomic<std::uint64_t> refusals{0};
    std::atomic<std::uint64_t> dropped{0};
    std::atomic<std::uint64_t> errors{0};
    std::atomic<std::uint64_t> writeFailures{0};
};

State& state() {
    // Never destroyed: the writer thread may outlive static destruction at process exit.
    static auto* instance = new State();
    return *instance;
}

bool switchedOff() {
    const char* value = std::getenv("APS5_NO_TRANSLATION_RECORD");
    return value != nullptr && *value != 0 && std::strcmp(value, "0") != 0;
}

}

std::vector<std::byte> SwitchTail() {
    static constexpr std::array<std::uint32_t, 1> EndProgram{0xbf810000u};
    ShaderRecompiler::RecompileRequest request{};
    request.shader = {ShaderRecompiler::ShaderStage::Compute, 0u, EndProgram, 0u, {}};
    request.context.waveSize = 64u;
    request.context.compute = ShaderRecompiler::ShaderComputeStageInfo{};
    std::vector<std::byte> key;
    ShaderRecompiler::ShaderDiskCache::BuildKey(request, 64u, key);
    std::vector<std::uint64_t> words;
    ShaderRecompiler::RecompileCacheKey::Build(request, words);
    const std::size_t head = 4u + 4u + 8u + 1u;
    const auto offset = head + 8u + words.size() * 8u + 8u + EndProgram.size() * 4u + 4u + 16u;
    return offset <= key.size() ? std::vector<std::byte>(key.begin() + static_cast<std::ptrdiff_t>(offset), key.end()) : std::vector<std::byte>{};
}

namespace {

void enqueue(State& s, Pending pending) {
    std::lock_guard lock(s.mutex);
    if (s.queuedBytes + pending.bytes > QueueLimitBytes) {
        s.dropped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    s.queuedBytes += pending.bytes;
    s.queue.push_back(std::move(pending));
    s.wake.notify_one();
}

void observe(const ShaderRecompiler::TranslationEvent& event) noexcept {
    auto& s = state();
    if (!s.recording.load(std::memory_order_acquire) || event.request == nullptr) return;
    try {
        const auto id = Store::RequestIdOf(event.diskKey);
        std::uint64_t rank = 0;
        bool recorded = false;
        bool loaded = false;
        const auto milliseconds = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - s.started_at).count());
        {
            std::lock_guard lock(s.mutex);
            if (!s.metThisProcess.insert(id).second) return;
            rank = ++s.rank;
            recorded = s.recorded.contains(id);
            loaded = s.indexLoaded;
        }
        Pending note;
        note.seen = Store::SeenRecord{id, s.target.sourceVersion, s.runId, rank, milliseconds, event.hit};
        note.bytes = 64u;
        enqueue(s, std::move(note));
        s.seen.fetch_add(1, std::memory_order_relaxed);
        // A hit records the request too while the store's index is loading, or when the store holds
        // only an imported form of it: the title's own form replaces that.
        if (event.hit && loaded && recorded) return;
        const auto& request = *event.request;
        std::uint8_t flags = 0;
        auto address = event.entryAddress;
        if (address == 0u) {
            address = request.shader.codeAddress;
            flags |= Store::AddressFromRequest;
        }
        auto compact = Store::EncodeCompactRequest(request);
        const auto decoded = Store::DecodeCompactRequest(compact, Store::CompactCodecVersion, request.shader.code, address, request.target);
        if (decoded == nullptr || !ShaderRecompiler::ShaderDiskCache::RebuildsKey(decoded->request, event.diskKey)) {
            const auto refused = s.refusals.fetch_add(1, std::memory_order_relaxed);
            if (refused < 4u) std::fprintf(stderr, "[translation-record] not recorded: stage %u at 0x%llx does not rebuild its disk key from its record\n", static_cast<unsigned>(request.shader.stage), static_cast<unsigned long long>(address));
            return;
        }
        Pending pending;
        auto& record = pending.request.emplace();
        record.id = id;
        record.sourceVersion = s.target.sourceVersion;
        record.layoutVersion = ShaderRecompiler::RecompileCacheKey::LayoutVersion;
        record.targetId = s.target.targetId;
        record.code = Store::CodeIdOf(request.shader.code);
        record.origin = Store::Origin::Recorded;
        record.flags = flags;
        record.entryAddress = address;
        record.planAddress = event.planAddress;
        record.firstUseMilliseconds = milliseconds;
        record.expectedEntryBytes = event.spirvWords * sizeof(std::uint32_t);
        record.stage = static_cast<std::uint32_t>(request.shader.stage);
        record.waveSize = request.context.waveSize;
        record.compact = std::move(compact);
        pending.bytes = record.compact.size() + 256u;
        {
            std::lock_guard lock(s.mutex);
            if (s.knownCode.insert(record.code).second) {
                pending.code.assign(request.shader.code.begin(), request.shader.code.end());
                pending.bytes += request.shader.code.size_bytes();
            }
            s.recorded.insert(id);
        }
        enqueue(s, std::move(pending));
    } catch (...) {
        if (s.errors.fetch_add(1, std::memory_order_relaxed) + 1u >= ErrorsBeforeOff) {
            s.recording.store(false, std::memory_order_release);
            ShaderRecompiler::SetTranslationObserver(nullptr);
            std::fprintf(stderr, "[translation-record] stopped recording after %llu errors\n", static_cast<unsigned long long>(ErrorsBeforeOff));
        }
    }
}

void writeTarget(State& s) {
    const std::array records{Store::Encode(s.target)};
    if (!Store::Append(s.store, records)) s.writeFailures.fetch_add(1, std::memory_order_relaxed);
}

void run(State& s) {
    // Requests the store holds in the title's own form: a hit met before the index was read queues
    // its request too, and the writer drops it here.
    std::unordered_set<Store::RequestId, Store::RequestIdHash> stored;
    std::unordered_set<Store::CodeId, Store::CodeIdHash> storedCode;
    {
        const auto contents = Store::Read(s.store, Store::ReadMode::Index);
        for (const auto& request : contents.requests) {
            if (request.origin == Store::Origin::Recorded) stored.insert(request.id);
        }
        for (const auto& [code, location] : contents.code) storedCode.insert(code);
        bool targetKnown = false;
        for (const auto& target : contents.targets) targetKnown = targetKnown || target.targetId == s.target.targetId;
        if (!targetKnown) writeTarget(s);
        std::lock_guard lock(s.mutex);
        for (const auto& request : contents.requests) {
            if (request.origin == Store::Origin::Recorded) s.recorded.insert(request.id);
        }
        for (const auto& [code, location] : contents.code) s.knownCode.insert(code);
        s.indexLoaded = true;
        s.drained.notify_all();
    }
    for (;;) {
        std::deque<Pending> batch;
        {
            std::unique_lock lock(s.mutex);
            s.wake.wait_for(lock, std::chrono::seconds(2), [&] { return !s.queue.empty(); });
            batch.swap(s.queue);
            s.queuedBytes = 0;
            s.writing = !batch.empty();
        }
        if (!batch.empty()) {
            std::vector<Store::Record> records;
            records.reserve(batch.size() * 2u);
            for (auto& pending : batch) {
                try {
                    if (!pending.code.empty() && storedCode.insert(Store::CodeIdOf(pending.code)).second) {
                        records.push_back(Store::EncodeCode(Store::CodeIdOf(pending.code), pending.code));
                        s.code.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (pending.request.has_value() && stored.insert(pending.request->id).second) {
                        records.push_back(Store::Encode(*pending.request));
                        s.requests.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (pending.seen.has_value()) records.push_back(Store::Encode(*pending.seen));
                } catch (...) {
                    s.errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (!Store::Append(s.store, records)) {
                const auto failures = s.writeFailures.fetch_add(1, std::memory_order_relaxed);
                if (failures < 4u) std::fprintf(stderr, "[translation-record] cannot append %zu records to %s\n", records.size(), s.store.string().c_str());
            }
        }
        std::lock_guard lock(s.mutex);
        s.writing = false;
        if (s.queue.empty()) s.drained.notify_all();
    }
}

void begin(State& s, Store::TargetRecord target, const std::filesystem::path& store) {
    std::lock_guard lock(s.mutex);
    if (s.started || s.disabled) return;
    s.started = true;
    s.store = store;
    s.target = std::move(target);
    std::random_device random;
    s.runId = (static_cast<std::uint64_t>(random()) << 32u) ^ static_cast<std::uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
    s.started_at = std::chrono::steady_clock::now();
    Libc::StartHostThread([&s] { run(s); }).detach();
    s.recording.store(true, std::memory_order_release);
    ShaderRecompiler::SetTranslationObserver(&observe);
}

}

std::uint64_t TargetIdOf(const Store::TargetRecord& target) {
    auto copy = target;
    copy.targetId = 0;
    const auto record = Store::Encode(copy);
    return ShaderRecompiler::HashBytes(record.payload, 0x74726731ull);
}


void StartForTest(const std::filesystem::path& store) {
    Store::TargetRecord target;
    target.process = Store::ProcessKind::Title;
    target.gcn = ShaderRecompiler::GcnGuestShaders() ? 1u : 0u;
    target.layoutVersion = ShaderRecompiler::RecompileCacheKey::LayoutVersion;
    target.sourceVersion = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    target.switches = SwitchTail();
    target.targetId = TargetIdOf(target);
    begin(state(), std::move(target), store);
}

void StartRecording(Store::TargetRecord target, const std::filesystem::path& store) {
    auto& s = state();
    {
        std::lock_guard lock(s.mutex);
        if (s.started || s.disabled) return;
    }
    if (switchedOff() || !ShaderRecompiler::ShaderDiskCache::Enabled() || store.empty()) return;
    begin(s, std::move(target), store);
    std::fprintf(stderr, "[translation-record] recording shader translation requests in %s\n", store.string().c_str());
}

void Disable() {
    auto& s = state();
    std::lock_guard lock(s.mutex);
    s.disabled = true;
    s.recording.store(false, std::memory_order_release);
    if (s.started) ShaderRecompiler::SetTranslationObserver(nullptr);
}

void Flush() {
    auto& s = state();
    std::unique_lock lock(s.mutex);
    if (!s.started) return;
    s.wake.notify_one();
    s.drained.wait_for(lock, std::chrono::seconds(30), [&] { return s.queue.empty() && !s.writing && s.indexLoaded; });
}

Counters Totals() {
    const auto& s = state();
    return {s.requests.load(std::memory_order_relaxed), s.seen.load(std::memory_order_relaxed), s.code.load(std::memory_order_relaxed), s.refusals.load(std::memory_order_relaxed), s.dropped.load(std::memory_order_relaxed), s.errors.load(std::memory_order_relaxed), s.writeFailures.load(std::memory_order_relaxed)};
}

}
