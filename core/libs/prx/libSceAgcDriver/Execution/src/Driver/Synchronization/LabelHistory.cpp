#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/LabelLedger.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/LabelWriters.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/SynchronizationStatistics.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libkernel/Pthread/include/WaitNotes.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <utility>

namespace AgcDriver::DriverDetail {

namespace {

std::uint64_t steadyNanos() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

struct StoreRecord {
    std::atomic<std::uint64_t> address{0};
    std::atomic<std::uint64_t> value{0};
    std::atomic<std::uint64_t> nanos{0};
    std::atomic<std::uint32_t> bytes{0};
    std::atomic<std::uint32_t> queue{0};
};

constexpr std::size_t StoreRecords = 1024;
StoreRecord storeHistory[StoreRecords];
std::atomic<std::uint64_t> storeCursor{0};

void noteStoreRecord(std::uint64_t address, std::span<const std::byte> bytes, std::uint32_t queue) noexcept {
    auto& record = storeHistory[storeCursor.fetch_add(1, std::memory_order_relaxed) % StoreRecords];
    std::uint64_t value = 0;
    std::memcpy(&value, bytes.data(), std::min(bytes.size(), sizeof(value)));
    record.bytes.store(0, std::memory_order_relaxed);
    record.address.store(address, std::memory_order_relaxed);
    record.value.store(value, std::memory_order_relaxed);
    record.nanos.store(steadyNanos(), std::memory_order_relaxed);
    record.queue.store(queue, std::memory_order_relaxed);
    record.bytes.store(static_cast<std::uint32_t>(bytes.size()), std::memory_order_release);
}

class Text {
public:
    Text(char* out, std::size_t capacity) noexcept : out(out), capacity(capacity) {
        if (capacity != 0) out[0] = '\0';
    }

    void Add(const char* format, ...) noexcept {
        if (length + 1 >= capacity) return;
        va_list arguments;
        va_start(arguments, format);
        const int added = std::vsnprintf(out + length, capacity - length, format, arguments);
        va_end(arguments);
        if (added > 0) length = std::min(length + static_cast<std::size_t>(added), capacity - 1);
    }

    void AddAge(std::uint64_t now, std::uint64_t then) noexcept {
        const auto tenths = now > then ? (now - then) / 100000u : 0u;
        Add("%llu.%llu ms ago", static_cast<unsigned long long>(tenths / 10), static_cast<unsigned long long>(tenths % 10));
    }

private:
    char* out;
    std::size_t capacity;
    std::size_t length = 0;
};

const char* packetName(std::uint32_t opcode) noexcept {
    switch (opcode) {
        case 0x49: return "RELEASE_MEM";
        case 0x37: return "WRITE_DATA";
        case 0x40: return "COPY_DATA";
        case 0x50: return "DMA_DATA";
        default: return "packet";
    }
}

std::uint64_t bytesAt(std::uint64_t value, std::uint64_t offset, std::uint64_t bytes, std::uint64_t& mask) noexcept {
    const auto kept = std::min<std::uint64_t>(bytes - offset, sizeof(value) - offset);
    mask = kept >= sizeof(value) ? ~0ull : (1ull << (kept * 8u)) - 1u;
    return (value >> (offset * 8u)) & mask;
}

struct WaitDescribers {
    WaitDescribers() { LibkernelRegisterWaitDescribers_nid_no_patch(&DescribeGuestAddress, &DescribeDriverState); }
    ~WaitDescribers() { LibkernelUnregisterWaitDescribers_nid_no_patch(&DescribeGuestAddress, &DescribeDriverState); }
};

const WaitDescribers waitDescribers;

}

bool DescribeGuestAddress(std::uint64_t address, std::uint64_t value, char* out, std::size_t capacity) noexcept {
    Text text(out, capacity);
    const auto now = steadyNanos();
    WriteRecord written{};
    std::size_t writes = 0;
    auto& mutex = Driver::writeHistoryMutex();
    const bool locked = mutex.try_lock();
    if (locked) {
        std::lock_guard lock(mutex, std::adopt_lock);
        for (const auto& record : Driver::writeHistory()) {
            if (record.length == 0 || record.target > address || address >= record.target + std::max<std::uint64_t>(record.length, 4)) continue;
            if (writes++ == 0 || record.order > written.order) written = record;
        }
    }
    std::uint64_t storedAddress = 0, storedValue = 0, storedNanos = 0;
    std::uint32_t storedBytes = 0, storedQueue = 0;
    for (const auto& record : storeHistory) {
        const auto bytes = record.bytes.load(std::memory_order_acquire);
        const auto start = record.address.load(std::memory_order_relaxed);
        const auto nanos = record.nanos.load(std::memory_order_relaxed);
        if (bytes == 0 || start > address || address >= start + bytes || nanos < storedNanos) continue;
        storedAddress = start;
        storedValue = record.value.load(std::memory_order_relaxed);
        storedNanos = nanos;
        storedBytes = bytes;
        storedQueue = record.queue.load(std::memory_order_relaxed);
    }
    if (writes == 0 && storedBytes == 0) {
        if (!locked) text.Add("no label store by us in the last %zu, and the packet write history was locked", StoreRecords);
        return !locked;
    }
    std::uint64_t mask = ~0ull;
    if (writes != 0) {
        text.Add("%zu packet write(s) in the write history; the last, %s on queue 0x%x to 0x%llx+0x%llx, ", writes, packetName(written.opcode), written.queue, static_cast<unsigned long long>(written.target), static_cast<unsigned long long>(written.length));
        text.AddAge(now, written.nanos);
        const auto offset = address - written.target;
        if (written.valued && offset < written.length && offset < sizeof(written.value)) {
            const auto wrote = bytesAt(written.value, offset, written.length, mask);
            text.Add(", wrote 0x%llx here", static_cast<unsigned long long>(wrote));
        }
    } else {
        text.Add(locked ? "no packet write in the write history" : "packet write history locked");
    }
    if (storedBytes != 0) {
        const auto offset = address - storedAddress;
        std::uint64_t storedMask = ~0ull;
        const auto stored = offset < sizeof(storedValue) ? bytesAt(storedValue, offset, storedBytes, storedMask) : 0;
        text.Add("; our last label store here, queue 0x%x, ", storedQueue);
        text.AddAge(now, storedNanos);
        if (offset < sizeof(storedValue)) {
            text.Add(", stored 0x%llx; memory %s it", static_cast<unsigned long long>(stored), (value & storedMask) == stored ? "holds" : "does not hold");
        }
    } else {
        text.Add("; no label store here in our last %zu label stores", StoreRecords);
    }
    if (writes != 0 && (storedBytes == 0 || storedNanos < written.nanos)) text.Add("; the last packet write is newer than our last store, so it is still queued in our layer or was never stored");
    return true;
}

void DescribeDriverState(char* out, std::size_t capacity) noexcept {
    Text text(out, capacity);
    const auto now = steadyNanos();
    text.Add("queue 0 worker %s; %llu label(s) deferred on host threads; ", queue0Dormant.load(std::memory_order_relaxed) ? "asleep" : "not asleep", static_cast<unsigned long long>(deferredLabelsHeld.load(std::memory_order_relaxed)));
    if (const auto since = Graphics::Recorder::PendingLabelSince()) {
        text.Add("a recorded label not submitted since ");
        text.AddAge(now, static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(since->time_since_epoch()).count()));
    } else {
        text.Add("no recorded label waiting for submission");
    }
    text.Add("; %llu recorded command(s) since the last submission; %llu completion label(s), %llu completion store(s) and %llu write-back completion(s) not reaped",
             static_cast<unsigned long long>(Graphics::Recorder::RecordedWorkSinceSubmit()), static_cast<unsigned long long>(Graphics::Recorder::PendingCompletionLabels()),
             static_cast<unsigned long long>(Graphics::Recorder::PendingCompletionStores()), static_cast<unsigned long long>(Graphics::Recorder::PendingWriteBackCompletions()));
    std::uint64_t oldest = 0, newest = 0;
    std::size_t records = 0;
    auto& mutex = Driver::writeHistoryMutex();
    if (mutex.try_lock()) {
        std::lock_guard lock(mutex, std::adopt_lock);
        for (const auto& record : Driver::writeHistory()) {
            if (record.length == 0) continue;
            ++records;
            if (oldest == 0 || record.nanos < oldest) oldest = record.nanos;
            newest = std::max(newest, record.nanos);
        }
        text.Add("; packet write history holds %zu write(s)", records);
        if (records != 0) {
            text.Add(", oldest ");
            text.AddAge(now, oldest);
            text.Add(", newest ");
            text.AddAge(now, newest);
        }
    } else {
        text.Add("; packet write history locked");
    }
    oldest = 0;
    newest = 0;
    records = 0;
    for (const auto& record : storeHistory) {
        if (record.bytes.load(std::memory_order_acquire) == 0) continue;
        const auto nanos = record.nanos.load(std::memory_order_relaxed);
        ++records;
        if (oldest == 0 || nanos < oldest) oldest = nanos;
        newest = std::max(newest, nanos);
    }
    text.Add("; label store history holds %zu store(s)", records);
    if (records != 0) {
        text.Add(", oldest ");
        text.AddAge(now, oldest);
        text.Add(", newest ");
        text.AddAge(now, newest);
    }
}

void Driver::noteLabelStore(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue, bool ordered) {
    if (address % sizeof(std::uint32_t) == 0 && !bytes.empty() && bytes.size() % sizeof(std::uint32_t) == 0) {
        if (auto* writers = TracedLabelWriters()) writers->Note(address, bytes, queue);
        if (LabelLedgerEnabled()) LedgerStored(queue, address, bytes);
    }
    if (!KeepsLabelStore(address, bytes.size())) return;
    noteStoreRecord(address, bytes, queue);
    const auto generation = GuestMemory::TrackerGeneration();
    std::lock_guard lock(labelStoresMutex);
    for (std::size_t offset = 0; offset < bytes.size(); offset += 4) {
        auto& history = labelStores[address + offset];
        std::shift_right(history.begin(), history.end(), 1);
        history[0].stamp = stamp;
        history[0].queue = queue;
        history[0].generation = generation;
        history[0].ordered = ordered;
        std::memcpy(&history[0].value, bytes.data() + offset, 4);
        if (tracksLabels) untakenLabels.push_back({address + offset, history[0].value});
    }
}

void Driver::TrackLabelStores() {
    std::lock_guard lock(labelStoresMutex);
    tracksLabels = true;
}

std::vector<StoredLabel> Driver::TakeLabelStores() {
    std::lock_guard lock(labelStoresMutex);
    return std::exchange(untakenLabels, {});
}

bool Driver::AwaitedStorePending(const AwaitedWait& wait) {
    std::lock_guard lock(mutex);
    return std::ranges::any_of(workers, [&](const auto& entry) {
        if (entry.first == wait.queue) return false;
        for (std::uint64_t dword = wait.address; dword < wait.address + std::max(wait.bytes, 4u); dword += 4) {
            if (entry.second.unfinishedWrites.contains(dword)) return true;
        }
        return false;
    });
}

void Driver::noteLabelPass(std::span<const std::uint32_t> packet, std::uint32_t queue) {
    const auto opcode = (packet[0] >> 8u) & 0xffu;
    if ((opcode != 0x3c && opcode != 0x93) || packet.size() < 7 || ((packet[1] >> 4u) & 3u) != 1u) return;
    const auto bytes = Pm4::WaitAwaitedBytes(packet);
    const std::uint64_t address = (packet[2] & (bytes == 8 ? ~7u : ~3u)) | (static_cast<std::uint64_t>(packet[3]) << 32u);
    const auto passed = eventSerial.load(std::memory_order_acquire);
    std::lock_guard lock(labelStoresMutex);
    for (std::size_t offset = 0; offset < bytes; offset += 4) labelTakes.Pass(queue, address + offset, passed);
}

void Driver::retireLabelTakes(std::uint32_t queue, std::uint64_t received) {
    std::lock_guard lock(labelStoresMutex);
    labelTakes.Retire(queue, received);
}

void Driver::noteLabelIssue(std::span<const std::uint32_t> packet, std::uint32_t queue) {
    const auto mayTake = [&](std::uint64_t address, std::uint64_t bytes) {
        for (std::uint64_t offset = 0; offset < bytes; offset += 4) {
            if (labelTakes.MayHavePass(queue, address + offset)) return true;
        }
        return false;
    };
    const auto take = [&](std::uint64_t address, std::uint64_t bytes) {
        for (std::uint64_t offset = 0; offset < bytes; offset += 4) labelTakes.Take(queue, address + offset);
    };
    switch ((packet[0] >> 8u) & 0xffu) {
        case 0x37: case 0x49: {
            const auto label = Pm4::DecodeLabelWrite(packet);
            if (!label.has_value() || !KeepsLabelStore(label->address, label->Bytes().size()) || !mayTake(label->address, label->Bytes().size())) return;
            std::lock_guard lock(labelStoresMutex);
            take(label->address, label->Bytes().size());
            return;
        }
        case 0x40: case 0x50: case 0x83: break;
        default: return;
    }
    auto stores = Pm4::DecodeStores(packet);
    std::erase_if(stores, [&](const Pm4::PacketStore& store) { return store.conditional || !KeepsLabelStore(store.address, static_cast<std::size_t>(store.bytes)) || !mayTake(store.address, store.bytes); });
    if (stores.empty()) return;
    std::lock_guard lock(labelStoresMutex);
    for (const auto& store : stores) take(store.address, store.bytes);
}

bool Driver::findWaitProducer(std::uint64_t address, std::size_t bytes, std::uint64_t& token) {
    std::lock_guard lock(mutex);
    token = 0;
    std::vector<std::uint64_t> frontier{address};
    std::unordered_set<std::uint32_t> visited;
    bool found = false;
    for (std::size_t depth = 0; depth < 8 && !frontier.empty(); ++depth) {
        const std::size_t span = depth == 0 ? bytes : 8;
        std::vector<std::uint64_t> next;
        for (const auto current : frontier) {
            for (const auto& [queue, worker] : workers) {
                bool holds = false;
                for (std::size_t offset = 0; offset < span; offset += 4) {
                    if (worker.unfinishedWrites.contains(current + offset)) {
                        holds = true;
                        break;
                    }
                }
                if (!holds || !visited.insert(queue).second) continue;
                found = true;
                std::uint64_t motion = worker.executingPacket.load(std::memory_order_relaxed) & 0xffffffffull;
                motion |= static_cast<std::uint64_t>(worker.pending.size() & 0xffu) << 32;
                motion |= static_cast<std::uint64_t>(queue & 0xffu) << 40;
                motion *= 0x9e3779b97f4a7c15ull + 2ull * queue;
                const auto shift = depth * 8;
                token ^= shift == 0 ? motion : ((motion << shift) | (motion >> (64 - shift)));
                if (queue != 0 && (queue < 0x20 || queue > SubmissionQueueEnd)) continue;
                const auto slot = queue == 0 ? 0 : queue - 0x20 + 1;
                if (const auto awaited = awaitedSlots[slot].address.load(std::memory_order_acquire); awaited != 0) next.push_back(awaited);
            }
        }
        std::sort(next.begin(), next.end());
        next.erase(std::unique(next.begin(), next.end()), next.end());
        frontier = std::move(next);
    }
    return found;
}

std::uint64_t Driver::storeOrderingSince(std::span<const std::uint32_t> packet, std::uint64_t address, std::size_t bytes, std::uint64_t received, std::uint32_t queue) {
    if (!GuestMemory::CollectWalksShared()) return 0;
    std::uint32_t writer = queue;
    std::uint64_t generation = 0;
    {
        std::lock_guard lock(labelStoresMutex);
        const auto low = labelStores.find(address);
        if (low == labelStores.end()) return 0;
        const auto high = bytes == 8 ? labelStores.find(address + 4) : labelStores.end();
        if (bytes == 8 && high == labelStores.end()) return 0;
        const LabelStore* matched = nullptr;
        for (std::size_t index = 0; index < low->second.size(); ++index) {
            const auto& store = low->second[index];
            if (store.stamp <= received || !store.ordered || store.generation == 0) return 0;
            if (bytes == 8 && high->second[index].stamp != store.stamp) return 0;
            const std::uint64_t value = store.value | (bytes == 8 ? static_cast<std::uint64_t>(high->second[index].value) << 32u : 0u);
            if (Pm4::WaitComparesValue(packet, value)) {
                matched = &store;
                break;
            }
        }
        if (matched == nullptr) return 0;
        writer = matched->queue;
        generation = matched->generation;
    }
    if (!GuestMemory::UnchangedSinceCollected(address, bytes, generation)) return 0;
    return writer == queue ? GuestMemory::CollectSince() : queueEpochSince(writer);
}

bool Driver::storedSince(std::span<const std::uint32_t> packet, std::uint64_t address, std::size_t bytes, std::uint64_t received, std::uint32_t queue, std::uint32_t* writer) {
    std::lock_guard lock(labelStoresMutex);
    const auto low = labelStores.find(address);
    if (low == labelStores.end()) return false;
    const auto high = bytes == 8 ? labelStores.find(address + 4) : labelStores.end();
    if (bytes == 8 && high == labelStores.end()) return false;
    std::uint64_t taken = 0;
    for (std::size_t offset = 0; offset < bytes; offset += 4) taken = std::max(taken, labelTakes.Taken(queue, address + offset));
    for (const auto& store : low->second) {
        if (store.stamp <= received || (store.queue != queue && store.stamp <= taken)) continue;
        std::uint64_t value = store.value;
        if (bytes == 8) {
            const auto upper = std::find_if(high->second.begin(), high->second.end(), [&](const LabelStore& other) { return other.stamp == store.stamp; });
            if (upper == high->second.end()) continue;
            value |= static_cast<std::uint64_t>(upper->value) << 32u;
        }
        if (Pm4::WaitComparesValue(packet, value)) {
            if (writer != nullptr) *writer = store.queue;
            return true;
        }
    }
    return false;
}

void Driver::traceLabel(std::span<const std::uint32_t> packet, std::uint32_t queue) {
    static const std::uint64_t watched = [] {
        const char* value = std::getenv("APS5_TRACE_LABEL");
        return value ? std::strtoull(value, nullptr, 16) : 0ull;
    }();
    const auto opcode = (packet[0] >> 8u) & 0xffu;
    std::uint64_t target = 0;
    const char* kind = nullptr;
    if (opcode == 0x49 && packet.size() >= 7) { target = packet[3] | (static_cast<std::uint64_t>(packet[4]) << 32u); kind = "RELEASE_MEM"; }
    else if (opcode == 0x37 && packet.size() >= 5) { target = packet[2] | (static_cast<std::uint64_t>(packet[3]) << 32u); kind = "WRITE_DATA"; }
    else if ((opcode == 0x3c || opcode == 0x93) && packet.size() >= 7) { target = (packet[2] & (Pm4::WaitAwaitedBytes(packet) == 8 ? ~7u : ~3u)) | (static_cast<std::uint64_t>(packet[3]) << 32u); kind = "WAIT_REG_MEM"; }
    else if (opcode == 0x40 && packet.size() >= 6) { target = packet[4] | (static_cast<std::uint64_t>(packet[5]) << 32u); kind = "COPY_DATA"; }
    std::uint64_t length = 4;
    std::uint64_t value = 0;
    bool valued = false;
    if (opcode == 0x49 || opcode == 0x37) {
        if (const auto label = Pm4::DecodeLabelWrite(packet)) {
            length = label->Bytes().size();
            const bool clocked = opcode == 0x49 && packet.size() >= 3 && ((packet[2] >> 29u) & 7u) >= 3u;
            if (length <= sizeof(value) && !clocked) {
                std::memcpy(&value, label->Bytes().data(), length);
                valued = true;
            }
        }
    }
    if (opcode == 0x50 && packet.size() >= 7) {
        target = packet[4] | (static_cast<std::uint64_t>(packet[5]) << 32u);
        length = packet[6] & 0x3ffffffu;
        kind = "DMA_DATA";
    }
    if (kind == nullptr) return;
    if (std::string_view(kind) != "WAIT_REG_MEM") {
        std::lock_guard lock(writeHistoryMutex());
        const auto order = writeCursor()++;
        auto& entry = writeHistory()[order % writeHistory().size()];
        entry = {target, length, queue, opcode, order, value, valued, static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count())};
    }
    static const std::uint64_t span = [] {
        const char* value = std::getenv("APS5_LOCAL_TRACE_LABEL_SPAN");
        return value ? std::strtoull(value, nullptr, 16) : 0x100ull;
    }();
    if (watched == 0 || target + length + span < watched || target > watched + span) return;
    std::fprintf(stderr, "[label] %lld ms queue 0x%x %s 0x%llx:", static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()), queue, kind, static_cast<unsigned long long>(target));
    for (std::size_t i = 1; i < packet.size() && i < 9; ++i) std::fprintf(stderr, " %08x", packet[i]);
    std::fprintf(stderr, "\n");
}

std::array<WriteRecord, 16384>& Driver::writeHistory() {
    static std::array<WriteRecord, 16384> history{};
    return history;
}

AgcDriver::Mutex& Driver::writeHistoryMutex() {
    static AgcDriver::Mutex mutex;
    return mutex;
}

std::size_t& Driver::writeCursor() {
    static std::size_t cursor = 0;
    return cursor;
}

}
