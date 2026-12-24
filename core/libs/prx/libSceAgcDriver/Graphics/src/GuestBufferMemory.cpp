#include "prx/libkernel/include/Api.hpp"
#include "prx/libSceAgcDriver/Graphics/include/MemoryAccounting.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceTrace.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ImportHeat.hpp"
#include "prx/libSceAgcDriver/Graphics/include/MapImportGate.hpp"
#include "prx/libSceAgcDriver/Graphics/include/AdaptiveStaging.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include "ThreadOwned.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SnapshotCopies.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BdaResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ResidentMirror.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ReferenceStorage.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/UnitShadow.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/CaptureTrace.hpp"
#include "prx/libSceAgcDriver/Execution/include/SubmissionSnapshots.hpp"
#include "prx/libc/include/CpuTopology.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "prx/libc/include/HostThreadLocal.hpp"
#include "prx/libc/include/general/AtomicSharedPtr.hpp"
#include "prx/libkernel/include/Api.hpp"
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <fcntl.h>
#include <sys/resource.h>
#ifdef __APPLE__
struct udmabuf_create {
    std::uint32_t memfd;
    std::uint32_t flags;
    std::uint64_t offset;
    std::uint64_t size;
};
struct udmabuf_create_item {
    std::uint32_t memfd;
    std::uint32_t pad;
    std::uint64_t offset;
    std::uint64_t size;
};
struct udmabuf_create_list {
    std::uint32_t flags;
    std::uint32_t count;
    udmabuf_create_item list[];
};
constexpr std::uint32_t UDMABUF_FLAGS_CLOEXEC = 0x01;
constexpr unsigned long UDMABUF_CREATE = 0;
constexpr unsigned long UDMABUF_CREATE_LIST = 0;
#include <mach/mach.h>
#include <mach/mach_vm.h>
#else
#include <linux/fs.h>
#include <linux/udmabuf.h>
#endif
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <array>
#include <vector>
#include <span>
#include <atomic>
#include <tuple>
#include <utility>
#include <functional>
#include <bit>
#include <condition_variable>
#include <deque>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <stop_token>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace AgcDriver::Graphics {

std::uint64_t GuestAliasSerial() {
#ifdef _WIN32
    return GuestArena::GuestArenaAliasSerial_nid_no_patch();
#else
    return GuestWriteWatch::GuestWriteWatchAliasSerial_nid_postfix();
#endif
}

namespace {

using GuestViews = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

enum class ViewListing : std::uint8_t { Listed, Unwatched, Refused, Capped };

struct GuestTopology {
    ViewListing listing = ViewListing::Refused;
    std::uint64_t stamp = 0;
    GuestViews views;
    std::uint64_t serial = 0;

    bool operator==(const GuestTopology& other) const {
        return listing == other.listing && stamp == other.stamp && views == other.views;
    }
};

GuestTopology guestTopology(std::uint64_t begin, std::uint64_t end);

bool singleGuestView(const GuestTopology& topology, std::uint64_t begin, std::uint64_t end) {
    if (topology.listing == ViewListing::Unwatched) return true;
    return topology.listing == ViewListing::Listed && topology.views.size() == 1 && topology.views.front() == std::pair{begin, end};
}

}

// Image mirrors. The main guest image (the PE at 0x7ff6b...) is MEM_IMAGE memory, which
// VK_EXT_external_memory_host refuses, and address-based shaders map every registered range, so each
// of their builds copied the whole image (~55 MiB: ~40 MiB of read-only sections snapshotted and copied
// again, ~15 MiB of writable ones copied twice). Instead one host-cached device buffer per registered
// image range persists here. Read-only ranges are filled once: their pages change only through an
// mprotect, which replaces the registered Range object, and a mirror whose Range is gone is rebuilt.
// Writable ranges keep a shadow of the guest bytes and copy the 64 KiB blocks that differ on each use.
// A mirror never holds the Range shared_ptr: a pinned range makes the guest's mprotect spin and fail.
struct ImageMirror {
    std::uint64_t base = 0;
    std::uint64_t bytes = 0;
    bool writable = false;
    bool heap = false;
    bool joinedHeap = false;
    bool sparse = false;
    // The path that made a heap mirror (MirrorMaker), for the release report under APS5_PROFILE_DRAW.
    std::uint8_t madeBy = 0;
    std::uint64_t reserved = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> committed;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    std::vector<std::uint64_t> generations;
    std::weak_ptr<const GuestAllocations::Range> range;
    std::shared_ptr<Buffer> buffer;
    std::shared_ptr<ResidentBuffer> resident;
    std::uint64_t accounted = 0;
    bool listed = false;
    // Writable ranges only: the guest bytes the mirror holds, compared on refresh and at write-back.
    std::vector<std::byte> shadow;
    // Identity for the life of this mirror (see ImageMirrorSerial); the top bit keeps mirror serials
    // apart from host import serials.
    std::uint64_t serial = 0;
    std::atomic<std::uint64_t> watchedSerial{0};
    std::uint64_t lastDispatch = 0;
    std::atomic<std::uint64_t> refills{0};
    std::uint64_t refillsTried = 0;
    // A writable heap range the write watch could not walk, served by comparison instead
    // (APS5_COMPARE_UNWATCHED_HEAP_MIB).
    bool compared = false;
    // The newest compare a space hit made of this writable mirror (see prepareSpaceMirrors): the
    // calling thread's collect epoch, the tracker generation read before its preparation, and the
    // range. Written and read under the device lock, the epoch last; a compare made in an older
    // epoch than the one recorded leaves the record as it is.
    std::atomic<std::uint64_t> comparedEpoch{0};
    std::uint64_t comparedGeneration = 0;
    std::uint64_t comparedBegin = 0;
    std::uint64_t comparedEnd = 0;
};

// The address space. An address-based build maps every readable registered range; building that
// list per build (the lease's ~1200 shared_ptrs, an import lookup per range, the sort and merge, the
// upload loop, the BDA table) repeated the same result while the registry stood still. One space is
// cached per device and taken by every build made while it is current: a pure function of the
// registry generation read BEFORE its lease was acquired (a mutation bumps the generation before it
// releases the registry, so an unchanged generation means the lease is the one a build would
// acquire now), the import registry's epoch (bumped by every retire, so the `direct` pointers of
// its regions stand) and the device. `base` holds the ranges served in place (imports, mirrors),
// sorted and free of per-build state; the ranges copied per build are `copied`, re-added to each
// build's own regions, as are the V#s and snapshots outside the space. The space's lease pins its
// ranges while any build, batch or the cache holds it; the registry's pin waiter (WaitForLeases)
// drops the cache's reference first, lock-free, so a guest free of a range held only by the cache
// costs no GPU wait. APS5_NO_ADDRESS_SPACE_CACHE=1 restores the per-build path.
struct HeapRunWatch {
    std::shared_ptr<GuestMemory::WriteSubscription> subscription;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    std::vector<std::size_t> byAddress;
    bool planned = false;
    bool ordered = true;
    bool settled = false;
    std::uint64_t baseline = 0;
    std::uint64_t forgetSerial = 0;
    std::vector<std::size_t> recheck;
};

// Space refresh memo (APS5_NO_SPACE_REFRESH_MEMO unset): what a space hit's refresh rests on, taken before it ran (see
// takeSpaceMark), and the space's memo of the last refresh that left its heap runs, and the last
// check that left its writable mirrors, with nothing to do.
struct SpaceMark {
    std::uint64_t epoch = 0;
    std::uint64_t since = 0;
    std::uint64_t unwatch = 0;
    std::uint64_t mapping = 0;
    std::uint64_t forget = 0;
    const Recorder* recorder = nullptr;
    std::uint64_t notes = 0;
    std::uint64_t imageVersion = 0;
    std::uint64_t unitSerial = 0;
};

struct SpaceRefreshMemo {
    AgcDriver::Mutex mutex;
    bool spansBuilt = false;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> heapSpans;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> mirrorSpans;
    // One per queue worker that hits the space (collect epochs are per thread), reused oldest first.
    // `generation`: the write subscription's, read when the refresh ended; `recheck`: the watch's
    // recheck list then; `revisit`: the runs a quiet hit still refreshes (the recheck list, the runs
    // the refresh flagged and the runs bumped while it ran), `revisitFlagged` per run.
    struct HeapArm {
        bool armed = false;
        SpaceMark mark;
        const GuestMemory::WriteSubscription* subscription = nullptr;
        std::uint64_t generation = 0;
        std::vector<std::size_t> recheck;
        std::vector<std::size_t> revisit;
        std::vector<std::uint8_t> revisitFlagged;
        // Changes with every arming and every prune: a prune applies only to the list it revisited.
        std::uint64_t serial = 0;
    };
    std::array<HeapArm, 4> heap{};
    std::uint64_t nextHeapSerial = 0;
    std::size_t nextHeap = 0;
    struct MirrorArm {
        bool armed = false;
        SpaceMark mark;
        // Mirror memo revisit (APS5_NO_MIRROR_MEMO_REVISIT unset): the writable mirrors (positions in writableMirrors, sorted) still
        // pending when the memo armed, checked one by one on every quiet hit, and the merged spans of
        // the others, which the quiet check covers instead of mirrorSpans. Both empty: none pending.
        std::vector<std::size_t> revisit;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    };
    std::array<MirrorArm, 4> mirrors{};
    std::size_t nextMirror = 0;
};

struct GuestBufferMemory::AddressSpace {
    std::uint64_t generation = 0;
    std::uint64_t importsEpoch = 0;
    VkDevice device = VK_NULL_HANDLE;
    // Identity for the life of this space (see CachedAddressTable).
    std::uint64_t serial = 0;
    GuestAllocations::Lease lease;
    std::vector<Region> base;
    struct HeapRun {
        std::uint64_t begin;
        std::uint64_t bytes;
        std::size_t first;
        std::size_t last;
    };
    bool mirrored = false;
    std::vector<ImageMirror*> mirrors;
    std::vector<std::size_t> writableMirrors;
    std::vector<ImageMirror*> heapMirrors;
    std::vector<HeapRun> heapRuns;
    std::vector<ImageMirror*> sparseMirrors;
    std::unique_ptr<std::atomic<std::uint64_t>[]> verified;
    mutable std::atomic<std::uint64_t> refreshedEpoch{0};
    mutable std::atomic<std::uint64_t> refreshedProof{0};
    mutable HeapRunWatch heapWatch;
    mutable SpaceRefreshMemo refreshMemo;
    std::vector<CopiedRange> copied;
    // The BDA table entries of `base`, in its order.
    std::vector<ShaderRecompiler::BdaAbi::Range> ranges;
    std::shared_ptr<const std::vector<std::pair<std::uint64_t, std::uint64_t>>> directReads;
    mutable AgcDriver::Mutex tableMutex;
    // A build table, or (with `slots`) a template: `ranges` with a slot word in place of each device
    // address taken from a build's own buffer-backed region (see CachedAddressTable), and the last
    // few fillings handed out, by the device addresses they were filled with.
    struct TableSlot {
        std::uint32_t entry;
        std::uint32_t region;
        std::uint64_t offset;
    };
    struct FilledTable {
        std::vector<std::uint64_t> devices;
        std::uint64_t serial;
        std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> ranges;
    };
    struct Table {
        std::uint64_t serial;
        std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> ranges;
        std::list<const std::vector<std::uint64_t>*>::iterator recent;
        bool templated = false;
        std::vector<TableSlot> slots;
        std::vector<std::uint32_t> slotRegions;
        std::vector<FilledTable> filled;
        std::size_t nextFilled = 0;
    };
    mutable std::map<std::vector<std::uint64_t>, Table> tables;
    mutable std::list<const std::vector<std::uint64_t>*> tableRecency;
};

std::atomic<std::uint64_t> testHeapMirrorBudget{0};

void SetHeapMirrorBudget(std::uint64_t bytes) {
    testHeapMirrorBudget.store(bytes, std::memory_order_release);
}

std::uint64_t HeapMirrorSlabBudget() {
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_HEAP_MIRROR_MIB");
        return (value ? std::strtoull(value, nullptr, 10) : 24576ull) << 20u;
    }();
    const auto test = testHeapMirrorBudget.load(std::memory_order_acquire);
    return test != 0 ? test : bytes;
}

bool unlessZero(const char* text) {
    return text == nullptr || *text != '0';
}

std::atomic<bool> heapMirrorRetry{unlessZero(std::getenv("APS5_HEAP_MIRROR_RETRY"))};

void SetHeapMirrorRetry(bool enabled) {
    heapMirrorRetry.store(enabled, std::memory_order_relaxed);
}

std::atomic<bool> importRetireCredit{unlessZero(std::getenv("APS5_IMPORT_RETIRE_CREDIT"))};

void SetImportRetireCredit(bool enabled) {
    importRetireCredit.store(enabled, std::memory_order_relaxed);
}

namespace {
// APS5_HEAP_MIRROR_RETRY=0 and APS5_IMPORT_RETIRE_CREDIT=0 turn these off for the whole run. The runtime switches
// APS5_NO_HEAP_MIRROR_RETRY and APS5_NO_IMPORT_RETIRE_CREDIT turn them off while set, so APS5_AB can compare them
// inside one run: owed heap bytes are dropped at the next build with retry off, and retired bytes already credited
// stay pinned until their work completes.
bool heapMirrorRetryOn() {
    return heapMirrorRetry.load(std::memory_order_relaxed) && !RuntimeSwitches::Set(RuntimeSwitch::NoHeapMirrorRetry);
}

bool importRetireCreditOn() {
    return importRetireCredit.load(std::memory_order_relaxed) && !RuntimeSwitches::Set(RuntimeSwitch::NoImportRetireCredit);
}

void clearCarriedShadows(VkDevice device);
void clearPassShadows(VkDevice device);
struct RefreshBlock;
static thread_local GuestBufferMemory* buildingBufferMemory = nullptr;
static thread_local std::vector<RefreshBlock>* buildingBlocks = nullptr;
static thread_local std::vector<MirrorPublishEntry>* publishing = nullptr;

std::atomic<std::uint64_t> importSetGeneration{1};

struct RetiredImport;

std::atomic<std::uint64_t> retiredPinnedBytes{0};
std::atomic<std::uint64_t> retiredLabelBytes{0};
std::atomic<bool> retiredPinnedReleased{false};
constexpr std::uint64_t HeapRetryBuilds = 64;

bool importUseTraced() {
    static const bool traced = std::getenv("APS5_TRACE_HOST_MEMORY") != nullptr;
    return traced;
}

struct AddressSpaceCache {
    AtomicSharedPtr<const GuestBufferMemory::AddressSpace> current;
    std::atomic<std::uint64_t> serials{0};
    // Set by the waiter's drop, cleared by the next publish: the rebuild's reason.
    std::atomic<bool> droppedByWaiter{false};
    std::atomic<std::uint64_t> hits{0};
    std::atomic<std::uint64_t> rebuiltFirst{0};
    std::atomic<std::uint64_t> rebuiltGeneration{0};
    std::atomic<std::uint64_t> rebuiltEpoch{0};
    std::atomic<std::uint64_t> rebuiltDevice{0};
    std::atomic<std::uint64_t> rebuiltWaiterDrop{0};
    std::atomic<std::uint64_t> unpublished{0};
    std::atomic<std::uint64_t> dissolvedOverlap{0};
    // dissolvedOverlap by cause: a V# half over the space, a write over a read taken over it, a
    // snapshot half over it.
    std::atomic<std::uint64_t> dissolvedPartialView{0};
    std::atomic<std::uint64_t> dissolvedWriteOverRead{0};
    std::atomic<std::uint64_t> dissolvedPartialSnapshot{0};
    std::atomic<std::uint64_t> dissolvedImports{0};
    std::atomic<std::uint64_t> waiterDrops{0};
    std::atomic<std::uint64_t> patchedEpoch{0};
    std::atomic<std::uint64_t> rebuiltGrowth{0};
    std::atomic<std::uint64_t> releasesWithoutRoom{0};
    std::atomic<std::uint64_t> rebuiltGrowthRelease{0};
    std::atomic<std::uint64_t> heapRetries{0};
    std::atomic<std::uint64_t> heapRetryImports{0};
    std::atomic<std::uint64_t> heapRetryOwed{0};
    std::atomic<std::uint64_t> heapRetryRetakes{0};
};

AddressSpaceCache& Spaces() {
    static AddressSpaceCache cache;
    return cache;
}

std::atomic<RetainedAddressSpace*> retainedSpaces{nullptr};

void pushRetained(RetainedAddressSpace* node) noexcept {
    node->next = retainedSpaces.load(std::memory_order_acquire);
    while (!retainedSpaces.compare_exchange_weak(node->next, node, std::memory_order_acq_rel, std::memory_order_acquire)) {}
}

template <typename Done>
void pruneRetained(Done done) {
    auto* node = retainedSpaces.exchange(nullptr, std::memory_order_acq_rel);
    while (node != nullptr) {
        auto* const next = node->next;
        if (done(*node)) delete node;
        else pushRetained(node);
        node = next;
    }
}

bool addressSpaceCacheEnabled() {
    static const bool disabled = std::getenv("APS5_NO_ADDRESS_SPACE_CACHE") != nullptr;
    return !disabled;
}

struct DmaBufImportFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ImportFailure {
    std::uint64_t base;
    std::uint64_t bytes;
    GuestAllocations::Mapped ranges;
};

struct ImportRefusal {
    std::uint64_t base;
    std::uint64_t bytes;
    GuestAllocations::Mapped ranges;
    std::uint64_t pinnedBytes;
    std::uint64_t budget;
};

struct GateRefusal {
    std::uint64_t base;
    std::uint64_t bytes;
    GuestAllocations::Mapped ranges;
    std::uint64_t commits;
    std::uint64_t watches;
};

struct EvictingRefusal {
    std::uint64_t base;
    std::uint64_t bytes;
    GuestAllocations::Mapped ranges;
    std::uint64_t epoch;
    std::uint64_t frames;
    std::uint64_t pinnedBytes;
    std::uint64_t budget;
    std::uint64_t room;
    std::uint64_t window;
    std::uint64_t floor;
    std::uint64_t ready;
    std::uint64_t readyHeld;
    bool joined;
    bool immediate;
};

#ifdef _WIN32
constexpr std::size_t settleBatchCount = 4;
constexpr std::uint32_t settleBatchCopies = 256;

struct SettleBatch {
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<std::uint64_t> bases;
    std::vector<VkBuffer> aliases;
    std::vector<std::shared_ptr<RetiredImport>> retired;
    bool busy = false;
};

enum class SettlePhase : std::uint8_t { Wanted, Submitted, Settled };

struct PendingSettle {
    SettlePhase phase = SettlePhase::Wanted;
    std::size_t batch = 0;
    VkDevice device = VK_NULL_HANDLE;
};
#endif

struct ImportSettle {
    VkBuffer settleTarget = VK_NULL_HANDLE;
    VkDeviceMemory settleMemory = VK_NULL_HANDLE;
    VkCommandBuffer settleCommands = VK_NULL_HANDLE;
    VkFence settleFence = VK_NULL_HANDLE;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkDestroyBuffer settleDestroyBuffer = nullptr;
    PFN_vkFreeMemory settleFreeMemory = nullptr;
#ifdef _WIN32
    PFN_vkWaitForFences waitForFences = nullptr;
    VkBuffer batchTarget = VK_NULL_HANDLE;
    VkDeviceMemory batchMemory = VK_NULL_HANDLE;
    std::array<SettleBatch, settleBatchCount> batches{};
#endif
};

const bool importsLockOrderChecked = MapImportGate::LockOrderChecked();

thread_local std::uint32_t importsHeld = 0;

class ImportsMutex {
public:
    void lock() noexcept {
        if (importsLockOrderChecked && MapImportGate::LeafLockHeld()) {
            std::fprintf(stderr, "[lock] ASSERT: the host imports mutex is taken while this thread holds the live or pending storage image mutex\n");
            std::abort();
        }
        mutex.lock();
        if (importsLockOrderChecked) ++importsHeld;
    }

    bool try_lock() noexcept {
        if (!mutex.try_lock()) return false;
        if (importsLockOrderChecked) ++importsHeld;
        return true;
    }

    void unlock() noexcept {
        if (importsLockOrderChecked) --importsHeld;
        mutex.unlock();
    }

private:
    AgcDriver::Mutex mutex;
};

// Imports persist across draws, keyed by allocation base, and are dropped when their allocation leaves
// the registered set; a dropped import is destroyed once the recorded work that may read it completed.
struct RefreshedRange {
    std::uint64_t address;
    std::uint64_t bytes;
    std::weak_ptr<const GuestAllocations::Range> range;
};

struct TrapRefusal {
    std::uint64_t frame = 0;
    std::uint64_t order = 0;
    std::uint64_t generation = 0;
};

enum class GrowthBlock : std::uint8_t { Untried, Held, Budget, Failed };

struct GrowthRun {
    std::uint64_t end = 0;
    GrowthBlock blocked = GrowthBlock::Untried;
    std::uint64_t budget = 0;
    std::uint64_t pinnedBytes = 0;
};

// Uses of one import that came from anything but an address space (a descriptor or V#/T# bind, an upload, indirect
// arguments, a label, a copy, a storage image), as useCounter stamps. `whole` is a use with no range, which counts
// for every chunk. Kept only with APS5_PROFILE_DRAW.
struct ImportUse {
    const HostImport* entry = nullptr;
    std::uint64_t bytes = 0;
    std::uint64_t direct = 0;
    std::uint64_t whole = 0;
    std::vector<std::uint64_t> chunks;
};

// What a refusal saw of the import budget, per 10 s window and since the budget first refused an import.
struct ImportHeadroom {
    std::uint64_t budget = 0;
    std::uint64_t samples = 0;
    std::uint64_t lowestPinned = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t highestPinned = 0;
    std::uint64_t widest = 0;
    std::uint64_t remembered = 0;
    std::uint64_t rememberedFit = 0;
    std::uint64_t retried = 0;
    std::uint64_t fresh = 0;
    std::uint64_t freshFit = 0;
    std::chrono::steady_clock::time_point filledAt{};
    bool filled = false;
    std::uint64_t widestSinceFilled = 0;
    std::uint64_t windowsOpenSinceFilled = 0;
    std::uint64_t windowsSinceFilled = 0;
};

struct HotReserveCounts {
    std::uint64_t needs = 0;
    std::uint64_t ready = 0;
    std::uint64_t promoted = 0;
    std::uint64_t promotedBytes = 0;
    std::uint64_t windowed = 0;
    std::uint64_t admitted = 0;
    std::uint64_t admittedBytes = 0;
    std::uint64_t refusedAgain = 0;
    std::uint64_t noRoom = 0;
    std::uint64_t pruned = 0;
};

#ifdef _WIN32
struct RetiredDirectImport {
    std::uint64_t base;
    std::uint64_t bytes;
    std::shared_ptr<const std::atomic<bool>> released;
    std::uint64_t hold = 0;
    bool settle = false;
    bool parked = false;
};
#endif

struct UseMark {
    std::chrono::steady_clock::time_point at;
    std::uint64_t counter;
};

struct HostImports {
    ImportsMutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkDestroyBuffer destroyBuffer = nullptr;
    PFN_vkFreeMemory freeMemory = nullptr;
    std::map<std::uint64_t, HostImport> imports;
    std::map<VkDevice, std::vector<std::shared_ptr<RetiredImport>>> parked;
#ifdef _WIN32
    std::vector<RetiredDirectImport> retiredDirect;
    struct WaitingJoin {
        std::uint64_t bytes = 0;
        std::uint64_t frame = 0;
        std::uint64_t attempts = 0;
        std::uint64_t retired = 0;
        std::uint64_t retiredBytes = 0;
        std::uint64_t drainedHold = 0;
        bool waitingNow = false;
    };
    std::map<std::uint64_t, WaitingJoin> waitingJoins;
#endif
    std::uint64_t liveBytes = 0;
    std::uint64_t labelBytes = 0;
    std::map<std::uint64_t, ImportFailure> failed;
    std::map<std::uint64_t, ImportFailure> failedJoins;
    std::map<std::uint64_t, std::uint64_t> sparseRunEnds;
    std::map<std::uint64_t, std::uint32_t> sparseRunJoins;
    std::set<std::pair<std::uint64_t, std::size_t>> importedAtMap;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ImportFailure> failedBlocks;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ImportRefusal> refusals;
    std::map<std::pair<std::uint64_t, std::uint64_t>, EvictingRefusal> evictingRefusals;
    std::map<std::pair<std::uint64_t, std::uint64_t>, GateRefusal> gateRefusals;
    std::map<std::pair<std::uint64_t, std::uint64_t>, TrapRefusal> trapRefusals;
    std::uint64_t trapRefusalOrder = 0;
    std::uint64_t mapGeneration = 0;
    std::atomic<std::size_t> trapRefusalCount{0};
    // Registry generation the imports were last reconciled with.
    std::uint64_t refreshedGeneration = 0;
    std::vector<RefreshedRange> refreshedRanges;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> loggedChanges;
    std::vector<const HostImport*> loggedImports;
    GuestAllocations::Mapped loggedMapped;
    std::uint64_t refreshedWindow = 0;
    std::set<std::uint64_t> pendingImports;
    std::map<std::uint64_t, GrowthRun> growth;
    std::uint64_t growthFloor = std::numeric_limits<std::uint64_t>::max();
    bool growthDue = false;
    std::uint64_t heapBuilds = 0;
    std::uint64_t heapTriedAt = 0;
    std::uint64_t heapOwedBase = 0;
    std::uint64_t heapOwedBytes = 0;
    std::uint64_t heapOwedAt = 0;
    bool heapOwedFired = false;
    std::uint64_t credited = 0;
    std::uint64_t creditedBytes = 0;
    bool heapRetrying = false;
    std::uint64_t budgetChecks = 0;
    // Bumped whenever an import is dropped, so HostImport pointers taken under the lock earlier can be
    // reused while it is unchanged.
    std::uint64_t epoch = 1;
    std::uint64_t inserted = 0;
    VkDevice watchDevice = VK_NULL_HANDLE;
    bool unwatchImports = false;
    bool unwatchDmaBufImports = false;
    // dma-buf imports are assumed CPU-coherent until the probe measures otherwise, so the
    // fallback keeps main's pre-probe behaviour and only an incoherent measurement skips it.
    bool dmaBufImportsCoherent = true;
    bool sparseDmaBufImportsCoherent = false;
    bool watchPrivateImports = false;
    std::map<VkDevice, ImportSettle> settles;
#ifdef _WIN32
    std::map<std::uint64_t, PendingSettle> pendingSettles;
    std::vector<std::uint64_t> settleWanted;
    std::vector<std::uint64_t> settleReady;
    std::chrono::steady_clock::time_point settlePolled{};
    std::uint64_t settlesSubmitted = 0;
    std::uint64_t settlesWaited = 0;
    std::uint64_t settlesRewatched = 0;
    std::uint64_t settlesKeptCompared = 0;
    std::uint64_t settlesParked = 0;
    std::uint64_t settleUnmapWaits = 0;
#endif
    std::uint64_t useCounter = 0;
    std::uint64_t buildFloor = 0;
    std::uint64_t frameFloor = 0;
    std::uint64_t previousFrameFloor = 0;
    std::uint64_t framesEnded = 0;
    bool mirrorsYield = false;
    bool lastResort = false;
    std::array<HostImportRequesterCounts, ImportRequesterCount> counts{};
    VkPhysicalDevice reportedDevice = VK_NULL_HANDLE;
    std::chrono::steady_clock::time_point reportedAt{};
    std::uint64_t reportedBudget = 0;
    std::uint32_t reportedHeap = 0;
    std::uint64_t reportedHeapBudget = 0;
    std::uint64_t reportedHeapUsage = 0;
    std::uint64_t ceiling = 0;
    std::uint32_t allocationFailures = 0;
    bool allocationFailed = false;
    bool roomFailed = false;
    std::uint64_t roomFailures = 0;
    std::uint64_t roomCeiling = 0;
    std::uint64_t reportedImported = 0;
    std::uint64_t reportedRoomBudget = 0;
    std::uint8_t reportNoted = 0;
    std::uint64_t freeLine = std::numeric_limits<std::uint64_t>::max();
    std::chrono::steady_clock::time_point freeReadAt{};
    std::chrono::steady_clock::time_point freeMovedAt{};
    std::uint64_t freeBytes = 0;
    bool freeBinds = false;
    bool freeNoted = false;
    std::map<std::uint64_t, std::uint64_t> spaceUses;
    bool dmaBufSelected = false;
    std::uint64_t budgetRefusals = 0;
    std::array<const HostImport*, 16> recentImports{};
    std::uint64_t recentEpoch = std::numeric_limits<std::uint64_t>::max();
    std::size_t recentSize = 0;
    std::size_t recentNext = 0;
    std::deque<UseMark> useMarks;
    std::chrono::steady_clock::time_point idleSweptAt{};
    std::uint64_t idleReleased = 0;
    std::uint64_t idleReleasedBytes = 0;
    // APS5_PROFILE_DRAW only: direct uses per import, keyed by base (see noteImportUse), and the budget samples
    // behind the [import-heat] budget line.
    std::unordered_map<std::uint64_t, ImportUse> uses;
    ImportHeadroom headroom;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ImportHeat::HotNeeds> hotNeeds;
    std::set<std::pair<std::uint64_t, std::uint64_t>> hotReady;
    bool hotAdmit = false;
    std::uint64_t fullBudget = 0;
    HotReserveCounts hot;
};

HostImports& Imports() {
    static auto& imports = *new HostImports;
    return imports;
}

bool importHeatProfiled() {
    static const bool profiled = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return profiled;
}

// Import uses on this thread inside an address space build or retake (AcquireRegistered, RetakeSpace) keep an
// import alive only through the space; every other use is a direct one.
thread_local std::uint32_t spaceUseDepth = 0;

struct SpaceUseScope {
    SpaceUseScope() { ++spaceUseDepth; }
    ~SpaceUseScope() { --spaceUseDepth; }
    SpaceUseScope(const SpaceUseScope&) = delete;
    SpaceUseScope& operator=(const SpaceUseScope&) = delete;
};

// With APS5_PROFILE_DRAW, records a direct use of `entry` (just stamped with lastUse) over [begin, end); an empty
// range counts as a use of the whole import. Uses inside a space build or retake are not recorded here.
void noteImportUse(HostImports& state, const HostImport& entry, std::uint64_t begin, std::uint64_t end) {
    if (!importHeatProfiled() || spaceUseDepth != 0) return;
    auto& use = state.uses[entry.base];
    if (use.entry != &entry || use.bytes != entry.bytes) use = ImportUse{&entry, entry.bytes, 0, 0, {}};
    use.direct = entry.lastUse;
    if (end <= begin) use.whole = entry.lastUse;
    else ImportHeat::StampChunks(use.chunks, entry.base, entry.bytes, begin, end, entry.lastUse);
}

bool recentImportsEnabled() {
    static const bool enabled = std::getenv("APS5_NO_RECENT_IMPORTS") == nullptr;
    return enabled;
}

const HostImport* recentImport(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    if (state.recentEpoch != state.epoch || state.recentSize != state.imports.size()) return nullptr;
    for (const auto* entry : state.recentImports) {
        if (entry != nullptr && begin >= entry->base && end <= entry->base + entry->bytes) {
            entry->lastUse = ++state.useCounter;
            noteImportUse(state, *entry, begin, end);
            return entry;
        }
    }
    return nullptr;
}

void rememberImport(HostImports& state, const HostImport* entry) {
    if (state.recentEpoch != state.epoch || state.recentSize != state.imports.size()) {
        state.recentImports = {};
        state.recentEpoch = state.epoch;
        state.recentSize = state.imports.size();
        state.recentNext = 0;
    }
    state.recentImports[state.recentNext++ % state.recentImports.size()] = entry;
}

void importSetChanged() {
    importSetGeneration.fetch_add(1, std::memory_order_release);
}

void bumpEpoch(HostImports& state) {
    ++state.epoch;
    importSetChanged();
}

#ifdef _WIN32
void waitSettleBatch(const ImportSettle& settle, VkDevice device, const SettleBatch& batch) {
    if (batch.busy && settle.waitForFences != nullptr) Check(settle.waitForFences(device, 1, &batch.fence, VK_TRUE, 60'000'000'000ull), "vkWaitForFences (settle batch)");
}

bool settleBatchRunning(const ImportSettle& settle, VkDevice device, const SettleBatch& batch) {
    return batch.busy && settle.waitForFences != nullptr && settle.waitForFences(device, 1, &batch.fence, VK_TRUE, 0) == VK_TIMEOUT;
}

SettleBatch* forgetSettle(HostImports& state, std::uint64_t base) {
    const auto found = state.pendingSettles.find(base);
    if (found == state.pendingSettles.end()) return nullptr;
    SettleBatch* running = nullptr;
    if (const auto settle = state.settles.find(found->second.device); found->second.phase == SettlePhase::Submitted && settle != state.settles.end()) {
        auto& batch = settle->second.batches[found->second.batch];
        if (batch.busy) running = &batch;
    }
    state.pendingSettles.erase(found);
    return running;
}

void drainSettles(HostImports& state) {
    for (auto& [device, settle] : state.settles) {
        for (auto& batch : settle.batches) {
            waitSettleBatch(settle, device, batch);
            for (const auto alias : batch.aliases) settle.settleDestroyBuffer(device, alias, nullptr);
            batch.aliases.clear();
            batch.retired.clear();
            batch.bases.clear();
            batch.busy = false;
        }
    }
    state.pendingSettles.clear();
    state.settleWanted.clear();
    state.settleReady.clear();
}

void releaseSettleBatches(VkDevice device, ImportSettle& settle) {
    for (auto& batch : settle.batches) {
        waitSettleBatch(settle, device, batch);
        for (const auto alias : batch.aliases) settle.settleDestroyBuffer(device, alias, nullptr);
        if (batch.fence != VK_NULL_HANDLE) settle.destroyFence(device, batch.fence, nullptr);
        batch = SettleBatch{};
    }
    if (settle.batchTarget != VK_NULL_HANDLE) settle.settleDestroyBuffer(device, settle.batchTarget, nullptr);
    if (settle.batchMemory != VK_NULL_HANDLE) MemoryAccounting::Free(settle.settleFreeMemory, device, settle.batchMemory);
    settle.batchTarget = VK_NULL_HANDLE;
    settle.batchMemory = VK_NULL_HANDLE;
}
#endif

void countImportFreed(const HostImport& entry) noexcept {
    if (entry.memory != VK_NULL_HANDLE) AgcDriver::PerformanceTrace::Freed(AgcDriver::AllocationPool::HostImport, entry.bytes);
}

void destroyImport(const Context& context, const HostImport& entry) {
    context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, entry.buffer, nullptr);
    countImportFreed(entry);
    MemoryAccounting::Free(context, entry.memory);
#ifdef _WIN32
    GuestArena::GuestArenaUnmapAlias_nid_postfix(entry.alias);
#endif
}

#ifndef _WIN32
void discardFailedImport(const Context& context, HostImport& entry) {
    if (entry.buffer != VK_NULL_HANDLE || entry.memory != VK_NULL_HANDLE) destroyImport(context, entry);
    entry.buffer = VK_NULL_HANDLE;
    entry.memory = VK_NULL_HANDLE;
    entry.address = 0;
    entry.lead = 0;
    entry.chunk.reset();
    entry.dmaBuf = false;
}
#endif

using ImportNode = std::map<std::uint64_t, HostImport>::node_type;

// Frees a dropped import's Vulkan objects when it is released. Never copied: a copy would destroy the
// same handles twice (and a temporary would destroy them at once).
struct RetiredImport {
    RetiredImport(VkDevice device, PFN_vkDestroyBuffer destroyBuffer, PFN_vkFreeMemory freeMemory, ImportNode node)
        : device(device), destroyBuffer(destroyBuffer), freeMemory(freeMemory), node(std::move(node)) {}
    RetiredImport(const RetiredImport&) = delete;
    RetiredImport& operator=(const RetiredImport&) = delete;
    ~RetiredImport() {
        const auto& entry = node.mapped();
        destroyBuffer(device, entry.buffer, nullptr);
        countImportFreed(entry);
        MemoryAccounting::Free(freeMemory, device, entry.memory);
#ifdef _WIN32
        GuestArena::GuestArenaUnmapAlias_nid_postfix(entry.alias);
        if (released != nullptr) released->store(true, std::memory_order_release);
#endif
        if (!pinned) return;
        retiredPinnedBytes.fetch_sub(entry.pinnedBytes, std::memory_order_acq_rel);
        if (entry.label) retiredLabelBytes.fetch_sub(entry.pinnedBytes, std::memory_order_acq_rel);
        retiredPinnedReleased.store(true, std::memory_order_release);
    }
    void Pin() {
        if (pinned) return;
        pinned = true;
        retiredPinnedBytes.fetch_add(node.mapped().pinnedBytes, std::memory_order_acq_rel);
        if (node.mapped().label) retiredLabelBytes.fetch_add(node.mapped().pinnedBytes, std::memory_order_acq_rel);
    }
    VkDevice device;
    PFN_vkDestroyBuffer destroyBuffer;
    PFN_vkFreeMemory freeMemory;
    ImportNode node;
    bool pinned = false;
#ifdef _WIN32
    std::shared_ptr<std::atomic<bool>> released;
#endif
};

#ifdef _WIN32
void forgetReleasedDirectImports(HostImports& state) {
    std::erase_if(state.retiredDirect, [](const auto& entry) { return entry.released->load(std::memory_order_acquire); });
}

void rememberRetiredDirectImport(HostImports& state, RetiredImport& holder, bool settle, bool parked = false) {
    const auto& entry = holder.node.mapped();
    if (entry.alias != nullptr) return;
    forgetReleasedDirectImports(state);
    holder.released = std::make_shared<std::atomic<bool>>(false);
    state.retiredDirect.push_back({entry.memoryBase, entry.pinnedBytes, holder.released, GuestMemory::GpuHoldSerial(), settle, parked});
}

bool aliasOverlapsDirectImport(HostImports& state, std::uint64_t base, std::uint64_t bytes) {
    const auto end = base + bytes;
    const auto overlapsResident = [&](std::uint64_t importBase, std::uint64_t importBytes) {
        const auto first = std::max(base, importBase);
        const auto last = std::min(end, importBase + importBytes);
        std::uintptr_t residentBase = 0;
        std::uintptr_t residentEnd = 0;
        return first < last && GuestArena::GuestArenaResidentSpan_nid_postfix(first, last - first, &residentBase, &residentEnd);
    };
    auto it = state.imports.lower_bound(base);
    if (it != state.imports.begin()) --it;
    for (; it != state.imports.end() && it->first < end; ++it) {
        const auto& entry = it->second;
        if (entry.alias == nullptr && overlapsResident(entry.memoryBase, entry.pinnedBytes)) return true;
    }
    forgetReleasedDirectImports(state);
    return std::any_of(state.retiredDirect.begin(), state.retiredDirect.end(), [&](const auto& entry) { return overlapsResident(entry.base, entry.bytes); });
}
#endif

std::uint64_t importedTotal(const HostImports& state) {
    return state.liveBytes + retiredPinnedBytes.load(std::memory_order_acquire);
}

std::uint64_t budgetedLive(const HostImports& state) {
    return state.liveBytes - state.labelBytes;
}

std::uint64_t pinnedTotal(const HostImports& state) {
    return budgetedLive(state) + retiredPinnedBytes.load(std::memory_order_acquire) - retiredLabelBytes.load(std::memory_order_acquire);
}

// With APS5_PROFILE_DRAW, records the budget's headroom when an import of `bytes` is refused: `remembered` when an
// earlier refusal was reused, otherwise a fresh one (the first fresh refusal marks the budget as filled).
void noteHeadroom(HostImports& state, std::uint64_t budget, std::uint64_t bytes, bool remembered) {
    if (!importHeatProfiled() || budget == 0) return;
    auto& room = state.headroom;
    const auto pinned = pinnedTotal(state);
    const auto open = budget > pinned ? budget - pinned : 0;
    room.budget = budget;
    ++room.samples;
    room.lowestPinned = std::min(room.lowestPinned, pinned);
    room.highestPinned = std::max(room.highestPinned, pinned);
    room.widest = std::max(room.widest, open);
    if (remembered) {
        ++room.remembered;
        if (bytes <= open) ++room.rememberedFit;
    } else {
        ++room.fresh;
        if (bytes <= open) ++room.freshFit;
        if (!room.filled) {
            room.filled = true;
            room.filledAt = std::chrono::steady_clock::now();
        }
    }
    if (room.filled) room.widestSinceFilled = std::max(room.widestSinceFilled, open);
}

constexpr std::size_t TrapRefusalLimit = 16;
constexpr std::uint64_t TrapRefusalFrames = 8;

template<typename Forgotten>
void forgetTrapRefusals(HostImports& state, Forgotten forgotten) {
    if (state.trapRefusals.empty()) return;
    std::erase_if(state.trapRefusals, forgotten);
    state.trapRefusalCount.store(state.trapRefusals.size(), std::memory_order_release);
}

void forgetTrapRefusals(HostImports& state) {
    forgetTrapRefusals(state, [](const auto&) { return true; });
}

#ifdef _WIN32
constexpr std::uint64_t WaitingJoinFrames = 8;
#endif

void forgetWaitingJoins(HostImports& state) {
#ifdef _WIN32
    state.waitingJoins.clear();
#else
    static_cast<void>(state);
#endif
}

void forgetTrapRefusalsBefore(HostImports& state, std::uint64_t generation) {
    forgetTrapRefusals(state, [&](const auto& refusal) { return refusal.second.generation < generation; });
}

void rememberTrapRefusal(HostImports& state, std::uint64_t base, std::uint64_t bytes, std::uint64_t generation) {
    state.trapRefusals.insert_or_assign(std::pair{base, bytes}, TrapRefusal{state.framesEnded, ++state.trapRefusalOrder, generation});
    if (state.trapRefusals.size() > TrapRefusalLimit) state.trapRefusals.erase(std::min_element(state.trapRefusals.begin(), state.trapRefusals.end(), [](const auto& left, const auto& right) { return left.second.order < right.second.order; }));
    state.trapRefusalCount.store(state.trapRefusals.size(), std::memory_order_release);
    static std::atomic<std::uint64_t> refusals{0};
    const auto count = refusals.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 8 || (count & (count - 1)) == 0) std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx refused over read traps on its pages; remembered, so the next label stores the images there instead of trapping them (%zu runs remembered, #%llu)\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), state.trapRefusals.size(), static_cast<unsigned long long>(count));
}

class UntrappedImport {
public:
    UntrappedImport(std::uint64_t base, std::uint64_t bytes) : pointer(reinterpret_cast<const void*>(base)), size(static_cast<std::size_t>(bytes)), held(GuestWriteWatch::GuestWriteWatchBeginUntrappedAccess_nid_postfix(pointer, size)) {}
    ~UntrappedImport() {
        if (held) GuestWriteWatch::GuestWriteWatchEndUntrappedAccess_nid_postfix(pointer, size);
    }
    UntrappedImport(const UntrappedImport&) = delete;
    UntrappedImport& operator=(const UntrappedImport&) = delete;
    bool Held() const { return held; }

private:
    const void* pointer;
    std::size_t size;
    bool held;
};

using GuestSpan = std::pair<std::uintptr_t, std::size_t>;

bool holdsRangeOver(const HostImport& entry, std::span<const GuestSpan> spans) {
    const auto touched = [&](std::uint64_t begin, std::uint64_t end) {
        const auto next = std::upper_bound(spans.begin(), spans.end(), begin, [](std::uint64_t value, const GuestSpan& span) { return value < span.first + span.second; });
        return next != spans.end() && next->first < end;
    };
    const auto over = [&](const std::shared_ptr<const GuestAllocations::Range>& range) { return range != nullptr && touched(range->address, range->address + range->bytes); };
    return touched(entry.base, entry.base + entry.bytes) || over(entry.range) || std::any_of(entry.ranges.begin(), entry.ranges.end(), over);
}

const GuestAllocations::Range* containingRange(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end);
bool runCovers(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end);
bool joinedCovers(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end);

bool retireFreesAtOnce(bool hold) {
    const auto* recorder = Recorder::Active();
    return recorder == nullptr || (!hold && recorder->Idle());
}

std::atomic<std::uint64_t> retiredImports{0};

// Import retirements by what retired them, for the [address] line (APS5_PROFILE_DRAW). Each one moves
// RetiredImportSerial, which voids every cached resource template's epoch proof.
enum class RetireCause : std::size_t { Budget, Replaced, Join, Registry, GuestChange, Label, Count };
constexpr std::array<const char*, static_cast<std::size_t>(RetireCause::Count)> RetireCauseNames{"budget", "replaced by a new import", "direct under a join", "registry change", "guest free or remap", "label room"};
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(RetireCause::Count)> retiredByCause{};
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(RetireCause::Count)> retiredBytesByCause{};

void countRetire(RetireCause cause, const HostImport& entry) {
    retiredByCause[static_cast<std::size_t>(cause)].fetch_add(1, std::memory_order_relaxed);
    retiredBytesByCause[static_cast<std::size_t>(cause)].fetch_add(entry.bytes, std::memory_order_relaxed);
}

void retireImport(VkDevice device, HostImports& state, std::map<std::uint64_t, HostImport>::iterator it, const GuestAllocations::Lease& lease, bool hold = true) {
#ifdef _WIN32
    auto* reading = forgetSettle(state, it->first);
#endif
    state.pendingImports.erase(it->first);
    // Results shadowed for the import reach its (old) buffer first where the memory is still a
    // readable registered range (the import retires because its registration vanished or changed
    // size); the holder below outlives the batch that copies them.
    RetireShadow(device, it->second, [&lease, joined = it->second.joined](std::uint64_t begin, std::uint64_t end) { return runCovers(lease, begin, end) || (joined && joinedCovers(lease, begin, end)); });
    bumpEpoch(state);
    retiredImports.fetch_add(1, std::memory_order_release);
    state.liveBytes -= it->second.pinnedBytes;
    if (it->second.label) state.labelBytes -= std::min(state.labelBytes, it->second.pinnedBytes);
    auto holder = std::make_shared<RetiredImport>(state.device, state.destroyBuffer, state.freeMemory, state.imports.extract(it));
#ifdef _WIN32
    rememberRetiredDirectImport(state, *holder, reading != nullptr);
    if (reading != nullptr) {
        holder->Pin();
        reading->retired.push_back(holder);
        ++state.settlesParked;
    }
#endif
    if (retireFreesAtOnce(hold)) return;
    auto* recorder = Recorder::Active();
    if (hold) {
        holder->Pin();
        recorder->KeepThroughHold(std::move(holder));
    } else {
        holder->Pin();
        recorder->Keep(std::move(holder));
    }
}

bool releaseParkedImports(HostImports& state, std::span<const GuestSpan> spans) {
    std::vector<std::shared_ptr<RetiredImport>> released;
    {
        std::lock_guard lock(state.mutex);
        for (auto device = state.parked.begin(); device != state.parked.end();) {
            auto& list = device->second;
            for (auto it = list.begin(); it != list.end();) {
                if (holdsRangeOver((*it)->node.mapped(), spans)) {
                    released.push_back(std::move(*it));
                    it = list.erase(it);
                } else {
                    ++it;
                }
            }
            device = list.empty() ? state.parked.erase(device) : std::next(device);
        }
    }
    return !released.empty();
}

#ifdef _WIN32
bool releaseSettleRetired(HostImports& state, std::span<const GuestSpan> spans) {
    std::vector<std::shared_ptr<RetiredImport>> released;
    {
        std::lock_guard lock(state.mutex);
        for (auto& [device, settle] : state.settles) {
            for (auto& batch : settle.batches) {
                const bool overlaps = std::any_of(batch.retired.begin(), batch.retired.end(), [&](const std::shared_ptr<RetiredImport>& holder) { return holdsRangeOver(holder->node.mapped(), spans); });
                if (!overlaps) continue;
                if (settleBatchRunning(settle, device, batch)) {
                    ++state.settleUnmapWaits;
                    waitSettleBatch(settle, device, batch);
                }
                for (const auto alias : batch.aliases) settle.settleDestroyBuffer(device, alias, nullptr);
                batch.aliases.clear();
                for (auto& holder : batch.retired) released.push_back(std::move(holder));
                batch.retired.clear();
            }
        }
    }
    return !released.empty();
}
#endif

#ifndef _WIN32
struct ImportFamilies {
    std::array<std::uint32_t, 3> indices{};
    std::uint32_t count = 0;
};

// A dma-buf import's buffer is used on the main queue, on the settle queue (settleImport) and, when
// sparse, on the sparse queue.
void shareDmaBufImport(const Context& context, VkBufferCreateInfo& info, ImportFamilies& families, bool sparse) {
    const auto add = [&](std::uint32_t family) {
        if (std::find(families.indices.begin(), families.indices.begin() + families.count, family) == families.indices.begin() + families.count) families.indices[families.count++] = family;
    };
    add(context.queueFamily);
    if (context.settleQueue != VK_NULL_HANDLE) add(context.settleFamily);
    if (sparse && context.sparseQueue != VK_NULL_HANDLE) add(context.sparseFamily);
    const bool concurrent = families.count > 1;
    info.sharingMode = concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    info.queueFamilyIndexCount = concurrent ? families.count : 0u;
    info.pQueueFamilyIndices = concurrent ? families.indices.data() : nullptr;
}
#endif

std::optional<std::uint32_t> coherentImportType(const Context& context, std::uint32_t types) {
    constexpr VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::optional<std::uint32_t> plain;
    for (std::uint32_t i = 0; i < context.memory.memoryTypeCount; ++i) {
        if ((types & (1u << i)) == 0) continue;
        const auto flags = context.memory.memoryTypes[i].propertyFlags;
        if ((flags & coherent) != coherent) continue;
        if ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0) return i;
        if (!plain.has_value()) plain = i;
    }
    return plain;
}

const char* bindImport(const Context& context, HostImport& entry, VkExternalMemoryHandleTypeFlagBits handleType, const void* import, std::uint32_t importTypes, bool& allocated, VkResult& failure, bool hostCoherent = false) {
    const auto failed = [&](const char* step, VkResult result) -> const char* {
        if (entry.buffer) context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, entry.buffer, nullptr);
        if (allocated && entry.memory) {
            countImportFreed(entry);
            MemoryAccounting::Free(context, entry.memory);
        }
        entry.buffer = VK_NULL_HANDLE;
        entry.memory = VK_NULL_HANDLE;
        failure = result;
        return step;
    };
    allocated = false;
    const VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, static_cast<VkExternalMemoryHandleTypeFlags>(handleType)};
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    info.size = entry.bytes;
    // INDIRECT_BUFFER: DISPATCH_INDIRECT group counts are read in place (VulkanDevice::DispatchIndirect).
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
#ifndef _WIN32
    ImportFamilies families;
    if (handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) shareDmaBufImport(context, info, families, false);
#endif
    VkBuffer buffer = VK_NULL_HANDLE;
    if (const auto result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &buffer); result != VK_SUCCESS) return failed("vkCreateBuffer", result);
    entry.buffer = buffer;
    VkMemoryRequirements requirements{};
    context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, entry.buffer, &requirements);
    const auto types = requirements.memoryTypeBits & importTypes;
    if (types == 0) return failed("memory type selection", VK_ERROR_FORMAT_NOT_SUPPORTED);
    std::uint32_t type = static_cast<std::uint32_t>(std::countr_zero(types));
    if (hostCoherent && context.memory.memoryTypeCount != 0) {
        const auto coherent = coherentImportType(context, types);
        if (!coherent.has_value()) return failed("memory type selection without host coherency", VK_ERROR_FORMAT_NOT_SUPPORTED);
        type = *coherent;
    }
    const VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, import, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    allocation.allocationSize = entry.bytes;
    allocation.memoryTypeIndex = type;
    if (const auto result = MemoryAccounting::Allocate(context, allocation, "guest memory import", &entry.memory); result != VK_SUCCESS) return failed("vkAllocateMemory", result);
    allocated = true;
    AgcDriver::PerformanceTrace::Allocated(AgcDriver::AllocationPool::HostImport, allocation.allocationSize);
    entry.memoryType = allocation.memoryTypeIndex;
    if (const auto result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, entry.buffer, entry.memory, 0); result != VK_SUCCESS) return failed("vkBindBufferMemory", result);
    const VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, entry.buffer};
    entry.address = context.Function<PFN_vkGetBufferDeviceAddressKHR>("vkGetBufferDeviceAddressKHR")(context.device, &addressInfo);
    if (entry.address == 0) return failed("vkGetBufferDeviceAddressKHR", VK_ERROR_UNKNOWN);
    return nullptr;
}

#ifdef _WIN32
constexpr const char* hostStoresOpen = "open host stores";
#endif

const char* createHostPointerImport(const Context& context, HostImport& entry, VkResult& failure) {
    if (!context.hostPointerImport) {
        failure = VK_ERROR_EXTENSION_NOT_PRESENT;
        return "VK_EXT_external_memory_host";
    }
#ifdef _WIN32
    const GuestArena::PointerImportWindow window(reinterpret_cast<const void*>(entry.base), static_cast<std::size_t>(entry.bytes));
    if (!window.Open()) {
        failure = VK_NOT_READY;
        return hostStoresOpen;
    }
#endif
    void* const host = entry.alias != nullptr ? entry.alias : reinterpret_cast<void*>(entry.base);
    VkMemoryHostPointerPropertiesEXT pointer{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (const auto result = context.Function<PFN_vkGetMemoryHostPointerPropertiesEXT>("vkGetMemoryHostPointerPropertiesEXT")(context.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host, &pointer); result != VK_SUCCESS) {
        failure = result;
        return "vkGetMemoryHostPointerPropertiesEXT";
    }
    const VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host};
    bool allocated = false;
    return bindImport(context, entry, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, &import, pointer.memoryTypeBits, allocated, failure, true);
}

#ifndef _WIN32
int udmabufDevice() {
#ifdef __APPLE__
    return -1;
#endif
    static const int device = [] {
        const int result = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
        if (result < 0) {
            const int error = errno;
            std::fprintf(stderr, "[gpu] open /dev/udmabuf: %s; shared direct memory is copied instead of imported, and GPU stores through FLAT/GLOBAL addresses do not reach it%s\n",
                std::strerror(error), error == EACCES ? " (give the user read-write access to /dev/udmabuf, for example through the kvm group)" : "");
        }
        return result;
    }();
    return device;
}

struct OwnedDescriptor {
    explicit OwnedDescriptor(int descriptor) : file(descriptor) {}
    OwnedDescriptor(const OwnedDescriptor&) = delete;
    OwnedDescriptor& operator=(const OwnedDescriptor&) = delete;
    ~OwnedDescriptor() {
        if (file >= 0) close(file);
    }
    int Release() { return std::exchange(file, -1); }
    int file;
};

constexpr std::size_t DmaBufRunLimit = 1024;

const char* createDmaBufImport(const Context& context, HostImport& entry, int file, std::span<const GuestArena::SharedBackingRun> runs, VkResult& failure) {
    OwnedDescriptor owned(file);
    const int device = udmabufDevice();
    int buffer = -1;
    if (device >= 0 && runs.size() == 1) {
        udmabuf_create request{};
        request.memfd = static_cast<std::uint32_t>(file);
        request.flags = UDMABUF_FLAGS_CLOEXEC;
        request.offset = runs[0].offset;
        request.size = runs[0].bytes;
        buffer = ioctl(device, UDMABUF_CREATE, &request);
    } else if (device >= 0) {
        std::vector<std::byte> storage(sizeof(udmabuf_create_list) + runs.size() * sizeof(udmabuf_create_item));
        auto* request = reinterpret_cast<udmabuf_create_list*>(storage.data());
        request->flags = UDMABUF_FLAGS_CLOEXEC;
        request->count = static_cast<std::uint32_t>(runs.size());
        for (std::size_t index = 0; index < runs.size(); ++index) request->list[index] = udmabuf_create_item{static_cast<std::uint32_t>(file), 0, runs[index].offset, runs[index].bytes};
        buffer = ioctl(device, UDMABUF_CREATE_LIST, request);
    }
    close(owned.Release());
    if (buffer < 0) {
        failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
        return device < 0 ? "open /dev/udmabuf" : runs.size() == 1 ? "UDMABUF_CREATE" : "UDMABUF_CREATE_LIST";
    }
    VkMemoryFdPropertiesKHR properties{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    if (const auto result = context.Function<PFN_vkGetMemoryFdPropertiesKHR>("vkGetMemoryFdPropertiesKHR")(context.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, buffer, &properties); result != VK_SUCCESS) {
        close(buffer);
        failure = result;
        return "vkGetMemoryFdPropertiesKHR";
    }
    const VkImportMemoryFdInfoKHR import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, buffer};
    bool allocated = false;
    const char* step = bindImport(context, entry, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &import, properties.memoryTypeBits, allocated, failure);
    if (!allocated) close(buffer);
    entry.dmaBuf = step == nullptr;
    return step;
}
#endif

#ifndef _WIN32
constexpr std::uint64_t ImportChunkBytes = std::uint64_t{64} << 20u;
constexpr VkBufferUsageFlags ChunkImportUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
constexpr std::uint64_t SparseBlockBytes = 65536;

struct ImportChunk {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkFreeMemory freeMemory = nullptr;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::uint32_t memoryType = 0;
    ImportChunk() = default;
    ImportChunk(const ImportChunk&) = delete;
    ImportChunk& operator=(const ImportChunk&) = delete;
    ~ImportChunk() {
        if (memory != VK_NULL_HANDLE) MemoryAccounting::Free(freeMemory, device, memory);
    }
};

struct ImportChunks {
    AgcDriver::Mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    std::map<std::tuple<dev_t, ino_t, std::uint64_t>, std::weak_ptr<ImportChunk>> chunks;
};

ImportChunks& Chunks() {
    static ImportChunks chunks;
    return chunks;
}

std::shared_ptr<ImportChunk> importChunk(const Context& context, int file, std::uint64_t start, std::uint32_t bufferTypes, const char*& step, VkResult& failure) {
    struct stat info {};
    if (fstat(file, &info) != 0) {
        failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
        step = "fstat of the shared backing";
        return nullptr;
    }
    auto& chunks = Chunks();
    std::lock_guard lock(chunks.mutex);
    if (chunks.device != context.device) {
        chunks.chunks.clear();
        chunks.device = context.device;
    }
    const auto key = std::make_tuple(info.st_dev, info.st_ino, start);
    if (const auto found = chunks.chunks.find(key); found != chunks.chunks.end()) {
        if (auto chunk = found->second.lock()) return chunk;
        chunks.chunks.erase(found);
    }
    if (static_cast<std::uint64_t>(info.st_size) < start + ImportChunkBytes) {
        failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
        step = "a chunk past the end of the shared backing";
        return nullptr;
    }
    udmabuf_create request{};
    request.memfd = static_cast<std::uint32_t>(file);
    request.flags = UDMABUF_FLAGS_CLOEXEC;
    request.offset = start;
    request.size = ImportChunkBytes;
    const int device = udmabufDevice();
    const int buffer = device < 0 ? -1 : ioctl(device, UDMABUF_CREATE, &request);
    if (buffer < 0) {
        failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
        step = device < 0 ? "open /dev/udmabuf" : "UDMABUF_CREATE";
        return nullptr;
    }
    VkMemoryFdPropertiesKHR properties{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    if (const auto result = context.Function<PFN_vkGetMemoryFdPropertiesKHR>("vkGetMemoryFdPropertiesKHR")(context.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, buffer, &properties); result != VK_SUCCESS) {
        close(buffer);
        failure = result;
        step = "vkGetMemoryFdPropertiesKHR";
        return nullptr;
    }
    const auto types = properties.memoryTypeBits & bufferTypes;
    if (types == 0) {
        close(buffer);
        failure = VK_ERROR_FORMAT_NOT_SUPPORTED;
        step = "memory type selection";
        return nullptr;
    }
    const VkImportMemoryFdInfoKHR import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, buffer};
    const VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    allocation.allocationSize = ImportChunkBytes;
    allocation.memoryTypeIndex = static_cast<std::uint32_t>(std::countr_zero(types));
    auto chunk = std::make_shared<ImportChunk>();
    if (const auto result = MemoryAccounting::Allocate(context, allocation, "dma-buf import", &chunk->memory); result != VK_SUCCESS) {
        close(buffer);
        failure = result;
        step = "vkAllocateMemory";
        return nullptr;
    }
    chunk->device = context.device;
    chunk->freeMemory = context.Function<PFN_vkFreeMemory>("vkFreeMemory");
    chunk->memoryType = allocation.memoryTypeIndex;
    for (auto it = chunks.chunks.begin(); it != chunks.chunks.end();) it = it->second.expired() ? chunks.chunks.erase(it) : std::next(it);
    chunks.chunks[key] = chunk;
    return chunk;
}

const char* createChunkedDmaBufImport(const Context& context, HostImport& entry, int file, std::uint64_t offset, bool& fits, VkResult& failure) {
    auto start = offset / ImportChunkBytes * ImportChunkBytes;
    if (offset - start + entry.bytes > ImportChunkBytes && offset >= ImportChunkBytes / 2) start = (offset - ImportChunkBytes / 2) / ImportChunkBytes * ImportChunkBytes + ImportChunkBytes / 2;
    const auto within = offset - start;
    fits = entry.bytes != 0 && within + entry.bytes <= ImportChunkBytes;
    if (!fits) return nullptr;
    const VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    info.size = entry.bytes;
    info.usage = ChunkImportUsage;
    ImportFamilies families;
    shareDmaBufImport(context, info, families, false);
    VkBuffer buffer = VK_NULL_HANDLE;
    if (const auto result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &buffer); result != VK_SUCCESS) {
        failure = result;
        return "vkCreateBuffer";
    }
    const auto destroy = [&] { context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, buffer, nullptr); };
    VkMemoryRequirements requirements{};
    context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, buffer, &requirements);
    if (requirements.alignment == 0 || within % requirements.alignment != 0 || within + requirements.size > ImportChunkBytes) {
        destroy();
        fits = false;
        return nullptr;
    }
    const char* step = nullptr;
    auto chunk = importChunk(context, file, start, requirements.memoryTypeBits, step, failure);
    if (chunk == nullptr) {
        destroy();
        return step;
    }
    if (((requirements.memoryTypeBits >> chunk->memoryType) & 1u) == 0) {
        destroy();
        fits = false;
        return nullptr;
    }
    if (const auto result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, buffer, chunk->memory, within); result != VK_SUCCESS) {
        destroy();
        failure = result;
        return "vkBindBufferMemory";
    }
    const VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buffer};
    entry.buffer = buffer;
    entry.memory = VK_NULL_HANDLE;
    entry.address = context.Function<PFN_vkGetBufferDeviceAddressKHR>("vkGetBufferDeviceAddressKHR")(context.device, &addressInfo);
    entry.chunk = std::move(chunk);
    entry.dmaBuf = true;
    return nullptr;
}

constexpr VkBufferUsageFlags SparseImportUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;

[[noreturn]] void throwSparseImport(const HostImport& entry, const char* step, VkResult result) {
    char text[256];
    std::snprintf(text, sizeof(text), "AGC graphics: sparse dma-buf import of 0x%llx+0x%llx failed at %s (%d)", static_cast<unsigned long long>(entry.base), static_cast<unsigned long long>(entry.bytes), step, static_cast<int>(result));
    throw std::runtime_error(text);
}

VkMemoryRequirements dmaBufBufferRequirements(const Context& context, const HostImport& entry, VkBufferCreateFlags flags, VkBufferUsageFlags usage, VkDeviceSize size, VkBuffer* kept) {
    const VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    info.flags = flags;
    info.size = size;
    info.usage = usage;
    ImportFamilies families;
    shareDmaBufImport(context, info, families, (flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) != 0);
    VkBuffer buffer = VK_NULL_HANDLE;
    if (const auto result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &buffer); result != VK_SUCCESS) throwSparseImport(entry, "vkCreateBuffer", result);
    VkMemoryRequirements requirements{};
    context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, buffer, &requirements);
    if (kept != nullptr) {
        *kept = buffer;
    } else {
        context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, buffer, nullptr);
    }
    return requirements;
}

bool createSparseDmaBufImport(const Context& context, HostImport& entry, int file, std::span<const GuestArena::SharedBackingRun> runs) {
    if (runs.empty() || !Imports().sparseDmaBufImportsCoherent) return false;
    const auto lead = runs[0].offset % SparseBlockBytes;
    const bool ownQueue = context.sparseQueue != VK_NULL_HANDLE && context.sparseQueueMutex != nullptr;
    if (!context.sparseBinding || (runs.size() == 1 && entry.bytes <= ImportChunkBytes / 2) || (!ownQueue && !GuestMemory::GpuMutex().HeldByThisThread()) || udmabufDevice() < 0) return false;
    struct stat backing {};
    if (fstat(file, &backing) != 0) throwSparseImport(entry, "fstat of the shared backing", VK_ERROR_INVALID_EXTERNAL_HANDLE);
    const auto chunkTypes = dmaBufBufferRequirements(context, entry, 0, ChunkImportUsage, ImportChunkBytes, nullptr).memoryTypeBits;
    VkBuffer buffer = VK_NULL_HANDLE;
    const auto requirements = dmaBufBufferRequirements(context, entry, VK_BUFFER_CREATE_SPARSE_BINDING_BIT, SparseImportUsage, lead + entry.bytes, &buffer);
    const auto alignment = requirements.alignment;
    struct Piece {
        std::uint64_t fileOffset;
        VkDeviceSize resource;
        VkDeviceSize bytes;
    };
    std::vector<Piece> pieces;
    bool chosen = alignment != 0 && ImportChunkBytes % alignment == 0 && (chunkTypes & ~requirements.memoryTypeBits) == 0 && (requirements.memoryTypeBits & chunkTypes) != 0;
    VkDeviceSize resource = 0;
    for (std::size_t index = 0; chosen && index < runs.size(); ++index) {
        const auto fileOffset = index == 0 ? runs[0].offset - lead : runs[index].offset;
        const VkDeviceSize bytes = index == 0 ? lead + runs[0].bytes : runs[index].bytes;
        const auto length = index + 1 == runs.size() ? requirements.size - resource : bytes;
        chosen = fileOffset % alignment == 0 && resource % alignment == 0 && (index + 1 == runs.size() || bytes % alignment == 0) && resource + bytes <= requirements.size &&
            (fileOffset + length + ImportChunkBytes - 1) / ImportChunkBytes * ImportChunkBytes <= static_cast<std::uint64_t>(backing.st_size);
        pieces.push_back({fileOffset, resource, length});
        resource += bytes;
    }
    const auto fail = [&](const char* step, VkResult result) {
        context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, buffer, nullptr);
        throwSparseImport(entry, step, result);
    };
    if (!chosen) {
        context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, buffer, nullptr);
        return false;
    }
    auto chunks = std::make_shared<std::vector<std::shared_ptr<ImportChunk>>>();
    std::vector<VkSparseMemoryBind> binds;
    for (const auto& piece : pieces) {
        for (VkDeviceSize done = 0; done < piece.bytes;) {
            const auto position = piece.fileOffset + done;
            const auto index = position / ImportChunkBytes;
            const auto within = position - index * ImportChunkBytes;
            const auto size = std::min<VkDeviceSize>(ImportChunkBytes - within, piece.bytes - done);
            const char* step = nullptr;
            VkResult failure = VK_SUCCESS;
            auto chunk = importChunk(context, file, index * ImportChunkBytes, requirements.memoryTypeBits, step, failure);
            if (chunk == nullptr) fail(step, failure);
            if (((requirements.memoryTypeBits >> chunk->memoryType) & 1u) == 0) fail("the memory type of a chunk import", VK_ERROR_FORMAT_NOT_SUPPORTED);
            binds.push_back({piece.resource + done, size, chunk->memory, within, 0});
            chunks->push_back(std::move(chunk));
            done += size;
        }
    }
    const VkSparseBufferMemoryBindInfo bufferBinds{buffer, static_cast<std::uint32_t>(binds.size()), binds.data()};
    VkBindSparseInfo bind{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    bind.bufferBindCount = 1;
    bind.pBufferBinds = &bufferBinds;
    const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    if (const auto result = context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &fenceInfo, nullptr, &fence); result != VK_SUCCESS) fail("vkCreateFence", result);
    VkResult bound = VK_SUCCESS;
    VkResult waited = VK_SUCCESS;
    {
        std::unique_lock<std::mutex> queueLock;
        if (ownQueue) queueLock = std::unique_lock(*context.sparseQueueMutex);
        bound = context.Function<PFN_vkQueueBindSparse>("vkQueueBindSparse")(ownQueue ? context.sparseQueue : context.queue, 1, &bind, fence);
        if (bound == VK_SUCCESS) waited = context.Function<PFN_vkWaitForFences>("vkWaitForFences")(context.device, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    context.Function<PFN_vkDestroyFence>("vkDestroyFence")(context.device, fence, nullptr);
    if (bound != VK_SUCCESS) fail("vkQueueBindSparse", bound);
    if (waited != VK_SUCCESS) fail("vkWaitForFences", waited);
    const VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buffer};
    const auto address = context.Function<PFN_vkGetBufferDeviceAddressKHR>("vkGetBufferDeviceAddressKHR")(context.device, &addressInfo);
    if (address == 0) fail("vkGetBufferDeviceAddressKHR", VK_ERROR_UNKNOWN);
    entry.buffer = buffer;
    entry.memory = VK_NULL_HANDLE;
    entry.address = address + lead;
    entry.chunk = std::move(chunks);
    entry.dmaBuf = true;
    entry.lead = lead;
    return true;
}
#endif

#ifndef _WIN32
// The shared-backing resolver hands out a duplicated descriptor, so this function owns it on every
// exit. Neither import path below consumes it: a udmabuf holds its own reference to the memfd, so
// without closing the duplicate here every imported buffer leaks one descriptor.
const char* createBackingImport(const Context& context, HostImport& entry, int file, const GuestArena::SharedBackingRun* runs, std::size_t count, VkResult& failure) {
    bool fits = false;
    VkResult chunkFailure = VK_SUCCESS;
    OwnedDescriptor owned(file);
    if (count == 1 && createChunkedDmaBufImport(context, entry, owned.file, runs[0].offset, fits, chunkFailure) == nullptr && fits) return nullptr;
    if ((count > 1 || !fits) && createSparseDmaBufImport(context, entry, owned.file, std::span<const GuestArena::SharedBackingRun>(runs, count))) return nullptr;
    return createDmaBufImport(context, entry, owned.Release(), std::span<const GuestArena::SharedBackingRun>(runs, count), failure);
}

bool resolveBackingRuns(std::uint64_t rangeBase, std::uint64_t rangeBytes, int& file, std::array<GuestArena::SharedBackingRun, DmaBufRunLimit>& runs, std::size_t& count) {
    const auto base = static_cast<std::uintptr_t>(rangeBase);
    const auto bytes = static_cast<std::size_t>(rangeBytes);
    if (GuestArena::GuestArenaSharedBackingRuns_nid_postfix(base, bytes, &file, runs.data(), runs.size(), &count)) return true;
    std::uint64_t offset = 0;
    if (!GuestArena::GuestArenaSharedBacking_nid_postfix(base, bytes, &file, &offset)) return false;
    runs[0] = GuestArena::SharedBackingRun{offset, bytes};
    count = 1;
    return true;
}

bool resolveBackingRuns(const HostImport& entry, int& file, std::array<GuestArena::SharedBackingRun, DmaBufRunLimit>& runs, std::size_t& count) {
    return resolveBackingRuns(entry.base, entry.bytes, file, runs, count);
}

bool sharedBacked(const Context& context, std::uint64_t base, std::uint64_t bytes) {
    if (!context.dmaBufImport) return false;
    int file = -1;
    std::array<GuestArena::SharedBackingRun, DmaBufRunLimit> runs{};
    std::size_t count = 0;
    if (!resolveBackingRuns(base, bytes, file, runs, count)) return false;
    OwnedDescriptor owned(file);
    return true;
}

const char* createSharedBackingImport(const Context& context, HostImport& entry, VkResult& failure) {
    int file = -1;
    std::array<GuestArena::SharedBackingRun, DmaBufRunLimit> runs{};
    std::size_t count = 0;
    if (resolveBackingRuns(entry, file, runs, count)) return createBackingImport(context, entry, file, runs.data(), count, failure);
    failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
    return "shared backing runs";
}
#endif

const char* createImport(const Context& context, HostImport& entry, VkResult& failure, bool dmaBufFallback) {
    const char* step = createHostPointerImport(context, entry, failure);
#ifndef _WIN32
    if (step != nullptr && dmaBufFallback && context.dmaBufImport) step = createSharedBackingImport(context, entry, failure);
#else
    static_cast<void>(dmaBufFallback);
#endif
    return step;
}

#ifndef _WIN32
enum class ImportWatchRequest : std::uint8_t { Probe, Watch, Unwatch };

ImportWatchRequest importWatchRequest() {
    static const auto request = [] {
        const char* value = std::getenv("APS5_WRITE_WATCH_IMPORTS");
        if (value == nullptr || std::strcmp(value, "probe") == 0) return ImportWatchRequest::Probe;
        if (std::strcmp(value, "watch") == 0) return ImportWatchRequest::Watch;
        if (std::strcmp(value, "unwatch") == 0) return ImportWatchRequest::Unwatch;
        throw std::runtime_error(std::string("APS5_WRITE_WATCH_IMPORTS=") + value + ": expected probe, watch or unwatch");
    }();
    return request;
}
#endif

bool importsStale(const Context& context, const HostImports& state);

constexpr std::uint64_t settleFloorBytes = 0x100000;
constexpr std::uint64_t writeWatchBlockBytes = 0x10000;
#ifdef _WIN32
constexpr std::uint64_t settleBlockBytes = writeWatchBlockBytes;
constexpr std::uint64_t settlePageBytes = 0x1000;
std::uint64_t PrivateSettleFloorBytes() {
    static const std::uint64_t bytes = [] {
        const char* text = std::getenv("APS5_SETTLE_FLOOR_KIB");
        return text != nullptr ? std::strtoull(text, nullptr, 10) << 10u : settleBlockBytes + 1;
    }();
    return bytes;
}
constexpr auto settlePollPeriod = std::chrono::microseconds(100);
std::atomic<bool> deferredSettles{std::getenv("APS5_NO_DEFERRED_SETTLES") == nullptr};
#endif

ImportSettle& settleFor(const Context& context, HostImports& state) {
    auto& settle = state.settles[context.device];
    settle.destroyFence = context.Function<PFN_vkDestroyFence>("vkDestroyFence");
    settle.settleDestroyBuffer = context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
    settle.settleFreeMemory = context.Function<PFN_vkFreeMemory>("vkFreeMemory");
#ifdef _WIN32
    settle.waitForFences = context.Function<PFN_vkWaitForFences>("vkWaitForFences");
#endif
    return settle;
}

std::atomic<std::uint64_t> settledImports{0};

const char* settleImport(const Context& context, HostImports& state, const HostImport& entry, VkResult& result) {
    std::unique_lock queueLock(*context.settleQueueMutex);
    auto& settle = settleFor(context, state);
    if (settle.settleTarget == VK_NULL_HANDLE) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = 256;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if ((result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &settle.settleTarget)) != VK_SUCCESS) {
            settle.settleTarget = VK_NULL_HANDLE;
            return "vkCreateBuffer (settle)";
        }
        VkMemoryRequirements requirements{};
        context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, settle.settleTarget, &requirements);
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = static_cast<std::uint32_t>(std::countr_zero(requirements.memoryTypeBits));
        if ((result = MemoryAccounting::Allocate(context, allocation, "host import settle", &settle.settleMemory)) != VK_SUCCESS || (result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, settle.settleTarget, settle.settleMemory, 0)) != VK_SUCCESS) {
            context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, settle.settleTarget, nullptr);
            if (settle.settleMemory != VK_NULL_HANDLE) MemoryAccounting::Free(context, settle.settleMemory);
            settle.settleTarget = VK_NULL_HANDLE;
            settle.settleMemory = VK_NULL_HANDLE;
            return "the settle target";
        }
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = context.settlePool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        if ((result = context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocate, &settle.settleCommands)) != VK_SUCCESS) {
            settle.settleCommands = VK_NULL_HANDLE;
            return "vkAllocateCommandBuffers (settle)";
        }
        const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if ((result = context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &fenceInfo, nullptr, &settle.settleFence)) != VK_SUCCESS) {
            settle.settleFence = VK_NULL_HANDLE;
            return "vkCreateFence (settle)";
        }
    }
    if (settle.settleCommands == VK_NULL_HANDLE || settle.settleFence == VK_NULL_HANDLE) return "the settle commands";
    VkBuffer source = entry.buffer;
    VkBuffer alias = VK_NULL_HANDLE;
    const auto run = [&]() -> const char* {
#ifdef _WIN32
        if (context.settleFamily != context.queueFamily) {
            VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo aliasInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
            aliasInfo.size = std::min<VkDeviceSize>(entry.bytes, 65536);
            aliasInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            if ((result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &aliasInfo, nullptr, &alias)) != VK_SUCCESS) return "vkCreateBuffer (settle alias)";
            if ((result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, alias, entry.memory, 0)) != VK_SUCCESS) return "vkBindBufferMemory (settle alias)";
            source = alias;
        }
#endif
        if ((result = context.Function<PFN_vkResetFences>("vkResetFences")(context.device, 1, &settle.settleFence)) != VK_SUCCESS) return "vkResetFences (settle)";
        if ((result = context.Function<PFN_vkResetCommandBuffer>("vkResetCommandBuffer")(settle.settleCommands, 0)) != VK_SUCCESS) return "vkResetCommandBuffer (settle)";
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if ((result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(settle.settleCommands, &begin)) != VK_SUCCESS) return "vkBeginCommandBuffer (settle)";
        const VkBufferCopy region{0, 0, 4};
        context.Function<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer")(settle.settleCommands, source, settle.settleTarget, 1, &region);
        if ((result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(settle.settleCommands)) != VK_SUCCESS) return "vkEndCommandBuffer (settle)";
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &settle.settleCommands;
        if ((result = context.Function<PFN_vkQueueSubmit>("vkQueueSubmit")(context.settleQueue, 1, &submit, settle.settleFence)) != VK_SUCCESS) return "vkQueueSubmit (settle)";
#ifdef _WIN32
        ++state.settlesWaited;
#endif
        if ((result = context.Function<PFN_vkWaitForFences>("vkWaitForFences")(context.device, 1, &settle.settleFence, VK_TRUE, 10'000'000'000ull)) != VK_SUCCESS) return "vkWaitForFences (settle)";
        return nullptr;
    };
    const char* step = run();
    if (step != nullptr) context.Function<PFN_vkQueueWaitIdle>("vkQueueWaitIdle")(context.settleQueue);
    if (alias != VK_NULL_HANDLE) context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, alias, nullptr);
    if (step == nullptr) settledImports.fetch_add(1, std::memory_order_relaxed);
    return step;
}

#ifdef _WIN32
const char* prepareSettleBatch(const Context& context, ImportSettle& settle, SettleBatch& batch, VkResult& result) {
    if (settle.batchTarget == VK_NULL_HANDLE) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = VkDeviceSize{settleBatchCount} * settleBatchCopies * 4u;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if ((result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &settle.batchTarget)) != VK_SUCCESS) {
            settle.batchTarget = VK_NULL_HANDLE;
            return "vkCreateBuffer (settle batch)";
        }
        VkMemoryRequirements requirements{};
        context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, settle.batchTarget, &requirements);
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = static_cast<std::uint32_t>(std::countr_zero(requirements.memoryTypeBits));
        if ((result = MemoryAccounting::Allocate(context, allocation, "host import batch", &settle.batchMemory)) != VK_SUCCESS || (result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, settle.batchTarget, settle.batchMemory, 0)) != VK_SUCCESS) {
            context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, settle.batchTarget, nullptr);
            if (settle.batchMemory != VK_NULL_HANDLE) MemoryAccounting::Free(context, settle.batchMemory);
            settle.batchTarget = VK_NULL_HANDLE;
            settle.batchMemory = VK_NULL_HANDLE;
            return "the settle batch target";
        }
    }
    if (batch.commands == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = context.pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        if ((result = context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocate, &batch.commands)) != VK_SUCCESS) {
            batch.commands = VK_NULL_HANDLE;
            return "vkAllocateCommandBuffers (settle batch)";
        }
    }
    if (batch.fence == VK_NULL_HANDLE) {
        const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if ((result = context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &fenceInfo, nullptr, &batch.fence)) != VK_SUCCESS) {
            batch.fence = VK_NULL_HANDLE;
            return "vkCreateFence (settle batch)";
        }
    }
    return nullptr;
}

void forgetFailedSettle(HostImports& state, std::uint64_t base) {
    state.pendingSettles.erase(base);
    if (const auto import = state.imports.find(base); import != state.imports.end() && import->second.unwatched) import->second.settleOnDemand = true;
}

void dropWantedSettles(HostImports& state) {
    for (const auto base : state.settleWanted) {
        if (const auto settle = state.pendingSettles.find(base); settle != state.pendingSettles.end() && settle->second.phase == SettlePhase::Wanted) forgetFailedSettle(state, base);
    }
    state.settleWanted.clear();
}

void submitSettleBatch(const Context& context, HostImports& state) {
    if (state.settleWanted.empty()) return;
    auto& deviceSettle = settleFor(context, state);
    const auto free = std::find_if(deviceSettle.batches.begin(), deviceSettle.batches.end(), [](const SettleBatch& batch) { return !batch.busy; });
    if (free == deviceSettle.batches.end()) return;
    const auto index = static_cast<std::size_t>(free - deviceSettle.batches.begin());
    auto& batch = *free;
    std::unique_lock queueLock(*context.settleQueueMutex);
    VkResult result = VK_SUCCESS;
    const auto destroyBuffer = context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
    const auto fail = [&](const char* step) {
        for (const auto alias : batch.aliases) destroyBuffer(context.device, alias, nullptr);
        batch.aliases.clear();
        for (const auto base : batch.bases) forgetFailedSettle(state, base);
        batch.bases.clear();
        dropWantedSettles(state);
        std::fprintf(stderr, "[gpu] settling host imports under %llu KiB without waiting failed at %s (%d); they stay compared\n", static_cast<unsigned long long>(PrivateSettleFloorBytes() >> 10u), step, static_cast<int>(result));
    };
    if (const char* step = prepareSettleBatch(context, deviceSettle, batch, result)) return fail(step);
    if ((result = context.Function<PFN_vkResetFences>("vkResetFences")(context.device, 1, &batch.fence)) != VK_SUCCESS) return fail("vkResetFences (settle batch)");
    if ((result = context.Function<PFN_vkResetCommandBuffer>("vkResetCommandBuffer")(batch.commands, 0)) != VK_SUCCESS) return fail("vkResetCommandBuffer (settle batch)");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if ((result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(batch.commands, &begin)) != VK_SUCCESS) return fail("vkBeginCommandBuffer (settle batch)");
    const auto copy = context.Resolved(&DeviceFunctions::cmdCopyBuffer, "vkCmdCopyBuffer");
    RecordMemoryBarrier(context, batch.commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    std::size_t consumed = 0;
    for (; consumed < state.settleWanted.size() && batch.bases.size() < settleBatchCopies; ++consumed) {
        const auto base = state.settleWanted[consumed];
        const auto settle = state.pendingSettles.find(base);
        if (settle == state.pendingSettles.end() || settle->second.phase != SettlePhase::Wanted) continue;
        const auto import = state.imports.find(base);
        if (import == state.imports.end() || !import->second.unwatched) {
            state.pendingSettles.erase(settle);
            continue;
        }
        const VkBufferCopy region{0, (VkDeviceSize{index} * settleBatchCopies + batch.bases.size()) * 4u, 4};
        copy(batch.commands, import->second.buffer, deviceSettle.batchTarget, 1, &region);
        settle->second = PendingSettle{SettlePhase::Submitted, index, context.device};
        batch.bases.push_back(base);
    }
    state.settleWanted.erase(state.settleWanted.begin(), state.settleWanted.begin() + static_cast<std::ptrdiff_t>(consumed));
    RecordMemoryBarrier(context, batch.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_WRITE_BIT);
    if ((result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(batch.commands)) != VK_SUCCESS) return fail("vkEndCommandBuffer (settle batch)");
    if (batch.bases.empty()) return;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &batch.commands;
    if ((result = context.Function<PFN_vkQueueSubmit>("vkQueueSubmit")(context.queue, 1, &submit, batch.fence)) != VK_SUCCESS) return fail("vkQueueSubmit (settle batch)");
    batch.busy = true;
    state.settlesSubmitted += batch.bases.size();
}

void reapSettleBatches(const Context& context, HostImports& state) {
    const auto found = state.settles.find(context.device);
    if (found == state.settles.end()) return;
    auto& deviceSettle = found->second;
    const auto status = context.Resolved(&DeviceFunctions::getFenceStatus, "vkGetFenceStatus");
    for (std::size_t index = 0; index < deviceSettle.batches.size(); ++index) {
        auto& batch = deviceSettle.batches[index];
        if (!batch.busy) continue;
        const auto result = status(context.device, batch.fence);
        if (result == VK_NOT_READY) continue;
        for (const auto base : batch.bases) {
            const auto settle = state.pendingSettles.find(base);
            if (settle == state.pendingSettles.end() || settle->second.phase != SettlePhase::Submitted || settle->second.batch != index || settle->second.device != context.device) continue;
            if (result != VK_SUCCESS) {
                forgetFailedSettle(state, base);
                continue;
            }
            settle->second.phase = SettlePhase::Settled;
            state.settleReady.push_back(base);
        }
        for (const auto alias : batch.aliases) deviceSettle.settleDestroyBuffer(context.device, alias, nullptr);
        batch.aliases.clear();
        batch.retired.clear();
        batch.bases.clear();
        batch.busy = false;
    }
}

bool comparedImportShares(const HostImports& state, std::uint64_t own, std::uint64_t begin, std::uint64_t end) {
    const auto shares = [&](const HostImport& entry) { return entry.unwatched && entry.memoryBase < end && begin < entry.memoryBase + entry.pinnedBytes; };
    for (const auto& [base, entry] : state.imports) {
        if (base != own && shares(entry)) return true;
    }
    for (const auto& [device, list] : state.parked) {
        for (const auto& retired : list) {
            if (shares(retired->node.mapped())) return true;
        }
    }
    return false;
}

void rewatchSettledImports(HostImports& state) {
    if (state.settleReady.empty()) return;
    std::vector<std::uint64_t> bases;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (const auto base : state.settleReady) {
        const auto settle = state.pendingSettles.find(base);
        if (settle == state.pendingSettles.end() || settle->second.phase != SettlePhase::Settled) continue;
        state.pendingSettles.erase(settle);
        const auto import = state.imports.find(base);
        if (import == state.imports.end() || !import->second.unwatched) continue;
        const auto first = base & ~(settleBlockBytes - 1);
        const auto stop = (base + import->second.bytes + settleBlockBytes - 1) & ~(settleBlockBytes - 1);
        if ((first != base || stop != base + import->second.bytes) && comparedImportShares(state, base, first, stop)) continue;
        const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> span{{{first, stop}}};
        static const bool keepUnderImages = std::getenv("APS5_NO_REWATCH_UNDER_IMAGES") != nullptr;
        if (keepUnderImages && StorageTexture::AnyLiveOverlaps(span)) {
            ++state.settlesKeptCompared;
            continue;
        }
        if (DepthSurfacePendingResultsOverlap(first, stop - first)) {
            ++state.settlesKeptCompared;
            continue;
        }
        bases.push_back(base);
        ranges.emplace_back(base & ~(settlePageBytes - 1), (base + import->second.bytes + settlePageBytes - 1) & ~(settlePageBytes - 1));
    }
    state.settleReady.clear();
    if (ranges.empty()) return;
    GuestMemory::Rewatch(ranges);
    for (const auto base : bases) {
        const auto import = state.imports.find(base);
        if (import == state.imports.end() || !GuestMemory::Watched(base, static_cast<std::size_t>(import->second.bytes))) continue;
        import->second.unwatched = false;
        ++state.settlesRewatched;
    }
}

void settleUnwatchedImports(const Context& context, HostImports& state) {
    if (state.pendingSettles.empty() || importsStale(context, state) || context.settleQueue == VK_NULL_HANDLE || context.settleQueueMutex == nullptr || !GuestMemory::GpuMutex().HeldByThisThread()) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - state.settlePolled < settlePollPeriod) return;
    state.settlePolled = now;
    reapSettleBatches(context, state);
    rewatchSettledImports(state);
    submitSettleBatch(context, state);
}

bool settleImportsNow(const Context& context, HostImports& state, std::uint64_t begin, std::uint64_t end) {
    if (context.settleQueue == VK_NULL_HANDLE || context.settleQueueMutex == nullptr || !GuestMemory::GpuMutex().HeldByThisThread()) return true;
    std::vector<std::uint64_t> needed;
    auto it = state.imports.lower_bound(begin);
    if (it != state.imports.begin()) --it;
    for (; it != state.imports.end() && it->first < end; ++it) {
        auto& entry = it->second;
        if (entry.base + entry.bytes <= begin || !entry.unwatched) continue;
        auto settle = state.pendingSettles.find(it->first);
        if (settle == state.pendingSettles.end()) {
            if (!entry.settleOnDemand || !deferredSettles.load(std::memory_order_relaxed)) continue;
            entry.settleOnDemand = false;
            settle = state.pendingSettles.insert_or_assign(it->first, PendingSettle{}).first;
        }
        if (settle->second.phase == SettlePhase::Wanted) {
            std::erase(state.settleWanted, it->first);
            state.settleWanted.insert(state.settleWanted.begin(), it->first);
        }
        needed.push_back(it->first);
    }
    if (needed.empty()) return true;
    auto& deviceSettle = settleFor(context, state);
    const auto wanted = [&] {
        return std::any_of(needed.begin(), needed.end(), [&](std::uint64_t base) {
            const auto settle = state.pendingSettles.find(base);
            return settle != state.pendingSettles.end() && settle->second.phase == SettlePhase::Wanted;
        });
    };
    while (wanted()) {
        if (std::all_of(deviceSettle.batches.begin(), deviceSettle.batches.end(), [](const SettleBatch& batch) { return batch.busy; })) {
            for (const auto& batch : deviceSettle.batches) waitSettleBatch(deviceSettle, context.device, batch);
            reapSettleBatches(context, state);
        }
        submitSettleBatch(context, state);
    }
    for (const auto base : needed) {
        const auto settle = state.pendingSettles.find(base);
        if (settle != state.pendingSettles.end() && settle->second.phase == SettlePhase::Submitted && settle->second.device == context.device) waitSettleBatch(deviceSettle, context.device, deviceSettle.batches[settle->second.batch]);
    }
    reapSettleBatches(context, state);
    rewatchSettledImports(state);
    return std::none_of(needed.begin(), needed.end(), [&](std::uint64_t base) {
        const auto import = state.imports.find(base);
        return import != state.imports.end() && import->second.settleOnDemand;
    });
}
#endif

#ifndef _WIN32
void decideSparseDmaBufCoherence(const Context& context, HostImports& state) {
    state.sparseDmaBufImportsCoherent = false;
    if (!context.dmaBufImport || !context.sparseBinding || !state.dmaBufImportsCoherent) return;
    const auto probe = ProbeDmaBufImportWriteProtection(context, true);
    if (probe.failure != nullptr) {
        std::fprintf(stderr, "[write-watch] sparse dma-buf coherence probe failed at %s (%d); sparse imports are disabled\n", probe.failure, static_cast<int>(probe.result));
        return;
    }
    state.sparseDmaBufImportsCoherent = probe.staleAfterFill == 0;
    std::fprintf(stderr, "[write-watch] sparse dma-buf imports are %sCPU-coherent (%u of %u pages stale after a GPU store); sparse imports are %s\n", state.sparseDmaBufImportsCoherent ? "" : "not ", probe.staleAfterFill, probe.pages, state.sparseDmaBufImportsCoherent ? "enabled" : "disabled");
}
#endif

void decideImportWatch(const Context& context, HostImports& state) {
    if (state.watchDevice == context.device) return;
    state.sparseDmaBufImportsCoherent = false;
#ifdef _WIN32
    state.watchDevice = context.device;
    state.unwatchImports = true;
    state.unwatchDmaBufImports = false;
    state.watchPrivateImports = false;
    state.dmaBufSelected = false;
    if (context.hostImportAlignment == 0 || !GuestMemory::WriteWatched()) return;
    if (context.settleQueue == VK_NULL_HANDLE || context.settleQueueMutex == nullptr) {
        std::fprintf(stderr, "[write-watch] Windows direct host imports use comparisons (no second queue to settle imports on); separate shared aliases retain guest write tracking\n");
        return;
    }
    const auto probe = ProbeImportWriteProtection(context);
    if (probe.failure != nullptr) {
        std::fprintf(stderr, "[write-watch] host imports of write-watched memory keep the write watch: unknown (probe failed at %s, %d); direct host imports use comparisons, separate shared aliases retain guest write tracking\n", probe.failure, static_cast<int>(probe.result));
        return;
    }
    state.watchPrivateImports = probe.writtenAfterSettle == 0 && probe.writtenAfterSubmit == 0 && probe.writtenAfterSecondSubmit == 0 && probe.writtenAfterFill == 0 && probe.writtenByCpu != 0;
    std::fprintf(stderr, "[write-watch] host imports of write-watched memory keep the write watch: %s (%u of %u scratch pages reported written at the import, %u by its 4-byte settle read, %u after it, %u after a full GPU read, %u after a second, %u after a GPU write, %u after a CPU store); direct host imports of private memory %s, separate shared aliases retain guest write tracking\n", state.watchPrivateImports ? "yes" : "no", probe.writtenAtImport, probe.pages, probe.writtenDuringSettle, probe.writtenAfterSettle, probe.writtenAfterSubmit, probe.writtenAfterSecondSubmit, probe.writtenAfterFill, probe.writtenByCpu, state.watchPrivateImports ? "are settled and stay watched" : "use comparisons");
#else
    const auto request = importWatchRequest();
    state.watchDevice = context.device;
    state.unwatchImports = false;
    state.unwatchDmaBufImports = false;
    state.dmaBufSelected = false;
    if (context.hostImportAlignment == 0) return;
    if (!GuestMemory::WriteWatched()) {
        // Without a write watch the write-protection probes cannot measure, but the dma-buf
        // coherence probe still runs: its stale measurement is a plain CPU read after a GPU
        // fill. Leaving it unmeasured kept dmaBufImportsCoherent at its default and skipped
        // the dma-buf fallback, which forced the copy path on these devices.
        if (context.dmaBufImport) {
            const auto dmaBuf = ProbeDmaBufImportWriteProtection(context);
            if (dmaBuf.failure != nullptr) {
                std::fprintf(stderr, "[write-watch] no write watch: host imports are compared; dma-buf coherence not measured (probe failed at %s, %d), dma-buf imports %s used\n", dmaBuf.failure, static_cast<int>(dmaBuf.result), state.dmaBufImportsCoherent ? "are" : "are not");
            } else {
                state.dmaBufImportsCoherent = dmaBuf.staleAfterFill == 0;
                std::fprintf(stderr, "[write-watch] no write watch: host imports are compared; dma-buf imports %s CPU-coherent (%u of %u pages stale after a GPU store over CPU writes)\n", state.dmaBufImportsCoherent ? "are" : "are not", dmaBuf.staleAfterFill, dmaBuf.pages);
            }
        }
        decideSparseDmaBufCoherence(context, state);
        return;
    }
    if (request == ImportWatchRequest::Watch) {
        decideSparseDmaBufCoherence(context, state);
        std::fprintf(stderr, "[write-watch] host imports stay watched (APS5_WRITE_WATCH_IMPORTS=watch)\n");
        return;
    }
    if (request == ImportWatchRequest::Unwatch) {
        decideSparseDmaBufCoherence(context, state);
        state.unwatchImports = true;
        state.unwatchDmaBufImports = true;
        std::fprintf(stderr, "[write-watch] host imports are compared, not watched (APS5_WRITE_WATCH_IMPORTS=unwatch)\n");
        return;
    }
    const auto probe = context.hostPointerImport ? ProbeImportWriteProtection(context) : ImportProbe{};
    if (!context.hostPointerImport) {
        state.unwatchImports = true;
        std::fprintf(stderr, "[write-watch] no host pointer imports (the device has no VK_EXT_external_memory_host); only dma-buf imports are probed\n");
    } else if (probe.failure != nullptr) {
        state.unwatchImports = true;
        std::fprintf(stderr, "[write-watch] host imports resolve write protection: unknown (probe failed at %s, %d); imported ranges are compared\n", probe.failure, static_cast<int>(probe.result));
    } else {
        state.unwatchImports = probe.writtenAfterSubmit != 0 || probe.writtenAfterFill != 0;
        std::fprintf(stderr, "[write-watch] host imports resolve write protection: %s (%u of %u scratch pages written after a GPU read, %u after a GPU write, %u after the import); imported ranges %s\n", state.unwatchImports ? "yes" : "no", probe.writtenAfterSubmit, probe.pages, probe.writtenAfterFill, probe.writtenAtImport, state.unwatchImports ? "are compared" : "stay watched");
    }
    state.unwatchDmaBufImports = state.unwatchImports;
    if (!context.dmaBufImport) return;
    const auto dmaBuf = ProbeDmaBufImportWriteProtection(context);
    if (dmaBuf.failure != nullptr) {
        state.unwatchDmaBufImports = true;
        std::fprintf(stderr, "[write-watch] dma-buf imports keep write protection: unknown (probe failed at %s, %d); imported ranges are compared\n", dmaBuf.failure, static_cast<int>(dmaBuf.result));
        return;
    }
    state.unwatchDmaBufImports = dmaBuf.writtenAfterSubmit != 0 || dmaBuf.writtenAfterFill != 0 || dmaBuf.writtenByCpu == 0;
    state.dmaBufImportsCoherent = dmaBuf.staleAfterFill == 0;
    std::fprintf(stderr, "[write-watch] dma-buf imports keep write protection: %s (%u of %u scratch pages written after a GPU read, %u after a GPU write, %u after the import, %u seen after a CPU store, %u stale after a GPU store over CPU writes); imported ranges %s%s\n", state.unwatchDmaBufImports ? "no" : "yes", dmaBuf.writtenAfterSubmit, dmaBuf.pages, dmaBuf.writtenAfterFill, dmaBuf.writtenAtImport, dmaBuf.writtenByCpu, dmaBuf.staleAfterFill, state.unwatchDmaBufImports ? "are compared" : "stay watched", state.dmaBufImportsCoherent ? "" : "; dma-buf imports are not CPU-coherent and are not used");
    decideSparseDmaBufCoherence(context, state);
    state.dmaBufSelected = state.unwatchImports && !state.unwatchDmaBufImports && state.dmaBufImportsCoherent;
#endif
}

#ifdef _WIN32
bool settlesPrivateImports(const Context& context, const HostImports& state) {
    return state.watchPrivateImports && context.settleQueue != VK_NULL_HANDLE && context.settleQueueMutex != nullptr;
}
#endif

struct ImportWatching {
    bool settled = false;
    bool hostPointer = false;
    bool dmaBuf = false;
};

ImportWatching importWatching(const Context& context, HostImports& state, bool alias, bool writable, std::uint64_t bytes) {
    decideImportWatch(context, state);
#ifdef _WIN32
    const bool settled = !alias && settlesPrivateImports(context, state) && writable && bytes >= PrivateSettleFloorBytes();
    const bool watched = alias || !state.unwatchImports || settled;
    return {settled, watched, watched};
#else
    static_cast<void>(alias);
    static_cast<void>(writable);
    static_cast<void>(bytes);
    return {false, !state.unwatchImports, !state.unwatchDmaBufImports};
#endif
}

#ifdef _WIN32
struct ImportPages {
    bool committed = true;
    bool writable = true;
    bool readOnly = true;
    bool shared = true;
    MEMORY_BASIC_INFORMATION refused{};
};

bool writableProtection(std::uint32_t protection) {
    protection &= 0xffu;
    return protection == PAGE_READWRITE || protection == PAGE_EXECUTE_READWRITE || protection == PAGE_WRITECOPY || protection == PAGE_EXECUTE_WRITECOPY;
}

ImportPages importPages(std::uint64_t base, std::uint64_t bytes, bool opening = false) {
    ImportPages pages;
    for (std::uint64_t cursor = base; cursor < base + bytes;) {
        MEMORY_BASIC_INFORMATION info{};
        if (VirtualQuery(reinterpret_cast<const void*>(cursor), &info, sizeof(info)) == 0 || info.State != MEM_COMMIT || (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0) {
            pages.committed = false;
            return pages;
        }
        const auto protection = info.Protect & 0xffu;
        const bool pageWritable = (info.Type == MEM_PRIVATE || info.Type == MEM_IMAGE) && writableProtection(protection);
        const bool pageReadOnly = (info.Type != MEM_MAPPED || (info.AllocationProtect & 0xffu) == PAGE_READONLY) && (protection == PAGE_READONLY || protection == PAGE_EXECUTE_READ);
        if (!pageReadOnly) pages.readOnly = false;
        if (info.Type != MEM_MAPPED) pages.shared = false;
        if (info.Type != MEM_MAPPED && !pageWritable && !pageReadOnly && pages.refused.BaseAddress == nullptr) pages.refused = info;
        if (!pageWritable) pages.writable = false;
        if (opening && !pages.writable && !pages.shared) return pages;
        cursor = reinterpret_cast<std::uint64_t>(info.BaseAddress) + info.RegionSize;
    }
    return pages;
}
#endif

std::shared_ptr<const GuestAllocations::Range> leasedRangeOwner(const GuestAllocations::Lease& lease, std::uint64_t base) {
    const auto found = std::lower_bound(lease.begin(), lease.end(), base, [](const auto& range, std::uint64_t value) { return range->address < value; });
    return found != lease.end() && (*found)->address == base ? *found : nullptr;
}

std::shared_ptr<const GuestAllocations::Range> leasedRangeOwner(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    const auto found = std::upper_bound(lease.begin(), lease.end(), begin, [](std::uint64_t value, const auto& range) { return value < range->address; });
    if (found == lease.begin()) return nullptr;
    const auto& range = *std::prev(found);
    return begin >= range->address && end <= range->address + range->bytes ? range : nullptr;
}

struct ImportRun {
    std::uint64_t base = 0;
    std::uint64_t bytes = 0;
    std::vector<std::shared_ptr<const GuestAllocations::Range>> ranges;
};

bool importStaysWatched(const Context& context, HostImports& state, const ImportRun& run) {
    if (std::any_of(run.ranges.begin(), run.ranges.end(), [](const auto& range) { return !range->HostWritable(); })) return false;
    if (!GuestMemory::Watched(run.base, static_cast<std::size_t>(run.bytes))) return false;
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION first{};
    if (!importWatching(context, state, false, true, run.bytes).hostPointer && (VirtualQuery(reinterpret_cast<const void*>(run.base), &first, sizeof(first)) == 0 || first.Type != MEM_MAPPED)) return false;
    const auto pages = importPages(run.base, run.bytes, true);
    if (!pages.committed || (!pages.writable && !pages.shared)) return false;
    return importWatching(context, state, !pages.writable, pages.writable, run.bytes).hostPointer;
#else
    const auto watching = importWatching(context, state, false, true, run.bytes);
    return sharedBacked(context, run.base, run.bytes) ? watching.dmaBuf && (watching.hostPointer || state.dmaBufSelected) : watching.hostPointer;
#endif
}

bool sameAccess(const GuestAllocations::Range& before, const GuestAllocations::Range& after) {
    return before.HostReadable() && after.HostReadable() && before.readable == after.readable && before.writable == after.writable && before.gpu == after.gpu && before.HostWritable() == after.HostWritable();
}

bool continuesRun(const GuestAllocations::Range& before, const GuestAllocations::Range& after) {
    return before.address + before.bytes == after.address && sameAccess(before, after);
}

std::size_t leasedIndexContaining(const GuestAllocations::Lease& lease, std::uint64_t address) {
    const auto found = std::upper_bound(lease.begin(), lease.end(), address, [](std::uint64_t value, const auto& range) { return value < range->address; });
    if (found == lease.begin()) return lease.size();
    const auto index = static_cast<std::size_t>(std::prev(found) - lease.begin());
    const auto& range = *lease[index];
    return range.HostReadable() && address < range.address + range.bytes ? index : lease.size();
}

std::atomic<std::uint64_t> importWindow{0};

ImportRun leasedRun(const GuestAllocations::Lease& lease, std::size_t first, std::size_t last) {
    ImportRun run{lease[first]->address, lease[last]->address + lease[last]->bytes - lease[first]->address, {}};
    run.ranges.assign(lease.begin() + static_cast<std::ptrdiff_t>(first), lease.begin() + static_cast<std::ptrdiff_t>(last) + 1);
    return run;
}

template<typename Remembered>
const Remembered* rememberedRun(const std::map<std::pair<std::uint64_t, std::uint64_t>, Remembered>& runs, const GuestAllocations::Lease& lease, std::size_t first, std::size_t last) {
    const auto base = lease[first]->address;
    const auto found = runs.find({base, lease[last]->address + lease[last]->bytes - base});
    if (found == runs.end() || found->second.ranges.size() != last - first + 1) return nullptr;
    for (std::size_t index = first; index <= last; ++index) {
        const auto& remembered = found->second.ranges[index - first];
        if (remembered.owner_before(lease[index]) || lease[index].owner_before(remembered)) return nullptr;
    }
    return &found->second;
}

constexpr std::uint64_t HotRunMaxBytes = 32ull << 20u;

struct LargeImportExit {
    std::uint64_t base = 0;
    std::uint64_t bytes = 0;
    const char* reason = nullptr;
    ImportRequester requester = ImportRequester::Map;
    bool joined = false;
    std::chrono::steady_clock::time_point at{};
};

struct LargeImportExits {
    std::mutex mutex;
    std::array<LargeImportExit, 16> recent{};
    std::size_t next = 0;
    std::map<std::tuple<std::uint64_t, std::uint64_t, const char*>, std::uint64_t> seen;
};

LargeImportExits& LargeExits() {
    static auto* exits = new LargeImportExits();
    return *exits;
}

void noteLargeImportExit(std::uint64_t base, std::uint64_t bytes, bool joined, ImportRequester requester, const char* reason, const char* detail = "") {
    if (bytes <= HotRunMaxBytes) return;
    auto& exits = LargeExits();
    std::uint64_t count = 0;
    {
        std::lock_guard lock(exits.mutex);
        exits.recent[exits.next++ % exits.recent.size()] = LargeImportExit{base, bytes, reason, requester, joined, std::chrono::steady_clock::now()};
        if (exits.seen.size() > 4096) exits.seen.clear();
        count = ++exits.seen[{base, bytes, reason}];
    }
    if ((count & (count - 1)) != 0) return;
    std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx (%llu MiB, %s, by %s) not made: %s%s (#%llu for this run and reason)\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(bytes >> 20u), joined ? "a join across allocations" : "one run", ImportRequesterName(requester), reason, detail, static_cast<unsigned long long>(count));
}

std::string largeImportExitOver(std::uint64_t begin, std::uint64_t end) {
    auto& exits = LargeExits();
    std::lock_guard lock(exits.mutex);
    const LargeImportExit* newest = nullptr;
    for (const auto& exit : exits.recent) {
        if (exit.reason == nullptr || exit.base >= end || exit.base + exit.bytes <= begin) continue;
        if (newest == nullptr || exit.at > newest->at) newest = &exit;
    }
    if (newest == nullptr) return "no large import attempt over it recorded";
    char text[320];
    std::snprintf(text, sizeof(text), "%s (0x%llx+0x%llx, %s, by %s, %.0f ms before)", newest->reason, static_cast<unsigned long long>(newest->base), static_cast<unsigned long long>(newest->bytes), newest->joined ? "join" : "run", ImportRequesterName(newest->requester), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - newest->at).count());
    return text;
}

void noteJoinOverReadTraps(std::uint64_t base, std::uint64_t bytes, std::uint64_t region, const StorageTexture::TrappedStores& stores, const char* outcome) {
    static std::atomic<std::uint64_t> joins{0};
    const auto count = joins.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count > 32 && (count & (count - 1)) != 0) return;
    std::fprintf(stderr, "[gpu] join of 0x%llx+0x%llx (%llu MiB, for a %llu MiB region) had read traps over it: %zu trapped images, %zu stored and released, %zu held by queued draw reads; then %s (#%llu)\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(bytes >> 20u), static_cast<unsigned long long>(region >> 20u), stores.trapped, stores.released, stores.held, outcome, static_cast<unsigned long long>(count));
}

void noteSamePagesJoin(std::uint64_t base, std::uint64_t bytes, std::uint64_t replaced, std::uint64_t pinned, std::uint64_t budget) {
    static std::atomic<std::uint64_t> joins{0};
    const auto count = joins.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count > 8 && (count & (count - 1)) != 0) return;
    std::fprintf(stderr, "[gpu] join of 0x%llx+0x%llx (%llu MiB) pins only pages the %llu MiB of imports it replaces already pin: counted those as gone, so it was made at %llu MiB pinned against a %llu MiB budget; they stay pinned beside it until the work holding them completes (#%llu)\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(bytes >> 20u), static_cast<unsigned long long>(replaced >> 20u), static_cast<unsigned long long>(pinned >> 20u), static_cast<unsigned long long>(budget >> 20u), static_cast<unsigned long long>(count));
}

constexpr std::uint64_t HotTierBytes = 2 * HotRunMaxBytes;
constexpr std::uint64_t HotImportNeeds = 2;
std::atomic<std::uint64_t> hotTierOverride{0};

std::uint64_t hotTierBytes() {
    const auto set = hotTierOverride.load(std::memory_order_relaxed);
    return set != 0 ? set : HotTierBytes;
}

constexpr std::uint64_t HotNeedGapNs = 100'000'000;
constexpr std::uint64_t HotNeedSpanNs = 60'000'000'000;
constexpr std::size_t HotNeedsHeld = 4096;

std::uint64_t replacedWithin(const HostImports& state, std::uint64_t base, std::uint64_t bytes) {
    auto it = state.imports.lower_bound(base);
    if (it != state.imports.begin() && std::prev(it)->second.base + std::prev(it)->second.bytes > base) --it;
    std::uint64_t replaced = 0;
    for (; it != state.imports.end() && it->first < base + bytes; ++it) {
        if (!it->second.label) replaced += it->second.pinnedBytes;
    }
    return replaced;
}

bool stillRefused(const HostImports& state, const ImportRefusal* refusal, std::uint64_t budget) {
    if (refusal == nullptr || budget == 0) return false;
    const auto pinned = pinnedTotal(state);
    if (budget <= refusal->budget && pinned >= refusal->pinnedBytes) return true;
    if (pinned + refusal->bytes <= budget) return false;
    const auto replaced = replacedWithin(state, refusal->base, refusal->bytes);
    if (replaced == 0) return true;
    const auto retired = pinned - budgetedLive(state);
    const bool credited = retireFreesAtOnce(true) || (importRetireCreditOn() && retired + replaced <= budget / 4);
    return !credited || pinned - std::min(pinned, replaced) + refusal->bytes > budget;
}

void restampRefusal(HostImports& state, const ImportRefusal& refusal, std::uint64_t budget) {
    const auto pinned = pinnedTotal(state);
    if (budget <= refusal.budget && pinned >= refusal.pinnedBytes) return;
    const auto found = state.refusals.find({refusal.base, refusal.bytes});
    if (found == state.refusals.end()) return;
    found->second.budget = budget;
    found->second.pinnedBytes = pinned;
}

void noteHotNeed(HostImports& state, std::pair<std::uint64_t, std::uint64_t> key) {
    if (key.second > HotRunMaxBytes || state.hotReady.count(key) != 0 || ImportHeat::HotReserve(state.fullBudget, hotTierBytes()) == 0) return;
    if (state.refusals.find(key) == state.refusals.end()) return;
    const auto now = GuestMemory::SteadyNanoseconds();
    auto found = state.hotNeeds.find(key);
    if (found == state.hotNeeds.end()) {
        if (state.hotNeeds.size() >= HotNeedsHeld) {
            for (auto it = state.hotNeeds.begin(); it != state.hotNeeds.end();) it = now - it->second.last > HotNeedSpanNs ? state.hotNeeds.erase(it) : std::next(it);
            if (state.hotNeeds.size() >= HotNeedsHeld) return;
        }
        found = state.hotNeeds.emplace(key, ImportHeat::HotNeeds{}).first;
    }
    const bool counted = found->second.count == 0 || now - found->second.last >= HotNeedGapNs;
    if (counted) ++state.hot.needs;
    if (!found->second.Need(now, HotNeedGapNs, HotNeedSpanNs, HotImportNeeds)) return;
    state.hotNeeds.erase(found);
    if (state.hotReady.size() >= HotNeedsHeld) {
        for (auto it = state.hotReady.begin(); it != state.hotReady.end();) it = state.refusals.count(*it) == 0 ? state.hotReady.erase(it) : std::next(it);
        if (state.hotReady.size() >= HotNeedsHeld) return;
    }
    state.hotReady.insert(key);
    ++state.hot.ready;
    state.growthDue = true;
}

// The import path met a remembered refusal that still holds: when copies made the run ready (noteHotNeed) and it fits
// under the whole budget beside what is pinned, forgets the refusal so the caller imports the run against the whole
// budget, reserve included. A ready run that doesn't fit stays ready (counted as no room) and keeps its refusal, so a
// full reserve isn't retried into. Leaves `refusal` dangling when it returns true.
bool promoteHot(HostImports& state, const ImportRefusal& refusal) {
    if (state.hotReady.empty()) return false;
    const std::pair key{refusal.base, refusal.bytes};
    const auto ready = state.hotReady.find(key);
    if (ready == state.hotReady.end()) return false;
    if (refusal.bytes > HotRunMaxBytes) {
        state.hotReady.erase(ready);
        return false;
    }
    if (pinnedTotal(state) + refusal.bytes > state.fullBudget) {
        ++state.hot.noRoom;
        return false;
    }
    state.hotReady.erase(ready);
    ++state.hot.promoted;
    state.hot.promotedBytes += refusal.bytes;
    state.refusals.erase(key);
    return true;
}

// A remembered refusal went away (its range was unmapped or remapped, or an import now covers it): drops the run's
// needs and its ready mark, so neither outlives the refusal they count against.
void forgetHot(HostImports& state, std::pair<std::uint64_t, std::uint64_t> key) {
    if (state.hotNeeds.empty() && state.hotReady.empty()) return;
    if (state.hotNeeds.erase(key) + state.hotReady.erase(key) != 0) ++state.hot.pruned;
}

// Marks the imports made while it lives as a promoted run's (see importRunAt).
struct HotAdmitScope {
    HostImports& state;
    explicit HotAdmitScope(HostImports& held) : state(held) { state.hotAdmit = true; }
    ~HotAdmitScope() { state.hotAdmit = false; }
    HotAdmitScope(const HotAdmitScope&) = delete;
    HotAdmitScope& operator=(const HotAdmitScope&) = delete;
};

struct RunBounds {
    std::size_t first = 0;
    std::size_t last = 0;
    bool found = false;
};

std::pair<std::size_t, std::size_t> walkRun(const GuestAllocations::Lease& lease, std::size_t index, std::uint64_t low, std::uint64_t high) {
    auto first = index;
    while (first > 0 && lease[first - 1]->address >= low && continuesRun(*lease[first - 1], *lease[first])) --first;
    auto last = index;
    while (last + 1 < lease.size() && lease[last + 1]->address + lease[last + 1]->bytes <= high && continuesRun(*lease[last], *lease[last + 1])) ++last;
    return {first, last};
}

std::pair<std::size_t, std::size_t> continuedRun(const GuestAllocations::Lease& lease, std::size_t index, std::uint64_t window, std::uint64_t low, std::uint64_t high) {
    static const bool memo = std::getenv("APS5_NO_RUN_MEMO") == nullptr;
    if (!memo) return walkRun(lease, index, low, high);
    struct Memo {
        std::weak_ptr<const GuestAllocations::RangeList> snapshot;
        std::size_t index = 0;
        std::uint64_t window = 0;
        std::uint64_t low = 0;
        std::pair<std::size_t, std::size_t> run;
    };
    struct MemoStorage {};
    auto& memos = HostThreadLocal<std::array<Memo, 1024>, MemoStorage>();
    const auto& snapshot = lease.Snapshot();
    const auto block = window != 0 ? low / window : 0;
    const auto slot = (reinterpret_cast<std::uintptr_t>(snapshot.get()) / 16u ^ index * 0x9e3779b1u ^ block * 0x85ebca6bu) % memos.size();
    auto& entry = memos[slot];
    if (!entry.snapshot.owner_before(snapshot) && !snapshot.owner_before(entry.snapshot) && entry.index == index && entry.window == window && entry.low == low) return entry.run;
    entry = Memo{snapshot, index, window, low, walkRun(lease, index, low, high)};
    return entry.run;
}

bool joinedWithin(const HostImports& state, std::uint64_t begin, std::uint64_t end) {
    auto it = state.imports.lower_bound(begin);
    if (it != state.imports.begin() && std::prev(it)->second.joined && std::prev(it)->first + std::prev(it)->second.bytes > begin) return true;
    for (; it != state.imports.end() && it->first < end; ++it) {
        if (it->second.joined) return true;
    }
    return false;
}

RunBounds importRunBounds(const GuestAllocations::Lease& lease, std::uint64_t address, std::uint64_t largest = std::numeric_limits<std::uint64_t>::max(), std::uint64_t budget = 0) {
    const auto index = leasedIndexContaining(lease, address);
    if (index == lease.size()) return {};
    const RunBounds single{index, index, true};
    const auto& containing = *lease[index];
    const auto& state = Imports();
    const auto window = importWindow.load(std::memory_order_relaxed);
    std::uint64_t low = 0;
    std::uint64_t high = std::numeric_limits<std::uint64_t>::max();
    if (window != 0) {
        low = address / window * window;
        high = low + window;
        if (containing.address < low || containing.address + containing.bytes > high) return single;
    }
    const auto [first, last] = continuedRun(lease, index, window, low, high);
    const auto skipped = [&](std::size_t from, std::size_t to) { return rememberedRun(state.failedBlocks, lease, from, to) != nullptr || stillRefused(state, rememberedRun(state.refusals, lease, from, to), budget); };
    if (window == 0) return first == last || lease[last]->address + lease[last]->bytes - lease[first]->address > largest || skipped(first, last) ? single : RunBounds{first, last, true};
    const auto bounding = [&](std::size_t from, std::size_t to, std::uint64_t value, bool start) {
        const auto found = std::lower_bound(lease.begin() + static_cast<std::ptrdiff_t>(from), lease.begin() + static_cast<std::ptrdiff_t>(to) + 1, value, [start](const auto& range, std::uint64_t wanted) { return (start ? range->address : range->address + range->bytes) < wanted; });
        const auto position = static_cast<std::size_t>(found - lease.begin());
        return position <= to && (start ? (*found)->address : (*found)->address + (*found)->bytes) == value ? position : lease.size();
    };
    for (auto size = window; size >= containing.bytes; size /= 2) {
        if (size > largest) continue;
        const auto blockLow = address / size * size;
        const auto blockHigh = blockLow + size;
        if (containing.address < blockLow || containing.address + containing.bytes > blockHigh) break;
        if (blockLow < lease[first]->address || blockHigh > lease[last]->address + lease[last]->bytes) continue;
        const auto blockFirst = bounding(first, index, blockLow, true);
        const auto blockLast = bounding(index, last, blockHigh, false);
        if (blockFirst == lease.size() || blockLast == lease.size()) continue;
        if (blockFirst == blockLast) break;
        if (skipped(blockFirst, blockLast) || joinedWithin(state, blockLow, blockHigh)) continue;
        return {blockFirst, blockLast, true};
    }
    return single;
}

ImportRun importRun(const GuestAllocations::Lease& lease, std::uint64_t address, std::uint64_t largest = std::numeric_limits<std::uint64_t>::max(), std::uint64_t budget = 0) {
    const auto bounds = importRunBounds(lease, address, largest, budget);
    return bounds.found ? leasedRun(lease, bounds.first, bounds.last) : ImportRun{};
}

template<typename Entry>
bool sameRun(const Entry& entry, const GuestAllocations::Lease& lease, const RunBounds& bounds) {
    if (!bounds.found || lease[bounds.first]->address != entry.base || lease[bounds.last]->address + lease[bounds.last]->bytes - entry.base != entry.bytes || bounds.last - bounds.first + 1 != entry.ranges.size()) return false;
    for (std::size_t index = 0; index < entry.ranges.size(); ++index) {
        if (entry.ranges[index].owner_before(lease[bounds.first + index]) || lease[bounds.first + index].owner_before(entry.ranges[index])) return false;
    }
    return true;
}

ImportRun exactRun(const GuestAllocations::Lease& lease, std::uint64_t base, std::uint64_t bytes) {
    const auto first = leasedIndexContaining(lease, base);
    if (first == lease.size() || lease[first]->address != base) return {};
    auto last = first;
    while (lease[last]->address + lease[last]->bytes < base + bytes) {
        if (last + 1 == lease.size() || !continuesRun(*lease[last], *lease[last + 1])) return {};
        ++last;
    }
    return lease[last]->address + lease[last]->bytes == base + bytes ? leasedRun(lease, first, last) : ImportRun{};
}

bool runCovers(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    const auto bounds = importRunBounds(lease, begin);
    return bounds.found && end <= lease[bounds.last]->address + lease[bounds.last]->bytes;
}

ImportRun crossedRun(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    auto last = leasedIndexContaining(lease, begin);
    if (last == lease.size()) return {};
    const auto first = last;
    while (lease[last]->address + lease[last]->bytes < end) {
        if (last + 1 == lease.size() || !continuesRun(*lease[last], *lease[last + 1])) return {};
        ++last;
    }
    if (first == last) return {};
    ImportRun run{lease[first]->address, lease[last]->address + lease[last]->bytes - lease[first]->address, {}};
    run.ranges.assign(lease.begin() + static_cast<std::ptrdiff_t>(first), lease.begin() + static_cast<std::ptrdiff_t>(last) + 1);
    return run;
}

ImportRun joinedRun(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end, bool straddling = false) {
    const auto window = importWindow.load(std::memory_order_relaxed);
    if (window == 0) return {};
    auto run = crossedRun(lease, begin, end);
    if (run.ranges.empty()) return run;
    if (std::all_of(run.ranges.begin(), run.ranges.end(), [window](const auto& range) { return range->bytes > window; })) return run;
    if (begin == run.base) return run;
    if (run.ranges.front()->bytes > window && run.bytes - run.ranges.front()->bytes <= window) return run;
    if (straddling && run.ranges.front()->bytes <= window && run.bytes <= end - begin + 2 * window) return run;
    return {};
}

bool joinedCovers(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    return !crossedRun(lease, begin, end).ranges.empty();
}

template<typename Entry>
bool sameRun(const Entry& entry, const ImportRun& run) {
    if (run.base != entry.base || run.bytes != entry.bytes || run.ranges.size() != entry.ranges.size()) return false;
    for (std::size_t index = 0; index < run.ranges.size(); ++index) {
        if (entry.ranges[index].owner_before(run.ranges[index]) || run.ranges[index].owner_before(entry.ranges[index])) return false;
    }
    return true;
}

bool wouldRetireImport(const HostImports& state, const ImportRun& run) {
    if (run.ranges.empty()) return false;
    const auto next = state.imports.lower_bound(run.base);
    if (next != state.imports.end()) {
        if (next->first == run.base && sameRun(next->second, run)) return false;
        if (next->first < run.base + run.bytes) return true;
    }
    if (next == state.imports.begin()) return false;
    const auto& previous = std::prev(next)->second;
    return previous.base + previous.bytes > run.base;
}

bool sameRange(const ImportFailure& entry, const GuestAllocations::Lease& lease, std::uint64_t budget = 0) {
    const auto current = entry.ranges.size() == 1 ? leasedRangeOwner(lease, entry.base, entry.base + entry.bytes) : nullptr;
    if (current != nullptr && entry.bytes < current->bytes) return !entry.ranges.front().owner_before(current) && !current.owner_before(entry.ranges.front());
    return sameRun(entry, lease, importRunBounds(lease, entry.base, std::numeric_limits<std::uint64_t>::max(), budget));
}

bool sameRange(const HostImport& entry, const GuestAllocations::Lease& lease) {
    return std::all_of(entry.ranges.begin(), entry.ranges.end(), [&](const auto& range) {
        const auto current = leasedRangeOwner(lease, range->address);
        return current != nullptr && !range.owner_before(current) && !current.owner_before(range);
    });
}

bool stillRegistered(const HostImport& entry) {
    return std::all_of(entry.ranges.begin(), entry.ranges.end(), [](const auto& range) { return GuestAllocations::GuestAllocationsPinReadable_nid_no_patch(range->address, range->bytes) == range; });
}

std::uint64_t effectiveUse(const HostImports& state, const HostImport& entry) {
    if (entry.spaceSerial == 0) return entry.lastUse;
    const auto found = state.spaceUses.find(entry.spaceSerial);
    return found == state.spaceUses.end() ? entry.lastUse : std::max(entry.lastUse, found->second);
}

bool pointerHeld(const HostImports& state, const HostImport& entry) {
    return effectiveUse(state, entry) >= state.buildFloor;
}

constexpr std::uint64_t ProtectedUses = 256;

bool mirrorsEnabled();

bool mirrorStandsIn(const HostImport& entry) {
    return mirrorsEnabled() && !entry.joined && entry.ranges.size() == 1 && entry.range != nullptr && entry.range->releasable && GuestMemory::Watched(entry.range->address, entry.range->bytes);
}

bool hasFrameHistory(const HostImports& state) {
    return state.previousFrameFloor != 0;
}

bool evictable(const HostImports& state, const HostImport& entry) {
    if (pointerHeld(state, entry)) return false;
    if (state.lastResort) return true;
    if (state.mirrorsYield && mirrorStandsIn(entry)) return true;
    if (!hasFrameHistory(state)) return effectiveUse(state, entry) + ProtectedUses < state.useCounter;
    return effectiveUse(state, entry) < state.previousFrameFloor;
}

struct MirrorsYield {
    HostImports& state;
    std::uint64_t floor;
    MirrorsYield(HostImports& state, std::uint64_t buildFloor) : state(state), floor(state.buildFloor) {
        state.mirrorsYield = true;
        state.buildFloor = buildFloor;
    }
    ~MirrorsYield() {
        state.mirrorsYield = false;
        state.buildFloor = floor;
    }
    MirrorsYield(const MirrorsYield&) = delete;
    MirrorsYield& operator=(const MirrorsYield&) = delete;
};

struct LastResort {
    HostImports& state;
    explicit LastResort(HostImports& state) : state(state) {
        state.lastResort = true;
    }
    ~LastResort() {
        state.lastResort = false;
    }
    LastResort(const LastResort&) = delete;
    LastResort& operator=(const LastResort&) = delete;
};

std::atomic<std::uint64_t> lastResortImports{0};
std::atomic<std::uint64_t> addressCopyOverflows{0};

bool evictingRefusalCurrent(const HostImports& state, const EvictingRefusal& refusal, std::uint64_t budget) {
    return !state.lastResort && refusal.epoch == state.epoch && refusal.frames == state.framesEnded && refusal.pinnedBytes == pinnedTotal(state) && refusal.immediate == retireFreesAtOnce(true) && budget <= refusal.budget && refusal.window == importWindow.load(std::memory_order_relaxed) && state.useCounter < refusal.ready && (state.buildFloor <= refusal.floor || state.useCounter < refusal.readyHeld);
}

void noteRetiredUnwatched(std::vector<std::pair<std::uint64_t, std::uint64_t>>& spans, const HostImport& entry, const GuestAllocations::Lease& lease) {
    if (!entry.unwatched) return;
    for (const auto& range : entry.ranges) {
        if (leasedRangeOwner(lease, range->address) != range) continue;
        const auto begin = std::max(range->address, entry.base);
        const auto end = std::min(range->address + range->bytes, entry.base + entry.bytes);
        if (begin < end) spans.emplace_back(begin, end);
    }
}

void rewatchRetired(const HostImports& state, std::vector<std::pair<std::uint64_t, std::uint64_t>> spans) {
    std::erase_if(spans, [&](const auto& span) {
        auto it = state.imports.upper_bound(span.first);
        if (it != state.imports.begin()) --it;
        for (; it != state.imports.end() && it->first < span.second; ++it) {
            if (it->second.unwatched && span.first < it->first + it->second.bytes) return true;
        }
        const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> one{{span}};
        if (StorageTexture::AnyLiveOverlaps(one)) return true;
        const auto first = span.first & ~(writeWatchBlockBytes - 1);
        const auto stop = (span.second + writeWatchBlockBytes - 1) & ~(writeWatchBlockBytes - 1);
        return DepthSurfacePendingResultsOverlap(first, stop - first);
    });
    if (!spans.empty()) GuestMemory::Rewatch(spans);
}

std::uint64_t retireLeastRecent(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t wanted, std::uint64_t begin, std::uint64_t end) {
    std::uint64_t freed = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    while (freed < wanted) {
        auto oldest = state.imports.end();
        for (auto it = state.imports.begin(); it != state.imports.end(); ++it) {
            if (it->second.label || (it->second.base + it->second.bytes > begin && it->second.base < end)) continue;
            if (evictable(state, it->second) && (oldest == state.imports.end() || effectiveUse(state, it->second) < effectiveUse(state, oldest->second))) oldest = it;
        }
        if (oldest == state.imports.end()) break;
        freed += oldest->second.pinnedBytes;
        noteRetiredUnwatched(unwatched, oldest->second, lease);
        countRetire(RetireCause::Budget, oldest->second);
        retireImport(context.device, state, oldest, lease);
    }
    rewatchRetired(state, std::move(unwatched));
    return freed;
}

constexpr std::size_t UseMarkLimit = 1024;
std::atomic<std::chrono::steady_clock::rep> idleOverride{0};

std::chrono::steady_clock::duration importIdle() {
    if (const auto set = idleOverride.load(std::memory_order_relaxed); set != 0) return std::chrono::steady_clock::duration(set);
    static const auto configured = [] {
        const char* value = std::getenv("APS5_HOST_IMPORT_IDLE_MS");
        return std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::milliseconds(value != nullptr ? std::strtoull(value, nullptr, 10) : 0u));
    }();
    return configured;
}

void markUses(HostImports& state, std::chrono::steady_clock::time_point now) {
    const auto keep = std::max<std::chrono::steady_clock::duration>(std::chrono::minutes(1), importIdle()) + std::chrono::seconds(1);
    const auto every = std::max<std::chrono::steady_clock::duration>(std::chrono::milliseconds(1), keep / UseMarkLimit);
    if (!state.useMarks.empty() && now - state.useMarks.back().at < every) return;
    state.useMarks.push_back({now, state.useCounter});
    while (state.useMarks.size() > 1 && (now - state.useMarks[1].at >= keep || state.useMarks.size() > 2 * UseMarkLimit)) state.useMarks.pop_front();
}

std::uint64_t usedBy(const HostImports& state, std::chrono::steady_clock::time_point at) {
    std::uint64_t counter = 0;
    for (const auto& mark : state.useMarks) {
        if (mark.at > at) break;
        counter = mark.counter;
    }
    return counter;
}

bool idleSweepDue(HostImports& state) {
    const auto idle = importIdle();
    if (idle <= std::chrono::steady_clock::duration::zero() || !GuestMemory::GpuMutex().HeldByThisThread()) return false;
    const auto now = std::chrono::steady_clock::now();
    markUses(state, now);
    return now - state.idleSweptAt >= std::clamp<std::chrono::steady_clock::duration>(idle / 4, std::chrono::milliseconds(1), std::chrono::seconds(1));
}

void retireIdleImports(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    const auto now = std::chrono::steady_clock::now();
    state.idleSweptAt = now;
    const auto cutoff = usedBy(state, now - importIdle());
    if (cutoff == 0) return;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    for (auto it = state.imports.begin(); it != state.imports.end();) {
        const auto& entry = it->second;
        if (entry.label || (entry.base < end && begin < entry.base + entry.bytes) || effectiveUse(state, entry) > cutoff || !evictable(state, entry)) {
            ++it;
            continue;
        }
        const auto next = std::next(it);
        ++state.idleReleased;
        state.idleReleasedBytes += entry.pinnedBytes;
        noteRetiredUnwatched(unwatched, entry, lease);
        retireImport(context.device, state, it, lease);
        it = next;
    }
    rewatchRetired(state, std::move(unwatched));
}

std::uint64_t queryPhysicalMemoryBytes() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? status.ullTotalPhys : 0;
#else
    const auto pages = sysconf(_SC_PHYS_PAGES);
    const auto pageSize = sysconf(_SC_PAGESIZE);
    return pages > 0 && pageSize > 0 ? static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(pageSize) : 0;
#endif
}

std::uint64_t physicalMemoryBytes() {
    static const std::uint64_t bytes = queryPhysicalMemoryBytes();
    return bytes;
}

std::uint64_t queryFreePhysicalBytes() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? status.ullAvailPhys : 0;
#elif defined(__APPLE__)
    return 0;
#else
    std::FILE* file = std::fopen("/proc/meminfo", "r");
    if (file == nullptr) return 0;
    char line[128];
    unsigned long long kib = 0;
    while (std::fgets(line, sizeof(line), file) != nullptr && std::sscanf(line, "MemAvailable: %llu kB", &kib) != 1) {
    }
    std::fclose(file);
    return static_cast<std::uint64_t>(kib) << 10u;
#endif
}

std::atomic<std::uint64_t> budgetOverride{0};
std::atomic<std::uint64_t> addressCopyLimitOverride{0};

std::uint64_t addressCopyLimit() {
    static const std::uint64_t configured = [] {
        const char* value = std::getenv("APS5_ADDRESS_COPY_MAX_MIB");
        return (value ? std::strtoull(value, nullptr, 10) : 64ull) << 20u;
    }();
    const auto limit = addressCopyLimitOverride.load(std::memory_order_relaxed);
    return limit != 0 ? limit : configured;
}

constexpr unsigned AddressCopyEpochShift = 48;
constexpr std::uint64_t AddressCopyEpochMask = 0xffff;
constexpr std::uint64_t AddressCopyLargestMask = (std::uint64_t{1} << AddressCopyEpochShift) - 1;
std::atomic<std::uint64_t> addressCopyEpoch{0};

struct AddressCopyRegistry {
    std::mutex mutex;
    std::deque<AddressCopyCounters> counters;
    std::vector<AddressCopyCounters*> unused;
};

AddressCopyRegistry& addressCopyRegistry() {
    static auto* registry = new AddressCopyRegistry;
    return *registry;
}

struct AddressCopyLease {
    AddressCopyCounters* counters = nullptr;
    ~AddressCopyLease() {
        if (counters == nullptr) return;
        auto& registry = addressCopyRegistry();
        std::lock_guard lock(registry.mutex);
        registry.unused.push_back(counters);
    }
};

// Pinned imports count against the driver's system memory heap, which imports, type-3 mirrors, buffers and textures
// placed in host memory share; past it ordinary host allocations fail. The budget is APS5_HOST_IMPORT_MIB, else
// HostImportBudget.
std::uint64_t configuredBudget() {
    if (const auto set = budgetOverride.load(std::memory_order_relaxed); set != 0) return set;
    static const std::uint64_t configured = []() -> std::uint64_t {
        const char* value = std::getenv("APS5_HOST_IMPORT_MIB");
        return value != nullptr ? std::strtoull(value, nullptr, 10) << 20u : 0u;
    }();
    return configured;
}

std::uint64_t importBudget(const Context& context) {
    if (const auto configured = configuredBudget(); configured != 0) return configured;
    return HostImportBudget(context.memory, physicalMemoryBytes());
}

std::optional<std::uint32_t> hostHeapIndex(const VkPhysicalDeviceMemoryProperties& memory) {
    std::optional<std::uint32_t> heap;
    for (std::uint32_t index = 0; index < memory.memoryHeapCount; ++index) {
        if ((memory.memoryHeaps[index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0 && (!heap || memory.memoryHeaps[index].size > memory.memoryHeaps[*heap].size)) heap = index;
    }
    if (heap) return heap;
    constexpr VkMemoryPropertyFlags shared = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (std::uint32_t index = 0; index < std::min<std::uint32_t>(memory.memoryTypeCount, VK_MAX_MEMORY_TYPES); ++index) {
        const auto candidate = memory.memoryTypes[index].heapIndex;
        if ((memory.memoryTypes[index].propertyFlags & shared) == shared && candidate < memory.memoryHeapCount && (!heap || memory.memoryHeaps[candidate].size > memory.memoryHeaps[*heap].size)) heap = candidate;
    }
    return heap;
}

constexpr std::uint32_t RoomFailureReserve = 64;

bool followsRoom(const HostImports& state) {
    return state.roomFailed && !state.allocationFailed && !RuntimeSwitches::Set(RuntimeSwitch::NoImportRoomFailure);
}

std::uint64_t importCeiling(const HostImports& state) {
    const auto room = state.roomFailed && !followsRoom(state) ? state.roomCeiling : 0;
    return state.ceiling != 0 && room != 0 ? std::min(state.ceiling, room) : std::max(state.ceiling, room);
}

std::atomic<bool> forceRoomFailureNext{false};

bool forcedRoomFailureDue() {
    if (forceRoomFailureNext.exchange(false, std::memory_order_relaxed)) return true;
    static const double seconds = [] {
        const char* value = std::getenv("APS5_FORCE_IMPORT_ROOM_FAILURE");
        return value != nullptr ? std::strtod(value, nullptr) : -1.0;
    }();
    if (seconds < 0) return false;
    static const auto start = std::chrono::steady_clock::now();
    static bool fired = false;
    if (fired || std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) return false;
    fired = true;
    return true;
}

std::optional<std::uint64_t> reportedRoom(const HostImports& state) {
    if (state.reportedHeapBudget == 0) return std::nullopt;
    const auto room = state.reportedHeapBudget > state.reportedHeapUsage ? state.reportedHeapBudget - state.reportedHeapUsage : 0;
    const auto since = importedTotal(state) > state.reportedImported ? importedTotal(state) - state.reportedImported : 0;
    return room > since ? room - since : 0;
}

void noteRoomFailure(HostImports& state, std::uint64_t base, std::uint64_t bytes, std::uint64_t room, std::uint64_t live, std::uint64_t budget, bool forced) {
    if (!state.roomFailed && live + bytes + budget / 8 >= budget) state.roomCeiling = std::max<std::uint64_t>(pinnedTotal(state), 1);
    state.roomFailed = true;
    state.reportedAt = {};
    const auto count = ++state.roomFailures;
    if (!forced && count > 4 && (count & (count - 1)) != 0) return;
    std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx (%.1f MiB) %s with the host heap reporting %llu MiB of room (budget %llu MiB, usage %llu MiB): that run stays refused, and imports continue up to the report less a 64th of the heap, with no ceiling%s (#%llu)\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), bytes / 1048576.0, forced ? "was made to fail as out of memory by APS5_FORCE_IMPORT_ROOM_FAILURE" : "ran out of memory", static_cast<unsigned long long>(room >> 20u), static_cast<unsigned long long>(state.reportedHeapBudget >> 20u), static_cast<unsigned long long>(state.reportedHeapUsage >> 20u), state.roomCeiling != 0 ? "; while APS5_NO_IMPORT_ROOM_FAILURE is set, an eighth is held back and the ceiling is the pinned bytes" : "; while APS5_NO_IMPORT_ROOM_FAILURE is set, an eighth is held back", static_cast<unsigned long long>(count));
}

void noteReportedBudget(HostImports& state, std::uint64_t configured, bool set, std::uint64_t reported) {
    if (reported >= configured || state.reportedHeapBudget == 0) return;
    const std::uint8_t stage = !set && (state.allocationFailed || (state.roomFailed && !followsRoom(state))) ? 3 : !set && state.roomFailed ? 2 : 1;
    if (state.reportNoted >= stage) return;
    state.reportNoted = stage;
    const char* outcome = set ? "the setting stays, as the report never lowers it" : stage == 3 ? "imports are held to it since an import's vkAllocateMemory failed" : stage == 2 ? "imports are held to it, keeping a 64th of the heap free, since an import larger than the heap's room failed" : "the default stays until an import's vkAllocateMemory fails";
    std::fprintf(stderr, "[gpu] host import budget: host heap %u reports a VK_EXT_memory_budget budget of %llu MiB and a usage of %llu MiB with %llu MiB of imports live, which leaves imports %llu MiB of the %llu MiB %s; %s\n", state.reportedHeap, static_cast<unsigned long long>(state.reportedHeapBudget >> 20u), static_cast<unsigned long long>(state.reportedHeapUsage >> 20u), static_cast<unsigned long long>(state.liveBytes >> 20u), static_cast<unsigned long long>(reported >> 20u), static_cast<unsigned long long>(configured >> 20u), set ? "APS5_HOST_IMPORT_MIB sets" : "of the default", outcome);
}

std::uint64_t followFreeMemory(HostImports& state) {
    const auto now = std::chrono::steady_clock::now();
    if (state.freeReadAt != std::chrono::steady_clock::time_point{} && now - state.freeReadAt < std::chrono::seconds(1)) return state.freeLine;
    state.freeReadAt = now;
    state.freeBytes = queryFreePhysicalBytes();
    const auto line = HostImportFreeMemoryLine(pinnedTotal(state), state.freeBytes, physicalMemoryBytes(), state.freeLine, now - state.freeMovedAt >= std::chrono::seconds(10));
    if (line != state.freeLine) {
        state.freeLine = line;
        state.freeMovedAt = now;
    }
    return line;
}

std::uint64_t effectiveBudget(const Context& context, HostImports& state) {
    ++state.budgetChecks;
    const auto configured = importBudget(context);
    const bool set = configuredBudget() != 0;
    auto reported = std::numeric_limits<std::uint64_t>::max();
    if (context.memoryProperties2 != nullptr && context.physical != VK_NULL_HANDLE) {
        const auto now = std::chrono::steady_clock::now();
        if (state.reportedDevice != context.physical || now - state.reportedAt >= std::chrono::seconds(1)) {
            const auto report = context.ReportedBudget();
            state.reportedImported = importedTotal(state);
            state.reportedBudget = HostImportBudgetFor(context.memory, &report, std::numeric_limits<std::uint64_t>::max(), state.reportedImported);
            state.reportedRoomBudget = HostImportBudgetFor(context.memory, &report, std::numeric_limits<std::uint64_t>::max(), state.reportedImported, RoomFailureReserve);
            const auto heap = hostHeapIndex(context.memory);
            state.reportedHeap = heap.value_or(0);
            state.reportedHeapBudget = heap ? report.heapBudget[*heap] : 0;
            state.reportedHeapUsage = heap ? report.heapUsage[*heap] : 0;
            state.reportedDevice = context.physical;
            state.reportedAt = now;
        }
        reported = followsRoom(state) ? state.reportedRoomBudget : state.reportedBudget;
    }
    noteReportedBudget(state, configured, set, reported);
    const auto unbounded = HostImportBudgetWith(configured, set, reported, state.allocationFailed || state.roomFailed, importCeiling(state));
    const auto budget = budgetOverride.load(std::memory_order_relaxed) != 0 ? unbounded : std::min(unbounded, followFreeMemory(state));
    state.freeBinds = budget < unbounded;
    if (state.freeBinds && !state.freeNoted) {
        state.freeNoted = true;
        std::fprintf(stderr, "[gpu] host import budget: %llu MiB of physical memory free with %llu MiB of imports pinned, so imports stop at %llu MiB instead of %llu MiB to keep memory free; the line follows free memory from here on\n", static_cast<unsigned long long>(state.freeBytes >> 20u), static_cast<unsigned long long>(pinnedTotal(state) >> 20u), static_cast<unsigned long long>(budget >> 20u), static_cast<unsigned long long>(unbounded >> 20u));
    }
    // Normal imports stop at the reserve's line; importRunAt lets a promoted run fill up to fullBudget.
    const auto normalLine = budget - ImportHeat::HotReserve(budget, hotTierBytes());
    // Owed runs were refused against the normal line, so only a higher normal line is growth: the
    // reserve sitting above it is not room they can use, and comparing the whole budget would
    // rebuild every address space on every build while the reserve is set.
    if (normalLine > state.growthFloor) state.growthDue = true;
    state.fullBudget = budget;
    return normalLine;
}

std::string budgetSource(const Context& context, const HostImports& state, std::uint64_t budget) {
    const auto configured = importBudget(context);
    budget = std::max(budget, state.fullBudget);
    const char* source = state.freeBinds ? "free physical memory" : importCeiling(state) != 0 && budget == importCeiling(state) ? "lowered after vkAllocateMemory failed" : budget < configured ? (followsRoom(state) ? "the host heap's VK_EXT_memory_budget report, a 64th held back" : "the host heap's VK_EXT_memory_budget report") : configuredBudget() != 0 ? "APS5_HOST_IMPORT_MIB" : "the default";
    std::string text = source;
    char detail[128];
    if (state.reportedHeapBudget != 0) {
        std::snprintf(detail, sizeof(detail), "; host heap %u reports a budget of %llu MiB and a usage of %llu MiB", state.reportedHeap, static_cast<unsigned long long>(state.reportedHeapBudget >> 20u), static_cast<unsigned long long>(state.reportedHeapUsage >> 20u));
        text += detail;
    }
    if (state.freeBytes != 0) {
        std::snprintf(detail, sizeof(detail), "; %llu MiB of physical memory free", static_cast<unsigned long long>(state.freeBytes >> 20u));
        text += detail;
    }
    return text;
}

constexpr std::uint64_t LabelImportWindow = 64ull << 10u;
constexpr std::uint64_t LabelImportLimit = 16ull << 20u;
std::atomic<std::uint64_t> rangeImportWindow{64ull << 20u};
std::atomic<std::uint64_t> importMaxBytes{0};

// The import of an access to a registered range larger than the range window: the cells the access touches, grown to
// the union of the range's imports it overlaps, so accesses across neighbouring cell edges share one import instead of
// replacing each other's.
std::optional<std::pair<std::uint64_t, std::uint64_t>> importWindowBounds(const GuestAllocations::Range& range, std::uint64_t begin, std::uint64_t end, std::uint64_t alignment, std::uint64_t window = rangeImportWindow.load(std::memory_order_relaxed)) {
    if (window == 0 || alignment == 0 || window % alignment != 0 || range.bytes <= window || begin < range.address || end > range.address + range.bytes || end <= begin) return std::nullopt;
    const auto lastCell = range.bytes / window - 1;
    const auto cell = [&](std::uint64_t address) { return std::min((address - range.address) / window, lastCell); };
    const auto windowBegin = range.address + cell(begin) * window;
    const auto endCell = cell(end - 1);
    const auto windowEnd = endCell == lastCell ? range.address + range.bytes : range.address + (endCell + 1) * window;
    if (windowBegin % alignment != 0 || (windowEnd - windowBegin) % alignment != 0) return std::nullopt;
    return std::pair{windowBegin, windowEnd};
}

bool importsInPieces(const Context& context, const GuestAllocations::Range& range) {
    const auto window = rangeImportWindow.load(std::memory_order_relaxed);
    const auto alignment = context.hostImportAlignment;
    return range.releasable && GuestMemory::Watched(range.address, range.bytes) && window != 0 && alignment != 0 && window % alignment == 0 && range.address % alignment == 0 && range.bytes > window;
}

std::optional<std::uint64_t> pieceEnd(const GuestAllocations::Range& range, std::uint64_t cursor, std::uint64_t room, std::uint64_t alignment) {
    const auto window = rangeImportWindow.load(std::memory_order_relaxed);
    if (room < window) return std::nullopt;
    auto wanted = cursor + std::min(range.address + range.bytes - cursor, window);
    if (const auto bounds = importWindowBounds(range, cursor, wanted, alignment); bounds && bounds->second - bounds->first > room) {
        wanted = range.address + (range.bytes / window - 1) * window;
        if (wanted <= cursor) return std::nullopt;
    }
    return wanted;
}

ImportRun windowRun(const HostImports& state, ImportRun run, std::uint64_t begin, std::uint64_t end, std::uint64_t alignment, std::uint64_t window = rangeImportWindow.load(std::memory_order_relaxed)) {
    if (run.ranges.size() != 1) return run;
    const auto& range = *run.ranges.front();
    const auto bounds = importWindowBounds(range, begin, end, alignment, window);
    if (!bounds) return run;
    auto [windowBegin, windowEnd] = *bounds;
    for (bool grown = true; grown;) {
        grown = false;
        auto it = state.imports.upper_bound(windowBegin);
        if (it != state.imports.begin()) --it;
        for (; it != state.imports.end() && it->first < windowEnd; ++it) {
            const auto importEnd = it->second.base + it->second.bytes;
            if (importEnd <= windowBegin || it->second.base < range.address || importEnd > range.address + range.bytes) continue;
            if (it->second.base < windowBegin || importEnd > windowEnd) grown = true;
            windowBegin = std::min(windowBegin, it->second.base);
            windowEnd = std::max(windowEnd, importEnd);
        }
    }
    if (windowBegin % alignment != 0 || (windowEnd - windowBegin) % alignment != 0) return run;
    const auto committed = GuestMemory::DescribeCommitted(windowBegin, windowEnd - windowBegin);
    if (!committed.whole) {
        const auto part = std::find_if(committed.ranges.begin(), committed.ranges.end(), [&](const auto& span) { return span.first <= begin && span.second >= end; });
        if (part == committed.ranges.end()) return run;
        const auto clippedBegin = part->first + (alignment - part->first % alignment) % alignment;
        const auto clippedEnd = part->second - part->second % alignment;
        if (clippedBegin > begin || clippedEnd < end) return run;
        auto it = state.imports.upper_bound(clippedBegin);
        if (it != state.imports.begin()) --it;
        for (; it != state.imports.end() && it->first < clippedEnd; ++it) {
            const auto importEnd = it->second.base + it->second.bytes;
            if (importEnd > clippedBegin && (it->second.base < clippedBegin || importEnd > clippedEnd)) return run;
        }
        windowBegin = clippedBegin;
        windowEnd = clippedEnd;
    }
    run.base = windowBegin;
    run.bytes = windowEnd - windowBegin;
    return run;
}

const HostImport* peekImport(const HostImports& state, std::uint64_t begin, std::uint64_t end);
const HostImport* findImport(HostImports& state, std::uint64_t begin, std::uint64_t end);
const HostImport* importRunAt(const Context& context, HostImports& state, ImportRun run, bool joined, std::uint64_t address, const GuestAllocations::Lease& lease, std::uint64_t end, bool evict, ImportRequester requester);

std::optional<std::pair<std::uint64_t, std::uint64_t>> desiredRun(const GuestAllocations::Lease& lease, std::uint64_t address, std::uint64_t alignment) {
    const auto limit = importMaxBytes.load(std::memory_order_relaxed);
    const auto bounds = importRunBounds(lease, address, limit != 0 ? limit : std::numeric_limits<std::uint64_t>::max());
    if (!bounds.found || bounds.first == bounds.last) return std::nullopt;
    const auto begin = lease[bounds.first]->address;
    const auto end = lease[bounds.last]->address + lease[bounds.last]->bytes;
    if (alignment == 0 || begin % alignment != 0 || (end - begin) % alignment != 0) return std::nullopt;
    return std::pair{begin, end};
}

std::map<std::uint64_t, GrowthRun>::iterator growthAt(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    auto it = state.growth.lower_bound(begin);
    if (it != state.growth.begin() && std::prev(it)->second.end > begin) --it;
    while (it != state.growth.end() && it->first < end) {
        if (it->first == begin && it->second.end == end) return it;
        it = state.growth.erase(it);
    }
    return state.growth.emplace_hint(it, begin, GrowthRun{end});
}

void oweGrowth(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t base, std::uint64_t bytes, GrowthBlock blocked, std::uint64_t budget) {
    const auto desired = desiredRun(lease, base, context.hostImportAlignment);
    if (!desired || desired->first != base || desired->second != base + bytes) return;
    auto& run = growthAt(state, base, base + bytes)->second;
    run.blocked = blocked;
    run.budget = budget;
    run.pinnedBytes = pinnedTotal(state);
    if (blocked == GrowthBlock::Budget) state.growthFloor = std::min(state.growthFloor, budget);
}

void resetGrowthFloor(HostImports& state) {
    state.growthFloor = std::numeric_limits<std::uint64_t>::max();
    for (const auto& [begin, run] : state.growth) {
        if (run.blocked == GrowthBlock::Budget) state.growthFloor = std::min(state.growthFloor, run.budget);
    }
}

bool releaseMadeRoom(const Context& context, HostImports& state, const GuestAllocations::Lease& lease) {
    if (state.growthFloor == std::numeric_limits<std::uint64_t>::max() || !retiredPinnedReleased.exchange(false, std::memory_order_acq_rel)) return false;
    const auto budget = effectiveBudget(context, state);
    if (state.growthDue) return true;
    const auto pinned = pinnedTotal(state);
    const bool freed = retireFreesAtOnce(true);
    const auto allowance = !freed && importRetireCredit.load(std::memory_order_relaxed) ? budget / 4 : 0;
    const auto retired = pinned - budgetedLive(state);
    const auto fits = [&](std::uint64_t base, std::uint64_t bytes) {
        const auto replaced = replacedWithin(state, base, bytes);
        const bool immediate = freed || (allowance != 0 && retired + replaced <= allowance);
        return pinned - (immediate ? std::min(pinned, replaced) : 0) + bytes <= budget;
    };
    const auto alignment = context.hostImportAlignment;
    const auto limit = importMaxBytes.load(std::memory_order_relaxed);
    const auto importable = [&](const ImportRun& run) {
        if (alignment == 0 || run.base % alignment != 0 || run.bytes % alignment != 0 || (limit != 0 && run.bytes > limit)) return false;
        const auto failed = state.failed.find(run.base);
        return (failed == state.failed.end() || !sameRun(failed->second, run)) && fits(run.base, run.bytes);
    };
    const auto whole = [&](std::size_t index) {
        const auto& range = *lease[index];
        return range.HostReadable() && range.gpu && peekImport(state, range.address, range.address + range.bytes) == nullptr && importable(leasedRun(lease, index, index));
    };
    const auto pieceRoom = std::min(budget - std::min(budget, pinned), limit != 0 ? limit : std::numeric_limits<std::uint64_t>::max());
    const auto piece = [&](std::size_t index) {
        const auto& range = *lease[index];
        if (!range.HostReadable() || !range.gpu || !mirrorsEnabled() || !importsInPieces(context, range)) return false;
        const auto end = range.address + range.bytes;
        auto cursor = range.address;
        while (cursor < end) {
            const auto* previous = peekImport(state, cursor, cursor + 1);
            if (previous == nullptr || previous->base < range.address || previous->base + previous->bytes > end) break;
            cursor = previous->base + previous->bytes;
        }
        if (cursor >= end) return false;
        const auto wanted = pieceEnd(range, cursor, pieceRoom, alignment);
        if (!wanted || !importWindowBounds(range, cursor, *wanted, alignment)) return false;
        const auto run = windowRun(state, leasedRun(lease, index, index), cursor, *wanted, alignment);
        return run.base <= cursor && importable(run);
    };
    for (const auto& [begin, run] : state.growth) {
        if (run.blocked == GrowthBlock::Failed || (run.blocked == GrowthBlock::Budget && budget <= run.budget && pinned >= run.pinnedBytes)) continue;
        if (fits(begin, run.end - begin)) return true;
        for (auto index = leasedIndexContaining(lease, begin); index < lease.size() && lease[index]->address < run.end; ++index) {
            if (whole(index) || piece(index)) return true;
        }
    }
    Spaces().releasesWithoutRoom.fetch_add(1, std::memory_order_relaxed);
    return false;
}

void coverGrowth(HostImports& state, std::uint64_t base, std::uint64_t bytes) {
    const auto first = state.growth.lower_bound(base);
    auto last = first;
    while (last != state.growth.end() && last->second.end <= base + bytes) ++last;
    if (first == last) return;
    state.growth.erase(first, last);
    resetGrowthFloor(state);
}

// The bytes retireLeastRecent could free outside [begin, end). Before two frames have ended the imports age by lookups as they
// did before frames existed. After that readyHeld is 0 when an import a build still holds is already two frames old: it becomes
// evictable as soon as that build's floor rises, which ends a remembered refusal.
std::uint64_t evictableBytes(const HostImports& state, std::uint64_t begin, std::uint64_t end, std::uint64_t& ready, std::uint64_t& readyHeld) {
    std::uint64_t bytes = 0;
    for (const auto& [base, entry] : state.imports) {
        if (entry.label || (entry.base + entry.bytes > begin && entry.base < end)) continue;
        if (evictable(state, entry)) {
            bytes += entry.pinnedBytes;
            continue;
        }
        if (!hasFrameHistory(state)) {
            auto& horizon = pointerHeld(state, entry) ? readyHeld : ready;
            horizon = std::min(horizon, effectiveUse(state, entry) + ProtectedUses + 1);
        } else if (pointerHeld(state, entry) && effectiveUse(state, entry) < state.previousFrameFloor) readyHeld = 0;
    }
    return bytes;
}

struct ImportConstruction {
    ImportConstruction(const Context& context, std::uint64_t base, std::uint64_t bytes)
        : device(context.device), destroyBuffer(context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")), freeMemory(context.Function<PFN_vkFreeMemory>("vkFreeMemory")), entry{base, bytes, VK_NULL_HANDLE, VK_NULL_HANDLE, 0} {}
    ImportConstruction(const ImportConstruction&) = delete;
    ImportConstruction& operator=(const ImportConstruction&) = delete;
    ~ImportConstruction() {
        if (!armed) return;
        if (entry.buffer != VK_NULL_HANDLE) destroyBuffer(device, entry.buffer, nullptr);
        countImportFreed(entry);
        if (entry.memory != VK_NULL_HANDLE) MemoryAccounting::Free(freeMemory, device, entry.memory);
#ifdef _WIN32
        GuestArena::GuestArenaUnmapAlias_nid_postfix(entry.alias);
#endif
    }
    VkDevice device;
    PFN_vkDestroyBuffer destroyBuffer;
    PFN_vkFreeMemory freeMemory;
    HostImport entry;
    bool armed = true;
};

void ensurePinWaiter();

const HostImport* importAllocation(const Context& context, HostImports& state, std::uint64_t address, const GuestAllocations::Lease& lease, ImportRequester requester, std::uint64_t end = 0, bool evict = true, std::uint64_t largest = std::numeric_limits<std::uint64_t>::max()) {
    ensurePinWaiter();
#ifdef _WIN32
    settleUnwatchedImports(context, state);
#endif
    const bool fresh = !importsStale(context, state);
    if (fresh && end != 0) {
        if (const auto* current = findImport(state, address, end)) return current;
    } else if (!fresh) {
        if (const auto* current = peekImport(state, address, address + 1); current != nullptr && current->joined && sameRange(*current, lease)) {
            current->lastUse = ++state.useCounter;
            noteImportUse(state, *current, address, end != 0 ? end : address);
            return current;
        }
    }
    const auto budget = evict ? 0 : effectiveBudget(context, state);
    const auto index = leasedIndexContaining(lease, address);
    const auto window = requester == ImportRequester::Label ? std::max<std::uint64_t>(LabelImportWindow, context.hostImportAlignment) : rangeImportWindow.load(std::memory_order_relaxed);
    const auto windowBounds = index != lease.size() && end != 0 ? importWindowBounds(*lease[index], address, end, context.hostImportAlignment, window) : std::nullopt;
    if (requester == ImportRequester::Label && !windowBounds) return nullptr;
    const bool complete = !windowBounds || (windowBounds->first == lease[index]->address && windowBounds->second == lease[index]->address + lease[index]->bytes);
    const ImportRefusal* rememberedRefusal = budget != 0 && index != lease.size() && complete ? rememberedRun(state.refusals, lease, index, index) : nullptr;
    const bool refusedStill = stillRefused(state, rememberedRefusal, budget);
    if (refusedStill) restampRefusal(state, *rememberedRefusal, budget);
    if (rememberedRefusal != nullptr && !refusedStill && importHeatProfiled()) ++state.headroom.retried;
    const bool blocked = refusedStill && findImport(state, address, address + 1) == nullptr;
    // Evicting refusals (importRunAt) are not promoted: far fewer of them are held than of these.
    const bool hot = blocked && promoteHot(state, *rememberedRefusal);
    if (blocked && !hot) {
        noteHeadroom(state, budget, rememberedRefusal->bytes, true);
        auto& counts = state.counts[static_cast<std::size_t>(requester)];
        ++counts.refused;
        counts.refusedBytes += lease[index]->bytes;
        ++counts.remembered;
        ++state.budgetRefusals;
        return nullptr;
    }
    const auto bounds = importRunBounds(lease, address, largest, budget);
    // Without an end the caller views the whole run through the import (AcquireRegistered): a window that holds the
    // first byte is shorter than that, so only an import of the whole run is a hit; a window is replaced below.
    if (fresh && end == 0) {
        if (const auto* current = findImport(state, address, bounds.found ? lease[bounds.last]->address + lease[bounds.last]->bytes : address + 1)) return current;
    }
    auto run = bounds.found ? leasedRun(lease, bounds.first, bounds.last) : ImportRun{};
    if (end != 0) run = windowRun(state, std::move(run), address, end, context.hostImportAlignment, window);
    if (run.ranges.empty()) return nullptr;
    // A window of a larger allocation is refused under the window's own key, which the whole-allocation lookup above
    // never meets, so copies can make it ready without it ever reaching promoteHot there: promote it here.
    const std::pair runKey{run.base, run.bytes};
    bool promoted = hot;
    if (!promoted && budget != 0 && !state.hotReady.empty() && state.hotReady.count(runKey) != 0) {
        if (const auto refused = state.refusals.find(runKey); refused == state.refusals.end()) {
            forgetHot(state, runKey);
        } else if (stillRefused(state, &refused->second, budget)) {
            promoted = promoteHot(state, refused->second);
            if (promoted) ++state.hot.windowed;
        }
    }
    if (!promoted) {
        const auto* entry = importRunAt(context, state, std::move(run), false, address, lease, end, evict, requester);
        if (entry != nullptr) forgetHot(state, runKey);
        return entry;
    }
    const HostImport* entry = nullptr;
    {
        const HotAdmitScope scope(state);
        entry = importRunAt(context, state, std::move(run), false, address, lease, end, evict, requester);
    }
    if (entry != nullptr) {
        ++state.hot.admitted;
        state.hot.admittedBytes += entry->bytes;
    } else {
        ++state.hot.refusedAgain;
    }
    return entry;
}

struct ImportPiece {
    std::uint64_t begin;
    std::uint64_t end;
    const HostImport* entry;
};

std::vector<ImportPiece> importPieces(const Context& context, HostImports& state, const GuestAllocations::Range& range, const GuestAllocations::Lease& lease) {
    const auto limit = importMaxBytes.load(std::memory_order_relaxed);
    const auto window = rangeImportWindow.load(std::memory_order_relaxed);
    const auto alignment = context.hostImportAlignment;
    if (limit < 2 * window || window == 0 || alignment == 0 || window % alignment != 0 || range.address % alignment != 0) return {};
    const auto step = (limit / window - 1) * window;
    const auto end = range.address + range.bytes;
    std::vector<ImportPiece> pieces;
    for (auto cursor = range.address; cursor < end;) {
        const auto wanted = end - cursor < step + window ? end : cursor + step;
        const auto* entry = importAllocation(context, state, cursor, lease, ImportRequester::Build, wanted, false);
        if (entry == nullptr || entry->base > cursor || entry->bytes > limit) return {};
        const auto to = std::min(end, entry->base + entry->bytes);
        if (to <= cursor) return {};
        pieces.push_back({cursor, to, entry});
        cursor = to;
    }
    return pieces;
}

#ifdef _WIN32
bool SplitsMixedImports() {
    static const bool splits = std::getenv("APS5_NO_MIXED_IMPORT_SPLIT") == nullptr;
    return splits;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> importKinds(const GuestAllocations::Range& range, std::uint64_t alignment) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> kinds;
    bool mapped = false;
    void* view = nullptr;
    const auto end = range.address + range.bytes;
    for (auto cursor = range.address; cursor < end;) {
        MEMORY_BASIC_INFORMATION info{};
        if (VirtualQuery(reinterpret_cast<const void*>(cursor), &info, sizeof(info)) == 0 || info.State != MEM_COMMIT) return {};
        const auto next = std::min(end, reinterpret_cast<std::uint64_t>(info.BaseAddress) + info.RegionSize);
        const bool shared = info.Type == MEM_MAPPED;
        if (!kinds.empty() && shared == mapped && (!shared || info.AllocationBase == view)) {
            kinds.back().second = next;
        } else {
            if (cursor % alignment != 0) return {};
            kinds.emplace_back(cursor, next);
        }
        mapped = shared;
        view = info.AllocationBase;
        cursor = next;
    }
    return kinds;
}

std::vector<ImportPiece> mixedImportPieces(const Context& context, HostImports& state, const std::shared_ptr<const GuestAllocations::Range>& range, const GuestAllocations::Lease& lease) {
    const auto alignment = context.hostImportAlignment;
    if (!SplitsMixedImports() || alignment == 0 || range->address % alignment != 0 || range->bytes % alignment != 0) return {};
    const auto kinds = importKinds(*range, alignment);
    if (kinds.size() < 2) return {};
    std::vector<ImportPiece> pieces;
    for (const auto& [begin, end] : kinds) {
        const auto* entry = importRunAt(context, state, ImportRun{begin, end - begin, {range}}, false, begin, lease, end, false, ImportRequester::Build);
        if (entry == nullptr || entry->base > begin || entry->base + entry->bytes < end) return {};
        pieces.push_back({begin, end, entry});
    }
    return pieces;
}
#endif

std::vector<ImportPiece> budgetedImportPieces(const Context& context, HostImports& state, const GuestAllocations::Range& range, const GuestAllocations::Lease& lease) {
    const auto alignment = context.hostImportAlignment;
    if (!importsInPieces(context, range)) return {};
    const auto end = range.address + range.bytes;
    std::vector<ImportPiece> pieces;
    for (auto cursor = range.address; cursor < end;) {
        const HostImport* entry = nullptr;
        if (const auto* previous = peekImport(state, cursor, cursor + 1); previous != nullptr && previous->base >= range.address && previous->base + previous->bytes <= end) {
            entry = importAllocation(context, state, cursor, lease, ImportRequester::Build, std::min(end, previous->base + previous->bytes), false);
        }
        if (entry == nullptr) {
            const auto budget = effectiveBudget(context, state);
            auto room = budget - std::min(budget, pinnedTotal(state));
            if (const auto limit = importMaxBytes.load(std::memory_order_relaxed); limit != 0) room = std::min(room, limit);
            const auto wanted = pieceEnd(range, cursor, room, alignment);
            if (!wanted) break;
            entry = importAllocation(context, state, cursor, lease, ImportRequester::Build, *wanted, false);
        }
        if (entry == nullptr || entry->base > cursor) break;
        const auto to = std::min(end, entry->base + entry->bytes);
        if (to <= cursor) break;
        pieces.push_back({cursor, to, entry});
        cursor = to;
    }
    if (pieces.empty()) return {};
    if (pieces.back().end != end) pieces.push_back({pieces.back().end, end, nullptr});
    return pieces;
}

#ifdef _WIN32
bool joinRetiresDirectImports() {
    return !RuntimeSwitches::Set(RuntimeSwitch::NoJoinRetiresDirectImports);
}

bool residentInside(std::uint64_t base, std::uint64_t end, std::uint64_t otherBase, std::uint64_t otherBytes) {
    const auto first = std::max(base, otherBase);
    const auto last = std::min(end, otherBase + otherBytes);
    std::uintptr_t residentBase = 0;
    std::uintptr_t residentEnd = 0;
    return first < last && GuestArena::GuestArenaResidentSpan_nid_postfix(first, last - first, &residentBase, &residentEnd);
}

std::pair<std::uint64_t, std::uint64_t> retireDirectImportsUnderJoin(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t base, std::uint64_t bytes) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    std::pair<std::uint64_t, std::uint64_t> retired{0, 0};
    const auto end = base + bytes;
    auto it = state.imports.lower_bound(base);
    if (it != state.imports.begin()) --it;
    while (it != state.imports.end() && it->first < end) {
        const auto next = std::next(it);
        if (it->second.alias == nullptr && residentInside(base, end, it->second.memoryBase, it->second.pinnedBytes)) {
            ++retired.first;
            retired.second += it->second.pinnedBytes;
            noteRetiredUnwatched(unwatched, it->second, lease);
            countRetire(RetireCause::Join, it->second);
            retireImport(context.device, state, it, lease);
        }
        it = next;
    }
    rewatchRetired(state, std::move(unwatched));
    return retired;
}

bool waitingJoinCovers(const HostImports& state, std::uint64_t base, std::uint64_t bytes) {
    if (state.waitingJoins.empty() || !joinRetiresDirectImports()) return false;
    return std::any_of(state.waitingJoins.begin(), state.waitingJoins.end(), [&](const auto& waiting) { return residentInside(base, base + bytes, waiting.first, waiting.second.bytes); });
}

void releaseRetiredForWaitingJoins() {
    if (!joinRetiresDirectImports() || Recorder::InCompletion() || !GuestMemory::GpuMutex().HeldByThisThread()) return;
    auto* recorder = Recorder::Active();
    if (recorder == nullptr) return;
    auto& state = Imports();
    const auto hold = GuestMemory::GpuHoldSerial();
    std::uint64_t joinBase = 0;
    std::uint64_t joinBytes = 0;
    std::uint64_t attempts = 0;
    std::size_t held = 0;
    bool settlePinned = false;
    {
        std::lock_guard lock(state.mutex);
        if (state.waitingJoins.empty()) return;
        forgetReleasedDirectImports(state);
        for (auto& [base, waiting] : state.waitingJoins) {
            if (waiting.drainedHold == hold) continue;
            std::size_t blocking = 0;
            bool keptHere = false;
            bool pinned = false;
            for (const auto& entry : state.retiredDirect) {
                if (!residentInside(base, base + waiting.bytes, entry.base, entry.bytes)) continue;
                ++blocking;
                keptHere = keptHere || entry.hold == hold || entry.parked;
                pinned = pinned || entry.settle;
            }
            if (blocking == 0 || keptHere) continue;
            waiting.drainedHold = hold;
            joinBase = base;
            joinBytes = waiting.bytes;
            attempts = waiting.attempts;
            held = blocking;
            settlePinned = pinned;
            break;
        }
    }
    if (held == 0) return;
    const auto started = std::chrono::steady_clock::now();
    const auto batches = recorder->InFlightBatches() + (recorder->Recording() ? 1u : 0u);
    Recorder::CountSync(4);
    recorder->Sync();
    Recorder::DestroyThreadDeferred();
    if (settlePinned) releaseSettleRetired(state, std::array{GuestSpan{joinBase, joinBytes}});
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::size_t left = 0;
    {
        std::lock_guard lock(state.mutex);
        forgetReleasedDirectImports(state);
        left = static_cast<std::size_t>(std::count_if(state.retiredDirect.begin(), state.retiredDirect.end(), [&](const auto& entry) { return residentInside(joinBase, joinBase + joinBytes, entry.base, entry.bytes); }));
    }
    static std::atomic<std::uint64_t> drains{0};
    static std::atomic<std::uint64_t> drainsLeaving{0};
    const auto count = drains.fetch_add(1, std::memory_order_relaxed) + 1;
    const auto leaving = left != 0 ? drainsLeaving.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
    if ((count & (count - 1)) == 0 || (leaving != 0 && (leaving & (leaving - 1)) == 0)) std::fprintf(stderr, "[gpu] join of 0x%llx+0x%llx (%llu MiB) drained the recorder (%zu batches, %.1f ms) in a later GPU hold than the one that retired its %zu direct imports: %zu still alive (after attempt %llu, #%llu)\n", static_cast<unsigned long long>(joinBase), static_cast<unsigned long long>(joinBytes), static_cast<unsigned long long>(joinBytes >> 20u), batches, ms, held, left, static_cast<unsigned long long>(attempts), static_cast<unsigned long long>(count));
}
#endif

const HostImport* importJoined(const Context& context, HostImports& state, std::uint64_t begin, std::uint64_t end, const GuestAllocations::Lease& lease, bool straddling = false) {
    if (const auto* low = peekImport(state, begin, begin + 1); low != nullptr && low->joined) begin = low->base;
    if (const auto* high = peekImport(state, end - 1, end); high != nullptr && high->joined) end = high->base + high->bytes;
    auto run = joinedRun(lease, begin, end, straddling);
    if (run.ranges.empty()) {
        noteLargeImportExit(begin, end - begin, true, ImportRequester::Join, "not a run of allocations a join may cover");
        return nullptr;
    }
    if (const auto failed = state.failedJoins.find(run.base); failed != state.failedJoins.end() && sameRun(failed->second, run)) {
        noteLargeImportExit(run.base, run.bytes, true, ImportRequester::Join, "this join failed before and is not retried until the registry changes there");
        return nullptr;
    }
    const auto existing = state.imports.find(run.base);
    const bool existed = existing != state.imports.end() && sameRun(existing->second, run);
#ifdef _WIN32
    const auto runBase = run.base;
    const auto runBytes = run.bytes;
    if (const auto waiting = state.waitingJoins.find(runBase); waiting != state.waitingJoins.end()) waiting->second.waitingNow = false;
#endif
    const auto* entry = importRunAt(context, state, std::move(run), true, begin, lease, end, true, ImportRequester::Join);
    if (entry != nullptr && !existed) ++state.epoch;
#ifdef _WIN32
    if (const auto waiting = state.waitingJoins.find(runBase); waiting != state.waitingJoins.end() && !waiting->second.waitingNow) {
        if (entry != nullptr) {
            static std::atomic<std::uint64_t> made{0};
            const auto count = made.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((count & (count - 1)) == 0) std::fprintf(stderr, "[gpu] join of 0x%llx+0x%llx (%llu MiB) made after the %llu direct imports (%llu MiB) retired for it were released: attempt %llu, %llu flips after the first (#%llu)\n", static_cast<unsigned long long>(runBase), static_cast<unsigned long long>(runBytes), static_cast<unsigned long long>(runBytes >> 20u), static_cast<unsigned long long>(waiting->second.retired), static_cast<unsigned long long>(waiting->second.retiredBytes >> 20u), static_cast<unsigned long long>(waiting->second.attempts), static_cast<unsigned long long>(state.framesEnded - waiting->second.frame), static_cast<unsigned long long>(count));
        }
        state.waitingJoins.erase(waiting);
    }
#endif
    return entry;
}

bool reserveLabelImport(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t base, std::uint64_t bytes) {
    if (bytes > LabelImportLimit) return false;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    bool reserved = true;
    while (state.labelBytes + bytes > LabelImportLimit) {
        auto oldest = state.imports.end();
        for (auto it = state.imports.begin(); it != state.imports.end(); ++it) {
            if (!it->second.label || !evictable(state, it->second) || (it->second.base < base + bytes && base < it->second.base + it->second.bytes)) continue;
            if (oldest == state.imports.end() || effectiveUse(state, it->second) < effectiveUse(state, oldest->second)) oldest = it;
        }
        if (oldest == state.imports.end()) {
            reserved = false;
            break;
        }
        noteRetiredUnwatched(unwatched, oldest->second, lease);
        countRetire(RetireCause::Label, oldest->second);
        retireImport(context.device, state, oldest, lease);
    }
    rewatchRetired(state, std::move(unwatched));
    return reserved;
}

const HostImport* importRunAt(const Context& context, HostImports& state, ImportRun run, bool joined, std::uint64_t address, const GuestAllocations::Lease& lease, std::uint64_t end, bool evict, ImportRequester requester) {
    auto& counts = state.counts[static_cast<std::size_t>(requester)];
    const auto base = run.base;
    const auto bytes = run.bytes;
    auto& failures = joined ? state.failedJoins : state.failed;
    const bool stepDown = !joined && run.ranges.size() > 1 && importWindow.load(std::memory_order_relaxed) != 0;
    const bool hotRun = state.hotAdmit && bytes <= HotRunMaxBytes;
    const auto alignment = context.hostImportAlignment;
    const auto gaveUp = [&](const char* reason, const char* detail = "") -> const HostImport* {
        noteLargeImportExit(base, bytes, joined, requester, reason, detail);
        return nullptr;
    };
    if (joined && (alignment == 0 || base % alignment != 0 || bytes % alignment != 0)) {
        failures.insert_or_assign(base, ImportFailure{base, bytes, GuestAllocations::Mapped(run.ranges.begin(), run.ranges.end())});
        return gaveUp("not aligned to the host import alignment");
    }
    if (const auto found = state.imports.find(base); found != state.imports.end() && sameRun(found->second, run)) {
        found->second.lastUse = ++state.useCounter;
        noteImportUse(state, found->second, address, end != 0 ? end : address);
        return &found->second;
    }
    if (alignment == 0 || base % alignment != 0 || bytes % alignment != 0) return gaveUp("not aligned to the host import alignment");
    if (const auto limit = importMaxBytes.load(std::memory_order_relaxed); limit != 0 && bytes > limit) return gaveUp("larger than the device's largest allocation");
#ifdef __APPLE__
    if (GuestWriteWatch::GuestWriteWatchResolveReadTrapsLater_nid_postfix(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes))) return gaveUp("read traps over its pages are resolved later");
#endif
#ifdef _WIN32
    if (aliasOverlapsDirectImport(state, base, bytes)) {
        const auto pages = importPages(base, bytes);
        if (pages.committed && !pages.writable && !pages.readOnly) {
            if (stepDown) return importAllocation(context, state, address, lease, requester, end, evict, bytes / 2);
            if (!joined || !joinRetiresDirectImports()) return gaveUp("it aliases a direct import whose pages are not writable");
            const auto [retired, retiredBytes] = retireDirectImportsUnderJoin(context, state, lease, base, bytes);
            auto& waiting = state.waitingJoins[base];
            if (waiting.bytes != bytes) waiting = HostImports::WaitingJoin{bytes, state.framesEnded};
            ++waiting.attempts;
            waiting.retired += retired;
            waiting.retiredBytes += retiredBytes;
            waiting.waitingNow = aliasOverlapsDirectImport(state, base, bytes);
            if (waiting.waitingNow) {
                static std::atomic<std::uint64_t> waits{0};
                const auto count = waits.fetch_add(1, std::memory_order_relaxed) + 1;
                if ((count & (count - 1)) == 0) std::fprintf(stderr, "[gpu] join of 0x%llx+0x%llx (%llu MiB) waits for the direct imports over its resident pages to be released: retired %llu (%llu MiB) now, %llu so far, attempt %llu (#%llu)\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(bytes >> 20u), static_cast<unsigned long long>(retired), static_cast<unsigned long long>(retiredBytes >> 20u), static_cast<unsigned long long>(waiting.retired), static_cast<unsigned long long>(waiting.attempts), static_cast<unsigned long long>(count));
                return gaveUp("it waits for the direct imports over its resident pages to be released");
            }
        }
    }
    if (!joined && waitingJoinCovers(state, base, bytes)) return gaveUp("a join over its resident pages waits for the direct imports there to be released");
#endif
    if (const auto failed = failures.find(base); !stepDown && failed != failures.end()) {
        if (sameRun(failed->second, run)) return gaveUp("it failed before and is not retried until the registry changes there");
        failures.erase(failed);
    }
    // A promoted run may fill the reserve; every other import stops at the normal line effectiveBudget returns.
    const auto normalBudget = effectiveBudget(context, state);
    const auto budget = hotRun ? std::max(normalBudget, state.fullBudget) : normalBudget;
    const auto containing = std::find_if(run.ranges.begin(), run.ranges.end(), [address](const auto& range) { return address >= range->address && address < range->address + range->bytes; });
    if (const auto remembered = state.evictingRefusals.find({base, bytes}); evict && requester != ImportRequester::Label && !state.mirrorsYield && remembered != state.evictingRefusals.end()) {
        if (remembered->second.joined == joined && evictingRefusalCurrent(state, remembered->second, budget) && sameRun(remembered->second, run)) {
            noteHeadroom(state, budget, bytes, true);
            ++counts.refused;
            counts.refusedBytes += bytes;
            ++counts.remembered;
            if (!joined) oweGrowth(context, state, lease, base, bytes, GrowthBlock::Budget, budget);
            const auto room = remembered->second.room - std::min(remembered->second.room, remembered->second.budget - budget);
            if (bytes > HotRunMaxBytes) {
                char detail[160];
                std::snprintf(detail, sizeof(detail), "; refused at %llu MiB pinned of %llu MiB, the budget now %llu MiB", static_cast<unsigned long long>(remembered->second.pinnedBytes >> 20u), static_cast<unsigned long long>(remembered->second.budget >> 20u), static_cast<unsigned long long>(budget >> 20u));
                noteLargeImportExit(base, bytes, joined, requester, "refused over budget before and that refusal still stands", detail);
            }
            if (stepDown && containing != run.ranges.end() && room >= (*containing)->bytes) return importAllocation(context, state, address, lease, requester, end, evict, std::min(bytes / 2, room));
            return nullptr;
        }
        state.evictingRefusals.erase(remembered);
    }
    if (requester == ImportRequester::ColorTarget) {
#ifdef _WIN32
        const auto commits = GuestArena::GuestArenaCommitGeneration_nid_postfix();
#else
        const std::uint64_t commits = 0;
#endif
        const auto watches = GuestMemory::UnwatchSerial();
        const std::pair key{base, bytes};
        if (const auto refused = state.gateRefusals.find(key); refused != state.gateRefusals.end() && refused->second.commits == commits && refused->second.watches == watches && sameRun(refused->second, run)) return gaveUp("refused by the render target gate before");
        if (!importStaysWatched(context, state, run)) {
            state.gateRefusals.insert_or_assign(key, GateRefusal{base, bytes, GuestAllocations::Mapped(run.ranges.begin(), run.ranges.end()), commits, watches});
            return gaveUp("refused by the render target gate");
        }
        state.gateRefusals.erase(key);
    }
    auto first = state.imports.lower_bound(base);
    if (first != state.imports.begin() && std::prev(first)->second.base + std::prev(first)->second.bytes > base) --first;
    std::uint64_t replaced = 0;
    auto covered = base;
    // A join may replace imports this build already looked up: it runs before any region confirms an import
    // (UploadFinish's pre-pass re-resolves every pointer after it), and a retired import stays alive through the
    // hold (KeepThroughHold). Refusing it there would keep the run copied for good.
    const auto held = [&](const HostImport& entry) {
        if (joined || !pointerHeld(state, entry)) return false;
        const bool expandedWindow = run.ranges.size() == 1 && entry.ranges.size() == 1 && entry.range == run.ranges.front() && base <= entry.base && base + bytes >= entry.base + entry.bytes && bytes > entry.bytes;
        return !expandedWindow || Recorder::Active() == nullptr;
    };
    for (auto it = first; it != state.imports.end() && it->first < base + bytes; ++it) {
        if (held(it->second)) {
            oweGrowth(context, state, lease, base, bytes, GrowthBlock::Held, budget);
            noteLargeImportExit(base, bytes, joined, requester, "an import it would replace is held by this build");
            return stepDown ? importAllocation(context, state, address, lease, requester, end, evict, bytes / 2) : nullptr;
        }
        if (!it->second.label) replaced += it->second.pinnedBytes;
        if (it->second.base <= covered) covered = std::max(covered, it->second.base + it->second.bytes);
    }
    const bool samePages = joined && covered >= base + bytes;
    const bool freed = retireFreesAtOnce(true);
    const auto pinned = pinnedTotal(state);
    const auto retired = pinned - budgetedLive(state);
    static const std::uint64_t largeImportBytes = [] {
        const char* value = std::getenv("APS5_LOCAL_LARGE_IMPORT_EVICT_MIB");
        return value != nullptr ? std::strtoull(value, nullptr, 10) << 20u : std::uint64_t{0};
    }();
    const bool largeEvicts = !freed && evict && requester != ImportRequester::Label && largeImportBytes != 0 && bytes >= largeImportBytes && retired <= budget / 4;
    const auto creditAllowance = !freed && importRetireCreditOn() ? budget / 4 : 0;
    const auto allowance = largeEvicts ? std::max<std::uint64_t>(creditAllowance, retired + replaced + bytes) : creditAllowance;
    const bool credited = allowance != 0 && retired + replaced <= allowance;
    const bool immediate = freed || credited || samePages;
    const auto reserved = state.heapOwedBytes != 0 && requester != ImportRequester::Build && (base + bytes <= state.heapOwedBase || base >= state.heapOwedBase + state.heapOwedBytes) ? state.heapOwedBytes : 0;
    const auto live = pinned - (immediate ? replaced : 0) + reserved;
    auto ready = std::numeric_limits<std::uint64_t>::max();
    auto readyHeld = std::numeric_limits<std::uint64_t>::max();
    const bool label = requester == ImportRequester::Label;
    if (label && !reserveLabelImport(context, state, lease, base, bytes)) {
        ++counts.refused;
        counts.refusedBytes += bytes;
        return nullptr;
    }
    const auto evictable = !label && evict && live + bytes > budget ? std::min(evictableBytes(state, base, base + bytes, ready, readyHeld), freed ? std::numeric_limits<std::uint64_t>::max() : credited ? allowance - retired - replaced : 0) : 0;
    if (!label && live + bytes > budget + evictable) {
        if (state.heapRetrying && !immediate && !joined && state.heapOwedBytes == 0) {
            auto idleReady = std::numeric_limits<std::uint64_t>::max();
            auto idleReadyHeld = std::numeric_limits<std::uint64_t>::max();
            if (const auto idle = evictableBytes(state, base, base + bytes, idleReady, idleReadyHeld); idle != 0 && live + bytes <= budget + idle) {
                retireLeastRecent(context, state, lease, live + bytes - budget, base, base + bytes);
                state.heapOwedBase = base;
                state.heapOwedBytes = bytes;
                state.heapOwedAt = state.heapBuilds;
                state.heapOwedFired = false;
            }
        }
        noteHeadroom(state, budget, bytes, false);
        if (bytes > HotRunMaxBytes) {
            char detail[256];
            std::snprintf(detail, sizeof(detail), "; %llu MiB pinned (%llu retired, %llu in the imports it replaces, %s), budget %llu MiB, %llu MiB evictable, retire credit %s", static_cast<unsigned long long>(pinned >> 20u), static_cast<unsigned long long>(retired >> 20u), static_cast<unsigned long long>(replaced >> 20u), !immediate ? "those still counted" : freed || credited ? "those counted as gone" : "those counted as gone, the join pins no other page", static_cast<unsigned long long>(budget >> 20u), static_cast<unsigned long long>(evictable >> 20u), importRetireCreditOn() ? "on" : "off");
            noteLargeImportExit(base, bytes, joined, requester, "over budget", detail);
        }
        // A refused import turns every later use of the range into CPU copies, so say so.
        static auto lastReport = std::chrono::steady_clock::now() - std::chrono::seconds(60);
        ++counts.refused;
        counts.refusedBytes += bytes;
        const auto remember = [&](std::uint64_t at, std::uint64_t size, GuestAllocations::Mapped ranges) {
            if (!evict && !joined) state.refusals.insert_or_assign(std::pair{at, size}, ImportRefusal{at, size, std::move(ranges), pinned, budget});
        };
        remember(base, bytes, GuestAllocations::Mapped(run.ranges.begin(), run.ranges.end()));
        if (!joined) oweGrowth(context, state, lease, base, bytes, GrowthBlock::Budget, budget);
        if (std::chrono::steady_clock::now() - lastReport > std::chrono::seconds(10)) {
            lastReport = std::chrono::steady_clock::now();
            std::uint64_t refused = 0;
            std::uint64_t refusedBytes = 0;
            std::uint64_t remembered = 0;
            for (const auto& requested : state.counts) {
                refused += requested.refused;
                refusedBytes += requested.refusedBytes;
                remembered += requested.remembered;
            }
            std::fprintf(stderr, "[gpu] host import budget: %llu MiB pinned of %llu MiB (%s); %llu imports (%llu MiB) refused so far, %llu of them remembered, last 0x%llx+0x%llx by %s\n", static_cast<unsigned long long>(pinned >> 20u), static_cast<unsigned long long>(budget >> 20u), budgetSource(context, state, budget).c_str(), static_cast<unsigned long long>(refused), static_cast<unsigned long long>(refusedBytes >> 20u), static_cast<unsigned long long>(remembered), static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), ImportRequesterName(requester));
        }
        const auto room = budget + evictable > live ? budget + evictable - live : 0;
        if (evict) state.evictingRefusals.insert_or_assign(std::pair{base, bytes}, EvictingRefusal{base, bytes, GuestAllocations::Mapped(run.ranges.begin(), run.ranges.end()), state.epoch, state.framesEnded, pinned, budget, room, importWindow.load(std::memory_order_relaxed), state.buildFloor, ready, readyHeld, joined, freed});
        if (stepDown && containing != run.ranges.end() && room >= (*containing)->bytes) return importAllocation(context, state, address, lease, requester, end, evict, std::min(bytes / 2, room));
        if (containing != run.ranges.end() && run.ranges.size() > 1) remember((*containing)->address, (*containing)->bytes, GuestAllocations::Mapped{*containing});
        ++state.budgetRefusals;
        return nullptr;
    }
#ifdef _WIN32
    if (GuestArena::GuestArenaHostStoresOverlap_nid_no_patch(reinterpret_cast<const void*>(base), static_cast<std::size_t>(bytes))) {
        ++counts.deferredByHostStores;
        return gaveUp("a host store is writing its pages");
    }
#endif
    if (!label && configuredBudget() == 0 && state.reportedHeapBudget != 0 && forcedRoomFailureDue()) {
        noteRoomFailure(state, base, bytes, reportedRoom(state).value_or(0), live, budget, true);
        ++counts.failed;
        failures.insert_or_assign(base, ImportFailure{base, bytes, GuestAllocations::Mapped(run.ranges.begin(), run.ranges.end())});
        return gaveUp("made to fail as out of memory by APS5_FORCE_IMPORT_ROOM_FAILURE");
    }
    const UntrappedImport untrapped(base, bytes);
    if (!untrapped.Held()) {
        rememberTrapRefusal(state, base, bytes, requester == ImportRequester::Map ? std::max(state.refreshedGeneration, state.mapGeneration) : state.refreshedGeneration);
        return gaveUp("read traps over its pages");
    }
    if (!label && live + bytes > budget) retireLeastRecent(context, state, lease, live + bytes - budget, base, base + bytes);
    ImportConstruction owner(context, base, bytes);
    auto& entry = owner.entry;
    entry.range = run.ranges.front();
    entry.ranges = std::move(run.ranges);
    entry.memoryBase = base;
    entry.pinnedBytes = bytes;
    entry.backingSerial = entry.ranges.size() == 1 ? entry.range->backingSerial : 0;
    const auto failedBlockImport = [&](const char* reason) -> const HostImport* {
        noteLargeImportExit(base, bytes, joined, requester, reason, ", so a smaller block is tried");
        ++counts.failed;
        state.failedBlocks.insert_or_assign(std::pair{base, bytes}, ImportFailure{base, bytes, GuestAllocations::Mapped(entry.ranges.begin(), entry.ranges.end())});
        return importAllocation(context, state, address, lease, requester, end, evict);
    };
    const auto failedImport = [&](const char* reason) -> const HostImport* {
        if (stepDown) return failedBlockImport(reason);
        noteLargeImportExit(base, bytes, joined, requester, reason);
        ++counts.failed;
        failures.insert_or_assign(base, ImportFailure{base, bytes, GuestAllocations::Mapped(entry.ranges.begin(), entry.ranges.end())});
        if (!joined) oweGrowth(context, state, lease, base, bytes, GrowthBlock::Failed, budget);
        return nullptr;
    };
#ifdef _WIN32
    if (importUseTraced()) {
        GuestArena::GuestArenaKnownZero_nid_no_patch(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes), [](void* context, std::uintptr_t first, std::uintptr_t last) { *static_cast<std::uint64_t*>(context) += last - first; }, &entry.knownZeroBytes);
    }
    // Drivers pin imported pages, so every page must be committed and accessible.
    const GuestArena::HostImportAccess importAccess(reinterpret_cast<void*>(base), static_cast<std::size_t>(bytes));
    const auto pages = importPages(base, bytes);
    if (!pages.committed) return failedImport("not every page is committed");
    const bool writable = pages.writable;
    if (!writable && pages.readOnly) return failedImport("read-only pages");
    if (!writable) {
        if (pages.refused.BaseAddress != nullptr) {
            char text[256];
            std::snprintf(text, sizeof(text), "AGC graphics: host import of 0x%llx+0x%llx: memory at 0x%llx (type 0x%lx, protection 0x%lx) is neither read-write, read-only nor a shared mapping", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), reinterpret_cast<unsigned long long>(pages.refused.BaseAddress), pages.refused.Type, pages.refused.Protect);
            throw std::runtime_error(text);
        }
        if (stepDown && !pages.shared) {
            noteLargeImportExit(base, bytes, joined, requester, "not every page is writable and it spans allocations", ", so a smaller block is tried");
            state.failedBlocks.insert_or_assign(std::pair{base, bytes}, ImportFailure{base, bytes, GuestAllocations::Mapped(entry.ranges.begin(), entry.ranges.end())});
            return importAllocation(context, state, address, lease, requester, end, evict);
        }
        if (aliasOverlapsDirectImport(state, base, bytes)) return nullptr;
        std::erase_if(state.gateRefusals, [&](const auto& refusal) { return refusal.first.first < base + bytes && base < refusal.first.first + refusal.first.second; });
        bool boundsRefused = false;
        try {
            entry.alias = entry.ranges.size() == 1
                ? GuestArena::GuestArenaMapAliasForImport_nid_no_patch(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes), &boundsRefused)
                : GuestArena::GuestArenaMapAlias_nid_postfix(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes));
        } catch (const std::runtime_error&) {
            if (entry.ranges.size() == 1) {
                if (!boundsRefused) throw;
                return failedImport("its alias mapping was refused");
            }
            return joined ? failedImport("its alias mapping failed") : failedBlockImport("its alias mapping failed");
        }
        if (entry.alias == nullptr) return gaveUp("no alias mapping was made for its pages");
    }
#else
    if (!GuestMemory::Accessible(reinterpret_cast<const void*>(base), static_cast<std::size_t>(bytes), true)) return failedImport("pages not accessible");
#endif
    VkResult result = VK_SUCCESS;
    const char* step = nullptr;
#ifdef _WIN32
    const auto watching = importWatching(context, state, entry.alias != nullptr, writable, bytes);
    const bool settled = watching.settled;
#else
    const auto watching = importWatching(context, state, false, true, bytes);
#endif
    const bool watchedHostPointer = watching.hostPointer;
    const bool watchedDmaBuf = watching.dmaBuf;
#ifndef _WIN32
    const bool dmaBufOnly = state.dmaBufSelected && sharedBacked(context, base, bytes);
#else
    constexpr bool dmaBufOnly = false;
#endif
    static constexpr const char* readTrapped = "read-trapped pages";
    if (!dmaBufOnly) step = readTrapped;
    if (!dmaBufOnly) GuestMemory::ImportWatched(base, bytes, [&] {
        step = watchedDmaBuf == watchedHostPointer ? createImport(context, entry, result, state.dmaBufImportsCoherent) : createHostPointerImport(context, entry, result);
#ifdef _WIN32
        if (step == nullptr && settled && (step = settleImport(context, state, entry, result)) != nullptr) {
            destroyImport(context, entry);
            entry.buffer = VK_NULL_HANDLE;
            entry.memory = VK_NULL_HANDLE;
        }
#endif
        return step == nullptr;
    }, watchedHostPointer);
    if (step == readTrapped) return gaveUp("read traps found while its pages were being watched");
#ifdef _WIN32
    if (step == hostStoresOpen) {
        ++counts.deferredByHostStores;
        return gaveUp("a host store began while its pages were being watched");
    }
#endif
#ifndef _WIN32
    if (dmaBufOnly) {
        const bool hostFallback = GuestArena::GuestArenaSharedBackingHostFallback_nid_no_patch(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes));
        GuestMemory::ImportWatched(base, bytes, [&] {
            try {
                step = createSharedBackingImport(context, entry, result);
            } catch (const std::exception& error) {
                if (!hostFallback) throw DmaBufImportFailure(error.what());
                std::fprintf(stderr, "[gpu] dma-buf import of 0x%llx+0x%llx failed (%s)\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), error.what());
                step = "dma-buf import";
            }
            return step == nullptr;
        }, watchedDmaBuf);
        const bool refused = step != nullptr && (std::strcmp(step, "UDMABUF_CREATE") == 0 || std::strcmp(step, "UDMABUF_CREATE_LIST") == 0);
        if (step != nullptr && (refused || hostFallback)) {
            if (requester == ImportRequester::ColorTarget && !watchedHostPointer) return failedImport("the dma-buf import was refused");
            std::fprintf(stderr, "[gpu] dma-buf import of 0x%llx+0x%llx %s at %s; host-pointer import\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), refused ? "refused by udmabuf" : "of flexible memory failed", step);
            discardFailedImport(context, entry);
            GuestMemory::ImportWatched(base, bytes, [&] {
                step = createHostPointerImport(context, entry, result);
                return step == nullptr;
            }, watchedHostPointer);
        } else if (step != nullptr) {
            char message[160];
            std::snprintf(message, sizeof(message), "AGC graphics: dma-buf import of 0x%llx+0x%llx failed at %s (%d)", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), step, static_cast<int>(result));
            throw DmaBufImportFailure(message);
        }
    } else if (step != nullptr && watchedDmaBuf != watchedHostPointer && state.dmaBufImportsCoherent) {
        int runsFile = -1;
        std::array<GuestArena::SharedBackingRun, DmaBufRunLimit> runs{};
        std::size_t count = 0;
        if (resolveBackingRuns(entry, runsFile, runs, count)) {
            OwnedDescriptor owned(runsFile);
            GuestMemory::ImportWatched(base, bytes, [&] {
                step = createBackingImport(context, entry, owned.Release(), runs.data(), count, result);
                return step == nullptr;
            }, watchedDmaBuf, false);
        }
    }
    if (step == nullptr && entry.dmaBuf && bytes >= settleFloorBytes && context.settleQueue != VK_NULL_HANDLE && context.settleQueueMutex != nullptr) {
        static const bool traceSettle = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
        const auto start = std::chrono::steady_clock::now();
        if ((step = settleImport(context, state, entry, result)) != nullptr) {
            destroyImport(context, entry);
            entry.buffer = VK_NULL_HANDLE;
            entry.memory = VK_NULL_HANDLE;
            entry.chunk.reset();
            if (dmaBufOnly) {
                char message[160];
                std::snprintf(message, sizeof(message), "AGC graphics: dma-buf import of 0x%llx+0x%llx failed at %s (%d)", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), step, static_cast<int>(result));
                throw DmaBufImportFailure(message);
            }
        } else if (traceSettle) {
            std::fprintf(stderr, "[gpu] settled the dma-buf import of 0x%llx+0x%llx on the settle queue in %.2f ms\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    }
#endif
    entry.unwatched = step == nullptr && !(entry.dmaBuf ? watchedDmaBuf : watchedHostPointer);
    if (step != nullptr) {
#ifdef _WIN32
        GuestArena::GuestArenaUnmapAlias_nid_postfix(std::exchange(entry.alias, nullptr));
#endif
        std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx failed at %s (%d); falling back to copies, requested by %s\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), step, static_cast<int>(result), ImportRequesterName(requester));
        const bool exhausted = result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY;
        const auto room = reportedRoom(state);
        if (std::string_view(step) == "vkAllocateMemory" && exhausted && configuredBudget() == 0 && room && bytes > *room) {
            noteRoomFailure(state, base, bytes, *room, live, budget, false);
        } else if (std::string_view(step) == "vkAllocateMemory") {
            state.allocationFailed = true;
            if (!exhausted) state.allocationFailures = 0;
            if (exhausted && (++state.allocationFailures >= 3 || live + bytes + budget / 8 >= budget)) {
                state.ceiling = std::max<std::uint64_t>(pinnedTotal(state), 1);
                std::fprintf(stderr, "[gpu] host import budget lowered to the %.1f MiB pinned after vkAllocateMemory failed %s\n", pinnedTotal(state) / 1048576.0, state.allocationFailures >= 3 ? "3 times in a row" : "within an eighth of the budget");
            }
        }
#ifdef _WIN32
        static const bool trace = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
        for (std::uint64_t cursor = base; trace && cursor < base + bytes;) {
            MEMORY_BASIC_INFORMATION info{};
            if (VirtualQuery(reinterpret_cast<const void*>(cursor), &info, sizeof(info)) == 0) break;
            const auto regionEnd = reinterpret_cast<std::uint64_t>(info.BaseAddress) + info.RegionSize;
            std::fprintf(stderr, "[gpu]   0x%llx+0x%llx state 0x%lx protect 0x%lx type 0x%lx allocation 0x%llx\n", static_cast<unsigned long long>(cursor), static_cast<unsigned long long>(std::min(regionEnd, base + bytes) - cursor), info.State, info.Protect, info.Type, reinterpret_cast<unsigned long long>(info.AllocationBase));
            cursor = regionEnd;
        }
#else
        static const bool trace = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
        if (std::FILE* maps = trace ? std::fopen("/proc/self/maps", "r") : nullptr) {
            char line[512];
            while (std::fgets(line, sizeof(line), maps) != nullptr) {
                unsigned long long first = 0;
                unsigned long long last = 0;
                if (std::sscanf(line, "%llx-%llx", &first, &last) != 2 || last <= base || first >= base + bytes) continue;
                std::fprintf(stderr, "[gpu]   %s", line);
            }
            std::fclose(maps);
        }
#endif
        return failedImport("the Vulkan import failed");
    }
    if (requester == ImportRequester::ColorTarget && !GuestMemory::Watched(base, static_cast<std::size_t>(bytes))) return failedImport("its pages are no longer watched");
    first = state.imports.lower_bound(base);
    if (first != state.imports.begin() && std::prev(first)->second.base + std::prev(first)->second.bytes > base) --first;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    for (auto it = first; it != state.imports.end() && it->first < base + bytes;) {
        const auto next = std::next(it);
        noteRetiredUnwatched(unwatched, it->second, lease);
        countRetire(RetireCause::Replaced, it->second);
        retireImport(context.device, state, it, lease);
        it = next;
    }
    if (const auto held = !freed && immediate ? budgetedLive(state) : pinnedTotal(state); !label && held + bytes > budget) retireLeastRecent(context, state, lease, held + bytes - budget, base, base + bytes);
    static std::uint64_t importedBytes = 0;
    importedBytes += bytes;
    static const bool trace = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
    state.liveBytes += bytes;
    if (label) {
        entry.label = true;
        state.labelBytes += bytes;
    }
    state.allocationFailures = 0;
    ++counts.made;
    counts.madeBytes += bytes;
    if (!freed && credited && pinned + reserved + bytes > budget) {
        ++state.credited;
        state.creditedBytes += bytes;
    }
    if (!freed && !credited && samePages && pinned + reserved + bytes > budget) noteSamePagesJoin(base, bytes, replaced, pinned, budget);
    for (auto it = state.refusals.lower_bound({base, 0}); it != state.refusals.end() && it->first.first < base + bytes;) {
        if (it->first.first + it->first.second > base + bytes) {
            ++it;
            continue;
        }
        forgetHot(state, it->first);
        it = state.refusals.erase(it);
    }
    if (trace) std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx ok (%zu live, %.1f MiB live, %.1f MiB ever)%s by %s\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), state.imports.size() + 1, state.liveBytes / 1048576.0, importedBytes / 1048576.0, joined ? ", joined at bind" : "", ImportRequesterName(requester));
    forgetTrapRefusals(state, [&](const auto& refusal) { return base <= refusal.first.first && refusal.first.first + refusal.first.second <= base + bytes; });
    entry.joined = joined;
    entry.lastUse = ++state.useCounter;
    state.pendingImports.insert(base);
#ifdef _WIN32
    if (deferredSettles.load(std::memory_order_relaxed) && entry.alias == nullptr && settlesPrivateImports(context, state) && writable) {
        if (entry.unwatched) {
            state.pendingSettles.insert_or_assign(base, PendingSettle{});
            state.settleWanted.push_back(base);
        } else if (base % settleBlockBytes == 0 && bytes % settleBlockBytes == 0 && settled && !GuestMemory::Watched(base, static_cast<std::size_t>(bytes))) {
            entry.unwatched = true;
            state.pendingSettles.insert_or_assign(base, PendingSettle{SettlePhase::Settled, 0});
            state.settleReady.push_back(base);
        }
    }
#endif
    const auto [placed, added] = state.imports.emplace(base, entry);
    if (added) {
        ++state.inserted;
        importSetChanged();
        noteImportUse(state, placed->second, address, end != 0 ? end : address);
    }
    coverGrowth(state, base, bytes);
    owner.armed = false;
    rewatchRetired(state, std::move(unwatched));
    return &placed->second;
}

// The readable registered range containing [begin, end), or null.
const GuestAllocations::Range* containingRange(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    const auto found = std::upper_bound(lease.begin(), lease.end(), begin, [](std::uint64_t value, const auto& range) { return value < range->address; });
    if (found == lease.begin()) return nullptr;
    const auto& range = *std::prev(found);
    return range->HostReadable() && begin >= range->address && end <= range->address + range->bytes ? range.get() : nullptr;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> changedSpans(std::vector<RefreshedRange>& refreshed, const GuestAllocations::Lease& lease) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    std::vector<RefreshedRange> next;
    next.reserve(lease.size());
    const auto add = [&](std::uint64_t address, std::uint64_t bytes) {
        if (!spans.empty() && address <= spans.back().second) spans.back().second = std::max(spans.back().second, address + bytes);
        else spans.emplace_back(address, address + bytes);
    };
    const auto take = [&](const std::shared_ptr<const GuestAllocations::Range>& range) {
        add(range->address, range->bytes);
        next.push_back({range->address, range->bytes, range});
    };
    std::size_t first = 0;
    std::size_t second = 0;
    while (first < refreshed.size() || second < lease.size()) {
        if (second == lease.size() || (first < refreshed.size() && refreshed[first].address < lease[second]->address)) {
            add(refreshed[first].address, refreshed[first].bytes);
            ++first;
        } else if (first == refreshed.size() || lease[second]->address < refreshed[first].address) {
            take(lease[second++]);
        } else {
            if (refreshed[first].range.owner_before(lease[second]) || lease[second].owner_before(refreshed[first].range)) {
                add(refreshed[first].address, refreshed[first].bytes);
                take(lease[second]);
            } else {
                next.push_back(std::move(refreshed[first]));
            }
            ++first;
            ++second;
        }
    }
    refreshed = std::move(next);
    return spans;
}

// Drops imports whose registered range changed or disappeared: their pages may no longer back the
// guest addresses. Walks the imports only when the registry changed since the last walk.
void refreshImports(const Context& context, HostImports& state, const GuestAllocations::Lease& lease) {
    if (state.device != context.device) {
#ifdef _WIN32
        drainSettles(state);
#endif
        while (!state.imports.empty()) {
            auto node = state.imports.extract(state.imports.begin());
            if (state.device != VK_NULL_HANDLE && state.destroyBuffer != nullptr && state.freeMemory != nullptr) {
                auto parked = std::make_shared<RetiredImport>(state.device, state.destroyBuffer, state.freeMemory, std::move(node));
#ifdef _WIN32
                rememberRetiredDirectImport(state, *parked, false, true);
#endif
                parked->Pin();
                state.parked[state.device].push_back(std::move(parked));
                continue;
            }
#ifdef _WIN32
            GuestArena::GuestArenaUnmapAlias_nid_postfix(node.mapped().alias);
#endif
        }
        state.liveBytes = 0;
        state.labelBytes = 0;
        state.failed.clear();
        state.failedJoins.clear();
        state.failedBlocks.clear();
        state.refusals.clear();
        state.evictingRefusals.clear();
        state.gateRefusals.clear();
        forgetTrapRefusals(state);
        forgetWaitingJoins(state);
        state.ceiling = 0;
        state.allocationFailures = 0;
        state.allocationFailed = false;
        state.roomFailed = false;
        state.roomCeiling = 0;
        state.reportNoted = 0;
        state.sparseRunEnds.clear();
        state.sparseRunJoins.clear();
        state.importedAtMap.clear();
        state.device = context.device;
        state.destroyBuffer = context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
        state.freeMemory = context.Function<PFN_vkFreeMemory>("vkFreeMemory");
        state.refreshedRanges.clear();
        state.refreshedWindow = 0;
        state.pendingImports.clear();
        state.growth.clear();
        state.growthFloor = std::numeric_limits<std::uint64_t>::max();
        state.growthDue = false;
        state.heapOwedBytes = 0;
        state.heapOwedFired = false;
        state.refreshedGeneration = 0;
        bumpEpoch(state);
    }
    if (state.destroyBuffer == nullptr) state.destroyBuffer = context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
    if (state.freeMemory == nullptr) state.freeMemory = context.Function<PFN_vkFreeMemory>("vkFreeMemory");
    const auto generation = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    if (generation == state.refreshedGeneration) return;
    state.refreshedGeneration = generation;
    state.gateRefusals.clear();
    forgetTrapRefusalsBefore(state, generation);
    const auto budget = effectiveBudget(context, state);
    const auto window = importWindow.load(std::memory_order_relaxed);
    const bool whole = window == 0 || window != state.refreshedWindow;
    const auto changed = changedSpans(state.refreshedRanges, lease);
    state.refreshedWindow = window;
    auto pending = std::exchange(state.pendingImports, {});
    const auto affected = [&](std::uint64_t base, std::uint64_t bytes) {
        if (whole) return true;
        const auto low = base / window * window;
        const auto high = std::max(low + window, base + bytes);
        const auto found = std::upper_bound(changed.begin(), changed.end(), low, [](std::uint64_t value, const auto& span) { return value < span.second; });
        return found != changed.end() && found->first < high;
    };
    const auto starts = [&](std::uint64_t address) {
        const auto index = leasedIndexContaining(lease, address);
        return index != lease.size() && lease[index]->address == address;
    };
    std::erase_if(state.sparseRunEnds, [&](const auto& entry) { return affected(entry.first, 1) && !starts(entry.first); });
    std::erase_if(state.sparseRunJoins, [&](const auto& entry) { return affected(entry.first, 1) && !starts(entry.first); });
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    std::vector<std::uint64_t> kept;
    static const bool trace = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
    const auto check = [&](std::map<std::uint64_t, HostImport>::iterator it) {
        const bool leased = sameRange(it->second, lease);
        if (leased || stillRegistered(it->second)) {
            if (it->second.unwatched) GuestMemory::Unwatch(it->first, it->second.bytes);
            if (leased) kept.push_back(it->first);
            else state.pendingImports.insert(it->first);
            if (trace && !leased) std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx kept: the range is missing only from an older lease\n", static_cast<unsigned long long>(it->first), static_cast<unsigned long long>(it->second.bytes));
            return std::next(it);
        }
        if (trace && leasedRangeOwner(lease, it->first, it->first + it->second.bytes) != nullptr) std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx retired: the range was mapped again\n", static_cast<unsigned long long>(it->first), static_cast<unsigned long long>(it->second.bytes));
        const auto next = std::next(it);
        noteRetiredUnwatched(unwatched, it->second, lease);
        countRetire(RetireCause::Registry, it->second);
        retireImport(context.device, state, it, lease);
        return next;
    };
    if (whole) {
        for (auto it = state.imports.begin(); it != state.imports.end();) it = check(it);
    } else {
        std::uint64_t unchecked = 0;
        for (const auto& [begin, end] : changed) {
            auto it = state.imports.lower_bound(std::max(begin / window * window, unchecked));
            if (it != state.imports.begin() && std::prev(it)->first >= unchecked && std::prev(it)->first + std::prev(it)->second.bytes > begin) --it;
            while (it != state.imports.end() && it->first / window * window < end) {
                pending.erase(it->first);
                it = check(it);
            }
            unchecked = it == state.imports.end() ? std::numeric_limits<std::uint64_t>::max() : it->first;
        }
        for (const auto base : pending) {
            if (const auto it = state.imports.find(base); it != state.imports.end()) check(it);
        }
    }
    rewatchRetired(state, std::move(unwatched));
    for (auto it = state.failed.begin(); it != state.failed.end();) it = !affected(it->second.base, it->second.bytes) || sameRange(it->second, lease, budget) ? std::next(it) : state.failed.erase(it);
    for (auto it = state.failedJoins.begin(); it != state.failedJoins.end();) it = !affected(it->second.base, it->second.bytes) || sameRun(it->second, joinedRun(lease, it->second.base, it->second.base + it->second.bytes)) ? std::next(it) : state.failedJoins.erase(it);
#ifdef _WIN32
    std::erase_if(state.waitingJoins, [&](const auto& waiting) {
        if (!affected(waiting.first, waiting.second.bytes)) return false;
        const auto run = joinedRun(lease, waiting.first, waiting.first + waiting.second.bytes);
        return run.base != waiting.first || run.bytes != waiting.second.bytes;
    });
#endif
    for (auto it = state.failedBlocks.begin(); it != state.failedBlocks.end();) it = !affected(it->first.first, it->first.second) || sameRun(it->second, exactRun(lease, it->first.first, it->first.second)) ? std::next(it) : state.failedBlocks.erase(it);
    for (auto it = state.refusals.begin(); it != state.refusals.end();) {
        if (!affected(it->first.first, it->first.second) || (stillRefused(state, &it->second, budget) && sameRun(it->second, exactRun(lease, it->first.first, it->first.second)))) {
            ++it;
            continue;
        }
        forgetHot(state, it->first);
        it = state.refusals.erase(it);
    }
    for (auto it = state.evictingRefusals.begin(); it != state.evictingRefusals.end();) it = !affected(it->first.first, it->first.second) || (evictingRefusalCurrent(state, it->second, budget) && sameRun(it->second, exactRun(lease, it->first.first, it->first.second))) ? std::next(it) : state.evictingRefusals.erase(it);
    const auto alignment = context.hostImportAlignment;
    for (auto it = state.growth.begin(); it != state.growth.end();) {
        if (!affected(it->first, it->second.end - it->first)) {
            ++it;
            continue;
        }
        const auto desired = desiredRun(lease, it->first, alignment);
        if (!desired || desired->first != it->first || desired->second != it->second.end || peekImport(state, it->first, it->second.end) != nullptr) {
            it = state.growth.erase(it);
            continue;
        }
        if (it->second.blocked == GrowthBlock::Failed) it->second.blocked = GrowthBlock::Untried;
        ++it;
    }
    for (const auto base : kept) {
        const auto found = state.imports.find(base);
        if (found == state.imports.end() || found->second.joined) continue;
        const auto desired = desiredRun(lease, base, alignment);
        if (!desired || desired->first > base || base + found->second.bytes > desired->second || peekImport(state, desired->first, desired->second) != nullptr) continue;
        auto& run = growthAt(state, desired->first, desired->second)->second;
        if (run.blocked == GrowthBlock::Failed) run.blocked = GrowthBlock::Untried;
    }
    resetGrowthFloor(state);
}

void promoteGrowth(const Context& context, HostImports& state, const GuestAllocations::Lease& lease) {
    state.growthDue = false;
    retiredPinnedReleased.store(false, std::memory_order_release);
    if (state.growth.empty()) return;
    const auto budget = effectiveBudget(context, state);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> due;
    for (const auto& [begin, run] : state.growth) {
        if (run.blocked == GrowthBlock::Untried || run.blocked == GrowthBlock::Held || (run.blocked == GrowthBlock::Budget && (budget > run.budget || pinnedTotal(state) < run.pinnedBytes))) due.emplace_back(begin, run.end);
    }
    const auto owed = [&](std::uint64_t begin, std::uint64_t end) {
        const auto found = state.growth.find(begin);
        return found != state.growth.end() && found->second.end == end ? found : state.growth.end();
    };
    for (const auto& [begin, end] : due) {
        auto found = owed(begin, end);
        if (found == state.growth.end()) continue;
        found->second.blocked = GrowthBlock::Failed;
        importAllocation(context, state, begin, lease, ImportRequester::Build, 0, false);
        found = owed(begin, end);
        if (found == state.growth.end()) continue;
        const auto desired = desiredRun(lease, begin, context.hostImportAlignment);
        if (!desired || desired->first != begin || desired->second != end || peekImport(state, begin, end) != nullptr) {
            state.growth.erase(found);
            continue;
        }
        if (const auto refused = state.refusals.find({begin, end - begin}); found->second.blocked == GrowthBlock::Failed && refused != state.refusals.end()) found->second = GrowthRun{end, GrowthBlock::Budget, refused->second.budget, refused->second.pinnedBytes};
    }
    resetGrowthFloor(state);
    state.growthDue = false;
}

const HostImport* peekImport(const HostImports& state, std::uint64_t begin, std::uint64_t end) {
    auto found = state.imports.upper_bound(begin);
    if (found == state.imports.begin()) return nullptr;
    --found;
    const auto& entry = found->second;
    return begin < entry.base || end > entry.base + entry.bytes ? nullptr : &entry;
}

const HostImport* findImport(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    if (recentImportsEnabled()) {
        if (const auto* recent = recentImport(state, begin, end)) return recent;
    }
    const auto* entry = peekImport(state, begin, end);
    if (entry != nullptr) {
        entry->lastUse = ++state.useCounter;
        noteImportUse(state, *entry, begin, end);
        if (recentImportsEnabled()) rememberImport(state, entry);
    }
    return entry;
}

const HostImport* importAccess(const Context& context, HostImports& state, std::uint64_t begin, std::uint64_t end, const GuestAllocations::Lease& lease, ImportRequester requester) {
    if (!runCovers(lease, begin, end)) return findImport(state, begin, end);
    const auto* entry = importAllocation(context, state, begin, lease, requester, end);
    return entry != nullptr && findImport(state, begin, end) == entry ? entry : nullptr;
}

// Whether the imports need reconciling before a lookup: the registry changed since the last walk.
bool importsStale(const Context& context, const HostImports& state) {
    return state.device != context.device || GuestAllocations::GuestAllocationsGeneration_nid_postfix() != state.refreshedGeneration;
}

bool refreshedFromLoggedChanges(const Context& context, HostImports& state) {
    const auto window = importWindow.load(std::memory_order_relaxed);
    if (state.device != context.device || window == 0 || window != state.refreshedWindow) return false;
    auto& spans = state.loggedChanges;
    spans.clear();
    std::uint64_t current = 0;
    if (!GuestAllocations::GuestAllocationsChangesSince_nid_no_patch(state.refreshedGeneration, spans, current)) return false;
    std::sort(spans.begin(), spans.end());
    std::size_t merged = 0;
    for (const auto& span : spans) {
        if (merged != 0 && span.first <= spans[merged - 1].second) spans[merged - 1].second = std::max(spans[merged - 1].second, span.second);
        else spans[merged++] = span;
    }
    spans.resize(merged);
    const auto touched = [&](std::uint64_t base, std::uint64_t bytes) {
        const auto low = base / window * window;
        const auto high = std::max(low + window, base + bytes);
        const auto found = std::upper_bound(spans.begin(), spans.end(), low, [](std::uint64_t value, const auto& span) { return value < span.second; });
        return found != spans.end() && found->first < high;
    };
    for (const auto& [key, failure] : state.failed) {
        if (touched(failure.base, failure.bytes)) return false;
    }
    for (const auto& [key, failure] : state.failedJoins) {
        if (touched(failure.base, failure.bytes)) return false;
    }
#ifdef _WIN32
    for (const auto& [base, waiting] : state.waitingJoins) {
        if (touched(base, waiting.bytes)) return false;
    }
#endif
    for (const auto& [key, failure] : state.failedBlocks) {
        if (touched(key.first, key.second)) return false;
    }
    for (const auto& [key, refusal] : state.refusals) {
        if (touched(key.first, key.second)) return false;
    }
    for (const auto& [key, refusal] : state.evictingRefusals) {
        if (touched(key.first, key.second)) return false;
    }
    for (const auto& [begin, run] : state.growth) {
        if (touched(begin, run.end - begin)) return false;
    }
    for (const auto& [base, end] : state.sparseRunEnds) {
        if (touched(base, 1)) return false;
    }
    for (const auto& [base, joins] : state.sparseRunJoins) {
        if (touched(base, 1)) return false;
    }
    auto& checked = state.loggedImports;
    checked.clear();
    std::uint64_t unchecked = 0;
    for (const auto& [begin, end] : spans) {
        auto it = state.imports.lower_bound(std::max(begin / window * window, unchecked));
        if (it != state.imports.begin() && std::prev(it)->first >= unchecked && std::prev(it)->first + std::prev(it)->second.bytes > begin) --it;
        for (; it != state.imports.end() && it->first / window * window < end; ++it) checked.push_back(&it->second);
        unchecked = it == state.imports.end() ? std::numeric_limits<std::uint64_t>::max() : it->first;
    }
    const auto walked = checked.size();
    for (const auto base : state.pendingImports) {
        const auto seen = std::lower_bound(checked.begin(), checked.begin() + walked, base, [](const HostImport* entry, std::uint64_t value) { return entry->base < value; });
        if (seen != checked.begin() + walked && (*seen)->base == base) continue;
        if (const auto found = state.imports.find(base); found != state.imports.end()) checked.push_back(&found->second);
    }
    auto& mapped = state.loggedMapped;
    mapped.clear();
    for (const auto* entry : checked) {
        for (const auto& range : entry->ranges) mapped.emplace_back(range);
    }
    const auto local = mapped.empty() ? GuestAllocations::Lease{} : GuestAllocations::GuestAllocationsAcquireMapped_nid_no_patch(mapped);
    mapped.clear();
    for (const auto* entry : checked) {
        if (!sameRange(*entry, local)) return false;
    }
    const auto alignment = context.hostImportAlignment;
    for (const auto* entry : checked) {
        if (entry->unwatched) GuestMemory::Unwatch(entry->base, entry->bytes);
        if (entry->joined) continue;
        const auto desired = desiredRun(local, entry->base, alignment);
        if (!desired || desired->first > entry->base || entry->base + entry->bytes > desired->second || peekImport(state, desired->first, desired->second) != nullptr) continue;
        auto& run = growthAt(state, desired->first, desired->second)->second;
        if (run.blocked == GrowthBlock::Failed) run.blocked = GrowthBlock::Untried;
    }
    resetGrowthFloor(state);
    state.refreshedGeneration = current;
    state.gateRefusals.clear();
    forgetTrapRefusalsBefore(state, current);
    state.pendingImports.clear();
    return true;
}

// The mirror registry: by range base. The map is protected by `mutex` (findMirror runs in a build's
// unlocked stage A, UploadPrepare); the mirrors' contents (fills, refreshes, sweeps) change under
// GuestMemory::GpuMutex only (every completion and every stage B holds it). APS5_NO_LEASE_MIRROR=1
// restores copies.
struct ImageMirrors {
    AgcDriver::Mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    std::map<std::uint64_t, std::shared_ptr<ImageMirror>> entries;
    std::set<std::uint64_t> failed;
    std::uint64_t heapBytes = 0;
    // APS5_PROFILE_DRAW counters, reported every 10 s as [buffers] image mirrors.
    std::uint64_t builds = 0;
    std::uint64_t heapRefills = 0;
    std::uint64_t heapUnwatched = 0;
    // Unwatched writable heaps served by a compared mirror instead (APS5_COMPARE_UNWATCHED_HEAP_MIB):
    // new ones after a heap mirror refused them, and builds that went straight to an existing one.
    std::uint64_t comparedHeaps = 0;
    std::uint64_t comparedHeapReuses = 0;
    // Compared mirrors released when an import covered their range.
    std::uint64_t comparedReleased = 0;
    // Space hits' writable mirror ranges: served by a compare made in the caller's collect epoch, a
    // newer one, or (on a draw committer) one at or after the queue epoch it follows
    // (epochReusedNewer: by a compare from another epoch than the caller's own), or compared
    // (no compare since the caller's epoch began, a driver store since, or GPU writes pending in
    // the range).
    std::uint64_t epochReused = 0;
    std::uint64_t epochReusedNewer = 0;
    std::uint64_t epochCompared = 0;
    std::uint64_t epochNewEpoch = 0;
    std::uint64_t epochStored = 0;
    std::uint64_t epochPending = 0;
    // A sample of the GPU-writes-pending misses (one in EpochPendingSample per thread), by what was
    // pending over the range: only an address-based build's store reach, a written V#'s note, a
    // label, a queued driver store, a storage image with results pending, anything else (a worker's
    // queued label). With the noted range's bytes (written V# or reach) against the mirror range's,
    // and how often each mirror range was hit.
    std::array<std::uint64_t, 6> epochPendingBy{};
    std::uint64_t epochPendingNoted = 0;
    std::uint64_t epochPendingNotedBytes = 0;
    std::uint64_t epochPendingRangeBytes = 0;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> epochPendingRanges;
    std::uint64_t heapImported = 0;
    std::uint64_t heapImportedBytes = 0;
    std::uint64_t subranges = 0;
    std::uint64_t sparseBinds = 0;
    std::uint64_t rebuilds = 0;
    std::uint64_t refreshes = 0;
    std::uint64_t blocksCompared = 0;
    std::uint64_t blocksCopied = 0;
    // blocksCompared and blocksCopied by the kind of mirror range: writable (non-heap) ranges, heap
    // blocks written since the mirror's generation, compared heaps (APS5_COMPARE_UNWATCHED_HEAP_MIB),
    // heaps the write walk could not answer (every block), sparse heaps.
    std::array<std::uint64_t, 5> blocksComparedBy{};
    std::array<std::uint64_t, 5> blocksCopiedBy{};
    // Refreshes that had to wait for recorded work writing the range.
    std::uint64_t syncs = 0;
    // Clean refresh skip (APS5_NO_REFRESH_SKIP_CLEAN unset), for flagged heap runs: refreshed without the sync (skips); kept for
    // a mirror span of the open batch (open), for any other pending write (other), with no recorded
    // write over the run (flagged by something else: none), or for changed or unwatched guest bytes
    // (dirty). The write checks come first, so a run kept for them is not collected twice.
    std::uint64_t cleanSkips = 0;
    std::uint64_t cleanOpen = 0;
    // Open refresh skip (APS5_NO_REFRESH_SKIP_OPEN unset): open-batch mirror spans skipped like submitted ones, the open batch
    // having no render pass and no dispatch run open (counted in cleanSkips as well).
    std::uint64_t cleanOpenSkipped = 0;
    // APS5_NO_UNLOCKED_REFRESH_SYNC unset: a refresh's residual wait for recorded work writing the range,
    // made through SyncThrough's unlocked wait, or (still pending after two) as a locked Sync().
    std::uint64_t unlockedSyncs = 0;
    std::uint64_t lockedSyncs = 0;
    double unlockedSyncMs = 0;
    // Space refresh memo (APS5_NO_SPACE_REFRESH_MEMO unset): space hits served whole by the memo (no heap refresh, the writable
    // mirrors checked in one pass), hits refreshed in full by reason, and the arming outcome.
    std::uint64_t spaceMemoServed = 0;
    std::array<std::uint64_t, 12> spaceMemoMissed{};
    std::uint64_t spaceMemoArmed = 0;
    std::array<std::uint64_t, 4> spaceMemoUnarmed{};
    std::uint64_t spaceMemoMirrorsServed = 0;
    std::uint64_t spaceMemoMirrorsChecked = 0;
    // The writable-mirror space check by outcome (SpaceMemoMiss, plus served), the arms it left,
    // and the hits that left a prepared range with work pending (not armed).
    std::array<std::uint64_t, 12> spaceMirrorMissed{};
    std::uint64_t spaceMirrorServedHits = 0;
    std::uint64_t spaceMirrorArmed = 0;
    std::uint64_t spaceMirrorLeftPending = 0;
    std::uint64_t spaceMirrorArmedRevisit = 0;
    std::uint64_t spaceMirrorRevisited = 0;
    // What armed heap memos revisit on quiet hits, summed over the arms: recheck runs that are
    // unwatched (no write-watch generation) or changed in the arming refresh, runs it flagged (and
    // of their refresh syncs, those that found recorded work pending), runs bumped while it ran;
    // and the runs revisited on quiet hits.
    std::uint64_t spaceRevisitRecheckUnwatched = 0;
    std::uint64_t spaceRevisitRecheckChanged = 0;
    std::uint64_t spaceRevisitFlagged = 0;
    std::uint64_t spaceRevisitSyncsFound = 0;
    std::uint64_t spaceRevisitBumped = 0;
    std::uint64_t spaceRevisitRuns = 0;
    std::uint64_t spaceRevisitArmsEmpty = 0;
    std::uint64_t spaceRevisitKept = 0;
    std::uint64_t spaceRevisitPruned = 0;
    std::uint64_t spaceRevisitPruneStale = 0;
    // Revisit reflag (APS5_NO_REVISIT_REFLAG unset): quiet-hit revisits of runs flagged when the memo armed, by what their
    // flag is now: still flagged (refreshed through their sync) or clear (refreshed as unflagged).
    std::uint64_t spaceRevisitStillFlagged = 0;
    std::uint64_t spaceRevisitUnflagged = 0;
    std::uint64_t cleanOther = 0;
    std::uint64_t cleanNone = 0;
    std::uint64_t cleanDirty = 0;
    std::uint64_t serials = 0;
    std::uint64_t version = 0;
    std::uint64_t pinnedSpace = 0;
    std::uint64_t pinnedVersion = 0;
    std::uint64_t sweeps = 0;
    std::uint64_t heapChecks = 0;
    std::uint64_t evictions = 0;
    std::uint64_t heapRunsBatched = 0;
    std::uint64_t heapRunsPerRun = 0;
    std::uint64_t heapRunsFlagged = 0;
    std::uint64_t heapRunsVerified = 0;
    std::uint64_t heapRunVerifyRaces = 0;
    std::uint64_t heapRunsSkipped = 0;
    std::uint64_t heapRunWatchFull = 0;
    std::uint64_t heapRunWatchVerified = 0;
    std::uint64_t heapRunWatchRaces = 0;
    std::uint64_t dispatchCounter = 0;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

// APS5_PROFILE_DRAW: the parts of one address-based build (see GuestBufferMemory::CountAddressBuild),
// timed on the building thread by AcquireRegistered, summed into the totals with the caller's
// snapshot compares and printed as the [address] line every 10 s.
struct AddressBuildTiming {
    double leaseUs = 0;
    double importsUs = 0;
    double mirrorsUs = 0;
    double compareUs = 0;
    std::uint64_t blocksCompared = 0;
    std::uint64_t blocksCopied = 0;
    // Parts of the above: a space patch attempt after an import change (inside lease), and the heap
    // mirror refresh at the end of the build (inside mirror prepare) with the mirrors or heap runs
    // it walked; rebuilt marks a build that missed the space and ran the full pass.
    double patchUs = 0;
    double heapRefreshUs = 0;
    std::uint64_t heapsRefreshed = 0;
    bool rebuilt = false;
};

AddressBuildTiming& ThreadAddressTiming() {
    thread_local AddressBuildTiming timing;
    return timing;
}

struct AddressBuildTotals {
    AgcDriver::Mutex mutex;
    std::uint64_t builds = 0;
    AddressBuildTiming sums;
    double snapshotsUs = 0;
    AddressBuildTiming slowest;
    double slowestSnapshotsUs = 0;
    double slowestUs = 0;
    BdaResources::TableCacheStats tableSeen;
    AddressSpaceStats spaceSeen;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

AddressBuildTotals& AddressBuilds() {
    static AddressBuildTotals totals;
    return totals;
}

ImageMirrors& Mirrors() {
    static ImageMirrors mirrors;
    return mirrors;
}

using SnapshotCopies = Detail::SnapshotCopies;

SnapshotCopies& SnapshotCopyCache() {
    static SnapshotCopies copies;
    return copies;
}

std::shared_ptr<Buffer> snapshotCopy(const Context& context, std::uint64_t address, std::span<const std::byte> bytes, VkBufferUsageFlags usage, bool& copied) {
    copied = false;
    auto& copies = SnapshotCopyCache();
    std::lock_guard lock(copies.mutex);
    if (copies.device != context.device) {
        copies.Clear();
        copies.device = context.device;
    }
    const SnapshotCopies::Key key{address, bytes.size(), usage};
    if (const auto found = copies.entries.find(key); found != copies.entries.end()) {
        if (std::memcmp(found->second.bytes.data(), bytes.data(), bytes.size()) == 0) {
            copies.recency.splice(copies.recency.end(), copies.recency, found->second.recent);
            return found->second.buffer;
        }
        copies.recency.erase(found->second.recent);
        copies.bytes -= bytes.size();
        copies.entries.erase(found);
    }
    auto buffer = std::make_shared<Buffer>(context, bytes.size(), usage);
    std::memcpy(buffer->Bytes().data(), bytes.data(), bytes.size());
    copied = true;
    if (bytes.size() > SnapshotCopies::Budget) return buffer;
    while (!copies.recency.empty() && (copies.bytes + bytes.size() > SnapshotCopies::Budget || copies.entries.size() >= SnapshotCopies::MaxEntries)) {
        const auto oldest = copies.entries.find(copies.recency.front());
        copies.bytes -= std::get<1>(oldest->first);
        copies.entries.erase(oldest);
        copies.recency.pop_front();
    }
    copies.Insert(key, buffer, bytes);
    return buffer;
}

struct UploadCopies {
    struct SparseSpan {
        std::uint64_t first;
        std::uint64_t last;
        std::uint64_t generation;
    };
    using Spans = std::vector<SparseSpan>;
    using Key = std::tuple<std::uint64_t, std::size_t, VkBufferUsageFlags>;
    using Pieces = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
    AgcDriver::Mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    struct Entry {
        std::shared_ptr<Buffer> buffer;
        std::uint64_t generation = 0;
        Pieces pieces;
        std::shared_ptr<const Spans> sparseSpans;
        std::list<Key>::iterator recent;
    };
    std::map<Key, Entry> entries;
    std::list<Key> recency;
    std::size_t bytes = 0;
};

std::size_t uploadCacheBudget() {
    static const std::size_t bytes = [] {
        const char* value = std::getenv("APS5_UPLOAD_CACHE_MIB");
        return static_cast<std::size_t>(value != nullptr ? std::strtoull(value, nullptr, 10) : 512ull) << 20u;
    }();
    return bytes;
}

std::size_t uploadCacheEntries() {
    static const std::size_t entries = [] {
        const char* value = std::getenv("APS5_UPLOAD_CACHE_ENTRIES");
        const auto parsed = value != nullptr ? std::strtoull(value, nullptr, 10) : 256ull;
        return static_cast<std::size_t>(parsed != 0 ? parsed : 256ull);
    }();
    return entries;
}

enum class UploadOutcome : std::uint8_t { Prepared = 0, Written, Snapshot, Hit, NoEntry, Changed, Untracked, ChangedWhileCopied, Oversize, Inserted, Count };
constexpr std::size_t UploadOutcomes = static_cast<std::size_t>(UploadOutcome::Count);

struct UploadCounters {
    std::array<std::atomic<std::uint64_t>, UploadOutcomes> regions{};
    std::array<std::atomic<std::uint64_t>, UploadOutcomes> bytes{};
    std::atomic<std::uint64_t> overEntries{0};
    std::atomic<std::uint64_t> overBytes{0};
    std::array<std::atomic<std::uint64_t>, 2> refusedCopies{};
    std::array<std::atomic<std::uint64_t>, 2> refusedCopyBytes{};
};

UploadCounters& UploadCounts() {
    static UploadCounters counts;
    return counts;
}

// APS5_PROFILE_DRAW only: every guest buffer region that sits in a refused import and that a build needed, whether the
// upload cache served it or it was copied, widened to whole 64 KiB pages, with the refused run (the import the driver
// refused) it sits in. Copies add to `pending` under `mutex`, a leaf lock: nothing else is taken while it is held.
// The report swaps `pending` out and adds it to `runs`, which only the report touches (under `reportMutex`), so the
// 10 s report never walks or sums while a copy waits. `runs` holds 32 bytes per 64 KiB of each refused run needed in
// the last 60 s.
struct RefusedTouch {
    std::uint64_t runBase = 0;
    std::uint64_t runBytes = 0;
    std::uint32_t count = 0;
};

struct SpanHash {
    std::size_t operator()(const std::pair<std::uint64_t, std::uint64_t>& span) const noexcept {
        return static_cast<std::size_t>(span.first * 0x9e3779b97f4a7c15ull ^ (span.second + 0x632be59bd9b4e019ull + (span.first << 6u)));
    }
};

using RefusedTouches = std::unordered_map<std::pair<std::uint64_t, std::uint64_t>, RefusedTouch, SpanHash>;

struct RefusedCopies {
    AgcDriver::Mutex mutex;
    RefusedTouches pending;
    std::uint64_t dropped = 0;
    AgcDriver::Mutex reportMutex;
    std::map<std::uint64_t, ImportHeat::RunHeat> runs;
    std::uint64_t window = 0;
};

// Distinct page spans held per 10 s batch (about 64 bytes each); spans past the cap are counted as dropped.
constexpr std::size_t RefusedCopySpansHeld = std::size_t{1} << 18u;

RefusedCopies& RefusedCopyLog() {
    static RefusedCopies log;
    return log;
}

// Needs in 60 s that make a refused page or run part of the working set an import should take (APS5_IMPORT_HEAT_MIN_COPIES).
std::uint64_t heatMinCopies() {
    static const std::uint64_t copies = [] {
        const char* value = std::getenv("APS5_IMPORT_HEAT_MIN_COPIES");
        const auto parsed = value != nullptr ? std::strtoull(value, nullptr, 10) : 4ull;
        return parsed != 0 ? parsed : 4ull;
    }();
    return copies;
}

void noteRefusedCopy(std::uint64_t begin, std::uint64_t end, std::pair<std::uint64_t, std::uint64_t> run) {
    if (!importHeatProfiled()) return;
    auto& log = RefusedCopyLog();
    const auto span = ImportHeat::PageSpan(begin, end);
    std::lock_guard lock(log.mutex);
    auto found = log.pending.find(span);
    if (found == log.pending.end()) {
        if (log.pending.size() >= RefusedCopySpansHeld) {
            ++log.dropped;
            return;
        }
        found = log.pending.emplace(span, RefusedTouch{}).first;
    }
    found->second.runBase = run.first;
    found->second.runBytes = run.second;
    ++found->second.count;
}

// APS5_PROFILE_DRAW only: every CPU copy of the last 10 s by region (begin and copied size), for the [upload-cache]
// top copied lines: what kind of copy it was and why the upload cache could not keep it.
enum class CopyKind : std::uint8_t { Refused, NoRefusal, InImport, Snapshot };

struct TopCopy {
    std::uint64_t copies = 0;
    std::uint64_t bytes = 0;
    std::uint64_t untracked = 0;
    std::uint64_t notCacheable = 0;
    CopyKind kind = CopyKind::NoRefusal;
    bool sparse = false;
    bool hostBacked = false;
    bool writable = false;
    bool addressable = false;
    bool aligned = false;
    GuestBufferMemory::RegionOrigin origin = GuestBufferMemory::RegionOrigin::Other;
    std::uint32_t parts = 1;
    std::uint64_t widestBegin = 0;
    std::uint64_t widestBytes = 0;
};

struct TopCopies {
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, TopCopy> regions;
    std::uint64_t dropped = 0;
};

// Distinct regions held per 10 s (about 100 bytes each); regions past the cap are counted as dropped.
constexpr std::size_t TopCopiesHeld = 16384;
constexpr std::size_t TopCopiesShown = 10;

TopCopies& TopCopyLog() {
    static TopCopies log;
    return log;
}

struct TopCopySource {
    GuestBufferMemory::RegionOrigin origin;
    std::uint32_t parts;
    std::uint64_t widestBegin;
    std::uint64_t widestBytes;
};

void noteTopCopy(std::uint64_t begin, std::uint64_t bytes, std::uint64_t bufferBytes, CopyKind kind, bool untracked, bool cacheable, bool sparse, bool hostBacked, bool writable, bool addressable, bool aligned, const TopCopySource& source) {
    auto& log = TopCopyLog();
    std::lock_guard lock(log.mutex);
    const std::pair key{begin, bytes};
    auto found = log.regions.find(key);
    if (found == log.regions.end()) {
        if (log.regions.size() >= TopCopiesHeld) {
            ++log.dropped;
            return;
        }
        found = log.regions.emplace(key, TopCopy{}).first;
    }
    auto& entry = found->second;
    ++entry.copies;
    entry.bytes += bufferBytes;
    if (untracked) ++entry.untracked;
    if (!cacheable) ++entry.notCacheable;
    entry.kind = kind;
    entry.sparse = sparse;
    entry.hostBacked = hostBacked;
    entry.writable = writable;
    entry.addressable = addressable;
    entry.aligned = aligned;
    entry.origin = source.origin;
    entry.parts = source.parts;
    entry.widestBegin = source.widestBegin;
    entry.widestBytes = source.widestBytes;
}

void countUpload(UploadOutcome outcome, std::uint64_t bytes) {
    auto& counts = UploadCounts();
    counts.regions[static_cast<std::size_t>(outcome)].fetch_add(1, std::memory_order_relaxed);
    counts.bytes[static_cast<std::size_t>(outcome)].fetch_add(bytes, std::memory_order_relaxed);
}

UploadCopies& UploadCopyCache() {
    static UploadCopies copies;
    return copies;
}

void resetUploadCache(UploadCopies& copies, VkDevice device) {
    copies.entries.clear();
    copies.recency.clear();
    copies.bytes = 0;
    copies.device = device;
}

std::uint64_t collectUploadWrites(std::uint64_t begin, bool sparse, const UploadCopies::Pieces& backed, std::size_t bytes) {
    if (!GuestMemory::WriteWatched()) return 0;
    if (!sparse) return GuestMemory::CollectWrites(begin, bytes);
    std::uint64_t generation = 0;
    for (const auto& [first, last] : backed) {
        generation = GuestMemory::CollectWrites(first, static_cast<std::size_t>(last - first));
        if (generation == 0) return 0;
    }
    return generation;
}

bool uploadUnchanged(std::uint64_t begin, bool sparse, const UploadCopies::Pieces& backed, std::size_t bytes, std::uint64_t generation) {
    if (generation == 0) return false;
    if (!sparse) return GuestMemory::CollectWritesUncached(begin, bytes) != 0 && GuestMemory::UnchangedSince(begin, bytes, generation);
    for (const auto& [first, last] : backed) {
        const auto size = static_cast<std::size_t>(last - first);
        if (GuestMemory::CollectWritesUncached(first, size) == 0 || !GuestMemory::UnchangedSince(first, size, generation)) return false;
    }
    return true;
}

std::shared_ptr<Buffer> findUploaded(const Context& context, std::uint64_t begin, bool sparse, const UploadCopies::Pieces& backed, std::size_t bytes, VkBufferUsageFlags usage, std::uint64_t& generation) {
    generation = 0;
    if (uploadCacheBudget() == 0) return nullptr;
    auto& copies = UploadCopyCache();
    const UploadCopies::Key key{begin, bytes, usage};
    {
        std::lock_guard lock(copies.mutex);
        if (copies.device != context.device) {
            resetUploadCache(copies, context.device);
            return nullptr;
        }
        const auto found = copies.entries.find(key);
        if (found == copies.entries.end() || found->second.pieces != backed) return nullptr;
        generation = found->second.generation;
    }
    if (!uploadUnchanged(begin, sparse, backed, bytes, generation)) return nullptr;
    std::lock_guard lock(copies.mutex);
    const auto found = copies.entries.find(key);
    if (found == copies.entries.end() || found->second.generation != generation) return nullptr;
    copies.recency.splice(copies.recency.end(), copies.recency, found->second.recent);
    return found->second.buffer;
}

void observeSparseSpans(const UploadCopies::Pieces& pieces, UploadCopies::Spans& spans) {
    constexpr std::uint64_t blockBytes = 64 * 1024;
    spans.clear();
    for (const auto& [first, last] : pieces) {
        const auto generation = GuestMemory::CollectWritesUncached(first, last - first);
        if (generation || last - first <= blockBytes || !GuestMemory::WriteWatched()) {
            spans.push_back({first, last, generation});
            continue;
        }
        for (auto address = first; address < last;) {
            const auto bytes = std::min(blockBytes - address % blockBytes, last - address);
            const auto stamp = GuestMemory::CollectWritesUncached(address, bytes);
            if (address != first && (spans.back().generation == 0) == (stamp == 0)) {
                spans.back().last = address + bytes;
                spans.back().generation = std::min(spans.back().generation, stamp);
            } else {
                spans.push_back({address, address + bytes, stamp});
            }
            address += bytes;
        }
    }
}

std::shared_ptr<Buffer> refreshSparseUpload(const Context& context, const UploadCopies::Key& key, const UploadCopies::Pieces& pieces, UploadCopies::Spans& spans) {
    auto& copies = UploadCopyCache();
    std::shared_ptr<Buffer> buffer;
    bool exclusive = false;
    {
        std::lock_guard lock(copies.mutex);
        if (copies.device != context.device) return nullptr;
        const auto found = copies.entries.find(key);
        if (found == copies.entries.end() || !found->second.sparseSpans || found->second.pieces != pieces) return nullptr;
        spans = *found->second.sparseSpans;
        exclusive = (std::get<2>(key) & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) == 0 && found->second.buffer.use_count() == 1;
        buffer = found->second.buffer;
        if (exclusive) {
            copies.bytes -= std::get<1>(key);
            copies.recency.erase(found->second.recent);
            copies.entries.erase(found);
        }
    }

    const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::BufferUpload);
    const auto target = buffer->Bytes();
    const auto begin = std::get<0>(key);
    const bool copyUntracked = exclusive && std::none_of(spans.begin(), spans.end(), [](const auto& span) { return span.generation != 0; });
    if (!copyUntracked) {
        for (const auto& [first, last] : pieces) {
            GuestMemory::GuardRead(first, last - first);
            GuestMemory::FlushGpuWrites(first, last - first);
        }
    }
    std::size_t compared = 0, copied = 0, tracked = 0;
    for (auto& [first, last, generation] : spans) {
        const auto size = static_cast<std::size_t>(last - first);
        const auto previous = generation;
        if (copyUntracked) {
            generation = GuestMemory::CollectWritesUncached(first, size);
            GuestMemory::Read(first, target.subspan(first - begin, size));
            copied += size;
            continue;
        }
        generation = GuestMemory::CollectWritesUncached(first, size);
        if (previous && generation && GuestMemory::UnchangedSince(first, size, previous)) {
            tracked += size;
            continue;
        }
        constexpr std::size_t refreshBytes = 256 * 1024;
        for (auto address = first; address < last;) {
            const auto count = exclusive ? std::min<std::uint64_t>(refreshBytes, last - address) : last - address;
            const auto chunk = target.subspan(address - begin, count);
            compared += count;
            if (GuestMemory::CompareMapped(address, chunk) != GuestMemory::Compare::Equal) {
                if (!exclusive) return nullptr;
                GuestMemory::Read(address, chunk);
                copied += count;
            }
            address += count;
        }
    }
    static const bool trace = std::getenv("APS5_TRACE_BIGBUF") != nullptr;
    if (trace) std::fprintf(stderr, "[sparse-refresh] begin=%llx bytes=%zu exclusive=%d tracked=%zu compared=%zu copied=%zu\n", static_cast<unsigned long long>(std::get<0>(key)), std::get<1>(key), exclusive, tracked, compared, copied);
    AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::BufferUpload, copied);
    return buffer;
}

bool insertUploaded(const Context& context, std::uint64_t begin, const UploadCopies::Pieces& backed, std::size_t bytes, VkBufferUsageFlags usage, const std::shared_ptr<Buffer>& buffer, std::uint64_t generation, std::shared_ptr<const UploadCopies::Spans> sparseSpans = {}) {
    const auto budget = uploadCacheBudget();
    if (budget == 0 || (!generation && !sparseSpans) || bytes > budget) return false;
    auto& copies = UploadCopyCache();
    const UploadCopies::Key key{begin, bytes, usage};
    std::lock_guard lock(copies.mutex);
    if (copies.device != context.device) resetUploadCache(copies, context.device);
    if (const auto found = copies.entries.find(key); found != copies.entries.end()) {
        copies.recency.erase(found->second.recent);
        copies.bytes -= std::get<1>(found->first);
        copies.entries.erase(found);
    }
    while (!copies.recency.empty() && (copies.bytes + bytes > budget || copies.entries.size() >= uploadCacheEntries())) {
        (copies.entries.size() >= uploadCacheEntries() ? UploadCounts().overEntries : UploadCounts().overBytes).fetch_add(1, std::memory_order_relaxed);
        const auto oldest = copies.entries.find(copies.recency.front());
        copies.bytes -= std::get<1>(oldest->first);
        copies.entries.erase(oldest);
        copies.recency.pop_front();
    }
    copies.recency.push_back(key);
    copies.entries.emplace(key, UploadCopies::Entry{buffer, generation, backed, std::move(sparseSpans), std::prev(copies.recency.end())});
    copies.bytes += bytes;
    return true;
}

void forgetUploaded(const Context& context, std::uint64_t begin, std::size_t bytes, VkBufferUsageFlags usage) {
    auto& copies = UploadCopyCache();
    std::lock_guard lock(copies.mutex);
    if (copies.device != context.device) return;
    const UploadCopies::Key key{begin, bytes, usage};
    if (const auto found = copies.entries.find(key); found != copies.entries.end()) {
        copies.recency.erase(found->second.recent);
        copies.bytes -= std::get<1>(found->first);
        copies.entries.erase(found);
    }
}

bool mirrorsEnabled() {
    static const bool disabled = std::getenv("APS5_NO_LEASE_MIRROR") != nullptr;
    return !disabled;
}

std::atomic<std::uint64_t> heapMirrorMemoryLimit{std::numeric_limits<std::uint64_t>::max()};

std::atomic<std::int64_t> heapMirrorLimitLoweredMs{0};

std::uint64_t heapMirrorBudget() {
    auto limit = heapMirrorMemoryLimit.load(std::memory_order_acquire);
    if (limit != std::numeric_limits<std::uint64_t>::max()) {
        const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (nowMs - heapMirrorLimitLoweredMs.load(std::memory_order_acquire) >= 30000 && heapMirrorMemoryLimit.compare_exchange_strong(limit, std::numeric_limits<std::uint64_t>::max(), std::memory_order_acq_rel)) limit = std::numeric_limits<std::uint64_t>::max();
    }
    if (const auto test = testHeapMirrorBudget.load(std::memory_order_acquire); test != 0) return std::min(test, limit);
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_HEAP_MIRROR_MIB");
        return (value ? std::strtoull(value, nullptr, 10) : 24576ull) << 20u;
    }();
    return std::min(bytes, limit);
}

std::string heapMirrorError(std::uint64_t address, std::uint64_t bytes, std::uint64_t held, std::string_view reason) {
    constexpr std::string_view prefix = "AGC graphics: ";
    if (reason.starts_with(prefix)) reason.remove_prefix(prefix.size());
    char where[64];
    std::snprintf(where, sizeof(where), "heap mirror of 0x%llx+0x%llx: ", static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes));
    char holding[96];
    std::snprintf(holding, sizeof(holding), "; heap mirrors hold %llu MiB of %llu MiB (APS5_HEAP_MIRROR_MIB)", static_cast<unsigned long long>(held >> 20u), static_cast<unsigned long long>(heapMirrorBudget() >> 20u));
    return std::string(prefix) + where + std::string(reason) + holding;
}

void sweepMirrors(std::uint64_t neededBytes = 0, std::uint64_t protectAddress = 0);

void unlistMirror(ImageMirrors& state, ImageMirror& mirror) {
    if (!mirror.listed) return;
    state.heapBytes -= mirror.accounted;
    mirror.listed = false;
}

struct JoinedHeapRange {
    std::vector<std::weak_ptr<const GuestAllocations::Range>> members;
    std::shared_ptr<const GuestAllocations::Range> range;
};

struct JoinedHeapRanges {
    std::mutex mutex;
    std::map<std::uint64_t, JoinedHeapRange> entries;
};

JoinedHeapRanges& JoinedHeaps() {
    static JoinedHeapRanges ranges;
    return ranges;
}

bool releaseExpiredJoinedHeaps() {
    std::vector<std::shared_ptr<const GuestAllocations::Range>> released;
    {
        auto& joined = JoinedHeaps();
        std::lock_guard lock(joined.mutex);
        for (auto it = joined.entries.begin(); it != joined.entries.end();) {
            const auto& members = it->second.members;
            if (std::none_of(members.begin(), members.end(), [](const auto& member) { return member.expired(); })) {
                ++it;
                continue;
            }
            released.push_back(std::move(it->second.range));
            it = joined.entries.erase(it);
        }
    }
    return !released.empty();
}

std::uint64_t blockBytes(const GuestRuns& runs) {
    constexpr std::uint64_t block = ResidentBuffer::BlockBytes;
    std::uint64_t blocks = 0;
    std::uint64_t last = 0;
    bool any = false;
    for (const auto& [first, end] : runs) {
        if (first >= end) continue;
        auto index = first / block;
        if (any && index == last) ++index;
        if (index <= (end - 1) / block) blocks += (end - 1) / block - index + 1;
        last = (end - 1) / block;
        any = true;
    }
    return blocks * block;
}

void reserveHeapBytes(std::uint64_t address, std::uint64_t bytes, std::uint64_t need) {
    auto& state = Mirrors();
    for (int attempt = 0;; ++attempt) {
        {
            std::lock_guard lock(state.mutex);
            std::uint64_t held = state.heapBytes;
            if (const auto found = state.entries.find(address); found != state.entries.end() && found->second->heap && found->second->listed) held -= found->second->accounted;
            if (held + need <= heapMirrorBudget()) {
                state.heapBytes += need;
                return;
            }
            if (attempt != 0 && (held == 0 || heapMirrorBudget() < HeapMirrorSlabBudget()) && held + need <= HeapMirrorSlabBudget()) {
                state.heapBytes += need;
                return;
            }
            if (attempt != 0) throw std::runtime_error(heapMirrorError(address, bytes, held, "past the budget"));
        }
        sweepMirrors(need, address);
    }
}

bool shrinkHeapMirrorBudget(const std::runtime_error& error) {
    constexpr std::uint64_t step = std::uint64_t{256} << 20u;
    if (dynamic_cast<const HeapMirrorSlabRefused*>(&error) == nullptr) return false;
    auto& state = Mirrors();
    std::uint64_t held = 0;
    {
        std::lock_guard lock(state.mutex);
        held = state.heapBytes;
    }
    if (held <= step) return false;
    heapMirrorLimitLoweredMs.store(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(), std::memory_order_release);
    heapMirrorMemoryLimit.store(held - step, std::memory_order_release);
    std::fprintf(stderr, "[gpu] device memory refused a heap mirror slab; heap mirror budget lowered to %llu MiB\n", static_cast<unsigned long long>((held - step) >> 20u));
    return true;
}

void growResident(ImageMirror& mirror, const GuestRuns& runs) {
    if (mirror.resident == nullptr) return;
    const auto need = mirror.resident->UnboundBytes(runs);
    if (need == 0) return;
    auto& state = Mirrors();
    bool counted = false;
    for (int attempt = 0; !counted; ++attempt) {
        {
            std::lock_guard lock(state.mutex);
            if (!mirror.listed) break;
            if (state.heapBytes + need <= heapMirrorBudget() || (attempt != 0 && (state.heapBytes <= mirror.accounted || heapMirrorBudget() < HeapMirrorSlabBudget()) && state.heapBytes + need <= HeapMirrorSlabBudget())) {
                state.heapBytes += need;
                mirror.accounted += need;
                counted = true;
                break;
            }
            if (attempt != 0) throw std::runtime_error(heapMirrorError(mirror.base, mirror.reserved, state.heapBytes, "past the budget"));
        }
        sweepMirrors(need, mirror.base);
    }
    bool waive = false;
    for (int attempt = 0;; ++attempt) try {
        const WaiveHeapMirrorSlabRefusal waived(waive);
        mirror.resident->Bind(runs);
        break;
    } catch (const std::runtime_error& error) {
        if (attempt < 8 && shrinkHeapMirrorBudget(error)) {
            sweepMirrors(need, mirror.base);
            continue;
        }
        if (!waive && dynamic_cast<const HeapMirrorSlabRefused*>(&error) != nullptr) {
            waive = true;
            continue;
        }
        std::uint64_t held = 0;
        {
            std::lock_guard lock(state.mutex);
            if (counted && mirror.listed) {
                state.heapBytes -= need;
                mirror.accounted -= need;
            }
            held = state.heapBytes;
        }
        throw std::runtime_error(heapMirrorError(mirror.base, mirror.reserved, held, error.what()));
    }
}

std::uint64_t mirrorStart(const ImageMirror& mirror) {
    return mirror.resident != nullptr ? mirror.resident->Origin() : mirror.base;
}

VkBuffer mirrorHandle(const ImageMirror& mirror) {
    return mirror.resident != nullptr ? mirror.resident->Handle() : mirror.buffer->Handle();
}

VkDeviceAddress mirrorAddress(const ImageMirror& mirror) {
    return mirror.resident != nullptr ? mirror.resident->DeviceAddress() : mirror.buffer->DeviceAddress();
}

bool sameRange(const std::weak_ptr<const GuestAllocations::Range>& mirrored, const std::shared_ptr<const GuestAllocations::Range>& range) {
    return !mirrored.owner_before(range) && !range.owner_before(mirrored);
}

// One 64 KiB (or shorter, at a range's ends) block of a writable mirror to compare with guest memory.
struct RefreshBlock {
    ImageMirror* mirror;
    std::uint64_t address;
    std::size_t length;
    std::uint64_t generation = 0;
    std::uint8_t fill = 0;
    mutable bool unchanged = false;
    // Set by compareBlock: the block's bytes went to the mirror (for the counts by mirror kind).
    mutable bool copied = false;
};

constexpr std::uint8_t SparseCopy = 1;
constexpr std::uint8_t SparseZero = 2;

// Compares a block's guest bytes with the mirror's shadow and copies a changed block into the device
bool compareBlockBytes(const RefreshBlock& block) {
    const auto offset = static_cast<std::size_t>(block.address - block.mirror->base);
    const auto* guest = reinterpret_cast<const std::byte*>(block.address);
    if (block.mirror->resident != nullptr) {
        auto* target = block.mirror->resident->Block(block.address);
        if (block.fill == SparseZero) {
            if (target != nullptr) std::memset(target, 0, block.length);
            return true;
        }
        const auto index = static_cast<std::size_t>(block.address / 65536 - block.mirror->base / 65536);
        if (target != nullptr && block.fill == 0 && block.generation != 0 && std::memcmp(target, guest, block.length) == 0) {
            block.mirror->generations[index] = block.generation;
            block.unchanged = true;
            return false;
        }
        if (target != nullptr) std::memcpy(target, guest, block.length);
        if (block.fill == 0) block.mirror->generations[index] = block.generation;
        return target != nullptr;
    }
    if (block.fill != 0) {
        auto* target = block.mirror->buffer->Bytes().data() + offset;
        if (block.fill == SparseZero) std::memset(target, 0, block.length);
        else std::memcpy(target, guest, block.length);
        AgcDriver::PerformanceTrace::Transferred(block.mirror->heap ? AgcDriver::TransferReason::ResidentMirror : AgcDriver::TransferReason::InputMirror, block.length);
        return true;
    }
    if (block.mirror->heap) {
        const auto index = static_cast<std::size_t>(block.address / 65536 - block.mirror->base / 65536);
        auto* target = block.mirror->buffer->Bytes().data() + offset;
        const bool same = block.generation != 0 && std::memcmp(target, guest, block.length) == 0;
        if (!same) {
            std::memcpy(target, guest, block.length);
            AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::ResidentMirror, block.length);
        }
        block.mirror->generations[index] = block.generation;
        return !same;
    }
    if (std::memcmp(block.mirror->shadow.data() + offset, guest, block.length) == 0) return false;
    std::memcpy(block.mirror->buffer->Bytes().data() + offset, guest, block.length);
    std::memcpy(block.mirror->shadow.data() + offset, guest, block.length);
    AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::InputMirror, block.length);
    return true;
}

bool compareBlock(const RefreshBlock& block) {
    block.copied = compareBlockBytes(block);
    return block.copied;
}

class RefreshPool {
public:
    static RefreshPool& Get() {
        if (instance == nullptr) instance = new RefreshPool;
        return *instance;
    }

    static void Shutdown() {
        delete std::exchange(instance, nullptr);
    }

    // Compares `blocks` and returns how many were copied.
    std::uint64_t Run(std::span<const RefreshBlock> blocks) {
        // Small jobs are not worth waking the helpers (a sub-range refresh at Upload is a few blocks).
        if (helpers == 0 || blocks.size() < 8) {
            std::uint64_t copied = 0;
            for (const auto& block : blocks) copied += compareBlock(block) ? 1 : 0;
            return copied;
        }
        // Every caller holds the device lock today; the pool serializes its jobs regardless.
        std::lock_guard running(runMutex);
        {
            std::lock_guard lock(mutex);
            job = blocks;
            next.store(0, std::memory_order_relaxed);
            copiedBlocks.store(0, std::memory_order_relaxed);
            finished = 0;
            ++serial;
        }
        wake.notify_all();
        work(blocks);
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return finished == helpers; });
        job = {};
        return copiedBlocks.load(std::memory_order_relaxed);
    }

private:
    RefreshPool() {
        static const bool disabled = std::getenv("APS5_NO_PARALLEL_MIRROR_REFRESH") != nullptr;
        const char* text = std::getenv("APS5_MIRROR_REFRESH_THREADS");
        const auto requested = text != nullptr ? std::atoi(text) : 3;
        const auto wanted = disabled ? 0u : static_cast<unsigned>(std::clamp(requested, 0, 16));
        for (unsigned i = 0; i < wanted; ++i) {
            threads.push_back(Libc::StartHostJThread([this](std::stop_token token) {
                CpuTopology::PinHelperThread("mirror refresh");
                helper(token);
            }));
            ++helpers;
        }
    }

    // Takes blocks until none is left.
    void work(std::span<const RefreshBlock> blocks) {
        std::uint64_t copied = 0;
        for (auto index = next.fetch_add(1, std::memory_order_relaxed); index < blocks.size(); index = next.fetch_add(1, std::memory_order_relaxed)) copied += compareBlock(blocks[index]) ? 1 : 0;
        copiedBlocks.fetch_add(copied, std::memory_order_relaxed);
    }

    void helper(std::stop_token token) {
        std::uint64_t seen = 0;
        for (;;) {
            std::span<const RefreshBlock> blocks;
            {
                std::unique_lock lock(mutex);
                if (!wake.wait(lock, token, [&] { return serial != seen; })) return;
                seen = serial;
                blocks = job;
            }
            work(blocks);
            {
                std::lock_guard lock(mutex);
                ++finished;
            }
            done.notify_all();
        }
    }

    inline static RefreshPool* instance = nullptr;
    unsigned helpers = 0;
    AgcDriver::Mutex runMutex;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::condition_variable done;
    std::span<const RefreshBlock> job;
    std::uint64_t serial = 0;
    unsigned finished = 0;
    std::atomic<std::size_t> next{0};
    std::atomic<std::uint64_t> copiedBlocks{0};
    std::vector<std::jthread> threads;
};

// syncRange's wait for recorded work still writing the range after the flush hook runs through
// SyncThrough's unlocked wait; APS5_NO_UNLOCKED_REFRESH_SYNC makes it a full Sync() under the GpuMutex.
bool unlockedRefreshSync() {
    return !RuntimeSwitches::Set(RuntimeSwitch::NoUnlockedRefreshSync);
}

// The device-lock work before [address, address + bytes) of a writable mirror can be compared with
// guest memory: recorded GPU work that writes the range (a descriptor dispatch bound to a sub-range)
// completes first, so its results reach the guest and the shadow before the compare and no batch
// writes a block being replaced; GPU reads of the mirror by earlier recorded work (an address-based
// dispatch whose lease is released at completion) see the newer bytes, as they would on hardware.
void syncRange(std::uint64_t address, std::uint64_t bytes) {
    // Named for the [hooksync] attribution: the flush goes through the hook, which waits when
    // recorded work notes a write inside the range (a descriptor written inside a writable exe
    // range; the lease itself maps the range read-only). The access is the whole range.
    const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::MirrorRefresh);
    GuestMemory::FlushGpuWrites(address, static_cast<std::size_t>(bytes));
    auto& state = Mirrors();
    if (auto* recorder = Recorder::Active(); recorder != nullptr && recorder->PendingWriteOverlaps(address, static_cast<std::size_t>(bytes))) {
        ++state.syncs;
        if (unlockedRefreshSync()) {
            // The batches up to the newest one writing the range, waited for without the GpuMutex
            // when this is the outermost acquisition (the hook above waits the same way at this
            // point); a completion may note the range again, so a second try, then a full Sync().
            const auto started = std::chrono::steady_clock::now();
            for (int attempt = 0; attempt < 2 && recorder->PendingWriteOverlaps(address, static_cast<std::size_t>(bytes)); ++attempt) {
                Recorder::CountSync(4);
                recorder->SyncThrough(address, static_cast<std::size_t>(bytes), true);
                recorder = Recorder::Active();
                if (recorder == nullptr) break;
            }
            ++state.unlockedSyncs;
            state.unlockedSyncMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            if (recorder != nullptr && recorder->PendingWriteOverlaps(address, static_cast<std::size_t>(bytes))) {
                ++state.lockedSyncs;
                Recorder::CountSync(4);
                recorder->Sync();
            }
        } else {
            Recorder::CountSync(4);
            recorder->Sync();
        }
    }
    ++state.refreshes;
}

void prepareRange(std::uint64_t address, std::uint64_t bytes) {
    Require(GuestMemory::Accessible(reinterpret_cast<const void*>(address), static_cast<std::size_t>(bytes)), "image mirror range became inaccessible");
    syncRange(address, bytes);
}

void syncHeapRange(std::uint64_t address, std::uint64_t bytes, std::span<ImageMirror* const> mirrors) {
    const bool resident = !mirrors.empty() && std::all_of(mirrors.begin(), mirrors.end(), [](const ImageMirror* mirror) { return mirror->resident != nullptr; });
    if (publishing == nullptr || !resident || !StorageTexture::MirrorPublishEnabled()) {
        if (publishing != nullptr && !resident && StorageTexture::MirrorPublishEnabled() && StorageTexture::AnyPendingOverlaps(std::array<std::pair<std::uint64_t, std::uint64_t>, 1>{{{address, address + bytes}}})) StorageTexture::NoteMirrorPublishFallback(StorageTexture::MirrorFallback::Copied, bytes);
        syncRange(address, bytes);
        return;
    }
    std::vector<std::shared_ptr<StorageTexture>> deferred;
    const auto since = GuestMemory::TrackerGeneration();
    {
        const StorageTexture::MirrorPublishScope scope(deferred, address, static_cast<std::size_t>(bytes));
        syncRange(address, bytes);
    }
    for (auto& image : deferred) {
        const auto imageBegin = image->Descriptor().baseAddress;
        const auto imageEnd = imageBegin + image->GuestBytes();
        for (auto* mirror : mirrors) {
            if (imageBegin < mirror->base + mirror->bytes && mirror->base < imageEnd) publishing->push_back({image, mirror->base, mirror->serial, since});
        }
    }
}

void prepareHeapRange(std::uint64_t address, std::uint64_t bytes, std::span<ImageMirror* const> mirrors) {
    Require(GuestMemory::Accessible(reinterpret_cast<const void*>(address), static_cast<std::size_t>(bytes)), "image mirror range became inaccessible");
    syncHeapRange(address, bytes, mirrors);
}

bool prepareRefresh(ImageMirror& mirror, std::uint64_t address, std::uint64_t bytes) {
    if ((!mirror.writable && !mirror.heap) || bytes == 0) return false;
    prepareRange(address, bytes);
    return true;
}

void appendBlocks(std::vector<RefreshBlock>& blocks, ImageMirror& mirror, std::uint64_t address, std::uint64_t bytes) {
    constexpr std::uint64_t block = 65536;
    const auto end = address + bytes;
    for (auto at = address; at < end;) {
        const auto next = std::min(end, (at / block + 1) * block);
        blocks.push_back({&mirror, at, static_cast<std::size_t>(next - at)});
        at = next;
    }
}

// Compares the gathered blocks (of one or many mirrors) and counts them.
void bindHeapBlocks(std::span<const RefreshBlock> blocks) {
    std::vector<std::pair<ImageMirror*, GuestRuns>> wanted;
    for (const auto& block : blocks) {
        if (block.mirror->resident == nullptr || block.fill == SparseZero) continue;
        if (block.mirror->resident->Block(block.address) == nullptr && GuestBytesZero(block.address, block.address + block.length)) continue;
        if (wanted.empty() || wanted.back().first != block.mirror) {
            const auto found = std::find_if(wanted.begin(), wanted.end(), [&](const auto& entry) { return entry.first == block.mirror; });
            if (found == wanted.end()) wanted.emplace_back(block.mirror, GuestRuns{});
            else std::rotate(found, std::next(found), wanted.end());
        }
        auto& runs = wanted.back().second;
        if (!runs.empty() && runs.back().second == block.address) runs.back().second = block.address + block.length;
        else runs.emplace_back(block.address, block.address + block.length);
    }
    for (auto& [mirror, runs] : wanted) {
        std::sort(runs.begin(), runs.end());
        growResident(*mirror, runs);
    }
}

void compareBlocks(std::span<const RefreshBlock> blocks) {
    if (blocks.empty()) return;
    bindHeapBlocks(blocks);
    const auto copied = RefreshPool::Get().Run(blocks);
    for (const auto& block : blocks) {
        if (!block.unchanged && block.mirror->resident != nullptr && block.mirror->resident->Block(block.address) != nullptr) block.mirror->resident->MarkChanged(block.address, block.address + block.length);
    }
    auto& state = Mirrors();
    state.blocksCompared += blocks.size();
    state.blocksCopied += copied;
    for (const auto& block : blocks) {
        const std::size_t kind = block.fill != 0 ? 4 : !block.mirror->heap ? 0 : block.generation != 0 ? 1 : block.mirror->compared ? 2 : 3;
        ++state.blocksComparedBy[kind];
        if (block.copied) ++state.blocksCopiedBy[kind];
    }
}

// Brings [address, address + bytes) of a writable mirror up to date with guest memory.
void refreshMirror(ImageMirror& mirror, std::uint64_t address, std::uint64_t bytes) {
    if (!prepareRefresh(mirror, address, bytes)) return;
    std::vector<RefreshBlock> blocks;
    appendBlocks(blocks, mirror, address, bytes);
    compareBlocks(blocks);
}

// A space hit prepares and compares each writable (non-heap) mirror range at most once per collect
// epoch (see GuestMemory::BumpCollectEpoch), as CollectWrites walks a block at most once per epoch.
// These ranges are image sections the write watch cannot cover, so a compare is the only way to see
// a guest CPU store in them. A store landing after that compare is taken by the first build of the
// next epoch, which starts at the queue's next ordering point (a submission, a WAIT_REG_MEM the CPU
// may have satisfied, a drain): the order hardware gives a CPU write racing GPU work. Epochs are
// numbered from one global counter, so the bump that began a newer epoch came after the bump that
// began the caller's: a compare made in a newer epoch, on any queue worker, saw every store the
// caller's epoch must see and serves it too. Without that, workers in different epochs took turns
// recomparing every range. What can change the range inside the epoch is compared again: a driver
// store (a write-back, a flushed GPU result, a label; every one is stamped, DriverStoredOverEach),
// and GPU writes still pending in the range (recorded work writing it, a queued label, a storage
// image result waiting to be stored), whose preparation must run before the range is read. A
// thread without an epoch of its own (CollectEpoch 0) and APS5_NO_COLLECT_MEMO=1 compare every
// time.

// Unless APS5_NO_SPACE_REFRESH_MEMO is set, a space hit skips what the last one proved has nothing to do, in one
// check per space instead of one per heap run or writable mirror. The heap runs: the last full
// refresh in the same collect epoch of this thread left every run settled (watched, nothing to
// recheck, no run that needed a sync), and since then no write was noted over the runs (the
// space's write subscription did not move: no CPU write a walk found, no driver store, unwatch,
// forget, release or import), no recorded write, label, queued store or sample dump was noted
// over them (the recorder's recent-notes ring; stores into a heap mirror itself excepted, as a
// clean refresh skips them), no storage image result or live unit shadow came to overlap them,
// and this thread queued no label over them. The full refresh would then visit no run, or visit
// runs it skips. The writable (compared) mirrors keep the per-mirror epoch memo, with its pending
// checks made once for the whole space: when the last hit found every memoable range compared in
// this epoch with nothing pending, and nothing was noted over them since (as above, mirror spans
// included), each range only needs the driver-store check (one lock for all of them).
// Unless APS5_NO_MIRROR_MEMO_REVISIT is set (and with the space memo), the space mirror memo also arms when a
// few writable mirrors are still pending (at most MirrorRevisitLimit, and at most half of them). It
// remembers those and checks them one by one on quiet hits, as the heap memo's revisit list does,
// while its quiet check covers the other mirrors' spans only. Without it one mirror that stays
// pending (written every frame) keeps the memo unarmed for every other mirror of the space.
constexpr std::size_t MirrorRevisitLimit = 8;
bool mirrorMemoRevisit() {
    static const bool enabled = std::getenv("APS5_NO_MIRROR_MEMO_REVISIT") == nullptr;
    return enabled;
}

bool spaceRefreshMemo() {
    static const bool enabled = std::getenv("APS5_NO_SPACE_REFRESH_MEMO") == nullptr;
    return enabled;
}

// Unless APS5_NO_REVISIT_PRUNE is set, a quiet hit's revisit drops from the armed memo the unflagged runs it found
// unchanged since their verification, as the next full refresh would drop them from the watch's
// recheck list. Any later write over them bumps the subscription (the next hit misses the memo), and
// any store noted over the heap spans after the mark fails the quiet check.
bool revisitPrune() {
    static const bool enabled = std::getenv("APS5_NO_REVISIT_PRUNE") == nullptr;
    return enabled;
}

// Unless APS5_NO_REVISIT_REFLAG is set, a quiet hit looks again at whether each run flagged when the memo armed is
// still flagged (pending writes, recorded work, storage images, unit shadows, own queued labels over
// it). A run whose flag has cleared is refreshed as a full refresh refreshes an unflagged run (no
// sync: nothing pending writes it), so with the revisit prune it drops out of the revisit list once
// found unchanged, rather than being synced on every hit until the memo arms again.
bool revisitReflag() {
    static const bool enabled = std::getenv("APS5_NO_REVISIT_REFLAG") == nullptr;
    return enabled;
}

enum class SpaceMemoMiss : std::uint8_t { NotArmed = 0, Epoch, Context, Recorder, Watch, Notes, Lost, Labels, Images, Units, Count };
constexpr const char* SpaceMemoMissNames[static_cast<std::size_t>(SpaceMemoMiss::Count)] = {"not armed", "epoch", "unwatch/mapping/forget", "recorder", "write subscription", "noted write", "ring lost", "own queued label", "storage image", "unit shadow"};
enum class SpaceMemoUnarmed : std::uint8_t { NoEpoch = 0, NotWatched, NotSettled, BumpsLost, Count };
constexpr const char* SpaceMemoUnarmedNames[static_cast<std::size_t>(SpaceMemoUnarmed::Count)] = {"no epoch", "not watched", "not settled", "bumps lost"};

// What a space hit's full heap refresh left (see armHeapRuns): `unarmed` set when no memo can be
// armed from it; else the subscription generation read when it ended, the recheck list, and the
// runs a quiet hit must still refresh, with whether each was flagged.
struct HeapRefreshOutcome {
    std::optional<SpaceMemoUnarmed> unarmed;
    std::uint64_t generation = 0;
    std::vector<std::size_t> recheck;
    std::vector<std::size_t> revisit;
    std::vector<std::uint8_t> revisitFlagged;
    std::uint64_t recheckUnwatched = 0;
    std::uint64_t recheckChanged = 0;
    std::uint64_t flagged = 0;
    std::uint64_t syncsFound = 0;
    std::uint64_t bumped = 0;
};

// The runs a quiet space hit refreshes (from the armed memo), flagged ones through their sync.
struct HeapRevisit {
    std::vector<std::size_t> runs;
    std::vector<std::uint8_t> flagged;
    std::size_t slot = 0;
    std::uint64_t serial = 0;
};

SpaceMark takeSpaceMark() {
    SpaceMark mark;
    mark.epoch = GuestMemory::CollectEpoch();
    mark.since = GuestMemory::CollectSince();
    mark.unwatch = GuestMemory::UnwatchSerial();
    mark.mapping = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    mark.forget = GuestMemory::ForgetSerial();
    mark.recorder = Recorder::Active();
    mark.notes = mark.recorder != nullptr ? mark.recorder->RecentNoteCount() : 0;
    mark.imageVersion = StorageTexture::PendingVersion();
    mark.unitSerial = LiveUnitSerial();
    return mark;
}

void mergeSpans(std::vector<std::pair<std::uint64_t, std::uint64_t>>& spans) {
    std::sort(spans.begin(), spans.end());
    std::size_t kept = 0;
    for (const auto& span : spans) {
        if (span.first >= span.second) continue;
        if (kept != 0 && span.first <= spans[kept - 1].second) spans[kept - 1].second = std::max(spans[kept - 1].second, span.second);
        else spans[kept++] = span;
    }
    spans.resize(kept);
}

bool spansOverlap(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& spans, std::uint64_t begin, std::uint64_t end) {
    const auto at = std::partition_point(spans.begin(), spans.end(), [&](const auto& span) { return span.second <= begin; });
    return at != spans.end() && at->first < end;
}

template <typename Ranges>
bool spansOverlapAny(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& spans, const Ranges& ranges) {
    if (spans.empty()) return false;
    for (const auto& [begin, end] : ranges) {
        if (spansOverlap(spans, begin, end)) return true;
    }
    return false;
}

// Under the memo's mutex: the sorted, merged spans of the space's heap runs and writable mirrors.
void buildMemoSpans(const GuestBufferMemory::AddressSpace& space, SpaceRefreshMemo& memo) {
    if (memo.spansBuilt) return;
    for (const auto& run : space.heapRuns) memo.heapSpans.emplace_back(run.begin, run.begin + run.bytes);
    mergeSpans(memo.heapSpans);
    for (const auto index : space.writableMirrors) memo.mirrorSpans.emplace_back(space.base[index].begin, space.base[index].end);
    mergeSpans(memo.mirrorSpans);
    memo.spansBuilt = true;
}

// Whether nothing reached `spans` between the `armed` mark and now (`now` read just before): the
// same collect context and recorder, no note over the spans since (`mirrorSpanNotes`: counting the
// stores into a heap mirror itself), no new storage image result and (`units`) no new unit shadow
// over them, and no label this thread queued over them. Returns the reason otherwise.
std::optional<SpaceMemoMiss> spaceQuiet(const SpaceMark& armed, const SpaceMark& now, const std::vector<std::pair<std::uint64_t, std::uint64_t>>& spans, bool mirrorSpanNotes, bool units) {
    if (now.epoch == 0 || now.epoch != armed.epoch) return SpaceMemoMiss::Epoch;
    if (now.since != armed.since || now.unwatch != armed.unwatch || now.mapping != armed.mapping || now.forget != armed.forget || (now.forget & 1u) != 0) return SpaceMemoMiss::Context;
    if (now.recorder != armed.recorder) return SpaceMemoMiss::Recorder;
    if (now.recorder != nullptr) {
        switch (now.recorder->RecentNotesSince(armed.notes, spans, mirrorSpanNotes)) {
        case Recorder::RecentNotes::None:
            break;
        case Recorder::RecentNotes::Hit:
            return SpaceMemoMiss::Notes;
        case Recorder::RecentNotes::Lost:
            return SpaceMemoMiss::Lost;
        }
    }
    if (spansOverlapAny(spans, Recorder::ThreadQueuedLabelRanges())) return SpaceMemoMiss::Labels;
    if (StorageTexture::PendingVersion() != armed.imageVersion) {
        std::uint64_t version = 0;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> flushing;
        const auto images = StorageTexture::PendingExtents(version, flushing);
        if ((images != nullptr && spansOverlapAny(spans, *images)) || spansOverlapAny(spans, flushing)) return SpaceMemoMiss::Images;
    }
    if (units && LiveUnitSerial() != armed.unitSerial) {
        std::uint64_t serial = 0;
        const auto live = LiveUnitRanges(serial);
        if (live != nullptr && spansOverlapAny(spans, *live)) return SpaceMemoMiss::Units;
    }
    return std::nullopt;
}

struct EpochCompare {
    ImageMirror* mirror;
    std::uint64_t begin;
    std::uint64_t end;
};

struct EpochCompares {
    std::uint64_t epoch = 0;
    // The oldest compare epoch that serves this thread: its own epoch, or the queue epoch a draw
    // committer follows (GuestMemory::CollectNeedEpoch). Compares are still stamped with `epoch`.
    std::uint64_t need = 0;
    std::uint64_t generation = 0;
    std::vector<EpochCompare> ranges;
};

bool epochMemoable(const ImageMirror& mirror) {
    return mirror.writable && !mirror.heap && !mirror.sparse && mirror.resident == nullptr && !mirror.shadow.empty();
}

// A space hit's writable mirrors: each range is prepared and its blocks appended, except the ranges
// the epoch memo serves; `compares` gets the memoable ranges compared now, stamped by
// stampEpochCompares once their blocks are compared.
constexpr std::uint64_t EpochPendingSample = 8;
constexpr std::size_t EpochPendingRangeLimit = 4096;

struct EpochPendingCauses {
    std::array<std::uint64_t, 6> by{};
    std::uint64_t noted = 0;
    std::uint64_t notedBytes = 0;
    std::uint64_t rangeBytes = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;

    // What made a sampled writable mirror range miss its epoch compare as pending.
    void sample(const Recorder* recorder, std::uint64_t begin, std::uint64_t end) {
        thread_local std::uint64_t seen = 0;
        if (++seen % EpochPendingSample != 0) return;
        const auto bytes = static_cast<std::size_t>(end - begin);
        std::size_t cause = 5;
        if (recorder != nullptr) {
            if (const auto info = recorder->DescribePendingWrite(begin, bytes, true)) {
                cause = info->reachOnly ? 0 : 1;
                ++noted;
                notedBytes += info->reachOnly ? info->reachBytes : info->rangeEnd - info->rangeBegin;
            } else if (recorder->PendingLabelIn(begin, bytes)) {
                cause = 2;
            } else if (recorder->QueuedStoreOverlaps(begin, bytes)) {
                cause = 3;
            }
        }
        const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> range{{{begin, end}}};
        if (cause == 5 && StorageTexture::AnyPendingOverlaps(range)) cause = 4;
        ++by[cause];
        rangeBytes += end - begin;
        ranges.emplace_back(begin, end);
    }
};

void prepareSpaceMirrors(const GuestBufferMemory::AddressSpace& space, std::vector<RefreshBlock>& blocks, EpochCompares& compares, const SpaceMark* mark) {
    compares.epoch = GuestMemory::CollectEpoch();
    compares.need = compares.epoch != 0 ? GuestMemory::CollectNeedEpoch() : 0;
    if (compares.need == 0 || compares.need > compares.epoch) compares.need = compares.epoch;
    compares.ranges.clear();
    if (compares.epoch == 0) {
        for (const auto index : space.writableMirrors) {
            const auto& region = space.base[index];
            if (prepareRefresh(*region.mirror, region.begin, region.end - region.begin)) appendBlocks(blocks, *region.mirror, region.begin, region.end - region.begin);
        }
        return;
    }
    std::vector<std::uint8_t> served(space.writableMirrors.size(), 0);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    std::vector<std::uint64_t> generations;
    std::vector<std::size_t> candidates;
    std::uint64_t newEpoch = 0;
    std::uint64_t stored = 0;
    std::uint64_t pending = 0;
    std::uint64_t reused = 0;
    std::uint64_t reusedNewer = 0;
    std::vector<std::uint8_t> newer;
    for (std::size_t at = 0; at < space.writableMirrors.size(); ++at) {
        const auto& region = space.base[space.writableMirrors[at]];
        const auto& mirror = *region.mirror;
        if (!epochMemoable(mirror)) continue;
        const auto stamped = mirror.comparedEpoch.load(std::memory_order_acquire);
        if (stamped < compares.need || mirror.comparedBegin != region.begin || mirror.comparedEnd != region.end) {
            ++newEpoch;
            continue;
        }
        newer.push_back(stamped != compares.epoch ? 1 : 0);
        ranges.emplace_back(region.begin, region.end);
        generations.push_back(mirror.comparedGeneration);
        candidates.push_back(at);
    }
    // Space refresh memo: the pending checks below, made once for every range (see spaceRefreshMemo).
    bool quiet = false;
    std::uint64_t memoServed = 0;
    std::uint64_t memoChecked = 0;
    auto& memo = space.refreshMemo;
    std::optional<SpaceMemoMiss> mirrorMiss;
    std::vector<std::size_t> revisitAt;
    if (mark != nullptr && !ranges.empty()) {
        std::lock_guard lock(memo.mutex);
        buildMemoSpans(space, memo);
        const auto arm = std::find_if(memo.mirrors.begin(), memo.mirrors.end(), [&](const auto& entry) { return entry.armed && entry.mark.epoch == compares.epoch; });
        mirrorMiss = arm == memo.mirrors.end() ? std::optional<SpaceMemoMiss>(SpaceMemoMiss::NotArmed) : spaceQuiet(arm->mark, takeSpaceMark(), arm->revisit.empty() ? memo.mirrorSpans : arm->spans, true, false);
        quiet = !mirrorMiss.has_value();
        if (quiet) revisitAt = arm->revisit;
    }
    std::uint64_t revisited = 0;
    EpochPendingCauses pendingCauses;
    if (!ranges.empty()) {
        std::vector<std::uint8_t> driver(ranges.size(), 1);
        GuestMemory::DriverStoredOverEach(ranges, generations, driver);
        const auto* recorder = Recorder::Active();
        for (std::size_t candidate = 0; candidate < ranges.size(); ++candidate) {
            if (driver[candidate] != 0) {
                ++stored;
                continue;
            }
            const bool revisit = quiet && std::binary_search(revisitAt.begin(), revisitAt.end(), candidates[candidate]);
            if (quiet && !revisit) {
                served[candidates[candidate]] = 1;
                ++reused;
                reusedNewer += newer[candidate];
                ++memoServed;
                continue;
            }
            ++(revisit ? revisited : memoChecked);
            const auto [begin, end] = ranges[candidate];
            const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> range{{{begin, end}}};
            if ((recorder != nullptr && recorder->GuestWritesPendingIn(begin, static_cast<std::size_t>(end - begin))) || StorageTexture::AnyPendingOverlaps(range)) {
                ++pending;
                pendingCauses.sample(recorder, begin, end);
                continue;
            }
            served[candidates[candidate]] = 1;
            ++reused;
            reusedNewer += newer[candidate];
        }
    }
    // Read before any preparation: a store made while the ranges are prepared or compared is newer, so
    // the next build of the epoch compares its range again.
    compares.generation = GuestMemory::TrackerGeneration();
    std::uint64_t leftPending = 0;
    std::uint64_t memoable = 0;
    std::vector<std::size_t> pendingAt;
    for (std::size_t at = 0; at < space.writableMirrors.size(); ++at) {
        if (served[at] != 0) {
            ++memoable;
            continue;
        }
        const auto& region = space.base[space.writableMirrors[at]];
        if (!prepareRefresh(*region.mirror, region.begin, region.end - region.begin)) continue;
        appendBlocks(blocks, *region.mirror, region.begin, region.end - region.begin);
        if (!epochMemoable(*region.mirror)) continue;
        ++memoable;
        compares.ranges.push_back({region.mirror.get(), region.begin, region.end});
        if (mark == nullptr) continue;
        // After its preparation (whose sync may have released the GpuMutex, so the recorder is read
        // again): work over the range that is still pending is older than no note, so it keeps the
        // memo unarmed.
        const auto* active = Recorder::Active();
        const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> range{{{region.begin, region.end}}};
        if ((active != nullptr && active->GuestWritesPendingIn(region.begin, static_cast<std::size_t>(region.end - region.begin))) || StorageTexture::AnyPendingOverlaps(range)) {
            ++leftPending;
            pendingAt.push_back(at);
        }
    }
    bool armedMirrors = false;
    bool armedRevisit = false;
    if (mark != nullptr) {
        // Armed when every memoable range is compared in this epoch with nothing pending as of the
        // mark (taken before any of these checks; later notes are in the ring): a range served now
        // passed its pending check (or the armed memo's), and a range prepared now (new in the
        // epoch, driver-stored or pending) was checked again after its preparation. Driver stores
        // need no arm: each hit checks them per range.
        // With a revisit list: the ranges still pending are the list (pendingAt is in position
        // order, so sorted), and the quiet check leaves their spans out from here on.
        armedRevisit = leftPending != 0 && mirrorMemoRevisit() && pendingAt.size() <= MirrorRevisitLimit && pendingAt.size() * 2 <= memoable;
        armedMirrors = (!candidates.empty() || !compares.ranges.empty()) && (leftPending == 0 || armedRevisit);
        std::lock_guard lock(memo.mutex);
        auto arm = std::find_if(memo.mirrors.begin(), memo.mirrors.end(), [&](const auto& entry) { return entry.armed && entry.mark.epoch == mark->epoch; });
        if (arm == memo.mirrors.end() && armedMirrors) {
            arm = memo.mirrors.begin() + static_cast<std::ptrdiff_t>(memo.nextMirror);
            memo.nextMirror = (memo.nextMirror + 1) % memo.mirrors.size();
        }
        if (arm != memo.mirrors.end()) {
            arm->armed = armedMirrors;
            if (armedMirrors) {
                arm->mark = *mark;
                if (!armedRevisit) {
                    arm->revisit.clear();
                    arm->spans.clear();
                } else if (arm->revisit != pendingAt) {
                    buildMemoSpans(space, memo);
                    arm->revisit = pendingAt;
                    arm->spans.clear();
                    for (std::size_t at = 0; at < space.writableMirrors.size(); ++at) {
                        if (std::binary_search(pendingAt.begin(), pendingAt.end(), at)) continue;
                        const auto& region = space.base[space.writableMirrors[at]];
                        arm->spans.emplace_back(region.begin, region.end);
                    }
                    mergeSpans(arm->spans);
                }
            }
        }
    }
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    state.spaceMemoMirrorsServed += memoServed;
    state.spaceMemoMirrorsChecked += memoChecked;
    if (mark != nullptr && !ranges.empty()) {
        if (mirrorMiss.has_value()) ++state.spaceMirrorMissed[static_cast<std::size_t>(*mirrorMiss)];
        else ++state.spaceMirrorServedHits;
    }
    if (armedMirrors) ++state.spaceMirrorArmed;
    if (leftPending != 0) ++state.spaceMirrorLeftPending;
    if (armedRevisit && armedMirrors) ++state.spaceMirrorArmedRevisit;
    state.spaceMirrorRevisited += revisited;
    state.epochReused += reused;
    state.epochReusedNewer += reusedNewer;
    state.epochCompared += newEpoch + stored + pending;
    state.epochNewEpoch += newEpoch;
    state.epochStored += stored;
    state.epochPending += pending;
    for (std::size_t cause = 0; cause < pendingCauses.by.size(); ++cause) state.epochPendingBy[cause] += pendingCauses.by[cause];
    state.epochPendingNoted += pendingCauses.noted;
    state.epochPendingNotedBytes += pendingCauses.notedBytes;
    state.epochPendingRangeBytes += pendingCauses.rangeBytes;
    for (const auto& range : pendingCauses.ranges) {
        if (const auto found = state.epochPendingRanges.find(range); found != state.epochPendingRanges.end()) ++found->second;
        else if (state.epochPendingRanges.size() < EpochPendingRangeLimit) state.epochPendingRanges.emplace(range, 1);
    }
}

// After the blocks gathered by prepareSpaceMirrors were compared: the ranges compared in this epoch.
// A record from a newer epoch (another worker's) is kept: it serves this epoch too.
void stampEpochCompares(const EpochCompares& compares) {
    if (compares.epoch == 0) return;
    for (const auto& entry : compares.ranges) {
        if (entry.mirror->comparedEpoch.load(std::memory_order_acquire) > compares.epoch) continue;
        entry.mirror->comparedGeneration = compares.generation;
        entry.mirror->comparedBegin = entry.begin;
        entry.mirror->comparedEnd = entry.end;
        entry.mirror->comparedEpoch.store(compares.epoch, std::memory_order_release);
    }
}

void appendChangedBlocks(std::span<ImageMirror* const> mirrors, std::uint64_t generation, std::vector<RefreshBlock>& blocks) {
    constexpr std::uint64_t block = 65536;
    thread_local std::vector<std::uint8_t>* changedSlot = nullptr;
    auto& changed = ShaderRecompiler::ThreadOwned(changedSlot);
    Mirrors().heapChecks += mirrors.size();
    for (auto* const pointer : mirrors) {
        auto& mirror = *pointer;
        changed.assign(mirror.generations.size(), 0);
        GuestMemory::ChangedBlocks(mirror.base, static_cast<std::size_t>(mirror.bytes), mirror.generations, changed);
        const auto aligned = mirror.base / block * block;
        const auto end = mirror.base + mirror.bytes;
        bool refilled = false;
        for (std::size_t at = 0; at < changed.size(); ++at) {
            if (changed[at] == 0) continue;
            const auto from = std::max(mirror.base, aligned + at * block);
            blocks.push_back({&mirror, from, static_cast<std::size_t>(std::min(end, aligned + (at + 1) * block) - from), generation});
            refilled = true;
        }
        if (refilled) {
            ++Mirrors().heapRefills;
            mirror.refills.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void markUnwatched(ImageMirror& mirror) {
    ++Mirrors().heapUnwatched;
    std::fill(mirror.generations.begin(), mirror.generations.end(), 0);
}

void appendHeapRun(std::span<ImageMirror* const> mirrors, std::uint64_t generation, std::vector<RefreshBlock>& blocks) {
    if (generation != 0) {
        appendChangedBlocks(mirrors, generation, blocks);
        return;
    }
    for (std::size_t index = 0; index < mirrors.size(); ++index) {
        auto& mirror = *mirrors[index];
        const auto own = GuestMemory::CollectWrites(mirror.base, static_cast<std::size_t>(mirror.bytes));
        if (own == 0) markUnwatched(mirror);
        appendChangedBlocks(mirrors.subspan(index, 1), own, blocks);
    }
}

void refreshHeapMirrors(std::vector<ImageMirror*>& mirrors, std::vector<RefreshBlock>& blocks) {
    std::sort(mirrors.begin(), mirrors.end(), [](const ImageMirror* left, const ImageMirror* right) { return left->base < right->base; });
    for (std::size_t first = 0; first < mirrors.size();) {
        auto last = first + 1;
        while (last < mirrors.size() && mirrors[last]->base == mirrors[last - 1]->base + mirrors[last - 1]->bytes) ++last;
        const auto begin = mirrors[first]->base;
        const auto bytes = mirrors[last - 1]->base + mirrors[last - 1]->bytes - begin;
        prepareHeapRange(begin, bytes, std::span<ImageMirror* const>(mirrors).subspan(first, last - first));
        const auto generation = GuestMemory::CollectWrites(begin, static_cast<std::size_t>(bytes));
        appendHeapRun(std::span<ImageMirror* const>(mirrors).subspan(first, last - first), generation, blocks);
        first = last;
    }
}

bool sparseMirrorsEnabled() {
    static const bool disabled = std::getenv("APS5_NO_SPARSE_HEAP_MIRROR") != nullptr;
    return !disabled;
}

constexpr std::uint32_t MaxSparseRunJoins = 64;

using Pieces = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

std::uint64_t sparseExtent(std::uint64_t base, std::uint64_t reserved, const Pieces& pieces) {
    constexpr std::uint64_t granule = std::uint64_t{1} << 20u;
    const auto used = pieces.empty() ? 0 : pieces.back().second - base;
    const auto wanted = used + used / 8;
    return std::min(reserved, std::max<std::uint64_t>(granule, (wanted + granule - 1) / granule * granule));
}

std::uint64_t collectPieces(const Pieces& pieces) {
    std::uint64_t generation = 0;
    for (const auto& [first, last] : pieces) {
        generation = GuestMemory::CollectWrites(first, static_cast<std::size_t>(last - first));
        if (generation == 0) return 0;
    }
    return generation != 0 ? generation : GuestMemory::TrackerGeneration();
}

bool covers(const Pieces& pieces, std::uint64_t address) {
    return std::any_of(pieces.begin(), pieces.end(), [&](const auto& piece) { return piece.first <= address && address < piece.second; });
}

void forgetCommitChanges(ImageMirror& mirror, const Pieces& pieces) {
    if (pieces == mirror.committed) return;
    std::vector<std::uint64_t> edges;
    for (const auto* list : std::array<const Pieces*, 2>{&pieces, &mirror.committed}) {
        for (const auto& [first, last] : *list) {
            edges.push_back(first);
            edges.push_back(last);
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    constexpr std::uint64_t block = 65536;
    const auto end = mirror.base + mirror.bytes;
    for (std::size_t at = 0; at + 1 < edges.size(); ++at) {
        const auto from = std::max(edges[at], mirror.base);
        const auto to = std::min(edges[at + 1], end);
        if (from >= to || covers(pieces, from) == covers(mirror.committed, from)) continue;
        for (auto index = from / block - mirror.base / block; index <= (to - 1) / block - mirror.base / block; ++index) mirror.generations[static_cast<std::size_t>(index)] = 0;
    }
}

Pieces piecesWithin(const Pieces& pieces, const Pieces& spans) {
    Pieces result;
    std::size_t at = 0;
    for (const auto& [first, last] : pieces) {
        while (at < spans.size() && spans[at].second <= first) ++at;
        for (auto next = at; next < spans.size() && spans[next].first < last; ++next) result.emplace_back(std::max(first, spans[next].first), std::min(last, spans[next].second));
    }
    return result;
}

Pieces committedPieces(std::uint64_t base, std::uint64_t reserved, const Pieces& spans) {
    auto pieces = GuestMemory::DescribeCommitted(base, static_cast<std::size_t>(reserved)).ranges;
    return spans.empty() ? pieces : piecesWithin(pieces, spans);
}

bool mirrorWatched(const ImageMirror& mirror) {
    if (mirror.spans.empty()) return GuestMemory::Watched(mirror.base, static_cast<std::size_t>(mirror.bytes));
    const auto end = mirror.base + mirror.bytes;
    return std::all_of(mirror.spans.begin(), mirror.spans.end(), [&](const auto& span) { return span.first >= end || GuestMemory::Watched(span.first, static_cast<std::size_t>(std::min(span.second, end) - span.first)); });
}

void changedMirrorBlocks(const ImageMirror& mirror, std::vector<std::uint8_t>& changed) {
    changed.assign(mirror.generations.size(), GuestMemory::BlockUnchanged);
    if (mirror.spans.empty()) {
        GuestMemory::ChangedBlocks(mirror.base, static_cast<std::size_t>(mirror.bytes), mirror.generations, changed);
        return;
    }
    constexpr std::uint64_t block = 65536;
    const auto origin = mirror.base / block;
    const auto end = mirror.base + mirror.bytes;
    for (std::size_t at = 0; at < changed.size(); ++at) {
        if (mirror.generations[at] == 0) changed[at] = GuestMemory::BlockWritten;
    }
    thread_local std::vector<std::uint8_t>* partSlot = nullptr;
    auto& part = ShaderRecompiler::ThreadOwned(partSlot);
    for (const auto& [first, last] : mirror.spans) {
        const auto stop = std::min(last, end);
        if (first >= stop) continue;
        const auto from = static_cast<std::size_t>(first / block - origin);
        const auto count = static_cast<std::size_t>((stop - 1) / block - origin) + 1 - from;
        part.assign(count, GuestMemory::BlockUnchanged);
        GuestMemory::ChangedBlocks(first, static_cast<std::size_t>(stop - first), std::span<const std::uint64_t>(mirror.generations).subspan(from, count), part);
        for (std::size_t index = 0; index < count; ++index) {
            if (part[index] != GuestMemory::BlockUnchanged) changed[from + index] = GuestMemory::BlockWritten;
        }
    }
}

void appendSparseBlocks(ImageMirror& mirror, Pieces pieces, std::uint64_t generation, std::vector<RefreshBlock>& blocks) {
    constexpr std::uint64_t block = 65536;
    thread_local std::vector<std::uint8_t>* changedSlot = nullptr;
    auto& changed = ShaderRecompiler::ThreadOwned(changedSlot);
    forgetCommitChanges(mirror, pieces);
    ++Mirrors().heapChecks;
    changedMirrorBlocks(mirror, changed);
    const auto aligned = mirror.base / block * block;
    const auto end = mirror.base + mirror.bytes;
    bool refilled = false;
    std::size_t piece = 0;
    for (std::size_t at = 0; at < changed.size(); ++at) {
        if (changed[at] == 0) continue;
        refilled = true;
        mirror.generations[at] = generation;
        const auto from = std::max(mirror.base, aligned + at * block);
        const auto to = std::min(end, aligned + (at + 1) * block);
        auto cursor = from;
        while (piece < pieces.size() && pieces[piece].second <= from) ++piece;
        for (auto next = piece; next < pieces.size() && pieces[next].first < to; ++next) {
            const auto first = std::max(pieces[next].first, from);
            const auto last = std::min(pieces[next].second, to);
            if (cursor < first) blocks.push_back({&mirror, cursor, static_cast<std::size_t>(first - cursor), 0, SparseZero});
            blocks.push_back({&mirror, first, static_cast<std::size_t>(last - first), 0, SparseCopy});
            cursor = last;
        }
        if (cursor < to) blocks.push_back({&mirror, cursor, static_cast<std::size_t>(to - cursor), 0, SparseZero});
    }
    if (refilled) ++Mirrors().heapRefills;
    mirror.committed = std::move(pieces);
}

Pieces clipPieces(const Pieces& pieces, std::uint64_t begin, std::uint64_t end) {
    Pieces result;
    for (const auto& [first, last] : pieces) {
        if (std::max(first, begin) < std::min(last, end)) result.emplace_back(std::max(first, begin), std::min(last, end));
    }
    return result;
}

bool refreshSparseMirror(ImageMirror& mirror, std::vector<RefreshBlock>& blocks) {
    auto pieces = committedPieces(mirror.base, mirror.reserved, mirror.spans);
    if (!pieces.empty() && pieces.back().second > mirror.base + mirror.bytes) return false;
    ImageMirror* const heap[1]{&mirror};
    syncHeapRange(mirror.base, mirror.bytes, heap);
    const auto generation = collectPieces(pieces);
    if (generation == 0) markUnwatched(mirror);
    appendSparseBlocks(mirror, std::move(pieces), generation, blocks);
    return true;
}

void planSpaceMirrors(GuestBufferMemory::AddressSpace& space) {
    for (std::size_t index = 0; index < space.base.size(); ++index) {
        const auto& region = space.base[index];
        if (region.mirror == nullptr) continue;
        space.mirrored = true;
        space.mirrors.push_back(region.mirror.get());
        if (!region.mirror->heap) {
            if (region.mirror->writable) space.writableMirrors.push_back(index);
            continue;
        }
        auto* mirror = region.mirror.get();
        if (mirror->sparse) {
            space.sparseMirrors.push_back(mirror);
            continue;
        }
        if (space.heapRuns.empty() || mirror->base != space.heapMirrors.back()->base + space.heapMirrors.back()->bytes) space.heapRuns.push_back({mirror->base, 0, space.heapMirrors.size(), 0});
        space.heapMirrors.push_back(mirror);
        auto& run = space.heapRuns.back();
        run.bytes = mirror->base + mirror->bytes - run.begin;
        run.last = space.heapMirrors.size();
    }
    space.verified = std::make_unique<std::atomic<std::uint64_t>[]>(space.heapRuns.size());
}

enum class HeapRefreshCaller : std::uint8_t { Build = 0, Retake, Count };
constexpr const char* HeapRefreshCallerNames[static_cast<std::size_t>(HeapRefreshCaller::Count)] = {"build", "retake"};
enum class HeapRefreshStep : std::uint8_t { Accessible = 0, Sync, Collect, Unchanged, Append, Flags, Sweep, Bumps, Builds, Count };
enum class HeapWatchFull : std::uint8_t { NewSpace = 0, Forget, Overflow, Overlap, FlagLimit, Count };
constexpr std::size_t HeapWatchFulls = static_cast<std::size_t>(HeapWatchFull::Count);
constexpr std::size_t HeapRefreshSteps = static_cast<std::size_t>(HeapRefreshStep::Count);
constexpr std::uint64_t HeapRefreshSampleEvery = 8;

struct HeapRefreshCounts {
    std::uint64_t calls = 0;
    std::uint64_t runs = 0;
    std::uint64_t appended = 0;
    std::uint64_t unverified = 0;
    double us = 0;
    std::uint64_t sampled = 0;
    std::uint64_t sampledRuns = 0;
    std::uint64_t batched = 0;
    std::uint64_t flagged = 0;
    std::uint64_t builds = 0;
    std::uint64_t oldLoop = 0;
    std::uint64_t verifiedRuns = 0;
    std::uint64_t races = 0;
    std::uint64_t watched = 0;
    std::uint64_t visited = 0;
    std::uint64_t bumpedRuns = 0;
    std::uint64_t rechecked = 0;
    std::uint64_t skipped = 0;
    std::uint64_t watchVerified = 0;
    std::uint64_t watchRaces = 0;
    std::array<std::uint64_t, HeapWatchFulls> full{};
    std::array<double, HeapRefreshSteps> stepUs{};
};

struct HeapRefreshStats {
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::size_t, std::uint32_t>, HeapRefreshCounts> counts;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

HeapRefreshStats& HeapRefreshes() {
    static HeapRefreshStats stats;
    return stats;
}

bool heapRefreshProfiled() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return profile;
}

void countHeapRefresh(HeapRefreshCaller caller, const HeapRefreshCounts& call) {
    auto& stats = HeapRefreshes();
    std::lock_guard lock(stats.mutex);
    auto& counts = stats.counts[{static_cast<std::size_t>(caller), GuestMemory::GpuLockThreadTag()}];
    counts.calls += call.calls;
    counts.runs += call.runs;
    counts.appended += call.appended;
    counts.unverified += call.unverified;
    counts.us += call.us;
    counts.sampled += call.sampled;
    counts.sampledRuns += call.sampledRuns;
    counts.batched += call.batched;
    counts.flagged += call.flagged;
    counts.builds += call.builds;
    counts.oldLoop += call.oldLoop;
    counts.verifiedRuns += call.verifiedRuns;
    counts.races += call.races;
    counts.watched += call.watched;
    counts.visited += call.visited;
    counts.bumpedRuns += call.bumpedRuns;
    counts.rechecked += call.rechecked;
    counts.skipped += call.skipped;
    counts.watchVerified += call.watchVerified;
    counts.watchRaces += call.watchRaces;
    for (std::size_t reason = 0; reason < HeapWatchFulls; ++reason) counts.full[reason] += call.full[reason];
    for (std::size_t step = 0; step < HeapRefreshSteps; ++step) counts.stepUs[step] += call.stepUs[step];
}

void reportHeapRefreshes() {
    auto& stats = HeapRefreshes();
    std::map<std::pair<std::size_t, std::uint32_t>, HeapRefreshCounts> counts;
    double seconds = 0;
    {
        std::lock_guard lock(stats.mutex);
        counts.swap(stats.counts);
        const auto now = std::chrono::steady_clock::now();
        seconds = std::chrono::duration<double>(now - stats.lastReport).count();
        stats.lastReport = now;
    }
    if (counts.empty()) return;
    std::string text;
    for (const auto& [key, entry] : counts) {
        if (entry.calls == 0) continue;
        const auto calls = static_cast<double>(entry.calls);
        char thread[24];
        if (key.second == 0xffffffffu) std::snprintf(thread, sizeof(thread), "untagged");
        else std::snprintf(thread, sizeof(thread), "q0x%x", key.second);
        char line[384];
        std::snprintf(line, sizeof(line), "%s %s %s %llu calls, per call: %.0f runs, %.1f changed, %.1f never verified, %.0f batched, %.1f flagged, %.1f source builds, %.0f us", text.empty() ? "" : ";", HeapRefreshCallerNames[key.first], thread, static_cast<unsigned long long>(entry.calls), static_cast<double>(entry.runs) / calls, static_cast<double>(entry.appended) / calls, static_cast<double>(entry.unverified) / calls, static_cast<double>(entry.batched) / calls, static_cast<double>(entry.flagged) / calls, static_cast<double>(entry.builds) / calls, entry.us / calls);
        text += line;
        if (entry.oldLoop != 0) {
            std::snprintf(line, sizeof(line), ", %llu calls on the old loop", static_cast<unsigned long long>(entry.oldLoop));
            text += line;
        }
        if (entry.verifiedRuns != 0) {
            std::snprintf(line, sizeof(line), ", verified %llu runs, %llu races", static_cast<unsigned long long>(entry.verifiedRuns), static_cast<unsigned long long>(entry.races));
            text += line;
        }
        if (entry.watched != 0) {
            const auto watched = static_cast<double>(entry.watched);
            const auto& full = entry.full;
            std::snprintf(line, sizeof(line), ", changed runs only on %llu calls: %.1f runs visited (%.1f bumped, %.1f rechecked), %.0f skipped; full passes: new space %llu, forget %llu, overflow %llu, overlapping runs %llu, flag limit %llu", static_cast<unsigned long long>(entry.watched), static_cast<double>(entry.visited) / watched, static_cast<double>(entry.bumpedRuns) / watched, static_cast<double>(entry.rechecked) / watched, static_cast<double>(entry.skipped) / watched, static_cast<unsigned long long>(full[0]), static_cast<unsigned long long>(full[1]), static_cast<unsigned long long>(full[2]), static_cast<unsigned long long>(full[3]), static_cast<unsigned long long>(full[4]));
            text += line;
            if (entry.watchVerified != 0) {
                std::snprintf(line, sizeof(line), ", verified %llu calls, %llu races", static_cast<unsigned long long>(entry.watchVerified), static_cast<unsigned long long>(entry.watchRaces));
                text += line;
            }
        }
        if (entry.sampled != 0) {
            const auto sampled = static_cast<double>(entry.sampled);
            const auto& step = entry.stepUs;
            std::snprintf(line, sizeof(line), " (%llu sampled, %.0f runs each, us per call: accessible %.0f, sync %.0f, collect %.0f, unchanged %.0f, append %.0f, flags %.0f, sweep %.0f, bumps %.0f, source builds %.0f)", static_cast<unsigned long long>(entry.sampled), static_cast<double>(entry.sampledRuns) / sampled, step[0] / sampled, step[1] / sampled, step[2] / sampled, step[3] / sampled, step[4] / sampled, step[5] / sampled, step[6] / sampled, step[7] / sampled, step[8] / sampled);
            text += line;
        }
    }
    static GuestMemory::WriteIndexStats indexSeen{};
    const auto index = GuestMemory::WriteIndexCounted();
    char indexText[160];
    std::snprintf(indexText, sizeof(indexText), "; write index (all subscribers): %llu bumps, %llu block lookups, %.1f ms", static_cast<unsigned long long>(index.bumps - indexSeen.bumps), static_cast<unsigned long long>(index.lookups - indexSeen.lookups), static_cast<double>(index.lookupNanoseconds - indexSeen.lookupNanoseconds) / 1e6);
    indexSeen = index;
    AgcDriver::ProfilePrint_nid_no_patch("[heap-runs] heap run refreshes (%.0f s), by caller and thread:%s%s\n", seconds, text.c_str(), indexText);
}

enum class HeapRunMode : std::uint8_t { Off, Batch, Verify };
constexpr std::size_t HeapRunFlagLimit = 16;
constexpr std::size_t HeapWatchFlagLimit = 256;
constexpr std::uint64_t HeapRunVerifyEvery = 16;

HeapRunMode heapRunMode(HeapRefreshCaller caller) {
    if (RuntimeSwitches::Set(RuntimeSwitch::NoHeapRunBatch)) return HeapRunMode::Off;
    if (!RuntimeSwitches::Set(RuntimeSwitch::VerifyHeapRunBatch)) return HeapRunMode::Batch;
    thread_local std::array<std::uint64_t, static_cast<std::size_t>(HeapRefreshCaller::Count)> verifyCalls{};
    return verifyCalls[static_cast<std::size_t>(caller)]++ % HeapRunVerifyEvery == 0 ? HeapRunMode::Verify : HeapRunMode::Batch;
}

bool heapRunBatchGate() {
    return GuestMemory::GpuMutex().HeldByThisThread() && Recorder::DefaultFlushHook();
}

using HeapRunRanges = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

void mergeHeapRunRanges(HeapRunRanges& ranges) {
    std::sort(ranges.begin(), ranges.end());
    std::size_t out = 0;
    for (const auto& [begin, end] : ranges) {
        if (out != 0 && begin <= ranges[out - 1].second) ranges[out - 1].second = std::max(ranges[out - 1].second, end);
        else ranges[out++] = {begin, end};
    }
    ranges.resize(out);
}

// Heap run flags by the list that flagged the run (the first that overlaps it), in HeapRunSources
// order: pending writes, the open batch's cover, storage image results, unit shadows, own queued
// labels. For the [buffers] heap run flags line: which kind of pending result keeps runs flagged.
std::array<std::atomic<std::uint64_t>, 5>& HeapRunFlagSources() {
    static std::array<std::atomic<std::uint64_t>, 5> counts{};
    return counts;
}

// Runs that only pending storage images overlapped and that went the unflagged way because their
// images are already published into the run's mirrors (imagesPublished).
std::atomic<std::uint64_t>& HeapRunImageFlagsServed() {
    static std::atomic<std::uint64_t> count{0};
    return count;
}

// Whether a refresh sync of [begin, end) would do no storage-image work. The sync's image work is
// the listing FlushPending takes (pending images with a pending unit inside the range): inside a
// build each listed image is deferred and published into the run's mirrors, and the publish is
// skipped when the image's memo for that mirror is current (same image version, same mirror
// serial and upload serial, guest bytes unchanged since). So the sync has no image work when every
// listed image is current in every one of the run's mirrors it overlaps, or nothing is listed.
// Outside a build (no publishing list) the sync stores the images to guest memory instead, so the
// run stays flagged. Read under the device lock, as the publish writes the memos.
// Whether publishing image into mirror would be skipped: the image's memo for the mirror's overlap
// is current. Overlapping is the caller's check.
bool publishHeld(const StorageTexture& image, const ImageMirror& mirror) {
    const auto imageBegin = image.Descriptor().baseAddress;
    const auto from = std::max(imageBegin, mirror.base);
    const auto to = std::min(imageBegin + image.GuestBytes(), mirror.base + mirror.bytes);
    const auto& resident = mirror.resident;
    if (from >= to || !mirror.listed || resident == nullptr) return false;
    const StorageTexture::MirrorTarget target{resident->Handle(), resident->Origin(), mirror.serial, resident->UploadSerial(from, to), {}};
    return image.MirrorPublishHeld(target, from, to);
}

bool imagesPublished(std::uint64_t begin, std::uint64_t end, std::span<ImageMirror* const> mirrors) {
    if (publishing == nullptr || !StorageTexture::MirrorPublishEnabled() || mirrors.empty()) return false;
    return StorageTexture::PendingPublishedInMirrors(begin, static_cast<std::size_t>(end - begin), [&](const StorageTexture& image) {
        const auto imageBegin = image.Descriptor().baseAddress;
        const auto imageEnd = imageBegin + image.GuestBytes();
        bool covered = false;
        for (const auto* mirror : mirrors) {
            if (imageEnd <= mirror->base || mirror->base + mirror->bytes <= imageBegin) continue;
            if (!publishHeld(image, *mirror)) return false;
            covered = true;
        }
        return covered;
    });
}

struct HeapRunSources {
    std::shared_ptr<const HeapRunRanges> writes;
    std::shared_ptr<const HeapRunRanges> recorded;
    std::shared_ptr<const HeapRunRanges> images;
    std::shared_ptr<const HeapRunRanges> units;
    HeapRunRanges own;
    const Recorder* recorder = nullptr;
    std::uint64_t publishGeneration = 0;
    std::uint64_t writeNotes = 0;
    std::uint64_t imageVersion = 0;
    std::uint64_t unitSerial = 0;
    std::uint64_t lastBegin = 0;
    std::array<std::size_t, 5> cursor{};

    void build() {
        publishGeneration = Recorder::PublishGeneration();
        writes = Recorder::PendingWriteSnapshot();
        recorder = Recorder::Active();
        recorded = recorder != nullptr ? recorder->PendingWriteCover() : nullptr;
        if (recorded == writes) recorded = nullptr;
        writeNotes = recorder != nullptr ? recorder->WriteNoteCount() : 0;
        const auto labels = Recorder::ThreadQueuedLabelRanges();
        own.assign(labels.begin(), labels.end());
        images = StorageTexture::PendingExtents(imageVersion, own);
        units = LiveUnitRanges(unitSerial);
        mergeHeapRunRanges(own);
        cursor.fill(0);
        lastBegin = 0;
    }

    bool stale() const {
        if (Recorder::PublishGeneration() != publishGeneration || StorageTexture::PendingVersion() != imageVersion || LiveUnitSerial() != unitSerial) return true;
        const auto* active = Recorder::Active();
        return active != recorder || (active != nullptr && active->WriteNoteCount() != writeNotes);
    }

    // Whether the run [begin, end) has a pending result its refresh sync must act on. A run only
    // the storage image list overlaps is flagged only while its images still have work for the
    // sync (imagesPublished): an image already published into the run's mirrors at its current
    // version leaves the sync nothing to do.
    bool flagged(std::uint64_t begin, std::uint64_t end, std::span<ImageMirror* const> mirrors) {
        constexpr std::size_t imageList = 2;
        if (begin < lastBegin) cursor.fill(0);
        lastBegin = begin;
        const std::array<const HeapRunRanges*, 5> lists{writes.get(), recorded.get(), images.get(), units.get(), &own};
        bool imageHit = false;
        for (std::size_t list = 0; list < lists.size(); ++list) {
            const auto* ranges = lists[list];
            if (ranges == nullptr) continue;
            auto& at = cursor[list];
            while (at < ranges->size() && (*ranges)[at].second <= begin) ++at;
            if (at < ranges->size() && (*ranges)[at].first < end) {
                if (list == imageList) {
                    imageHit = true;
                    continue;
                }
                HeapRunFlagSources()[list].fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        if (!imageHit) return false;
        if (imagesPublished(begin, end, mirrors)) {
            HeapRunImageFlagsServed().fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        HeapRunFlagSources()[imageList].fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    template <typename Each>
    void changedRanges(const HeapRunSources* previous, Each&& each) const {
        const std::array<const HeapRunRanges*, 5> lists{writes.get(), recorded.get(), images.get(), units.get(), &own};
        const std::array<const HeapRunRanges*, 4> before{previous != nullptr ? previous->writes.get() : nullptr, previous != nullptr ? previous->recorded.get() : nullptr, previous != nullptr ? previous->images.get() : nullptr, previous != nullptr ? previous->units.get() : nullptr};
        for (std::size_t list = 0; list < lists.size(); ++list) {
            const auto* ranges = lists[list];
            if (ranges == nullptr) continue;
            if (previous != nullptr && (list < before.size() ? ranges == before[list] : own == previous->own)) continue;
            for (const auto& [begin, end] : *ranges) each(begin, end);
        }
    }
};

struct HeapRunProbe {
    std::uint64_t hookActions = 0;
    std::uint64_t syncs = 0;
    std::size_t publishes = 0;
    std::uint64_t fallbacks = 0;
    bool operator==(const HeapRunProbe&) const = default;
};

HeapRunProbe probeHeapRun() {
    return {Recorder::ThreadHookActions(), Mirrors().syncs, publishing != nullptr ? publishing->size() : 0, StorageTexture::MirrorPublishTotals().fallbacks};
}

enum class HeapWatchMode : std::uint8_t { Off, Watch, Verify };
constexpr std::uint64_t HeapWatchVerifyEvery = 16;
constexpr std::uint64_t HeapWatchBlockBytes = 65536;

HeapWatchMode heapWatchMode(HeapRefreshCaller caller) {
    if (RuntimeSwitches::Set(RuntimeSwitch::NoChangedHeapRuns)) return HeapWatchMode::Off;
    if (!RuntimeSwitches::Set(RuntimeSwitch::VerifyChangedHeapRuns)) return HeapWatchMode::Watch;
    thread_local std::array<std::uint64_t, static_cast<std::size_t>(HeapRefreshCaller::Count)> verifyCalls{};
    return verifyCalls[static_cast<std::size_t>(caller)]++ % HeapWatchVerifyEvery == 0 ? HeapWatchMode::Verify : HeapWatchMode::Watch;
}

void planHeapRuns(const GuestBufferMemory::AddressSpace& space) {
    Require(GuestMemory::WriteBlockOf(HeapWatchBlockBytes) == 1 && GuestMemory::WriteBlockOf(HeapWatchBlockBytes - 1) == 0, "heap run watch blocks differ from the write index's blocks");
    auto& watch = space.heapWatch;
    const auto runs = space.heapRuns.size();
    watch.ranges.clear();
    watch.ranges.reserve(runs);
    for (const auto& run : space.heapRuns) watch.ranges.emplace_back(run.begin, run.bytes);
    watch.byAddress.resize(runs);
    std::iota(watch.byAddress.begin(), watch.byAddress.end(), std::size_t{0});
    std::sort(watch.byAddress.begin(), watch.byAddress.end(), [&](std::size_t left, std::size_t right) { return watch.ranges[left] < watch.ranges[right]; });
    watch.ordered = true;
    for (std::size_t at = 1; at < runs; ++at) {
        const auto& before = watch.ranges[watch.byAddress[at - 1]];
        if (watch.ranges[watch.byAddress[at]].first < before.first + before.second) watch.ordered = false;
    }
    watch.planned = true;
}

void subscribeHeapRuns(const GuestBufferMemory::AddressSpace& space) {
    auto& watch = space.heapWatch;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    spans.reserve(watch.ranges.size());
    for (const auto& [begin, bytes] : watch.ranges) spans.emplace_back(begin, begin + bytes);
    watch.subscription = GuestMemory::SubscribeWrites(spans, true);
    watch.recheck.clear();
    watch.settled = false;
}

void heapRunsOverlapping(const GuestBufferMemory::AddressSpace& space, std::uint64_t begin, std::uint64_t end, std::size_t minIndex, std::vector<std::size_t>& out) {
    const auto& watch = space.heapWatch;
    const auto& runs = space.heapRuns;
    auto at = std::partition_point(watch.byAddress.begin(), watch.byAddress.end(), [&](std::size_t index) { return runs[index].begin + runs[index].bytes <= begin; });
    for (; at != watch.byAddress.end() && runs[*at].begin < end; ++at) {
        if (*at >= minIndex) out.push_back(*at);
    }
}

bool refreshSkipClean() {
    static const bool enabled = std::getenv("APS5_NO_REFRESH_SKIP_CLEAN") == nullptr;
    return enabled;
}

bool refreshSkipOpen() {
    static const bool enabled = std::getenv("APS5_NO_REFRESH_SKIP_OPEN") == nullptr;
    return enabled;
}

// Whether every 64 KiB block of [begin, end) in each mirror keeps a write-watch generation
// (an unwatched mirror, markUnwatched, has none and must keep its sync).
bool mirrorBlocksWatched(std::span<ImageMirror* const> mirrors, std::uint64_t begin, std::uint64_t end) {
    constexpr std::uint64_t block = 65536;
    for (const auto* mirror : mirrors) {
        const auto from = std::max(begin, mirror->base);
        const auto to = std::min(end, mirror->base + mirror->bytes);
        if (from >= to) continue;
        const auto aligned = mirror->base / block * block;
        const auto first = static_cast<std::size_t>((from - aligned) / block);
        const auto last = static_cast<std::size_t>((to - 1 - aligned) / block);
        if (last >= mirror->generations.size()) return false;
        for (auto at = first; at <= last; ++at) {
            if (mirror->generations[at] == 0) return false;
        }
    }
    return true;
}

// A flagged heap run's refresh sync waits for recorded work writing the run, so its results reach
// guest memory before the compare. When the run's guest bytes are unchanged since it was last
// verified and the only work writing it is address-storing programs' stores into the mirror itself,
// in batches already submitted, the sync brings nothing the mirror lacks: the stores are in the
// mirror, the barrier that ends their pass or dispatch run orders them before any later GPU use
// (a heap mirror is bound only for shader and transfer access, and both barriers reach shader and
// transfer reads and writes), and the store-page gather that copies them to guest memory at completion marks those blocks
// changed, so the next refresh that sees them changed takes the sync path again. A written V#,
// a store reach (in-place import writes), a label, a queued store, a pending storage image, a
// live unit shadow, a mirror span of the open batch, a changed block or an unwatched mirror keeps
// the sync. Returns the generation the run was collected at when the refresh may skip it, else 0.
std::uint64_t cleanMirrorRun(const GuestBufferMemory::AddressSpace& space, std::size_t index, std::span<ImageMirror* const> mirrors) {
    const auto& run = space.heapRuns[index];
    auto& state = Mirrors();
    const auto since = space.verified[index].load(std::memory_order_relaxed);
    if (since == 0 || mirrors.empty()) {
        ++state.cleanDirty;
        return 0;
    }
    // What is pending first (all of it is read under the GPU mutex, as the sync would be): a run
    // kept for its writes goes on to the sync path without a collect of its own.
    const auto* recorder = Recorder::Active();
    const auto writes = recorder != nullptr ? recorder->MirrorWritesIn(run.begin, static_cast<std::size_t>(run.bytes)) : Recorder::MirrorWrites::None;
    switch (writes) {
    case Recorder::MirrorWrites::SubmittedSpans:
        break;
    case Recorder::MirrorWrites::OpenSpans:
        // The open batch's spans are ordered like submitted ones once their pass or dispatch run
        // ended: no render pass and no deferred dispatch run is open, so each command's trailing
        // barrier is already recorded (unless APS5_NO_REFRESH_SKIP_OPEN is set).
        if (refreshSkipOpen() && recorder->OpenWorkBarriered()) {
            ++state.cleanOpenSkipped;
            break;
        }
        ++state.cleanOpen;
        return 0;
    case Recorder::MirrorWrites::None:
        ++state.cleanNone;
        return 0;
    case Recorder::MirrorWrites::Other:
        ++state.cleanOther;
        return 0;
    }
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> range{{{run.begin, run.begin + run.bytes}}};
    std::uint64_t unitSerial = 0;
    const auto units = LiveUnitRanges(unitSerial);
    const bool unitOverlap = units != nullptr && std::any_of(units->begin(), units->end(), [&](const auto& unit) { return unit.first < run.begin + run.bytes && run.begin < unit.second; });
    if (unitOverlap || StorageTexture::AnyPendingOverlaps(range)) {
        ++state.cleanOther;
        return 0;
    }
    if (!GuestMemory::Accessible(reinterpret_cast<const void*>(run.begin), static_cast<std::size_t>(run.bytes)) || !mirrorBlocksWatched(mirrors, run.begin, run.begin + run.bytes)) {
        ++state.cleanDirty;
        return 0;
    }
    const auto generation = GuestMemory::CollectWrites(run.begin, static_cast<std::size_t>(run.bytes));
    if (generation == 0 || !GuestMemory::UnchangedSince(run.begin, static_cast<std::size_t>(run.bytes), since)) {
        ++state.cleanDirty;
        return 0;
    }
    ++state.cleanSkips;
    ++state.refreshes;
    return generation;
}

// `outcome` (optional): what the refresh left for a later hit of the same epoch (see
// spaceRefreshMemo and armHeapRuns). `revisit` (optional): a quiet hit's refresh of only those runs,
// as a full refresh visits them (no sweep, no bump scan: the memo stands for both).
std::vector<std::pair<std::size_t, std::uint64_t>> refreshHeapRuns(const GuestBufferMemory::AddressSpace& space, std::vector<RefreshBlock>& blocks, HeapRefreshCaller caller, HeapRefreshOutcome* outcome = nullptr, const HeapRevisit* revisit = nullptr, std::vector<std::size_t>* keptSlots = nullptr) {
    std::vector<std::pair<std::size_t, std::uint64_t>> checked;
    std::vector<std::size_t> flaggedRuns;
    std::uint64_t syncsFound = 0;
    const auto runs = space.heapRuns.size();
    checked.reserve(runs);
    const bool profile = heapRefreshProfiled();
    thread_local std::array<std::uint64_t, static_cast<std::size_t>(HeapRefreshCaller::Count)> profiledCalls{};
    const bool sample = profile && profiledCalls[static_cast<std::size_t>(caller)]++ % HeapRefreshSampleEvery == 0;
    HeapRefreshCounts call;
    using Clock = std::chrono::steady_clock;
    const auto started = profile ? Clock::now() : Clock::time_point{};
    auto at = started;
    const auto lap = [&](HeapRefreshStep step) {
        const auto now = Clock::now();
        call.stepUs[static_cast<std::size_t>(step)] += std::chrono::duration<double, std::micro>(now - at).count();
        at = now;
    };
    const auto runMirrors = [&](std::size_t index) {
        const auto& run = space.heapRuns[index];
        return std::span<ImageMirror* const>(space.heapMirrors).subspan(run.first, run.last - run.first);
    };
    std::vector<std::size_t> changedRuns;
    std::vector<std::size_t> appendedRuns;
    const auto finishRun = [&](std::size_t index, std::span<ImageMirror* const> mirrors) {
        const auto& run = space.heapRuns[index];
        const auto generation = GuestMemory::CollectWrites(run.begin, static_cast<std::size_t>(run.bytes));
        if (sample) lap(HeapRefreshStep::Collect);
        const auto since = space.verified[index].load(std::memory_order_relaxed);
        const bool changed = since == 0 || !GuestMemory::UnchangedSince(run.begin, static_cast<std::size_t>(run.bytes), since);
        if (sample) lap(HeapRefreshStep::Unchanged);
        if (changed) appendHeapRun(mirrors, generation, blocks);
        if (sample) lap(HeapRefreshStep::Append);
        if (changed || generation == 0) changedRuns.push_back(index);
        if (changed) appendedRuns.push_back(index);
        if (profile) {
            if (changed) ++call.appended;
            if (since == 0) ++call.unverified;
        }
        checked.emplace_back(index, generation);
    };
    const auto perRun = [&](std::size_t index) {
        const auto& run = space.heapRuns[index];
        const auto mirrors = runMirrors(index);
        if (outcome != nullptr) flaggedRuns.push_back(index);
        if (refreshSkipClean()) {
            if (const auto generation = cleanMirrorRun(space, index, mirrors); generation != 0) {
                // Unchanged, so finishRun would append nothing: the run is checked at the generation
                // collected before the decision, so any change after it shows at the next refresh.
                checked.emplace_back(index, generation);
                return;
            }
        }
        const auto syncsBefore = Mirrors().syncs;
        if (sample) {
            Require(GuestMemory::Accessible(reinterpret_cast<const void*>(run.begin), static_cast<std::size_t>(run.bytes)), "image mirror range became inaccessible");
            lap(HeapRefreshStep::Accessible);
            syncHeapRange(run.begin, run.bytes, mirrors);
            lap(HeapRefreshStep::Sync);
        } else {
            prepareHeapRange(run.begin, run.bytes, mirrors);
        }
        // The sync found recorded work writing the run (not only its pending-write check).
        if (Mirrors().syncs != syncsBefore) ++syncsFound;
        finishRun(index, mirrors);
    };
    const auto batchedRun = [&](std::size_t index) {
        const auto& run = space.heapRuns[index];
        const auto mirrors = runMirrors(index);
        Require(GuestMemory::Accessible(reinterpret_cast<const void*>(run.begin), static_cast<std::size_t>(run.bytes)), "image mirror range became inaccessible");
        if (sample) lap(HeapRefreshStep::Accessible);
        const bool resident = !mirrors.empty() && std::all_of(mirrors.begin(), mirrors.end(), [](const ImageMirror* mirror) { return mirror->resident != nullptr; });
        if (publishing != nullptr && resident && StorageTexture::MirrorPublishEnabled()) static_cast<void>(GuestMemory::TrackerGeneration());
        ++Mirrors().refreshes;
        if (sample) lap(HeapRefreshStep::Sync);
        finishRun(index, mirrors);
        ++call.batched;
    };
    const auto verifyRun = [&](std::size_t index) {
        const auto version = StorageTexture::PendingVersion();
        const auto before = probeHeapRun();
        perRun(index);
        ++call.verifiedRuns;
        auto after = probeHeapRun();
        // Publish entries the publish will skip (memo current) are no work: an image-only run
        // goes the unflagged way exactly when all of its entries are such.
        if (after.publishes > before.publishes) {
            const auto mirrors = runMirrors(index);
            std::lock_guard gpu(GuestMemory::GpuMutex());
            std::size_t held = 0;
            for (auto entry = publishing->begin() + static_cast<std::ptrdiff_t>(before.publishes); entry != publishing->end(); ++entry) {
                const auto mirror = std::find_if(mirrors.begin(), mirrors.end(), [&](const ImageMirror* candidate) { return candidate->base == entry->base && candidate->serial == entry->serial; });
                if (mirror != mirrors.end() && publishHeld(*entry->image, **mirror)) ++held;
            }
            after.publishes -= held;
        }
        if (after == before) return;
        if (StorageTexture::PendingVersion() != version) {
            ++call.races;
            return;
        }
        const auto& run = space.heapRuns[index];
        char message[384];
        std::snprintf(message, sizeof(message), "APS5_VERIFY_HEAP_RUN_BATCH: heap run 0x%llx+0x%llx would skip its refresh sync, but the sync acted (hook actions +%llu, recorder syncs +%llu, publish entries +%zu, publish fallbacks +%llu)", static_cast<unsigned long long>(run.begin), static_cast<unsigned long long>(run.bytes), static_cast<unsigned long long>(after.hookActions - before.hookActions), static_cast<unsigned long long>(after.syncs - before.syncs), after.publishes - before.publishes, static_cast<unsigned long long>(after.fallbacks - before.fallbacks));
        throw std::runtime_error(message);
    };
    const auto mode = runs == 0 ? HeapRunMode::Off : heapRunMode(caller);
    const bool gate = mode != HeapRunMode::Off && heapRunBatchGate();
    const auto stageOne = [&] {
        if (mode == HeapRunMode::Off || !gate) {
            if (runs != 0) call.oldLoop = 1;
            for (std::size_t index = 0; index < runs; ++index) {
                if (sample) at = Clock::now();
                perRun(index);
            }
            return;
        }
        HeapRunSources sources;
        if (sample) at = Clock::now();
        sources.build();
        ++call.builds;
        for (std::size_t index = 0; index < runs; ++index) {
            if (sample) at = Clock::now();
            if (call.flagged == HeapRunFlagLimit) {
                perRun(index);
                continue;
            }
            const auto& run = space.heapRuns[index];
            if (sources.stale()) {
                sources.build();
                ++call.builds;
            }
            const bool flagged = sources.flagged(run.begin, run.begin + run.bytes, runMirrors(index));
            if (sample) lap(HeapRefreshStep::Flags);
            if (flagged) {
                ++call.flagged;
                perRun(index);
                if (call.flagged != HeapRunFlagLimit && index + 1 < runs) {
                    sources.build();
                    ++call.builds;
                }
            } else if (mode == HeapRunMode::Verify) {
                verifyRun(index);
            } else {
                batchedRun(index);
            }
        }
    };
    const auto account = [&] {
        auto& state = Mirrors();
        state.heapRunsBatched += call.batched;
        state.heapRunsPerRun += std::min<std::size_t>(runs, revisit != nullptr ? call.visited : runs) - call.batched;
        state.heapRunsFlagged += call.flagged;
        state.heapRunsVerified += call.verifiedRuns;
        state.heapRunVerifyRaces += call.races;
        state.heapRunsSkipped += call.skipped;
        state.heapRunWatchFull += std::accumulate(call.full.begin(), call.full.end(), std::uint64_t{0});
        state.heapRunWatchVerified += call.watchVerified;
        state.heapRunWatchRaces += call.watchRaces;
        if (profile) {
            call.calls = 1;
            call.runs = runs;
            call.us = std::chrono::duration<double, std::micro>(Clock::now() - started).count();
            if (sample) {
                call.sampled = 1;
                call.sampledRuns = runs;
            }
            countHeapRefresh(caller, call);
        }
    };
    if (revisit != nullptr) {
        // A quiet hit (heapRunsQuiet): only the runs the armed memo names, each as the full refresh
        // would visit it, flagged ones through perRun (their sync, or the clean-mirror skip).
        // Revisit reflag: a run flagged at arming whose flag has cleared since goes the
        // unflagged way, as stageOne would send it now.
        std::optional<HeapRunSources> sources;
        std::uint64_t stillFlagged = 0;
        std::uint64_t unflagged = 0;
        for (std::size_t slot = 0; slot < revisit->runs.size(); ++slot) {
            const auto index = revisit->runs[slot];
            if (index >= runs) continue;
            if (sample) at = Clock::now();
            ++call.visited;
            bool armedFlag = revisit->flagged[slot] != 0;
            if (gate && armedFlag && revisitReflag()) {
                if (!sources.has_value()) {
                    sources.emplace();
                    sources->build();
                    ++call.builds;
                } else if (sources->stale()) {
                    sources->build();
                    ++call.builds;
                }
                const auto& run = space.heapRuns[index];
                if (sources->flagged(run.begin, run.begin + run.bytes, runMirrors(index))) {
                    ++stillFlagged;
                } else {
                    ++unflagged;
                    armedFlag = false;
                }
            }
            if (gate && !armedFlag) {
                const auto changedBefore = changedRuns.size();
                if (mode == HeapRunMode::Verify) verifyRun(index);
                else batchedRun(index);
                // Changed since its verification (or unwatched): the next quiet hit looks again.
                if (keptSlots != nullptr && changedRuns.size() != changedBefore) keptSlots->push_back(slot);
                continue;
            }
            ++call.flagged;
            perRun(index);
            // The sync may have run recorded work: the sources read before it are stale.
            sources.reset();
            if (keptSlots != nullptr) keptSlots->push_back(slot);
        }
        if (stillFlagged + unflagged != 0) {
            // Same footing as account(): refreshes are serialized by the caller, not by this mutex.
            auto& state = Mirrors();
            state.spaceRevisitStillFlagged += stillFlagged;
            state.spaceRevisitUnflagged += unflagged;
        }
        call.skipped += runs - std::min<std::size_t>(runs, call.visited);
        account();
        return checked;
    }
    auto& watch = space.heapWatch;
    if (gate && RuntimeSwitches::Set(RuntimeSwitch::NoChangedHeapRuns) && watch.subscription != nullptr) {
        watch.subscription.reset();
        watch.recheck.clear();
        watch.settled = false;
    }
    const auto watchMode = gate && mode == HeapRunMode::Batch ? heapWatchMode(caller) : HeapWatchMode::Off;
    if (watchMode != HeapWatchMode::Off && !watch.planned) planHeapRuns(space);
    if (watchMode == HeapWatchMode::Off) {
        stageOne();
    } else if (!watch.ordered) {
        ++call.watched;
        ++call.full[static_cast<std::size_t>(HeapWatchFull::Overlap)];
        stageOne();
        call.visited += runs;
    } else {
        ++call.watched;
        const auto keepChanged = [&] {
            std::sort(changedRuns.begin(), changedRuns.end());
            changedRuns.erase(std::unique(changedRuns.begin(), changedRuns.end()), changedRuns.end());
            watch.recheck = changedRuns;
        };
        const auto forget = GuestMemory::ForgetSerial();
        const auto full = [&](HeapWatchFull reason) {
            ++call.full[static_cast<std::size_t>(reason)];
            watch.settled = false;
            const auto baseline = GuestMemory::RestartSubscription(*watch.subscription);
            changedRuns.clear();
            stageOne();
            call.visited += runs;
            keepChanged();
            watch.baseline = baseline;
            watch.forgetSerial = forget;
            watch.settled = true;
        };
        if (watch.subscription == nullptr) {
            subscribeHeapRuns(space);
            full(HeapWatchFull::NewSpace);
        } else if (!watch.settled) {
            full(HeapWatchFull::NewSpace);
        } else if (forget != watch.forgetSerial || (forget & 1u) != 0) {
            full(HeapWatchFull::Forget);
        } else {
            auto& subscription = *watch.subscription;
            watch.settled = false;
            const auto next = GuestMemory::SubscriptionGeneration(subscription);
            if (sample) at = Clock::now();
            std::vector<std::size_t> todo;
            GuestMemory::CollectWritesEach(watch.ranges, todo);
            if (sample) lap(HeapRefreshStep::Sweep);
            std::vector<GuestMemory::BlockRange> bumpedBlocks;
            std::vector<GuestMemory::BlockRange> lookupBlocks;
            const auto bumpedRuns = [&](std::size_t minIndex, std::vector<std::size_t>& out) {
                for (const auto* list : {&bumpedBlocks, &lookupBlocks}) {
                    for (const auto& range : *list) heapRunsOverlapping(space, range.first * HeapWatchBlockBytes, (range.last + 1) * HeapWatchBlockBytes, minIndex, out);
                }
            };
            if (!GuestMemory::SubscriptionBumpsSince(subscription, watch.baseline, bumpedBlocks, lookupBlocks)) {
                full(HeapWatchFull::Overflow);
            } else {
                const auto bumpedBefore = todo.size();
                bumpedRuns(0, todo);
                call.bumpedRuns += todo.size() - bumpedBefore;
                call.rechecked += watch.recheck.size();
                todo.insert(todo.end(), watch.recheck.begin(), watch.recheck.end());
                HeapRunSources sources;
                sources.build();
                ++call.builds;
                sources.changedRanges(nullptr, [&](std::uint64_t begin, std::uint64_t end) { heapRunsOverlapping(space, begin, end, 0, todo); });
                std::sort(todo.begin(), todo.end());
                todo.erase(std::unique(todo.begin(), todo.end()), todo.end());
                if (sample) lap(HeapRefreshStep::Bumps);
                bool finished = true;
                if (watchMode == HeapWatchMode::Verify) {
                    const auto candidates = todo;
                    changedRuns.clear();
                    appendedRuns.clear();
                    stageOne();
                    call.visited += runs;
                    ++call.watchVerified;
                    for (const auto index : appendedRuns) {
                        if (std::binary_search(candidates.begin(), candidates.end(), index)) continue;
                        std::vector<std::size_t> late;
                        if (!GuestMemory::SubscriptionBumpsSince(subscription, next, bumpedBlocks, lookupBlocks)) late.push_back(index);
                        bumpedRuns(0, late);
                        if (std::find(late.begin(), late.end(), index) != late.end()) {
                            ++call.watchRaces;
                            continue;
                        }
                        const auto& run = space.heapRuns[index];
                        char message[320];
                        std::snprintf(message, sizeof(message), "APS5_VERIFY_CHANGED_HEAP_RUNS: heap run %zu at 0x%llx+0x%llx changed, but no write since the last refresh named it and it was not refreshed last time", index, static_cast<unsigned long long>(run.begin), static_cast<unsigned long long>(run.bytes));
                        throw std::runtime_error(message);
                    }
                } else {
                    changedRuns.clear();
                    const auto addFrom = [&](std::size_t minIndex, std::vector<std::size_t>& found, std::size_t pos) {
                        std::size_t added = 0;
                        for (const auto run : found) {
                            if (run < minIndex) continue;
                            todo.push_back(run);
                            ++added;
                        }
                        if (added == 0) return;
                        std::sort(todo.begin() + static_cast<std::ptrdiff_t>(pos), todo.end());
                        todo.erase(std::unique(todo.begin() + static_cast<std::ptrdiff_t>(pos), todo.end()), todo.end());
                    };
                    std::vector<std::size_t> found;
                    auto mark = next;
                    std::size_t unvisited = 0;
                    for (std::size_t pos = 0; pos < todo.size();) {
                        if (sample) at = Clock::now();
                        if (sources.stale()) {
                            const auto previous = sources;
                            sources.build();
                            ++call.builds;
                            found.clear();
                            sources.changedRanges(&previous, [&](std::uint64_t begin, std::uint64_t end) { heapRunsOverlapping(space, begin, end, unvisited, found); });
                            addFrom(unvisited, found, pos);
                            if (sample) lap(HeapRefreshStep::Builds);
                        }
                        const auto index = todo[pos++];
                        ++call.visited;
                        unvisited = index + 1;
                        const auto& run = space.heapRuns[index];
                        const bool flagged = sources.flagged(run.begin, run.begin + run.bytes, runMirrors(index));
                        if (sample) lap(HeapRefreshStep::Flags);
                        if (!flagged) {
                            batchedRun(index);
                            continue;
                        }
                        ++call.flagged;
                        perRun(index);
                        if (index + 1 >= runs) continue;
                        if (call.flagged == HeapWatchFlagLimit) {
                            ++call.full[static_cast<std::size_t>(HeapWatchFull::FlagLimit)];
                            for (auto rest = index + 1; rest < runs; ++rest) perRun(rest);
                            call.visited += runs - index - 1;
                            break;
                        }
                        found.clear();
                        const auto previous = sources;
                        sources.build();
                        ++call.builds;
                        sources.changedRanges(&previous, [&](std::uint64_t begin, std::uint64_t end) { heapRunsOverlapping(space, begin, end, index + 1, found); });
                        const auto now = GuestMemory::SubscriptionGeneration(subscription);
                        if (now != mark) {
                            if (!GuestMemory::SubscriptionBumpsSince(subscription, mark, bumpedBlocks, lookupBlocks)) {
                                ++call.full[static_cast<std::size_t>(HeapWatchFull::Overflow)];
                                for (auto rest = index + 1; rest < runs; ++rest) perRun(rest);
                                call.visited += runs - index - 1;
                                finished = false;
                                break;
                            }
                            mark = now;
                            bumpedRuns(index + 1, found);
                        }
                        addFrom(index + 1, found, pos);
                        if (sample) lap(HeapRefreshStep::Builds);
                    }
                    call.skipped += runs - std::min<std::size_t>(runs, call.visited);
                }
                keepChanged();
                watch.baseline = next;
                GuestMemory::TrimSubscriptionBumps(subscription, next);
                watch.settled = finished;
            }
        }
    }
    if (outcome != nullptr && runs != 0) {
        const bool watched = watchMode == HeapWatchMode::Watch && watch.ordered && watch.subscription != nullptr;
        if (!watched) {
            outcome->unarmed = SpaceMemoUnarmed::NotWatched;
        } else if (!watch.settled) {
            outcome->unarmed = SpaceMemoUnarmed::NotSettled;
        } else {
            // The generation first: a bump after it unarms the memo at the next hit, a bump before it
            // (another thread's walk while this refresh ran, possibly over a run already visited) is
            // in the scan below, and its runs are revisited.
            outcome->generation = GuestMemory::SubscriptionGeneration(*watch.subscription);
            std::vector<GuestMemory::BlockRange> bumpedBlocks;
            std::vector<GuestMemory::BlockRange> lookupBlocks;
            if (!GuestMemory::SubscriptionBumpsSince(*watch.subscription, watch.baseline, bumpedBlocks, lookupBlocks)) {
                outcome->unarmed = SpaceMemoUnarmed::BumpsLost;
            } else {
                std::vector<std::size_t> bumped;
                for (const auto* list : {&bumpedBlocks, &lookupBlocks}) {
                    for (const auto& range : *list) heapRunsOverlapping(space, range.first * HeapWatchBlockBytes, (range.last + 1) * HeapWatchBlockBytes, 0, bumped);
                }
                const auto sortUnique = [](std::vector<std::size_t>& list) {
                    std::sort(list.begin(), list.end());
                    list.erase(std::unique(list.begin(), list.end()), list.end());
                };
                sortUnique(bumped);
                sortUnique(flaggedRuns);
                sortUnique(appendedRuns);
                outcome->recheck = watch.recheck;
                for (const auto index : watch.recheck) ++(std::binary_search(appendedRuns.begin(), appendedRuns.end(), index) ? outcome->recheckChanged : outcome->recheckUnwatched);
                outcome->flagged = flaggedRuns.size();
                outcome->syncsFound = syncsFound;
                outcome->bumped = bumped.size();
                auto& list = outcome->revisit;
                list = watch.recheck;
                list.insert(list.end(), flaggedRuns.begin(), flaggedRuns.end());
                list.insert(list.end(), bumped.begin(), bumped.end());
                sortUnique(list);
                outcome->revisitFlagged.resize(list.size());
                for (std::size_t slot = 0; slot < list.size(); ++slot) outcome->revisitFlagged[slot] = std::binary_search(flaggedRuns.begin(), flaggedRuns.end(), list[slot]) ? 1 : 0;
            }
        }
    }
    account();
    return checked;
}

// A space hit's heap runs need no full refresh (see spaceRefreshMemo): the runs the armed memo still
// revisits, or nothing when it missed. Counted either way.
std::optional<HeapRevisit> heapRunsQuiet(const GuestBufferMemory::AddressSpace& space) {
    auto& memo = space.refreshMemo;
    std::optional<SpaceMemoMiss> miss;
    HeapRevisit revisit;
    {
        std::lock_guard lock(memo.mutex);
        buildMemoSpans(space, memo);
        const auto& watch = space.heapWatch;
        const auto epoch = GuestMemory::CollectEpoch();
        const auto arm = std::find_if(memo.heap.begin(), memo.heap.end(), [&](const auto& entry) { return entry.armed && entry.mark.epoch == epoch; });
        if (epoch == 0 || arm == memo.heap.end()) {
            miss = SpaceMemoMiss::NotArmed;
        } else if (!space.heapRuns.empty() && (watch.subscription.get() != arm->subscription || watch.subscription == nullptr || !watch.settled || watch.recheck != arm->recheck || GuestMemory::SubscriptionGeneration(*watch.subscription) != arm->generation)) {
            // The subscription has not moved since this thread's refresh ended: another thread's
            // refresh since then found no write over the runs either (a write it found bumps it).
            miss = SpaceMemoMiss::Watch;
        } else {
            const auto now = takeSpaceMark();
            // Stores into the heap mirrors themselves leave the runs quiet only where a refresh would
            // skip their sync too (cleanMirrorRun): both switches on, and the open batch's passes and
            // dispatch runs ended, so every span noted since the mark is ordered by its barrier.
            // Otherwise any such span since the mark sends the hit to the refresh.
            const bool mirrorSpans = !refreshSkipClean() || !refreshSkipOpen() || (now.recorder != nullptr && !now.recorder->OpenWorkBarriered());
            miss = spaceQuiet(arm->mark, now, memo.heapSpans, mirrorSpans, true);
            // Nothing new reached the runs up to `now`: a later check need only look past it. The runs
            // the arming refresh left work on (rechecks, flagged, bumped) are refreshed again.
            if (!miss.has_value()) {
                arm->mark = now;
                revisit.runs = arm->revisit;
                revisit.flagged = arm->revisitFlagged;
                revisit.slot = static_cast<std::size_t>(arm - memo.heap.begin());
                revisit.serial = arm->serial;
            }
        }
    }
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    if (miss.has_value()) {
        ++state.spaceMemoMissed[static_cast<std::size_t>(*miss)];
        return std::nullopt;
    }
    ++state.spaceMemoServed;
    state.spaceRevisitRuns += revisit.runs.size();
    return revisit;
}

// After a full refresh of a space hit's heap runs that started at `mark`: arms the memo when it ran in
// order and settled, in a collect epoch of this thread, with the runs a quiet hit still revisits.
void armHeapRuns(const GuestBufferMemory::AddressSpace& space, const SpaceMark& mark, HeapRefreshOutcome& outcome) {
    auto& memo = space.refreshMemo;
    if (mark.epoch == 0 || GuestMemory::CollectEpoch() != mark.epoch) outcome.unarmed = SpaceMemoUnarmed::NoEpoch;
    const bool armed = !outcome.unarmed.has_value();
    {
        std::lock_guard lock(memo.mutex);
        auto arm = std::find_if(memo.heap.begin(), memo.heap.end(), [&](const auto& entry) { return entry.armed && entry.mark.epoch == mark.epoch; });
        if (arm == memo.heap.end() && armed) {
            arm = memo.heap.begin() + static_cast<std::ptrdiff_t>(memo.nextHeap);
            memo.nextHeap = (memo.nextHeap + 1) % memo.heap.size();
        }
        if (arm != memo.heap.end()) {
            arm->armed = armed;
            if (armed) {
                arm->mark = mark;
                arm->subscription = space.heapWatch.subscription.get();
                arm->generation = outcome.generation;
                arm->recheck = std::move(outcome.recheck);
                arm->revisit = std::move(outcome.revisit);
                arm->revisitFlagged = std::move(outcome.revisitFlagged);
                arm->serial = ++memo.nextHeapSerial;
            }
        }
    }
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    if (!armed) {
        ++state.spaceMemoUnarmed[static_cast<std::size_t>(*outcome.unarmed)];
        return;
    }
    ++state.spaceMemoArmed;
    state.spaceRevisitRecheckUnwatched += outcome.recheckUnwatched;
    state.spaceRevisitRecheckChanged += outcome.recheckChanged;
    state.spaceRevisitFlagged += outcome.flagged;
    state.spaceRevisitSyncsFound += outcome.syncsFound;
    state.spaceRevisitBumped += outcome.bumped;
    if (outcome.recheckUnwatched + outcome.recheckChanged + outcome.flagged + outcome.bumped == 0) ++state.spaceRevisitArmsEmpty;
}

// After a quiet hit's revisit (APS5_NO_REVISIT_PRUNE unset): the armed memo keeps only the runs the revisit
// left work on (`kept`, slots of the revisited list: flagged runs, and runs changed since their
// verification or unwatched). Skipped when the memo was armed or pruned again meanwhile.
void pruneHeapRevisit(const GuestBufferMemory::AddressSpace& space, const HeapRevisit& revisit, const std::vector<std::size_t>& kept) {
    if (kept.size() == revisit.runs.size()) {
        auto& state = Mirrors();
        std::lock_guard lock(state.mutex);
        state.spaceRevisitKept += kept.size();
        return;
    }
    auto& memo = space.refreshMemo;
    bool pruned = false;
    {
        std::lock_guard lock(memo.mutex);
        auto& arm = memo.heap[revisit.slot];
        if (arm.armed && arm.serial == revisit.serial && arm.revisit.size() == revisit.runs.size()) {
            std::vector<std::size_t> runs;
            std::vector<std::uint8_t> flagged;
            runs.reserve(kept.size());
            flagged.reserve(kept.size());
            for (const auto slot : kept) {
                runs.push_back(arm.revisit[slot]);
                flagged.push_back(arm.revisitFlagged[slot]);
            }
            arm.revisit = std::move(runs);
            arm.revisitFlagged = std::move(flagged);
            arm.serial = ++memo.nextHeapSerial;
            pruned = true;
        }
    }
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    state.spaceRevisitKept += kept.size();
    if (pruned) state.spaceRevisitPruned += revisit.runs.size() - kept.size();
    else ++state.spaceRevisitPruneStale;
}

// A space hit's heap refresh: through the memo unless APS5_NO_SPACE_REFRESH_MEMO is set (a quiet hit
// revisits only the runs the memo names; any other refreshes in full and arms the memo again).
std::vector<std::pair<std::size_t, std::uint64_t>> refreshSpaceHeapRuns(const GuestBufferMemory::AddressSpace& space, std::vector<RefreshBlock>& blocks, HeapRefreshCaller caller) {
    if (!spaceRefreshMemo()) return refreshHeapRuns(space, blocks, caller);
    if (const auto revisit = heapRunsQuiet(space); revisit.has_value()) {
        if (revisit->runs.empty()) return {};
        if (!revisitPrune()) return refreshHeapRuns(space, blocks, caller, nullptr, &*revisit);
        std::vector<std::size_t> kept;
        auto checked = refreshHeapRuns(space, blocks, caller, nullptr, &*revisit, &kept);
        pruneHeapRevisit(space, *revisit, kept);
        return checked;
    }
    const auto mark = takeSpaceMark();
    HeapRefreshOutcome outcome;
    auto checked = refreshHeapRuns(space, blocks, caller, &outcome);
    armHeapRuns(space, mark, outcome);
    return checked;
}

bool heapMirrorWatched(ImageMirror& mirror) {
    const auto serial = GuestMemory::UnwatchSerial();
    if (mirror.watchedSerial.load(std::memory_order_relaxed) == serial) return true;
    if (!mirrorWatched(mirror)) return false;
    mirror.watchedSerial.store(serial, std::memory_order_relaxed);
    return true;
}

bool importsNow(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t address) {
    if (context.hostImportAlignment == 0) return false;
    if (importsStale(context, state)) return true;
    const MirrorsYield yield(state, state.useCounter + 1);
    return importAllocation(context, state, address, lease, ImportRequester::Build, 0, true) != nullptr;
}

const char* heapCopyReason(bool overBudget, bool watched) {
    if (overBudget) return watched ? "import over the host import budget, heap mirror refused" : "import over the host import budget, heap not fully write-watched";
    return watched ? "heap mirror refused" : "heap not fully write-watched";
}

// The mirror for a leased image range: the existing one, or a new one when none exists or the
// registered Range object changed (a protection change). Null when the range cannot be mirrored. An
// existing writable mirror's blocks are appended to `blocks` for the caller's one compare of every
// Which path asks acquireMirror for a mirror; stored on the mirror it makes (ImageMirror::madeBy).
enum class MirrorMaker : std::uint8_t { Other, BuildRange, BuildPiece, SparseOwner, SparseJoined, Count };
constexpr std::array<const char*, static_cast<std::size_t>(MirrorMaker::Count)> MirrorMakerNames{"other", "build range", "build piece", "sparse bind of the range's owner", "sparse bind of a joined heap"};
thread_local MirrorMaker mirrorMaker = MirrorMaker::Other;

struct MirrorMakerScope {
    explicit MirrorMakerScope(MirrorMaker maker) : previous(mirrorMaker) { mirrorMaker = maker; }
    ~MirrorMakerScope() { mirrorMaker = previous; }
    MirrorMakerScope(const MirrorMakerScope&) = delete;
    MirrorMakerScope& operator=(const MirrorMakerScope&) = delete;
    MirrorMaker previous;
};

std::shared_ptr<ImageMirror> acquireMirror(const Context& context, const std::shared_ptr<const GuestAllocations::Range>& range, std::vector<RefreshBlock>& blocks, bool heap, std::uint64_t begin = 0, std::uint64_t bytes = 0, bool joinedHeap = false, const Pieces& spans = {}) {
    auto selected = *range;
    if (bytes != 0) {
        Require(begin >= range->address && bytes <= range->bytes && begin - range->address <= range->bytes - bytes, "heap mirror selection exceeds its registered range");
        selected.address = begin;
        selected.bytes = static_cast<std::size_t>(bytes);
    }
    auto& state = Mirrors();
    std::shared_ptr<ImageMirror> mirror;
    {
        std::lock_guard lock(state.mutex);
        if (state.device != context.device) {
            for (auto& [base, entry] : state.entries) entry->listed = false;
            state.entries.clear();
            state.failed.clear();
            state.heapBytes = 0;
            state.device = context.device;
            ++state.version;
        }
        if (state.failed.contains(selected.address)) return nullptr;
        const auto found = state.entries.find(selected.address);
        if (found != state.entries.end() && sameRange(found->second->range, range) && found->second->reserved == selected.bytes && found->second->writable == range->HostWritable() && found->second->heap == heap && found->second->joinedHeap == joinedHeap) mirror = found->second;
    }
    if (mirror != nullptr) {
        if (!mirror->sparse) {
            if (!heap && prepareRefresh(*mirror, selected.address, selected.bytes)) appendBlocks(blocks, *mirror, selected.address, selected.bytes);
            return mirror;
        }
        if (refreshSparseMirror(*mirror, blocks)) return mirror;
    }
    Pieces pieces;
    if (!spans.empty() || !GuestMemory::Accessible(reinterpret_cast<const void*>(selected.address), selected.bytes, range->HostWritable() && !heap)) {
        if (!heap || !sparseMirrorsEnabled()) return nullptr;
        pieces = committedPieces(selected.address, selected.bytes, spans);
        if (pieces.empty()) return nullptr;
    }
    const bool sparse = !pieces.empty();
    mirror = std::make_shared<ImageMirror>();
    mirror->base = selected.address;
    mirror->bytes = sparse ? sparseExtent(selected.address, selected.bytes, pieces) : selected.bytes;
    mirror->reserved = selected.bytes;
    mirror->sparse = sparse;
    mirror->writable = range->HostWritable();
    mirror->heap = heap;
    mirror->joinedHeap = joinedHeap;
    mirror->madeBy = static_cast<std::uint8_t>(mirrorMaker);
    mirror->spans = spans;
    mirror->range = range;
    GuestRuns backed;
    if (heap) {
        std::uint64_t generation = 0;
        const auto serial = GuestMemory::UnwatchSerial();
        if (sparse) {
            syncRange(mirror->base, mirror->bytes);
            if (mirrorWatched(*mirror)) generation = collectPieces(pieces);
        } else {
            prepareRefresh(*mirror, selected.address, selected.bytes);
            generation = GuestMemory::CollectWrites(selected.address, selected.bytes);
        }
        constexpr std::uint64_t block = 65536;
        mirror->generations.assign(static_cast<std::size_t>(((mirror->base + mirror->bytes + block - 1) / block) - mirror->base / block), generation);
        if (generation == 0) {
            std::shared_ptr<ImageMirror> stale;
            std::lock_guard lock(state.mutex);
            ++state.heapUnwatched;
            if (const auto found = state.entries.find(selected.address); found != state.entries.end() && found->second->heap) {
                unlistMirror(state, *found->second);
                stale = std::move(found->second);
                state.entries.erase(found);
                ++state.version;
            }
            return nullptr;
        }
        mirror->watchedSerial.store(serial, std::memory_order_relaxed);
        if (context.sparseBinding && context.sparseResidencyBuffer && context.sparseResidencyAliased) backed = GuestNonzeroBlocks(sparse ? clipPieces(pieces, mirror->base, mirror->base + mirror->bytes) : GuestRuns{{mirror->base, mirror->base + mirror->bytes}});
        auto need = blockBytes(backed);
        reserveHeapBytes(selected.address, selected.bytes, need);
        bool waive = false;
        for (int attempt = 0;; ++attempt) try {
            const WaiveHeapMirrorSlabRefusal waived(waive);
            mirror->resident = ResidentBuffer::Create(context, mirror->base, mirror->bytes, backed);
            break;
        } catch (const std::runtime_error& error) {
            if (attempt < 8 && shrinkHeapMirrorBudget(error)) {
                sweepMirrors(need, selected.address);
                continue;
            }
            if (!waive && dynamic_cast<const HeapMirrorSlabRefused*>(&error) != nullptr) {
                waive = true;
                continue;
            }
            std::uint64_t held = 0;
            {
                std::lock_guard lock(state.mutex);
                state.heapBytes -= need;
                held = state.heapBytes;
            }
            throw std::runtime_error(heapMirrorError(selected.address, selected.bytes, held, error.what()));
        }
        if (mirror->resident == nullptr) {
            {
                std::lock_guard lock(state.mutex);
                state.heapBytes -= need;
            }
            need = mirror->bytes;
            reserveHeapBytes(selected.address, selected.bytes, need);
        }
        mirror->accounted = need;
    }
    if (mirror->resident != nullptr) {
        {
            const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::MirrorRefresh);
            for (const auto& [first, last] : backed) {
                for (auto at = first; at < last;) {
                    const auto next = std::min(last, (at / ResidentBuffer::BlockBytes + 1) * ResidentBuffer::BlockBytes);
                    GuestMemory::Read(at, std::span<std::byte>(mirror->resident->Block(at), static_cast<std::size_t>(next - at)));
                    at = next;
                }
                mirror->resident->MarkChanged(first / ResidentBuffer::BlockBytes * ResidentBuffer::BlockBytes, (last + ResidentBuffer::BlockBytes - 1) / ResidentBuffer::BlockBytes * ResidentBuffer::BlockBytes);
            }
        }
        mirror->committed = std::move(pieces);
        std::lock_guard lock(state.mutex);
        ++state.rebuilds;
        mirror->serial = (1ull << 63u) | ++state.serials;
        if (const auto found = state.entries.find(selected.address); found != state.entries.end() && found->second->heap) unlistMirror(state, *found->second);
        mirror->listed = true;
        state.entries[selected.address] = mirror;
        ++state.version;
        return mirror;
    }
    try {
        mirror->buffer = std::make_shared<Buffer>(context, static_cast<std::size_t>(mirror->bytes), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | (heap ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : VkBufferUsageFlags{0}));
    } catch (const std::runtime_error& error) {
        if (heap) {
            std::uint64_t held = 0;
            {
                std::lock_guard lock(state.mutex);
                state.heapBytes -= mirror->accounted;
                held = state.heapBytes;
            }
            throw std::runtime_error(heapMirrorError(selected.address, selected.bytes, held, error.what()));
        }
        std::fprintf(stderr, "[gpu] image mirror of 0x%llx+0x%llx failed: %s; falling back to copies\n", static_cast<unsigned long long>(selected.address), static_cast<unsigned long long>(selected.bytes), error.what());
        std::lock_guard lock(state.mutex);
        state.failed.insert(selected.address);
        return nullptr;
    }
    // Read stores GPU results pending in the range first (write-backs of earlier copies of it);
    // named for the [hooksync] attribution like the refresh's flush.
    {
        const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::MirrorRefresh);
        const auto target = mirror->buffer->Bytes().first(static_cast<std::size_t>(mirror->bytes));
        if (!sparse) GuestMemory::Read(selected.address, target);
        std::size_t cursor = 0;
        for (const auto& [first, last] : pieces) {
            const auto at = static_cast<std::size_t>(first - mirror->base);
            std::memset(target.data() + cursor, 0, at - cursor);
            GuestMemory::Read(first, target.subspan(at, static_cast<std::size_t>(last - first)));
            cursor = static_cast<std::size_t>(last - mirror->base);
        }
        if (sparse) std::memset(target.data() + cursor, 0, target.size() - cursor);
        AgcDriver::PerformanceTrace::Transferred(heap ? AgcDriver::TransferReason::ResidentMirror : AgcDriver::TransferReason::InputMirror, target.size());
        mirror->committed = std::move(pieces);
    }
    if (range->HostWritable() && !heap) mirror->shadow.assign(mirror->buffer->Bytes().begin(), mirror->buffer->Bytes().end());
    std::lock_guard lock(state.mutex);
    ++state.rebuilds;
    mirror->serial = (1ull << 63u) | ++state.serials;
    // A replaced mirror lives on in the regions of recorded work that bound it.
    if (const auto found = state.entries.find(selected.address); found != state.entries.end() && found->second->heap) unlistMirror(state, *found->second);
    mirror->listed = heap;
    state.entries[selected.address] = mirror;
    ++state.version;
    return mirror;
}

std::shared_ptr<ImageMirror> findMirror(const Context& context, std::uint64_t begin, std::uint64_t end) {
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device || state.entries.empty()) return nullptr;
    auto found = state.entries.upper_bound(begin);
    if (found == state.entries.begin()) return nullptr;
    --found;
    const auto& mirror = found->second;
    if (mirror->heap || begin < mirror->base || end > mirror->base + mirror->bytes || mirror->range.expired()) return nullptr;
    return mirror;
}

std::shared_ptr<const GuestAllocations::Range> fixedImageRange(std::uint64_t begin, std::uint64_t end) {
    const auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
    auto found = std::upper_bound(lease.begin(), lease.end(), begin, [](std::uint64_t address, const auto& range) { return address < range->address; });
    if (found == lease.begin()) return nullptr;
    const auto& range = *--found;
    if (!range->readable || range->HostWritable() || range->releasable || end > range->address + range->bytes) return nullptr;
    return range;
}

void sweepMirrors(std::uint64_t neededBytes, std::uint64_t protectAddress) {
    ReferenceStorage::Shared().ReleaseIdle();
    const bool released = releaseExpiredJoinedHeaps();
    auto space = Spaces().current.load();
    auto& state = Mirrors();
    std::vector<std::shared_ptr<ImageMirror>> dropped;
    std::lock_guard lock(state.mutex);
    if (released) ++state.version;
    if (neededBytes == 0 && space != nullptr && state.pinnedSpace == space->serial && state.pinnedVersion == state.version) return;
    if (neededBytes != 0 && state.heapBytes + neededBytes > heapMirrorBudget()) {
        if (auto cached = Spaces().current.exchange(nullptr); cached != nullptr) {
            space.reset();
            cached.reset();
        }
    }
    ++state.sweeps;
    bool pinned = space != nullptr;
    std::size_t leased = 0;
    for (auto it = state.entries.begin(); it != state.entries.end();) {
        if (!it->second->range.expired()) {
            if (pinned) {
                while (leased < space->lease.size() && space->lease[leased]->address < it->first) ++leased;
                pinned = leased < space->lease.size() && sameRange(it->second->range, space->lease[leased]);
            }
            ++it;
            continue;
        }
        if (it->second->heap) unlistMirror(state, *it->second);
        dropped.push_back(std::move(it->second));
        it = state.entries.erase(it);
        ++state.version;
    }
    if (neededBytes != 0 && state.heapBytes + neededBytes > heapMirrorBudget()) {
        std::unordered_set<const ImageMirror*> queued;
        if (buildingBlocks != nullptr) {
            for (const auto& block : *buildingBlocks) queued.insert(block.mirror);
        }
        std::unordered_set<const ImageMirror*> held;
        if (buildingBufferMemory != nullptr) {
            const auto mirrors = buildingBufferMemory->HeldMirrors();
            held.insert(mirrors.begin(), mirrors.end());
        }
        std::vector<std::map<std::uint64_t, std::shared_ptr<ImageMirror>>::iterator> candidates;
        for (auto it = state.entries.begin(); it != state.entries.end(); ++it) {
            if (!it->second->heap || it->first == protectAddress || queued.count(it->second.get()) != 0) continue;
            const bool buildingHolds = held.count(it->second.get()) != 0;
            const auto allowedCount = (buildingHolds && !it->second->writable) ? 2 : 1;
            if (it->second.use_count() == allowedCount) candidates.push_back(it);
        }
        std::sort(candidates.begin(), candidates.end(), [](const auto& left, const auto& right) {
            if (left->second->lastDispatch != right->second->lastDispatch) return left->second->lastDispatch < right->second->lastDispatch;
            if (left->second->writable != right->second->writable) return !left->second->writable;
            return left->first < right->first;
        });
        for (const auto& victim : candidates) {
            if (state.heapBytes + neededBytes <= heapMirrorBudget()) break;
            if (buildingBufferMemory != nullptr) {
                buildingBufferMemory->RecordEvicted(victim->first);
                if (held.erase(victim->second.get()) != 0) {
                    buildingBufferMemory->EvictMirror(victim->second);
                }
            }
            unlistMirror(state, *victim->second);
            dropped.push_back(std::move(victim->second));
            state.entries.erase(victim);
            ++state.version;
            ++state.evictions;
        }
    }
    state.pinnedSpace = pinned ? space->serial : 0;
    state.pinnedVersion = state.version;
}

// Heap mirrors released for imports, by the build path whose import covered them (pieces of a range,
// the range's own import, or the import made by evicting idle imports past APS5_ADDRESS_COPY_MAX_MIB)
// and by whether that build made the import or found it held. Index: path * 2 + made.
enum class MirrorReleaser : std::uint8_t { Pieces, Build, BuildEvicting, Count };
constexpr std::array<const char*, static_cast<std::size_t>(MirrorReleaser::Count)> MirrorReleaserNames{"pieces", "range import", "import by evicting idle imports"};
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(MirrorReleaser::Count) * 2> heapReleasedBy{};
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(MirrorReleaser::Count) * 2> heapReleasedBytesBy{};

// The same releases by the path that made the mirror, and how often one address is released again.
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(MirrorMaker::Count)> heapReleasedMadeBy{};
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(MirrorMaker::Count)> heapReleasedMadeByBytes{};
struct ReleasedMirrorAddress {
    std::uint64_t count = 0;
    std::uint64_t bytes = 0;
    std::uint8_t madeBy = 0;
    bool joined = false;
    bool sparse = false;
};
// Under Mirrors().mutex; cleared when it passes 65,536 addresses.
std::unordered_map<std::uint64_t, ReleasedMirrorAddress> releasedMirrorAddresses;
std::uint64_t releasedAgain = 0;

void noteReleasedMirror(const ImageMirror& mirror) {
    const auto maker = std::min<std::size_t>(mirror.madeBy, heapReleasedMadeBy.size() - 1);
    heapReleasedMadeBy[maker].fetch_add(1, std::memory_order_relaxed);
    heapReleasedMadeByBytes[maker].fetch_add(mirror.accounted, std::memory_order_relaxed);
    if (releasedMirrorAddresses.size() > 65536) releasedMirrorAddresses.clear();
    auto& seen = releasedMirrorAddresses[mirror.base];
    if (seen.count != 0) ++releasedAgain;
    seen = {seen.count + 1, mirror.bytes, mirror.madeBy, mirror.joinedHeap, mirror.sparse};
}

std::uint8_t releaserTag(MirrorReleaser path, bool made) {
    return static_cast<std::uint8_t>(static_cast<std::uint8_t>(path) * 2u + (made ? 1u : 0u));
}

void releaseImportedMirrors(const Context& context, std::span<const std::pair<std::uint64_t, std::uint64_t>> imported, std::span<const std::uint8_t> by = {}) {
    if (imported.empty()) return;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> coverage(imported.begin(), imported.end());
    std::sort(coverage.begin(), coverage.end());
    std::size_t count = 0;
    for (const auto& interval : coverage) {
        if (count != 0 && interval.first <= coverage[count - 1].second) coverage[count - 1].second = std::max(coverage[count - 1].second, interval.second);
        else coverage[count++] = interval;
    }
    coverage.resize(count);
    std::vector<std::shared_ptr<ImageMirror>> released;
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device || state.entries.empty()) return;
    for (std::size_t index = 0; index < imported.size(); ++index) {
        const auto [begin, end] = imported[index];
        auto it = state.entries.upper_bound(begin);
        if (it != state.entries.begin()) --it;
        while (it != state.entries.end() && it->first < end) {
            const auto& mirror = it->second;
            if ((!mirror->heap && !mirror->compared) || mirror->base + mirror->bytes <= begin) {
                ++it;
                continue;
            }
            if (mirror->joinedHeap) {
                const auto covered = std::upper_bound(coverage.begin(), coverage.end(), mirror->base, [](std::uint64_t address, const auto& interval) { return address < interval.first; });
                if (covered == coverage.begin() || std::prev(covered)->second < mirror->base + mirror->reserved) {
                    ++it;
                    continue;
                }
            }
            if (mirror->compared) ++state.comparedReleased;
            else {
                ++state.heapImported;
                state.heapImportedBytes += mirror->accounted;
                if (importHeatProfiled()) noteReleasedMirror(*mirror);
                if (index < by.size() && by[index] < heapReleasedBy.size()) {
                    heapReleasedBy[by[index]].fetch_add(1, std::memory_order_relaxed);
                    heapReleasedBytesBy[by[index]].fetch_add(mirror->accounted, std::memory_order_relaxed);
                }
            }
            unlistMirror(state, *mirror);
            released.push_back(std::move(it->second));
            it = state.entries.erase(it);
            ++state.version;
        }
    }
}

void reportMirrors() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    auto& state = Mirrors();
    const auto now = std::chrono::steady_clock::now();
    if (now - state.lastReport < std::chrono::seconds(10)) return;
    state.lastReport = now;
    std::size_t count = 0;
    std::size_t writable = 0;
    std::size_t heaps = 0;
    std::uint64_t bytes = 0;
    std::uint64_t heapBytes = 0;
    {
        std::lock_guard lock(state.mutex);
        for (const auto& [base, mirror] : state.entries) {
            ++count;
            bytes += mirror->bytes;
            if (mirror->writable) ++writable;
            if (mirror->heap) ++heaps;
        }
        heapBytes = state.heapBytes;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[buffers] image mirrors: %zu ranges (%.1f MiB, %zu writable, %zu heap %.1f MiB), %llu address-based builds served, %llu descriptor sub-ranges bound, %llu sparse heaps bound, %llu rebuilds, %llu refreshes: %llu blocks compared, %llu copied, %llu refresh syncs (unchanged heap runs refreshed without one %llu; kept for an open-batch mirror span %llu, other pending writes %llu, no recorded write %llu, changed or unwatched %llu); heap refills %llu, unwatched heaps %llu (compared instead: %llu new, %llu reused), %llu heap mirrors evicted for budget, %llu heap mirrors released for imports (%.1f MiB)\n", count, bytes / 1048576.0, writable, heaps, heapBytes / 1048576.0, static_cast<unsigned long long>(state.builds), static_cast<unsigned long long>(state.subranges), static_cast<unsigned long long>(state.sparseBinds), static_cast<unsigned long long>(state.rebuilds), static_cast<unsigned long long>(state.refreshes), static_cast<unsigned long long>(state.blocksCompared), static_cast<unsigned long long>(state.blocksCopied), static_cast<unsigned long long>(state.syncs), static_cast<unsigned long long>(state.cleanSkips), static_cast<unsigned long long>(state.cleanOpen), static_cast<unsigned long long>(state.cleanOther), static_cast<unsigned long long>(state.cleanNone), static_cast<unsigned long long>(state.cleanDirty), static_cast<unsigned long long>(state.heapRefills), static_cast<unsigned long long>(state.heapUnwatched), static_cast<unsigned long long>(state.comparedHeaps), static_cast<unsigned long long>(state.comparedHeapReuses), static_cast<unsigned long long>(state.evictions), static_cast<unsigned long long>(state.heapImported), state.heapImportedBytes / 1048576.0);
    if (state.comparedReleased != 0) AgcDriver::ProfilePrint_nid_no_patch("[buffers] compared heaps: %llu released for imports\n", static_cast<unsigned long long>(state.comparedReleased));
    if (state.heapImported != 0) {
        std::string paths;
        for (std::size_t path = 0; path < MirrorReleaserNames.size(); ++path) {
            char text[160];
            std::snprintf(text, sizeof(text), "%s%s: made %llu (%.1f MiB), held %llu (%.1f MiB)", path == 0 ? "" : "; ", MirrorReleaserNames[path], static_cast<unsigned long long>(heapReleasedBy[path * 2 + 1].load(std::memory_order_relaxed)), static_cast<double>(heapReleasedBytesBy[path * 2 + 1].load(std::memory_order_relaxed)) / 1048576.0, static_cast<unsigned long long>(heapReleasedBy[path * 2].load(std::memory_order_relaxed)), static_cast<double>(heapReleasedBytesBy[path * 2].load(std::memory_order_relaxed)) / 1048576.0);
            paths += text;
        }
        AgcDriver::ProfilePrint_nid_no_patch("[buffers] heap mirrors released for imports, by the build's import path (cumulative): %s\n", paths.c_str());
        std::string makers;
        for (std::size_t maker = 0; maker < MirrorMakerNames.size(); ++maker) {
            char text[128];
            std::snprintf(text, sizeof(text), "%s%s %llu (%.1f MiB)", maker == 0 ? "" : ", ", MirrorMakerNames[maker], static_cast<unsigned long long>(heapReleasedMadeBy[maker].load(std::memory_order_relaxed)), static_cast<double>(heapReleasedMadeByBytes[maker].load(std::memory_order_relaxed)) / 1048576.0);
            makers += text;
        }
        std::vector<std::pair<std::uint64_t, ReleasedMirrorAddress>> top;
        std::size_t addresses = 0;
        std::uint64_t again = 0;
        {
            std::lock_guard lock(state.mutex);
            addresses = releasedMirrorAddresses.size();
            again = releasedAgain;
            for (const auto& [address, seen] : releasedMirrorAddresses) {
                top.emplace_back(address, seen);
                std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
                if (top.size() > 6) top.pop_back();
            }
        }
        std::string most;
        for (const auto& [address, seen] : top) {
            char text[192];
            std::snprintf(text, sizeof(text), "%s0x%llx+0x%llx x%llu (%s%s)", most.empty() ? "" : ", ", static_cast<unsigned long long>(address), static_cast<unsigned long long>(seen.bytes), static_cast<unsigned long long>(seen.count), MirrorMakerNames[std::min<std::size_t>(seen.madeBy, MirrorMakerNames.size() - 1)], seen.joined ? ", joined" : seen.sparse ? ", sparse" : "");
            most += text;
        }
        AgcDriver::ProfilePrint_nid_no_patch("[buffers] heap mirrors released for imports, by the path that made them (cumulative): %s; %zu addresses, %llu releases at an address released before; most released: %s\n", makers.c_str(), addresses, static_cast<unsigned long long>(again), most.empty() ? "none" : most.c_str());
    }
    if (spaceRefreshMemo()) {
        std::string missed;
        for (std::size_t reason = 0; reason < static_cast<std::size_t>(SpaceMemoMiss::Count); ++reason) {
            if (state.spaceMemoMissed[reason] == 0) continue;
            char text[64];
            std::snprintf(text, sizeof(text), "%s%s %llu", missed.empty() ? "" : ", ", SpaceMemoMissNames[reason], static_cast<unsigned long long>(state.spaceMemoMissed[reason]));
            missed += text;
        }
        const auto names = [](const auto& counts, const auto& labels, std::size_t count) {
            std::string out;
            for (std::size_t reason = 0; reason < count; ++reason) {
                if (counts[reason] == 0) continue;
                char text[64];
                std::snprintf(text, sizeof(text), "%s%s %llu", out.empty() ? "" : ", ", labels[reason], static_cast<unsigned long long>(counts[reason]));
                out += text;
            }
            return out.empty() ? std::string("none") : out;
        };
        const auto unarmed = names(state.spaceMemoUnarmed, SpaceMemoUnarmedNames, static_cast<std::size_t>(SpaceMemoUnarmed::Count));
        const auto mirrorMissed = names(state.spaceMirrorMissed, SpaceMemoMissNames, static_cast<std::size_t>(SpaceMemoMiss::Count));
        const auto u = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
        AgcDriver::ProfilePrint_nid_no_patch("[buffers] space refresh memo (cumulative): heap refresh skipped on %llu hits (%llu runs revisited), refreshed on %llu (%s); armed after %llu refreshes (%llu with nothing to revisit), not armed after %llu (%s); armed memos revisit: recheck %llu unwatched + %llu changed, %llu flagged (%llu syncs found work), %llu bumped meanwhile\n", u(state.spaceMemoServed), u(state.spaceRevisitRuns), u(std::accumulate(state.spaceMemoMissed.begin(), state.spaceMemoMissed.end(), std::uint64_t{0})), missed.empty() ? "none" : missed.c_str(), u(state.spaceMemoArmed), u(state.spaceRevisitArmsEmpty), u(std::accumulate(state.spaceMemoUnarmed.begin(), state.spaceMemoUnarmed.end(), std::uint64_t{0})), unarmed.c_str(), u(state.spaceRevisitRecheckUnwatched), u(state.spaceRevisitRecheckChanged), u(state.spaceRevisitFlagged), u(state.spaceRevisitSyncsFound), u(state.spaceRevisitBumped));
        if (revisitPrune()) AgcDriver::ProfilePrint_nid_no_patch("[buffers] space revisit prune (cumulative): quiet-hit revisits kept %llu runs with work (flagged, changed or unwatched), pruned %llu found unchanged; %llu prunes skipped (memo re-armed meanwhile)\n", u(state.spaceRevisitKept), u(state.spaceRevisitPruned), u(state.spaceRevisitPruneStale));
        const auto& flagSources = HeapRunFlagSources();
        AgcDriver::ProfilePrint_nid_no_patch("[buffers] heap run flags by source (cumulative): pending writes %llu, open batch cover %llu, storage images %llu, unit shadows %llu, queued labels %llu; storage image runs already published %llu\n", u(flagSources[0].load(std::memory_order_relaxed)), u(flagSources[1].load(std::memory_order_relaxed)), u(flagSources[2].load(std::memory_order_relaxed)), u(flagSources[3].load(std::memory_order_relaxed)), u(flagSources[4].load(std::memory_order_relaxed)), u(HeapRunImageFlagsServed().load(std::memory_order_relaxed)));
        if (revisitReflag()) AgcDriver::ProfilePrint_nid_no_patch("[buffers] space revisit reflag (cumulative): runs flagged at arming, on quiet hits: %llu still flagged (synced), %llu flag cleared (refreshed unflagged)\n", u(state.spaceRevisitStillFlagged), u(state.spaceRevisitUnflagged));
        AgcDriver::ProfilePrint_nid_no_patch("[buffers] space mirror memo (cumulative): writable mirror ranges %llu served by the space check, %llu checked one by one; hits %llu quiet, missed (%s); armed after %llu hits (%llu with a revisit list of pending ranges), %llu left a prepared range pending; %llu pending ranges revisited on quiet hits\n", u(state.spaceMemoMirrorsServed), u(state.spaceMemoMirrorsChecked), u(state.spaceMirrorServedHits), mirrorMissed.c_str(), u(state.spaceMirrorArmed), u(state.spaceMirrorArmedRevisit), u(state.spaceMirrorLeftPending), u(state.spaceMirrorRevisited));
    }
    if (unlockedRefreshSync() || state.cleanOpenSkipped != 0) AgcDriver::ProfilePrint_nid_no_patch("[buffers] refresh waits (cumulative): %llu open-batch mirror spans skipped outside a pass or run; %llu residual refresh syncs waited unlocked %.0f ms, %llu still pending after two and synced locked\n", static_cast<unsigned long long>(state.cleanOpenSkipped), static_cast<unsigned long long>(state.unlockedSyncs), state.unlockedSyncMs, static_cast<unsigned long long>(state.lockedSyncs));
    if (state.blocksCompared != 0) AgcDriver::ProfilePrint_nid_no_patch("[buffers] block compares by mirror kind (cumulative): writable %llu (%llu copied), heap written since generation %llu (%llu copied), compared heap %llu (%llu copied), heap unanswered by the write walk %llu (%llu copied), sparse %llu (%llu copied)\n", static_cast<unsigned long long>(state.blocksComparedBy[0]), static_cast<unsigned long long>(state.blocksCopiedBy[0]), static_cast<unsigned long long>(state.blocksComparedBy[1]), static_cast<unsigned long long>(state.blocksCopiedBy[1]), static_cast<unsigned long long>(state.blocksComparedBy[2]), static_cast<unsigned long long>(state.blocksCopiedBy[2]), static_cast<unsigned long long>(state.blocksComparedBy[3]), static_cast<unsigned long long>(state.blocksCopiedBy[3]), static_cast<unsigned long long>(state.blocksComparedBy[4]), static_cast<unsigned long long>(state.blocksCopiedBy[4]));
    if (state.epochReused != 0 || state.epochCompared != 0) AgcDriver::ProfilePrint_nid_no_patch("[buffers] mirror epoch memo: %llu writable mirror ranges served by their epoch's compare (%llu by another epoch's), %llu compared (first in the epoch %llu, driver store since %llu, GPU writes pending %llu)\n", static_cast<unsigned long long>(state.epochReused), static_cast<unsigned long long>(state.epochReusedNewer), static_cast<unsigned long long>(state.epochCompared), static_cast<unsigned long long>(state.epochNewEpoch), static_cast<unsigned long long>(state.epochStored), static_cast<unsigned long long>(state.epochPending));
    if (const auto sampled = std::accumulate(state.epochPendingBy.begin(), state.epochPendingBy.end(), std::uint64_t{0}); sampled != 0) {
        std::vector<std::pair<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>>> hit;
        for (const auto& [range, count] : state.epochPendingRanges) hit.emplace_back(count, range);
        const auto shown = std::min<std::size_t>(hit.size(), 4);
        std::partial_sort(hit.begin(), hit.begin() + static_cast<std::ptrdiff_t>(shown), hit.end(), [](const auto& left, const auto& right) { return left.first > right.first; });
        std::string most;
        for (std::size_t at = 0; at < shown; ++at) {
            char text[96];
            std::snprintf(text, sizeof(text), "%s0x%llx+0x%llx x%llu", at == 0 ? "" : ", ", static_cast<unsigned long long>(hit[at].second.first), static_cast<unsigned long long>(hit[at].second.second - hit[at].second.first), static_cast<unsigned long long>(hit[at].first));
            most += text;
        }
        const auto kib = [](std::uint64_t bytes, std::uint64_t count) { return count == 0 ? 0.0 : static_cast<double>(bytes) / static_cast<double>(count) / 1024.0; };
        AgcDriver::ProfilePrint_nid_no_patch("[buffers] mirror epoch pending causes (cumulative, 1 in %llu sampled): store reach only %llu, written V# %llu, label %llu, queued store %llu, storage image %llu, other %llu; noted range %.1f KiB avg over mirror ranges of %.1f KiB avg; most hit %s\n", static_cast<unsigned long long>(EpochPendingSample), static_cast<unsigned long long>(state.epochPendingBy[0]), static_cast<unsigned long long>(state.epochPendingBy[1]), static_cast<unsigned long long>(state.epochPendingBy[2]), static_cast<unsigned long long>(state.epochPendingBy[3]), static_cast<unsigned long long>(state.epochPendingBy[4]), static_cast<unsigned long long>(state.epochPendingBy[5]), kib(state.epochPendingNotedBytes, state.epochPendingNoted), kib(state.epochPendingRangeBytes, sampled), most.empty() ? "none" : most.c_str());
    }
#ifdef _WIN32
    auto& imports = Imports();
    std::lock_guard importsLock(imports.mutex);
    if (imports.settlesSubmitted != 0 || imports.settlesWaited != 0 || !imports.settles.empty()) AgcDriver::ProfilePrint_nid_no_patch("[buffers] host imports under %llu KiB: %llu settle reads submitted, %llu back in the write watch, %llu kept compared under a storage image, %llu retired during their read (%llu unmaps waited for it), %zu pending; %llu larger imports settled inside their window\n", static_cast<unsigned long long>(PrivateSettleFloorBytes() >> 10u), static_cast<unsigned long long>(imports.settlesSubmitted), static_cast<unsigned long long>(imports.settlesRewatched), static_cast<unsigned long long>(imports.settlesKeptCompared), static_cast<unsigned long long>(imports.settlesParked), static_cast<unsigned long long>(imports.settleUnmapWaits), imports.settles.size(), static_cast<unsigned long long>(imports.settlesWaited));
#endif
}

// Deferred lease release. The lease an address-based build takes (AcquireRegistered) is dropped by its
// write-back, which runs as a completion action when the batch that recorded the work finished; the
// work is no longer synced as soon as it is recorded (that sync was ~30000 waits per 200 s). A guest
// thread that unmaps, mprotects or frees a leased allocation finds it pinned in the registry and calls
// this waiter (with the registry lock released, see GuestAllocationsRequireUnpinned): under the device
// lock it submits the recorder and finishes its batches up to the newest one that was recorded with a
// lease (CountLeaseOutcome notes that serial); the completions release the leases, later batches stay
// in flight, and the registry rescans. A lease held by a build in progress belongs to a worker holding
// the device lock, so the waiter waits for that worker first; once it holds the lock every lease of
// recorded work is in a batch. A lease whose batch was not noted (the record threw between the keep
// and the note) is covered by draining the recorder when the noted serial is already finished. The
// waiter yields instead when its own thread holds the device lock (a driver thread mutating the
// registry mid-packet, as the plain spin did) and reports whether it finished any work.
struct LeaseState {
    AgcDriver::Mutex mutex;
    LeaseStats stats;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
    // Under GuestMemory::GpuMutex: the recorder whose batches hold leases (serials restart with a
    // replaced device's recorder), the serial of its newest batch recorded with a lease, and the
    // newest one a waiter finished.
    const Recorder* leaseRecorder = nullptr;
    std::uint64_t newestLeaseSerial = 0;
    std::uint64_t finishedLeaseSerial = 0;
    std::uint64_t newestWritingLeaseSerial = 0;
    std::atomic<std::uint64_t> notedWritingLeases{0};
    std::atomic<std::uint64_t> finishedWritingLeases{0};
};

LeaseState& Leases() {
    static LeaseState state;
    return state;
}

// APS5_PROFILE_DRAW: AddSnapshot's consistency compares of a captured region against the region
// serving it, made and skipped (see AddSnapshot); printed in the [address-sync] line. Atomic: the
// unlocked stage A of descriptor builds adds snapshots too.
struct SnapshotStats {
    std::atomic<std::uint64_t> checked{0};
    std::atomic<std::uint64_t> skipped{0};
    std::atomic<std::uint64_t> mismatched{0};
};

SnapshotStats& Snapshots() {
    static SnapshotStats stats;
    return stats;
}

bool retireImportsOver(HostImports& imports, std::span<const GuestSpan> spans) {
    GuestAllocations::Lease lease;
    bool leased = false;
    bool retired = false;
    for (;;) {
        bool needed = false;
        {
            std::lock_guard importsLock(imports.mutex);
            for (auto it = imports.imports.begin(); it != imports.imports.end();) {
                if (!holdsRangeOver(it->second, spans)) {
                    ++it;
                    continue;
                }
                if (!leased && RetireShadowReadsRegistered(it->second)) {
                    needed = true;
                    break;
                }
                const auto next = std::next(it);
                countRetire(RetireCause::GuestChange, it->second);
                retireImport(imports.device, imports, it, lease, false);
                it = next;
                retired = true;
            }
        }
        if (!needed) break;
        lease = GuestAllocations::GuestAllocationsAcquireRegistered_nid_postfix();
        leased = true;
    }
    if (leased || retired) {
        auto& state = Leases();
        std::lock_guard lock(state.mutex);
        ++(leased ? state.stats.retireSnapshots : state.stats.retireSnapshotsSkipped);
    }
    return retired;
}

bool leaseOverlaps(const GuestAllocations::Lease& lease, std::uintptr_t address, std::size_t bytes) {
    const auto next = std::lower_bound(lease.begin(), lease.end(), address, [](const auto& range, std::uint64_t value) { return range->address < value; });
    if (next != lease.end() && ((*next)->address == address || (*next)->address < address + bytes)) return true;
    if (next == lease.begin()) return false;
    const auto& previous = *std::prev(next);
    return previous->address + previous->bytes > address;
}

bool dropCachedLease(std::uintptr_t address, std::size_t bytes) {
    auto& spaces = Spaces();
    auto space = spaces.current.load();
    while (space != nullptr && leaseOverlaps(space->lease, address, bytes)) {
        if (!spaces.current.compare_exchange_strong(space, std::shared_ptr<const GuestBufferMemory::AddressSpace>{})) continue;
        spaces.droppedByWaiter.store(true, std::memory_order_relaxed);
        spaces.waiterDrops.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

std::vector<GuestSpan> takeUnmapRun(std::uintptr_t address, std::size_t bytes) {
    auto leaving = GuestAllocations::GuestAllocationsTakeExpectedUnmaps_nid_no_patch(address, bytes);
    if (leaving.added != 0 || leaving.again) {
        auto& state = Leases();
        std::lock_guard lock(state.mutex);
        if (leaving.again) ++state.stats.unmapRunRepeats;
        if (leaving.added != 0) {
            ++state.stats.unmapRunWaits;
            state.stats.unmapsInRuns += leaving.added;
            state.stats.longestUnmapRun = std::max<std::uint64_t>(state.stats.longestUnmapRun, leaving.added);
        }
    }
    return std::move(leaving.spans);
}

bool WaitForLeasesAndImports(std::uintptr_t address, std::size_t bytes) {
    const auto start = std::chrono::steady_clock::now();
    const bool batched = !RuntimeSwitches::Set(RuntimeSwitch::NoBatchedUnmapWaits);
    const auto waited = batched ? takeUnmapRun(address, bytes) : std::vector<GuestSpan>{{address, bytes}};
    bool synced = false;
    bool drained = false;
    bool retiredImport = false;
    bool droppedAddressSpace = false;
    bool locked = false;
    double lockedMs = 0;
    // A range pinned only by the cached address space is released by dropping the cache's
    // reference: no GPU wait, no device lock (the mutating thread may be a driver thread holding
    // it). The registry rescans; a range still pinned by a build or a batch holding the space comes
    // back here and finishes lease batches below.
    if (std::any_of(waited.begin(), waited.end(), [](const GuestSpan& span) { return dropCachedLease(span.first, span.second); })) {
        droppedAddressSpace = true;
        auto& imports = Imports();
        bool overlapsImport = false;
        {
            std::lock_guard importsLock(imports.mutex);
            overlapsImport = std::any_of(waited.begin(), waited.end(), [&](const GuestSpan& span) {
                const auto next = imports.imports.lower_bound(span.first);
                const auto previous = next == imports.imports.begin() ? imports.imports.end() : std::prev(next);
                return (next != imports.imports.end() && next->first < span.first + span.second) || (previous != imports.imports.end() && previous->first + previous->second.bytes > span.first);
            });
        }
        if (!overlapsImport) {
            auto& state = Leases();
            std::lock_guard lock(state.mutex);
            ++state.stats.contentionWaits;
            ++state.stats.cacheDrops;
            state.stats.contentionMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            return true;
        }
    }
    if (Recorder::InCompletion()) throw std::runtime_error("guest allocation mutation cannot wait for an active GPU completion");
    if (GuestMemory::GpuMutex().HeldByThisThread()) {
        auto* recorder = Recorder::Active();
        if (recorder != nullptr && !recorder->Idle()) {
            Recorder::CountSync(4);
            recorder->Sync();
            synced = true;
            drained = true;
        }
        if (recorder != nullptr) recorder->FlushDeferredReleases();
        if (recorder != nullptr) GuestBufferMemory::ReleaseRetainedSpaces(recorder->Id(), recorder->CompletedThrough());
        auto& imports = Imports();
        if (releaseParkedImports(imports, waited)) retiredImport = true;
        if (retireImportsOver(imports, waited)) retiredImport = true;
#ifdef _WIN32
        if (releaseSettleRetired(imports, waited)) retiredImport = true;
#endif
        if (retiredImport && recorder != nullptr && !recorder->Idle()) {
            Recorder::CountSync(4);
            recorder->Sync();
            synced = true;
            drained = true;
        }
        if (retiredImport && recorder != nullptr) recorder->FlushDeferredReleases();
    } else {
        const auto locking = std::chrono::steady_clock::now();
        std::lock_guard lock(GuestMemory::GpuMutex());
        lockedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - locking).count();
        locked = true;
        auto& state = Leases();
        auto* recorder = Recorder::Active();
        const auto target = state.newestLeaseSerial;
        if (recorder != nullptr && recorder == state.leaseRecorder && target > state.finishedLeaseSerial) {
            Recorder::CountSync(4);
            recorder->Submit();
            recorder->FinishUpTo(target);
            state.finishedLeaseSerial = target;
            synced = true;
        } else if (recorder != nullptr && !recorder->Idle()) {
            Recorder::CountSync(4);
            recorder->Sync();
            synced = true;
            drained = true;
        } else {
            std::this_thread::yield();
        }
        if (recorder != nullptr) recorder->FlushDeferredReleases();
        if (recorder != nullptr) GuestBufferMemory::ReleaseRetainedSpaces(recorder->Id(), recorder->CompletedThrough());

        auto& imports = Imports();
        if (releaseParkedImports(imports, waited)) retiredImport = true;
        bool overlapsImport = false;
        {
            std::lock_guard importsLock(imports.mutex);
            for (const auto& [base, entry] : imports.imports) {
                if (holdsRangeOver(entry, waited)) {
                    overlapsImport = true;
                    break;
                }
            }
        }
        if (overlapsImport) {
            if (recorder != nullptr && !recorder->Idle()) {
                Recorder::CountSync(4);
                recorder->Sync();
                synced = true;
                drained = true;
            }
            if (retireImportsOver(imports, waited)) retiredImport = true;
            if (retiredImport && recorder != nullptr && !recorder->Idle()) {
                Recorder::CountSync(4);
                recorder->Sync();
                synced = true;
                drained = true;
            }
        }
#ifdef _WIN32
        if (releaseSettleRetired(imports, waited)) retiredImport = true;
#endif
    }
    if (batched && locked) Recorder::WaitForHandedOffReleases();
    auto& state = Leases();
    std::lock_guard lock(state.mutex);
    ++state.stats.contentionWaits;
    if (locked) ++state.stats.contentionLocks;
    state.stats.contentionLockMs += lockedMs;
    if (droppedAddressSpace) ++state.stats.cacheDrops;
    if (synced) ++state.stats.contentionSyncs;
    if (drained) ++state.stats.contentionDrains;
    state.stats.contentionMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return synced || retiredImport;
}

void ensurePinWaiter() {
    static const bool registered = [] {
        GuestAllocations::GuestAllocationsSetPinWaiter_nid_postfix(&WaitForLeasesAndImports);
        return true;
    }();
    static_cast<void>(registered);
}

void finishLeaseBatches(std::uint64_t target, const void* site) {
    const auto& state = Leases();
    auto* recorder = Recorder::Active();
    if (recorder == nullptr || recorder != state.leaseRecorder || target <= recorder->CompletedThrough()) return;
    if (target >= recorder->OpenSerial()) recorder->Submit();
    Recorder::AnnounceSyncSite(site);
    recorder->FinishUpTo(target);
}

// As finishLeaseBatches, the GPU wait made without the GpuMutex when the caller's acquisition is the
// outermost one (APS5_NO_UNLOCKED_SITE_SYNC unset); false when the recorder was torn down meanwhile.
bool finishLeaseBatchesUnlocked(std::uint64_t target, const void* site) {
    const auto& state = Leases();
    auto* recorder = Recorder::Active();
    if (recorder == nullptr || recorder != state.leaseRecorder || target <= recorder->CompletedThrough()) return true;
    if (target >= recorder->OpenSerial()) recorder->Submit();
    Recorder::AnnounceSyncSite(site);
    return recorder->FinishUpToUnlockedIfOutermost(target);
}

}

bool SyncLeaseWork() {
    static const bool sync = std::getenv("APS5_SYNC_LEASE_DISPATCH") != nullptr;
    return sync;
}

void CountLeaseOutcome(bool synced, std::uint64_t batchSerial, bool writes) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    auto& state = Leases();
    if (!synced) {
        // Serials grow with the submissions, so the newest noted one covers every earlier lease batch
        // of the same recorder.
        GuestMemory::AssertGpuLockHeld("CountLeaseOutcome");
        if (const auto* recorder = Recorder::Active(); recorder != state.leaseRecorder) {
            state.leaseRecorder = recorder;
            state.newestLeaseSerial = 0;
            state.finishedLeaseSerial = 0;
            state.newestWritingLeaseSerial = 0;
        }
        state.newestLeaseSerial = std::max(state.newestLeaseSerial, batchSerial);
        if (writes) {
            state.newestWritingLeaseSerial = std::max(state.newestWritingLeaseSerial, batchSerial);
            state.notedWritingLeases.fetch_add(1);
        }
    }
    std::lock_guard lock(state.mutex);
    ++(synced ? state.stats.synced : state.stats.deferred);
    if (writes) ++state.stats.writing;
    if (!profile) return;
    // APS5_PROFILE_DRAW: the leases (dispatches and draws) deferred and synced, the guest's
    // pin-contention waits and the BDA table cache, every 10 s (cumulative counts, like the
    // [recorder] line's), printed by whichever path counts a lease.
    const auto now = std::chrono::steady_clock::now();
    if (now - state.lastReport < std::chrono::seconds(10)) return;
    state.lastReport = now;
    const auto& stats = state.stats;
    const auto table = BdaResources::TableCacheCounters();
    const auto& snapshots = Snapshots();
    AgcDriver::ProfilePrint_nid_no_patch("[address-sync] leases: %llu released at completion, %llu synced at once; %llu by builds that store through addresses; %llu pin-contention waits by guest threads (%llu finished the lease batch, %llu drained the recorder, %llu cache-only drops) %.1f s; BDA table cache %llu hits / %llu misses (%zu tables held); snapshot compares: %llu skipped (live-backed region), %llu made; retire registry snapshots: %llu taken, %llu skipped (no live shadow unit)\n", static_cast<unsigned long long>(stats.deferred), static_cast<unsigned long long>(stats.synced), static_cast<unsigned long long>(stats.writing), static_cast<unsigned long long>(stats.contentionWaits), static_cast<unsigned long long>(stats.contentionSyncs), static_cast<unsigned long long>(stats.contentionDrains), static_cast<unsigned long long>(stats.cacheDrops), stats.contentionMs / 1000, static_cast<unsigned long long>(table.hits), static_cast<unsigned long long>(table.misses), table.held, static_cast<unsigned long long>(snapshots.skipped.load(std::memory_order_relaxed)), static_cast<unsigned long long>(snapshots.checked.load(std::memory_order_relaxed)), static_cast<unsigned long long>(stats.retireSnapshots), static_cast<unsigned long long>(stats.retireSnapshotsSkipped));
    if (stats.contentionLocks != 0) AgcDriver::ProfilePrint_nid_no_patch("[address-sync] unmap runs: %llu of %llu pin-contention waits took the GPU lock, %.1f s for the lock alone; %llu of them released a whole run at once (%llu unmaps, longest run %llu), %llu waited again inside a run\n", static_cast<unsigned long long>(stats.contentionLocks), static_cast<unsigned long long>(stats.contentionWaits), stats.contentionLockMs / 1000, static_cast<unsigned long long>(stats.unmapRunWaits), static_cast<unsigned long long>(stats.unmapsInRuns), static_cast<unsigned long long>(stats.longestUnmapRun), static_cast<unsigned long long>(stats.unmapRunRepeats));
}

void FinishLeaseWork() {
    GuestMemory::AssertGpuLockHeld("FinishLeaseWork");
    finishLeaseBatches(Leases().newestLeaseSerial, __builtin_return_address(0));
}

void FinishLeaseWrites() {
    GuestMemory::AssertGpuLockHeld("FinishLeaseWrites");
    auto& state = Leases();
    const auto noted = state.notedWritingLeases.load();
    finishLeaseBatches(state.newestWritingLeaseSerial, __builtin_return_address(0));
    state.finishedWritingLeases.store(noted);
}

bool FinishLeaseWorkUnlockedIfOutermost() {
    GuestMemory::AssertGpuLockHeld("FinishLeaseWorkUnlockedIfOutermost");
    return finishLeaseBatchesUnlocked(Leases().newestLeaseSerial, __builtin_return_address(0));
}

bool FinishLeaseWritesUnlockedIfOutermost() {
    GuestMemory::AssertGpuLockHeld("FinishLeaseWritesUnlockedIfOutermost");
    auto& state = Leases();
    const auto noted = state.notedWritingLeases.load();
    const bool alive = finishLeaseBatchesUnlocked(state.newestWritingLeaseSerial, __builtin_return_address(0));
    // A writing lease noted while the mutex was free is newer than `noted`: only ever raised.
    auto finished = state.finishedWritingLeases.load();
    while (finished < noted && !state.finishedWritingLeases.compare_exchange_weak(finished, noted)) {
    }
    return alive;
}

bool LeaseWorkPending() {
    GuestMemory::AssertGpuLockHeld("LeaseWorkPending");
    const auto& state = Leases();
    const auto* recorder = Recorder::Active();
    return recorder != nullptr && recorder == state.leaseRecorder && state.newestLeaseSerial > recorder->CompletedThrough();
}

bool LeaseWritesPending() {
    GuestMemory::AssertGpuLockHeld("LeaseWritesPending");
    const auto& state = Leases();
    const auto* recorder = Recorder::Active();
    return recorder != nullptr && recorder == state.leaseRecorder && state.newestWritingLeaseSerial > recorder->CompletedThrough();
}

bool LeaseWritesMayBePending() {
    const auto& state = Leases();
    return state.notedWritingLeases.load() > state.finishedWritingLeases.load();
}

LeaseStats LeaseCounters() {
    auto& state = Leases();
    std::lock_guard lock(state.mutex);
    return state.stats;
}

AddressSpaceStats AddressSpaceCounters() {
    const auto& cache = Spaces();
    const auto load = [](const std::atomic<std::uint64_t>& counter) { return counter.load(std::memory_order_relaxed); };
    return {addressSpaceCacheEnabled(), load(cache.hits), load(cache.rebuiltFirst), load(cache.rebuiltGeneration), load(cache.rebuiltEpoch), load(cache.rebuiltDevice), load(cache.rebuiltWaiterDrop), load(cache.unpublished), load(cache.dissolvedOverlap), load(cache.dissolvedImports), load(cache.waiterDrops), load(cache.patchedEpoch), load(cache.rebuiltGrowth), load(cache.heapRetries), load(cache.heapRetryImports), load(cache.heapRetryOwed), load(cache.heapRetryRetakes), load(cache.dissolvedPartialView), load(cache.dissolvedWriteOverRead), load(cache.dissolvedPartialSnapshot), load(cache.releasesWithoutRoom), load(cache.rebuiltGrowthRelease)};
}

std::string AddressCopyOverflow(std::vector<AddressCopy> copies, std::uint64_t limit) {
    std::uint64_t total = 0;
    for (const auto& copy : copies) total += copy.committed;
    if (total <= limit) return {};
    std::sort(copies.begin(), copies.end(), [](const AddressCopy& left, const AddressCopy& right) { return left.committed > right.committed; });
    char text[256];
    std::snprintf(text, sizeof(text), "an address-based build copies %llu MiB of %zu registered ranges, past %llu MiB (APS5_ADDRESS_COPY_MAX_MIB); the largest:", static_cast<unsigned long long>(total >> 20u), copies.size(), static_cast<unsigned long long>(limit >> 20u));
    std::string message = text;
    for (std::size_t index = 0; index < copies.size() && index < 8; ++index) {
        const auto& copy = copies[index];
        const char* reason = copy.heap ? heapCopyReason(copy.overBudget, GuestMemory::Watched(copy.begin, copy.end - copy.begin)) : copy.reason;
        std::snprintf(text, sizeof(text), " 0x%llx+0x%llx (%.1f MiB committed, %s)", static_cast<unsigned long long>(copy.begin), static_cast<unsigned long long>(copy.end - copy.begin), copy.committed / 1048576.0, reason);
        message += text;
    }
    return message;
}

AddressCopyBudgetCounts AddressCopyBudgetCounters() {
    return {lastResortImports.load(std::memory_order_relaxed), addressCopyOverflows.load(std::memory_order_relaxed)};
}

MirrorStats MirrorCounters() {
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    MirrorStats stats{0, state.heapBytes, state.rebuilds, state.blocksCopied, state.heapRefills, state.sweeps, state.heapChecks, state.sparseBinds, state.evictions};
    stats.heapRunsBatched = state.heapRunsBatched;
    stats.heapRunsPerRun = state.heapRunsPerRun;
    stats.heapRunsFlagged = state.heapRunsFlagged;
    stats.heapRunsVerified = state.heapRunsVerified;
    stats.heapRunVerifyRaces = state.heapRunVerifyRaces;
    stats.heapRunsSkipped = state.heapRunsSkipped;
    stats.heapRunWatchFull = state.heapRunWatchFull;
    stats.heapRunWatchVerified = state.heapRunWatchVerified;
    stats.heapRunWatchRaces = state.heapRunWatchRaces;
    stats.heapRunImageFlags = HeapRunFlagSources()[2].load(std::memory_order_relaxed);
    stats.heapRunImagesHeld = HeapRunImageFlagsServed().load(std::memory_order_relaxed);
    stats.epochReused = state.epochReused;
    stats.epochReusedNewer = state.epochReusedNewer;
    stats.epochNewEpoch = state.epochNewEpoch;
    for (const auto& [base, mirror] : state.entries) {
        stats.heapMirrors += mirror->heap ? 1 : 0;
        stats.rangeMirrors += mirror->heap ? 0 : 1;
    }
    return stats;
}

std::uint64_t SnapshotMismatches() {
    return Snapshots().mismatched.load(std::memory_order_relaxed);
}

std::shared_ptr<void> HoldHeapMirror(std::uint64_t address) {
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    auto it = state.entries.find(address);
    if (it != state.entries.end()) return it->second;
    return nullptr;
}

HeapMirrorHold HeapMirrorsWithin(std::uint64_t begin, std::uint64_t end) {
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    HeapMirrorHold hold;
    for (auto it = state.entries.lower_bound(begin); it != state.entries.end() && it->first < end; ++it) {
        if (!it->second->heap || it->second->range.expired()) continue;
        ++hold.mirrors;
        if (it->second->resident != nullptr) ++hold.resident;
        if (it->second->listed) hold.bytes += it->second->accounted;
    }
    return hold;
}

std::vector<std::uint64_t> AddressTableKey(std::span<const std::pair<std::uint64_t, std::uint64_t>> writes, std::span<const ShaderRecompiler::BdaAbi::Range> own) {
    std::vector<std::uint64_t> key;
    key.reserve(writes.size() * 2u + 1u + own.size() * 4u);
    for (const auto& [begin, end] : writes) key.insert(key.end(), {begin, end});
    key.push_back(std::numeric_limits<std::uint64_t>::max());
    for (const auto& range : own) key.insert(key.end(), {range.begin, range.end, range.deviceAddress, (static_cast<std::uint64_t>(range.written) << 32u) | range.permissions});
    return key;
}

void ClearSnapshotCopies(VkDevice device) {
    auto& copies = SnapshotCopyCache();
    std::lock_guard lock(copies.mutex);
    if (copies.device != device) return;
    copies.Clear();
    copies.device = VK_NULL_HANDLE;
}

void ClearImageMirrors(VkDevice device) {
    auto space = Spaces().current.load();
    if (space != nullptr && space->device == device) {
        Spaces().current.compare_exchange_strong(space, std::shared_ptr<const GuestBufferMemory::AddressSpace>{});
    }
    auto& state = Mirrors();
    std::map<std::uint64_t, std::shared_ptr<ImageMirror>> entries;
    {
        std::lock_guard lock(state.mutex);
        if (state.device != device) return;
        entries.swap(state.entries);
        for (auto& [base, entry] : entries) entry->listed = false;
        state.failed.clear();
        state.heapBytes = 0;
        state.device = VK_NULL_HANDLE;
    }
}

void ClearHostImports(VkDevice device, bool retiringDevice) {
    clearCarriedShadows(device);
    clearPassShadows(device);
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (retiringDevice && state.watchDevice == device) {
        state.watchDevice = VK_NULL_HANDLE;
        state.sparseDmaBufImportsCoherent = false;
    }
    state.parked.erase(device);
    state.importedAtMap.clear();
#ifdef _WIN32
    if (device == state.device) drainSettles(state);
#endif
    if (const auto found = state.settles.find(device); found != state.settles.end()) {
#ifdef _WIN32
        releaseSettleBatches(device, found->second);
        std::erase_if(state.pendingSettles, [device](const auto& settle) { return settle.second.phase == SettlePhase::Submitted && settle.second.device == device; });
#endif
        const auto& settle = found->second;
        if (settle.settleFence != VK_NULL_HANDLE) settle.destroyFence(device, settle.settleFence, nullptr);
        if (settle.settleTarget != VK_NULL_HANDLE) settle.settleDestroyBuffer(device, settle.settleTarget, nullptr);
        if (settle.settleMemory != VK_NULL_HANDLE) MemoryAccounting::Free(settle.settleFreeMemory, device, settle.settleMemory);
        state.settles.erase(found);
    }
    if (state.device != device) return;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    GuestAllocations::Lease lease;
    if (std::any_of(state.imports.begin(), state.imports.end(), [](const auto& import) { return import.second.unwatched; })) {
        lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        for (const auto& [address, entry] : state.imports) noteRetiredUnwatched(unwatched, entry, lease);
    }
    for (const auto& [address, entry] : state.imports) {
        state.destroyBuffer(state.device, entry.buffer, nullptr);
        countImportFreed(entry);
        MemoryAccounting::Free(state.freeMemory, state.device, entry.memory);
#ifdef _WIN32
        GuestArena::GuestArenaUnmapAlias_nid_postfix(entry.alias);
#endif
    }
    state.imports.clear();
    rewatchRetired(state, std::move(unwatched));
    state.pendingImports.clear();
    state.growth.clear();
    state.growthFloor = std::numeric_limits<std::uint64_t>::max();
    state.growthDue = false;
    state.liveBytes = 0;
    state.labelBytes = 0;
    state.failed.clear();
    state.failedJoins.clear();
    state.failedBlocks.clear();
    state.refusals.clear();
    state.evictingRefusals.clear();
    state.gateRefusals.clear();
    forgetTrapRefusals(state);
    forgetWaitingJoins(state);
    state.ceiling = 0;
    state.allocationFailures = 0;
    state.allocationFailed = false;
    state.roomFailed = false;
    state.roomCeiling = 0;
    state.reportNoted = 0;
    state.device = VK_NULL_HANDLE;
    state.refreshedGeneration = 0;
    bumpEpoch(state);
}

namespace {

void runImportProbe(const Context& context, std::uint64_t base, std::uint64_t bytes, const std::function<const char*(HostImport&, VkResult&)>& importStep, const std::function<bool(std::uint32_t&)>& collect, ImportProbe& probe, const std::function<const char*(HostImport&, VkResult&)>& settleStep = {}) {
    HostImport import{base, bytes, VK_NULL_HANDLE, VK_NULL_HANDLE, 0};
    VkBuffer destination = VK_NULL_HANDLE;
    VkDeviceMemory destinationMemory = VK_NULL_HANDLE;
    VkCommandBuffer commands[3]{};
    VkFence fence = VK_NULL_HANDLE;
    bool submitted = false;
    const auto run = [&]() -> const char* {
        std::uint32_t quiet = 0;
        if (!collect(quiet)) return "the first collect";
        if (!collect(quiet)) return "the second collect";
        if (quiet != 0) return "an unwritten scratch range";
        if (const char* step = importStep(import, probe.result)) return step;
        if (!collect(probe.writtenAtImport)) return "the collect after the import";
        if (settleStep) {
            if (const char* step = settleStep(import, probe.result)) return step;
            if (!collect(probe.writtenDuringSettle)) return "the collect after the settle";
            if (!collect(probe.writtenAfterSettle)) return "the collect after a settled import";
        }
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if ((probe.result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &destination)) != VK_SUCCESS) return "vkCreateBuffer";
        VkMemoryRequirements requirements{};
        context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, destination, &requirements);
        if (requirements.memoryTypeBits == 0) return "the destination memory type";
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = static_cast<std::uint32_t>(std::countr_zero(requirements.memoryTypeBits));
        if ((probe.result = MemoryAccounting::Allocate(context, allocation, "host import probe", &destinationMemory)) != VK_SUCCESS) return "vkAllocateMemory";
        if ((probe.result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, destination, destinationMemory, 0)) != VK_SUCCESS) return "vkBindBufferMemory";
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = context.pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 3;
        if ((probe.result = context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocate, commands)) != VK_SUCCESS) return "vkAllocateCommandBuffers";
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        if ((probe.result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(commands[0], &begin)) != VK_SUCCESS) return "vkBeginCommandBuffer";
        const VkBufferCopy region{0, 0, bytes};
        context.Function<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer")(commands[0], import.buffer, destination, 1, &region);
        if ((probe.result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(commands[0])) != VK_SUCCESS) return "vkEndCommandBuffer";
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if ((probe.result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(commands[1], &begin)) != VK_SUCCESS) return "vkBeginCommandBuffer";
        context.Function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(commands[1], import.buffer, 0, bytes, 0x02020202u);
        if ((probe.result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(commands[1])) != VK_SUCCESS) return "vkEndCommandBuffer";
        if ((probe.result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(commands[2], &begin)) != VK_SUCCESS) return "vkBeginCommandBuffer";
        context.Function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(commands[2], import.buffer, 0, bytes, 0x05050505u);
        if ((probe.result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(commands[2])) != VK_SUCCESS) return "vkEndCommandBuffer";
        const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if ((probe.result = context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &fenceInfo, nullptr, &fence)) != VK_SUCCESS) return "vkCreateFence";
        const auto execute = [&](VkCommandBuffer buffer) -> const char* {
            if ((probe.result = context.Function<PFN_vkResetFences>("vkResetFences")(context.device, 1, &fence)) != VK_SUCCESS) return "vkResetFences";
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &buffer;
            if ((probe.result = context.Function<PFN_vkQueueSubmit>("vkQueueSubmit")(context.queue, 1, &submit, fence)) != VK_SUCCESS) return "vkQueueSubmit";
            submitted = true;
            if ((probe.result = context.Function<PFN_vkWaitForFences>("vkWaitForFences")(context.device, 1, &fence, VK_TRUE, 10'000'000'000ull)) != VK_SUCCESS) return "vkWaitForFences";
            submitted = false;
            return nullptr;
        };
        if (const char* step = execute(commands[0])) return step;
        if (!collect(probe.writtenAfterSubmit)) return "the collect after the submission";
        if (const char* step = execute(commands[0])) return step;
        if (!collect(probe.writtenAfterSecondSubmit)) return "the collect after the second submission";
        if (const char* step = execute(commands[1])) return step;
        if (!collect(probe.writtenAfterFill)) return "the collect after the fill";
        *reinterpret_cast<volatile std::uint8_t*>(base) = 2;
        if (!collect(probe.writtenByCpu)) return "the collect after a CPU store";
        for (std::uint64_t offset = 0; offset < bytes; offset += 4096) reinterpret_cast<volatile std::uint8_t*>(base)[offset] = 4;
        if (const char* step = execute(commands[2])) return step;
        for (std::uint64_t offset = 0; offset < bytes; offset += 4096) {
            if (reinterpret_cast<volatile std::uint8_t*>(base)[offset] != 5) ++probe.staleAfterFill;
        }
        return nullptr;
    };
    probe.failure = run();
    if (submitted) context.Function<PFN_vkQueueWaitIdle>("vkQueueWaitIdle")(context.queue);
    if (fence != VK_NULL_HANDLE) context.Function<PFN_vkDestroyFence>("vkDestroyFence")(context.device, fence, nullptr);
    if (commands[0] != VK_NULL_HANDLE) context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, context.pool, 3, commands);
    if (destination != VK_NULL_HANDLE) context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, destination, nullptr);
    if (destinationMemory != VK_NULL_HANDLE) MemoryAccounting::Free(context, destinationMemory);
    if (import.buffer != VK_NULL_HANDLE) destroyImport(context, import);
}

#ifndef _WIN32
bool collectWriteWatch(std::uint64_t base, std::uint64_t bytes, std::uint32_t& pages) {
    pages = 0;
    return GuestWriteWatch::GuestWriteWatchCollect_nid_postfix(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes), [](void* count, std::uintptr_t begin, std::uintptr_t end) { *static_cast<std::uint32_t*>(count) += static_cast<std::uint32_t>((end - begin) / 4096); }, &pages);
}
#endif

}

ImportProbe ProbeImportWriteProtection(const Context& context) {
    ImportProbe probe;
#ifdef _WIN32
    if (context.hostImportAlignment == 0) {
        probe.failure = "host import support";
        return probe;
    }
    constexpr std::uint64_t page = 4096;
    const std::uint64_t alignment = std::max<std::uint64_t>(context.hostImportAlignment, page);
    const std::uint64_t bytes = (4096 * page + alignment - 1) / alignment * alignment;
    probe.pages = static_cast<std::uint32_t>(bytes / page);
    void* raw = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes + alignment), MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
    if (raw == nullptr) {
        probe.failure = "VirtualAlloc";
        return probe;
    }
    const auto base = (reinterpret_cast<std::uint64_t>(raw) + alignment - 1) / alignment * alignment;
    auto* scratch = reinterpret_cast<volatile std::uint8_t*>(base);
    for (std::uint64_t offset = 0; offset < bytes; offset += page) scratch[offset] = 1;
    std::vector<void*> written(static_cast<std::size_t>(bytes / page));
    const auto collect = [&](std::uint32_t& pages) {
        ULONG_PTR count = written.size();
        DWORD granularity = 0;
        if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, reinterpret_cast<void*>(base), static_cast<SIZE_T>(bytes), written.data(), &count, &granularity) != 0) return false;
        pages = static_cast<std::uint32_t>(count);
        return true;
    };
    std::uint32_t touched = 0;
    if (!collect(touched)) probe.failure = "GetWriteWatch";
    else if (context.settleQueue == VK_NULL_HANDLE || context.settleQueueMutex == nullptr) probe.failure = "the settle queue";
    else runImportProbe(context, base, bytes, [&](HostImport& import, VkResult& result) { return createImport(context, import, result, false); }, collect, probe, [&](HostImport& import, VkResult& result) { return settleImport(context, Imports(), import, result); });
    VirtualFree(raw, 0, MEM_RELEASE);
    return probe;
#else
    if (context.hostImportAlignment == 0) {
        probe.failure = "host import support";
        return probe;
    }
    // Without a write watch the write-protection fields stay empty (the collect reports none),
    // but the coherence measurement still runs: a plain CPU read after a GPU fill.
    constexpr std::uint64_t page = 4096;
    const std::uint64_t alignment = std::max<std::uint64_t>(context.hostImportAlignment, page);
    const std::uint64_t bytes = (4 * page + alignment - 1) / alignment * alignment;
    probe.pages = static_cast<std::uint32_t>(bytes / page);
    void* raw = mmap(nullptr, bytes + alignment, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        probe.failure = "mmap";
        return probe;
    }
    const auto base = (reinterpret_cast<std::uint64_t>(raw) + alignment - 1) / alignment * alignment;
    auto* scratch = reinterpret_cast<volatile std::uint8_t*>(base);
    for (std::uint64_t offset = 0; offset < bytes; offset += page) scratch[offset] = 1;
    if (GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix()) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(reinterpret_cast<const void*>(base), bytes);
    runImportProbe(context, base, bytes, [&](HostImport& import, VkResult& result) { return createImport(context, import, result, false); }, [&](std::uint32_t& pages) { return collectWriteWatch(base, bytes, pages); }, probe);
    if (GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix()) GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(reinterpret_cast<const void*>(base), bytes);
    munmap(raw, bytes + alignment);
    return probe;
#endif
}

ImportProbe ProbeDmaBufImportWriteProtection(const Context& context, bool sparse) {
    ImportProbe probe;
#ifdef _WIN32
    static_cast<void>(context);
    static_cast<void>(sparse);
    probe.failure = "the Linux write watch";
    return probe;
#elif defined(__APPLE__)
    static_cast<void>(context);
    static_cast<void>(sparse);
    probe.failure = "dma-buf import support";
    return probe;
#else
    if (!context.dmaBufImport || (sparse && !context.sparseBinding)) {
        probe.failure = sparse ? "sparse dma-buf import support" : "dma-buf import support";
        return probe;
    }
    constexpr std::uint64_t page = 4096;
    const std::uint64_t alignment = std::max<std::uint64_t>(context.hostImportAlignment, sparse ? SparseBlockBytes : page);
    const std::uint64_t bytes = (4 * page + alignment - 1) / alignment * alignment;
    probe.pages = static_cast<std::uint32_t>(bytes / page);
    const int file = memfd_create("aps5-dma-buf-import-probe", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (file < 0) {
        probe.failure = "memfd_create";
        return probe;
    }
    void* mapped = MAP_FAILED;
    if (ftruncate(file, static_cast<off_t>(bytes)) == 0 && fcntl(file, F_ADD_SEALS, F_SEAL_SHRINK) == 0) mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    if (mapped == MAP_FAILED) {
        close(file);
        probe.failure = "the shared scratch mapping";
        return probe;
    }
    const auto base = reinterpret_cast<std::uint64_t>(mapped);
    auto* scratch = reinterpret_cast<volatile std::uint8_t*>(base);
    for (std::uint64_t offset = 0; offset < bytes; offset += page) scratch[offset] = 1;
    if (GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix()) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(reinterpret_cast<const void*>(base), bytes);
    runImportProbe(context, base, bytes, [&](HostImport& import, VkResult& result) -> const char* {
        const int copy = dup(file);
        if (copy < 0) {
            result = VK_ERROR_INITIALIZATION_FAILED;
            return "dup";
        }
        const GuestArena::SharedBackingRun whole{0, import.bytes};
        const char* step = createDmaBufImport(context, import, copy, std::span<const GuestArena::SharedBackingRun>(&whole, 1), result);
        if (step != nullptr || !sparse) return step;
        const VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
        bufferInfo.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
        bufferInfo.size = bytes;
        bufferInfo.usage = SparseImportUsage;
        ImportFamilies families;
        shareDmaBufImport(context, bufferInfo, families, true);
        VkBuffer buffer = VK_NULL_HANDLE;
        if ((result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &bufferInfo, nullptr, &buffer)) != VK_SUCCESS) return "vkCreateBuffer";
        VkMemoryRequirements requirements{};
        context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, buffer, &requirements);
        if (requirements.size > bytes || ((requirements.memoryTypeBits >> import.memoryType) & 1u) == 0) {
            context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, buffer, nullptr);
            result = VK_ERROR_FORMAT_NOT_SUPPORTED;
            return "sparse probe memory requirements";
        }
        context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, import.buffer, nullptr);
        import.buffer = buffer;
        const VkSparseMemoryBind memory{0, requirements.size, import.memory, 0, 0};
        const VkSparseBufferMemoryBindInfo buffers{buffer, 1, &memory};
        VkBindSparseInfo bind{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
        bind.bufferBindCount = 1;
        bind.pBufferBinds = &buffers;
        const VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence = VK_NULL_HANDLE;
        if ((result = context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &info, nullptr, &fence)) != VK_SUCCESS) return "vkCreateFence";
        const bool ownQueue = context.sparseQueue != VK_NULL_HANDLE && context.sparseQueueMutex != nullptr;
        {
            std::unique_lock<std::mutex> queueLock;
            if (ownQueue) queueLock = std::unique_lock(*context.sparseQueueMutex);
            result = context.Function<PFN_vkQueueBindSparse>("vkQueueBindSparse")(ownQueue ? context.sparseQueue : context.queue, 1, &bind, fence);
            if (result == VK_SUCCESS) {
                result = context.Function<PFN_vkWaitForFences>("vkWaitForFences")(context.device, 1, &fence, VK_TRUE, 10'000'000'000ull);
                if (result != VK_SUCCESS) context.Function<PFN_vkQueueWaitIdle>("vkQueueWaitIdle")(ownQueue ? context.sparseQueue : context.queue);
            }
        }
        context.Function<PFN_vkDestroyFence>("vkDestroyFence")(context.device, fence, nullptr);
        return result == VK_SUCCESS ? nullptr : "sparse probe binding";
    }, [&](std::uint32_t& pages) { return GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix() ? collectWriteWatch(base, bytes, pages) : (pages = 0, true); }, probe);
    if (GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix()) GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(reinterpret_cast<const void*>(base), bytes);
    munmap(mapped, bytes);
    close(file);
    return probe;
#endif
}

ImportWatch PrepareImportWatch(const Context& context) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    decideImportWatch(context, state);
    return state.unwatchImports ? ImportWatch::Unwatch : ImportWatch::Watch;
}

bool DmaBufImportSelected(const Context& context) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    decideImportWatch(context, state);
    return state.dmaBufSelected;
}

bool SparseDmaBufImportSelected(const Context& context) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    decideImportWatch(context, state);
    return state.dmaBufSelected && context.sparseBinding && state.sparseDmaBufImportsCoherent;
}

void SetImportWatch(const Context& context, ImportWatch watch) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.watchDevice != context.device) state.sparseDmaBufImportsCoherent = false;
    state.watchDevice = context.device;
    state.unwatchImports = watch == ImportWatch::Unwatch;
    state.unwatchDmaBufImports = state.unwatchImports;
    state.dmaBufSelected = false;
    state.gateRefusals.clear();
}

void SetHostImportWindow(std::uint64_t bytes) {
    importWindow.store(bytes, std::memory_order_relaxed);
}

void SetHostImportRangeWindow(std::uint64_t bytes) {
    rangeImportWindow.store(bytes, std::memory_order_relaxed);
}

void SetHostImportMaxBytes(std::uint64_t bytes) {
    importMaxBytes.store(bytes, std::memory_order_relaxed);
}

void NoteHostImportFrame() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    state.previousFrameFloor = state.frameFloor;
    state.frameFloor = state.useCounter + 1;
    ++state.framesEnded;
    forgetTrapRefusals(state, [&](const auto& refusal) { return state.framesEnded - refusal.second.frame >= TrapRefusalFrames; });
#ifdef _WIN32
    std::erase_if(state.waitingJoins, [&](const auto& waiting) { return state.framesEnded - waiting.second.frame >= WaitingJoinFrames; });
#endif
    markUses(state, std::chrono::steady_clock::now());
}

void SetHostImportIdle(std::chrono::steady_clock::duration idle) {
    idleOverride.store(idle.count(), std::memory_order_relaxed);
}

std::uint64_t HostImportEpoch() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return state.epoch;
}

std::uint64_t HostImportFramesEnded() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return state.framesEnded;
}

void SetHostImportHotTier(std::uint64_t bytes) {
    hotTierOverride.store(bytes, std::memory_order_relaxed);
}

void ForceHostImportRoomFailure() {
    forceRoomFailureNext.store(true, std::memory_order_relaxed);
}

void SetHostImportBudget(std::uint64_t bytes) {
    budgetOverride.store(bytes, std::memory_order_relaxed);
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    state.ceiling = 0;
    state.allocationFailures = 0;
    state.allocationFailed = false;
    state.roomFailed = false;
    state.roomCeiling = 0;
    state.reportNoted = 0;
    state.growthDue = state.growthFloor != std::numeric_limits<std::uint64_t>::max();
    if (bytes != 0) state.fullBudget = bytes;
}

std::uint64_t HostImportBudgetFor(const VkPhysicalDeviceMemoryProperties& memory, const VkPhysicalDeviceMemoryBudgetPropertiesEXT* reported, std::uint64_t configured, std::uint64_t liveBytes, std::uint32_t reserveDivisor) {
    const auto heap = hostHeapIndex(memory);
    if (reported == nullptr || !heap || reported->heapBudget[*heap] == 0) return configured;
    const auto granted = reported->heapBudget[*heap];
    const auto others = reported->heapUsage[*heap] - std::min<std::uint64_t>(reported->heapUsage[*heap], liveBytes);
    const auto held = others + granted / std::max<std::uint32_t>(reserveDivisor, 1u);
    constexpr std::uint64_t step = 64ull << 20u;
    return std::min(configured, granted > held ? (granted - held) / step * step : 0u);
}

bool HostImportsInHeapUsage(VkDriverId driver) {
    return driver == VK_DRIVER_ID_MOLTENVK;
}

VkPhysicalDeviceMemoryBudgetPropertiesEXT UsageWithoutHostImports(const VkPhysicalDeviceMemoryProperties& memory, VkPhysicalDeviceMemoryBudgetPropertiesEXT reported, std::uint64_t liveBytes, bool importsInUsage) {
    if (!importsInUsage) return reported;
    if (const auto heap = hostHeapIndex(memory)) reported.heapUsage[*heap] -= std::min<VkDeviceSize>(reported.heapUsage[*heap], liveBytes);
    return reported;
}

std::uint64_t HostImportBudgetWith(std::uint64_t configured, bool set, std::uint64_t reported, bool allocationFailed, std::uint64_t ceiling) {
    const auto budget = set || !allocationFailed ? configured : std::max<std::uint64_t>(std::min(configured, reported), 1);
    return ceiling != 0 ? std::min(budget, ceiling) : budget;
}

std::uint64_t HostImportFreeMemoryLine(std::uint64_t pinned, std::uint64_t free, std::uint64_t physical, std::uint64_t current, bool mayRise) {
    constexpr std::uint64_t MiB = std::uint64_t{1} << 20u;
    constexpr std::uint64_t step = 256 * MiB;
    if (free == 0 || physical == 0) return current;
    const auto floor = std::clamp<std::uint64_t>(physical / 32u, 512 * MiB, 2048 * MiB);
    const auto room = free > floor ? free - floor : 0;
    const auto target = std::max({(pinned + room) / step * step, pinned, 1024 * MiB});
    if (target < current) return current - target >= step ? target : current;
    return mayRise && target - current >= step ? target : current;
}

void SetAddressCopyLimit(std::uint64_t bytes) {
    addressCopyLimitOverride.store(bytes, std::memory_order_relaxed);
}

AddressCopyCounters& AddressCopyCounters::ThisThread() {
    auto& lease = HostThreadLocal<AddressCopyLease, AddressCopyLease>();
    if (lease.counters == nullptr) {
        auto& registry = addressCopyRegistry();
        std::lock_guard lock(registry.mutex);
        if (registry.unused.empty()) {
            lease.counters = &registry.counters.emplace_back();
        } else {
            lease.counters = registry.unused.back();
            registry.unused.pop_back();
        }
    }
    return *lease.counters;
}

void AddressCopyCounters::Count(std::uint64_t copied) {
    bytes.store(bytes.load(std::memory_order_relaxed) + copied, std::memory_order_relaxed);
    const auto epoch = addressCopyEpoch.load(std::memory_order_relaxed) & AddressCopyEpochMask;
    const auto kept = largest.load(std::memory_order_relaxed);
    const auto clamped = std::min(copied, AddressCopyLargestMask);
    if ((kept >> AddressCopyEpochShift) != epoch || (kept & AddressCopyLargestMask) < clamped) largest.store(epoch << AddressCopyEpochShift | clamped, std::memory_order_relaxed);
}

AddressCopyCounters::Totals AddressCopyCounters::Fold() {
    auto& registry = addressCopyRegistry();
    std::lock_guard lock(registry.mutex);
    const auto epoch = addressCopyEpoch.load(std::memory_order_relaxed);
    Totals totals;
    for (const auto& counters : registry.counters) {
        totals.bytes += counters.bytes.load(std::memory_order_relaxed);
        const auto kept = counters.largest.load(std::memory_order_relaxed);
        if ((kept >> AddressCopyEpochShift) == (epoch & AddressCopyEpochMask)) totals.largest = std::max(totals.largest, kept & AddressCopyLargestMask);
    }
    addressCopyEpoch.store(epoch + 1, std::memory_order_relaxed);
    return totals;
}

std::uint64_t AddressCopyCounters::Limit() {
    return addressCopyLimit();
}

void SetHostImportDeferredSettles(bool enabled) {
#ifdef _WIN32
    deferredSettles.store(enabled, std::memory_order_relaxed);
#else
    static_cast<void>(enabled);
#endif
}

std::uint64_t HostImportBudget(const VkPhysicalDeviceMemoryProperties& memory, const std::uint64_t physicalBytes) {
    std::uint64_t hostHeap = 0;
    for (std::uint32_t index = 0; index < std::min<std::uint32_t>(memory.memoryHeapCount, VK_MAX_MEMORY_HEAPS); ++index) {
        if ((memory.memoryHeaps[index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) hostHeap = std::max<std::uint64_t>(hostHeap, memory.memoryHeaps[index].size);
    }
    const auto fromMemory = std::max<std::uint64_t>(6144ull << 20u, physicalBytes / 2);
    const auto reserve = std::max<std::uint64_t>(2048ull << 20u, std::min<std::uint64_t>(hostHeap / 2, 4096ull << 20u));
    return hostHeap > reserve ? std::min(fromMemory, hostHeap - reserve) : fromMemory;
}

std::uint64_t HostImportLiveBytes() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return state.liveBytes;
}

std::uint64_t HostImportBudgetRemaining(const Context& context) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    const auto budget = effectiveBudget(context, state);
    const auto pinned = pinnedTotal(state);
    return budget > pinned ? budget - pinned : 0;
}

const char* ImportRequesterName(ImportRequester requester) {
    switch (requester) {
        case ImportRequester::Map: return "map";
        case ImportRequester::Build: return "build";
        case ImportRequester::Access: return "access";
        case ImportRequester::Join: return "join";
        case ImportRequester::Segment: return "segment";
        case ImportRequester::ColorTarget: return "color target";
        case ImportRequester::Label: return "label";
    }
    return "unknown";
}

HostImportCounts HostImportCounters() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return {state.imports.size(), state.liveBytes, state.counts, state.growth.size(), state.budgetChecks, retiredPinnedBytes.load(std::memory_order_acquire), state.credited, state.creditedBytes, state.labelBytes, state.idleReleased, state.idleReleasedBytes, state.fullBudget};
}

std::string FormatHostImportCounts(const HostImportCounts& counts) {
    HostImportRequesterCounts total;
    std::string requesters;
    for (std::size_t index = 0; index < counts.requesters.size(); ++index) {
        const auto& requested = counts.requesters[index];
        total.made += requested.made;
        total.madeBytes += requested.madeBytes;
        total.refused += requested.refused;
        total.refusedBytes += requested.refusedBytes;
        total.failed += requested.failed;
        total.remembered += requested.remembered;
        total.deferredByHostStores += requested.deferredByHostStores;
        char part[96];
        std::snprintf(part, sizeof(part), "%s%s %llu/%llu/%llu", index == 0 ? "" : ", ", ImportRequesterName(static_cast<ImportRequester>(index)), static_cast<unsigned long long>(requested.made), static_cast<unsigned long long>(requested.refused), static_cast<unsigned long long>(requested.failed));
        requesters += part;
    }
    char text[256];
    std::snprintf(text, sizeof(text), "%llu live (%.1f MiB); made %llu (%.1f MiB), refused %llu (%.1f MiB, %llu remembered), failed %llu; by requester (made/refused/failed): ", static_cast<unsigned long long>(counts.live), counts.liveBytes / 1048576.0, static_cast<unsigned long long>(total.made), total.madeBytes / 1048576.0, static_cast<unsigned long long>(total.refused), total.refusedBytes / 1048576.0, static_cast<unsigned long long>(total.remembered), static_cast<unsigned long long>(total.failed));
    if (counts.retiredPinnedBytes != 0) {
        char pinned[64];
        std::snprintf(pinned, sizeof(pinned), "; %.1f MiB retired and still pinned", counts.retiredPinnedBytes / 1048576.0);
        requesters += pinned;
    }
    if (counts.credited != 0) {
        char credited[96];
        std::snprintf(credited, sizeof(credited), "; %llu (%.1f MiB) admitted on retire credit", static_cast<unsigned long long>(counts.credited), counts.creditedBytes / 1048576.0);
        requesters += credited;
    }
    if (total.deferredByHostStores != 0) {
        char deferred[96];
        std::snprintf(deferred, sizeof(deferred), "; %llu deferred while host stores were open", static_cast<unsigned long long>(total.deferredByHostStores));
        requesters += deferred;
    }
    if (counts.labelBytes != 0) {
        char label[64];
        std::snprintf(label, sizeof(label), "; %.1f MiB of label windows", counts.labelBytes / 1048576.0);
        requesters += label;
    }
    if (counts.idleReleased != 0) {
        char idle[96];
        std::snprintf(idle, sizeof(idle), "; %llu (%.1f MiB) released while idle", static_cast<unsigned long long>(counts.idleReleased), counts.idleReleasedBytes / 1048576.0);
        requesters += idle;
    }
    return text + requesters;
}

void ReportHostImports() {
    const auto counts = HostImportCounters();
    if (std::all_of(counts.requesters.begin(), counts.requesters.end(), [](const HostImportRequesterCounts& requested) { return requested.made == 0 && requested.refused == 0 && requested.failed == 0 && requested.deferredByHostStores == 0; })) return;
    std::fprintf(stderr, "[gpu] host imports at shutdown: %s\n", FormatHostImportCounts(counts).c_str());
}

HostImportUse MeasureHostImportUse() {
    const auto start = std::chrono::steady_clock::now();
    HostImportUse use;
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> spans;
    {
        auto& state = Imports();
        std::unique_lock lock(state.mutex, std::try_to_lock);
        if (!lock.owns_lock()) return use;
        spans.reserve(state.imports.size());
        for (const auto& [base, entry] : state.imports) {
            const auto first = entry.pinnedBytes != 0 ? entry.memoryBase : entry.base;
            const auto bytes = entry.pinnedBytes != 0 ? entry.pinnedBytes : entry.bytes;
            spans.emplace_back(first, first + bytes);
            use.knownZero += entry.knownZeroBytes;
        }
        use.imports = state.imports.size();
        use.retiredPinned = retiredPinnedBytes.load(std::memory_order_acquire);
    }
    std::sort(spans.begin(), spans.end());
    std::vector<std::uintptr_t> bounds;
    bounds.reserve(spans.size() * 2);
    for (const auto& [first, end] : spans) {
        if (!bounds.empty() && first <= bounds.back()) {
            bounds.back() = std::max(bounds.back(), end);
            continue;
        }
        bounds.push_back(first);
        bounds.push_back(end);
    }
    for (std::size_t index = 0; index < bounds.size(); index += 2) use.bytes += bounds[index + 1] - bounds[index];
    if (!DirectMemoryUse_nid_no_patch(bounds.data(), bounds.size() / 2, &use.direct, &use.mapped)) return use;
    use.measured = true;
    use.walkMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return use;
}

std::string FormatHostImportUse(const HostImportUse& use) {
    const auto mib = [](std::uint64_t bytes) { return static_cast<double>(bytes) / 1048576.0; };
    const auto pages = [](std::uint64_t bytes) { return static_cast<unsigned long long>(bytes / 4096u); };
    const auto outside = use.bytes - use.direct;
    const auto unmapped = use.direct - use.mapped;
    char text[512];
    std::snprintf(text, sizeof(text), "[import-use] %llu live imports over %.1f MiB/%llu pages, retired and still pinned %.1f MiB; in direct memory %.1f/%llu (mapped by the title %.1f/%llu, allocated but not mapped %.1f/%llu), outside direct memory %.1f/%llu; known-zero when imported %.1f/%llu; walk %.2f ms",
        static_cast<unsigned long long>(use.imports), mib(use.bytes), pages(use.bytes), mib(use.retiredPinned), mib(use.direct), pages(use.direct), mib(use.mapped), pages(use.mapped), mib(unmapped), pages(unmapped), mib(outside), pages(outside), mib(use.knownZero), pages(use.knownZero), use.walkMs);
    return text;
}

void ReportHostImportUse() {
    if (!importUseTraced()) return;
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    static std::atomic<std::int64_t> lastReport{0};
    auto last = lastReport.load(std::memory_order_relaxed);
    if (now - last < 1000 || !lastReport.compare_exchange_strong(last, now, std::memory_order_relaxed)) return;
    if (const auto use = MeasureHostImportUse(); use.measured) std::fprintf(stderr, "%s\n", FormatHostImportUse(use).c_str());
}

HostImportSettleCounts HostImportSettles() {
#ifdef _WIN32
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return {state.settlesSubmitted, state.settlesWaited, state.settlesRewatched, state.settlesParked, state.settleUnmapWaits, state.settlesKeptCompared};
#else
    return {};
#endif
}

std::uint64_t HostImportsSettled() {
    return settledImports.load(std::memory_order_relaxed);
}

const HostImport* HostImportFor(const Context& context, std::uint64_t address, std::size_t bytes, ImportRequester requester) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return nullptr;
    ensurePinWaiter();
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
#ifdef _WIN32
    settleUnwatchedImports(context, state);
#endif
    const bool sweep = idleSweepDue(state);
    // A hit is only valid while the registry has not changed since the imports were reconciled.
    if (!sweep && (!importsStale(context, state) || refreshedFromLoggedChanges(context, state))) {
        if (const auto* entry = findImport(state, address, address + bytes)) return entry;
    }
    const auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
    refreshImports(context, state, lease);
    if (sweep) retireIdleImports(context, state, lease, address, address + bytes);
    return importAccess(context, state, address, address + bytes, lease, requester);
}

void RequireGpuLockBeforeImports(const char* where) {
    if (!importsLockOrderChecked || importsHeld == 0 || GuestMemory::GpuMutex().HeldByThisThread()) return;
    std::fprintf(stderr, "[lock] ASSERT: %s takes GuestMemory::GpuMutex while this thread holds the host imports mutex without it\n", where);
    std::abort();
}

bool ImportsHeldByThisThread() {
    return importsHeld != 0;
}

bool HostImportUsesDmaBuf(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (importsStale(context, state)) return false;
    const auto* entry = peekImport(state, address, address + bytes);
    return entry != nullptr && entry->dmaBuf;
}

const HostImport* HostImportJoinedFor(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return nullptr;
    ensurePinWaiter();
#ifdef _WIN32
    releaseRetiredForWaitingJoins();
#endif
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
#ifdef _WIN32
    settleUnwatchedImports(context, state);
#endif
    const auto end = address + bytes;
    if (!importsStale(context, state) || refreshedFromLoggedChanges(context, state)) {
        if (const auto* entry = findImport(state, address, end)) return entry;
    }
    const auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
    refreshImports(context, state, lease);
    if (const auto* entry = importAccess(context, state, address, end, lease, ImportRequester::Access)) return entry;
    if (!joinedCovers(lease, address, end)) return nullptr;
    const auto* entry = importJoined(context, state, address, end, lease, true);
    return entry != nullptr && entry->base <= address && entry->base + entry->bytes >= end ? entry : nullptr;
}

const HostImport* ExistingHostImportFor(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return nullptr;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (importsStale(context, state)) return nullptr;
    return findImport(state, address, address + bytes);
}

std::vector<HostImportCopy> ExistingHostImportCopies(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return {};
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (importsStale(context, state)) return {};
    std::vector<HostImportCopy> copies;
    const auto end = address + bytes;
    for (auto cursor = address; cursor < end;) {
        const auto* entry = peekImport(state, cursor, cursor + 1);
        if (entry == nullptr) return {};
        const auto next = std::min(end, entry->base + entry->bytes);
        copies.push_back({entry->buffer, HostImportOffset(*entry, cursor), next - cursor});
        cursor = next;
    }
    auto cursor = address;
    for (const auto& copy : copies) {
        static_cast<void>(findImport(state, cursor, cursor + copy.bytes));
        cursor += copy.bytes;
    }
    return copies;
}

bool WatchedAfterSettle(const Context& context, std::uint64_t address, std::size_t bytes) {
#ifdef _WIN32
    if (context.hostImportAlignment != 0 && bytes != 0 && bytes <= std::numeric_limits<std::uint64_t>::max() - address && GuestMemory::GpuMutex().HeldByThisThread()) {
        ensurePinWaiter();
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (importsStale(context, state)) {
            const auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
            refreshImports(context, state, lease);
        }
        settleImportsNow(context, state, address, address + bytes);
    }
#endif
    return GuestMemory::Watched(address, bytes);
}

bool SettleOwnImports(const Context& context, std::uint64_t address, std::size_t bytes) {
#ifdef _WIN32
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address || !GuestMemory::GpuMutex().HeldByThisThread()) return true;
    ensurePinWaiter();
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device) return true;
    if (importsStale(context, state)) {
        const auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        refreshImports(context, state, lease);
    }
    return settleImportsNow(context, state, address, address + bytes);
#else
    static_cast<void>(context);
    static_cast<void>(address);
    static_cast<void>(bytes);
    return true;
#endif
}

#ifndef _WIN32
namespace {

bool privateAnonymousReadWrite(std::uint64_t begin, std::uint64_t end) {
#ifdef __APPLE__
    const auto region = [&](vm_region_flavor_t flavor, auto& info, mach_msg_type_number_t count) {
        mach_vm_address_t address = begin;
        mach_vm_size_t size = 0;
        mach_port_t object = MACH_PORT_NULL;
        const bool found = mach_vm_region(mach_task_self(), &address, &size, flavor, reinterpret_cast<vm_region_info_t>(&info), &count, &object) == KERN_SUCCESS;
        if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
        return found && address <= begin && end <= address + size;
    };
    vm_region_basic_info_data_64_t basic{};
    vm_region_extended_info_data_t extended{};
    if (!region(VM_REGION_BASIC_INFO_64, basic, VM_REGION_BASIC_INFO_COUNT_64) || !region(VM_REGION_EXTENDED_INFO, extended, VM_REGION_EXTENDED_INFO_COUNT)) return false;
    return basic.protection == (VM_PROT_READ | VM_PROT_WRITE) && basic.inheritance == VM_INHERIT_COPY && extended.external_pager == 0;
#else
#ifdef PROCMAP_QUERY
    static const int mapsFile = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    if (mapsFile >= 0) {
        procmap_query query{};
        query.size = sizeof(query);
        query.query_addr = begin;
        if (ioctl(mapsFile, PROCMAP_QUERY, &query) == 0) return end <= query.vma_end && query.vma_flags == (PROCMAP_QUERY_VMA_READABLE | PROCMAP_QUERY_VMA_WRITABLE) && query.inode == 0;
        if (errno == ENOENT) return false;
    }
#endif
    std::FILE* maps = std::fopen("/proc/self/maps", "r");
    if (maps == nullptr) return false;
    bool covered = false;
    char line[512];
    while (std::fgets(line, sizeof(line), maps) != nullptr) {
        unsigned long long first = 0;
        unsigned long long last = 0;
        char permissions[5] = {};
        unsigned long long offset = 0;
        unsigned major = 0;
        unsigned minor = 0;
        unsigned long long inode = 0;
        if (std::sscanf(line, "%llx-%llx %4s %llx %x:%x %llu", &first, &last, permissions, &offset, &major, &minor, &inode) != 7 || begin < first || begin >= last) continue;
        covered = end <= last && std::strcmp(permissions, "rw-p") == 0 && inode == 0;
        break;
    }
    std::fclose(maps);
    return covered;
#endif
}

}
#endif

std::shared_ptr<HostImport> UnregisteredHostImport(const Context& context, std::uint64_t address, std::size_t bytes) {
    const auto alignment = context.hostImportAlignment;
    if (alignment == 0 || bytes == 0 || address > std::numeric_limits<std::uint64_t>::max() - bytes - 2 * alignment) return nullptr;
    const auto base = address / alignment * alignment;
    const auto end = (address + bytes + alignment - 1) / alignment * alignment;
    if (const auto range = GuestAllocations::GuestAllocationsLookup_nid_postfix(static_cast<std::uintptr_t>(base), true); range != nullptr && range->address < end) return nullptr;
#ifdef _WIN32
    const void* allocation = nullptr;
    for (std::uint64_t cursor = base; cursor < end;) {
        MEMORY_BASIC_INFORMATION info{};
        if (VirtualQuery(reinterpret_cast<const void*>(cursor), &info, sizeof(info)) == 0 || info.State != MEM_COMMIT || info.Type != MEM_PRIVATE || info.Protect != PAGE_READWRITE) return nullptr;
        if (allocation == nullptr) allocation = info.AllocationBase;
        if (info.AllocationBase != allocation) return nullptr;
        cursor = reinterpret_cast<std::uint64_t>(info.BaseAddress) + info.RegionSize;
    }
#else
    if (!privateAnonymousReadWrite(base, end)) return nullptr;
#endif
    std::map<std::uint64_t, HostImport> made;
    auto& entry = made.emplace(base, HostImport{base, end - base, VK_NULL_HANDLE, VK_NULL_HANDLE, 0}).first->second;
    VkResult failure = VK_SUCCESS;
    if (createHostPointerImport(context, entry, failure) != nullptr) return nullptr;
    auto holder = std::make_shared<RetiredImport>(context.device, context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer"), context.Function<PFN_vkFreeMemory>("vkFreeMemory"), made.extract(base));
    return std::shared_ptr<HostImport>(holder, &holder->node.mapped());
}

bool ImportMappedRanges(const Context& context, const GuestAllocations::Mapped& ranges, std::uint64_t generation, bool adoptDevice) {
    if (context.hostImportAlignment == 0) return true;
    ensurePinWaiter();
    const bool withoutGpu = !GuestMemory::GpuMutex().HeldByThisThread();
    auto& state = Imports();
    std::unique_lock lock(state.mutex);
    if (!adoptDevice && (state.device != context.device || state.watchDevice != context.device)) return false;
    const bool adopting = state.device != context.device;
    GuestAllocations::Lease current;
    if (adopting) {
        current = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        refreshImports(context, state, current);
    } else if (state.refreshedGeneration > generation) {
        return true;
    }
    for (const auto& mapped : ranges) {
        const auto range = mapped.lock();
        if (range == nullptr || range->bytes <= 0x10000) continue;
        if (current.empty()) current = GuestAllocations::GuestAllocationsAcquireMapped_nid_no_patch(ranges);
        if (leasedRangeOwner(current, range->address) != range) continue;
        try {
            auto run = importRun(current, range->address, std::numeric_limits<std::uint64_t>::max(), effectiveBudget(context, state));
            std::optional<MapImportGate::ImportHold> hold;
            if (withoutGpu) {
                auto stripes = MapImportGate::StripesOf(run.base, run.base + run.bytes);
                bool owned = true;
                for (;;) {
                    lock.unlock();
                    hold.reset();
                    hold.emplace(stripes);
                    MapImportGate::RunUnlockedHookForTest();
                    lock.lock();
                    if (state.device != context.device || state.watchDevice != context.device) return false;
                    if (state.refreshedGeneration > generation) return true;
                    current = GuestAllocations::GuestAllocationsAcquireMapped_nid_no_patch(ranges);
                    owned = leasedRangeOwner(current, range->address) == range;
                    if (!owned) break;
                    run = importRun(current, range->address, std::numeric_limits<std::uint64_t>::max(), effectiveBudget(context, state));
                    if (hold->Covers(run.base, run.base + run.bytes)) break;
                    MapImportGate::CountRetry();
                    stripes |= MapImportGate::StripesOf(run.base, run.base + run.bytes);
                }
                if (!owned) continue;
            }
            const bool replacing = wouldRetireImport(state, run);
            if (withoutGpu) {
                const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> span{{{run.base, run.base + run.bytes}}};
                if (replacing || StorageTexture::UnwatchHookLocksGpu(span)) return false;
            } else if (replacing) {
                current = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
                if (leasedRangeOwner(current, range->address) != range) continue;
            }
            if (!state.importedAtMap.emplace(range->address, range->bytes).second && findImport(state, range->address, range->address + range->bytes) == nullptr) continue;
            state.mapGeneration = generation;
            importAllocation(context, state, range->address, current, ImportRequester::Map, 0, false);
        } catch (const DmaBufImportFailure&) {
            throw;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[gpu] import of GPU memory mapped at 0x%llx+0x%zx failed: %s\n", static_cast<unsigned long long>(range->address), range->bytes, error.what());
        }
    }
    return true;
}

bool RegisteredReadableCovers(std::uint64_t address, std::size_t bytes, std::vector<RegisteredPiece>* pieces) {
    if (pieces == nullptr) return GuestAllocations::GuestAllocationsRegisteredReadableEnd_nid_postfix(address, bytes, nullptr) != 0;
    pieces->clear();
    std::vector<GuestAllocations::Range> ranges;
    if (GuestAllocations::GuestAllocationsRegisteredReadableEnd_nid_postfix(address, bytes, &ranges) == 0) return false;
    pieces->reserve(ranges.size());
    for (const auto& range : ranges) pieces->push_back({range.address, range.bytes, range.HostWritable(), range.gpu});
    return true;
}

std::uint64_t RegisteredReadableEnd(std::uint64_t address) {
    return GuestAllocations::GuestAllocationsRegisteredReadableEnd_nid_postfix(address, 1, nullptr);
}

std::uint64_t RegisteredReadableRunEnd(std::uint64_t address, std::uint64_t bytes) {
    return GuestAllocations::GuestAllocationsRegisteredReadableRunEnd_nid_postfix(address, bytes);
}

std::uint64_t HostImportSetGeneration() {
    return importSetGeneration.load(std::memory_order_acquire);
}

bool HostImportCovers(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    // Imports of a replaced device are not this device's; a stale registry only means an import
    // may be dropped at the next reconcile, which the binding path handles.
    return state.device == context.device && peekImport(state, address, address + bytes) != nullptr;
}

bool ReadTrappableHostImportCovers(const Context& context, std::uint64_t address, std::size_t bytes, std::uint64_t page) {
    if (context.hostImportAlignment == 0 || bytes == 0 || page == 0 || (page & (page - 1)) != 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address - page) return false;
    const auto first = address & ~(page - 1);
    const auto last = (address + bytes + page - 1) & ~(page - 1);
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device || peekImport(state, address, address + bytes) == nullptr) return false;
    auto it = state.imports.upper_bound(first);
    if (it != state.imports.begin()) --it;
    for (; it != state.imports.end() && it->first < last; ++it) {
        const auto& entry = it->second;
        if (entry.base + entry.bytes <= first) continue;
        if (!entry.dmaBuf && !context.memoryPolicy.readTrapsOverHostPointerImports) return false;
    }
    return true;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> HostImportsRefusedOverReadTraps() {
    auto& state = Imports();
    if (state.trapRefusalCount.load(std::memory_order_acquire) == 0) return {};
    std::lock_guard lock(state.mutex);
    forgetTrapRefusalsBefore(state, GuestAllocations::GuestAllocationsGeneration_nid_postfix());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> refused;
    refused.reserve(state.trapRefusals.size());
    for (const auto& [run, refusal] : state.trapRefusals) refused.push_back(run);
    return refused;
}

bool HostImportSegmentsCover(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    std::vector<RegisteredPiece> pieces;
    if (!RegisteredReadableCovers(address, bytes, &pieces) || pieces.size() < 2) return false;
    if (std::any_of(pieces.begin(), pieces.end(), [&](const RegisteredPiece& piece) { return piece.writable != pieces.front().writable || piece.gpu != pieces.front().gpu; })) return false;
    const auto end = address + bytes;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device) return false;
    const HostImport* previous = nullptr;
    for (const auto& piece : pieces) {
        const auto from = std::max(piece.address, address);
        const auto to = std::min(piece.address + piece.bytes, end);
        const auto* import = peekImport(state, from, to);
        if (import == nullptr) return false;
        if (import != previous && previous != nullptr && from % 65536 != 0) return false;
        previous = import;
    }
    return true;
}

bool HostImportOverlaps(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device) return false;
    const auto next = state.imports.lower_bound(address);
    if (next != state.imports.end() && next->first < address + bytes) return true;
    return next != state.imports.begin() && std::prev(next)->second.base + std::prev(next)->second.bytes > address;
}

bool ComparedHostImportCovers(const Context& context, std::uint64_t address, std::size_t bytes) {
#ifdef _WIN32
    static_cast<void>(context);
    static_cast<void>(address);
    static_cast<void>(bytes);
    return false;
#else
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    const auto* import = state.device == context.device ? peekImport(state, address, address + bytes) : nullptr;
    return import != nullptr && import->unwatched;
#endif
}

GuestBufferMemory::GuestBufferMemory(const Context& context) : context(context) {}

bool GuestBufferMemory::WritesOverlap(std::uint64_t address, std::size_t bytes) const {
    return std::any_of(writes.begin(), writes.end(), [&](const auto& range) { return address < range.second && range.first < address + bytes; });
}

namespace {

constexpr double MiB(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1048576.0;
}

// Imports of this size or more that keep cold chunks are counted as giant imports with a hot sub-range.
constexpr std::uint64_t GiantImportBytes = 64ull << 20u;
constexpr std::size_t HeldRangesTyped = 8192;

// useCounter values 10 s and 60 s ago, from samples taken by each report (under the Imports lock).
std::pair<std::uint64_t, std::uint64_t> useWindows(const HostImports& state) {
    static std::deque<std::pair<std::chrono::steady_clock::time_point, std::uint64_t>> samples;
    const auto now = std::chrono::steady_clock::now();
    samples.emplace_back(now, state.useCounter);
    while (samples.size() > 1 && now - samples[1].first >= std::chrono::seconds(60)) samples.pop_front();
    std::uint64_t recent = 0;
    std::uint64_t minute = 0;
    for (const auto& [at, counter] : samples) {
        if (now - at >= std::chrono::seconds(10)) recent = counter;
        if (now - at >= std::chrono::seconds(60)) minute = counter;
    }
    return {recent, minute};
}

// What the [import-heat] direct and budget lines need, taken under the Imports lock; the sizes are sorted and the
// lines printed after it is released.
struct ImportHeatSnapshot {
    std::uint64_t direct10 = 0;
    std::uint64_t direct60 = 0;
    std::uint64_t spaceOnly = 0;
    std::uint64_t idle = 0;
    std::uint64_t neverDirect = 0;
    std::vector<std::uint64_t> coldSizes;
    std::uint64_t splitImports = 0;
    std::uint64_t splitCold = 0;
    std::uint64_t giantImports = 0;
    std::uint64_t giantCold = 0;
    std::uint64_t spaceActiveImports = 0;
    std::uint64_t spaceActiveCold = 0;
    std::uint64_t pinned = 0;
    std::uint64_t open = 0;
    ImportHeadroom room;
    double sinceFilled = 0;
    std::vector<std::uint64_t> held;
    std::uint64_t heldFit = 0;
    std::uint64_t heldDue = 0;
    std::size_t evicting = 0;
    HotReserveCounts hot;
    std::uint64_t fullBudget = 0;
    std::uint64_t reserve = 0;
    std::size_t hotNeeds = 0;
    std::size_t hotReady = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> liveRanges;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> heldRanges;
};

// Uses of `entry` in the 60 s window that were not direct: an address space it belongs to, or a stamp inside a space
// build or retake (lastUse moves past the last direct use).
bool usedThroughSpace(const HostImports& state, const HostImport& entry, std::uint64_t direct, std::uint64_t minute) {
    if (entry.lastUse > direct && entry.lastUse > minute) return true;
    if (entry.spaceSerial == 0) return false;
    const auto found = state.spaceUses.find(entry.spaceSerial);
    return found != state.spaceUses.end() && found->second > minute;
}

ImportHeatSnapshot snapshotImportHeat(HostImports& state, std::uint64_t recent, std::uint64_t minute) {
    ImportHeatSnapshot out;
    // Trap 1: an import kept alive only by an address space (or an address-based build lease) is not a direct use.
    for (const auto& [base, entry] : state.imports) {
        const auto found = state.uses.find(base);
        const ImportUse* use = found != state.uses.end() && found->second.entry == &entry && found->second.bytes == entry.bytes ? &found->second : nullptr;
        const auto direct = use != nullptr ? use->direct : 0;
        if (use == nullptr) out.neverDirect += entry.pinnedBytes;
        if (direct > recent) out.direct10 += entry.pinnedBytes;
        else if (direct > minute) out.direct60 += entry.pinnedBytes;
        else {
            if (effectiveUse(state, entry) > minute) out.spaceOnly += entry.pinnedBytes;
            else out.idle += entry.pinnedBytes;
            out.coldSizes.push_back(entry.pinnedBytes);
            continue;
        }
        // A directly used import that is mostly cold could be split into its hot sub-range. Chunks only see direct
        // uses, so an import a space or build also used may be hot where its chunks look cold: count it apart.
        if (use->whole > minute) continue;
        const auto cold = ImportHeat::ColdChunkBytes(use->chunks, entry.bytes, minute);
        if (cold == 0) continue;
        if (usedThroughSpace(state, entry, direct, minute)) {
            ++out.spaceActiveImports;
            out.spaceActiveCold += cold;
            continue;
        }
        ++out.splitImports;
        out.splitCold += cold;
        if (entry.bytes >= GiantImportBytes) {
            ++out.giantImports;
            out.giantCold += cold;
        }
    }
    for (auto it = state.uses.begin(); it != state.uses.end();) {
        const auto found = state.imports.find(it->first);
        if (found == state.imports.end() || &found->second != it->second.entry || found->second.bytes != it->second.bytes) it = state.uses.erase(it);
        else ++it;
    }

    // Trap 3: does the budget ever open up after it first refuses, and are remembered refusals retried when it does?
    auto& room = state.headroom;
    out.pinned = pinnedTotal(state);
    out.open = room.budget > out.pinned ? room.budget - out.pinned : 0;
    out.held.reserve(state.refusals.size());
    out.liveRanges.reserve(state.imports.size());
    for (const auto& [base, entry] : state.imports) out.liveRanges.emplace_back(base, entry.pinnedBytes);
    for (const auto& [key, refusal] : state.refusals) {
        if (out.heldRanges.size() < HeldRangesTyped) out.heldRanges.emplace_back(refusal.base, refusal.bytes);
        out.held.push_back(refusal.bytes);
        if (refusal.bytes <= out.open) ++out.heldFit;
        if ((out.pinned < refusal.pinnedBytes || (room.budget != 0 && room.budget > refusal.budget)) && refusal.bytes <= out.open) ++out.heldDue;
    }
    out.evicting = state.evictingRefusals.size();
    out.hot = state.hot;
    out.fullBudget = state.fullBudget;
    out.reserve = ImportHeat::HotReserve(state.fullBudget, hotTierBytes());
    out.hotNeeds = state.hotNeeds.size();
    out.hotReady = state.hotReady.size();
    if (room.filled) {
        ++room.windowsSinceFilled;
        if (out.open >= GiantImportBytes || room.widest >= GiantImportBytes) ++room.windowsOpenSinceFilled;
        room.widestSinceFilled = std::max(room.widestSinceFilled, out.open);
        out.sinceFilled = std::chrono::duration<double>(std::chrono::steady_clock::now() - room.filledAt).count();
    }
    out.room = room;
    room.samples = 0;
    room.lowestPinned = std::numeric_limits<std::uint64_t>::max();
    room.highestPinned = 0;
    room.widest = 0;
    room.remembered = 0;
    room.rememberedFit = 0;
    room.retried = 0;
    room.fresh = 0;
    room.freshFit = 0;
    return out;
}

std::string bytesByMemoryType(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
    std::map<int, std::uint64_t> byType;
    for (const auto& [base, bytes] : ranges) {
        int type = 0;
        byType[DirectMemoryTypeAt_nid_no_patch(base, &type) ? type : -1] += bytes;
    }
    std::string text;
    for (const auto& [type, bytes] : byType) {
        char item[64];
        if (type < 0) std::snprintf(item, sizeof(item), "%snot direct %.1f MiB", text.empty() ? "" : ", ", MiB(bytes));
        else std::snprintf(item, sizeof(item), "%stype %d %.1f MiB", text.empty() ? "" : ", ", type, MiB(bytes));
        text += item;
    }
    return text.empty() ? std::string("none") : text;
}

void printImportHeat(ImportHeatSnapshot snapshot, ImportHeatCounts& counts) {
    const auto liveTypes = bytesByMemoryType(snapshot.liveRanges);
    const auto heldTypes = bytesByMemoryType(snapshot.heldRanges);
    AgcDriver::ProfilePrint_nid_no_patch("[import-heat] direct memory types: %zu imports pinned by type: %s; %zu of %zu remembered refusals by type: %s\n", snapshot.liveRanges.size(), liveTypes.c_str(), snapshot.heldRanges.size(), snapshot.held.size(), heldTypes.c_str());
    const auto sizes = ImportHeat::SizesOf(std::move(snapshot.coldSizes));
    AgcDriver::ProfilePrint_nid_no_patch("[import-heat] direct use: last 10 s %.1f MiB, 10 to 60 s ago %.1f MiB; no direct use for 60 s+: %.1f MiB in %llu imports (largest %.1f MiB, median %.1f MiB), of which used through an address space or build in 60 s %.1f MiB, idle %.1f MiB; never used directly %.1f MiB; cold 2 MiB chunks (60 s) inside directly used imports no space or build used: %.1f MiB in %llu imports, %llu of them %llu MiB+ holding %.1f MiB; inside imports a space or build also used (may be hot through BDA): %.1f MiB in %llu imports\n", MiB(snapshot.direct10), MiB(snapshot.direct60), MiB(sizes.total), static_cast<unsigned long long>(sizes.count), MiB(sizes.largest), MiB(sizes.median), MiB(snapshot.spaceOnly), MiB(snapshot.idle), MiB(snapshot.neverDirect), MiB(snapshot.splitCold), static_cast<unsigned long long>(snapshot.splitImports), static_cast<unsigned long long>(snapshot.giantImports), static_cast<unsigned long long>(GiantImportBytes >> 20u), MiB(snapshot.giantCold), MiB(snapshot.spaceActiveCold), static_cast<unsigned long long>(snapshot.spaceActiveImports));
    const auto& room = snapshot.room;
    const auto smallest = snapshot.held.empty() ? 0 : *std::min_element(snapshot.held.begin(), snapshot.held.end());
    const auto held = ImportHeat::SizesOf(std::move(snapshot.held));
    AgcDriver::ProfilePrint_nid_no_patch("[import-heat] budget: %.1f of %.1f MiB pinned now (%.1f MiB open); at refusals (10 s): %llu, pinned %.1f to %.1f MiB, widest open %.1f MiB, remembered reused %llu (%llu would fit), retried after pinned fell %llu, fresh %llu (%llu would fit); since first refusal %.0f s: widest open %.1f MiB, windows with %llu MiB+ open %llu of %llu; remembered refusals held %llu, %.1f MiB (smallest %.1f, median %.1f, largest %.1f MiB), would fit now %llu, due a retry %llu; evicting refusals %zu\n", MiB(snapshot.pinned), MiB(room.budget), MiB(snapshot.open), static_cast<unsigned long long>(room.samples), MiB(room.samples != 0 ? room.lowestPinned : snapshot.pinned), MiB(room.samples != 0 ? room.highestPinned : snapshot.pinned), MiB(room.widest), static_cast<unsigned long long>(room.remembered), static_cast<unsigned long long>(room.rememberedFit), static_cast<unsigned long long>(room.retried), static_cast<unsigned long long>(room.fresh), static_cast<unsigned long long>(room.freshFit), snapshot.sinceFilled, MiB(room.widestSinceFilled), static_cast<unsigned long long>(GiantImportBytes >> 20u), static_cast<unsigned long long>(room.windowsOpenSinceFilled), static_cast<unsigned long long>(room.windowsSinceFilled), static_cast<unsigned long long>(held.count), MiB(held.total), MiB(smallest), MiB(held.median), MiB(held.largest), static_cast<unsigned long long>(snapshot.heldFit), static_cast<unsigned long long>(snapshot.heldDue), snapshot.evicting);
    // The hot reserve: pinned against both lines, so a reserve that stays full (early runs locking out later ones)
    // shows at once, and promotions in the last 10 s.
    static HotReserveCounts seen;
    const auto& hot = snapshot.hot;
    const auto normalLine = snapshot.fullBudget - snapshot.reserve;
    const auto delta = [&](std::uint64_t HotReserveCounts::*field) { return static_cast<unsigned long long>(hot.*field - seen.*field); };
    AgcDriver::ProfilePrint_nid_no_patch("[import-heat] hot reserve: %.1f MiB (runs up to %llu MiB copied %llu+ times in 60 s, at most once per 100 ms); pinned %.1f MiB against the normal line %.1f MiB and the whole budget %.1f MiB, %.1f MiB of the reserve in use; 10 s: copy needs %llu, ready %llu, promoted %llu (%.1f MiB; windows %llu), imported %llu (%.1f MiB), refused again %llu, held back with no room %llu, dropped with their refusal %llu; since start: needs %llu, ready %llu, promoted %llu, imported %llu (%.1f MiB), refused again %llu, no room %llu; needs tracked %zu, ready now %zu\n", MiB(snapshot.reserve), static_cast<unsigned long long>(HotRunMaxBytes >> 20u), static_cast<unsigned long long>(HotImportNeeds), MiB(snapshot.pinned), MiB(normalLine), MiB(snapshot.fullBudget), MiB(snapshot.pinned > normalLine ? std::min(snapshot.pinned - normalLine, snapshot.reserve) : 0), delta(&HotReserveCounts::needs), delta(&HotReserveCounts::ready), delta(&HotReserveCounts::promoted), MiB(hot.promotedBytes - seen.promotedBytes), delta(&HotReserveCounts::windowed), delta(&HotReserveCounts::admitted), MiB(hot.admittedBytes - seen.admittedBytes), delta(&HotReserveCounts::refusedAgain), delta(&HotReserveCounts::noRoom), delta(&HotReserveCounts::pruned), static_cast<unsigned long long>(hot.needs), static_cast<unsigned long long>(hot.ready), static_cast<unsigned long long>(hot.promoted), static_cast<unsigned long long>(hot.admitted), MiB(hot.admittedBytes), static_cast<unsigned long long>(hot.refusedAgain), static_cast<unsigned long long>(hot.noRoom), snapshot.hotNeeds, snapshot.hotReady);
    seen = hot;
    counts.noDirectBytes = sizes.total;
    counts.spaceOnlyBytes = snapshot.spaceOnly;
    counts.idleBytes = snapshot.idle;
    counts.heldRefusals = held.count;
    counts.heldRefusalsFit = snapshot.heldFit;
}

// Trap 2: the refused working set as unique MiB, gated by a need count so one-shot streaming reads stay out, per page
// and per refused run (so needs at sliding offsets inside one run add up). Holds the log's leaf lock only to swap the
// pending batch out; the adds, prune and unions run without any lock but the report's own.
void reportRefusedCopies(ImportHeatCounts& counts) {
    auto& log = RefusedCopyLog();
    std::unique_lock report(log.reportMutex, std::try_to_lock);
    if (!report.owns_lock()) return;
    RefusedTouches batch;
    std::uint64_t dropped = 0;
    {
        std::lock_guard lock(log.mutex);
        batch.swap(log.pending);
        dropped = log.dropped;
        log.dropped = 0;
    }
    const auto window = ++log.window;
    for (const auto& [span, touch] : batch) log.runs[touch.runBase].Add(touch.runBase, touch.runBytes, span.first, span.second, window, touch.count);
    const auto distinct = batch.size();
    RefusedTouches().swap(batch);
    const auto gate = heatMinCopies();
    const auto totals = ImportHeat::SumRuns(log.runs, window, gate);
    std::uint64_t heldBytes = 0;
    for (const auto& [base, run] : log.runs) heldBytes += run.pages.size() * sizeof(ImportHeat::WindowCounts);
    report.unlock();
    counts.refusedBytes10 = totals.bytes10;
    counts.refusedBytes60 = totals.bytes60;
    counts.hotRefusedBytes = totals.hotPageBytes;
    counts.hotRunBytes = totals.hotRuns.total;
    counts.refusedRuns60 = totals.runs60.count;
    counts.hotRuns = totals.hotRuns.count;
    AgcDriver::ProfilePrint_nid_no_patch("[import-heat] refused regions a build needed (copied or served by the upload cache, in 64 KiB pages): unique MiB last 10 s %.1f (%zu distinct page spans), last 60 s %.1f; refused runs needed in 60 s %llu covering %.1f MiB (largest %.1f, median %.1f MiB); needed %llu+ times in 60 s: pages %.1f MiB, runs %llu covering %.1f MiB (largest %.1f, median %.1f MiB); pages needed once %.1f MiB; spans dropped over the cap %llu; log holds %.1f MiB\n", MiB(totals.bytes10), distinct, MiB(totals.bytes60), static_cast<unsigned long long>(totals.runs60.count), MiB(totals.runs60.total), MiB(totals.runs60.largest), MiB(totals.runs60.median), static_cast<unsigned long long>(gate), MiB(totals.hotPageBytes), static_cast<unsigned long long>(totals.hotRuns.count), MiB(totals.hotRuns.total), MiB(totals.hotRuns.largest), MiB(totals.hotRuns.median), MiB(totals.oncePageBytes), static_cast<unsigned long long>(dropped), MiB(heldBytes));
}

// The regions copied most in the last 10 s (by bytes) and, for each, the reasons a reader needs: why no import holds
// it (no guest allocation, spanning allocations, a failed block, a gate refusal, misaligned) and why the upload cache
// can't keep it (write watch off, the range not watched, or watched and the walk refused). Looked up as the line
// prints, so a reason may be newer than the copies it explains.
void reportTopCopies() {
    std::map<std::pair<std::uint64_t, std::uint64_t>, TopCopy> regions;
    std::uint64_t dropped = 0;
    {
        auto& log = TopCopyLog();
        std::lock_guard lock(log.mutex);
        regions.swap(log.regions);
        dropped = log.dropped;
        log.dropped = 0;
    }
    std::uint64_t copies = 0;
    std::uint64_t bytes = 0;
    std::vector<std::pair<std::pair<std::uint64_t, std::uint64_t>, TopCopy>> top;
    top.reserve(regions.size());
    for (const auto& [key, entry] : regions) {
        copies += entry.copies;
        bytes += entry.bytes;
        top.emplace_back(key, entry);
    }
    const auto shown = std::min(top.size(), TopCopiesShown);
    std::partial_sort(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(shown), top.end(), [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
    top.resize(shown);
    std::uint64_t shownCopies = 0;
    std::uint64_t shownBytes = 0;
    for (const auto& [key, entry] : top) {
        shownCopies += entry.copies;
        shownBytes += entry.bytes;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[upload-cache] top copied (10 s): %zu distinct regions, %llu copies, %.1f MiB; the top %zu hold %llu copies, %.1f MiB; regions dropped over the cap %llu\n", regions.size(), static_cast<unsigned long long>(copies), static_cast<double>(bytes) / 1048576.0, shown, static_cast<unsigned long long>(shownCopies), static_cast<double>(shownBytes) / 1048576.0, static_cast<unsigned long long>(dropped));
    if (top.empty()) return;
    const bool writeWatch = GuestMemory::WriteWatched();
    const auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
    constexpr const char* kinds[] = {"import refused", "no refusal", "inside an import (misaligned)", "snapshot only"};
    std::size_t rank = 0;
    for (const auto& [key, entry] : top) {
        const auto [begin, size] = key;
        const auto end = begin + size;
        const bool watched = writeWatch && GuestMemory::Watched(begin, static_cast<std::size_t>(size));
        const char* untrackedWhy = !writeWatch ? "write watch off" : !watched ? "range not watched (outside the watched arena, unwatched, or a host region)" : "range watched, so the walk refused or failed";
        char allocation[160];
        const auto index = leasedIndexContaining(lease, begin);
        if (index == lease.size()) {
            std::snprintf(allocation, sizeof(allocation), "none holds the start");
        } else {
            const auto& range = *lease[index];
            std::snprintf(allocation, sizeof(allocation), "range 0x%llx+0x%llx (%s; cpu %s%s, gpu %s%s)", static_cast<unsigned long long>(range.address), static_cast<unsigned long long>(range.bytes), end <= range.address + range.bytes ? "holds the region" : "the region runs past it", range.readable ? "r" : "-", range.writable ? "w" : "-", range.gpu ? "r" : "-", range.gpuWritable ? "w" : "-");
        }
        // Registered allocations the region crosses: one wide range bound whole, or many it runs through.
        std::size_t crossed = 0;
        std::uint64_t registered = 0;
        const auto firstCrossed = index != lease.size() ? index : static_cast<std::size_t>(std::upper_bound(lease.begin(), lease.end(), begin, [](std::uint64_t value, const auto& range) { return value < range->address; }) - lease.begin());
        for (auto at = firstCrossed; at < lease.size() && lease[at]->address < end; ++at) {
            ++crossed;
            registered += std::min<std::uint64_t>(end, lease[at]->address + lease[at]->bytes) - std::max(begin, lease[at]->address);
        }
        constexpr const char* origins[] = {"other", "written V#", "read V#", "bindless read", "copied range", "snapshot"};
        char walk[96] = "not looked at";
#ifdef _WIN32
        if (watched && entry.untracked != 0) {
            // Read-only: why the arena would refuse the walk (pages compared when shared, or in a resident run).
            constexpr std::size_t capacity = 4096;
            std::vector<void*> pages(capacity);
            std::size_t count = capacity;
            GuestArena::GuestArenaComparedPages_nid_no_patch(static_cast<std::uintptr_t>(begin), static_cast<std::size_t>(size), pages.data(), &count);
            std::uintptr_t residentStart = 0;
            std::uintptr_t residentEnd = 0;
            const bool resident = GuestArena::GuestArenaResidentSpan_nid_postfix(static_cast<std::uintptr_t>(begin), static_cast<std::size_t>(size), &residentStart, &residentEnd);
            std::snprintf(walk, sizeof(walk), "%zu%s compared-when-shared 16 KiB pages, resident run %s", count, count == capacity ? "+" : "", resident ? "yes" : "no");
        }
#endif
        bool imported = false;
        bool refused = false;
        bool failedBlock = false;
        bool gateRefused = false;
        {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            imported = peekImport(state, begin, end) != nullptr;
            const auto overlaps = [&](const auto& map) {
                auto at = map.upper_bound(std::pair{begin, std::numeric_limits<std::uint64_t>::max()});
                for (int step = 0; step < 4 && at != map.begin(); ++step) {
                    --at;
                    if (at->first.first + at->first.second > begin) return true;
                }
                at = map.lower_bound(std::pair{begin, std::uint64_t{0}});
                return at != map.end() && at->first.first < end;
            };
            refused = overlaps(state.refusals);
            failedBlock = overlaps(state.failedBlocks);
            gateRefused = overlaps(state.gateRefusals);
        }
        AgcDriver::ProfilePrint_nid_no_patch("[upload-cache] top copied #%zu: 0x%llx+0x%llx (%.0f KiB) %s, %llu copies, %.1f MiB; untracked after the copy %llu, not cacheable (written, snapshot or prepared) %llu; why untracked: %s; guest allocation: %s; now: import %s, remembered refusal %s, failed block %s, gate refusal %s, start %s to the host import alignment; sparse %d host-backed %d writable %d address-based %d\n", ++rank, static_cast<unsigned long long>(begin), static_cast<unsigned long long>(size), static_cast<double>(size) / 1024.0, kinds[static_cast<std::size_t>(entry.kind)], static_cast<unsigned long long>(entry.copies), static_cast<double>(entry.bytes) / 1048576.0, static_cast<unsigned long long>(entry.untracked), static_cast<unsigned long long>(entry.notCacheable), untrackedWhy, allocation, imported ? "overlaps" : "none", refused ? "overlaps" : "none", failedBlock ? "overlaps" : "none", gateRefused ? "overlaps" : "none", entry.aligned ? "aligned" : "not aligned", entry.sparse ? 1 : 0, entry.hostBacked ? 1 : 0, entry.writable ? 1 : 0, entry.addressable ? 1 : 0);
        AgcDriver::ProfilePrint_nid_no_patch("[upload-cache] top copied #%zu source: %u ranges merged, widest 0x%llx+0x%llx (%.1f MiB, %s); crosses %zu registered allocations holding %.1f MiB of it; arena walk: %s\n", rank, static_cast<unsigned>(entry.parts), static_cast<unsigned long long>(entry.widestBegin), static_cast<unsigned long long>(entry.widestBytes), static_cast<double>(entry.widestBytes) / 1048576.0, origins[static_cast<std::size_t>(entry.origin)], crossed, static_cast<double>(registered) / 1048576.0, walk);
    }
}

void reportUploadCache() {
    static std::array<std::uint64_t, UploadOutcomes> regionsSeen{};
    static std::array<std::uint64_t, UploadOutcomes> bytesSeen{};
    static std::uint64_t overEntriesSeen = 0;
    static std::uint64_t overBytesSeen = 0;
    auto& counts = UploadCounts();
    std::array<std::uint64_t, UploadOutcomes> regions{};
    std::array<std::uint64_t, UploadOutcomes> bytes{};
    for (std::size_t outcome = 0; outcome < UploadOutcomes; ++outcome) {
        regions[outcome] = counts.regions[outcome].load(std::memory_order_relaxed) - regionsSeen[outcome];
        bytes[outcome] = counts.bytes[outcome].load(std::memory_order_relaxed) - bytesSeen[outcome];
        regionsSeen[outcome] += regions[outcome];
        bytesSeen[outcome] += bytes[outcome];
    }
    const auto overEntries = counts.overEntries.load(std::memory_order_relaxed);
    const auto overBytes = counts.overBytes.load(std::memory_order_relaxed);
    std::size_t held = 0;
    std::size_t heldBytes = 0;
    {
        auto& copies = UploadCopyCache();
        std::lock_guard lock(copies.mutex);
        held = copies.entries.size();
        heldBytes = copies.bytes;
    }
    std::string text;
    constexpr const char* names[UploadOutcomes] = {"prepared", "written", "snapshot", "hits", "no entry", "changed", "untracked", "changed while copied", "over the byte budget", "inserted"};
    for (std::size_t outcome = 0; outcome < UploadOutcomes; ++outcome) {
        char part[96];
        std::snprintf(part, sizeof(part), "%s%s %llu/%.1f MiB", outcome == 0 ? "" : outcome == static_cast<std::size_t>(UploadOutcome::Untracked) ? "; after the copy: " : ", ", names[outcome], static_cast<unsigned long long>(regions[outcome]), static_cast<double>(bytes[outcome]) / 1048576.0);
        text += part;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[upload-cache] 10 s, regions/MiB by outcome: %s; evicted over %zu entries %llu, over the byte budget %llu; held %zu entries, %.1f MiB\n", text.c_str(), uploadCacheEntries(), static_cast<unsigned long long>(overEntries - overEntriesSeen), static_cast<unsigned long long>(overBytes - overBytesSeen), held, static_cast<double>(heldBytes) / 1048576.0);
    overEntriesSeen = overEntries;
    overBytesSeen = overBytes;
    static std::array<std::uint64_t, 2> copiesSeen{};
    static std::array<std::uint64_t, 2> copyBytesSeen{};
    std::array<std::uint64_t, 2> copies{};
    std::array<std::uint64_t, 2> copyBytes{};
    for (std::size_t kind = 0; kind < 2; ++kind) {
        copies[kind] = counts.refusedCopies[kind].load(std::memory_order_relaxed) - copiesSeen[kind];
        copyBytes[kind] = counts.refusedCopyBytes[kind].load(std::memory_order_relaxed) - copyBytesSeen[kind];
        copiesSeen[kind] += copies[kind];
        copyBytesSeen[kind] += copyBytes[kind];
    }
    std::array<std::uint64_t, 3> heat{};
    std::size_t imports = 0;
    std::optional<ImportHeatSnapshot> snapshot;
    {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        const auto [recent, minute] = useWindows(state);
        for (const auto& [base, entry] : state.imports) {
            const auto use = effectiveUse(state, entry);
            heat[use > recent ? 0 : use > minute ? 1 : 2] += entry.pinnedBytes;
            ++imports;
        }
        if (importHeatProfiled()) snapshot = snapshotImportHeat(state, recent, minute);
    }
    AgcDriver::ProfilePrint_nid_no_patch("[upload-cache] imports: %zu holding %.1f MiB pinned, used in the last 10 s %.1f MiB, 10 to 60 s ago %.1f MiB, longer ago %.1f MiB; retired and still pinned %.1f MiB; copies outside imports (10 s): import refused %llu/%.1f MiB, no refusal %llu/%.1f MiB\n", imports, static_cast<double>(heat[0] + heat[1] + heat[2]) / 1048576.0, static_cast<double>(heat[0]) / 1048576.0, static_cast<double>(heat[1]) / 1048576.0, static_cast<double>(heat[2]) / 1048576.0, static_cast<double>(retiredPinnedBytes.load(std::memory_order_relaxed)) / 1048576.0, static_cast<unsigned long long>(copies[0]), static_cast<double>(copyBytes[0]) / 1048576.0, static_cast<unsigned long long>(copies[1]), static_cast<double>(copyBytes[1]) / 1048576.0);
    if (snapshot) {
        ImportHeatCounts counts;
        printImportHeat(std::move(*snapshot), counts);
        reportRefusedCopies(counts);
    }
    reportTopCopies();
}

}

ImportHeatCounts ReportImportHeat() {
    ImportHeatCounts counts;
    counts.profiled = importHeatProfiled();
    if (!counts.profiled) return counts;
    std::optional<ImportHeatSnapshot> snapshot;
    {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        const auto [recent, minute] = useWindows(state);
        snapshot = snapshotImportHeat(state, recent, minute);
    }
    printImportHeat(std::move(*snapshot), counts);
    reportRefusedCopies(counts);
    return counts;
}

namespace {

// Unless APS5_NO_SPACE_PATCH_PEEK is set, patching the address space after an import change (the imports epoch
// moved) tests its heap and sparse mirrors against the imports that stand now, instead of an
// import attempt per mirror (importsNow may evict idle imports, which moves the epoch again, and
// pays a full import attempt for every mirror). A mirror that a standing import overlaps still
// refuses the patch; budget room for a mirror is taken by the growth rebuild (promoteGrowth).
bool spacePatchPeek() {
    static const bool enabled = std::getenv("APS5_NO_SPACE_PATCH_PEEK") == nullptr;
    return enabled;
}

enum class PatchRefusal : std::size_t { Retry, Generation, DirectGone, MirrorImported, Count };

// APS5_PROFILE_DRAW: space patch attempts and why each refused, printed as [space-patch] with the
// [address] lines.
struct SpacePatchStats {
    std::atomic<std::uint64_t> attempts{0};
    std::atomic<std::uint64_t> patched{0};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(PatchRefusal::Count)> refused{};
    std::atomic<std::uint64_t> ns{0};
    std::atomic<std::uint64_t> maxNs{0};
};

SpacePatchStats& SpacePatches() {
    static SpacePatchStats stats;
    return stats;
}

// Whether any standing import overlaps [begin, end).
bool importOverlaps(const HostImports& state, std::uint64_t begin, std::uint64_t end) {
    if (begin >= end) return false;
    auto found = state.imports.lower_bound(begin);
    if (found != state.imports.begin()) {
        const auto& previous = std::prev(found)->second;
        if (previous.base + previous.bytes > begin) return true;
    }
    return found != state.imports.end() && found->second.base < end;
}

}

void GuestBufferMemory::CountAddressBuild(double snapshotsUs) {
    auto& totals = AddressBuilds();
    auto& timing = ThreadAddressTiming();
    std::unique_lock lock(totals.mutex);
    ++totals.builds;
    totals.sums.leaseUs += timing.leaseUs;
    totals.sums.importsUs += timing.importsUs;
    totals.sums.mirrorsUs += timing.mirrorsUs;
    totals.sums.compareUs += timing.compareUs;
    totals.sums.blocksCompared += timing.blocksCompared;
    totals.sums.blocksCopied += timing.blocksCopied;
    totals.snapshotsUs += snapshotsUs;
    if (const auto us = timing.leaseUs + timing.importsUs + timing.mirrorsUs + timing.compareUs + snapshotsUs; us > totals.slowestUs) {
        totals.slowestUs = us;
        totals.slowest = timing;
        totals.slowestSnapshotsUs = snapshotsUs;
    }
    timing = {};
    const auto now = std::chrono::steady_clock::now();
    if (now - totals.lastReport < std::chrono::seconds(10)) return;
    totals.lastReport = now;
    const auto per = [&](double us) { return us / static_cast<double>(totals.builds); };
    const auto table = BdaResources::TableCacheCounters();
    const auto& seen = totals.tableSeen;
    const auto delta = [](std::uint64_t now, std::uint64_t before) { return static_cast<unsigned long long>(now - before); };
    const auto space = AddressSpaceCounters();
    const auto& spaceSeen = totals.spaceSeen;
    AgcDriver::ProfilePrint_nid_no_patch("[address] %llu address-based builds (10 s), us per build: lease %.0f, imports pass %.0f, mirror prepare %.0f, compare %.0f (%.0f blocks, %.1f copied), snapshots %.0f; space hits %llu (patched after an import change %llu) / rebuilds: generation %llu, epoch %llu, growth %llu (after a release that made room for a refused run %llu, releases that left none %llu), device %llu, waiter drop %llu, first %llu; unpublished %llu, dissolved: overlap %llu (half-over V# %llu, write over a read %llu, half-over snapshot %llu), imports %llu%s; heap mirror retries %llu (imported %llu, owed %llu, %llu reuses sent to a build); [bda-table] hits %llu / misses %llu (space tables %llu), first entry: expired %llu, hash differs low %llu / heap %llu, same hash %llu, none held %llu\n", static_cast<unsigned long long>(totals.builds), per(totals.sums.leaseUs), per(totals.sums.importsUs), per(totals.sums.mirrorsUs), per(totals.sums.compareUs), per(static_cast<double>(totals.sums.blocksCompared)), per(static_cast<double>(totals.sums.blocksCopied)), per(totals.snapshotsUs), delta(space.hits, spaceSeen.hits), delta(space.patchedEpoch, spaceSeen.patchedEpoch), delta(space.rebuiltGeneration, spaceSeen.rebuiltGeneration), delta(space.rebuiltEpoch, spaceSeen.rebuiltEpoch), delta(space.rebuiltGrowth, spaceSeen.rebuiltGrowth), delta(space.rebuiltGrowthRelease, spaceSeen.rebuiltGrowthRelease), delta(space.releasesWithoutRoom, spaceSeen.releasesWithoutRoom), delta(space.rebuiltDevice, spaceSeen.rebuiltDevice), delta(space.rebuiltWaiterDrop, spaceSeen.rebuiltWaiterDrop), delta(space.rebuiltFirst, spaceSeen.rebuiltFirst), delta(space.unpublished, spaceSeen.unpublished), delta(space.dissolvedOverlap, spaceSeen.dissolvedOverlap), delta(space.dissolvedPartialView, spaceSeen.dissolvedPartialView), delta(space.dissolvedWriteOverRead, spaceSeen.dissolvedWriteOverRead), delta(space.dissolvedPartialSnapshot, spaceSeen.dissolvedPartialSnapshot), delta(space.dissolvedImports, spaceSeen.dissolvedImports), space.enabled ? "" : " (cache off)", delta(space.heapRetries, spaceSeen.heapRetries), delta(space.heapRetryImports, spaceSeen.heapRetryImports), delta(space.heapRetryOwed, spaceSeen.heapRetryOwed), delta(space.heapRetryRetakes, spaceSeen.heapRetryRetakes), delta(table.hits, seen.hits), delta(table.misses, seen.misses), delta(table.spaceTables, seen.spaceTables), delta(table.firstExpired, seen.firstExpired), delta(table.firstDiffersLow, seen.firstDiffersLow), delta(table.firstDiffersHeap, seen.firstDiffersHeap), delta(table.firstSameHash, seen.firstSameHash), delta(table.firstEmpty, seen.firstEmpty));
    {
        static std::array<std::uint64_t, static_cast<std::size_t>(RetireCause::Count)> countSeen{};
        static std::array<std::uint64_t, static_cast<std::size_t>(RetireCause::Count)> bytesSeen{};
        std::string causes;
        std::uint64_t retired = 0;
        for (std::size_t cause = 0; cause < countSeen.size(); ++cause) {
            const auto count = retiredByCause[cause].load(std::memory_order_relaxed);
            const auto bytes = retiredBytesByCause[cause].load(std::memory_order_relaxed);
            char text[96];
            std::snprintf(text, sizeof(text), "%s%s %llu (%.1f MiB)", cause == 0 ? "" : ", ", RetireCauseNames[cause], delta(count, countSeen[cause]), static_cast<double>(bytes - bytesSeen[cause]) / 1048576.0);
            causes += text;
            retired += count - countSeen[cause];
            countSeen[cause] = count;
            bytesSeen[cause] = bytes;
        }
        AgcDriver::ProfilePrint_nid_no_patch("[address] import retirements (10 s): %llu; %s\n", static_cast<unsigned long long>(retired), causes.c_str());
    }
    static StorageTexture::MirrorPublishCounts publishSeen{};
    const auto publish = StorageTexture::MirrorPublishTotals();
    std::string fallbackReasons;
    for (std::size_t reason = 0; reason < StorageTexture::MirrorFallbackReasons; ++reason) {
        const auto count = publish.reasons[reason] - publishSeen.reasons[reason];
        if (count == 0) continue;
        char text[96];
        std::snprintf(text, sizeof(text), "%s%s %llu/%.1f MiB", fallbackReasons.empty() ? "" : ", ", StorageTexture::MirrorFallbackName(static_cast<StorageTexture::MirrorFallback>(reason)), static_cast<unsigned long long>(count), static_cast<double>(publish.reasonBytes[reason] - publishSeen.reasonBytes[reason]) / 1048576.0);
        fallbackReasons += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[address] mirror publish (10 s): published %llu (%.1f MiB), skipped unchanged %llu, fallbacks %llu (%s), refreshes %llu%s\n", delta(publish.published, publishSeen.published), static_cast<double>(publish.bytes - publishSeen.bytes) / 1048576.0, delta(publish.skipped, publishSeen.skipped), delta(publish.fallbacks, publishSeen.fallbacks), fallbackReasons.empty() ? "none" : fallbackReasons.c_str(), delta(publish.refreshed, publishSeen.refreshed), StorageTexture::MirrorPublishEnabled() ? "" : " (off)");
    publishSeen = publish;
    const auto& slowest = totals.slowest;
    AgcDriver::ProfilePrint_nid_no_patch("[address] slowest build (10 s): %.0f us: lease %.0f, imports pass %.0f, mirror prepare %.0f, compare %.0f (%llu blocks, %llu copied), snapshots %.0f; %s, space patch attempt %.0f (in lease), heap refresh %.0f over %llu mirrors or runs (in mirror prepare)\n", totals.slowestUs, slowest.leaseUs, slowest.importsUs, slowest.mirrorsUs, slowest.compareUs, static_cast<unsigned long long>(slowest.blocksCompared), static_cast<unsigned long long>(slowest.blocksCopied), totals.slowestSnapshotsUs, slowest.rebuilt ? "rebuilt" : "space served", slowest.patchUs, slowest.heapRefreshUs, static_cast<unsigned long long>(slowest.heapsRefreshed));
    {
        auto& patches = SpacePatches();
        struct Seen {
            std::uint64_t attempts = 0;
            std::uint64_t patched = 0;
            std::array<std::uint64_t, static_cast<std::size_t>(PatchRefusal::Count)> refused{};
            std::uint64_t ns = 0;
        };
        static Seen patchSeen;
        Seen now;
        now.attempts = patches.attempts.load(std::memory_order_relaxed);
        now.patched = patches.patched.load(std::memory_order_relaxed);
        for (std::size_t reason = 0; reason < now.refused.size(); ++reason) now.refused[reason] = patches.refused[reason].load(std::memory_order_relaxed);
        now.ns = patches.ns.load(std::memory_order_relaxed);
        const auto maxNs = patches.maxNs.exchange(0, std::memory_order_relaxed);
        const auto attempts = now.attempts - patchSeen.attempts;
        const auto refused = [&](PatchRefusal reason) { return static_cast<unsigned long long>(now.refused[static_cast<std::size_t>(reason)] - patchSeen.refused[static_cast<std::size_t>(reason)]); };
        if (attempts != 0) AgcDriver::ProfilePrint_nid_no_patch("[space-patch] (10 s) %llu attempts after an import change, %llu patched; refused: heap retry %llu, generation %llu, direct import gone %llu, mirror now imported %llu; %.2f ms avg, %.2f ms max (mirror check %s)\n", static_cast<unsigned long long>(attempts), static_cast<unsigned long long>(now.patched - patchSeen.patched), refused(PatchRefusal::Retry), refused(PatchRefusal::Generation), refused(PatchRefusal::DirectGone), refused(PatchRefusal::MirrorImported), static_cast<double>(now.ns - patchSeen.ns) / 1e6 / static_cast<double>(attempts), static_cast<double>(maxNs) / 1e6, spacePatchPeek() ? "standing imports only" : "import attempt per mirror");
        patchSeen = now;
    }
    reportHeapRefreshes();
    if (table.timedTables != seen.timedTables) {
        const auto tables = static_cast<double>(table.timedTables - seen.timedTables);
        const auto step = [&](std::size_t index) { return static_cast<double>(table.stepNs[index] - seen.stepNs[index]) / 1000.0 / tables; };
        AgcDriver::ProfilePrint_nid_no_patch("[bda-table] build steps (10 s, %llu tables), us per table: setup %.1f, gather %.1f, lookup %.1f, alloc %.1f, write %.1f, cache %.1f; first differing heap range: device address only %llu, inserted %llu, removed %llu, other bounds %llu, permissions %llu, past the shorter table %llu (range count changed %llu)\n", delta(table.timedTables, seen.timedTables), step(0), step(1), step(2), step(3), step(4), step(5), delta(table.heapDeviceOnly, seen.heapDeviceOnly), delta(table.heapInserted, seen.heapInserted), delta(table.heapRemoved, seen.heapRemoved), delta(table.heapBounds, seen.heapBounds), delta(table.heapPermissions, seen.heapPermissions), delta(table.heapTail, seen.heapTail), delta(table.heapCountChanged, seen.heapCountChanged));
    }
    totals.tableSeen = table;
    totals.spaceSeen = space;
    totals.builds = 0;
    totals.sums = {};
    totals.slowest = {};
    totals.slowestSnapshotsUs = 0;
    totals.slowestUs = 0;
    totals.snapshotsUs = 0;
    lock.unlock();
    reportUploadCache();
}

std::vector<const ImageMirror*> GuestBufferMemory::HeldMirrors() const {
    std::vector<const ImageMirror*> held;
    for (const auto& region : regions) {
        if (region.mirror != nullptr) held.push_back(region.mirror.get());
    }
    return held;
}

bool GuestBufferMemory::EvictMirror(const std::shared_ptr<ImageMirror>& mirror) {
    bool found = false;
    for (auto& region : regions) {
        if (region.mirror == mirror) {
            region.mirror.reset();
            region.hostBacked = !region.writable;
            auto committed = GuestMemory::DescribeCommitted(region.begin, region.end - region.begin);
            if (!committed.whole) {
                region.sparse = true;
                region.backed = std::move(committed.ranges);
            } else {
                region.sparse = false;
                region.backed.clear();
            }
            found = true;
        }
    }
    return found;
}

namespace {

// APS5_COMPARE_UNWATCHED_HEAP_MIB=N: a writable heap range of at most N MiB that the write watch
// cannot walk (its pages are compared when shared, say) gets no heap mirror: refreshing one needs a
// generation, and CollectWrites has none for it. Without a mirror an address space copies the range
// into every build, which keeps every read-only address build off the shared space. Such a range is
// served instead by a writable image mirror, which needs no generation: each build compares it with
// guest memory (against its shadow, 64 KiB blocks) and copies only what changed, and GPU writes into
// it reach guest memory by the shadow write-back. 0 or unset keeps the copies.
std::uint64_t comparedHeapMaxBytes() {
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_COMPARE_UNWATCHED_HEAP_MIB");
        return value != nullptr ? std::strtoull(value, nullptr, 10) << 20u : std::uint64_t{0};
    }();
    return bytes;
}

// Whether a compared mirror already serves the whole range: a later build goes straight to it
// instead of trying (and failing) a heap mirror first. A compared range stays compared until an
// import covers it (releaseImportedMirrors) or the mirror is dropped; a heap mirror is not tried
// again meanwhile (none of those tries succeeded in practice, and each cost a walk of the range).
bool comparedHeapHeld(const std::shared_ptr<const GuestAllocations::Range>& range) {
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    const auto found = state.entries.find(range->address);
    if (found == state.entries.end() || found->second->heap || found->second->sparse || !found->second->writable || found->second->reserved != range->bytes || !sameRange(found->second->range, range)) return false;
    return true;
}

}

bool GuestBufferMemory::WasEvicted(std::uint64_t address) const {
    return std::find(evictedRanges.begin(), evictedRanges.end(), address) != evictedRanges.end();
}

void GuestBufferMemory::RecordEvicted(std::uint64_t address) {
    if (!WasEvicted(address)) evictedRanges.push_back(address);
}

namespace {

void stampSpaceUse(HostImports& state, const GuestBufferMemory::AddressSpace& space) {
    const auto stamp = ++state.useCounter;
    static const bool stampOnce = std::getenv("APS5_NO_SPACE_STAMP_ONCE") == nullptr;
    auto& spaceUse = state.spaceUses[space.serial];
    if (!stampOnce || spaceUse == 0) {
        for (const auto& region : space.base) {
            if (region.direct == nullptr) continue;
            region.direct->lastUse = stamp;
            if (stampOnce) region.direct->spaceSerial = space.serial;
        }
    }
    spaceUse = stamp;
    if (state.spaceUses.size() > 64) {
        const auto oldest = std::min_element(state.spaceUses.begin(), state.spaceUses.end(), [](const auto& left, const auto& right) { return left.second < right.second; });
        for (auto& [base, entry] : state.imports) {
            if (entry.spaceSerial != oldest->first) continue;
            entry.lastUse = std::max(entry.lastUse, oldest->second);
            entry.spaceSerial = 0;
        }
        state.spaceUses.erase(oldest);
    }
}

}

bool GuestBufferMemory::AcquireRegisteredCached() {
    Require(!uploaded && regions.empty() && lease.empty() && space == nullptr, "guest allocation lease must precede resource registration");
    if (!addressSpaceCacheEnabled()) return false;
    ensurePinWaiter();
    static const bool sortedLookup = std::getenv("APS5_NO_SORTED_SNAPSHOT_LOOKUP") == nullptr;
    auto& spaces = Spaces();
    const auto generation = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    auto current = spaces.current.load();
    if (current == nullptr || !current->writableMirrors.empty() || !current->heapMirrors.empty() || !current->sparseMirrors.empty()) return false;
    {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (current->device != context.device || current->generation != generation || current->importsEpoch != state.epoch) return false;
        if (state.growthDue || (state.growthFloor != std::numeric_limits<std::uint64_t>::max() && retiredPinnedReleased.load(std::memory_order_acquire))) return false;
        if (state.heapOwedBytes != 0 && !state.heapOwedFired && pinnedTotal(state) + state.heapOwedBytes <= effectiveBudget(context, state)) return false;
        importFloor = state.useCounter + 1;
        stampSpaceUse(state, *current);
    }
    spaces.hits.fetch_add(1, std::memory_order_relaxed);
    ensureRetention();
    space = std::move(current);
    for (const auto& range : space->copied) addCopiedRange(range);
    regionsSorted = sortedLookup;
    offLockSpace = true;
    return true;
}

void GuestBufferMemory::AcquireRegistered() {
    struct BuildingScope {
        explicit BuildingScope(GuestBufferMemory* self) {
            buildingBufferMemory = self;
            self->mirrorPublishes.clear();
            publishing = &self->mirrorPublishes;
        }
        ~BuildingScope() {
            buildingBufferMemory = nullptr;
            buildingBlocks = nullptr;
            publishing = nullptr;
        }
    };
    const BuildingScope buildingScope(this);
    const SpaceUseScope spaceUseScope;
    Require(!uploaded && regions.empty() && lease.empty() && space == nullptr, "guest allocation lease must precede resource registration");
    ensurePinWaiter();
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    auto& timing = ThreadAddressTiming();
    const auto lap = [&](double& into, std::chrono::steady_clock::time_point& from) {
        if (!profile) return;
        const auto now = std::chrono::steady_clock::now();
        into += std::chrono::duration<double, std::micro>(now - from).count();
        from = now;
    };
    auto at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool importable = context.hostImportAlignment != 0;
    // APS5_NO_SORTED_SNAPSHOT_LOOKUP=1: AddSnapshot scans the regions as before instead of searching.
    static const bool sortedLookup = std::getenv("APS5_NO_SORTED_SNAPSHOT_LOOKUP") == nullptr;
    std::vector<RefreshBlock> blocks;
    buildingBlocks = &blocks;
    std::vector<ImageMirror*> heaps;
    EpochCompares epochCompares;
    bool mirrored = false;
    bool served = false;
    auto& spaces = Spaces();
    // Read before the lease below is acquired: a mutation ending in between leaves the space
    // stale by its generation, never newer than it (see AddressSpace).
    const auto generation = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    if (addressSpaceCacheEnabled()) {
        auto current = spaces.current.load();
        const auto published = current;
        bool hit = false;
        static const bool patchSpaces = std::getenv("APS5_NO_SPACE_PATCH") == nullptr;
        const auto patchedSpace = [&](HostImports& state, std::shared_ptr<const AddressSpace> old) -> std::shared_ptr<const AddressSpace> {
            if (!patchSpaces) return nullptr;
            auto& patches = SpacePatches();
            patches.attempts.fetch_add(1, std::memory_order_relaxed);
            struct PatchTimer {
                SpacePatchStats& patches;
                AddressBuildTiming& timing;
                bool profiled;
                std::chrono::steady_clock::time_point start = profiled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                ~PatchTimer() {
                    if (!profiled) return;
                    const auto ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
                    timing.patchUs += static_cast<double>(ns) / 1000.0;
                    patches.ns.fetch_add(ns, std::memory_order_relaxed);
                    auto seen = patches.maxNs.load(std::memory_order_relaxed);
                    while (ns > seen && !patches.maxNs.compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {}
                }
            } const patchTimer{patches, timing, profile};
            const auto refuse = [&](PatchRefusal reason) -> std::shared_ptr<const AddressSpace> {
                patches.refused[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
                return nullptr;
            };
            if (heapMirrorRetryOn() && !old->heapMirrors.empty()) return refuse(PatchRefusal::Retry);
            if (importable) refreshImports(context, state, old->lease);
            if (old->generation != GuestAllocations::GuestAllocationsGeneration_nid_postfix()) return refuse(PatchRefusal::Generation);
            auto built = std::make_shared<AddressSpace>();
            built->base = old->base;
            for (auto& region : built->base) {
                if (region.direct == nullptr) continue;
                const auto* entry = peekImport(state, region.begin, region.end);
                if (entry == nullptr) return refuse(PatchRefusal::DirectGone);
                region.direct = entry;
            }
            built->generation = old->generation;
            built->importsEpoch = state.epoch;
            built->device = old->device;
            built->serial = spaces.serials.fetch_add(1, std::memory_order_relaxed) + 1;
            built->lease = old->lease;
            built->copied = old->copied;
            built->directReads = old->directReads;
            built->ranges.reserve(built->base.size());
            for (const auto& region : built->base) built->ranges.push_back(addressRange(region));
            planSpaceMirrors(*built);
            const bool peek = spacePatchPeek();
            const auto imported = [&](ImageMirror* mirror) { return peek ? importOverlaps(state, mirror->base, mirror->base + std::max(mirror->bytes, mirror->reserved)) : importsNow(context, state, old->lease, mirror->base); };
            if (std::any_of(built->heapMirrors.begin(), built->heapMirrors.end(), imported) || std::any_of(built->sparseMirrors.begin(), built->sparseMirrors.end(), imported)) return refuse(PatchRefusal::MirrorImported);
            for (std::size_t index = 0; index < built->heapRuns.size() && index < old->heapRuns.size(); ++index) built->verified[index].store(old->verified[index].load(std::memory_order_relaxed), std::memory_order_relaxed);
            patches.patched.fetch_add(1, std::memory_order_relaxed);
            return built;
        };
        {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            const bool retry = heapMirrorRetryOn();
            if (retry) ++state.heapBuilds;
            if (state.heapOwedBytes != 0 && (!retry || state.heapBuilds - state.heapOwedAt >= HeapRetryBuilds || peekImport(state, state.heapOwedBase, state.heapOwedBase + state.heapOwedBytes) != nullptr)) state.heapOwedBytes = 0;
            const auto keeps = [&](ImageMirror* mirror) { return heapMirrorWatched(*mirror) || !importsNow(context, state, current->lease, mirror->base); };
            if (current == nullptr) (spaces.droppedByWaiter.exchange(false, std::memory_order_relaxed) ? spaces.rebuiltWaiterDrop : spaces.rebuiltFirst).fetch_add(1, std::memory_order_relaxed);
            else if (current->device != context.device) spaces.rebuiltDevice.fetch_add(1, std::memory_order_relaxed);
            else if (current->generation != generation) spaces.rebuiltGeneration.fetch_add(1, std::memory_order_relaxed);
            else if (current->importsEpoch != state.epoch && (current = patchedSpace(state, std::move(current))) == nullptr) spaces.rebuiltEpoch.fetch_add(1, std::memory_order_relaxed);
            else if (state.growthDue || releaseMadeRoom(context, state, current->lease)) {
                spaces.rebuiltGrowth.fetch_add(1, std::memory_order_relaxed);
                if (!state.growthDue) spaces.rebuiltGrowthRelease.fetch_add(1, std::memory_order_relaxed);
            }
            else if (state.heapOwedBytes != 0 && !state.heapOwedFired && pinnedTotal(state) + state.heapOwedBytes <= effectiveBudget(context, state)) {
                state.heapOwedFired = true;
                spaces.rebuiltGrowth.fetch_add(1, std::memory_order_relaxed);
            } else hit = std::all_of(current->heapMirrors.begin(), current->heapMirrors.end(), keeps) && std::all_of(current->sparseMirrors.begin(), current->sparseMirrors.end(), keeps);
            if (hit && retry && state.heapOwedBytes == 0 && state.heapBuilds - state.heapTriedAt >= HeapRetryBuilds) {
                state.heapTriedAt = state.heapBuilds;
                for (auto* mirror : current->heapMirrors) {
                    const auto refills = mirror->refills.load(std::memory_order_relaxed);
                    const bool hot = refills - mirror->refillsTried >= HeapRetryBuilds / 2;
                    mirror->refillsTried = refills;
                    if (!hot) continue;
                    spaces.heapRetries.fetch_add(1, std::memory_order_relaxed);
                    state.heapRetrying = true;
                    const bool imported = importsNow(context, state, current->lease, mirror->base);
                    state.heapRetrying = false;
                    if (imported) {
                        spaces.heapRetryImports.fetch_add(1, std::memory_order_relaxed);
                        hit = false;
                    } else if (state.heapOwedBytes != 0) spaces.heapRetryOwed.fetch_add(1, std::memory_order_relaxed);
                    if (!hit || state.heapOwedBytes != 0) break;
                }
                if (hit && current->importsEpoch != state.epoch) hit = false;
                if (!hit) spaces.rebuiltEpoch.fetch_add(1, std::memory_order_relaxed);
            }
            if (hit && current != published) {
                spaces.patchedEpoch.fetch_add(1, std::memory_order_relaxed);
                auto expected = published;
                spaces.current.compare_exchange_strong(expected, current);
            }
            importFloor = state.useCounter + 1;
            if (hit) {
                stampSpaceUse(state, *current);
            }
        }
        if (hit) {
            for (auto* mirror : current->sparseMirrors) {
                if (refreshSparseMirror(*mirror, blocks)) continue;
                hit = false;
                blocks.clear();
                spaces.current.compare_exchange_strong(current, std::shared_ptr<const AddressSpace>{});
                break;
            }
        }
        if (hit) {
            spaces.hits.fetch_add(1, std::memory_order_relaxed);
            ensureRetention();
            space = std::move(current);
            lap(timing.leaseUs, at);
            for (const auto& range : space->copied) addCopiedRange(range);
            regionsSorted = sortedLookup;
            lap(timing.importsUs, at);
            // Writable mirrors are compared with guest memory per build, as acquireMirror does for
            // an existing mirror. The preparation may wait for recorded work, whose completions can
            // retire an import the space's regions point at: UploadFinish re-checks the epoch
            // before any of them is dereferenced.
            served = true;
            mirrored = space->mirrored;
            // Kept across the preparation, which may wait with the GPU mutex released.
            const auto pinned = space;
            const auto memoMark = spaceRefreshMemo() ? takeSpaceMark() : SpaceMark{};
            prepareSpaceMirrors(*space, blocks, epochCompares, memoMark.epoch != 0 ? &memoMark : nullptr);
            lap(timing.mirrorsUs, at);
        }
    }
    if (space == nullptr) {
        if (profile) timing.rebuilt = true;
        // Pending GPU results in these ranges are stored when Upload prepares each region.
        lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        lap(timing.leaseUs, at);
        {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            if (importable) refreshImports(context, state, lease);
            if (importFloor == 0) importFloor = state.useCounter + 1;
            state.buildFloor = importFloor;
            if (importable) promoteGrowth(context, state, lease);
            // Taken before the pass: the imports it takes are the registry's ones (just reconciled, so
            // none is retired by a make below), and a mirror's preparation may sync the recorder, whose
            // completions can retire an import already taken; that moves the epoch, and Upload then
            // re-checks every pointer instead of trusting it.
            importsEpoch = state.epoch;
        }
        lap(timing.importsUs, at);
        // One pass in the registry's (ascending) order, so the regions come out sorted for AddSnapshot.
        // The import lock is taken per range: a mirror's preparation may wait for recorded work, which
        // must not happen under it.
        regions.reserve(lease.size());
        static const std::uint64_t copyLimit = [] {
            const char* value = std::getenv("APS5_ADDRESS_COPY_MAX_MIB");
            return (value ? std::strtoull(value, nullptr, 10) : 64ull) << 20u;
        }();
        const auto copyOverride = addressCopyLimitOverride.load(std::memory_order_relaxed);
        const auto cap = copyOverride != 0 ? copyOverride : copyLimit;
        std::vector<AddressCopy> copies;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> imported;
        std::vector<std::uint8_t> importedBy;
        const HostImport* covering = nullptr;
        std::uint64_t coveredBegin = 0;
        std::uint64_t coveredEnd = 0;
        std::uint64_t copiedBytes = 0;
        for (const auto& range : lease) {
            if (!range->HostReadable() || !range->gpu) continue;
            validate(range->address, range->bytes);
            Region region{range->address, range->address + range->bytes, range->HostWritable(), {}, nullptr};
            const HostImport* entry = nullptr;
            bool overBudget = false;
            bool made = false;
            std::vector<ImportPiece> pieces;
            const auto limit = importMaxBytes.load(std::memory_order_relaxed);
            if (importable && covering != nullptr && range->address >= coveredBegin && range->address + range->bytes <= coveredEnd) {
                entry = covering;
            } else if (importable && limit != 0 && range->bytes > limit) {
                auto& state = Imports();
                std::lock_guard lock(state.mutex);
                const auto inserted = state.inserted;
                pieces = importPieces(context, state, *range, lease);
                made = state.inserted != inserted;
            } else if (importable) {
                auto& state = Imports();
                std::lock_guard lock(state.mutex);
                const auto refusals = state.budgetRefusals;
                const auto inserted = state.inserted;
                entry = importAllocation(context, state, range->address, lease, ImportRequester::Build, 0, false);
                made = state.inserted != inserted;
                overBudget = state.budgetRefusals != refusals;
                covering = entry;
                if (entry != nullptr) {
                    coveredBegin = entry->base;
                    coveredEnd = entry->base + entry->bytes;
                }
#ifdef _WIN32
                if (entry == nullptr && !overBudget) pieces = mixedImportPieces(context, state, range, lease);
#endif
            }
            if (importable && mirrorsEnabled() && entry == nullptr && pieces.empty()) {
                auto& state = Imports();
                std::lock_guard lock(state.mutex);
                const auto inserted = state.inserted;
                pieces = budgetedImportPieces(context, state, *range, lease);
                made = state.inserted != inserted;
            }
            lap(timing.importsUs, at);
            if (!pieces.empty()) {
                const auto firstImported = imported.size();
                for (const auto& piece : pieces) {
                    if (piece.entry == nullptr) continue;
                    imported.emplace_back(piece.begin, piece.end);
                    importedBy.push_back(releaserTag(MirrorReleaser::Pieces, made));
                }
                releaseImportedMirrors(context, std::span(imported).subspan(firstImported), std::span(importedBy).subspan(firstImported));
                for (const auto& piece : pieces) {
                    Region part{piece.begin, piece.end, range->HostWritable(), {}, nullptr};
                    if (piece.entry != nullptr) {
                        part.hostBacked = true;
                        part.direct = piece.entry;
                    } else {
                        const MirrorMakerScope maker(MirrorMaker::BuildPiece);
                        part.mirror = acquireMirror(context, range, blocks, true, piece.begin, piece.end - piece.begin);
                        lap(timing.mirrorsUs, at);
                        Require(part.mirror != nullptr, "a partial heap import has no mirror for its remaining bytes");
                        mirrored = true;
                        if (part.mirror->sparse) {
                            part.sparse = true;
                            part.backed = part.mirror->committed;
                        }
                    }
                    regions.push_back(std::move(part));
                }
                continue;
            }
            if (entry != nullptr) {
                region.hostBacked = true;
                // Reused by Upload while no import was dropped since (see importsEpoch).
                region.direct = entry;
                regions.push_back(std::move(region));
                imported.emplace_back(range->address, range->address + range->bytes);
                importedBy.push_back(releaserTag(MirrorReleaser::Build, made));
                continue;
            }
            if (mirrorsEnabled() && !WasEvicted(range->address)) {
                const bool comparable = range->releasable && range->HostWritable() && range->bytes <= comparedHeapMaxBytes();
                if (comparable && comparedHeapHeld(range)) {
                    region.mirror = acquireMirror(context, range, blocks, false);
                    if (region.mirror != nullptr) {
                        auto& state = Mirrors();
                        std::lock_guard lock(state.mutex);
                        ++state.comparedHeapReuses;
                        region.mirror->compared = true;
                    }
                } else {
                    const MirrorMakerScope maker(MirrorMaker::BuildRange);
                    region.mirror = acquireMirror(context, range, blocks, range->releasable);
                    if (region.mirror == nullptr && comparable) {
                        region.mirror = acquireMirror(context, range, blocks, false);
                        if (region.mirror != nullptr) {
                            auto& state = Mirrors();
                            std::lock_guard lock(state.mutex);
                            ++state.comparedHeaps;
                            region.mirror->compared = true;
                        }
                    }
                }
                lap(timing.mirrorsUs, at);
                if (region.mirror != nullptr) {
                    mirrored = true;
                    if (region.mirror->sparse) {
                        region.sparse = true;
                        region.backed = region.mirror->committed;
                    }
                    regions.push_back(std::move(region));
                    continue;
                }
            }
            addCopiedRange({range->address, range->address + range->bytes, range->HostWritable()});
            const auto& copied = regions.back();
            std::uint64_t committed = copied.end - copied.begin;
            if (copied.sparse) {
                committed = 0;
                for (const auto& [first, last] : copied.backed) committed += last - first;
            }
            if (overBudget && copiedBytes + committed > cap) {
                auto& state = Imports();
                std::lock_guard lock(state.mutex);
                bool usedLastResort = false;
                {
                    const MirrorsYield yield(state, state.buildFloor);
                    const auto inserted = state.inserted;
                    entry = importAllocation(context, state, range->address, lease, ImportRequester::Build, 0, true);
                    made = state.inserted != inserted;
                }
                if (entry == nullptr) {
                    const LastResort resort(state);
                    entry = importAllocation(context, state, range->address, lease, ImportRequester::Build, 0, true);
                    if (entry != nullptr) {
                        usedLastResort = true;
                        lastResortImports.fetch_add(1, std::memory_order_relaxed);
                        static auto lastResortReport = std::chrono::steady_clock::now() - std::chrono::seconds(60);
                        if (std::chrono::steady_clock::now() - lastResortReport > std::chrono::seconds(10)) {
                            lastResortReport = std::chrono::steady_clock::now();
                            std::fprintf(stderr, "[gpu] host import budget: 0x%llx+0x%llx imported by evicting imports the current or the previous frame used, as no older import could make room and copying it would pass APS5_ADDRESS_COPY_MAX_MIB (%llu so far)\n", static_cast<unsigned long long>(range->address), static_cast<unsigned long long>(range->bytes), static_cast<unsigned long long>(lastResortImports.load(std::memory_order_relaxed)));
                        }
                    }
                }
                if (entry != nullptr) {
                    covering = entry;
                    coveredBegin = entry->base;
                    coveredEnd = entry->base + entry->bytes;
                }
                static auto lastReport = std::chrono::steady_clock::now() - std::chrono::seconds(60);
                if (entry != nullptr && !usedLastResort && std::chrono::steady_clock::now() - lastReport > std::chrono::seconds(10)) {
                    lastReport = std::chrono::steady_clock::now();
                    std::fprintf(stderr, "[gpu] host import budget: 0x%llx+0x%llx imported by evicting idle imports, as copying it would pass APS5_ADDRESS_COPY_MAX_MIB\n", static_cast<unsigned long long>(range->address), static_cast<unsigned long long>(range->bytes));
                }
            }
            if (entry != nullptr) {
                regions.pop_back();
                region.hostBacked = true;
                region.direct = entry;
                regions.push_back(std::move(region));
                imported.emplace_back(range->address, range->address + range->bytes);
                importedBy.push_back(releaserTag(MirrorReleaser::BuildEvicting, made));
                continue;
            }
            copiedBytes += committed;
            const char* reason = !mirrorsEnabled() ? "mirrors disabled by APS5_NO_LEASE_MIRROR" : copied.sparse ? "unreadable pages" : !range->releasable ? "image mirror refused" : nullptr;
            copies.push_back({copied.begin, copied.end, committed, reason, reason == nullptr, overBudget});
        }
        releaseImportedMirrors(context, imported, importedBy);
        for (const auto& region : regions) {
            if (region.mirror != nullptr && region.mirror->heap && !region.mirror->sparse) heaps.push_back(region.mirror.get());
        }
        regionsSorted = sortedLookup;
        if (!copies.empty()) {
            std::uint64_t copied = 0;
            for (const auto& copy : copies) copied += copy.committed;
            AddressCopyCounters::ThisThread().Count(copied);
        }
        if (const auto overflow = AddressCopyOverflow(std::move(copies), cap); !overflow.empty()) {
            const auto overflows = addressCopyOverflows.fetch_add(1, std::memory_order_relaxed) + 1;
            static std::atomic<std::chrono::steady_clock::rep> nextOverflowReport{0};
            const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
            if (auto due = nextOverflowReport.load(std::memory_order_relaxed); now >= due && nextOverflowReport.compare_exchange_strong(due, now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::seconds(10)).count(), std::memory_order_relaxed)) {
                std::fprintf(stderr, "[gpu] %s; copied anyway, which is slow (%llu builds past the cap so far)\n", overflow.c_str(), static_cast<unsigned long long>(overflows));
            }
        }
        lap(timing.importsUs, at);
        if (addressSpaceCacheEnabled()) {
            // Published only while the imports the regions point at stand: the table entries below
            // read them, and a retire during the pass (a mirror preparation's sync) has already
            // moved the epoch, in which case this build keeps the per-build form and Upload
            // re-resolves every pointer as before.
            std::vector<ShaderRecompiler::BdaAbi::Range> ranges;
            bool publish = true;
            {
                auto& state = Imports();
                std::lock_guard lock(state.mutex);
                if (state.epoch != importsEpoch) {
                    publish = false;
                    spaces.unpublished.fetch_add(1, std::memory_order_relaxed);
                } else {
                    std::size_t kept = 0;
                    for (std::size_t index = 0; index < regions.size(); ++index) {
                        auto& region = regions[index];
                        if (kept != 0) {
                            auto& previous = regions[kept - 1];
                            if (region.direct != nullptr && previous.direct == region.direct && previous.end == region.begin && previous.writable == region.writable && region.mirror == nullptr && previous.mirror == nullptr && !region.sparse && !previous.sparse && region.end <= region.direct->base + region.direct->bytes) {
                                previous.end = region.end;
                                continue;
                            }
                        }
                        if (kept != index) regions[kept] = std::move(region);
                        ++kept;
                    }
                    regions.erase(regions.begin() + static_cast<std::ptrdiff_t>(kept), regions.end());
                    for (const auto& region : regions) {
                        if (region.direct != nullptr || region.mirror != nullptr) ranges.push_back(addressRange(region));
                    }
                }
            }
            if (publish) {
                auto built = std::make_shared<AddressSpace>();
                built->generation = generation;
                built->importsEpoch = importsEpoch;
                built->device = context.device;
                built->serial = spaces.serials.fetch_add(1, std::memory_order_relaxed) + 1;
                built->lease = std::move(lease);
                built->ranges = std::move(ranges);
                std::vector<Region> extras;
                for (auto& region : regions) {
                    if (region.direct != nullptr || region.mirror != nullptr) {
                        built->base.push_back(std::move(region));
                    } else {
                        built->copied.push_back({region.begin, region.end, region.writable});
                        extras.push_back(std::move(region));
                    }
                }
                regions = std::move(extras);
                lease.clear();
                planSpaceMirrors(*built);
                {
                    auto reads = std::make_shared<Recorder::ReadList>();
                    for (const auto& region : built->base) {
                        if (region.direct != nullptr) reads->emplace_back(region.begin, region.end);
                    }
                    if (Recorder::ValidReadList(*reads)) built->directReads = std::move(reads);
                }
                ensureRetention();
                space = std::move(built);
                spaces.droppedByWaiter.store(false, std::memory_order_relaxed);
                if (evictedRanges.empty()) spaces.current.store(space);
            }
        }
    }
    std::vector<std::pair<std::size_t, std::uint64_t>> checked;
    const auto heapRefreshStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (served) {
        // Kept across the refresh, whose syncs may wait with the GPU mutex released
        // (APS5_NO_UNLOCKED_REFRESH_SYNC unset).
        const auto pinned = space;
        checked = refreshSpaceHeapRuns(*space, blocks, HeapRefreshCaller::Build);
        if (profile) timing.heapsRefreshed += space->heapRuns.size();
    } else {
        refreshHeapMirrors(heaps, blocks);
        if (profile) timing.heapsRefreshed += heaps.size();
    }
    if (profile) timing.heapRefreshUs += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - heapRefreshStart).count();
    lap(timing.mirrorsUs, at);
    const auto copiedBefore = Mirrors().blocksCopied;
    compareBlocks(blocks);
    stampEpochCompares(epochCompares);
    for (const auto& [run, collected] : checked) space->verified[run].store(collected, std::memory_order_relaxed);
    lap(timing.compareUs, at);
    if (profile) {
        timing.blocksCompared += blocks.size();
        timing.blocksCopied += Mirrors().blocksCopied - copiedBefore;
    }
    if (mirrorsEnabled()) {
        if (mirrored) ++Mirrors().builds;
        sweepMirrors();
        reportMirrors();
    }
}

void GuestBufferMemory::validate(std::uint64_t address, std::size_t bytes) const {
    Require(!uploaded, "guest memory ownership is frozen for GPU execution");
    Require(address != 0 && bytes != 0, "empty guest memory range");
    Require(bytes <= std::numeric_limits<std::uint64_t>::max() - address, "guest memory range overflow");
}

void GuestBufferMemory::addCopiedRange(const CopiedRange& range) {
    validate(range.begin, range.end - range.begin);
    Region region{range.begin, range.end, range.writable, {}, nullptr};
    region.origin = RegionOrigin::Copied;
    // Read-only ranges are read from live guest memory at Upload: the lease pins them and the guest
    // cannot write them, so that equals a snapshot taken now without the extra copy. Reserved heaps
    // are registered whole while the guest commits pages on demand: committed pages only.
    region.hostBacked = !range.writable;
    auto committed = GuestMemory::DescribeCommitted(range.begin, range.end - range.begin);
    if (!committed.whole) {
        region.sparse = true;
        region.backed = std::move(committed.ranges);
    }
    regions.push_back(std::move(region));
}

GuestBufferMemory::BaseOverlap GuestBufferMemory::baseOverlap(std::uint64_t begin, std::uint64_t end, const Region** owner) const {
    if (space == nullptr || space->base.empty()) return BaseOverlap::None;
    const auto& base = space->base;
    const auto found = std::upper_bound(base.begin(), base.end(), begin, [](std::uint64_t value, const Region& region) { return value < region.begin; });
    if (found != base.begin()) {
        const auto& previous = *std::prev(found);
        if (begin < previous.end) {
            if (end > previous.end) return BaseOverlap::Partial;
            if (owner != nullptr) *owner = &previous;
            return BaseOverlap::Inside;
        }
    }
    return found != base.end() && found->begin < end ? BaseOverlap::Partial : BaseOverlap::None;
}

void GuestBufferMemory::dissolveSpace(bool resolve) {
    Require(space != nullptr, "no address space to dissolve");
    std::vector<Region> merged;
    merged.reserve(space->base.size() + regions.size());
    if (prepared) {
        std::merge(space->base.begin(), space->base.end(), std::make_move_iterator(regions.begin()), std::make_move_iterator(regions.end()), std::back_inserter(merged), [](const Region& left, const Region& right) { return left.begin < right.begin; });
        std::uint64_t reached = 0;
        for (const auto& region : merged) {
            regionsOverlap = regionsOverlap || region.begin < reached;
            reached = std::max(reached, region.end);
        }
    } else {
        merged.assign(space->base.begin(), space->base.end());
        merged.insert(merged.end(), std::make_move_iterator(regions.begin()), std::make_move_iterator(regions.end()));
        regionsSorted = false;
    }
    if (resolve) {
        for (auto& region : merged) {
            if (region.direct == nullptr) continue;
            region.pending = true;
            region.writable = region.writable || WritesOverlap(region.begin, static_cast<std::size_t>(region.end - region.begin));
        }
    }
    lease = space->lease;
    importsEpoch = space->importsEpoch;
    regions = std::move(merged);
    space.reset();
}

const GuestBufferMemory::Region* GuestBufferMemory::owner(std::uint64_t address, std::uint64_t end) const {
    const auto candidate = [address, end](const std::vector<Region>& list, bool overlapping) -> const Region* {
        const auto found = std::upper_bound(list.begin(), list.end(), address, [](std::uint64_t value, const Region& region) { return value < region.begin; });
        if (found == list.begin()) return nullptr;
        if (overlapping) {
            const Region* fallback = nullptr;
            for (auto it = found; it != list.begin();) {
                --it;
                if (end <= it->end) {
                    if (it->overlay) return &*it;
                    if (fallback == nullptr) fallback = &*it;
                }
            }
            if (fallback != nullptr) return fallback;
        }
        return &*std::prev(found);
    };
    const auto* own = candidate(regions, regionsOverlap);
    const auto* shared = space != nullptr ? candidate(space->base, false) : nullptr;
    const auto holds = [end](const Region* region) { return region != nullptr && end <= region->end; };
    if (holds(own) != holds(shared)) return holds(own) ? own : shared;
    if (holds(own) && own->overlay) return own;
    if (own == nullptr || (shared != nullptr && shared->begin > own->begin)) return shared;
    return own;
}

namespace {

bool bdaStagingEnabled() {
    static const bool disabled = std::getenv("APS5_NO_BDA_STAGING") != nullptr;
    return !disabled;
}

template<typename Regions>
bool mirrorOverlaps(const Regions& base, std::uint64_t begin, std::uint64_t end) {
    auto found = std::upper_bound(base.begin(), base.end(), begin, [](std::uint64_t value, const auto& region) { return value < region.begin; });
    if (found != base.begin()) --found;
    for (; found != base.end() && found->begin < end; ++found) {
        if (found->end > begin && found->mirror != nullptr) return true;
    }
    return false;
}

bool mergedImportExceedsBudget(const Context& context, std::uint64_t mergedBytes) {
    if (context.hostImportAlignment == 0) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    const auto budget = effectiveBudget(context, state);
    if (budget == 0) return false;
    const auto pinned = pinnedTotal(state);
    const auto remaining = budget > pinned ? budget - pinned : 0;
    return mergedBytes > remaining;
}

template<typename Regions>
bool partialBaseOverlayable(const Context& context, const Regions& base, std::uint64_t begin, std::uint64_t end) {
    auto found = std::upper_bound(base.begin(), base.end(), begin, [](std::uint64_t value, const auto& region) { return value < region.begin; });
    if (found == base.begin()) return false;
    --found;
    if (found->end <= begin) return false;
    const auto mergedBegin = found->begin;
    auto mergedEnd = found->end;
    std::uint64_t covered = begin;
    for (; found != base.end() && covered < end; ++found) {
        if (found->begin > covered || found->direct == nullptr || found->mirror != nullptr || found->sparse) return false;
        covered = std::max(covered, found->end);
        mergedEnd = std::max(mergedEnd, found->end);
    }
    return covered >= end && mergedImportExceedsBudget(context, mergedEnd - mergedBegin);
}

}

void GuestBufferMemory::addDescriptorRegion(std::uint64_t address, std::size_t bytes, bool atomic, bool swept, bool readOnly, RegionOrigin origin) {
    validate(address, bytes);
    const auto begin = address & ~std::uint64_t{3};
    const auto end = begin == address ? address + bytes : (address + bytes + 3) & ~std::uint64_t{3};
    const Region* inside = nullptr;
    bool overlay = false;
    bool partialOverlay = false;
    switch (baseOverlap(begin, end, &inside)) {
        case BaseOverlap::Inside:
            if (!servesView(*inside, begin)) {
                dissolveSpace(false);
                break;
            }
            if (overlayCandidate(*inside, readOnly) && GuestMemory::DescribeCommitted(begin, static_cast<std::size_t>(end - begin)).whole) {
                overlay = true;
                break;
            }
            if (bdaStagingEnabled() && stagingAllowed) servedInsideBase.emplace_back(begin, end);
            return;
        case BaseOverlap::Partial:
            if (readOnly && !mirrorOverlaps(space->base, begin, end) && !WritesOverlap(begin, static_cast<std::size_t>(end - begin))) {
                readsOverBase.emplace_back(begin, end);
                break;
            }
            if (overlayStagingAvailable(readOnly) && partialBaseOverlayable(context, space->base, begin, end) && GuestMemory::DescribeCommitted(begin, static_cast<std::size_t>(end - begin)).whole) {
                overlay = true;
                partialOverlay = true;
                break;
            }
            Spaces().dissolvedOverlap.fetch_add(1, std::memory_order_relaxed);
            Spaces().dissolvedPartialView.fetch_add(1, std::memory_order_relaxed);
            dissolveSpace(false);
            break;
        case BaseOverlap::None:
            break;
    }
    // `writable` here means the bytes come from live guest memory (not a snapshot), whether or not
    // the shader stores to them; what is written back is decided by Writes() alone.
    Region region{begin, end, true, {}, nullptr};
    region.origin = origin;
    region.atomic = atomic;
    region.swept = swept;
    region.lastView = begin;
    region.overlay = overlay;
    region.partialOverlay = partialOverlay;
    auto committed = GuestMemory::DescribeCommitted(begin, static_cast<std::size_t>(end - begin));
    if (!committed.whole) {
        // A GPU heap bound whole while the guest commits its pages on demand, or a descriptor left
        region.sparse = true;
        region.sparseHeap = true;
        region.backed = std::move(committed.ranges);
    }
    regions.push_back(std::move(region));
    regionsSorted = false;
}

bool GuestBufferMemory::servesView(const Region& region, std::uint64_t view) {
    return region.mirror == nullptr || view + 4 <= region.mirror->base + region.mirror->bytes;
}

bool GuestBufferMemory::sparseHeapCandidate(const Region& region) {
    return region.sparseHeap && region.sparse && region.mirror == nullptr && region.direct == nullptr && (region.hostBacked || region.writable) && mirrorsEnabled() && sparseMirrorsEnabled();
}

ImportRun wholeReleasableRun(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    auto first = leasedIndexContaining(lease, begin);
    if (first == lease.size()) return {};
    auto low = lease[first]->allocationAddress;
    auto high = low + lease[first]->allocationBytes;
    const auto continues = [&](const GuestAllocations::Range& before, const GuestAllocations::Range& after) {
        if (continuesRun(before, after)) return true;
        if (!sameAccess(before, after)) return false;
        for (const auto* range : {&before, &after}) {
            const auto from = range->allocationAddress;
            const auto to = from + range->allocationBytes;
            if (from <= low && high <= to) {
                low = from;
                high = to;
            }
        }
        return low <= before.address && after.address + after.bytes <= high;
    };
    auto last = first;
    while (lease[last]->address + lease[last]->bytes < end) {
        if (last + 1 == lease.size() || !continues(*lease[last], *lease[last + 1])) return {};
        ++last;
    }
    if (first == last) return {};
    while (first > 0 && lease[first - 1]->releasable && continues(*lease[first - 1], *lease[first])) --first;
    while (last + 1 < lease.size() && lease[last + 1]->releasable && continues(*lease[last], *lease[last + 1])) ++last;
    ImportRun run;
    run.base = lease[first]->address;
    run.bytes = lease[last]->address + lease[last]->bytes - run.base;
    run.ranges.assign(lease.begin() + static_cast<std::ptrdiff_t>(first), lease.begin() + static_cast<std::ptrdiff_t>(last) + 1);
    return run;
}

std::shared_ptr<const GuestAllocations::Range> joinedHeapRange(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end, Pieces& spans) {
    const auto run = wholeReleasableRun(lease, begin, end);
    if (run.ranges.size() < 2 || std::any_of(run.ranges.begin(), run.ranges.end(), [](const auto& range) { return !range->releasable; })) return nullptr;
    for (const auto& range : run.ranges) {
        if (!spans.empty() && spans.back().second == range->address) spans.back().second += range->bytes;
        else spans.emplace_back(range->address, range->address + range->bytes);
    }
    if (spans.size() == 1) spans.clear();
    releaseExpiredJoinedHeaps();
    std::vector<std::shared_ptr<const GuestAllocations::Range>> superseded;
    std::shared_ptr<const GuestAllocations::Range> owner;
    {
        auto& joined = JoinedHeaps();
        std::lock_guard lock(joined.mutex);
        auto& entry = joined.entries[run.base];
        bool same = entry.range != nullptr && entry.members.size() == run.ranges.size();
        for (std::size_t index = 0; same && index < run.ranges.size(); ++index) same = sameRange(entry.members[index], run.ranges[index]);
        if (!same) {
            const auto& first = *run.ranges.front();
            entry.members.assign(run.ranges.begin(), run.ranges.end());
            entry.range = std::make_shared<const GuestAllocations::Range>(GuestAllocations::Range{run.base, static_cast<std::size_t>(run.bytes), first.readable, first.writable, first.allocationAddress, first.allocationBytes, true, first.gpu, first.backingSerial, first.gpuWritable});
            for (auto it = joined.entries.begin(); it != joined.entries.end();) {
                const auto& other = it->second.range;
                if (it->first == run.base || other == nullptr || other->address >= run.base + run.bytes || other->address + other->bytes <= run.base) {
                    ++it;
                    continue;
                }
                superseded.push_back(std::move(it->second.range));
                it = joined.entries.erase(it);
            }
        }
        owner = entry.range;
    }
    if (!superseded.empty()) {
        auto& state = Mirrors();
        std::lock_guard lock(state.mutex);
        ++state.version;
    }
    return owner;
}

bool GuestBufferMemory::bindSparseMirror(Region& region, const GuestAllocations::Lease& lease) {
    const auto backedEnd = region.backed.empty() ? region.begin : region.backed.back().second;
    const auto neededEnd = std::min(region.end, std::max(backedEnd, std::max(region.lastView, region.begin) + 4u));
    std::shared_ptr<const GuestAllocations::Range> owner;
    bool joined = false;
    Pieces spans;
    if (const auto* range = containingRange(lease, region.begin, neededEnd); range != nullptr) {
        if (!range->releasable) return false;
        owner = leasedRangeOwner(lease, range->address);
    } else {
        joined = true;
        owner = joinedHeapRange(lease, region.begin, neededEnd, spans);
        if (owner == nullptr) return false;
    }
    std::vector<RefreshBlock> blocks;
    std::shared_ptr<ImageMirror> mirror;
    static const bool traceBig = std::getenv("APS5_TRACE_BIGBUF") != nullptr;
    const auto rebuildsBefore = traceBig && joined ? MirrorCounters().rebuilds : 0;
    const auto began = std::chrono::steady_clock::now();
    try {
        const MirrorMakerScope maker(joined ? MirrorMaker::SparseJoined : MirrorMaker::SparseOwner);
        mirror = acquireMirror(context, owner, blocks, true, 0, 0, joined, spans);
    } catch (const std::runtime_error& error) {
        static std::atomic<int> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[gpu] %s; copying the sparse heap instead\n", error.what());
        return false;
    }
    if (traceBig && joined) {
        const auto milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        const bool rebuilt = MirrorCounters().rebuilds != rebuildsBefore;
        if (rebuilt || mirror == nullptr || milliseconds >= 1.0) std::fprintf(stderr, "[bigbuf] joined sparse heap 0x%llx+0x%llx in %zu piece(s): %s in %.1f ms\n", static_cast<unsigned long long>(owner->address), static_cast<unsigned long long>(owner->bytes), spans.empty() ? std::size_t{1} : spans.size(), mirror == nullptr ? "not mirrored" : rebuilt ? "mirror built" : "mirror reused", milliseconds);
    }
    if (mirror != nullptr && mirror->heap && !mirror->sparse) {
        std::vector<ImageMirror*> whole{mirror.get()};
        refreshHeapMirrors(whole, blocks);
    }
    compareBlocks(blocks);
    if (mirror == nullptr || !mirror->heap || region.begin < mirror->base || (region.begin - mirrorStart(*mirror)) % context.limits.minStorageBufferOffsetAlignment != 0) return false;
    region.mirror = std::move(mirror);
    if (!servesView(region, std::max(region.lastView, region.begin))) {
        region.mirror = nullptr;
        return false;
    }
    if (region.mirror->sparse) region.backed = clipPieces(region.mirror->committed, region.begin, region.end);
    else region.backed = clipPieces({{region.mirror->base, region.mirror->base + region.mirror->bytes}}, region.begin, region.end);
    region.snapshot.clear();
    std::lock_guard lock(Mirrors().mutex);
    ++Mirrors().sparseBinds;
    return true;
}

void GuestBufferMemory::AddWritable(std::uint64_t address, std::size_t bytes, bool atomic, bool swept) {
    if (space != nullptr && std::any_of(readsOverBase.begin(), readsOverBase.end(), [&](const auto& range) { return address < range.second && range.first < address + bytes; })) {
        Spaces().dissolvedOverlap.fetch_add(1, std::memory_order_relaxed);
        Spaces().dissolvedWriteOverRead.fetch_add(1, std::memory_order_relaxed);
        dissolveSpace(false);
    }
    addDescriptorRegion(address, bytes, atomic, swept, false, RegionOrigin::Written);
    writes.emplace_back(address, address + bytes);
}

void GuestBufferMemory::AddReadable(std::uint64_t address, std::size_t bytes, bool bindless) {
    // Not in `writes`: no reference copy (copyRegion), no write-back, no pending-write note, no
    // direct-write mark, and UploadPrepare copies it without the device lock. A written descriptor
    // overlapping the range still covers it through its own Writes() entry.
    addDescriptorRegion(address, bytes, false, false, true, bindless ? RegionOrigin::Bindless : RegionOrigin::Read);
    reads.emplace_back(address, address + bytes);
}

bool GuestBufferMemory::SpaceOnly() const {
    return space != nullptr && lease.empty() && regions.empty() && space->sparseMirrors.empty() && space->copied.empty() && shadowOverlays.empty();
}

const char* GuestRangeCover(std::uint64_t begin, std::uint64_t end) {
    if (end <= begin) return "neither";
    {
        auto& state = Imports();
        std::unique_lock lock(state.mutex, std::try_to_lock);
        if (!lock.owns_lock()) return "busy";
        if (peekImport(state, begin, end) != nullptr) return "live import";
        if (peekImport(state, begin, begin + 1) != nullptr || peekImport(state, end - 1, end) != nullptr) return "partly a live import";
    }
    auto& mirrors = Mirrors();
    std::unique_lock lock(mirrors.mutex, std::try_to_lock);
    if (!lock.owns_lock()) return "busy";
    auto at = mirrors.entries.upper_bound(begin);
    if (at != mirrors.entries.begin()) --at;
    for (; at != mirrors.entries.end() && at->first < end; ++at) {
        const auto& mirror = *at->second;
        if (mirror.base + mirror.bytes <= begin) continue;
        const bool whole = mirror.base <= begin && end <= mirror.base + mirror.bytes;
        if (mirror.heap) return whole ? "heap mirror" : "partly a heap mirror";
        if (whole) return "mirror";
    }
    return "neither";
}

// APS5_PROFILE_DRAW trace: the guest range behind a range a space copies per build, and every
// record that kept it from an import and from a mirror. Looked up as it prints, so a record may be
// newer than the build that copied the range; a stuck range keeps the same answer.
std::string GuestBufferMemory::CopiedRangeWhy(std::uint64_t begin, std::uint64_t end) const {
    std::string text;
    char part[256];
    const GuestAllocations::Range* guest = nullptr;
    if (space != nullptr) {
        const auto index = leasedIndexContaining(space->lease, begin);
        if (index != space->lease.size()) guest = space->lease[index].get();
    }
    if (guest == nullptr) {
        text = "guest range: none holds the start";
    } else {
        std::snprintf(part, sizeof(part), "guest range 0x%llx+0x%llx (cpu %s%s, gpu %s%s, %s, allocation 0x%llx+0x%llx)", static_cast<unsigned long long>(guest->address), static_cast<unsigned long long>(guest->bytes), guest->readable ? "r" : "-", guest->writable ? "w" : "-", guest->gpu ? "r" : "-", guest->gpuWritable ? "w" : "-", guest->releasable ? "releasable, so mirrored as a heap" : "not releasable, so mirrored as an image", static_cast<unsigned long long>(guest->allocationAddress), static_cast<unsigned long long>(guest->allocationBytes));
        text = part;
    }
    const auto bytes = static_cast<std::size_t>(end - begin);
    constexpr std::uint64_t page = 65536;
    std::snprintf(part, sizeof(part), "; start %s, size %s to 64 KiB", begin % page == 0 ? "aligned" : "not aligned", (end - begin) % page == 0 ? "aligned" : "not aligned");
    text += part;
    // Import records that overlap the range.
    {
        auto& state = Imports();
        std::unique_lock lock(state.mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            text += "; import records: busy";
        } else {
            const auto overlaps = [&](std::uint64_t first, std::uint64_t size) { return first < end && begin < first + size; };
            std::string records;
            const auto note = [&](const char* name, std::uint64_t first, std::uint64_t size) {
                std::snprintf(part, sizeof(part), "%s%s 0x%llx+0x%llx", records.empty() ? "" : ", ", name, static_cast<unsigned long long>(first), static_cast<unsigned long long>(size));
                records += part;
            };
            for (const auto& [base, failure] : state.failed) if (overlaps(failure.base, failure.bytes)) note("failed import", failure.base, failure.bytes);
            for (const auto& [base, failure] : state.failedJoins) if (overlaps(failure.base, failure.bytes)) note("failed join", failure.base, failure.bytes);
            for (const auto& [key, failure] : state.failedBlocks) if (overlaps(key.first, key.second)) note("failed block", key.first, key.second);
            for (const auto& [key, refusal] : state.refusals) if (overlaps(key.first, key.second)) note("budget refusal", key.first, key.second);
            for (const auto& [key, refusal] : state.evictingRefusals) if (overlaps(key.first, key.second)) note("evicting refusal", key.first, key.second);
            for (const auto& [key, refusal] : state.gateRefusals) if (overlaps(key.first, key.second)) note("gate refusal", key.first, key.second);
            if (const auto limit = importMaxBytes.load(std::memory_order_relaxed); limit != 0 && end - begin > limit) note("over APS5 import size limit", begin, end - begin);
            text += "; import records: ";
            text += records.empty() ? "none" : records;
        }
    }
    // The checks acquireMirror makes, in its order.
    const char* mirror = "no refusal now";
    bool failed = false;
    bool busy = false;
    {
        auto& state = Mirrors();
        std::unique_lock lock(state.mutex, std::try_to_lock);
        if (!lock.owns_lock()) busy = true;
        else failed = state.failed.contains(begin);
    }
    const bool heap = guest != nullptr && guest->releasable;
    const bool hostWritable = guest != nullptr && guest->HostWritable();
    const auto* pointer = reinterpret_cast<const void*>(begin);
    if (!mirrorsEnabled()) mirror = "mirrors off (APS5_NO_LEASE_MIRROR)";
    else if (WasEvicted(begin)) mirror = "evicted for the mirror budget";
    else if (busy) mirror = "busy";
    else if (failed) mirror = "mirror buffer creation failed";
    else if (heap && !GuestMemory::Accessible(pointer, bytes, false)) mirror = sparseMirrorsEnabled() ? "pages not all readable (sparse heap)" : "pages not all readable, sparse mirrors off";
    else if (heap && !GuestMemory::Watched(begin, bytes)) mirror = GuestMemory::WriteWatched() ? "heap not fully write-watched" : "write watch off";
    else if (!heap && !GuestMemory::Accessible(pointer, bytes, hostWritable)) mirror = hostWritable ? "image pages not host-writable" : "image pages not readable";
    text += "; mirror: ";
    text += mirror;
    std::snprintf(part, sizeof(part), "; host pages readable %d writable %d, write-watched %d", GuestMemory::Accessible(pointer, bytes, false) ? 1 : 0, GuestMemory::Accessible(pointer, bytes, true) ? 1 : 0, GuestMemory::Watched(begin, bytes) ? 1 : 0);
    text += part;
    return text;
}

void GuestBufferMemory::TraceSpaceBlockers() const {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile || space == nullptr) return;
    // Detail lines are capped per 10 s window, and the window's dedupe set starts empty, so the
    // ranges of the steady state print however busy startup was.
    static std::mutex mutex;
    static std::uint64_t lastSpace = 0;
    static std::size_t spacesPrinted = 0;
    static std::set<std::tuple<std::uint64_t, std::uint64_t, std::string_view>> seenRegions;
    static std::set<std::pair<std::uint64_t, std::uint64_t>> seenCopied;
    constexpr std::size_t CopiedPerWindow = 8;
    constexpr std::size_t SpacesPerWindow = 4;
    constexpr std::size_t RegionsPerWindow = 6;
    const auto regionKind = [](const Region& region) -> std::string_view {
        if (region.mirror != nullptr) return "mirror";
        if (region.direct != nullptr) return "import";
        if (region.sparse) return "sparse copy";
        if (region.hostBacked) return "copy of an imported allocation";
        if (!region.snapshot.empty()) return "snapshot";
        return region.buffer != nullptr ? "prepared buffer" : "copy";
    };
    // Why each build left the space, by the first SpaceOnly check it fails, over 10 s.
    struct Reasons {
        std::uint64_t builds = 0;
        std::uint64_t lease = 0;
        std::uint64_t ownRegions = 0;
        std::uint64_t sparseMirrors = 0;
        std::uint64_t spaceCopies = 0;
        std::map<std::string_view, std::pair<std::uint64_t, std::uint64_t>> kinds;
        std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    };
    static Reasons reasons;
    std::lock_guard lock(mutex);
    ++reasons.builds;
    if (!lease.empty()) ++reasons.lease;
    else if (!regions.empty()) ++reasons.ownRegions;
    else if (!space->sparseMirrors.empty()) ++reasons.sparseMirrors;
    else if (!space->copied.empty()) ++reasons.spaceCopies;
    for (const auto& region : regions) {
        auto& [count, bytes] = reasons.kinds[regionKind(region)];
        ++count;
        bytes += region.end - region.begin;
    }
    if (const auto now = std::chrono::steady_clock::now(); now - reasons.since >= std::chrono::seconds(10)) {
        std::string kinds;
        for (const auto& [kind, tally] : reasons.kinds) {
            char part[96];
            std::snprintf(part, sizeof(part), "%s%.*s %llu (%.1f MiB)", kinds.empty() ? "" : ", ", static_cast<int>(kind.size()), kind.data(), static_cast<unsigned long long>(tally.first), tally.second / 1048576.0);
            kinds += part;
        }
        std::fprintf(stderr, "[space-blocker] 10 s: %llu read-only address builds off the shared space; first reason: held lease %llu, own build regions %llu, sparse mirrors %llu, space copies %llu; own build regions by kind: %s\n", static_cast<unsigned long long>(reasons.builds), static_cast<unsigned long long>(reasons.lease), static_cast<unsigned long long>(reasons.ownRegions), static_cast<unsigned long long>(reasons.sparseMirrors), static_cast<unsigned long long>(reasons.spaceCopies), kinds.empty() ? "none" : kinds.c_str());
        reasons = Reasons{};
        reasons.since = now;
        seenRegions.clear();
        seenCopied.clear();
        spacesPrinted = 0;
    }
    if (space->serial != lastSpace && spacesPrinted < SpacesPerWindow) {
        lastSpace = space->serial;
        ++spacesPrinted;
        std::uint64_t copiedBytes = 0;
        std::size_t coveredNow = 0;
        for (const auto& range : space->copied) {
            copiedBytes += range.end - range.begin;
            if (std::string_view(GuestRangeCover(range.begin, range.end)) == "live import") ++coveredNow;
        }
        std::string text;
        for (std::size_t at = 0; at < space->copied.size() && at < 8; ++at) {
            const auto& range = space->copied[at];
            char line[128];
            std::snprintf(line, sizeof(line), " 0x%llx+0x%llx%s (now: %s)", static_cast<unsigned long long>(range.begin), static_cast<unsigned long long>(range.end - range.begin), range.writable ? " w" : "", GuestRangeCover(range.begin, range.end));
            text += line;
        }
        std::fprintf(stderr, "[space-blocker] space %llu: copied per build %zu ranges %.2f MiB (%zu now a live import), sparse mirrors %zu, base regions %zu, held lease %zu;%s\n", static_cast<unsigned long long>(space->serial), space->copied.size(), copiedBytes / 1048576.0, coveredNow, space->sparseMirrors.size(), space->base.size(), lease.size(), text.c_str());
        // Why each copied range is neither imported nor mirrored, once per range per window.
        for (const auto& range : space->copied) {
            if (seenCopied.size() >= CopiedPerWindow) break;
            if (!seenCopied.insert({range.begin, range.end}).second) continue;
            std::fprintf(stderr, "[space-blocker] copied 0x%llx+0x%llx: %s\n", static_cast<unsigned long long>(range.begin), static_cast<unsigned long long>(range.end - range.begin), CopiedRangeWhy(range.begin, range.end).c_str());
        }
    }
    for (const auto& region : regions) {
        if (seenRegions.size() >= RegionsPerWindow) break;
        const auto kind = regionKind(region);
        if (!seenRegions.insert({region.begin, region.end - region.begin, kind}).second) continue;
        std::fprintf(stderr, "[space-blocker] build region 0x%llx+0x%llx in space %llu: %.*s%s (now: %s)\n", static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(region.end - region.begin), static_cast<unsigned long long>(space->serial), static_cast<int>(kind.size()), kind.data(), region.writable ? ", writable" : "", GuestRangeCover(region.begin, region.end));
    }
}

bool GuestBufferMemory::SpaceHeld() const {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::SpaceHeld");
    return space != nullptr;
}

void GuestBufferMemory::HoldSpaceThrough(std::uint64_t recorder, std::uint64_t serial) {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::HoldSpaceThrough");
    if (space == nullptr) return;
    spaceHeldBy = recorder;
    spaceHeldThrough = serial;
}

bool GuestBufferMemory::ReleaseCompletedSpace(std::uint64_t recorder, std::uint64_t completedThrough) {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::ReleaseCompletedSpace");
    if (space == nullptr || spaceHeldThrough == 0) return false;
    if (spaceHeldBy == recorder ? spaceHeldThrough > completedThrough : Recorder::Alive(spaceHeldBy)) return false;
    static_cast<void>(ReleaseSpace());
    return true;
}

static std::uint64_t NextHostImportSerial();

namespace {

std::uint64_t importSerialLocked(const HostImport& import) {
    if (import.serial == 0) import.serial = NextHostImportSerial();
    return import.serial;
}

}

void GuestBufferMemory::noteSpaceOwners() {
    spaceOwnersNoted = true;
    spaceOwnersUsable = false;
    spaceOwners.clear();
    if (space == nullptr || !lease.empty() || !regions.empty() || !writes.empty()) return;
    const auto& base = space->base;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (space->importsEpoch != state.epoch) return;
    for (const auto& [begin, end] : reads) {
        const auto found = std::upper_bound(base.begin(), base.end(), begin, [](std::uint64_t value, const Region& region) { return value < region.begin; });
        if (found == base.begin()) return;
        const auto& region = *std::prev(found);
        if (end > region.end) return;
        if (std::any_of(spaceOwners.begin(), spaceOwners.end(), [&](const SpaceOwner& owner) { return owner.begin == region.begin; })) continue;
        if (region.direct == nullptr && region.mirror == nullptr) return;
        spaceOwners.push_back({region.begin, region.end, region.bufferEnd, region.direct != nullptr ? importSerialLocked(*region.direct) : 0, region.mirror, region.buffer, region.writable, region.runCut, region.sparse, region.hostBacked});
    }
    spaceOwnersUsable = true;
}

std::shared_ptr<const void> GuestBufferMemory::ReleaseSpace() {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::ReleaseSpace");
    mirrorPublishes.clear();
    if (space == nullptr) return {};
    if (!spaceOwnersNoted) noteSpaceOwners();
    spaceHeldThrough = 0;
    spaceHeldBy = 0;
    releasedSpace = space;
    return std::move(space);
}

void GuestBufferMemory::ensureRetention() {
    if (retention == nullptr) retention = std::make_unique<RetainedAddressSpace>();
}

void GuestBufferMemory::ReleaseRetainedSpaces(std::uint64_t recorder, std::uint64_t completedThrough) {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::ReleaseRetainedSpaces");
    if (retainedSpaces.load(std::memory_order_acquire) == nullptr) return;
    pruneRetained([&](const RetainedAddressSpace& node) { return node.recorder == recorder ? node.serial <= completedThrough : !Recorder::Alive(node.recorder); });
}

void ClearRetainedSpaces(VkDevice device) {
    pruneRetained([device](const RetainedAddressSpace& node) { return node.device == device; });
}

void ClearUploadCopies(VkDevice device) {
    auto& copies = UploadCopyCache();
    std::lock_guard lock(copies.mutex);
    if (copies.device == device) resetUploadCache(copies, VK_NULL_HANDLE);
}

std::size_t RetainedSpaceCount() {
    std::size_t count = 0;
    pruneRetained([&count](const RetainedAddressSpace&) {
        ++count;
        return false;
    });
    return count;
}

namespace {

bool epochMirrors() {
    return DrawPipelineEnabled();
}

void noteEpochMirrors(bool reused, const GuestBufferMemory::AddressSpace& space) {
    static std::atomic<std::uint64_t> reuses{0}, refreshes{0}, compared{0}, differing{0};
    static const bool verify = std::getenv("APS5_VERIFY_DRAW_PIPELINE") != nullptr;
    if (reused && verify && reuses.load(std::memory_order_relaxed) % 64u == 0u) {
        for (const auto index : space.writableMirrors) {
            const auto& region = space.base[index];
            const auto& mirror = *region.mirror;
            if (!mirror.writable || mirror.heap || mirror.shadow.empty()) continue;
            constexpr std::uint64_t block = 65536;
            for (auto at = region.begin; at < region.end;) {
                const auto next = std::min(region.end, (at / block + 1) * block);
                const auto offset = static_cast<std::size_t>(at - mirror.base);
                compared.fetch_add(1, std::memory_order_relaxed);
                if (std::memcmp(mirror.shadow.data() + offset, reinterpret_cast<const void*>(at), static_cast<std::size_t>(next - at)) != 0) differing.fetch_add(1, std::memory_order_relaxed);
                at = next;
            }
        }
    }
    const auto count = (reused ? reuses : refreshes).fetch_add(1, std::memory_order_relaxed) + 1u;
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!verify && !profile) return;
    const bool report = count % 65536u == 0u || (count & (count - 1u)) == 0u;
    if (report) {
        AgcDriver::ProfilePrint_nid_no_patch("[epoch-mirrors] address space uses: %llu reused the epoch's refresh, %llu refreshed; verify: %llu blocks compared, %llu differ\n",
                     static_cast<unsigned long long>(reuses.load()), static_cast<unsigned long long>(refreshes.load()), static_cast<unsigned long long>(compared.load()), static_cast<unsigned long long>(differing.load()));
    }
}

}

bool GuestBufferMemory::RetakeSpace() {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::RetakeSpace");
    const SpaceUseScope spaceUseScope;
    if (space != nullptr) return true;
    ensureRetention();
    auto kept = releasedSpace.lock();
    if (kept == nullptr) return false;
    auto current = Spaces().current.load();
    if (current != kept) return false;
    return takeSpace(std::move(current));
}

bool GuestBufferMemory::RebaseSpace() {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::RebaseSpace");
    if (space != nullptr || !spaceOwnersUsable || !lease.empty() || !regions.empty() || !writes.empty()) return false;
    ensureRetention();
    auto current = Spaces().current.load();
    if (current == nullptr || current == releasedSpace.lock() || !current->sparseMirrors.empty() || !current->copied.empty()) return false;
    const auto& base = current->base;
    {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (current->importsEpoch != state.epoch) return false;
        for (const auto& owner : spaceOwners) {
            const auto found = std::upper_bound(base.begin(), base.end(), owner.begin, [](std::uint64_t value, const Region& region) { return value < region.begin; });
            if (found == base.begin()) return false;
            const auto& region = *std::prev(found);
            if (region.begin != owner.begin || region.end != owner.end || region.bufferEnd != owner.bufferEnd || region.writable != owner.writable || region.runCut != owner.runCut || region.sparse != owner.sparse || region.hostBacked != owner.hostBacked) return false;
            if ((region.direct != nullptr ? importSerialLocked(*region.direct) : 0) != owner.directSerial) return false;
            if (region.mirror != owner.mirror.lock() || region.buffer != owner.buffer.lock()) return false;
        }
    }
    if (!takeSpace(std::move(current))) return false;
    tableSerial = 0;
    tableRanges.reset();
    tableFilled = false;
    return true;
}

void GuestBufferMemory::AbandonSpace() {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::AbandonSpace");
    static_cast<void>(ReleaseSpace());
    releasedSpace.reset();
    spaceOwnersNoted = true;
    spaceOwnersUsable = false;
    spaceOwners.clear();
}

bool GuestBufferMemory::takeSpace(std::shared_ptr<const AddressSpace> current) {
    auto& spaces = Spaces();
    const auto generation = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (current->device != context.device || current->generation != generation || current->importsEpoch != state.epoch) return false;
        if (heapMirrorRetryOn() && !current->heapMirrors.empty()) {
            ++state.heapBuilds;
            const bool due = state.heapOwedBytes == 0 ? state.heapBuilds - state.heapTriedAt >= HeapRetryBuilds : state.heapBuilds - state.heapOwedAt >= HeapRetryBuilds || (!state.heapOwedFired && pinnedTotal(state) + state.heapOwedBytes <= effectiveBudget(context, state));
            if (due) {
                spaces.heapRetryRetakes.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }
        importFloor = state.useCounter + 1;
        stampSpaceUse(state, *current);
    }
    spaces.hits.fetch_add(1, std::memory_order_relaxed);
    space = std::move(current);
    StoreDepthExpandWrites(context);
    completeSpaceWrites();
    for (const auto& [begin, end] : reads) StorageTexture::FlushPending(begin, static_cast<std::size_t>(end - begin), nullptr, "imported buffer region");
    // Kept for the refresh: a preparation or a heap run's sync may wait with the GPU mutex released
    // (APS5_NO_UNLOCKED_REFRESH_SYNC unset), and the space must outlive that wait whatever happens to `space`.
    const auto pinned = space;
    if (!space->base.empty()) {
        const auto begin = space->base.front().begin;
        StorageTexture::PublishShadowsOnly(begin, static_cast<std::size_t>(space->base.back().end - begin), PublishScope::Whole, "address-based heaps");
    }
    std::vector<RefreshBlock> blocks;
    EpochCompares epochCompares;
    const auto epoch = GuestMemory::CollectEpoch();
    const auto proof = GuestMemory::ProofSerial();
    const bool reuse = epochMirrors() && epoch != 0 && space->refreshedEpoch.load(std::memory_order_relaxed) == epoch && space->refreshedProof.load(std::memory_order_relaxed) == proof;
    if (reuse) {
        noteEpochMirrors(true, *space);
    } else {
        // As a build's space hit: the epoch memo and the space memo (APS5_NO_SPACE_REFRESH_MEMO unset) serve
        // what they can.
        const auto memoMark = spaceRefreshMemo() ? takeSpaceMark() : SpaceMark{};
        prepareSpaceMirrors(*space, blocks, epochCompares, memoMark.epoch != 0 ? &memoMark : nullptr);
        if (epochMirrors()) noteEpochMirrors(false, *space);
    }
    mirrorPublishes.clear();
    struct PublishingScope {
        explicit PublishingScope(std::vector<MirrorPublishEntry>& entries) { publishing = &entries; }
        ~PublishingScope() { publishing = nullptr; }
    };
    const PublishingScope publishingScope(mirrorPublishes);
    std::vector<std::pair<std::size_t, std::uint64_t>> checked;
    checked = refreshSpaceHeapRuns(*space, blocks, HeapRefreshCaller::Retake);
    compareBlocks(blocks);
    stampEpochCompares(epochCompares);
    for (const auto& [run, collected] : checked) space->verified[run].store(collected, std::memory_order_relaxed);
    if (!reuse && epoch != 0) {
        space->refreshedEpoch.store(epoch, std::memory_order_relaxed);
        space->refreshedProof.store(proof, std::memory_order_relaxed);
    }
    {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (space->importsEpoch != state.epoch) {
            releasedSpace = space;
            space.reset();
            mirrorPublishes.clear();
            return false;
        }
    }
    if (mirrorsEnabled()) reportMirrors();
    return true;
}

SnapshotService GuestBufferMemory::SnapshotsServedInPlace(std::span<const GuestMemorySnapshot> snapshots) const {
    if (space == nullptr) return SnapshotService::Outside;
    for (const auto& snapshot : snapshots) {
        const Region* owner = nullptr;
        const auto overlap = baseOverlap(snapshot.address, snapshot.address + snapshot.bytes.size(), &owner);
        if (overlap == BaseOverlap::Partial) return SnapshotService::Partial;
        if (overlap != BaseOverlap::Inside || owner == nullptr) return SnapshotService::Outside;
        if (!(owner->writable || owner->hostBacked || owner->mirror != nullptr)) return SnapshotService::Outside;
        if (AnyShadowedOverlaps(snapshot.address, snapshot.bytes.size())) return SnapshotService::Changed;
        if (std::memcmp(reinterpret_cast<const void*>(snapshot.address), snapshot.bytes.data(), snapshot.bytes.size()) != 0) return SnapshotService::Changed;
    }
    return SnapshotService::Served;
}

void GuestBufferMemory::AddSnapshot(const GuestMemorySnapshot& snapshot) {
    validate(snapshot.address, snapshot.bytes.size());
    const auto end = snapshot.address + snapshot.bytes.size();
    // A snapshot inside a region needs no copy: the region's bytes serve it (they are checked to
    // agree). Right after AcquireRegistered the regions are sorted and non-overlapping (registered
    // ranges), so the one that can contain the snapshot is found by search rather than by scanning
    // the ~1200 of an address-based build for each captured region.
    const Region* owner = nullptr;
    if (baseOverlap(snapshot.address, end, &owner) == BaseOverlap::Partial) {
        Spaces().dissolvedOverlap.fetch_add(1, std::memory_order_relaxed);
        Spaces().dissolvedPartialSnapshot.fetch_add(1, std::memory_order_relaxed);
        dissolveSpace(false);
    }
    if (owner == nullptr && regionsSorted) {
        const auto found = std::upper_bound(regions.begin(), regions.end(), snapshot.address, [](std::uint64_t value, const Region& region) { return value < region.begin; });
        if (found != regions.begin() && end <= std::prev(found)->end) owner = &*std::prev(found);
    } else if (owner == nullptr) {
        for (const auto& region : regions) {
            if (region.begin <= snapshot.address && end <= region.end) {
                owner = &region;
                break;
            }
        }
    }
    if (owner != nullptr) {
        // A region read live (an import or mirror bound in place, a copy of live bytes) serves the
        // GPU whatever the snapshot holds: the compare only checked that the capture (made before
        // the device lock) still agreed with memory the guest, or a dispatch writing a descriptor
        // range around the captured words, may since have changed, and a difference failed the
        // whole dispatch where hardware would have run with the bytes in memory. A snapshot-backed
        // region uploads its own snapshot, so two snapshots of one range must agree. The live
        // compare reads the pages directly (no flush hook), so it costs no sync, only the memcmp;
        // it stays on because it is the one check that the words the recompiler baked into
        // descriptors and specialization still equal what the GPU reads. APS5_NO_SNAPSHOT_CHECK=1
        // skips the compare of live-backed regions (the region serves the GPU whatever the snapshot
        // held; only the diagnostic is lost).
        static const bool checkLive = std::getenv("APS5_NO_SNAPSHOT_CHECK") == nullptr;
        static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
        const bool live = owner->writable || owner->hostBacked || owner->mirror != nullptr;
        // A live region over a unit shadow's fresh results reads the import's stale bytes here
        // (the publish happens when the region is bound, under the device lock): not compared.
        if (live && (!checkLive || snapshot.compared || AnyShadowedOverlaps(snapshot.address, snapshot.bytes.size()))) {
            if (profile) Snapshots().skipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const auto offset = static_cast<std::size_t>(snapshot.address - owner->begin);
        const auto* source = live ? reinterpret_cast<const std::byte*>(snapshot.address) : owner->snapshot.data() + offset;
        if (std::memcmp(source, snapshot.bytes.data(), snapshot.bytes.size()) != 0) {
            std::size_t first = 0;
            while (first < snapshot.bytes.size() && source[first] == snapshot.bytes[first]) ++first;
            char text[256];
            std::snprintf(text, sizeof(text), "guest snapshot differs from registered memory: snapshot 0x%llx+0x%zx (%s region 0x%llx+0x%llx%s%s%s) differs first at +0x%zx", static_cast<unsigned long long>(snapshot.address), snapshot.bytes.size(), live ? "live" : "snapshot-backed", static_cast<unsigned long long>(owner->begin), static_cast<unsigned long long>(owner->end - owner->begin), owner->writable ? ", writable" : "", owner->hostBacked ? ", host-backed" : "", owner->mirror != nullptr ? ", mirrored" : "", first);
            static const bool fatal = std::getenv("APS5_SNAPSHOT_CHECK_FATAL") != nullptr;
            if (!live || fatal) throw std::runtime_error(text);
            static AgcDriver::Mutex reportMutex;
            static auto lastReport = std::chrono::steady_clock::now() - std::chrono::seconds(60);
            std::lock_guard lock(reportMutex);
            const auto mismatches = Snapshots().mismatched.fetch_add(1, std::memory_order_relaxed) + 1;
            const auto now = std::chrono::steady_clock::now();
            if (now - lastReport >= std::chrono::seconds(10)) {
                lastReport = now;
                std::fprintf(stderr, "[gpu] %s; the live region serves the GPU (%llu mismatches so far; APS5_SNAPSHOT_CHECK_FATAL=1 fails the dispatch instead)\n", text, static_cast<unsigned long long>(mismatches));
            }
            return;
        }
        if (profile) Snapshots().checked.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    regions.push_back({snapshot.address, end, false, {snapshot.bytes.begin(), snapshot.bytes.end()}, nullptr});
    regions.back().origin = RegionOrigin::Snapshot;
    regionsSorted = false;
}

void GuestBufferMemory::Upload(bool addressable) {
    UploadPrepare(addressable);
    UploadFinish(addressable);
}

namespace {

// APS5_PROFILE_DRAW: sub-phase totals of the uploads in microseconds, reported every 2000 uploads
// ([buffers] line); atomic because the prepare stage of several builds runs at once.
std::atomic<std::uint64_t> importUs{0};
std::atomic<std::uint64_t> allocateUs{0};
std::atomic<std::uint64_t> readUs{0};
std::atomic<std::uint64_t> uploadsProfiled{0};

struct UploadSplit {
    enum : std::size_t {
        PrepareMirrorsNs,
        PrepareImportsNs,
        LockWaitNs,
        FindNs,
        CreateNs,
        SparseHeapNs,
        PlacementNs,
        FlushDirectNs,
        FlushCopiedNs,
        OpenBatchNs,
        LoopOtherNs,
        SkippedNs,
        DepthWritesNs,
        HeapPublishNs,
        RecordCopiesNs,
        PublishNs,
        HeapReferencesNs,
        ResidentFlushNs,
        LeaseNs,
        CpuWritesNs,
        PreFlushesNs,
        RefreshJoinsNs,
        SpaceCheckNs,
        CreateCalls,
        CreatedImports,
        SparseHeapRegions,
        SparseHeapImports,
        DirectFlushes,
        CopiedFlushes,
        OpenBatches,
        Leases,
        PreRefreshes,
        PreJoins,
        PreJoinedImports,
        Regions,
        PendingRegions,
        UploadsNoRegions,
        UploadsUnder16,
        UploadsUnder256,
        UploadsUnder4096,
        UploadsFrom4096,
        Count
    };
};

std::array<std::atomic<std::uint64_t>, UploadSplit::Count> uploadSplit{};
std::atomic<std::uint64_t> uploadRegionsMax{0};

std::uint64_t microsecondsSince(std::chrono::steady_clock::time_point start) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
}

std::uint64_t nanosecondsSince(std::chrono::steady_clock::time_point start) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

std::uint64_t processPageFaults() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    return K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) ? counters.PageFaultCount : 0;
#else
    rusage usage{};
    return getrusage(RUSAGE_SELF, &usage) == 0 ? static_cast<std::uint64_t>(usage.ru_minflt + usage.ru_majflt) : 0;
#endif
}

struct BigReadMark {
    BigReadMark() {
        GuestWriteWatch::GuestWriteWatchReadTrapOpens_nid_postfix(&faultOpened, &spanOpened);
    }

    std::chrono::steady_clock::time_point at = std::chrono::steady_clock::now();
    std::uint64_t pageFaults = processPageFaults();
    std::uint64_t faultOpened = 0;
    std::uint64_t spanOpened = 0;
};

class PhaseClock {
public:
    PhaseClock(bool on, std::chrono::steady_clock::time_point start) : on(on), last(start) {}

    void Charge(std::uint64_t& ns) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        ns += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - last).count());
        last = now;
    }

    void Restart(std::chrono::steady_clock::time_point start) {
        last = start;
    }

private:
    bool on;
    std::chrono::steady_clock::time_point last;
};

double splitMs(std::size_t index) {
    return uploadSplit[index].load(std::memory_order_relaxed) / 1e6;
}

unsigned long long splitCount(std::size_t index) {
    return static_cast<unsigned long long>(uploadSplit[index].load(std::memory_order_relaxed));
}

// GPU-side copies. A descriptor sub-range inside a host import whose offset is not a multiple of
// minStorageBufferOffsetAlignment cannot be bound in place; ~31000 of them per run (about 34 bytes
// each) were copied through the CPU, and every such read went through the flush hook and waited
// for the producer batch ([hooksync] 'buffer-upload'). Instead the copy is a vkCmdCopyBuffer from
// the import into the region's buffer, recorded into the open batch after the producer, and the
// written sub-ranges are copied back into the import by the GPU (RecordCopyBacks), so neither
// direction touches guest memory from the CPU. APS5_CPU_COPIES=1 copies on the CPU as before;
// APS5_GPU_COPY_MAX_KIB (default 1024) bounds the region size the GPU copies (larger ones and
// regions outside imports keep the CPU path).
bool gpuCopiesEnabled() {
    static const bool disabled = std::getenv("APS5_CPU_COPIES") != nullptr;
    return !disabled;
}

bool joinStraddleEnabled() {
    static const bool disabled = std::getenv("APS5_NO_JOIN_STRADDLE") != nullptr;
    return !disabled;
}

std::uint64_t gpuCopyLimit() {
    static const std::uint64_t limit = [] {
        const char* value = std::getenv("APS5_GPU_COPY_MAX_KIB");
        return (value != nullptr ? std::strtoull(value, nullptr, 10) : 1024ull) << 10u;
    }();
    return limit;
}

bool changedCopyBacks(const Context& context) {
    static const bool disabled = std::getenv("APS5_NO_CHANGED_COPY_BACK") != nullptr;
    return !disabled && (context.pushDescriptors || context.bufferDeviceAddress);
}

bool addressedChangedCopyBacks(const Context& context) {
    return changedCopyBacks(context) && !context.pushDescriptors;
}

VkBufferUsageFlags gpuCopyUsage(const Context& context, bool addressable) {
    return VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | (addressable || addressedChangedCopyBacks(context) ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
}

// Device-local staging. A written V# element bound in place makes the shader store into host
// memory over PCIe: the froxel culling kernel's ~248K scattered 4-byte stores took 2.8 ms per
// dispatch and the histogram kernels' ~60K atomics on a 1 KB bin table 1.4 ms, on a GPU that is
// otherwise idle. Instead an element the recompiler marks written (DescriptorBinding::bufferWritten,
// within a size window) or atomic (bufferAtomic, up to its own cap) that lies inside a host import
// takes the gpuCopy path above with a DEVICE_LOCAL buffer: copied in from the import before the
// work (never skipped for a write-only element: the copy-back is the whole written range, so every
// byte the shader leaves alone must hold the import's bytes), bound in the import's place, and
// copied back by RecordCopyBacks after the work, with the pending-write note and the direct-write
// marks of an in-place write. Only builds whose every use records the work and calls
// RecordCopyBacks take it (dispatches and recorded draws without BDA page tables, see
// AllowDeviceStaging; a synchronous draw would store the staging bytes from the CPU, which a
// device-local buffer cannot serve, so a draw that ends up synchronous is rebuilt unstaged).
// APS5_NO_DRAW_STAGING=1 keeps draws' elements in place. In an address-based build
// a written element inside one direct import region of the space becomes an overlay region
// (resolveOverlays), and AddressRanges cuts the import's range around it so that its pointers reach
// the shadow as its descriptor does. The
// shadow is per use, not resident: a reused build records its copy-in anew (RecordStagingCopies).
// Accepted trade-off, as for the misaligned copies above: the copy-back stores only the bytes the
// shader changed where the import still holds the copy-in (RecordChangedCopy), but a CPU write
// between the copy-in and the copy-back is rolled back at the unaligned ends of a range, in a region
// that is not 4-byte aligned and without a shadow copy; the staging window keeps the exposure to
// the elements named on the [buffers] staging line and APS5_TRACE_STAGING.
// APS5_NO_WRITTEN_SHADOW=1 and APS5_NO_ATOMIC_STAGING=1 bind those elements in place as before;
// APS5_WRITTEN_SHADOW_MIN_KIB / APS5_WRITTEN_SHADOW_MAX_KIB (16 / 2048, 8192 on a discrete GPU) bound
// the written window: on an integrated GPU a kernel streaming once through a large buffer (the
// engine's memcpy kernel over 4-8 MiB video frames) would only gain the two copies, while on a
// discrete GPU its stores into the host import cross the bus and cost more than the copies, so the
// window takes those elements there. APS5_ATOMIC_STAGE_MAX_KIB (1024) bounds the atomic one.
bool writtenShadowEnabled() {
    static const bool disabled = std::getenv("APS5_NO_WRITTEN_SHADOW") != nullptr;
    return !disabled;
}

bool atomicStagingEnabled() {
    static const bool disabled = std::getenv("APS5_NO_ATOMIC_STAGING") != nullptr;
    return !disabled;
}

std::uint64_t kibSetting(const char* name, std::uint64_t defaultKib) {
    const char* value = std::getenv(name);
    return (value != nullptr ? std::strtoull(value, nullptr, 10) : defaultKib) << 10u;
}

std::uint64_t writtenShadowMin() {
    static const std::uint64_t bytes = kibSetting("APS5_WRITTEN_SHADOW_MIN_KIB", 16);
    return bytes;
}

std::uint64_t atomicStageMax() {
    static const std::uint64_t bytes = kibSetting("APS5_ATOMIC_STAGE_MAX_KIB", 1024);
    return bytes;
}

std::uint64_t residentWrittenMax() {
    static const std::uint64_t bytes = kibSetting("APS5_RESIDENT_WRITTEN_MAX_KIB", 65536);
    return bytes;
}

VkMemoryPropertyFlags copyBufferProperties(bool deviceLocal) {
    return deviceLocal ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
}

// [gputime] classes (APS5_PROFILE_GPU) of a build's GPU copies, barriers included: the copy-ins
// of its regions and their copy-backs (staged or host shadows alike).
constexpr auto StagingCopyInKey = Recorder::CommandClass::StagingIn;
constexpr auto StagingCopyBackKey = Recorder::CommandClass::StagingOut;

// APS5_PROFILE_DRAW: the GPU copies, reported in the [buffers] uploads line (cumulative), and the
// device-local staging counts, reported as [buffers] staging every 10 s (see reportStaging).
struct CopyStats {
    std::atomic<std::uint64_t> gpuCopies{0};
    std::atomic<std::uint64_t> gpuCopyBytes{0};
    std::atomic<std::uint64_t> gpuCopyBacks{0};
    std::atomic<std::uint64_t> gpuCopyBackBytes{0};
    // Written gpuCopy regions of a use that recorded no copy-back (a synchronous draw): stored
    // from the staging buffer by the CPU in WriteBack.
    std::atomic<std::uint64_t> stagingStores{0};
    // Staged regions copied in (every use), those with an atomic element, those of a reused build,
    // the bytes copied in and back, staged regions whose use recorded a copy-in but no copy-back
    // (counted when the build is reused or destroyed), and shadows the device refused.
    std::atomic<std::uint64_t> staged{0};
    std::atomic<std::uint64_t> stagedAtomic{0};
    std::atomic<std::uint64_t> stagedReused{0};
    std::atomic<std::uint64_t> stagedInBytes{0};
    std::atomic<std::uint64_t> stagedOutBytes{0};
    std::atomic<std::uint64_t> stagedLost{0};
    std::atomic<std::uint64_t> stagingRefused{0};
    std::atomic<std::int64_t> lastStagingReport{0};
};

CopyStats& Copies() {
    static CopyStats stats;
    return stats;
}

// A shadow the device cannot provide (device memory or the allocation count exhausted: every
// shadow is its own VkDeviceMemory, retained by cached builds) is no error: nullptr, and the
// region takes the path it would take without staging (Region::unstaged).
std::atomic<bool> deviceLocalFullForTests{false};

std::atomic<std::uint64_t> liveShadowBytes{0};
std::atomic<std::uint64_t> liveShadowLimit{std::numeric_limits<std::uint64_t>::max()};

std::uint64_t shadowBytesLimit(std::uint64_t heapBytes) {
    static const char* const setting = std::getenv("APS5_STAGING_SHADOW_MAX_MIB");
    if (setting != nullptr) return std::strtoull(setting, nullptr, 10) << 20u;
    return std::max<std::uint64_t>(std::uint64_t{256} << 20u, heapBytes / 16u);
}

bool deviceLocalHasRoom(const Context& context, std::size_t bytes) {
    if (deviceLocalFullForTests.load(std::memory_order_relaxed)) return false;
    static std::atomic<std::int64_t> checkedMs{std::numeric_limits<std::int64_t>::min()};
    static std::atomic<std::uint64_t> room{std::numeric_limits<std::uint64_t>::max()};
    static std::atomic<VkDevice> checkedDevice{VK_NULL_HANDLE};
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (const auto last = checkedMs.load(std::memory_order_relaxed); last == std::numeric_limits<std::int64_t>::min() || nowMs - last >= 250 || checkedDevice.load(std::memory_order_relaxed) != context.device) {
        checkedDevice.store(context.device, std::memory_order_relaxed);
        VkPhysicalDeviceMemoryBudgetPropertiesEXT reported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        if (context.memoryProperties2 != nullptr && context.physical != VK_NULL_HANDLE) reported = context.ReportedBudget();
        std::optional<std::uint32_t> deviceHeap;
        for (std::uint32_t index = 0; index < context.memory.memoryTypeCount && !deviceHeap; ++index) {
            if ((context.memory.memoryTypes[index].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) deviceHeap = context.memory.memoryTypes[index].heapIndex;
        }
        if (!deviceHeap) {
            room.store(0, std::memory_order_relaxed);
            liveShadowLimit.store(shadowBytesLimit(0), std::memory_order_relaxed);
        } else {
            const auto heap = *deviceHeap;
            const auto budget = reported.heapBudget[heap];
            const auto usage = reported.heapUsage[heap];
            room.store(budget == 0 ? std::numeric_limits<std::uint64_t>::max() : usage + budget / 8u < budget ? budget - budget / 8u - usage : 0u, std::memory_order_relaxed);
            liveShadowLimit.store(shadowBytesLimit(budget != 0 ? budget : context.BudgetMemory().memoryHeaps[heap].size), std::memory_order_relaxed);
        }
        checkedMs.store(nowMs, std::memory_order_relaxed);
    }
    return bytes <= room.load(std::memory_order_relaxed);
}

std::shared_ptr<Buffer> stagingBuffer(const Context& context, std::size_t bytes, VkBufferUsageFlags usage, bool counted = true) {
    const bool room = deviceLocalHasRoom(context, bytes);
    const auto limit = liveShadowLimit.load(std::memory_order_relaxed);
    if ((!room && (deviceLocalFullForTests.load(std::memory_order_relaxed) || RuntimeSwitches::Set(RuntimeSwitch::NoStagePoolReuse))) || (counted ? liveShadowBytes.load(std::memory_order_relaxed) + bytes > limit : limit == 0)) {
        Copies().stagingRefused.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    try {
        if (auto buffer = Buffer::WithinDeviceLocalHeadroom(context, bytes, usage)) {
            if (counted) liveShadowBytes.fetch_add(bytes, std::memory_order_relaxed);
            AgcDriver::PerformanceTrace::Allocated(AgcDriver::AllocationPool::StagingShadow, bytes);
            auto* shadow = buffer.get();
            return std::shared_ptr<Buffer>(shadow, [owner = std::move(buffer), bytes, counted](Buffer*) mutable {
                owner.reset();
                if (counted) liveShadowBytes.fetch_sub(bytes, std::memory_order_relaxed);
                AgcDriver::PerformanceTrace::Freed(AgcDriver::AllocationPool::StagingShadow, bytes);
            });
        }
        static std::atomic<int> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[buffers] staging shadow of %zu bytes refused: its device-local heap is within an eighth of its budget\n", bytes);
        Copies().stagingRefused.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    } catch (const std::exception& error) {
        static std::atomic<int> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[buffers] staging shadow of %zu bytes refused: %s\n", bytes, error.what());
        Copies().stagingRefused.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
}

namespace {

struct ResidentRange {
    std::shared_ptr<Buffer> buffer;
    std::vector<std::byte> shadow;
    std::uint64_t syncGeneration = 0;
    std::uint64_t forgetStamp = 0;
    std::uint64_t ownNote = 0;
    std::uint64_t ownRecorder = 0;
    bool boundInWindow = true;
    std::uint64_t aliasStamp = 0;
};

struct ResidentRanges {
    std::mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ResidentRange> ranges;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint32_t> heat;
    std::uint64_t promoted = 0, bound = 0, skipped = 0, skippedBytes = 0, copied = 0, invalidated = 0, refusedAliased = 0;
    std::chrono::steady_clock::time_point reported = std::chrono::steady_clock::now();
};

ResidentRanges& Residents() {
    static auto* ranges = new ResidentRanges;
    return *ranges;
}

constexpr std::size_t ResidentLimit = 32;
constexpr std::uint32_t ResidentPromoteAfter = 8;
constexpr std::uint32_t ResidentRefused = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint64_t ResidentMinBytes = 65536;
constexpr std::uint64_t ResidentShadowMaxBytes = std::uint64_t{16} << 20;
constexpr std::uint64_t ResidentBudgetBytes = std::uint64_t{256} << 20;
ResidentCopyHook residentCopyHook = nullptr;

std::uint64_t residentShadowBytes(const ResidentRanges& residents) {
    std::uint64_t bytes = 0;
    for (const auto& [key, range] : residents.ranges) bytes += range.shadow.size();
    return bytes;
}

std::uint64_t residentBytes(const ResidentRanges& residents) {
    std::uint64_t bytes = 0;
    for (const auto& [key, range] : residents.ranges) bytes += key.second - key.first;
    return bytes;
}

void reportResidents(ResidentRanges& residents) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto now = std::chrono::steady_clock::now();
    if (now - residents.reported < std::chrono::seconds(10)) return;
    residents.reported = now;
    if (profile) std::fprintf(stderr, "[resident-ranges] (10 s) %zu resident (%.1f MiB device, %.1f MiB shadow), %llu promoted, %llu refused as aliased, %llu bound by builds, copy-ins %llu skipped (%.1f MiB) / %llu made, %llu invalidated by other stamps\n", residents.ranges.size(), residentBytes(residents) / 1048576.0, residentShadowBytes(residents) / 1048576.0, static_cast<unsigned long long>(residents.promoted), static_cast<unsigned long long>(residents.refusedAliased), static_cast<unsigned long long>(residents.bound), static_cast<unsigned long long>(residents.skipped), residents.skippedBytes / 1048576.0, static_cast<unsigned long long>(residents.copied), static_cast<unsigned long long>(residents.invalidated));
    residents.promoted = residents.refusedAliased = residents.bound = residents.skipped = residents.skippedBytes = residents.copied = residents.invalidated = 0;
    residents.heat.clear();
    for (auto it = residents.ranges.begin(); it != residents.ranges.end();) {
        if (it->second.boundInWindow) {
            it->second.boundInWindow = false;
            ++it;
        } else {
            it = residents.ranges.erase(it);
        }
    }
}

void residentDevice(ResidentRanges& residents, VkDevice device) {
    if (residents.device == device) return;
    residents.ranges.clear();
    residents.heat.clear();
    residents.device = device;
}

}

bool residentUse(const Context& context, std::uint64_t begin, std::uint64_t end, bool count) {
    if (RuntimeSwitches::Set(RuntimeSwitch::NoResidentRanges)) return false;
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    residentDevice(residents, context.device);
    if (count) reportResidents(residents);
    const std::pair key{begin, end};
    if (residents.ranges.contains(key)) return true;
    if (!count) {
        const auto found = residents.heat.find(key);
        return found != residents.heat.end() && found->second >= ResidentPromoteAfter && found->second != ResidentRefused;
    }
    auto& heat = residents.heat[key];
    if (heat < ResidentPromoteAfter) ++heat;
    return heat >= ResidentPromoteAfter && heat != ResidentRefused;
}

bool residentHolds(std::uint64_t begin, std::uint64_t end, const std::shared_ptr<Buffer>& buffer) {
    if (RuntimeSwitches::Set(RuntimeSwitch::NoResidentRanges)) return false;
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    const auto found = residents.ranges.find({begin, end});
    if (found == residents.ranges.end() || found->second.buffer != buffer) return false;
    found->second.boundInWindow = true;
    return true;
}

void residentRefuse(std::uint64_t begin, std::uint64_t end) {
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    const std::pair key{begin, end};
    residents.ranges.erase(key);
    residents.heat[key] = ResidentRefused;
}

std::shared_ptr<Buffer> residentBuffer(const Context& context, std::uint64_t begin, std::uint64_t end, bool only) {
    if (RuntimeSwitches::Set(RuntimeSwitch::NoResidentRanges) || end - begin < ResidentMinBytes || end - begin > (only ? residentWrittenMax() : ResidentShadowMaxBytes)) return nullptr;
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    residentDevice(residents, context.device);
    reportResidents(residents);
    const auto forget = GuestMemory::ForgetStamp(begin, static_cast<std::size_t>(end - begin));
    const std::pair key{begin, end};
    if (const auto found = residents.ranges.find(key); found != residents.ranges.end()) {
        if (found->second.forgetStamp == forget) {
            ++residents.bound;
            found->second.boundInWindow = true;
            return found->second.buffer;
        }
        residents.ranges.erase(found);
    }
    auto& heat = residents.heat[key];
    if (heat < ResidentPromoteAfter) ++heat;
    if (heat < ResidentPromoteAfter || (only && heat == ResidentRefused)) return nullptr;
    const auto refuse = [&]() -> std::shared_ptr<Buffer> {
        if (only) heat = ResidentRefused;
        return nullptr;
    };
    if (residents.ranges.size() >= ResidentLimit || residentBytes(residents) + (end - begin) > ResidentBudgetBytes) return refuse();
    const auto topology = guestTopology(begin, end);
    if (!singleGuestView(topology, begin, end)) {
        ++residents.refusedAliased;
        return refuse();
    }
    auto buffer = stagingBuffer(context, static_cast<std::size_t>(end - begin), gpuCopyUsage(context, true), !only);
    if (buffer == nullptr) return refuse();
    residents.ranges[key] = ResidentRange{buffer, {}, 0, forget, 0, 0, true, topology.stamp};
    ++residents.promoted;
    ++residents.bound;
    return buffer;
}

bool residentCurrent(std::uint64_t begin, std::uint64_t end, const std::shared_ptr<Buffer>& buffer, const Recorder& recorder, bool pendingWriter) {
    if (RuntimeSwitches::Set(RuntimeSwitch::NoResidentRanges)) return false;
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    reportResidents(residents);
    const auto found = residents.ranges.find({begin, end});
    if (found == residents.ranges.end() || found->second.buffer != buffer) return false;
    const auto bytes = static_cast<std::size_t>(end - begin);
    auto& range = found->second;
    if (range.forgetStamp != GuestMemory::ForgetStamp(begin, bytes)) return false;
    if (const auto topology = guestTopology(begin, end); topology.stamp != range.aliasStamp || !singleGuestView(topology, begin, end)) {
        ++residents.invalidated;
        residents.ranges.erase(found);
        return false;
    }
    if (pendingWriter && (range.ownRecorder != recorder.Id() || recorder.NewestWriteNote(begin, bytes) != range.ownNote)) {
        ++residents.invalidated;
        range.syncGeneration = 0;
        range.shadow.clear();
        range.ownNote = 0;
        return false;
    }
    if (range.syncGeneration == 0) {
        if (range.shadow.empty()) return false;
        if (range.shadow.size() != bytes || std::memcmp(range.shadow.data(), reinterpret_cast<const void*>(static_cast<std::uintptr_t>(begin)), bytes) != 0) {
            ++residents.invalidated;
            range.shadow.clear();
            range.ownNote = 0;
            return false;
        }
    } else {
        static_cast<void>(GuestMemory::CollectWrites(begin, bytes));
        if (!GuestMemory::UnchangedSince(begin, bytes, range.syncGeneration)) {
            ++residents.invalidated;
            range.syncGeneration = 0;
            range.ownNote = 0;
            return false;
        }
    }
    ++residents.skipped;
    residents.skippedBytes += bytes;
    return true;
}

void residentCopied(std::uint64_t begin, std::uint64_t end, const std::shared_ptr<Buffer>& buffer) {
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    const auto found = residents.ranges.find({begin, end});
    if (found == residents.ranges.end() || found->second.buffer != buffer) return;
    ++residents.copied;
    auto& range = found->second;
    const auto bytes = static_cast<std::size_t>(end - begin);
    range.syncGeneration = GuestMemory::CollectWrites(begin, bytes);
    if (range.syncGeneration != 0 || bytes > ResidentShadowMaxBytes) {
        range.shadow.clear();
        range.shadow.shrink_to_fit();
        return;
    }
    const auto* guest = reinterpret_cast<const std::byte*>(static_cast<std::uintptr_t>(begin));
    range.shadow.assign(guest, guest + bytes);
}

void residentStagedWrite(std::uint64_t begin, std::uint64_t end, const std::shared_ptr<Buffer>& buffer, std::uint64_t generation) {
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    const auto found = residents.ranges.find({begin, end});
    if (found == residents.ranges.end() || found->second.buffer != buffer || found->second.syncGeneration == 0) return;
    if (!GuestMemory::UnchangedSinceCollected(begin, static_cast<std::size_t>(end - begin), found->second.syncGeneration)) {
        found->second.syncGeneration = 0;
        found->second.shadow.clear();
        found->second.ownNote = 0;
        ++residents.invalidated;
        return;
    }
    found->second.syncGeneration = std::max(found->second.syncGeneration, generation);
}

bool residentShadowed(std::uint64_t begin, std::uint64_t end, const std::shared_ptr<Buffer>& buffer) {
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    const auto found = residents.ranges.find({begin, end});
    return found != residents.ranges.end() && found->second.buffer == buffer && found->second.syncGeneration == 0 && !found->second.shadow.empty();
}

void residentCopiedBack(std::uint64_t begin, std::uint64_t end, const std::shared_ptr<Buffer>& buffer, std::uint64_t from, Buffer& readback) {
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    const auto found = residents.ranges.find({begin, end});
    if (found == residents.ranges.end() || found->second.buffer != buffer || found->second.shadow.size() != end - begin) return;
    const auto bytes = readback.Bytes();
    std::memcpy(found->second.shadow.data() + (from - begin), bytes.data(), bytes.size());
}

// APS5_TRACE_STAGING=1: every distinct staged range once, with its size and whether an atomic
// element lies in it, to see which elements the staging window admits at a stage.
void traceStaged(std::uint64_t begin, std::uint64_t end, bool atomic) {
    static const bool trace = std::getenv("APS5_TRACE_STAGING") != nullptr;
    if (!trace) return;
    static AgcDriver::Mutex mutex;
    static std::set<std::pair<std::uint64_t, std::uint64_t>> seen;
    std::lock_guard lock(mutex);
    if (!seen.insert({begin, end}).second) return;
    std::fprintf(stderr, "[staging] 0x%llx+0x%llx (%.1f KiB)%s\n", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin), (end - begin) / 1024.0, atomic ? " atomic" : "");
}

class AdaptiveStagingGate {
public:
    static AdaptiveStagingGate& Get() {
        static AdaptiveStagingGate instance;
        return instance;
    }

    static bool Enabled() {
        static const bool disabled = std::getenv("APS5_NO_ADAPTIVE_STAGING") != nullptr;
        return !disabled;
    }

    bool InPlace(std::uint64_t begin, std::uint64_t end, bool use) {
        if (!Enabled()) return false;
        std::lock_guard lock(mutex);
        if (!stampsRequested) {
            Recorder::RequestBatchStamps();
            policy.report = [](const std::string& line) { AgcDriver::ProfilePrint_nid_no_patch("%s\n", line.c_str()); };
            stampsRequested = true;
        }
        const auto [frames, busyMs] = Recorder::FrameGpuBusy();
        const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        return policy.InPlace(begin, end, use, frames, busyMs, nowMs);
    }

private:
    std::mutex mutex;
    AdaptiveStaging policy;
    bool stampsRequested = false;
};


std::atomic<std::uint64_t> carriedShadowCopies{0};

void reportStaging() {
    auto& stats = Copies();
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = stats.lastStagingReport.load();
    if (nowMs - last < 10000 || !stats.lastStagingReport.compare_exchange_strong(last, nowMs)) return;
    // One reporter per period (the exchange above), so the previous totals need no lock.
    static std::uint64_t lastStaged = 0, lastIn = 0, lastOut = 0;
    const auto staged = stats.staged.load();
    const auto in = stats.stagedInBytes.load();
    const auto out = stats.stagedOutBytes.load();
    AgcDriver::ProfilePrint_nid_no_patch("[buffers] staging: %llu regions staged device-local (%llu with atomics, %llu of reused builds), %.0f KiB copied in, %.0f KiB copied back, %llu without copy-back, %llu shadows refused, %llu MiB in live shadows (limit %llu MiB); last 10 s: %llu regions, %.0f KiB in, %.0f KiB back\n", static_cast<unsigned long long>(staged), static_cast<unsigned long long>(stats.stagedAtomic.load()), static_cast<unsigned long long>(stats.stagedReused.load()), in / 1024.0, out / 1024.0, static_cast<unsigned long long>(stats.stagedLost.load()), static_cast<unsigned long long>(stats.stagingRefused.load()), static_cast<unsigned long long>(liveShadowBytes.load() >> 20u), static_cast<unsigned long long>(liveShadowLimit.load() >> 20u), static_cast<unsigned long long>(staged - lastStaged), (in - lastIn) / 1024.0, (out - lastOut) / 1024.0);
    lastStaged = staged;
    lastIn = in;
    lastOut = out;
}

}

void SetResidentCopyHookForTests(ResidentCopyHook hook) {
    residentCopyHook = hook;
}

ResidentStatistics ResidentCounts() {
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    return ResidentStatistics{residents.ranges.size(), residents.promoted, residents.bound, residents.skipped, residents.copied, residents.invalidated};
}

void ClearResidentRanges(VkDevice device) {
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    if (residents.device != device) return;
    residents.ranges.clear();
    residents.heat.clear();
    residents.device = VK_NULL_HANDLE;
}

void ShutdownGuestBufferWorkers() {
    RefreshPool::Shutdown();
}

GuestBufferMemory::~GuestBufferMemory() {
    if (space != nullptr && spaceHeldThrough != 0 && retention != nullptr) {
        retention->device = space->device;
        retention->recorder = spaceHeldBy;
        retention->serial = spaceHeldThrough;
        retention->space = std::move(space);
        pushRetained(retention.release());
    }
    releaseHeapReferences();
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    // A staged region whose last use recorded its copy-in but no copy-back (the use threw before
    // RecordCopyBacks, or never dispatched): whatever the shader stored stayed in the shadow.
    for (const auto& region : regions) {
        if (region.gpuCopy && region.deviceLocal && !region.copiedBack) Copies().stagedLost.fetch_add(1, std::memory_order_relaxed);
    }
}

namespace {

std::vector<ShaderRecompiler::BdaAbi::Range> applyShadowOverlays(std::span<const ShadowBdaOverlay> shadowOverlays, std::vector<ShaderRecompiler::BdaAbi::Range> ranges) {
    if (shadowOverlays.empty() || ranges.empty()) return ranges;
    std::vector<ShaderRecompiler::BdaAbi::Range> out;
    out.reserve(ranges.size() + shadowOverlays.size() * 2u);
    std::size_t first = 0;
    for (const auto& range : ranges) {
        if ((range.permissions & ShaderRecompiler::BdaAbi::Spill) != 0u) {
            out.push_back(range);
            continue;
        }
        while (first < shadowOverlays.size() && shadowOverlays[first].end <= range.begin) ++first;
        auto cursor = range.begin;
        for (auto index = first; index < shadowOverlays.size() && shadowOverlays[index].begin < range.end; ++index) {
            const auto& ov = shadowOverlays[index];
            if (ov.importBase > range.begin) continue;
            if (range.deviceAddress != ov.importAddress + (range.begin - ov.importBase)) continue;
            const auto subBegin = std::max(cursor, ov.begin);
            const auto subEnd = std::min(range.end, ov.end);
            if (subEnd <= subBegin) continue;
            if (cursor < subBegin) {
                auto prefix = range;
                prefix.begin = cursor;
                prefix.end = subBegin;
                prefix.deviceAddress = range.deviceAddress + (cursor - range.begin);
                out.push_back(prefix);
            }
            auto piece = range;
            piece.begin = subBegin;
            piece.end = subEnd;
            piece.deviceAddress = ov.deviceAddress + (subBegin - ov.begin);
            out.push_back(piece);
            cursor = subEnd;
        }
        if (cursor < range.end) {
            auto suffix = range;
            suffix.begin = cursor;
            suffix.end = range.end;
            suffix.deviceAddress = range.deviceAddress + (cursor - range.begin);
            out.push_back(suffix);
        }
    }
    return out;
}

struct ShadowOverlayKey {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    VkDeviceAddress deviceAddress = 0;
    bool operator==(const ShadowOverlayKey&) const = default;
};

std::uint64_t hashShadowOverlays(std::span<const ShadowBdaOverlay> overlays) {
    std::uint64_t hash = 14695981039346656037ull;
    const auto mix = [&](std::uint64_t value) {
        hash ^= value;
        hash *= 1099511628211ull;
    };
    mix(overlays.size());
    for (const auto& ov : overlays) {
        mix(ov.begin);
        mix(ov.end);
        mix(static_cast<std::uint64_t>(ov.deviceAddress));
    }
    return hash;
}

struct ShadowTableCache {
    std::mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    std::uint64_t spaceSerial = 0;
    std::uint64_t overlayDigest = 0;
    std::vector<ShadowOverlayKey> key;
    std::uint64_t serial = 0;
    std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> ranges;
};

ShadowTableCache& shadowTableCache() {
    static ShadowTableCache cache;
    return cache;
}

} // namespace

bool GuestBufferMemory::gpuCopyEligible(const Region& region) const {
    if (!gpuCopiesEnabled() || region.sparse || !(region.hostBacked || region.writable)) return false;
    return region.end - region.begin <= gpuCopyLimit();
}

bool GuestBufferMemory::copyBehindGpuWork(const Region& region, bool locked) const {
    if (!gpuCopiesEnabled() || region.sparse || !(region.hostBacked || region.writable)) return false;
    const auto* recorder = Recorder::Active();
    if (recorder == nullptr) return false;
    const auto bytes = static_cast<std::size_t>(region.end - region.begin);
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> range{{{region.begin, region.end}}};
    const bool written = locked ? recorder->PendingWriteOverlaps(region.begin, bytes) : Recorder::SnapshotWriteOverlaps(region.begin, bytes);
    return written || StorageTexture::AnyPendingOverlaps(range) || AnyShadowedOverlaps(region.begin, bytes);
}

bool GuestBufferMemory::bindableInPlace(std::uint64_t offset, bool addressable) const {
    if (adjustedRegions && !addressable) return offset % 4 == 0;
    return offset % context.limits.minStorageBufferOffsetAlignment == 0;
}

bool GuestBufferMemory::stagingEligible(const Region& region, bool addressable) const {
    return !region.adaptiveInPlace && stagingWanted(region, addressable);
}

bool GuestBufferMemory::adaptiveInPlace(const Region& region, bool use) const {
    if (!region.swept || region.atomic || region.overlay) return false;
    return AdaptiveStagingGate::Get().InPlace(region.begin, region.end, use);
}

bool GuestBufferMemory::StagingDecisionsCurrent() {
    if (passStaging) {
        const bool shared = RuntimeSwitches::Set(RuntimeSwitch::PassStaging);
        for (const auto& region : regions) {
            if (region.gpuCopy && region.deviceLocal && !region.residentOnly && region.sharedShadow != shared) return false;
        }
    }
    for (auto& region : regions) {
        if (!region.residentOnly) continue;
        if (!(region.gpuCopy && region.deviceLocal)) {
            if (region.direct != nullptr && residentUse(context, region.begin, region.end, true)) return false;
            continue;
        }
        if (!residentHolds(region.begin, region.end, region.buffer)) return false;
        if (!residentSnapshot(region)) {
            residentRefuse(region.begin, region.end);
            return false;
        }
    }
    if (!AdaptiveStagingGate::Enabled()) return true;
    for (const auto& region : regions) {
        if (!(region.gpuCopy && region.deviceLocal) && !region.adaptiveInPlace) continue;
        if (adaptiveInPlace(region, true) != region.adaptiveInPlace) return false;
    }
    return true;
}

bool GuestBufferMemory::stagingWanted(const Region& region, bool addressable) const {
    const auto window = stagingWindow(region, addressable);
    return window == StagingWindow::Shadow || (window == StagingWindow::ResidentOnly && residentUse(context, region.begin, region.end, false));
}

GuestBufferMemory::StagingWindow GuestBufferMemory::stagingWindow(const Region& region, bool addressable) const {
    if (!stagingAllowed || (addressable && !region.overlay) || region.unstaged || !gpuCopiesEnabled() || region.sparse || region.mirror != nullptr) return StagingWindow::None;
    const auto bytes = region.end - region.begin;
    if (!WritesOverlap(region.begin, static_cast<std::size_t>(bytes))) return StagingWindow::None;
    if (region.atomic && atomicStagingEnabled() && bytes <= atomicStageMax()) return StagingWindow::Shadow;
    if (!writtenShadowEnabled() || bytes < writtenShadowMin()) return StagingWindow::None;
    if (bytes <= (region.swept ? context.memoryPolicy.sweptShadowMax : context.memoryPolicy.writtenShadowMax)) return StagingWindow::Shadow;
    return context.memoryPolicy.residentOnlyStaging && !region.swept && !region.overlay && bytes >= ResidentMinBytes && bytes <= residentWrittenMax() && changedCopyBacks(context) && region.begin % 4u == 0 ? StagingWindow::ResidentOnly : StagingWindow::None;
}

bool GuestBufferMemory::overlayStagingAvailable(bool readOnly) const {
    return !readOnly && bdaStagingEnabled() && stagingAllowed && addressStaging && gpuCopiesEnabled() && writtenShadowEnabled() && Recorder::Active() != nullptr;
}

bool GuestBufferMemory::overlayCandidate(const Region& inside, bool readOnly) const {
    return overlayStagingAvailable(readOnly) && inside.direct != nullptr && inside.mirror == nullptr && !inside.sparse;
}

void GuestBufferMemory::resolveOverlays() {
    std::vector<std::size_t> members;
    for (std::size_t index = 0; index < regions.size(); ++index) {
        if (regions[index].overlay) members.push_back(index);
    }
    if (members.empty()) return;
    std::vector<bool> drop(regions.size(), false);
    if (space == nullptr) {
        for (const auto member : members) {
            if (regions[member].partialOverlay) {
                regions[member].overlay = false;
                regions[member].partialOverlay = false;
            } else {
                drop[member] = true;
            }
        }
    }
    std::sort(members.begin(), members.end(), [&](std::size_t left, std::size_t right) { return regions[left].begin < regions[right].begin; });
    bool dissolve = false;
    for (std::size_t first = 0; space != nullptr && first < members.size();) {
        Region cluster{regions[members[first]].begin, regions[members[first]].end, true, {}, nullptr};
        cluster.overlay = true;
        bool hasPartial = false;
        auto last = first;
        for (; last < members.size() && (last == first || regions[members[last]].begin < cluster.end); ++last) {
            cluster.end = std::max(cluster.end, regions[members[last]].end);
            cluster.atomic = cluster.atomic || regions[members[last]].atomic;
            cluster.swept = cluster.swept || regions[members[last]].swept;
            hasPartial = hasPartial || regions[members[last]].partialOverlay;
        }
        const auto crosses = [&](std::uint64_t begin, std::uint64_t end) { return begin < cluster.end && cluster.begin < end && (begin < cluster.begin || end > cluster.end); };
        const auto overlaps = [&](std::uint64_t begin, std::uint64_t end) { return begin < cluster.end && cluster.begin < end; };
        bool keep = false;
        if (hasPartial) {
            keep = overlayStagingAvailable(false) && partialBaseOverlayable(context, space->base, cluster.begin, cluster.end);
            keep = keep && std::none_of(servedInsideBase.begin(), servedInsideBase.end(), [&](const auto& range) { return overlaps(range.first, range.second); });
            keep = keep && std::none_of(regions.begin(), regions.end(), [&](const Region& region) { return !region.overlay && overlaps(region.begin, region.end); });
            keep = keep && std::none_of(readsOverBase.begin(), readsOverBase.end(), [&](const auto& range) { return overlaps(range.first, range.second); });
            if (!keep) {
                dissolve = true;
                break;
            }
        } else {
            const Region* inside = nullptr;
            keep = baseOverlap(cluster.begin, cluster.end, &inside) == BaseOverlap::Inside && inside != nullptr && inside->direct != nullptr && inside->mirror == nullptr && stagingEligible(cluster, true);
            keep = keep && std::none_of(servedInsideBase.begin(), servedInsideBase.end(), [&](const auto& range) { return crosses(range.first, range.second); });
            keep = keep && std::none_of(regions.begin(), regions.end(), [&](const Region& region) { return !region.overlay && region.begin < cluster.end && cluster.begin < region.end; });
        }
        for (auto member = first; member < last; ++member) drop[members[member]] = !keep;
        first = last;
    }
    if (dissolve) {
        dissolveSpace(false);
        Spaces().dissolvedOverlap.fetch_add(1, std::memory_order_relaxed);
        std::size_t kept = 0;
        for (std::size_t index = 0; index < regions.size(); ++index) {
            if (regions[index].partialOverlay) {
                regions[index].overlay = false;
                regions[index].partialOverlay = false;
            } else if (regions[index].overlay) {
                continue;
            }
            if (kept != index) regions[kept] = std::move(regions[index]);
            ++kept;
        }
        regions.erase(regions.begin() + static_cast<std::ptrdiff_t>(kept), regions.end());
        return;
    }
    std::size_t kept = 0;
    for (std::size_t index = 0; index < regions.size(); ++index) {
        if (drop[index]) continue;
        if (kept != index) regions[kept] = std::move(regions[index]);
        ++kept;
    }
    regions.erase(regions.begin() + static_cast<std::ptrdiff_t>(kept), regions.end());
}

void GuestBufferMemory::noteMergedPart(Region& into, const Region& from) {
    const auto widest = [](const Region& region) { return region.widestBytes != 0 ? std::pair{region.widestBegin, region.widestBytes} : std::pair{region.begin, region.end - region.begin}; };
    const auto [intoBegin, intoBytes] = widest(into);
    const auto [fromBegin, fromBytes] = widest(from);
    into.parts += from.parts;
    if (fromBytes > intoBytes) {
        into.widestBegin = fromBegin;
        into.widestBytes = fromBytes;
        into.origin = from.origin;
    } else {
        into.widestBegin = intoBegin;
        into.widestBytes = intoBytes;
    }
}

void GuestBufferMemory::UploadPrepare(bool addressable) {
    Require(!prepared && !uploaded, "guest memory was already uploaded");
    resolveOverlays();
    prepared = true;
    servedInsideBase.clear();
    const bool orderedDisjoint = std::adjacent_find(regions.begin(), regions.end(), [](const Region& previous, const Region& next) {
        return previous.begin >= next.begin || previous.end > next.begin;
    }) == regions.end();
    std::vector<std::uint32_t> order;
    if (!orderedDisjoint) {
        order.resize(regions.size());
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](std::uint32_t left, std::uint32_t right) { return regions[left].begin < regions[right].begin; });
    }
    // Merged regions stay sparse when either part covered uncommitted pages.
    const auto mergeBacked = [](Region& into, const Region& from) {
        if (!into.sparse && !from.sparse) return;
        auto ranges = into.sparse ? into.backed : decltype(into.backed){{into.begin, into.end}};
        if (from.sparse) ranges.insert(ranges.end(), from.backed.begin(), from.backed.end());
        else ranges.emplace_back(from.begin, from.end);
        std::sort(ranges.begin(), ranges.end());
        into.backed.clear();
        for (const auto& range : ranges) {
            if (!into.backed.empty() && range.first <= into.backed.back().second) into.backed.back().second = std::max(into.backed.back().second, range.second);
            else into.backed.push_back(range);
        }
        const auto end = std::max(into.end, from.end);
        into.sparse = !(into.backed.size() == 1 && into.backed.front().first <= into.begin && into.backed.front().second >= end);
        if (!into.sparse) into.backed.clear();
    };
    std::vector<Region> merged;
    merged.reserve(order.size());
    for (const auto index : order) {
        auto& region = regions[index];
        if (!merged.empty() && region.begin < merged.back().end) {
            auto& previous = merged.back();
            if (previous.mirror != nullptr || region.mirror != nullptr) {
                // A descriptor range inside a mirrored image range binds the mirror's bytes (registered
                // ranges never overlap, so the other part is such a descriptor; it sorts first when it
                // starts at the range's base). Writes into a read-only mirror are never stored. One
                // crossing the mirror's end cannot be served by it: this build copies the range.
                if (previous.mirror == nullptr) std::swap(previous, region);
                Require(region.mirror == nullptr, "image mirrors overlap");
                if (region.begin >= previous.begin && region.end <= previous.end && servesView(previous, std::max(region.lastView, region.begin))) continue;
                if (previous.mirror->sparse) previous.backed = clipPieces(previous.mirror->committed, previous.begin, previous.end);
                previous.mirror = nullptr;
                previous.hostBacked = true;
            }
            noteMergedPart(previous, region);
            mergeBacked(previous, region);
            previous.lastView = std::max({previous.lastView, region.lastView, region.begin});
            if (region.end > previous.end) previous.direct = nullptr;
            previous.atomic = previous.atomic || region.atomic;
            previous.swept = previous.swept || region.swept;
            previous.sparseHeap = previous.sparseHeap || region.sparseHeap;
            // A range starting before the mirror (only possible after the swap) keeps its prefix; the
            // earlier merged region ends at or before it, so the merged list stays sorted.
            previous.begin = std::min(previous.begin, region.begin);
            if (previous.hostBacked || region.hostBacked) {
                // Live guest bytes back the merged range, so snapshots inside it add nothing.
                previous.hostBacked = true;
                previous.writable = previous.writable || region.writable;
                previous.snapshot.clear();
                previous.end = std::max(previous.end, region.end);
                continue;
            }
            Require(previous.writable == region.writable, "writable guest memory overlaps an immutable snapshot");
            if (!region.writable) {
                const auto offset = static_cast<std::size_t>(region.begin - previous.begin);
                const auto overlap = static_cast<std::size_t>(std::min(previous.end, region.end) - region.begin);
                Require(std::memcmp(previous.snapshot.data() + offset, region.snapshot.data(), overlap) == 0, "inconsistent overlapping guest snapshots");
                if (region.end > previous.end) previous.snapshot.insert(previous.snapshot.end(), region.snapshot.begin() + overlap, region.snapshot.end());
            }
            previous.end = std::max(previous.end, region.end);
        } else {
            merged.push_back(std::move(region));
        }
    }
    if (!orderedDisjoint) regions = std::move(merged);
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto started = std::chrono::steady_clock::now();
    for (auto& region : regions) {
        Require(region.end - region.begin <= std::numeric_limits<std::size_t>::max(), "guest GPU allocation size overflow");
        // Served by a lease mirror, brought up to date when it was acquired.
        if (region.mirror != nullptr || region.direct != nullptr || !mirrorsEnabled()) continue;
        // A descriptor range inside a mirrored image range binds the mirror's sub-range. Looked up
        // before the imports: the image can never be imported, and the import fallback would acquire
        // a registry lease for it on nearly every descriptor upload.
        auto mirror = findMirror(context, region.begin, region.end);
        if (mirror == nullptr) {
            const auto range = fixedImageRange(region.begin, region.end);
            if (range != nullptr && (region.begin - range->address) % context.limits.minStorageBufferOffsetAlignment == 0) {
                std::vector<RefreshBlock> unused;
                mirror = acquireMirror(context, range, unused, false);
                if (mirror != nullptr) sweepMirrors();
            }
        }
        if (mirror == nullptr || (region.begin - mirror->base) % context.limits.minStorageBufferOffsetAlignment != 0) continue;
        // A read-only mirror's bytes never change while its Range exists; a writable one is
        // refreshed by UploadFinish (the refresh may wait for recorded work). Either is confirmed
        // there, under the lock, before it serves the region: the Range can go between the stages,
        // and until then the region keeps its snapshot for the copy it would need instead.
        region.pending = mirror->writable;
        region.mirror = std::move(mirror);
        region.subrangeMirror = true;
    }
    const auto mirrorsLooked = profile ? std::chrono::steady_clock::now() : started;
    // Imports already serving regions, taken under one hold of the import lock so every pointer
    // belongs to the same registry epoch (UploadFinish trusts them while the epoch is unchanged). No
    // reconcile and no new import here: retiring one hands its buffer to the recorder, and a region
    // without an import waits for UploadFinish, which may make one.
    if (context.hostImportAlignment != 0) {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (importFloor == 0) importFloor = state.useCounter + 1;
        const bool stale = importsStale(context, state);
        for (auto& region : regions) {
            if (region.mirror != nullptr) continue;
            if (sparseHeapCandidate(region)) {
                region.direct = nullptr;
                region.pending = true;
                continue;
            }
            // An import found when the lease was acquired is reused while none was dropped since.
            const HostImport* entry = region.direct != nullptr && state.epoch == importsEpoch ? region.direct : nullptr;
            region.direct = nullptr;
            if (stale) {
                region.pending = true;
                continue;
            }
            if (entry == nullptr) entry = findImport(state, region.begin, region.end);
            if (entry == nullptr) {
                region.pending = true;
                continue;
            }
            // Misaligned inside an import: copied, whatever the registry does meanwhile. By the GPU
            // when eligible (see Region::gpuCopy): UploadFinish records the copy from the import it
            // confirms then (the pointer is provisional, as for an aligned region); the buffer the
            // copy fills is made here, without the device lock, and serves the CPU fallback too. A
            // staged region (see stagingEligible) takes the same path, aligned or not, with a
            // device-local buffer that the CPU fallback replaces (none without a recorder to
            // record the copies: UploadFinish then binds the region in place).
            region.adaptiveInPlace = Recorder::Active() != nullptr && stagingWanted(region, addressable) && adaptiveInPlace(region, true);
            region.residentOnly = Recorder::Active() != nullptr && stagingWindow(region, addressable) == StagingWindow::ResidentOnly;
            bool staged = Recorder::Active() != nullptr && stagingEligible(region, addressable);
            const bool misaligned = !bindableInPlace(HostImportOffset(*entry, region.begin), addressable);
            if (staged) {
                const auto allocateStart = std::chrono::steady_clock::now();
                region.buffer = regionShadow(region, addressable);
                if (profile) allocateUs.fetch_add(microsecondsSince(allocateStart), std::memory_order_relaxed);
                if (region.buffer == nullptr) {
                    // No shadow to be had: in place when aligned, else the host copy below.
                    region.unstaged = true;
                    staged = false;
                }
            }
            if (misaligned || staged) {
                if (!staged) {
                    if (!gpuCopyEligible(region) && !copyBehindGpuWork(region, false)) continue;
                    const auto allocateStart = std::chrono::steady_clock::now();
                    region.buffer = std::make_shared<Buffer>(context, static_cast<std::size_t>(region.end - region.begin), gpuCopyUsage(context, addressable), copyBufferProperties(false));
                    if (profile) allocateUs.fetch_add(microsecondsSince(allocateStart), std::memory_order_relaxed);
                }
                region.deviceLocal = staged;
                region.direct = entry;
                region.pending = true;
                continue;
            }
            // Provisional until UploadFinish confirms it against the epoch; the snapshot stays for
            // the copy the region falls back to when the import is gone and none can be made.
            region.direct = entry;
            // Storage results pending in the range are flushed by UploadFinish.
            region.pending = true;
        }
        importsEpoch = state.epoch;
    }
    if (profile) {
        importUs.fetch_add(microsecondsSince(started), std::memory_order_relaxed);
        uploadSplit[UploadSplit::PrepareMirrorsNs].fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(mirrorsLooked - started).count()), std::memory_order_relaxed);
        uploadSplit[UploadSplit::PrepareImportsNs].fetch_add(nanosecondsSince(mirrorsLooked), std::memory_order_relaxed);
    }
    // Copies that need no device work: a range no descriptor writes needs no reference copy, and
    // GuestMemory::Read stores pending GPU results first (the flush hook locks for itself).
    for (auto& region : regions) {
        if (region.pending || region.mirror != nullptr || region.direct != nullptr) continue;
        if (sparseHeapCandidate(region) || (region.writable && (offLockSpace || WritesOverlap(region.begin, static_cast<std::size_t>(region.end - region.begin))))) {
            region.pending = true;
            continue;
        }
        copyRegion(region, addressable);
    }
}

void GuestBufferMemory::completeSpaceWrites() const {
    if (Recorder::Active() == nullptr || Recorder::InCompletion() || !AnyPendingCpuWrites(context)) return;
    const auto& base = space->base;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> writes;
    std::vector<std::size_t> candidates;
    std::size_t next = 0;
    while (next < base.size()) {
        // Read again each pass: a wait below may release the GpuMutex (APS5_NO_UNLOCKED_SITE_SYNC unset).
        auto* recorder = Recorder::Active();
        if (recorder == nullptr) return;
        recorder->PendingWriteRanges(writes);
        OverlappedRanges(std::span<const Region>(base), next, writes, candidates);
        next = base.size();
        for (const auto index : candidates) {
            if (!CompletePendingCpuWrites(context, base[index].begin, static_cast<std::size_t>(base[index].end - base[index].begin))) continue;
            next = index + 1;
            break;
        }
    }
}

template <typename Ranges>
void GuestBufferMemory::joinOverReadTraps(const Ranges& importRanges) {
    const auto large = [](const Region& region) { return region.pending && region.mirror == nullptr && region.direct == nullptr && region.end - region.begin > HotRunMaxBytes; };
    if (std::none_of(regions.begin(), regions.end(), large)) return;
    struct Trapped {
        const Region* region;
        std::uint64_t base;
        std::uint64_t bytes;
        bool straddling;
    };
    std::vector<Trapped> trapped;
    {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (importsStale(context, state)) refreshImports(context, state, importRanges());
        const bool straddleJoins = joinStraddleEnabled();
        for (const auto& region : regions) {
            if (!large(region) || findImport(state, region.begin, region.end) != nullptr || runCovers(importRanges(), region.begin, region.end)) continue;
            const bool straddling = straddleJoins && !region.sparse && (region.hostBacked || region.writable);
            const auto run = joinedRun(importRanges(), region.begin, region.end, straddling);
            if (run.ranges.empty()) continue;
            if (const auto failed = state.failedJoins.find(run.base); failed != state.failedJoins.end() && sameRun(failed->second, run)) continue;
            if (UntrappedImport(run.base, run.bytes).Held()) continue;
            trapped.push_back(Trapped{&region, run.base, run.bytes, straddling});
        }
    }
    for (const auto& join : trapped) {
        const auto stores = StorageTexture::StoreReadTrapped(join.base, static_cast<std::size_t>(join.bytes), "host import join");
        const bool untrapped = UntrappedImport(join.base, join.bytes).Held();
        const auto& region = *join.region;
        const bool sparse = sparseHeapCandidate(region);
        const bool whole = !sparse || GuestMemory::DescribeCommitted(region.begin, static_cast<std::size_t>(region.end - region.begin)).whole;
        const char* outcome = "still trapped, so it is copied";
        if (untrapped && whole) {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            outcome = importJoined(context, state, region.begin, region.end, importRanges(), join.straddling) != nullptr ? "joined" : "not joined (see its not made: line)";
        } else if (untrapped) {
            outcome = "left to the sparse heap join (not every page is committed)";
        }
        noteJoinOverReadTraps(join.base, join.bytes, region.end - region.begin, stores, outcome);
    }
}

namespace {

void flushStorageOverViews(std::uint64_t begin, std::uint64_t end, const char* reason);
void reportTopologyCounts();

}

void GuestBufferMemory::UploadFinish(bool addressable, std::optional<std::pair<std::uint64_t, std::size_t>> htileClear) {
    Require(prepared && !uploaded, "guest memory upload was not prepared");
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto started = std::chrono::steady_clock::now();
    std::array<std::uint64_t, UploadSplit::Count> split{};
    PhaseClock clock(profile, started);
    if (addressable) StoreDepthExpandWrites(context);
    for (const auto& region : regions) CompletePendingCpuWrites(context, region.begin, static_cast<std::size_t>(region.end - region.begin));
    if (space != nullptr) completeSpaceWrites();
    uploaded = true;
    {
        auto& state = Mirrors();
        std::lock_guard lock(state.mutex);
        const auto stamp = ++state.dispatchCounter;
        for (const auto& region : regions) {
            if (region.mirror != nullptr) region.mirror->lastDispatch = stamp;
        }
        if (space != nullptr) {
            for (auto* mirror : space->mirrors) mirror->lastDispatch = stamp;
        }
    }
    clock.Charge(split[UploadSplit::CpuWritesNs]);
    for (const auto& region : regions) static_cast<void>(FlushDepthPlanes(region.begin, static_cast<std::size_t>(region.end - region.begin)));
    for (const auto& [begin, end] : writes) RequireNoResidentDepthRead_nid_no_patch(begin, static_cast<std::size_t>(end - begin), htileClear);
    for (const auto& [begin, end] : writes) StorageTexture::FlushPending(begin, static_cast<std::size_t>(end - begin), nullptr, "written buffer range");
    if (addressable) {
        for (const auto& [begin, end] : reads) StorageTexture::FlushPending(begin, static_cast<std::size_t>(end - begin), nullptr, "imported buffer region");
    }
    if (context.hostImportAlignment != 0) {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        state.buildFloor = importFloor != 0 ? importFloor : state.useCounter + 1;
    }
    clock.Charge(split[UploadSplit::PreFlushesNs]);
    // Registered ranges to import from. Address-based shaders hold their lease until write-back;
    // descriptor-only uploads acquire one only when the registry changed or an import must be made
    // (a lease copies every registered range's shared_ptr under the registry lock), so the guest can
    // keep managing memory.
    GuestAllocations::Lease acquired;
    const auto importRanges = [&]() -> const GuestAllocations::Lease& {
        if (!lease.empty()) return lease;
        if (space != nullptr) return space->lease;
        if (acquired.empty()) {
            const auto leaseStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            acquired = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
            if (profile) {
                split[UploadSplit::LeaseNs] += nanosecondsSince(leaseStart);
                ++split[UploadSplit::Leases];
            }
        }
        return acquired;
    };
    // Sub-range mirrors were found by UploadPrepare, possibly long before this lock was taken: one
    // whose Range went meanwhile (the guest reprotected its image) is dropped as findMirror would
    // have dropped it, and the region takes the import or copy path below instead; a confirmed one
    // serves the region, so its snapshot goes. (Lease mirrors need no check: the lease pins their
    // Range.)
    for (auto& region : regions) {
        if (region.mirror == nullptr || !region.subrangeMirror) continue;
        if (region.mirror->range.expired()) {
            region.mirror = nullptr;
            region.subrangeMirror = false;
            region.pending = true;
            continue;
        }
        region.snapshot.clear();
        std::lock_guard lock(Mirrors().mutex);
        ++Mirrors().subranges;
    }
    bool importsRefreshed = false;
    if (context.hostImportAlignment != 0) joinOverReadTraps(importRanges);
    if (context.hostImportAlignment != 0) {
#ifdef _WIN32
        releaseRetiredForWaitingJoins();
#endif
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (importsStale(context, state)) {
            refreshImports(context, state, importRanges());
            if (profile) ++split[UploadSplit::PreRefreshes];
        }
        importsRefreshed = true;
        const bool straddleJoins = joinStraddleEnabled();
        for (const auto& region : regions) {
            if (!region.pending || region.mirror != nullptr || region.direct != nullptr || sparseHeapCandidate(region)) continue;
            if (findImport(state, region.begin, region.end) != nullptr || runCovers(importRanges(), region.begin, region.end)) continue;
            const auto inserted = state.inserted;
            static_cast<void>(importJoined(context, state, region.begin, region.end, importRanges(), straddleJoins && !region.sparse && (region.hostBacked || region.writable)));
            if (profile) {
                ++split[UploadSplit::PreJoins];
                split[UploadSplit::PreJoinedImports] += state.inserted - inserted;
            }
        }
    }
    clock.Charge(split[UploadSplit::RefreshJoinsNs]);
    if (space != nullptr && context.hostImportAlignment != 0) {
        // The space's regions were confirmed against the imports when it was built; one check that
        // none was retired since (a mirror refresh or a flush between the stages can reconcile
        // them). If one was, every region takes the per-build path below, which re-resolves each
        // pointer instead of trusting it.
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (importsStale(context, state)) {
            refreshImports(context, state, importRanges());
            if (profile) ++split[UploadSplit::PreRefreshes];
        }
        importsRefreshed = true;
        if (state.epoch != space->importsEpoch) {
            Spaces().dissolvedImports.fetch_add(1, std::memory_order_relaxed);
            dissolveSpace(true);
        }
    }
    clock.Charge(split[UploadSplit::SpaceCheckNs]);
    // Regions the GPU copies out of their import (see Region::gpuCopy), recorded together below.
    // No recorder (tests) keeps them on the CPU path.
    auto* recorder = Recorder::Active();
    std::vector<Region*> gpuCopies;
    // One clock pair around the loop (an address-based build has ~1200 regions): the [buffers]
    // 'import lookup' is the loop less the mirror refreshes and the CPU copies, timed apart.
    const auto loopStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    clock.Restart(loopStart);
    std::uint64_t refreshUs = 0;
    std::uint64_t copyUs = 0;
    std::uint64_t heapsBegin = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t heapsEnd = 0;
    if (addressable && space != nullptr && !space->base.empty()) {
        heapsBegin = space->base.front().begin;
        heapsEnd = space->base.back().end;
    }
    static std::atomic<int> sparseImports{0};
    for (auto& region : regions) {
        if (!region.pending) continue;
        region.pending = false;
        if (profile) ++split[UploadSplit::PendingRegions];
        const auto bytes = region.end - region.begin;
        if (region.mirror != nullptr) {
            // A writable sub-range mirror: refreshed here, where waiting for recorded work is allowed.
            // Read-only mirrors are never written back; a writable one is diffed for this sub-range
            // at write-back.
            clock.Charge(split[UploadSplit::LoopOtherNs]);
            const auto refreshStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            refreshMirror(*region.mirror, region.begin, bytes);
            if (profile) refreshUs += microsecondsSince(refreshStart);
            clock.Charge(split[UploadSplit::SkippedNs]);
            continue;
        }
        bool copyOnGpu = false;
        clock.Charge(split[UploadSplit::LoopOtherNs]);
        if (context.hostImportAlignment != 0) {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            clock.Charge(split[UploadSplit::LockWaitNs]);
            // Imports are made on demand for the registered range around each region.
            if (!importsRefreshed) {
                if (importsStale(context, state)) refreshImports(context, state, importRanges());
                importsRefreshed = true;
            }
            // An import taken by UploadPrepare (or at the lease) is still the registry's unless one
            // was dropped since.
            const HostImport* entry = region.direct != nullptr && state.epoch == importsEpoch ? region.direct : nullptr;
            region.direct = nullptr;
            if (entry == nullptr) entry = findImport(state, region.begin, region.end);
            clock.Charge(split[UploadSplit::FindNs]);
            const bool sparseRun = region.sparseHeap && region.sparse;
            if (entry == nullptr && !sparseRun) {
                const auto inserted = state.inserted;
                entry = importAccess(context, state, region.begin, region.end, importRanges(), ImportRequester::Build);
                clock.Charge(split[UploadSplit::CreateNs]);
                if (profile) {
                    ++split[UploadSplit::CreateCalls];
                    split[UploadSplit::CreatedImports] += state.inserted - inserted;
                }
            }
            bool runImport = false;
            static const bool sparseImport = std::getenv("APS5_NO_SPARSE_HEAP_IMPORT") == nullptr;
            if (sparseImport && entry == nullptr && sparseRun && !region.backed.empty() && region.backed.front().first == region.begin) {
                const auto inserted = state.inserted;
                const auto committedEnd = region.backed.back().second;
                const auto neededEnd = std::min(region.end, std::max(committedEnd, std::max(region.lastView, region.begin) + 4u));
                const auto covers = [&](const HostImport* candidate) { return candidate != nullptr && candidate->base <= region.begin && candidate->base + candidate->bytes >= neededEnd; };
                entry = findImport(state, region.begin, neededEnd);
                if (entry == nullptr && runCovers(importRanges(), region.begin, neededEnd)) entry = importAllocation(context, state, region.begin, importRanges(), ImportRequester::Build, neededEnd);
                if (!covers(entry)) entry = nullptr;
                const auto& lease = importRanges();
                const auto index = leasedIndexContaining(lease, region.begin);
                if (entry == nullptr && index != lease.size() && lease[index]->address == region.begin) {
                    const auto* low = peekImport(state, region.begin, region.begin + 1);
                    const auto joinBase = low != nullptr && low->joined ? low->base : region.begin;
                    const auto joins = state.sparseRunJoins.find(joinBase);
                    const auto made = joins == state.sparseRunJoins.end() ? 0u : joins->second;
                    const auto seen = state.sparseRunEnds.find(region.begin);
                    if (seen != state.sparseRunEnds.end() && seen->second == committedEnd && made < MaxSparseRunJoins) {
                        entry = importJoined(context, state, region.begin, neededEnd, lease);
                        if (covers(entry) && ++state.sparseRunJoins[entry->base] == MaxSparseRunJoins) std::fprintf(stderr, "[gpu] the sparse heap at 0x%llx was joined into one import %u times; it is not joined again and is copied once its run outgrows the import\n", static_cast<unsigned long long>(entry->base), MaxSparseRunJoins);
                    }
                    state.sparseRunEnds[region.begin] = committedEnd;
                }
                if (!covers(entry)) entry = nullptr;
                runImport = entry != nullptr;
                clock.Charge(split[UploadSplit::SparseHeapNs]);
                if (profile) {
                    ++split[UploadSplit::SparseHeapRegions];
                    split[UploadSplit::SparseHeapImports] += state.inserted - inserted;
                }
            }
            // A staged region (see stagingEligible) is copied out of the import even when aligned;
            // without a recorder to record the copies it binds in place like any other.
            region.residentOnly = region.residentOnly || (recorder != nullptr && stagingWindow(region, addressable) == StagingWindow::ResidentOnly);
            bool staged = recorder != nullptr && stagingEligible(region, addressable);
            if (region.residentOnly && !(staged && stageResident(region, entry, addressable))) {
                staged = false;
                unstageResident(region);
            }
            if (entry != nullptr && !staged && bindableInPlace(HostImportOffset(*entry, region.begin), addressable)) {
                if (region.residentOnly) static_cast<void>(residentUse(context, region.begin, region.end, true));
                region.direct = entry;
                region.runCut = runImport;
                if (runImport && profile) {
                    const auto count = sparseImports.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (count <= 8 || count % 1000 == 0) AgcDriver::ProfilePrint_nid_no_patch("[buffers] sparse heap imported in place: 0x%llx+0x%llx, %d times\n", static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(entry->bytes), count);
                }
                region.snapshot.clear();
                // A buffer UploadPrepare made for a GPU copy is not needed: the import serves the
                // region in place (Descriptor prefers `direct`), and a kept buffer would count as copied.
                region.buffer.reset();
                region.deviceLocal = false;
            } else if (entry != nullptr && recorder != nullptr && (staged || gpuCopyEligible(region) || copyBehindGpuWork(region, true))) {
                // Misaligned in the import (or staged): the GPU copies the sub-range out of it. The
                // handle and base are taken now, under the import lock: a reconcile by the flush
                // below could retire the entry (the batch opened below keeps a retired import's
                // buffer alive).
                copyOnGpu = true;
                region.deviceLocal = staged;
                region.copySource = entry->buffer;
                const auto start = HostImportBufferStart(*entry);
                region.copySourceBase = start.guest;
                region.copySourceAddress = start.device;
            }
        }
        clock.Charge(split[UploadSplit::PlacementNs]);
        if (region.direct != nullptr) {
            // The GPU reads this range in place, so storage results pending in it must be stored first
            // (outside the import lock: the store may import memory itself). The whole registered heaps
            // an address-based shader maps are exempt (they hold every pending image, and such shaders
            // do not read texture memory through pointers); APS5_BDA_FLUSH=1 flushes for them too.
            static const bool bdaFlush = std::getenv("APS5_BDA_FLUSH") != nullptr;
            if (!(addressable && region.hostBacked) || bdaFlush) {
                StorageTexture::FlushPending(region.begin, static_cast<std::size_t>(bytes), nullptr, "imported buffer region");
                clock.Charge(split[UploadSplit::FlushDirectNs]);
                if (profile) ++split[UploadSplit::DirectFlushes];
            } else {
                heapsBegin = std::min(heapsBegin, region.begin);
                heapsEnd = std::max(heapsEnd, region.end);
            }
            continue;
        }
        if (copyOnGpu) {
            // As for a direct region, storage results pending in the range reach the import before
            // the copy reads it: the flush is recorded (GPU-direct into the import) ahead of the copy
            // in the same batch. The batch is opened first so that an import the flush's own
            // reconcile retires is handed to it (retireImport keeps nothing while the recorder is
            // idle) and outlives the copy.
            recorder->OpenBatch();
            clock.Charge(split[UploadSplit::OpenBatchNs]);
            flushStorageOverViews(region.begin, region.end, "copied buffer region");
            clock.Charge(split[UploadSplit::FlushCopiedNs]);
            if (profile) {
                ++split[UploadSplit::OpenBatches];
                ++split[UploadSplit::CopiedFlushes];
            }
            region.gpuCopy = true;
            gpuCopies.push_back(&region);
            continue;
        }
        if (sparseHeapCandidate(region)) {
            clock.Charge(split[UploadSplit::LoopOtherNs]);
            const auto refreshStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool bound = bindSparseMirror(region, importRanges());
            if (profile) refreshUs += microsecondsSince(refreshStart);
            clock.Charge(split[UploadSplit::SkippedNs]);
            if (bound) continue;
        }
        if (region.deviceLocal) {
            // The staging shadow UploadPrepare made cannot take the CPU copy (no host mapping): the
            // region falls back to a host buffer of its own.
            region.buffer.reset();
            region.deviceLocal = false;
        }
        clock.Charge(split[UploadSplit::LoopOtherNs]);
        const auto copyStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        copyRegion(region, addressable);
        if (profile) copyUs += microsecondsSince(copyStart);
        clock.Charge(split[UploadSplit::SkippedNs]);
    }
    if (AgcDriver::PerformanceTrace::Recording()) {
        for (const auto& region : regions) {
            if (region.direct != nullptr) AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::HostImportBound, inPlaceEnd(region) - region.begin);
        }
    }
    clock.Charge(split[UploadSplit::LoopOtherNs]);
    if (addressable) StoreDepthExpandWrites(context);
    clock.Charge(split[UploadSplit::DepthWritesNs]);
    if (heapsEnd > heapsBegin) {
        const auto queried = static_cast<std::size_t>(heapsEnd - heapsBegin);
        if (shadowOverlayAllowed && context.bufferDeviceAddress && UnitShadowEnabled()) {
            for (const auto* descriptorRanges : {&writes, &reads}) {
                for (const auto& [begin, end] : *descriptorRanges) {
                    const auto from = std::max(begin, heapsBegin);
                    const auto to = std::min(end, heapsEnd);
                    if (to > from) StorageTexture::PublishShadowsOnly(from, static_cast<std::size_t>(to - from), PublishScope::Whole, "address-based heaps");
                }
            }
            shadowOverlays = CollectShadowBdaOverlays(context.device, heapsBegin, queried, addressStores);
            if (recorder != nullptr) {
                for (const auto& ov : shadowOverlays) recorder->Keep(ov.slab);
            }
        } else {
            StorageTexture::PublishShadowsOnly(heapsBegin, queried, PublishScope::Whole, "address-based heaps");
        }
    }
    clock.Charge(split[UploadSplit::HeapPublishNs]);
    if (!gpuCopies.empty()) recordGpuCopies(gpuCopies, addressable, true);
    clock.Charge(split[UploadSplit::RecordCopiesNs]);
    addAddressStoreSpans();
    if (!shadowOverlays.empty() && space != nullptr && writes.empty() && regions.empty()) {
        const auto digest = hashShadowOverlays(shadowOverlays);
        auto& cache = shadowTableCache();
        {
            std::lock_guard lock(cache.mutex);
            if (cache.device == context.device && cache.spaceSerial == space->serial && cache.overlayDigest == digest && cache.ranges != nullptr && cache.key.size() == shadowOverlays.size()) {
                bool match = true;
                for (std::size_t i = 0; i < shadowOverlays.size(); ++i) {
                    const auto& ov = shadowOverlays[i];
                    if (cache.key[i].begin != ov.begin || cache.key[i].end != ov.end || cache.key[i].deviceAddress != ov.deviceAddress) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    tableSerial = cache.serial;
                    tableRanges = cache.ranges;
                }
            }
        }
        if (tableRanges == nullptr) {
            auto built = std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(applyShadowOverlays(shadowOverlays, space->ranges));
            std::vector<ShadowOverlayKey> key;
            key.reserve(shadowOverlays.size());
            for (const auto& ov : shadowOverlays) key.push_back({ov.begin, ov.end, ov.deviceAddress});
            std::lock_guard lock(cache.mutex);
            if (cache.device == context.device && cache.spaceSerial == space->serial && cache.overlayDigest == digest && cache.ranges != nullptr && cache.key == key) {
                tableSerial = cache.serial;
                tableRanges = cache.ranges;
            } else {
                const auto serial = Spaces().serials.fetch_add(1, std::memory_order_relaxed) + 1;
                cache.device = context.device;
                cache.spaceSerial = space->serial;
                cache.overlayDigest = digest;
                cache.key = std::move(key);
                cache.serial = serial;
                cache.ranges = built;
                tableSerial = serial;
                tableRanges = std::move(built);
            }
        }
    }
    publishIntoMirrors();
    clock.Charge(split[UploadSplit::PublishNs]);
    takeHeapReferences();
    clock.Charge(split[UploadSplit::HeapReferencesNs]);
    ResidentBuffer::FlushChanged(context);
    clock.Charge(split[UploadSplit::ResidentFlushNs]);
    recordHeapReferences();
    clock.Charge(split[UploadSplit::HeapReferencesNs]);
    if (!profile) return;
    const auto loopUs = microsecondsSince(loopStart);
    readUs.fetch_add(refreshUs, std::memory_order_relaxed);
    importUs.fetch_add(loopUs > refreshUs + copyUs ? loopUs - refreshUs - copyUs : 0, std::memory_order_relaxed);
    split[UploadSplit::Regions] = regions.size();
    const auto regionBucket = regions.empty() ? UploadSplit::UploadsNoRegions : regions.size() < 16 ? UploadSplit::UploadsUnder16 : regions.size() < 256 ? UploadSplit::UploadsUnder256 : regions.size() < 4096 ? UploadSplit::UploadsUnder4096 : UploadSplit::UploadsFrom4096;
    split[regionBucket] = 1;
    for (std::size_t index = 0; index < split.size(); ++index) {
        if (split[index] != 0) uploadSplit[index].fetch_add(split[index], std::memory_order_relaxed);
    }
    for (auto most = uploadRegionsMax.load(std::memory_order_relaxed); regions.size() > most && !uploadRegionsMax.compare_exchange_weak(most, regions.size(), std::memory_order_relaxed);) {}
    const auto uploads = uploadsProfiled.fetch_add(1, std::memory_order_relaxed) + 1;
    if (uploads % 2000 == 0) {
        reportTopologyCounts();
        const auto& copies = Copies();
        AgcDriver::ProfilePrint_nid_no_patch("[buffers] %llu uploads: import lookup %.0f ms, buffer allocation %.0f ms, guest read %.0f ms; copies on the GPU: %llu regions (%.0f KiB) copied out of imports, %llu written sub-ranges (%.0f KiB) copied back, %llu staging stores by the CPU at write-back; import lookup split: prepare mirrors %.1f ms, prepare imports %.1f ms, lock wait %.1f ms, find %.1f ms, create %.1f ms (%llu calls, %llu imports made), sparse heap %.1f ms (%llu regions, %llu imports made), placement %.1f ms, flush pending %.1f ms (%llu in place) + %.1f ms (%llu copied), open batch %.1f ms (%llu), loop rest %.1f ms, depth writes %.1f ms, heap publish %.1f ms, copy recording %.1f ms, store spans and mirrors %.1f ms, heap references %.1f ms, resident flush %.1f ms; lease acquisitions %llu (%.1f ms); before the loop: CPU writes %.1f ms, flushes %.1f ms, refresh and joins %.1f ms (%llu refreshes, %llu joins, %llu imports made), space check %.1f ms; regions %llu (%llu pending), at most %llu in one upload; uploads with 0/1-15/16-255/256-4095/4096+ regions: %llu/%llu/%llu/%llu/%llu\n", static_cast<unsigned long long>(uploads), importUs.load(std::memory_order_relaxed) / 1000.0, allocateUs.load(std::memory_order_relaxed) / 1000.0, readUs.load(std::memory_order_relaxed) / 1000.0, static_cast<unsigned long long>(copies.gpuCopies.load(std::memory_order_relaxed)), copies.gpuCopyBytes.load(std::memory_order_relaxed) / 1024.0, static_cast<unsigned long long>(copies.gpuCopyBacks.load(std::memory_order_relaxed)), copies.gpuCopyBackBytes.load(std::memory_order_relaxed) / 1024.0, static_cast<unsigned long long>(copies.stagingStores.load(std::memory_order_relaxed)), splitMs(UploadSplit::PrepareMirrorsNs), splitMs(UploadSplit::PrepareImportsNs), splitMs(UploadSplit::LockWaitNs), splitMs(UploadSplit::FindNs), splitMs(UploadSplit::CreateNs), splitCount(UploadSplit::CreateCalls), splitCount(UploadSplit::CreatedImports), splitMs(UploadSplit::SparseHeapNs), splitCount(UploadSplit::SparseHeapRegions), splitCount(UploadSplit::SparseHeapImports), splitMs(UploadSplit::PlacementNs), splitMs(UploadSplit::FlushDirectNs), splitCount(UploadSplit::DirectFlushes), splitMs(UploadSplit::FlushCopiedNs), splitCount(UploadSplit::CopiedFlushes), splitMs(UploadSplit::OpenBatchNs), splitCount(UploadSplit::OpenBatches), splitMs(UploadSplit::LoopOtherNs), splitMs(UploadSplit::DepthWritesNs), splitMs(UploadSplit::HeapPublishNs), splitMs(UploadSplit::RecordCopiesNs), splitMs(UploadSplit::PublishNs), splitMs(UploadSplit::HeapReferencesNs), splitMs(UploadSplit::ResidentFlushNs), splitCount(UploadSplit::Leases), splitMs(UploadSplit::LeaseNs), splitMs(UploadSplit::CpuWritesNs), splitMs(UploadSplit::PreFlushesNs), splitMs(UploadSplit::RefreshJoinsNs), splitCount(UploadSplit::PreRefreshes), splitCount(UploadSplit::PreJoins), splitCount(UploadSplit::PreJoinedImports), splitMs(UploadSplit::SpaceCheckNs), splitCount(UploadSplit::Regions), splitCount(UploadSplit::PendingRegions), static_cast<unsigned long long>(uploadRegionsMax.load(std::memory_order_relaxed)), splitCount(UploadSplit::UploadsNoRegions), splitCount(UploadSplit::UploadsUnder16), splitCount(UploadSplit::UploadsUnder256), splitCount(UploadSplit::UploadsUnder4096), splitCount(UploadSplit::UploadsFrom4096));
    }
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (ms > 50) {
        std::uint64_t total = 0;
        std::uint64_t largest = 0;
        std::uint64_t copied = 0;
        for (const auto& region : regions) {
            total += region.end - region.begin;
            largest = std::max<std::uint64_t>(largest, region.end - region.begin);
            if (region.buffer != nullptr) copied += region.end - region.begin;
        }
        AgcDriver::ProfilePrint_nid_no_patch("[resources] guest upload of %zu regions, %.1f MiB (largest %.1f MiB, copied %.1f MiB, addressable %d) took %.0f ms to finish\n", regions.size(), total / 1048576.0, largest / 1048576.0, copied / 1048576.0, addressable ? 1 : 0, ms);
    }
    // Debug aid: APS5_TRACE_BIGBUF lists every copied region of at least 1 MiB.
    static const bool traceBig = std::getenv("APS5_TRACE_BIGBUF") != nullptr;
    if (traceBig) {
        for (const auto& region : regions) {
            if (region.buffer != nullptr && region.end - region.begin >= (1u << 20u)) std::fprintf(stderr, "[bigbuf] upload 0x%llx+0x%llx writable=%d hostBacked=%d sparse=%d addressable=%d original=%zu\n", static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(region.end - region.begin), region.writable ? 1 : 0, region.hostBacked ? 1 : 0, region.sparse ? 1 : 0, addressable ? 1 : 0, region.uploaded.size());
        }
    }
}

void GuestBufferMemory::copyRegion(Region& region, bool addressable) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto bytes = region.end - region.begin;
    const auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | (addressable ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
    std::uint64_t readBytes = 0;
    bool inImport = false;
    bool importRefused = false;
    std::pair<std::uint64_t, std::uint64_t> refusedRun{};
    if (context.hostImportAlignment != 0) {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        inImport = peekImport(state, region.begin, region.end) != nullptr;
        if (!inImport) {
            auto at = state.refusals.upper_bound(std::pair{region.begin, std::numeric_limits<std::uint64_t>::max()});
            for (int step = 0; step < 4 && at != state.refusals.begin() && !importRefused; ++step) {
                --at;
                importRefused = at->first.first + at->first.second > region.begin;
                if (importRefused) refusedRun = at->first;
            }
        }
        // The hot reserve's needs: a build copying a refused run, never the imports pass walking it.
        if (importRefused) noteHotNeed(state, refusedRun);
    }
    // Before the upload cache: a refused region the cache serves is still part of the refused working set.
    if (importRefused && profile) noteRefusedCopy(region.begin, region.end, refusedRun);
    const auto allocateStart = std::chrono::steady_clock::now();
    if (region.sparse && region.buffer == nullptr && (region.hostBacked || region.writable)) {
        const auto backedEnd = region.backed.empty() ? region.begin : region.backed.back().second;
        const auto viewEnd = std::max(region.lastView, region.begin) + 4u;
        constexpr std::uint64_t granule = 256;
        const auto extent = std::max(backedEnd, viewEnd) - region.begin;
        const auto end = region.begin + std::min<std::uint64_t>((extent + granule - 1) / granule * granule, bytes);
        region.bufferEnd = end < region.end ? end : 0;
    }
    const auto allocated = region.bufferEnd != 0 ? region.bufferEnd - region.begin : bytes;
    auto writtenBegin = region.end;
    auto writtenEnd = region.begin;
    if (region.writable) {
        for (const auto& [begin, end] : writes) {
            if (begin >= region.end || end <= region.begin) continue;
            writtenBegin = std::min(writtenBegin, std::max(begin, region.begin));
            writtenEnd = std::max(writtenEnd, std::min(end, region.end));
        }
    }
    const bool written = writtenBegin < writtenEnd;
    const bool cacheable = region.buffer == nullptr && (region.hostBacked || region.writable) && !written;
    if (profile && !cacheable) countUpload(region.buffer != nullptr ? UploadOutcome::Prepared : written ? UploadOutcome::Written : UploadOutcome::Snapshot, allocated);
    std::uint64_t uploadGeneration = 0;
    if (cacheable) {
        if (auto cached = findUploaded(context, region.begin, region.sparse, region.backed, static_cast<std::size_t>(allocated), usage, uploadGeneration); cached == nullptr) {
            if (profile) countUpload(uploadGeneration != 0 ? UploadOutcome::Changed : UploadOutcome::NoEntry, allocated);
        } else {
            bool unchanged = true;
            {
                const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::BufferUpload);
                if (GuestMemory::CurrentFlushHook() != nullptr) {
                    if (!region.sparse) {
                        GuestMemory::FlushGpuWrites(region.begin, static_cast<std::size_t>(allocated));
                    } else {
                        for (const auto& [first, last] : region.backed) GuestMemory::FlushGpuWrites(first, static_cast<std::size_t>(last - first));
                    }
                    unchanged = uploadUnchanged(region.begin, region.sparse, region.backed, static_cast<std::size_t>(allocated), uploadGeneration);
                }
            }
            if (profile) countUpload(unchanged ? UploadOutcome::Hit : UploadOutcome::Changed, allocated);
            if (unchanged) {
                region.buffer = std::move(cached);
                region.snapshot.clear();
                static std::atomic<std::uint64_t> hits{0}, hitBytes{0};
                const auto hit = hits.fetch_add(1, std::memory_order_relaxed) + 1;
                hitBytes.fetch_add(allocated, std::memory_order_relaxed);
                if (profile && hit % 1000 == 0) {
                    AgcDriver::ProfilePrint_nid_no_patch("[buffers] %llu upload cache hits, %.0f MiB served\n", static_cast<unsigned long long>(hit), static_cast<double>(hitBytes.load(std::memory_order_relaxed)) / 1048576.0);
                }
                return;
            }
            forgetUploaded(context, region.begin, static_cast<std::size_t>(allocated), usage);
        }
        uploadGeneration = collectUploadWrites(region.begin, region.sparse, region.backed, static_cast<std::size_t>(allocated));
    } else if (written) {
        forgetUploaded(context, region.begin, static_cast<std::size_t>(allocated), usage);
    }
    static const bool compareSparse = std::getenv("APS5_COMPARE_SPARSE_UPLOADS") != nullptr;
    const bool fullyBacked = region.backed.size() == 1 && region.backed.front().first == region.begin && region.backed.front().second == region.begin + allocated;
    std::shared_ptr<UploadCopies::Spans> sparseSpans;
    if (compareSparse && cacheable && region.sparse && !region.backed.empty() && !uploadGeneration && allocated <= uploadCacheBudget() &&
        (!addressable || (!fullyBacked && !addressWritable(region) && !WritesOverlap(region.begin, static_cast<std::size_t>(bytes))))) {
        sparseSpans = std::make_shared<UploadCopies::Spans>();
        std::shared_ptr<Buffer> cached;
        try {
            cached = refreshSparseUpload(context, {region.begin, allocated, usage}, region.backed, *sparseSpans);
        } catch (const std::runtime_error&) {
            if (std::ranges::all_of(region.backed, [](const auto& piece) { return GuestMemory::Accessible(reinterpret_cast<const void*>(piece.first), static_cast<std::size_t>(piece.second - piece.first)); })) throw;
            cached.reset();
        }
        if (cached) {
            region.buffer = std::move(cached);
            region.snapshot.clear();
            insertUploaded(context, region.begin, region.backed, allocated, usage, region.buffer, 0, std::move(sparseSpans));
            return;
        }
        observeSparseSpans(region.backed, *sparseSpans);
    }
    // A buffer made by UploadPrepare for a GPU copy that fell back here (its import went) is kept.
    const bool shared = region.buffer == nullptr && !region.hostBacked && !region.writable && !region.sparse && region.bufferEnd == 0 && region.snapshot.size() == bytes;
    bool snapshotCopied = false;
    std::uint64_t bigCopy = 0;
    std::optional<BigReadMark> bigRead;
    std::optional<BigReadMark> bigTouched;
    std::chrono::steady_clock::time_point bigAllocated{};
    if (shared) region.buffer = snapshotCopy(context, region.begin, region.snapshot, usage, snapshotCopied);
    else if (region.buffer == nullptr) {
        if (allocated >= (std::uint64_t{1} << 30)) {
            static std::atomic<std::uint64_t> bigCopies{0};
            const auto count = bigCopies.fetch_add(1, std::memory_order_relaxed) + 1;
            if (count <= 32 || (count & (count - 1)) == 0) {
                bigCopy = count;
                bigRead.emplace();
                std::uint64_t backedBytes = 0;
                for (const auto& [first, last] : region.backed) backedBytes += last - first;
                std::fprintf(stderr, "[bigcopy] #%llu copy of 0x%llx+0x%llx (%llu MiB) region 0x%llx+0x%llx sparse=%d written=%d writable=%d hostBacked=%d addressable=%d inImport=%d backed=%llu MiB pieces=%zu; last import attempt over it: %s\n", static_cast<unsigned long long>(count), static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(allocated), static_cast<unsigned long long>(allocated >> 20), static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(bytes), region.sparse ? 1 : 0, written ? 1 : 0, region.writable ? 1 : 0, region.hostBacked ? 1 : 0, addressable ? 1 : 0, inImport ? 1 : 0, static_cast<unsigned long long>(backedBytes >> 20), region.backed.size(), largeImportExitOver(region.begin, region.end).c_str());
            }
        }
        region.buffer = std::make_shared<Buffer>(context, static_cast<std::size_t>(allocated), usage);
        if (bigRead) {
            bigAllocated = std::chrono::steady_clock::now();
            const auto target = region.buffer->Bytes();
            for (std::size_t at = 0; at < target.size(); at += 4096) target[at] = std::byte{0};
            bigTouched.emplace();
        }
    }
    const auto readStart = std::chrono::steady_clock::now();
    if (profile) allocateUs.fetch_add(microsecondsSince(allocateStart), std::memory_order_relaxed);
    // Named for the [hooksync] attribution: the reads below go through the flush hook.
    const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::BufferUpload);
    if (region.hostBacked || region.writable) {
        // Only ranges a descriptor may write need the copy the write-back diffs against; the
        // registered ranges of an address-based shader are read-only to it (AddressRanges).
        if (!region.sparse) {
            try {
                GuestMemory::Read(region.begin, region.buffer->Bytes());
            } catch (const std::runtime_error&) {
                if (GuestMemory::Accessible(reinterpret_cast<const void*>(region.begin), region.buffer->Bytes().size())) throw;
                GuestMemory::ReadCommitted(region.begin, region.buffer->Bytes());
                uploadGeneration = 0;
            }
            readBytes += region.buffer->Bytes().size();
            if (written) {
                const auto original = region.buffer->Bytes().subspan(static_cast<std::size_t>(writtenBegin - region.begin), static_cast<std::size_t>(writtenEnd - writtenBegin));
                region.uploaded.assign(original.begin(), original.end());
                region.uploadedBegin = writtenBegin;
            }
        } else {
            // `uploaded` holds the backed pieces back to back.
            const auto target = region.buffer->Bytes().first(static_cast<std::size_t>(allocated));
            std::size_t cursor = 0;
            for (const auto& [first, last] : region.backed) {
                const auto at = static_cast<std::size_t>(first - region.begin);
                if (at > cursor) std::memset(target.data() + cursor, 0, at - cursor);
                const auto piece = target.subspan(at, static_cast<std::size_t>(last - first));
                const auto mappings = GuestMemory::ForgetSerial();
                const bool readable = GuestMemory::Accessible(reinterpret_cast<const void*>(first), piece.size());
                GuestMemory::ReadCommitted(first, piece);
                if (!readable || (mappings & 1u) != 0u || GuestMemory::ForgetSerial() != mappings) {
                    uploadGeneration = 0;
                    sparseSpans.reset();
                }
                readBytes += piece.size();
                if (written) region.uploaded.insert(region.uploaded.end(), piece.begin(), piece.end());
                cursor = at + piece.size();
            }
            if (cursor < target.size()) std::memset(target.data() + cursor, 0, target.size() - cursor);
        }
    }
    else {
        if (!shared) std::memcpy(region.buffer->Bytes().data(), region.snapshot.data(), region.snapshot.size());
        if (!shared || snapshotCopied) readBytes += region.snapshot.size();
    }
    if (bigTouched) {
        const BigReadMark after;
        const auto ms = [](std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
        std::fprintf(stderr, "[bigcopy] #%llu allocated in %.0f ms, its pages touched in %.0f ms (%llu page faults), read %llu MiB in %.0f ms (%llu page faults): %llu read-trapped pages opened in one pass, %llu opened one fault at a time\n", static_cast<unsigned long long>(bigCopy), ms(bigRead->at, bigAllocated), ms(bigAllocated, bigTouched->at), static_cast<unsigned long long>(bigTouched->pageFaults - bigRead->pageFaults), static_cast<unsigned long long>(readBytes >> 20), ms(readStart, after.at), static_cast<unsigned long long>(after.pageFaults - bigTouched->pageFaults), static_cast<unsigned long long>(after.spanOpened - bigTouched->spanOpened), static_cast<unsigned long long>(after.faultOpened - bigTouched->faultOpened));
    }
    if (sparseSpans) insertUploaded(context, region.begin, region.backed, allocated, usage, region.buffer, 0, std::move(sparseSpans));
    AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::BufferUpload, readBytes);
    region.snapshot.clear();
    bool untrackedCopy = false;
    if (cacheable) {
        const bool unchanged = uploadGeneration != 0 && uploadUnchanged(region.begin, region.sparse, region.backed, static_cast<std::size_t>(allocated), uploadGeneration);
        const bool kept = unchanged && insertUploaded(context, region.begin, region.backed, static_cast<std::size_t>(allocated), usage, region.buffer, uploadGeneration);
        untrackedCopy = !kept && uploadGeneration == 0;
        if (profile) countUpload(kept ? UploadOutcome::Inserted : uploadGeneration == 0 ? UploadOutcome::Untracked : unchanged ? UploadOutcome::Oversize : UploadOutcome::ChangedWhileCopied, allocated);
    }
    if (profile) readUs.fetch_add(microsecondsSince(readStart), std::memory_order_relaxed);
    if (profile) {
        static AgcDriver::Mutex reasonsMutex;
        static std::uint64_t uploads = 0, noImport = 0, noImportBytes = 0, misaligned = 0, misalignedBytes = 0, snapshotOnly = 0, snapshotBytes = 0;
        static std::uint64_t logicalBytes = 0, readTotalBytes = 0;
        static std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> outside;
        std::lock_guard lock(reasonsMutex);
        const auto bufferBytes = region.buffer->Bytes().size();
        logicalBytes += bytes;
        readTotalBytes += readBytes;
        if (!region.hostBacked && !region.writable) { ++snapshotOnly; snapshotBytes += bufferBytes; }
        else if (inImport) { ++misaligned; misalignedBytes += bufferBytes; }
        else {
            ++noImport;
            noImportBytes += bufferBytes;
            UploadCounts().refusedCopies[importRefused ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
            UploadCounts().refusedCopyBytes[importRefused ? 0 : 1].fetch_add(bufferBytes, std::memory_order_relaxed);
            auto& bucket = outside[region.begin >> 28u];
            ++bucket.first;
            bucket.second += bufferBytes;
        }
        const auto kind = !region.hostBacked && !region.writable ? CopyKind::Snapshot : inImport ? CopyKind::InImport : importRefused ? CopyKind::Refused : CopyKind::NoRefusal;
        const bool aligned = context.hostImportAlignment != 0 && region.begin % context.hostImportAlignment == 0;
        noteTopCopy(region.begin, allocated, bufferBytes, kind, untrackedCopy, cacheable, region.sparse, region.hostBacked, region.writable, addressable, aligned, {region.origin, region.parts, region.widestBytes != 0 ? region.widestBegin : region.begin, region.widestBytes != 0 ? region.widestBytes : region.end - region.begin});
        if (++uploads % 1000 == 0) {
            AgcDriver::ProfilePrint_nid_no_patch("[buffers] %llu completed CPU-copy operations: logical spans %.0f MiB, buffer spans %.0f MiB, bytes read %.0f MiB; %llu snapshots (%.0f MiB), %llu misaligned in imports (%.0f MiB), %llu outside imports (%.0f MiB):", static_cast<unsigned long long>(uploads), logicalBytes / 1048576.0, (snapshotBytes + misalignedBytes + noImportBytes) / 1048576.0, readTotalBytes / 1048576.0, static_cast<unsigned long long>(snapshotOnly), snapshotBytes / 1048576.0, static_cast<unsigned long long>(misaligned), misalignedBytes / 1048576.0, static_cast<unsigned long long>(noImport), noImportBytes / 1048576.0);
            for (const auto& [granule, counts] : outside) AgcDriver::ProfilePrint_nid_no_patch(" 0x%llx0000000:%llu/%.0fMiB", static_cast<unsigned long long>(granule), static_cast<unsigned long long>(counts.first), counts.second / 1048576.0);
            AgcDriver::ProfilePrint_nid_no_patch("\n");
        }
    }
}

namespace {

std::atomic<std::uint64_t> changedCopySnapshotBytes{0};
std::atomic<std::uint64_t> changedCopySnapshotsMade{0};

std::shared_ptr<Buffer> changedCopySnapshot(const Context& context, std::size_t bytes, bool addressed) {
    auto buffer = stagingBuffer(context, bytes, gpuCopyUsage(context, addressed));
    if (buffer == nullptr) return nullptr;
    changedCopySnapshotBytes.fetch_add(bytes, std::memory_order_relaxed);
    changedCopySnapshotsMade.fetch_add(1, std::memory_order_relaxed);
    auto* snapshot = buffer.get();
    return std::shared_ptr<Buffer>(snapshot, [owner = std::move(buffer), bytes](Buffer*) mutable {
        owner.reset();
        changedCopySnapshotBytes.fetch_sub(bytes, std::memory_order_relaxed);
    });
}

std::shared_ptr<Buffer> hostCopySnapshot(const Context& context, std::size_t bytes, bool addressed) {
    static std::atomic<std::uint64_t> made{0};
    static std::atomic<std::uint64_t> uncached{0};
    static std::atomic<std::uint64_t> live{0};
    static std::atomic<std::uint64_t> peak{0};
    static std::atomic<int> reported{0};
    try {
        auto buffer = Buffer::WithinDeviceLocalHeadroom(context, bytes, gpuCopyUsage(context, addressed), copyBufferProperties(false));
        if (buffer == nullptr) {
            if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[buffers] copy-back snapshot of %zu bytes refused in host memory too: its memory type is in a device-local heap within the last eighth of its budget\n", bytes);
            return nullptr;
        }
        const bool cached = buffer->MemoryType() < context.memory.memoryTypeCount && (context.memory.memoryTypes[buffer->MemoryType()].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        const auto now = live.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        for (auto seen = peak.load(std::memory_order_relaxed); now > seen && !peak.compare_exchange_weak(seen, now, std::memory_order_relaxed);) {}
        const auto count = made.fetch_add(1, std::memory_order_relaxed) + 1;
        const auto notCached = cached ? uncached.load(std::memory_order_relaxed) : uncached.fetch_add(1, std::memory_order_relaxed) + 1;
        if (std::has_single_bit(count)) std::fprintf(stderr, "[buffers] copy-back snapshot of %zu bytes made in host memory, the device-local heap had no room for it (%llu so far)\n", bytes, static_cast<unsigned long long>(count));
        if (std::has_single_bit(count) || (!cached && (notCached <= 64 || std::has_single_bit(notCached)))) std::fprintf(stderr, "[host-heap] snapshot %llu of %zu bytes in memory type %u (%s); %llu of %llu not cached; live %llu MiB, peak %llu MiB\n", static_cast<unsigned long long>(count), bytes, buffer->MemoryType(), cached ? "cached" : "not cached", static_cast<unsigned long long>(notCached), static_cast<unsigned long long>(count), static_cast<unsigned long long>(now >> 20u), static_cast<unsigned long long>(peak.load(std::memory_order_relaxed) >> 20u));
        changedCopySnapshotBytes.fetch_add(bytes, std::memory_order_relaxed);
        changedCopySnapshotsMade.fetch_add(1, std::memory_order_relaxed);
        auto* snapshot = buffer.get();
        return std::shared_ptr<Buffer>(snapshot, [owner = std::move(buffer), bytes](Buffer*) mutable {
            owner.reset();
            live.fetch_sub(bytes, std::memory_order_relaxed);
            changedCopySnapshotBytes.fetch_sub(bytes, std::memory_order_relaxed);
        });
    } catch (const std::exception& error) {
        if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[buffers] copy-back snapshot of %zu bytes refused in host memory too: %s\n", bytes, error.what());
        return nullptr;
    }
}

GuestTopology listGuestViews(std::uint64_t begin, std::uint64_t end) {
    constexpr std::size_t MaxViews = 32;
    std::array<std::uintptr_t, 2 * MaxViews> ranges{};
    std::size_t count = 0;
    GuestTopology topology;
    const auto bytes = static_cast<std::size_t>(end - begin);
#ifdef _WIN32
    const bool listed = GuestArena::GuestArenaAliasRanges_nid_no_patch(static_cast<std::uintptr_t>(begin), bytes, ranges.data(), MaxViews, &count, &topology.stamp);
    const bool watched = true;
#else
    const bool listed = GuestWriteWatch::GuestWriteWatchAliasRanges_nid_postfix(static_cast<std::uintptr_t>(begin), bytes, ranges.data(), MaxViews, &count, &topology.stamp);
    const bool watched = listed || count != 0 || GuestWriteWatch::GuestWriteWatchOverlaps_nid_postfix(static_cast<std::uintptr_t>(begin), bytes);
#endif
    if (!listed || count == 0) {
        topology.listing = count == MaxViews ? ViewListing::Capped : watched ? ViewListing::Refused : ViewListing::Unwatched;
        topology.stamp = 0;
        return topology;
    }
    for (std::size_t index = 0; index < count; ++index) topology.views.emplace_back(ranges[2 * index], ranges[2 * index + 1]);
    std::sort(topology.views.begin(), topology.views.end());
    std::size_t merged = 0;
    for (const auto& view : topology.views) {
        if (merged != 0 && view.first <= topology.views[merged - 1].second) {
            topology.views[merged - 1].second = std::max(topology.views[merged - 1].second, view.second);
            continue;
        }
        topology.views[merged++] = view;
    }
    topology.views.resize(merged);
    topology.listing = ViewListing::Listed;
    return topology;
}

struct GuestTopologies {
    static constexpr std::size_t MaxEntries = 4096;
    static constexpr std::size_t KeptEntries = 16384;
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::pair<std::uint64_t, GuestTopology>> entries;
};

GuestTopologies& Topologies() {
    static GuestTopologies topologies;
    return topologies;
}

struct TopologyCounts {
    std::atomic<std::uint64_t> hits{0};
    std::atomic<std::uint64_t> absent{0};
    std::atomic<std::uint64_t> moved{0};
    std::atomic<std::uint64_t> uncached{0};
    std::atomic<std::uint64_t> listedBytes{0};
    std::atomic<std::uint64_t> listNs{0};
    std::atomic<std::uint64_t> dropped{0};
    std::atomic<std::uint64_t> unlistedFlushes{0};
    std::atomic<std::uint64_t> lastSerial{0};
};

TopologyCounts& topologyCounts() {
    static TopologyCounts counts;
    return counts;
}

bool topologyProfiled() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return profile;
}

void reportTopologyCounts() {
    auto& counts = topologyCounts();
    const auto serial = GuestAliasSerial();
    const auto last = counts.lastSerial.exchange(serial, std::memory_order_relaxed);
    const auto listings = counts.absent.load(std::memory_order_relaxed) + counts.moved.load(std::memory_order_relaxed) + counts.uncached.load(std::memory_order_relaxed);
    AgcDriver::ProfilePrint_nid_no_patch("[topology] guest view listings (cumulative): cache hits %llu, listings %llu (no entry %llu, alias serial moved %llu, uncached %llu) over %.1f MiB in %.1f ms; cache entries dropped %llu; copied-region flushes over unlisted regions %llu; alias serial moved by %llu since the last line\n", static_cast<unsigned long long>(counts.hits.load(std::memory_order_relaxed)), static_cast<unsigned long long>(listings), static_cast<unsigned long long>(counts.absent.load(std::memory_order_relaxed)), static_cast<unsigned long long>(counts.moved.load(std::memory_order_relaxed)), static_cast<unsigned long long>(counts.uncached.load(std::memory_order_relaxed)), counts.listedBytes.load(std::memory_order_relaxed) / 1048576.0, counts.listNs.load(std::memory_order_relaxed) / 1e6, static_cast<unsigned long long>(counts.dropped.load(std::memory_order_relaxed)), static_cast<unsigned long long>(counts.unlistedFlushes.load(std::memory_order_relaxed)), static_cast<unsigned long long>(last != 0 && serial >= last ? serial - last : 0));
}

GuestTopology guestTopology(std::uint64_t begin, std::uint64_t end) {
    const auto serial = GuestAliasSerial();
    auto& topologies = Topologies();
    const bool profile = topologyProfiled();
    bool moved = false;
    if (serial != 0) {
        std::lock_guard lock(topologies.mutex);
        const auto found = topologies.entries.find({begin, end});
        if (found != topologies.entries.end() && found->second.first == serial) {
            if (profile) topologyCounts().hits.fetch_add(1, std::memory_order_relaxed);
            return found->second.second;
        }
        moved = found != topologies.entries.end();
    }
    const auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto topology = listGuestViews(begin, end);
    if (profile) {
        auto& counts = topologyCounts();
        (serial == 0 ? counts.uncached : moved ? counts.moved : counts.absent).fetch_add(1, std::memory_order_relaxed);
        counts.listedBytes.fetch_add(end - begin, std::memory_order_relaxed);
        counts.listNs.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
    }
    topology.serial = serial;
    if (serial == 0) return topology;
    std::lock_guard lock(topologies.mutex);
    const bool keep = !RuntimeSwitches::Set(RuntimeSwitch::NoTopologyCacheKeep);
    const auto limit = keep ? GuestTopologies::KeptEntries : GuestTopologies::MaxEntries;
    if (topologies.entries.size() >= limit) {
        const auto before = topologies.entries.size();
        if (keep) std::erase_if(topologies.entries, [serial](const auto& entry) { return entry.second.first != serial; });
        if (!keep || topologies.entries.size() >= limit / 4 * 3) topologies.entries.clear();
        if (profile) topologyCounts().dropped.fetch_add(before - topologies.entries.size(), std::memory_order_relaxed);
    }
    topologies.entries.insert_or_assign(std::pair{begin, end}, std::pair{serial, topology});
    return topology;
}


void noteReadOverViews(Recorder& recorder, const GuestTopology& topology, std::uint64_t begin, std::uint64_t end) {
    const bool unknown = topology.listing == ViewListing::Capped || topology.listing == ViewListing::Refused;
    if (unknown || topology.serial != 0) recorder.NoteGpuCopyAliases(unknown ? 0u : topology.serial);
    recorder.NotePendingRead(begin, static_cast<std::size_t>(end - begin), Recorder::ReadKind::GpuCopy);
    for (const auto& [from, to] : topology.views) {
        if (from != begin || to != end) recorder.NotePendingRead(from, static_cast<std::size_t>(to - from), Recorder::ReadKind::GpuCopy);
    }
}

void flushStorageOverViews(std::uint64_t begin, std::uint64_t end, const char* reason) {
    const auto topology = guestTopology(begin, end);
    if (topology.listing != ViewListing::Listed) {
        StorageTexture::FlushPending(begin, static_cast<std::size_t>(end - begin), nullptr, reason);
        if (topology.listing == ViewListing::Unwatched) return;
        if (topologyProfiled()) topologyCounts().unlistedFlushes.fetch_add(1, std::memory_order_relaxed);
        constexpr auto entireSpace = std::numeric_limits<std::size_t>::max();
        auto pending = LiveShadowedRanges(0u, entireSpace, PublishScope::Whole);
        for (auto& range : pending) range.second -= range.first;
        StorageTexture::AppendPendingRanges(0u, entireSpace, pending);
        std::ranges::sort(pending);
        pending.erase(std::unique(pending.begin(), pending.end()), pending.end());
        for (const auto& [address, bytes] : pending) {
            if (begin <= address && address + bytes <= end) continue;
            const auto candidates = guestTopology(address, address + bytes);
            if (candidates.listing == ViewListing::Unwatched) continue;
            if (candidates.listing == ViewListing::Listed && std::ranges::none_of(candidates.views, [&](const auto& view) { return view.first < end && begin < view.second; })) continue;
            StorageTexture::FlushPending(address, static_cast<std::size_t>(bytes), nullptr, reason);
        }
        return;
    }
    for (const auto& [from, to] : topology.views) StorageTexture::FlushPending(from, static_cast<std::size_t>(to - from), nullptr, reason);
}

bool otherViewsUnchanged(const GuestTopology& topology, std::uint64_t begin, std::uint64_t end, std::uint64_t generation) {
    for (const auto& [from, to] : topology.views) {
        if (from == begin && to == end) continue;
        const auto bytes = static_cast<std::size_t>(to - from);
        static_cast<void>(GuestMemory::CollectWrites(from, bytes));
        if (!GuestMemory::UnchangedSince(from, bytes, generation)) return false;
    }
    return true;
}

std::uint64_t newestViewNote(const Recorder& recorder, const GuestViews& views) {
    std::uint64_t newest = 0;
    for (const auto& [from, to] : views) newest = std::max(newest, recorder.NewestWriteNote(from, static_cast<std::size_t>(to - from)));
    return newest;
}

bool writesOtherView(const GuestViews& views, std::uint64_t begin, std::uint64_t end, std::span<const std::pair<std::uint64_t, std::uint64_t>> written) {
    for (const auto& [from, to] : views) {
        for (const auto& [low, high] : {std::pair{from, std::min(to, begin)}, std::pair{std::max(from, end), to}}) {
            if (low >= high) continue;
            if (std::any_of(written.begin(), written.end(), [&](const auto& range) { return range.first < high && low < range.second; })) return true;
        }
    }
    return false;
}

bool carriedShadowsEnabled() {
    static const bool enabled = std::getenv("APS5_NO_CARRIED_SHADOWS") == nullptr;
    return enabled;
}


struct CarriedShadow;
using CarriedMap = std::map<std::pair<std::uint64_t, std::uint64_t>, CarriedShadow>;
using CarriedRecency = std::list<CarriedMap::iterator>;

struct CarriedShadow {
    std::shared_ptr<Buffer> buffer;
    VkDevice device = VK_NULL_HANDLE;
    std::uint64_t recorderId = 0;
    std::uint64_t importSerial = 0;
    std::uint64_t note = 0;
    std::uint64_t generation = 0;
    std::uint64_t aliasGeneration = 0;
    GuestTopology topology;
    CarriedRecency::iterator recent{};
};

struct CarriedShadows {
    static constexpr std::size_t MaxEntries = 1024;
    static constexpr std::uint64_t MaxBytes = std::uint64_t{512} << 20u;
    AgcDriver::Mutex mutex;
    CarriedMap entries;
    CarriedRecency recency;
    std::uint64_t bytes = 0;
};

CarriedShadows& Carried() {
    static CarriedShadows shadows;
    return shadows;
}

void clearCarriedShadows(VkDevice device) {
    auto& shadows = Carried();
    std::lock_guard lock(shadows.mutex);
    for (auto entry = shadows.entries.begin(); entry != shadows.entries.end();) {
        if (entry->second.device != device) {
            ++entry;
            continue;
        }
        shadows.bytes -= entry->first.second - entry->first.first;
        shadows.recency.erase(entry->second.recent);
        entry = shadows.entries.erase(entry);
    }
}

CarriedShadow takeCarriedShadow(const Context& context, const Recorder& recorder, std::uint64_t begin, std::uint64_t end) {
    if (!carriedShadowsEnabled()) return {};
    auto& shadows = Carried();
    CarriedShadow shadow;
    {
        std::lock_guard lock(shadows.mutex);
        const auto found = shadows.entries.find({begin, end});
        if (found == shadows.entries.end()) return {};
        shadow = std::move(found->second);
        shadows.bytes -= end - begin;
        shadows.recency.erase(shadow.recent);
        shadows.entries.erase(found);
    }
    const auto bytes = static_cast<std::size_t>(end - begin);
    if (shadow.device != context.device || shadow.recorderId != recorder.Id() || shadow.note == 0) return {};
    const auto topology = guestTopology(begin, end);
    if (topology.listing != ViewListing::Listed) {
        return {};
    }
    if (topology != shadow.topology) {
        return {};
    }
    if (newestViewNote(recorder, topology.views) != shadow.note) {
        return {};
    }
    if (shadow.importSerial == 0 || HostImportSerial(context, begin, bytes, false) != shadow.importSerial) {
        return {};
    }
    const auto acceptedGeneration = GuestMemory::TrackerGeneration();
    static_cast<void>(GuestMemory::CollectWrites(begin, bytes));
    if (!GuestMemory::UnchangedSince(begin, bytes, shadow.generation)) {
        return {};
    }
    if (!otherViewsUnchanged(topology, begin, end, shadow.aliasGeneration)) {
        return {};
    }
    shadow.aliasGeneration = acceptedGeneration;
    return shadow;
}


struct StagedCopyBack {
    const std::shared_ptr<Buffer>& buffer;
    const std::shared_ptr<Buffer>& snapshot;
    VkBuffer copySource;
    std::uint64_t copySourceBase;
    VkDeviceAddress copySourceAddress;
    std::uint64_t begin;
    std::uint64_t end;
};

void recordStagedCopyBack(const Context& context, Recorder& recorder, VkCommandBuffer commands, const StagedCopyBack& staged, std::uint64_t from, std::uint64_t to) {
    auto whole = from;
    auto wholeEnd = to;
    const bool addressed = addressedChangedCopyBacks(context);
    if (staged.snapshot != nullptr && (addressed ? staged.copySourceAddress != 0 : staged.copySource != VK_NULL_HANDLE) && staged.begin % 4u == 0 && staged.copySourceBase % 4u == 0) {
        const auto alignedFrom = (from + 3u) & ~std::uint64_t{3};
        const auto alignedTo = to & ~std::uint64_t{3};
        static const bool traceDivergence = std::getenv("APS5_TRACE_COPY_BACK") != nullptr;
        std::shared_ptr<Buffer> counter;
        if (traceDivergence && alignedFrom < alignedTo) {
            counter = std::make_shared<Buffer>(context, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | (addressed ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u));
            std::memset(counter->Bytes().data(), 0, 16);
        }
        const auto dwords = static_cast<std::uint32_t>((alignedTo - alignedFrom) / 4u);
        const auto recordChanged = [&] {
            if (addressed) return recorder.RecordChangedCopy(commands, staged.buffer->DeviceAddress() + (alignedFrom - staged.begin), staged.snapshot->DeviceAddress() + (alignedFrom - staged.begin), staged.copySourceAddress + (alignedFrom - staged.copySourceBase), dwords, counter != nullptr ? counter->DeviceAddress() : 0);
            return recorder.RecordBoundChangedCopy(commands, {staged.buffer->Handle(), alignedFrom - staged.begin}, {staged.snapshot->Handle(), alignedFrom - staged.begin}, {staged.copySource, alignedFrom - staged.copySourceBase}, dwords, counter != nullptr ? counter->Handle() : VK_NULL_HANDLE);
        };
        if (alignedFrom < alignedTo && recordChanged()) {
            if (counter != nullptr) {
                recorder.Keep(counter);
                recorder.OnComplete([counter, alignedFrom, alignedTo, regionBegin = staged.begin, regionEnd = staged.end] {
                    std::uint32_t diverged = 0;
                    std::memcpy(&diverged, counter->Bytes().data(), sizeof(diverged));
                    static const bool alwaysCopy = std::getenv("APS5_CHANGED_COPY_ALWAYS") != nullptr;
                    if (diverged != 0) std::fprintf(stderr, "[copy-back] 0x%llx+0x%llx (region 0x%llx+0x%llx): %u dwords where the shader and the CPU changed the same bytes; %s\n", static_cast<unsigned long long>(alignedFrom), static_cast<unsigned long long>(alignedTo - alignedFrom), static_cast<unsigned long long>(regionBegin), static_cast<unsigned long long>(regionEnd - regionBegin), diverged, alwaysCopy ? "the shader's bytes were stored (APS5_CHANGED_COPY_ALWAYS)" : "the CPU's bytes were kept");
                });
            }
            if (from < alignedFrom) CopyBuffer(context, commands, staged.buffer->Handle(), from - staged.begin, staged.copySource, from - staged.copySourceBase, alignedFrom - from);
            if (alignedTo < to) CopyBuffer(context, commands, staged.buffer->Handle(), alignedTo - staged.begin, staged.copySource, alignedTo - staged.copySourceBase, to - alignedTo);
            whole = wholeEnd;
            recorder.Keep(staged.snapshot);
        }
    }
    if (whole < wholeEnd) CopyBuffer(context, commands, staged.buffer->Handle(), whole - staged.begin, staged.copySource, whole - staged.copySourceBase, wholeEnd - whole);
    recorder.Keep(staged.buffer);
}

struct PassShadow {
    VkDevice device = VK_NULL_HANDLE;
    std::uint64_t recorderId = 0;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    std::shared_ptr<Buffer> buffer;
    std::shared_ptr<Buffer> snapshot;
    VkBuffer copySource = VK_NULL_HANDLE;
    std::uint64_t copySourceBase = 0;
    VkDeviceAddress copySourceAddress = 0;
    std::uint64_t importSerial = 0;
    std::uint64_t note = 0;
    std::uint64_t generation = 0;
    std::uint64_t aliasGeneration = 0;
    GuestTopology topology;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> owed;
    std::weak_ptr<void> owedToken;
};

struct SharedShadow {
    std::weak_ptr<Buffer> buffer;
    VkDevice device = VK_NULL_HANDLE;
    VkBufferUsageFlags usage = 0;
};

struct PassShadows {
    static constexpr std::size_t MaxEntries = 256;
    static constexpr std::uint64_t MaxBytes = std::uint64_t{256} << 20u;
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::shared_ptr<PassShadow>> entries;
    std::map<std::pair<std::uint64_t, std::uint64_t>, SharedShadow> shared;
};

PassShadows& Passes() {
    static PassShadows shadows;
    return shadows;
}

std::atomic<std::uint64_t> passShadowsJoined{0};
std::atomic<std::uint64_t> passShadowsDeferred{0};
std::atomic<std::uint64_t> passShadowsLanded{0};
std::atomic<std::uint64_t> passShadowsShared{0};

void clearPassShadows(VkDevice device) {
    auto& shadows = Passes();
    std::lock_guard lock(shadows.mutex);
    std::erase_if(shadows.entries, [&](const auto& entry) { return entry.second->device == device; });
    std::erase_if(shadows.shared, [&](const auto& entry) { return entry.second.device == device; });
}

std::shared_ptr<Buffer> sharedStagingBuffer(const Context& context, std::uint64_t begin, std::uint64_t end, VkBufferUsageFlags usage) {
    auto& shadows = Passes();
    const std::pair key{begin, end};
    const auto live = [&]() -> std::shared_ptr<Buffer> {
        const auto found = shadows.shared.find(key);
        if (found == shadows.shared.end() || found->second.device != context.device || found->second.usage != usage) return nullptr;
        return found->second.buffer.lock();
    };
    {
        std::lock_guard lock(shadows.mutex);
        if (auto buffer = live()) {
            passShadowsShared.fetch_add(1, std::memory_order_relaxed);
            return buffer;
        }
    }
    auto made = stagingBuffer(context, static_cast<std::size_t>(end - begin), usage);
    if (made == nullptr) return nullptr;
    std::lock_guard lock(shadows.mutex);
    if (auto buffer = live()) {
        passShadowsShared.fetch_add(1, std::memory_order_relaxed);
        return buffer;
    }
    std::erase_if(shadows.shared, [](const auto& entry) { return entry.second.buffer.expired(); });
    shadows.shared[key] = SharedShadow{made, context.device, usage};
    return made;
}

void forgetPassShadow(std::uint64_t begin, std::uint64_t end) {
    auto& shadows = Passes();
    std::lock_guard lock(shadows.mutex);
    shadows.entries.erase(std::pair{begin, end});
}

void rememberPassShadow(const std::shared_ptr<PassShadow>& shadow) {
    auto& shadows = Passes();
    std::lock_guard lock(shadows.mutex);
    shadows.entries[{shadow->begin, shadow->end}] = shadow;
    std::uint64_t bytes = 0;
    for (const auto& [range, entry] : shadows.entries) bytes += 2u * (range.second - range.first);
    if (shadows.entries.size() <= PassShadows::MaxEntries && bytes <= PassShadows::MaxBytes) return;
    shadows.entries.clear();
    shadows.entries[{shadow->begin, shadow->end}] = shadow;
}

std::shared_ptr<PassShadow> currentPassShadow(const Context& context, const Recorder& recorder, std::uint64_t begin, std::uint64_t end, const Buffer& buffer, VkBuffer copySource, std::uint64_t copySourceBase) {
    std::shared_ptr<PassShadow> shadow;
    {
        auto& shadows = Passes();
        std::lock_guard lock(shadows.mutex);
        const auto found = shadows.entries.find({begin, end});
        if (found == shadows.entries.end()) return nullptr;
        shadow = found->second;
    }
    const auto bytes = static_cast<std::size_t>(end - begin);
    if (shadow->device != context.device || shadow->recorderId != recorder.Id() || shadow->buffer == nullptr || shadow->snapshot == nullptr || shadow->buffer->Handle() != buffer.Handle()) return nullptr;
    if (shadow->copySource != copySource || shadow->copySourceBase != copySourceBase) return nullptr;
    if (!shadow->owed.empty() && shadow->owedToken.expired()) return nullptr;
    if (shadow->note == 0) return nullptr;
    const auto topology = guestTopology(begin, end);
    if (topology.listing != ViewListing::Listed || topology != shadow->topology || newestViewNote(recorder, topology.views) != shadow->note) return nullptr;
    if (shadow->importSerial == 0 || HostImportSerial(context, begin, bytes, false) != shadow->importSerial) return nullptr;
    const auto acceptedGeneration = GuestMemory::TrackerGeneration();
    static_cast<void>(GuestMemory::CollectWrites(begin, bytes));
    if (!GuestMemory::UnchangedSince(begin, bytes, shadow->generation) || !otherViewsUnchanged(topology, begin, end, shadow->aliasGeneration)) return nullptr;
    shadow->aliasGeneration = acceptedGeneration;
    return shadow;
}

void reportPassStaging() {
    static std::atomic<std::int64_t> reported{0};
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = reported.load();
    if (nowMs - last < 10000 || !reported.compare_exchange_strong(last, nowMs)) return;
    AgcDriver::ProfilePrint_nid_no_patch("[buffers] pass staging: %llu uses joined a resident shadow, %llu armed one, %llu copy-backs landed at a pass end, %llu builds bound a shared shadow\n", static_cast<unsigned long long>(passShadowsJoined.load()), static_cast<unsigned long long>(passShadowsDeferred.load()), static_cast<unsigned long long>(passShadowsLanded.load()), static_cast<unsigned long long>(passShadowsShared.load()));
}

void recordPassShadowCopyBack(const Context& context, PassShadow& shadow, Recorder& recorder) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    auto owed = std::move(shadow.owed);
    shadow.owed.clear();
    shadow.owedToken.reset();
    if (owed.empty()) return;
    VkAccessFlags covered = 0;
    const auto commands = recorder.Commands(PassBreak::WriteBack, &covered);
    const auto timing = recorder.BeginGpuTiming(StagingCopyBackKey);
    constexpr BarrierMask leading{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
    if (!Recorder::ElideCovered(Recorder::CommandClass::StagingOut, leading, covered)) {
        RecordMemoryBarrier(context, commands, leading.srcStage, leading.dstStage, leading.srcAccess, leading.dstAccess);
        Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    }
    std::uint64_t copiedBytes = 0;
    for (const auto& [from, to] : owed) {
        recordStagedCopyBack(context, recorder, commands, StagedCopyBack{shadow.buffer, shadow.snapshot, shadow.copySource, shadow.copySourceBase, shadow.copySourceAddress, shadow.begin, shadow.end}, from, to);
        copiedBytes += to - from;
        AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::StagingCopyBack, to - from);
        if (profile) {
            Copies().gpuCopyBacks.fetch_add(1, std::memory_order_relaxed);
            Copies().gpuCopyBackBytes.fetch_add(to - from, std::memory_order_relaxed);
            Copies().stagedOutBytes.fetch_add(to - from, std::memory_order_relaxed);
        }
    }
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    for (const auto& [from, to] : owed) CopyBuffer(context, commands, shadow.buffer->Handle(), from - shadow.begin, shadow.snapshot->Handle(), from - shadow.begin, to - from);
    recorder.Keep(shadow.snapshot);
    if (Recorder::BarrierValidate()) recorder.NoteAccess(Recorder::CommandClass::StagingOut, Recorder::Access{{}, owed, {}, VK_PIPELINE_STAGE_TRANSFER_BIT});
    constexpr VkAccessFlags copiedAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, copiedAccess);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    recorder.MarkCovered(copiedAccess);
    recorder.EndGpuTiming(timing, copiedBytes);
    passShadowsLanded.fetch_add(1, std::memory_order_relaxed);
    if (profile) reportPassStaging();
}

void owePassShadow(Recorder& recorder, const Context& context, const std::shared_ptr<PassShadow>& shadow) {
    if (!shadow->owedToken.expired()) return;
    if (!recorder.RenderPassOpen()) {
        recordPassShadowCopyBack(context, *shadow, recorder);
        return;
    }
    const auto token = std::make_shared<int>(0);
    shadow->owedToken = token;
    recorder.AfterRenderPass([context, shadow, token](Recorder& after) {
        static_cast<void>(token);
        recordPassShadowCopyBack(context, *shadow, after);
    });
}

void addOwedRange(std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges, std::uint64_t begin, std::uint64_t end) {
    ranges.emplace_back(begin, end);
    std::sort(ranges.begin(), ranges.end());
    std::size_t out = 0;
    for (std::size_t index = 0; index < ranges.size(); ++index) {
        const auto range = ranges[index];
        if (out != 0 && range.first <= ranges[out - 1].second) ranges[out - 1].second = std::max(ranges[out - 1].second, range.second);
        else ranges[out++] = range;
    }
    ranges.resize(out);
}

}

std::uint64_t GuestBufferMemory::CarriedShadowCopies() {
    return carriedShadowCopies.load(std::memory_order_relaxed);
}

GuestBufferMemory::PassStagingCounts GuestBufferMemory::PassStagingTotals() {
    return {passShadowsJoined.load(std::memory_order_relaxed), passShadowsDeferred.load(std::memory_order_relaxed), passShadowsLanded.load(std::memory_order_relaxed), passShadowsShared.load(std::memory_order_relaxed)};
}

std::shared_ptr<Buffer> GuestBufferMemory::regionShadow(Region& region, bool addressable) const {
    const auto usage = gpuCopyUsage(context, addressable);
    region.sharedShadow = !region.residentOnly && passStaging && !addressable && RuntimeSwitches::Set(RuntimeSwitch::PassStaging);
    if (region.sharedShadow) return sharedStagingBuffer(context, region.begin, region.end, usage);
    if (region.residentOnly && !residentSnapshot(region)) {
        residentRefuse(region.begin, region.end);
        unstageResident(region);
        return nullptr;
    }
    region.buffer = residentBuffer(context, region.begin, region.end, region.residentOnly);
    region.resident = region.buffer != nullptr;
    if (!region.residentOnly) return region.resident ? region.buffer : stagingBuffer(context, static_cast<std::size_t>(region.end - region.begin), usage);
    if (region.resident && !(addressedChangedCopyBacks(context) && region.buffer->DeviceAddress() == 0)) return region.buffer;
    residentRefuse(region.begin, region.end);
    region.buffer.reset();
    unstageResident(region);
    return nullptr;
}

bool GuestBufferMemory::residentSnapshot(Region& region) const {
    const bool addressed = addressedChangedCopyBacks(context);
    if (region.shadowCopy == nullptr) region.shadowCopy = region.releasedShadowCopy.lock();
    if (region.shadowCopy == nullptr) region.shadowCopy = changedCopySnapshot(context, static_cast<std::size_t>(region.end - region.begin), addressed);
    if (region.shadowCopy != nullptr && addressed && region.shadowCopy->DeviceAddress() == 0) region.shadowCopy = nullptr;
    return region.shadowCopy != nullptr;
}

bool GuestBufferMemory::stageResident(Region& region, const HostImport* entry, bool addressable) const {
    bool changedCopy = false;
    if (entry != nullptr) {
        const auto start = HostImportBufferStart(*entry);
        changedCopy = start.guest % 4u == 0 && (addressedChangedCopyBacks(context) ? start.device != 0 : entry->buffer != VK_NULL_HANDLE);
    }
    if (changedCopy && ((region.deviceLocal && region.buffer != nullptr && region.shadowCopy != nullptr) || regionShadow(region, addressable) != nullptr)) return true;
    residentRefuse(region.begin, region.end);
    region.unstaged = true;
    return false;
}

void GuestBufferMemory::unstageResident(Region& region) const {
    if (region.deviceLocal) region.buffer.reset();
    region.deviceLocal = false;
    region.resident = false;
    region.shadowCopy = nullptr;
}

bool GuestBufferMemory::joinPassShadows(Recorder& recorder, std::span<Region* const> copies) {
    if (!passStaging || !RuntimeSwitches::Set(RuntimeSwitch::PassStaging)) return false;
    std::vector<std::shared_ptr<PassShadow>> joined;
    joined.reserve(copies.size());
    for (const auto* region : copies) {
        if (!region->deviceLocal || !region->sharedShadow || region->buffer == nullptr || region->sparse || region->mirror != nullptr || region->bufferEnd != 0) break;
        auto shadow = currentPassShadow(context, recorder, region->begin, region->end, *region->buffer, region->copySource, region->copySourceBase);
        if (shadow == nullptr) break;
        joined.push_back(std::move(shadow));
    }
    if (copies.empty() || joined.size() != copies.size()) {
        for (const auto* region : copies) forgetPassShadow(region->begin, region->end);
        return false;
    }
    for (std::size_t index = 0; index < copies.size(); ++index) {
        auto* region = copies[index];
        region->carriedAliasGeneration = joined[index]->aliasGeneration;
        region->passShadow = std::move(joined[index]);
        region->copiedBack = true;
        region->shadowCopy = nullptr;
        region->snapshot.clear();
        recorder.Keep(region->buffer);
        noteReadOverViews(recorder, guestTopology(region->begin, region->end), region->begin, region->end);
    }
    passShadowsJoined.fetch_add(copies.size(), std::memory_order_relaxed);
    return true;
}

void GuestBufferMemory::DeferCopyBacks(Recorder& recorder) {
    if (!uploaded || committed || !passStaging) return;
    const bool defer = RuntimeSwitches::Set(RuntimeSwitch::PassStaging) && recorder.RenderPassOpen() && changedCopyBacks(context);
    const bool addressed = addressedChangedCopyBacks(context);
    for (auto& region : regions) {
        if (!region.gpuCopy || !region.deviceLocal) continue;
        auto shadow = std::static_pointer_cast<PassShadow>(region.passShadow);
        if (shadow == nullptr) {
            if (!defer || region.copiedBack || !region.sharedShadow || region.buffer == nullptr || region.shadowCopy == nullptr || region.sparse || region.mirror != nullptr || region.bufferEnd != 0) continue;
            if (region.begin % 4u != 0 || region.copySourceBase % 4u != 0 || (addressed ? region.copySourceAddress == 0 : region.copySource == VK_NULL_HANDLE)) continue;
            shadow = std::make_shared<PassShadow>();
            shadow->device = context.device;
            shadow->recorderId = recorder.Id();
            shadow->begin = region.begin;
            shadow->end = region.end;
            shadow->buffer = region.buffer;
            shadow->snapshot = std::move(region.shadowCopy);
            shadow->copySource = region.copySource;
            shadow->copySourceBase = region.copySourceBase;
            shadow->copySourceAddress = region.copySourceAddress;
            region.shadowCopy = nullptr;
            region.releasedShadowCopy.reset();
            region.passShadow = shadow;
            region.copiedBack = true;
            rememberPassShadow(shadow);
            passShadowsDeferred.fetch_add(1, std::memory_order_relaxed);
        }
        for (const auto& [begin, end] : writes) {
            const auto from = std::max(begin, region.begin);
            const auto to = std::min(end, region.end);
            if (from < to) addOwedRange(shadow->owed, from, to);
        }
        owePassShadow(recorder, context, shadow);
    }
}

void GuestBufferMemory::NotePassShadows(const Recorder& recorder, std::span<const std::pair<std::uint64_t, std::uint64_t>> reach) {
    if (!passStaging) return;
    for (auto& region : regions) {
        const auto shadow = std::static_pointer_cast<PassShadow>(std::exchange(region.passShadow, nullptr));
        if (shadow == nullptr) continue;
        const auto bytes = static_cast<std::size_t>(region.end - region.begin);
        shadow->importSerial = HostImportSerial(context, region.begin, bytes, false);
        shadow->topology = guestTopology(region.begin, region.end);
        const bool published = shadow->topology.listing == ViewListing::Listed && !writesOtherView(shadow->topology.views, region.begin, region.end, writes) && !writesOtherView(shadow->topology.views, region.begin, region.end, reach);
        shadow->note = published ? newestViewNote(recorder, shadow->topology.views) : 0;
        if (shadow->generation == 0) {
            shadow->generation = GuestMemory::CollectWrites(region.begin, bytes);
            shadow->aliasGeneration = region.carriedAliasGeneration.value_or(shadow->generation);
        } else {
            shadow->generation = GuestMemory::TrackerGeneration();
        }
    }
}

void GuestBufferMemory::NoteCarriedShadows(const Recorder& recorder, std::span<const std::pair<std::uint64_t, std::uint64_t>> reach) const {
    if (!carriedShadowsEnabled()) return;
    auto& shadows = Carried();
    const auto forget = [&](const Region& region) {
        std::lock_guard lock(shadows.mutex);
        const auto found = shadows.entries.find({region.begin, region.end});
        if (found == shadows.entries.end()) return;
        shadows.bytes -= region.end - region.begin;
        shadows.recency.erase(found->second.recent);
        shadows.entries.erase(found);
    };
    std::uint64_t generation = 0;
    for (const auto& region : regions) {
        if (!region.gpuCopy || !region.deviceLocal || !region.copiedBack || region.buffer == nullptr || region.sparse || region.mirror != nullptr || region.bufferEnd != 0 || region.resident) continue;
        const auto bytes = region.end - region.begin;
        const auto serial = HostImportSerial(context, region.begin, static_cast<std::size_t>(bytes), false);
        if (serial == 0) {
            forget(region);
            continue;
        }
        if (generation == 0) generation = GuestMemory::TrackerGeneration();
        auto topology = guestTopology(region.begin, region.end);
        if (topology.listing != ViewListing::Listed) {
            forget(region);
            continue;
        }
        if (writesOtherView(topology.views, region.begin, region.end, writes) || writesOtherView(topology.views, region.begin, region.end, reach)) {
            forget(region);
            continue;
        }
        const auto note = newestViewNote(recorder, topology.views);
        std::lock_guard lock(shadows.mutex);
        const std::pair<std::uint64_t, std::uint64_t> key{region.begin, region.end};
        const auto aliasGeneration = region.carriedAliasGeneration.value_or(generation);
        if (const auto entry = shadows.entries.find(key); entry != shadows.entries.end()) {
            const auto recent = entry->second.recent;
            shadows.recency.splice(shadows.recency.end(), shadows.recency, recent);
            entry->second = {region.buffer, context.device, recorder.Id(), serial, note, generation, aliasGeneration, std::move(topology), recent};
        } else {
            CarriedRecency node;
            node.emplace_back();
            const auto [inserted, added] = shadows.entries.try_emplace(key, CarriedShadow{region.buffer, context.device, recorder.Id(), serial, note, generation, aliasGeneration, std::move(topology), node.begin()});
            node.front() = inserted;
            shadows.recency.splice(shadows.recency.end(), node);
            shadows.bytes += bytes;
        }
        while (!shadows.recency.empty() && (shadows.entries.size() > CarriedShadows::MaxEntries || shadows.bytes > CarriedShadows::MaxBytes)) {
            const auto oldest = shadows.recency.front();
            shadows.recency.pop_front();
            shadows.bytes -= oldest->first.second - oldest->first.first;
            shadows.entries.erase(oldest);
        }
    }
}

void GuestBufferMemory::recordGpuCopies(std::span<Region* const> copies, bool addressable, bool fresh) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    static const bool capture = std::getenv("APS5_CAPTURE_GPU_COPIES") != nullptr;
    Require(!capture || CaptureTrace::Enabled(), "GPU copy capture requires APS5_CAPTURE_TRACE");
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr, "GPU buffer copies need an active recorder");
    for (const auto* region : copies) {
        const auto topology = guestTopology(region->begin, region->end);
        if (topology.listing == ViewListing::Listed) {
            for (const auto& [from, to] : topology.views) {
                recorder->FlushKeyStoresOverlapping(from, static_cast<std::size_t>(to - from));
                recorder->FlushStoresOverlapping(from, static_cast<std::size_t>(to - from));
            }
        } else if (topology.listing == ViewListing::Unwatched) {
            recorder->FlushKeyStoresOverlapping(region->begin, static_cast<std::size_t>(region->end - region->begin));
            recorder->FlushStoresOverlapping(region->begin, static_cast<std::size_t>(region->end - region->begin));
        } else {
            if (recorder->HasQueuedKeyStores()) recorder->FlushKeyStores();
            if (recorder->HasQueuedStores()) recorder->FlushStores();
        }
    }
    if (!capture && joinPassShadows(*recorder, copies)) return;
    VkAccessFlags covered = 0;
    bool inRun = false;
    std::vector<Recorder::RunAccess> runAccesses;
    const bool canShareStaging = passStaging && !addressable && RuntimeSwitches::Set(RuntimeSwitch::PassStaging);
    const auto runKey = !canShareStaging && Recorder::DispatchOverlapEnabled() && recorder->RunOpen() ? Recorder::PeekUnorderedDispatch() : 0u;
    if (runKey != 0) RunAccesses(runAccesses);
    const auto commands = runKey != 0 ? recorder->RunCommands(runKey, this, runAccesses, inRun, &covered, PassBreak::Upload) : recorder->Commands(PassBreak::Upload, &covered);
    const auto timing = recorder->BeginGpuTiming(StagingCopyInKey);
    if (Recorder::BarrierValidate()) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> reads;
        for (const auto* region : copies) reads.emplace_back(region->begin, region->end);
        recorder->NoteAccess(Recorder::CommandClass::StagingIn, Recorder::Access{reads, {}, {}, VK_PIPELINE_STAGE_TRANSFER_BIT});
    }
    constexpr auto& leading = StagedBufferCopyBarrier;
    if (!inRun && (canShareStaging || !Recorder::ElideCovered(Recorder::CommandClass::StagingIn, leading, covered))) {
        RecordMemoryBarrier(context, commands, leading.srcStage, leading.dstStage, leading.srcAccess, leading.dstAccess);
        Recorder::CountBarriers(Recorder::CommandClass::StagingIn);
    }
    bool stagedAny = false;
    std::uint64_t copiedBytes = 0;
    for (auto* region : copies) {
        const auto bytes = region->end - region->begin;
        copiedBytes += bytes;
        if (region->buffer == nullptr) {
            // Not made by UploadPrepare (the registry was stale then): made here, under the lock.
            const auto allocateStart = std::chrono::steady_clock::now();
            if (region->deviceLocal) region->buffer = regionShadow(*region, addressable);
            if (region->buffer == nullptr) {
                // Or no shadow to be had: a host copy serves the region instead, aligned or not.
                region->deviceLocal = false;
                region->unstaged = true;
                region->buffer = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), gpuCopyUsage(context, addressable), copyBufferProperties(false));
            }
            if (profile) allocateUs.fetch_add(microsecondsSince(allocateStart), std::memory_order_relaxed);
        }
        std::vector<std::byte> expected;
        const auto address = region->begin;
        const auto batch = static_cast<unsigned long long>(recorder->Submissions() + 1);
        const bool writable = WritesOverlap(address, static_cast<std::size_t>(bytes));
        const bool pendingHere = recorder->PendingWriteOverlaps(address, static_cast<std::size_t>(bytes));
        const auto readViews = writable || pendingHere ? GuestTopology{} : guestTopology(address, address + bytes);
        const bool pendingWriter = pendingHere || (!writable && (readViews.listing == ViewListing::Listed ? std::any_of(readViews.views.begin(), readViews.views.end(), [&](const auto& view) { return recorder->PendingWriteOverlaps(view.first, static_cast<std::size_t>(view.second - view.first)); }) : readViews.listing != ViewListing::Unwatched));
        std::shared_ptr<Buffer> inputSnapshot;
        auto copySource = region->copySource;
        auto copyOffset = region->begin - region->copySourceBase;
        Require(!region->resident || writable, "a resident range lost its descriptor write before its copy-in");
        if (!pendingWriter && !writable) {
            inputSnapshot = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            std::memcpy(inputSnapshot->Bytes().data(), reinterpret_cast<const void*>(address), static_cast<std::size_t>(bytes));
            copySource = inputSnapshot->Handle();
            copyOffset = 0;
            recorder->Keep(inputSnapshot, inputSnapshot->Bytes().size());
            CaptureTrace::Log("copy-input-snapshot batch=%llu address=%llx bytes=%llu", batch, static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes));
        }
        if (capture && bytes == 32) {
            CaptureTrace::Log("copy-input-candidate batch=%llu address=%llx bytes=%llu pendingWriter=%d writable=%d", batch, static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes), pendingWriter, writable);
            if (inputSnapshot != nullptr) {
                const auto snapshotBytes = inputSnapshot->Bytes();
                expected.assign(snapshotBytes.begin(), snapshotBytes.end());
            }
        }
        if (region->resident && region->deviceLocal && residentCurrent(region->begin, region->end, region->buffer, *recorder, pendingWriter)) {
            recorder->Keep(region->buffer);
            copiedBytes -= bytes;
            region->snapshot.clear();
            if (residentCopyHook != nullptr) residentCopyHook(region->begin, region->end, false);
            continue;
        }
        CarriedShadow carried;
        if (region->deviceLocal && inputSnapshot == nullptr && !region->sparse && region->mirror == nullptr && region->bufferEnd == 0 && !region->resident) carried = takeCarriedShadow(context, *recorder, region->begin, region->end);
        region->carriedAliasGeneration = carried.buffer != nullptr ? std::optional{carried.aliasGeneration} : std::nullopt;
        if (carried.buffer != nullptr) {
            carriedShadowCopies.fetch_add(1, std::memory_order_relaxed);
            if (carried.buffer->Handle() == region->buffer->Handle()) {
                recorder->Keep(region->buffer);
            } else if (fresh && (!addressable || carried.buffer->HasDeviceAddress()) && carried.buffer->Size() >= bytes) {
                region->buffer = carried.buffer;
                recorder->Keep(region->buffer);
            } else {
                recorder->Keep(carried.buffer);
                recorder->Keep(region->buffer);
                CopyBuffer(context, commands, carried.buffer->Handle(), 0, region->buffer->Handle(), 0, bytes);
            }
        } else {
            recorder->Keep(region->buffer);
            CopyBuffer(context, commands, copySource, copyOffset, region->buffer->Handle(), 0, bytes);
            AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::StagingCopyIn, bytes);
        }
        if (region->resident) {
            residentCopied(region->begin, region->end, region->buffer);
            if (residentCopyHook != nullptr) residentCopyHook(region->begin, region->end, true);
        }
        if (!expected.empty()) {
            auto readback = std::make_shared<Buffer>(context, expected.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            recorder->Keep(readback, readback->Bytes().size());
            RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            CopyBuffer(context, commands, region->buffer->Handle(), 0, readback->Handle(), 0, bytes);
            RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            recorder->OnComplete([readback, expected = std::move(expected), address, batch] {
                const auto actual = readback->Bytes();
                std::size_t changed = 0;
                for (std::size_t index = 0; index < expected.size(); ++index) {
                    if (expected[index] == actual[index]) continue;
                    ++changed;
                    CaptureTrace::Log("copy-input-byte batch=%llu address=%llx offset=%zu cpu=%02x gpu=%02x", batch, static_cast<unsigned long long>(address), index, std::to_integer<unsigned>(expected[index]), std::to_integer<unsigned>(actual[index]));
                }
                CaptureTrace::Log("copy-input-result batch=%llu address=%llx bytes=%zu changed=%zu", batch, static_cast<unsigned long long>(address), expected.size(), changed);
            });
        }
        if (inputSnapshot == nullptr) noteReadOverViews(*recorder, writable || pendingHere ? guestTopology(region->begin, region->end) : readViews, region->begin, region->end);
        region->snapshot.clear();
        if (region->deviceLocal) traceStaged(region->begin, region->end, region->atomic);
        if (profile) {
            Copies().gpuCopies.fetch_add(1, std::memory_order_relaxed);
            Copies().gpuCopyBytes.fetch_add(bytes, std::memory_order_relaxed);
            if (region->deviceLocal) {
                stagedAny = true;
                Copies().staged.fetch_add(1, std::memory_order_relaxed);
                Copies().stagedInBytes.fetch_add(bytes, std::memory_order_relaxed);
                if (region->atomic) Copies().stagedAtomic.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    std::vector<Region*> shadowed;
    for (auto* region : copies) {
        const auto bytes = static_cast<std::size_t>(region->end - region->begin);
        const bool addressed = addressedChangedCopyBacks(context);
        if (!changedCopyBacks(context) || (addressed && !region->buffer->HasDeviceAddress()) || !WritesOverlap(region->begin, bytes)) {
            region->shadowCopy = nullptr;
            continue;
        }
        if (region->shadowCopy == nullptr) region->shadowCopy = region->releasedShadowCopy.lock();
        if (region->shadowCopy == nullptr) region->shadowCopy = changedCopySnapshot(context, bytes, addressed);
        if (region->shadowCopy == nullptr) region->shadowCopy = hostCopySnapshot(context, bytes, addressed);
        if (region->shadowCopy == nullptr || (addressed && !region->shadowCopy->HasDeviceAddress())) {
            region->shadowCopy = nullptr;
            continue;
        }
        shadowed.push_back(region);
    }
    if (!shadowed.empty()) {
        RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        Recorder::CountBarriers(Recorder::CommandClass::StagingIn);
        for (auto* region : shadowed) {
            CopyBuffer(context, commands, region->buffer->Handle(), 0, region->shadowCopy->Handle(), 0, region->end - region->begin);
            recorder->Keep(region->shadowCopy);
        }
    }
    for (const auto* region : copies) Require(!(region->residentOnly && region->deviceLocal) || region->shadowCopy != nullptr, "a resident-only range was staged without its copy-back snapshot");
    if (stagedAny) reportStaging();
    // The copied bytes are visible to the shaders bound to the buffers, which may also store into
    // them. Every stage: dispatches and draws share this path, and draws run mesh, task and
    // tessellation shaders too (the batch's own barriers around dispatches are as wide).
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    Recorder::CountBarriers(Recorder::CommandClass::StagingIn);
    recorder->MarkCovered(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    recorder->EndGpuTiming(timing, copiedBytes);
}

namespace {

std::vector<std::pair<std::uint64_t, std::uint64_t>> mergeWrites(std::vector<std::pair<std::uint64_t, std::uint64_t>> writes);

struct AddressStoreTally {
    std::atomic<std::uint64_t> spanBytes{0};
    std::atomic<std::uint64_t> comparedBytes{0};
    std::atomic<std::uint64_t> copiedReferenceBytes{0};
    std::atomic<std::uint64_t> readReferenceBytes{0};
    std::atomic<std::uint64_t> gatheredBytes{0};
    std::atomic<std::uint64_t> spilledBytes{0};
    std::atomic<std::uint64_t> readbackBytes{0};
    std::atomic<std::uint64_t> maskedBytes{0};
};

AddressStoreTally& AddressStoreTallies() {
    static AddressStoreTally tally;
    return tally;
}

}

void GuestBufferMemory::RecordCopyBacks(Recorder& recorder) {
    if (!uploaded || committed) return;
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    // The written ranges, merged: a V# bound twice would otherwise copy the same bytes twice.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> merged;
    bool recording = false;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    auto timing = Recorder::NoTiming;
    std::uint64_t copiedBytes = 0;
    if (!writes.empty()) {
        auto sorted = writes;
        std::sort(sorted.begin(), sorted.end());
        for (const auto& range : sorted) {
            if (!merged.empty() && range.first < merged.back().second) merged.back().second = std::max(merged.back().second, range.second);
            else merged.push_back(range);
        }
    }
    const auto declaredReadbacks = addressStores ? mergeWrites(Pieces(writes.begin(), writes.begin() + static_cast<std::ptrdiff_t>(declaredWrites))) : Pieces{};
    for (const auto& [begin, end] : addressStores ? declaredReadbacks : merged) {
        const auto* found = owner(begin, end);
        if (found == nullptr || found->mirror == nullptr || !found->mirror->heap || !found->mirror->writable || found->mirror->resident == nullptr) continue;
        const auto& region = *found;
        {
            const auto from = begin;
            const auto to = std::min(end, servedEnd(region));
            if (from >= to || std::any_of(heapReadbacks.begin(), heapReadbacks.end(), [&](const auto& entry) { return entry.first == from; })) continue;
            if (!recording) {
                commands = recorder.Commands(PassBreak::WriteBack);
                timing = recorder.BeginGpuTiming(StagingCopyBackKey);
                RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
                recording = true;
            }
            heapReadbacks.emplace_back(from, region.mirror->resident->RecordReadback(commands, from, to - from));
            recorder.Keep(heapReadbacks.back().second);
            copiedBytes += to - from;
            if (addressStores) AddressStoreTallies().readbackBytes.fetch_add(to - from, std::memory_order_relaxed);
        }
    }
    for (auto& region : regions) {
        if (!region.gpuCopy || region.copiedBack) continue;
        for (const auto& [begin, end] : merged) {
            const auto from = std::max(begin, region.begin);
            const auto to = std::min(end, region.end);
            if (from >= to) continue;
            if (!recording) {
                VkAccessFlags covered = 0;
                commands = recorder.Commands(PassBreak::WriteBack, &covered);
                timing = recorder.BeginGpuTiming(StagingCopyBackKey);
                // The shader's stores into the buffer (whichever stage made them) precede the copy.
                constexpr BarrierMask leading{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
                if (!Recorder::ElideCovered(Recorder::CommandClass::StagingOut, leading, covered)) {
                    RecordMemoryBarrier(context, commands, leading.srcStage, leading.dstStage, leading.srcAccess, leading.dstAccess);
                    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
                }
                recording = true;
            }
            // Exactly the sub-range the shader may write, in place in the import: what the shader
            // would have stored there itself had the range been bindable.
            recordStagedCopyBack(context, recorder, commands, StagedCopyBack{region.buffer, region.shadowCopy, region.copySource, region.copySourceBase, region.copySourceAddress, region.begin, region.end}, from, to);
            copiedBytes += to - from;
            AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::StagingCopyBack, to - from);
            if (region.resident && residentShadowed(region.begin, region.end, region.buffer)) {
                auto readback = std::make_shared<Buffer>(context, to - from, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
                RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                CopyBuffer(context, commands, region.buffer->Handle(), from - region.begin, readback->Handle(), 0, to - from);
                RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                recorder.Keep(readback);
                recorder.OnComplete([begin = region.begin, end = region.end, buffer = region.buffer, from, readback] { residentCopiedBack(begin, end, buffer, from, *readback); });
            }
            if (profile) {
                Copies().gpuCopyBacks.fetch_add(1, std::memory_order_relaxed);
                Copies().gpuCopyBackBytes.fetch_add(to - from, std::memory_order_relaxed);
                if (region.deviceLocal) Copies().stagedOutBytes.fetch_add(to - from, std::memory_order_relaxed);
            }
        }
        // Only once its copies are recorded: a throw above leaves the region counted by
        // HasCopiedWrites, so the caller still registers the CPU write-back that stores the
        // staging bytes, instead of losing the shader's results.
        region.copiedBack = true;
        region.releasedShadowCopy = region.shadowCopy;
        region.shadowCopy = nullptr;
    }
    if (!recording) return;
    if (Recorder::BarrierValidate()) recorder.NoteAccess(Recorder::CommandClass::StagingOut, Recorder::Access{{}, merged, {}, VK_PIPELINE_STAGE_TRANSFER_BIT});
    // As a GPU label store or fill: visible to everything recorded after (shaders, transfers, an
    // indirect dispatch's arguments) and to the host once the batch completed; the caller's
    // pending-write note makes CPU readers wait for that.
    constexpr VkAccessFlags copiedAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, copiedAccess);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    recorder.MarkCovered(copiedAccess);
    recorder.EndGpuTiming(timing, copiedBytes);
}

VkDescriptorBufferInfo GuestBufferMemory::Descriptor(std::uint64_t address, std::size_t bytes, std::uint32_t& adjustment) const {
    Require(uploaded && !committed, "guest GPU memory is not available");
    Require(bytes != 0 && bytes <= std::numeric_limits<std::uint64_t>::max() - address, "invalid guest buffer view");
    const auto* found = owner(address, address + bytes);
    Require(found != nullptr, "guest buffer has no GPU owner");
    const auto& region = *found;
    const auto describe = [&](const char* what) {
        char text[256];
        std::snprintf(text, sizeof(text), "guest buffer view 0x%llx+0x%llx %s its GPU owner 0x%llx-0x%llx (buffer %d, direct %d, mirror %d)", static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes), what, static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(region.end), region.buffer != nullptr, region.direct != nullptr, region.mirror != nullptr);
        return std::string(text);
    };
    if (!(address >= region.begin && address + bytes <= region.end && (region.buffer != nullptr || region.direct != nullptr || region.mirror != nullptr))) Require(false, describe("exceeds"));
    const auto base = region.direct != nullptr ? region.direct->base - region.direct->lead : region.mirror != nullptr ? mirrorStart(*region.mirror) : region.begin;
    const auto offset = address - base;
    Require(context.limits.minStorageBufferOffsetAlignment != 0, "no storage buffer offset alignment");
    Require(base % 4 == 0, "a guest buffer view in a GPU owner that does not start at a DWORD boundary is not implemented");
    adjustment = static_cast<std::uint32_t>(offset % std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, 4));
    auto range = ViewBytes(bytes, adjustment);
    const auto end = region.direct != nullptr ? region.direct->base + region.direct->bytes : servedEnd(region);
    const bool cut = (region.direct == nullptr || region.runCut) && end < region.end;
    if (cut) {
        Require(address - adjustment < end, "guest buffer view starts past its copy");
        range = std::min<std::uint64_t>(range, end - (address - adjustment));
    }
    if (bytes <= context.limits.maxStorageBufferRange) range = std::min<std::uint64_t>(range, context.limits.maxStorageBufferRange & ~std::uint64_t{3});
    if (address - adjustment + range > end) Require(false, describe("rounded up to its view range exceeds"));
    Require(range <= context.limits.maxStorageBufferRange, "guest buffer view exceeds descriptor range limit");
    const auto handle = region.direct != nullptr ? region.direct->buffer : region.mirror != nullptr ? mirrorHandle(*region.mirror) : region.buffer->Handle();
    return {handle, offset - adjustment, range};
}

std::uint64_t GuestBufferMemory::ViewBytes(std::uint64_t bytes, std::uint32_t adjustment) {
    if (adjustment % 4 == 0) return bytes + adjustment;
    const auto dwords = adjustment / 4 + bytes / 4 + (adjustment % 4 + bytes % 4 + 3) / 4;
    Require(dwords <= std::numeric_limits<std::uint64_t>::max() / 4, "guest buffer view range overflow");
    return 4 * dwords;
}

ShaderRecompiler::BdaAbi::Range GuestBufferMemory::addressRange(const Region& region) {
    Require(region.buffer != nullptr || region.direct != nullptr || region.mirror != nullptr, "incomplete guest GPU upload");
    const auto address = region.direct != nullptr ? region.direct->address + (region.begin - region.direct->base) : region.mirror != nullptr ? mirrorAddress(*region.mirror) + (region.begin - region.mirror->base) : region.buffer->DeviceAddress();
    Require(region.end - region.begin <= std::numeric_limits<std::uint64_t>::max() - address, "GPU address range overflow");
    const auto permissions = ShaderRecompiler::BdaAbi::Read | (addressWritable(region) ? ShaderRecompiler::BdaAbi::Write : 0u);
    return {region.begin, region.direct != nullptr ? inPlaceEnd(region) : servedEnd(region), address, permissions, 0};
}

std::uint64_t GuestBufferMemory::servedEnd(const Region& region) {
    if (region.mirror != nullptr) return std::min(region.end, region.mirror->base + region.mirror->bytes);
    return region.bufferEnd != 0 ? region.bufferEnd : region.end;
}

namespace {

using AddressRange = ShaderRecompiler::BdaAbi::Range;

void AppendFrom(const AddressRange& range, std::uint64_t begin, std::uint64_t end, std::vector<AddressRange>& result) {
    if (begin >= end) return;
    auto part = range;
    part.begin = begin;
    part.end = end;
    part.deviceAddress += begin - range.begin;
    result.push_back(part);
}

void AppendDisjoint(const std::vector<AddressRange>& ranges, std::vector<AddressRange>& result) {
    std::uint64_t reached = 0;
    for (const auto& range : ranges) {
        AppendFrom(range, std::max(range.begin, reached), range.end, result);
        reached = std::max(reached, range.end);
    }
}

void AppendUncovered(const std::vector<AddressRange>& ranges, const std::vector<AddressRange>& covering, std::vector<AddressRange>& result) {
    for (const auto& range : ranges) {
        auto cursor = range.begin;
        auto cover = std::partition_point(covering.begin(), covering.end(), [&](const AddressRange& candidate) { return candidate.end <= range.begin; });
        for (; cover != covering.end() && cover->begin < range.end && cursor < range.end; ++cover) {
            AppendFrom(range, cursor, std::min(cover->begin, range.end), result);
            cursor = std::max(cursor, cover->end);
        }
        AppendFrom(range, cursor, range.end, result);
    }
}

std::vector<AddressRange> MergeByBegin(const std::vector<AddressRange>& left, const std::vector<AddressRange>& right) {
    std::vector<AddressRange> merged;
    merged.reserve(left.size() + right.size());
    std::merge(left.begin(), left.end(), right.begin(), right.end(), std::back_inserter(merged), [](const AddressRange& first, const AddressRange& second) { return first.begin < second.begin; });
    return merged;
}

}

std::vector<ShaderRecompiler::BdaAbi::Range> GuestBufferMemory::spaceAddressRanges(std::span<const ShaderRecompiler::BdaAbi::Range> regionRanges) const {
    Require(space != nullptr && regionRanges.size() == regions.size(), "space BDA ranges need one range per region");
    std::vector<ShaderRecompiler::BdaAbi::Range> own;
    std::vector<ShaderRecompiler::BdaAbi::Range> overlays;
    own.reserve(regions.size());
    for (std::size_t index = 0; index < regions.size(); ++index) (regions[index].overlay ? overlays : own).push_back(regionRanges[index]);
    std::vector<ShaderRecompiler::BdaAbi::Range> uncovered;
    uncovered.reserve(own.size());
    AppendUncovered(own, space->ranges, uncovered);
    auto result = MergeByBegin(space->ranges, uncovered);
    if (!overlays.empty()) {
        std::sort(overlays.begin(), overlays.end(), [](const auto& left, const auto& right) { return left.begin < right.begin; });
        std::vector<ShaderRecompiler::BdaAbi::Range> cut;
        cut.reserve(result.size() + overlays.size());
        AppendUncovered(result, overlays, cut);
        result = MergeByBegin(cut, overlays);
    }
    return splitWrittenRanges(std::move(result));
}

std::vector<ShaderRecompiler::BdaAbi::Range> GuestBufferMemory::AddressRanges() const {
    Require(uploaded && !committed, "guest GPU address ranges are not available");
    std::vector<ShaderRecompiler::BdaAbi::Range> result;
    if (space != nullptr) {
        std::vector<ShaderRecompiler::BdaAbi::Range> regionRanges;
        regionRanges.reserve(regions.size());
        for (const auto& region : regions) regionRanges.push_back(addressRange(region));
        return spaceAddressRanges(regionRanges);
    } else if (regionsOverlap) {
        std::vector<ShaderRecompiler::BdaAbi::Range> live;
        std::vector<ShaderRecompiler::BdaAbi::Range> copies;
        std::vector<ShaderRecompiler::BdaAbi::Range> overlays;
        for (const auto& region : regions) {
            if (region.overlay) overlays.push_back(addressRange(region));
            else (region.direct != nullptr || region.mirror != nullptr ? live : copies).push_back(addressRange(region));
        }
        std::vector<ShaderRecompiler::BdaAbi::Range> liveParts;
        AppendDisjoint(live, liveParts);
        std::vector<ShaderRecompiler::BdaAbi::Range> copyParts;
        AppendDisjoint(copies, copyParts);
        std::vector<ShaderRecompiler::BdaAbi::Range> uncovered;
        AppendUncovered(copyParts, liveParts, uncovered);
        result = MergeByBegin(liveParts, uncovered);
        if (!overlays.empty()) {
            std::sort(overlays.begin(), overlays.end(), [](const auto& left, const auto& right) { return left.begin < right.begin; });
            std::vector<ShaderRecompiler::BdaAbi::Range> overlayParts;
            AppendDisjoint(overlays, overlayParts);
            std::vector<ShaderRecompiler::BdaAbi::Range> cut;
            cut.reserve(result.size() + overlayParts.size());
            AppendUncovered(result, overlayParts, cut);
            result = MergeByBegin(cut, overlayParts);
        }
    } else {
        result.reserve(regions.size());
        for (const auto& region : regions) result.push_back(addressRange(region));
    }
    return splitWrittenRanges(std::move(result));
}

// The ranges with each runtime write's span split out as writable (and, for a heap mirror stored
// through addresses, masked or spilled per resident block). Device addresses only move by offsets
// within their range, so a template slot (see CachedAddressTable) carries through.
std::vector<ShaderRecompiler::BdaAbi::Range> GuestBufferMemory::splitWrittenRanges(std::vector<ShaderRecompiler::BdaAbi::Range> result) const {
    if (writes.empty()) return applyShadowOverlays(shadowOverlays, std::move(result));
    auto sortedWrites = writes;
    std::sort(sortedWrites.begin(), sortedWrites.end());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;
    for (const auto& interval : sortedWrites) {
        if (!intervals.empty() && interval.first <= intervals.back().second) intervals.back().second = std::max(intervals.back().second, interval.second);
        else intervals.push_back(interval);
    }
    std::vector<ShaderRecompiler::BdaAbi::Range> merged;
    merged.reserve(result.size() + intervals.size() * 2u);
    std::size_t firstWrite = 0;
    for (const auto& range : result) {
        if ((range.permissions & ShaderRecompiler::BdaAbi::Write) != 0u) {
            merged.push_back(range);
            continue;
        }
        while (firstWrite < intervals.size() && intervals[firstWrite].second <= range.begin) ++firstWrite;
        auto cursor = range.begin;
        const auto append = [&](std::uint64_t end, bool written) {
            if (cursor == end) return;
            auto part = range;
            part.begin = cursor;
            part.end = end;
            part.deviceAddress += cursor - range.begin;
            if (written) {
                const auto* region = owner(cursor, end);
                if (region == nullptr || !region->writable || (region->mirror != nullptr && !region->mirror->writable)) {
                    char text[256];
                    std::snprintf(text, sizeof(text), "runtime buffer write 0x%llx-0x%llx has no writable GPU owner (nearest owner 0x%llx-0x%llx, writable %d, mirror %d)", static_cast<unsigned long long>(cursor),
                                  static_cast<unsigned long long>(end), static_cast<unsigned long long>(region != nullptr ? region->begin : 0), static_cast<unsigned long long>(region != nullptr ? region->end : 0),
                                  region != nullptr && region->writable ? 1 : 0, region == nullptr || region->mirror == nullptr ? -1 : region->mirror->writable ? 1 : 0);
                    Require(false, text);
                }
                part.permissions |= ShaderRecompiler::BdaAbi::Write;
                if (addressStores && region->mirror != nullptr && region->mirror->heap && region->mirror->resident == nullptr) part.permissions |= ShaderRecompiler::BdaAbi::Masked;
                if (addressStores && region->mirror != nullptr && region->mirror->heap && region->mirror->resident != nullptr) {
                    const auto& resident = *region->mirror->resident;
                    constexpr auto block = ResidentBuffer::BlockBytes;
                    for (auto at = cursor; at < end;) {
                        const bool bound = resident.Block(at) != nullptr;
                        auto next = std::min(end, (at / block + 1) * block);
                        while (next < end && (resident.Block(next) != nullptr) == bound) next = std::min(end, next + block);
                        auto piece = part;
                        piece.begin = at;
                        piece.end = next;
                        piece.deviceAddress = range.deviceAddress + (at - range.begin);
                        if (!bound) piece.permissions |= ShaderRecompiler::BdaAbi::Spill | ShaderRecompiler::BdaAbi::Masked;
                        merged.push_back(piece);
                        at = next;
                    }
                    cursor = end;
                    return;
                }
            }
            merged.push_back(part);
            cursor = end;
        };
        for (auto index = firstWrite; index < intervals.size() && intervals[index].first < range.end; ++index) {
            append(std::max(cursor, intervals[index].first), false);
            append(std::min(range.end, intervals[index].second), true);
        }
        append(range.end, false);
    }
    return applyShadowOverlays(shadowOverlays, std::move(merged));
}

std::optional<std::pair<std::uint64_t, std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>>>> GuestBufferMemory::TrySnapshotAddressSpace() noexcept {
    try {
        const auto space = Spaces().current.load();
        if (space == nullptr) return std::nullopt;
        return std::make_pair(space->serial, std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(space->ranges));
    } catch (...) {
        return std::nullopt;
    }
}

namespace {

// Template slots (CachedAddressTable): a slotted region's device address is replaced by the top bit,
// the region's index and the offset into it, which the range arithmetic carries unchanged (every
// derived entry adds its offset from the range's begin). Real device addresses stay below the top bit.
constexpr std::uint64_t TableSlotBit = 1ull << 63u;
constexpr unsigned TableSlotIndexShift = 40u;
constexpr std::uint64_t TableSlotOffsetMask = (1ull << TableSlotIndexShift) - 1u;
constexpr std::uint64_t TableSlotIndexLimit = 1ull << (63u - TableSlotIndexShift);
constexpr std::uint64_t TableSlotKeyWord = ~std::uint64_t{1};
constexpr std::size_t FilledTablesKept = 8;

}

// The BDA table of a build over the cached space, kept per space by everything that shapes it: the
// written ranges, the build's own regions and the resident bytes of written resident mirrors.
// Regions backed by a buffer of their own (ranges copied per build, snapshots, V# copies) get a new
// device address with each build, so a key holding those addresses matched nothing and every such
// build gathered, hashed and wrote a table of ~1,200 ranges anew. Their addresses are left out of
// the key instead: the space keeps one template per shape, with a slot where each such region's
// address goes, and a build copies the template and fills its slots. A filled table is the same
// table AddressRanges builds (APS5_VERIFY_BDA_TABLES checks every one); builds that fill the same
// addresses share one serial, so BdaResources serves them one table buffer.
std::optional<GuestBufferMemory::CachedTable> GuestBufferMemory::CachedAddressTable() const {
    if (space == nullptr) return std::nullopt;
    Require(uploaded && !committed, "guest GPU address ranges are not available");
    if (tableRanges != nullptr) return CachedTable{tableSerial, tableRanges.get(), tableFilled};
    if (!shadowOverlays.empty()) return std::nullopt;
    if (writes.empty() && regions.empty()) return CachedTable{space->serial, &space->ranges};
    const auto& spaceRanges = space->ranges;
    const bool inWritable = regions.empty() && std::all_of(writes.begin(), writes.end(), [&](const auto& written) {
        auto at = std::partition_point(spaceRanges.begin(), spaceRanges.end(), [&](const auto& range) { return range.end <= written.first; });
        for (; at != spaceRanges.end() && at->begin < written.second; ++at) {
            if ((at->permissions & ShaderRecompiler::BdaAbi::Write) == 0u) return false;
        }
        return true;
    });
    if (inWritable) return CachedTable{space->serial, &space->ranges};
    std::vector<ShaderRecompiler::BdaAbi::Range> own;
    own.reserve(regions.size());
    for (const auto& region : regions) own.push_back(addressRange(region));
    std::vector<std::size_t> slotted;
    bool slottable = regions.size() < TableSlotIndexLimit;
    for (std::size_t index = 0; index < regions.size() && slottable; ++index) {
        const auto& region = regions[index];
        if ((own[index].deviceAddress & TableSlotBit) != 0u) slottable = false;
        if (region.direct != nullptr || region.mirror != nullptr) continue;
        if (own[index].end - own[index].begin > TableSlotOffsetMask) slottable = false;
        slotted.push_back(index);
    }
    if (!slottable) slotted.clear();
    auto shape = own;
    for (const auto index : slotted) shape[index].deviceAddress = TableSlotKeyWord;
    auto key = AddressTableKey(writes, shape);
    for (auto at = writes.begin() + static_cast<std::ptrdiff_t>(addressStores ? declaredWrites : writes.size()); at != writes.end(); ++at) {
        const auto* region = owner(at->first, at->second);
        if (region != nullptr && region->mirror != nullptr && region->mirror->resident != nullptr) key.insert(key.end(), {at->first, region->mirror->resident->BoundBytes()});
    }
    if (!slotted.empty()) {
        key.push_back(TableSlotKeyWord);
        for (const auto index : slotted) key.push_back((static_cast<std::uint64_t>(index) << 1u) | (regions[index].overlay ? 1u : 0u));
    }
    static const bool verify = std::getenv("APS5_VERIFY_BDA_TABLES") != nullptr;
    std::lock_guard lock(space->tableMutex);
    auto found = space->tables.find(key);
    if (found != space->tables.end()) {
        space->tableRecency.splice(space->tableRecency.end(), space->tableRecency, found->second.recent);
    } else {
        AddressSpace::Table table{};
        if (slotted.empty()) {
            table.ranges = std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(AddressRanges());
            table.serial = Spaces().serials.fetch_add(1, std::memory_order_relaxed) + 1;
        } else {
            auto slots = own;
            for (const auto index : slotted) slots[index].deviceAddress = TableSlotBit | (static_cast<std::uint64_t>(index) << TableSlotIndexShift);
            auto ranges = spaceAddressRanges(slots);
            for (std::size_t entry = 0; entry < ranges.size(); ++entry) {
                const auto device = ranges[entry].deviceAddress;
                if ((device & TableSlotBit) == 0u) continue;
                const auto index = (device & ~TableSlotBit) >> TableSlotIndexShift;
                Require(index < regions.size() && std::binary_search(slotted.begin(), slotted.end(), static_cast<std::size_t>(index)), "a BDA table template slot names no slotted region");
                table.slots.push_back({static_cast<std::uint32_t>(entry), static_cast<std::uint32_t>(index), device & TableSlotOffsetMask});
            }
            Require(std::all_of(spaceRanges.begin(), spaceRanges.end(), [](const auto& range) { return (range.deviceAddress & TableSlotBit) == 0u; }), "a space range's device address holds the BDA template slot bit");
            // Slotted regions the space covers whole leave no slot: the ranges are then this shape's
            // table for any of their addresses. Otherwise fillings are told apart by the addresses
            // of the regions that kept a slot only.
            for (const auto& slot : table.slots) table.slotRegions.push_back(slot.region);
            std::sort(table.slotRegions.begin(), table.slotRegions.end());
            table.slotRegions.erase(std::unique(table.slotRegions.begin(), table.slotRegions.end()), table.slotRegions.end());
            table.templated = !table.slots.empty();
            if (!table.templated) table.serial = Spaces().serials.fetch_add(1, std::memory_order_relaxed) + 1;
            table.ranges = std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(std::move(ranges));
        }
        if (space->tables.size() >= 64u) {
            space->tables.erase(*space->tableRecency.front());
            space->tableRecency.pop_front();
        }
        found = space->tables.emplace(std::move(key), std::move(table)).first;
        found->second.recent = space->tableRecency.insert(space->tableRecency.end(), &found->first);
    }
    auto& table = found->second;
    if (!table.templated) {
        tableSerial = table.serial;
        tableRanges = table.ranges;
        tableFilled = false;
    } else {
        std::vector<std::uint64_t> devices;
        devices.reserve(table.slotRegions.size());
        for (const auto index : table.slotRegions) devices.push_back(own[index].deviceAddress);
        const auto same = std::find_if(table.filled.begin(), table.filled.end(), [&](const auto& filled) { return filled.devices == devices; });
        if (same != table.filled.end()) {
            tableSerial = same->serial;
            tableRanges = same->ranges;
        } else {
            auto ranges = *table.ranges;
            for (const auto& slot : table.slots) ranges[slot.entry].deviceAddress = own[slot.region].deviceAddress + slot.offset;
            tableSerial = Spaces().serials.fetch_add(1, std::memory_order_relaxed) + 1;
            tableRanges = std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(std::move(ranges));
            AddressSpace::FilledTable filled{std::move(devices), tableSerial, tableRanges};
            if (table.filled.size() < FilledTablesKept) {
                table.filled.push_back(std::move(filled));
            } else {
                table.filled[table.nextFilled] = std::move(filled);
                table.nextFilled = (table.nextFilled + 1) % FilledTablesKept;
            }
        }
        tableFilled = true;
    }
    if (verify) {
        const auto built = AddressRanges();
        Require(built.size() == tableRanges->size() && (built.empty() || std::memcmp(built.data(), tableRanges->data(), built.size() * sizeof(built.front())) == 0), "a cached BDA table differs from the ranges of the build that found it");
    }
    return CachedTable{tableSerial, tableRanges.get(), tableFilled};
}

bool GuestBufferMemory::HasCopiedWrites() const {
    for (const auto& [begin, end] : writes) {
        const auto* found = owner(begin, end);
        if (found == nullptr) continue;
        const auto& region = *found;
        if (region.direct != nullptr) continue;
        // A GPU copy whose written sub-ranges were copied back by the GPU lands like a direct
        // write; until RecordCopyBacks ran it still counts (a use without it stores in WriteBack).
        // A staged copy never counts: its use always records the copy-back (AllowDeviceStaging),
        // and nothing could be stored from it by the CPU.
        if (region.gpuCopy && (region.copiedBack || region.deviceLocal)) continue;
        // Writes into a read-only image mirror are never stored (its pages could not take them).
        if (region.mirror != nullptr && !region.mirror->writable) continue;
        return true;
    }
    return false;
}

bool GuestBufferMemory::WrittenInPlace(std::uint64_t begin, std::uint64_t end) const {
    const auto* found = owner(begin, end);
    return found != nullptr && found->direct != nullptr && found->begin <= begin && end <= found->end;
}

bool GuestBufferMemory::CopiedWritesOverlap(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return false;
    for (const auto& [begin, end] : writes) {
        if (!(address < end && begin < address + bytes)) continue;
        const auto* found = owner(begin, end);
        if (found == nullptr) continue;
        const auto& region = *found;
        if (region.direct != nullptr) continue;
        if (region.gpuCopy && (region.copiedBack || region.deviceLocal)) continue;
        if (region.mirror != nullptr && !region.mirror->writable) continue;
        return true;
    }
    return false;
}

void GuestBufferMemory::RunAccesses(std::vector<std::array<std::uint64_t, 3>>& out) const {
    if (HoldsLease()) out.push_back({0, std::numeric_limits<std::uint64_t>::max(), Recorder::RunAccessWritten});
    const auto add = [&](std::uint64_t begin, std::uint64_t end, std::uint64_t flags) {
        out.push_back({begin, end, flags});
        const auto topology = guestTopology(begin, end);
        if (topology.listing == ViewListing::Unwatched) return;
        if (topology.listing != ViewListing::Listed) {
            out.push_back({0, std::numeric_limits<std::uint64_t>::max(), flags});
            return;
        }
        for (const auto& [from, to] : topology.views) {
            if (from != begin || to != end) out.push_back({from, to, flags});
        }
    };
    for (const auto& region : regions) add(region.begin, region.end, 0);
    for (const auto& [begin, end] : writes) add(begin, end, Recorder::RunAccessWritten);
}

void GuestBufferMemory::MarkStagedWrites() const {
    for (const auto& [begin, end] : writes) {
        const auto* found = owner(begin, end);
        if (found == nullptr || !found->gpuCopy || found->direct != nullptr) continue;
        const auto generation = GuestMemory::MarkWritten(begin, static_cast<std::size_t>(end - begin));
        if (found->resident) residentStagedWrite(found->begin, found->end, found->buffer, generation);
    }
}

void GuestBufferMemory::MarkDirectWrites(const Recorder& recorder) const {
    std::uint64_t recordOrder = 0;
    struct ResidentMark {
        const Region* region;
        bool current;
        std::uint64_t marked;
    };
    thread_local std::vector<ResidentMark>* residentSlot = nullptr;
    auto& resident = ShaderRecompiler::ThreadOwned(residentSlot);
    resident.clear();
    for (const auto& region : regions) {
        if (!region.resident || !region.gpuCopy || !region.copiedBack) continue;
        auto& residents = Residents();
        std::lock_guard lock(residents.mutex);
        const auto found = residents.ranges.find({region.begin, region.end});
        if (found == residents.ranges.end() || found->second.buffer != region.buffer) continue;
        resident.push_back({&region, found->second.syncGeneration != 0 ? GuestMemory::UnchangedSince(region.begin, static_cast<std::size_t>(region.end - region.begin), found->second.syncGeneration) : !found->second.shadow.empty(), 0});
    }
    for (const auto& [begin, end] : writes) {
        const auto* found = owner(begin, end);
        if (found == nullptr) continue;
        const auto& region = *found;
        if (region.direct != nullptr || (region.gpuCopy && region.copiedBack)) {
            if (recordOrder == 0) recordOrder = NextRecordOrder();
            directWritesOrder = recordOrder;
            std::uint64_t order = 0;
            const auto generation = GuestMemory::MarkPossiblyWritten(begin, static_cast<std::size_t>(end - begin), order);
            directWritesGeneration = std::max(directWritesGeneration, order);
            for (auto& entry : resident) {
                if (entry.region == &region) entry.marked = std::max(entry.marked, generation);
            }
        }
    }
    if (resident.empty()) return;
    auto& residents = Residents();
    std::lock_guard lock(residents.mutex);
    for (const auto& [region, current, marked] : resident) {
        const auto found = residents.ranges.find({region->begin, region->end});
        if (found == residents.ranges.end() || found->second.buffer != region->buffer) continue;
        const auto bytes = static_cast<std::size_t>(region->end - region->begin);
        if (!current || (marked != 0 && found->second.syncGeneration != 0 && !GuestMemory::UnchangedSinceCollected(region->begin, bytes, found->second.syncGeneration))) {
            if (found->second.syncGeneration != 0) ++residents.invalidated;
            found->second.syncGeneration = 0;
            found->second.shadow.clear();
            found->second.ownNote = 0;
            continue;
        }
        if (found->second.syncGeneration != 0 && marked != 0) found->second.syncGeneration = std::max(found->second.syncGeneration, marked);
        found->second.ownNote = recorder.NewestWriteNote(region->begin, bytes);
        found->second.ownRecorder = recorder.Id();
    }
}

namespace {

using ChangedStore = void (*)(std::uint64_t, std::span<const std::byte>, std::span<const std::byte>);

void writeChanged(std::uint64_t address, std::span<const std::byte> current, std::span<const std::byte> original, ChangedStore store, Pieces* stored) {
    if (stored != nullptr) GuestMemory::WriteChanged(address, current, original, *stored);
    else store(address, current, original);
}

Pieces outside(const Pieces& runs, const Pieces& covered) {
    Pieces result;
    auto cover = covered.begin();
    for (auto [begin, end] : runs) {
        while (cover != covered.end() && cover->second <= begin) ++cover;
        for (auto it = cover; it != covered.end() && it->first < end && begin < end; ++it) {
            if (begin < it->first) result.emplace_back(begin, it->first);
            begin = std::max(begin, it->second);
        }
        if (begin < end) result.emplace_back(begin, end);
    }
    return result;
}

void storeChanged(std::uint64_t address, std::span<const std::byte> current, std::span<const std::byte> original, ChangedStore store, Pieces* stored = nullptr) {
    const auto writable = GuestMemory::DescribeCommitted(address, current.size(), true);
    if (writable.whole) {
        writeChanged(address, current, original, store, stored);
        return;
    }
    const auto unchanged = [&](std::uint64_t from, std::uint64_t to) {
        const auto at = static_cast<std::size_t>(from - address);
        if (std::memcmp(current.data() + at, original.data() + at, static_cast<std::size_t>(to - from)) == 0) return;
        char message[192];
        std::snprintf(message, sizeof(message), "the GPU changed guest memory 0x%llx+0x%llx that is not writable (a direct memory page shared by several views; aliased writes are not implemented)", static_cast<unsigned long long>(from), static_cast<unsigned long long>(to - from));
        throw std::runtime_error(message);
    };
    auto cursor = address;
    for (const auto& [first, last] : writable.ranges) {
        if (cursor < first) unchanged(cursor, first);
        const auto at = static_cast<std::size_t>(first - address);
        const auto length = static_cast<std::size_t>(last - first);
        writeChanged(first, current.subspan(at, length), original.subspan(at, length), store, stored);
        cursor = last;
    }
    if (cursor < address + current.size()) unchanged(cursor, address + current.size());
}

void storeSparse(ImageMirror& mirror, std::uint64_t address, std::span<const std::byte> current, std::span<const std::byte> original, Pieces* stored = nullptr) {
    constexpr std::uint64_t block = 65536;
    const auto end = address + current.size();
    const auto forget = [&](std::uint64_t from, std::uint64_t to) {
        const auto at = static_cast<std::size_t>(from - address);
        if (from >= to || std::memcmp(current.data() + at, original.data() + at, static_cast<std::size_t>(to - from)) == 0) return;
        for (auto index = from / block - mirror.base / block; index <= (to - 1) / block - mirror.base / block; ++index) mirror.generations[static_cast<std::size_t>(index)] = 0;
    };
    auto pieces = GuestMemory::DescribeCommitted(address, current.size(), true).ranges;
    if (!mirror.spans.empty()) pieces = piecesWithin(pieces, mirror.spans);
    auto cursor = address;
    for (const auto& [first, last] : pieces) {
        forget(cursor, first);
        const auto at = static_cast<std::size_t>(first - address);
        const auto length = static_cast<std::size_t>(last - first);
        writeChanged(first, current.subspan(at, length), original.subspan(at, length), GuestMemory::WriteChanged, stored);
        cursor = last;
    }
    forget(cursor, end);
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> mergeWrites(std::vector<std::pair<std::uint64_t, std::uint64_t>> writes) {
    std::sort(writes.begin(), writes.end());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> merged;
    for (const auto& range : writes) {
        if (!merged.empty() && range.first < merged.back().second) merged.back().second = std::max(merged.back().second, range.second);
        else merged.push_back(range);
    }
    return merged;
}


}

AddressStoreStats AddressStoreCounters() {
    const auto& tally = AddressStoreTallies();
    return {tally.spanBytes.load(std::memory_order_relaxed), tally.comparedBytes.load(std::memory_order_relaxed), tally.copiedReferenceBytes.load(std::memory_order_relaxed), tally.readReferenceBytes.load(std::memory_order_relaxed), tally.gatheredBytes.load(std::memory_order_relaxed), tally.spilledBytes.load(std::memory_order_relaxed), tally.readbackBytes.load(std::memory_order_relaxed), tally.maskedBytes.load(std::memory_order_relaxed)};
}

void GuestBufferMemory::FilterShadowOverlayWrites(std::span<const std::pair<std::uint64_t, std::uint64_t>> pages) const {
    ::AgcDriver::Graphics::FilterShadowOverlayWrites(context.device, shadowOverlays, pages);
}

void GuestBufferMemory::NoteAddressStores(std::vector<std::pair<std::uint64_t, std::uint64_t>> pages, std::uint64_t generation, bool complete) {
    storedPages = mergeWrites(std::move(pages));
    if (!complete && addressStores) {
        for (const auto& ov : shadowOverlays) StorageTexture::PublishShadowsOnly(ov.begin, static_cast<std::size_t>(ov.end - ov.begin), PublishScope::Whole, "address-based heaps");
    } else if (!shadowOverlays.empty() && !storedPages->empty() && generation != 0) {
        AdvanceShadowOverlayWrites(context.device, shadowOverlays, *storedPages, generation);
    }
    for (auto& ov : shadowOverlays) ov.pin.reset();
}

void GuestBufferMemory::NoteStorePages(std::vector<StorePage> pages) {
    std::sort(pages.begin(), pages.end(), [](const StorePage& left, const StorePage& right) { return left.address < right.address; });
    storePageEntries = std::move(pages);
}

std::vector<GuestBufferMemory::StoreSpan> GuestBufferMemory::AddressStoreSpans() const {
    std::vector<StoreSpan> spans;
    if (!addressStores) return spans;
    for (auto at = writes.begin() + static_cast<std::ptrdiff_t>(declaredWrites); at != writes.end(); ++at) {
        const auto* region = owner(at->first, at->second);
        if (region == nullptr || region->mirror == nullptr) continue;
        const auto& mirror = *region->mirror;
        spans.push_back({at->first, at->second, mirrorAddress(mirror) + (at->first - mirror.base), mirror.resident != nullptr});
    }
    std::sort(spans.begin(), spans.end(), [](const StoreSpan& left, const StoreSpan& right) { return left.begin < right.begin; });
    return spans;
}

void GuestBufferMemory::addAddressStoreSpans() {
    if (!addressStores) return;
    declaredWrites = writes.size();
    const auto add = [&](const Region& region) {
        if (region.mirror == nullptr || !region.mirror->heap || !region.mirror->writable || !region.writable) return;
        const auto served = servedEnd(region);
        if (region.begin >= served) return;
        if (!region.mirror->sparse) {
            writes.emplace_back(region.begin, served);
            return;
        }
        for (const auto& [first, last] : clipPieces(region.mirror->committed, region.begin, served)) writes.emplace_back(first, last);
    };
    if (space != nullptr) {
        for (const auto& region : space->base) add(region);
    }
    for (const auto& region : regions) add(region);
}

void GuestBufferMemory::releaseHeapReferences() noexcept {
    for (auto& reference : heapReferences) ReferenceStorage::Shared().Return(std::move(reference.second));
    heapReferences.clear();
    heapReadbacks.clear();
}

namespace {

void refreshResidentRange(ImageMirror& mirror, std::uint64_t begin, std::uint64_t end) {
    constexpr std::uint64_t block = 65536;
    const auto from = std::max(mirror.base, begin / block * block);
    const auto to = std::min(mirror.base + mirror.bytes, (end + block - 1) / block * block);
    if (from >= to) return;
    std::vector<RefreshBlock> blocks;
    appendBlocks(blocks, mirror, from, to - from);
    const auto generation = GuestMemory::CollectWrites(from, static_cast<std::size_t>(to - from));
    for (auto& entry : blocks) entry.generation = generation;
    compareBlocks(blocks);
    StorageTexture::NoteMirrorPublishRefresh();
}

}

void GuestBufferMemory::publishIntoMirrors() {
    if (mirrorPublishes.empty()) return;
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::publishIntoMirrors");
    auto entries = std::move(mirrorPublishes);
    mirrorPublishes.clear();
    struct Work {
        StorageTexture* image;
        std::shared_ptr<ImageMirror> mirror;
        std::uint64_t begin;
        std::uint64_t end;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    };
    auto& state = Mirrors();
    const auto store = [](std::uint64_t begin, std::size_t bytes) {
        StorageTexture::NoteMirrorPublishFallback(StorageTexture::MirrorFallback::Copied, bytes);
        StorageTexture::FlushPending(begin, bytes, nullptr, "memory access");
    };
    std::vector<std::shared_ptr<ImageMirror>> held(entries.size());
    {
        std::lock_guard lock(state.mutex);
        for (std::size_t index = 0; index < entries.size(); ++index) {
            const auto found = state.entries.find(entries[index].base);
            if (found != state.entries.end() && found->second->serial == entries[index].serial && found->second->listed && found->second->resident != nullptr) held[index] = found->second;
        }
    }
    std::vector<Work> work;
    const auto* active = Recorder::Active();
    const bool recording = active != nullptr && active->Device() == context.device;
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const auto& entry = entries[index];
        if (held[index] == nullptr) {
            store(entry.image->Descriptor().baseAddress, static_cast<std::size_t>(entry.image->GuestBytes()));
            continue;
        }
        auto& mirror = *held[index];
        const auto begin = std::max(entry.image->Descriptor().baseAddress, mirror.base);
        const auto end = std::min(entry.image->Descriptor().baseAddress + entry.image->GuestBytes(), mirror.base + mirror.bytes);
        if (begin >= end) continue;
        const auto bytes = static_cast<std::size_t>(end - begin);
        std::optional<std::vector<std::pair<std::uint64_t, std::uint64_t>>> ranges;
        const bool written = mirror.writable && WritesOverlap(begin, bytes);
        if (!recording) StorageTexture::NoteMirrorPublishFallback(StorageTexture::MirrorFallback::NoRecorder, bytes);
        else if (written) StorageTexture::NoteMirrorPublishFallback(StorageTexture::MirrorFallback::Written, bytes);
        else ranges = entry.image->MirrorPublishRanges(begin, end);
        if (!ranges.has_value() || ranges->empty()) {
            if (!ranges.has_value()) StorageTexture::FlushPending(begin, bytes, nullptr, "memory access");
            if (auto* recorder = Recorder::Active(); recorder != nullptr && recorder->PendingWriteOverlaps(begin, bytes)) {
                Recorder::CountSync(4);
                ++state.syncs;
                recorder->Sync();
            }
            refreshResidentRange(mirror, begin, end);
            continue;
        }
        if (!GuestMemory::UnchangedSince(begin, bytes, entry.since)) refreshResidentRange(mirror, begin, end);
        growResident(mirror, *ranges);
        work.push_back({entry.image.get(), held[index], begin, end, std::move(*ranges)});
    }
    ResidentBuffer::FlushChanged(context);
    for (auto& item : work) {
        std::shared_ptr<ResidentBuffer> resident;
        {
            std::lock_guard lock(state.mutex);
            if (item.mirror->listed) resident = item.mirror->resident;
        }
        if (resident == nullptr) {
            store(item.begin, static_cast<std::size_t>(item.end - item.begin));
            continue;
        }
        const StorageTexture::MirrorTarget target{resident->Handle(), resident->Origin(), item.mirror->serial, resident->UploadSerial(item.begin, item.end), resident};
        if (item.image->MirrorPublishCurrent(target, item.begin, item.end)) continue;
        static_cast<void>(item.image->PublishIntoMirror(target, item.ranges, item.begin, item.end));
    }
}

void GuestBufferMemory::takeHeapReferences() {
    releaseHeapReferences();
    heapReferenceCopies.clear();
    pendingReferenceCopies.clear();
    const bool copied = !Recorder::InCompletion() && Recorder::Active() != nullptr;
    std::uint64_t readBytes = 0;
    for (const auto& [begin, end] : mergeWrites(Pieces(writes.begin(), writes.begin() + static_cast<std::ptrdiff_t>(addressStores ? declaredWrites : writes.size())))) {
        const auto* found = owner(begin, end);
        if (found == nullptr || found->mirror == nullptr || !found->mirror->heap || !found->mirror->writable) continue;
        Require(end <= found->end, "written range exceeds its heap mirror");
        auto& mirror = *found->mirror;
        const auto served = std::min(end, servedEnd(*found));
        if (begin >= served) continue;
        growResident(mirror, {{begin, served}});
        if (mirror.resident != nullptr) continue;
        if (copied) {
            pendingReferenceCopies.emplace_back(begin, served);
            continue;
        }
        const auto size = static_cast<std::size_t>(served - begin);
        auto storage = ReferenceStorage::Shared().Copy(mirror.buffer->Bytes().subspan(static_cast<std::size_t>(begin - mirror.base), size));
        heapReferences.emplace_back(begin, std::move(storage));
        readBytes += served - begin;
    }
    if (addressStores) AddressStoreTallies().readReferenceBytes.fetch_add(readBytes, std::memory_order_relaxed);
}

void GuestBufferMemory::recordHeapReferences() {
    if (pendingReferenceCopies.empty()) return;
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr && !Recorder::InCompletion(), "heap mirror reference copies need an active recorder");
    VkAccessFlags covered = 0;
    const auto commands = recorder->Commands(PassBreak::WriteBack, &covered);
    const auto timing = recorder->BeginGpuTiming(StagingCopyBackKey);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    std::uint64_t copiedBytes = 0;
    for (const auto& [begin, end] : pendingReferenceCopies) {
        const auto& mirror = *owner(begin, end)->mirror;
        const auto bytes = end - begin;
        std::shared_ptr<Buffer> reference;
        if (mirror.resident != nullptr) {
            reference = mirror.resident->RecordReadback(commands, begin, bytes);
        } else {
            reference = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            CopyBuffer(context, commands, mirror.buffer->Handle(), begin - mirror.base, reference->Handle(), 0, bytes);
        }
        recorder->Keep(reference, static_cast<std::size_t>(bytes));
        heapReferenceCopies.emplace_back(begin, std::move(reference));
        copiedBytes += bytes;
    }
    pendingReferenceCopies.clear();
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    recorder->MarkCovered(covered);
    recorder->EndGpuTiming(timing, copiedBytes);
    if (addressStores) AddressStoreTallies().copiedReferenceBytes.fetch_add(copiedBytes, std::memory_order_relaxed);
}

std::span<const std::byte> GuestBufferMemory::heapReference(std::uint64_t begin) {
    if (const auto copied = std::find_if(heapReferenceCopies.begin(), heapReferenceCopies.end(), [&](const auto& entry) { return entry.first == begin; }); copied != heapReferenceCopies.end()) return copied->second->Bytes();
    if (const auto read = std::find_if(heapReferences.begin(), heapReferences.end(), [&](const auto& entry) { return entry.first == begin; }); read != heapReferences.end()) return read->second;
    return {};
}

void GuestBufferMemory::WriteBack() {
    Require(uploaded && !committed, "guest memory cannot be committed twice or before upload");
    const auto merged = mergeWrites(writes);
    const auto declared = addressStores ? mergeWrites(Pieces(writes.begin(), writes.begin() + static_cast<std::ptrdiff_t>(declaredWrites))) : Pieces{};
    // The CPU keeps running while the GPU works, so storing whole ranges would roll back its writes to
    // bytes the shader never touched. Only runs that differ from the uploaded copy are stored, and a
    // host copy leaves the bytes the CPU changed since its upload as they are.
    for (const auto& [begin, end] : merged) {
        const auto* found = owner(begin, end);
        Require(found != nullptr, "write-back range has no GPU owner");
        const auto& region = *found;
        const bool storeRuns = addressStores && region.mirror != nullptr && region.mirror->heap && region.mirror->writable;
        Pieces stored;
        Pieces* runs = storeRuns ? &stored : nullptr;
        // Every branch below but the direct, copied-back and staged ones stores from the CPU.
        if (storeRuns) {
            for (const auto& [first, last] : clipPieces(declared, begin, end)) Recorder::NoteWrittenBack(first, static_cast<std::size_t>(last - first));
        } else if (region.direct == nullptr && !(region.gpuCopy && (region.copiedBack || region.deviceLocal)) && !(region.mirror != nullptr && !region.mirror->writable)) {
            Recorder::NoteWrittenBack(begin, static_cast<std::size_t>(end - begin));
        }
        if (region.direct != nullptr) {
            // The GPU wrote imported guest memory directly; page write watching did not see it.
            StorageTexture::StampKeepingNewerResults(begin, static_cast<std::size_t>(end - begin), directWritesGeneration, [&] { return KeepNewerDepthUnits(begin, static_cast<std::size_t>(end - begin), directWritesOrder, [&] { return GuestMemory::MarkPossiblyWritten(begin, static_cast<std::size_t>(end - begin)); }); });
            continue;
        }
        if (region.mirror != nullptr) {
            if (!region.mirror->writable) continue;
            Require(end <= region.end, "write-back range exceeds its GPU owner");
            // The shadow is what the GPU started from; it then takes the mirror's bytes so the next
            // refresh does not mistake the GPU's results for a guest change.
            auto& mirror = *region.mirror;
            const auto offset = static_cast<std::size_t>(begin - mirror.base);
            const auto served = std::min(end, servedEnd(region));
            if (mirror.heap && begin >= served) continue;
            const auto length = static_cast<std::size_t>((mirror.heap ? served : end) - begin);
            if (mirror.heap) {
                auto& tally = AddressStoreTallies();
                if (storeRuns) tally.spanBytes.fetch_add(length, std::memory_order_relaxed);
                const auto store = [&](std::uint64_t first, std::span<const std::byte> current, std::span<const std::byte> original) {
                    if (mirror.sparse) storeSparse(mirror, first, current, original, runs);
                    else storeChanged(first, current, original, GuestMemory::WriteChanged, runs);
                };
                const auto maskedOriginal = [](const StorePage& entry, std::uint64_t at, std::uint64_t first, std::span<const std::byte> current) {
                    std::vector<std::byte> original(current.begin(), current.end());
                    for (std::size_t index = 0; index < current.size(); ++index) {
                        const auto bit = static_cast<std::size_t>(first - at) + index;
                        if (((entry.mask[bit / 32u] >> (bit % 32u)) & 1u) != 0u) original[index] = ~current[index];
                    }
                    return original;
                };
                if (mirror.resident != nullptr) {
                    auto& resident = *mirror.resident;
                    const auto exact = [&](std::uint64_t first, std::span<const std::byte> current) {
                        std::vector<std::byte> original(current.size());
                        resident.Read(first, original);
                        store(first, current, original);
                        resident.Store(first, current);
                        if (storeRuns) tally.comparedBytes.fetch_add(current.size(), std::memory_order_relaxed);
                    };
                    for (const auto& [first, last] : addressStores ? clipPieces(declared, begin, served) : Pieces{{begin, served}}) {
                        const auto readback = std::find_if(heapReadbacks.begin(), heapReadbacks.end(), [&](const auto& entry) { return entry.first <= first && last - entry.first <= entry.second->Bytes().size(); });
                        std::vector<std::byte> current(static_cast<std::size_t>(last - first));
                        if (readback != heapReadbacks.end()) std::memcpy(current.data(), readback->second->Bytes().data() + (first - readback->first), current.size());
                        else resident.ReadDevice(first, current);
                        exact(first, current);
                    }
                    const auto pages = storeRuns && storedPages.has_value() ? clipPieces(*storedPages, begin, served) : Pieces{};
                    constexpr std::uint64_t page = ShaderRecompiler::BdaAbi::StorePageBytes;
                    for (const auto& [from, to] : pages) {
                        for (auto at = from / page * page; at < to; at += page) {
                            const auto first = std::max(at, from);
                            const auto last = std::min(at + page, to);
                            const auto entry = std::lower_bound(storePageEntries.begin(), storePageEntries.end(), at, [](const StorePage& candidate, std::uint64_t address) { return candidate.address < address; });
                            const bool found = entry != storePageEntries.end() && entry->address == at;
                            std::vector<std::byte> current(static_cast<std::size_t>(last - first));
                            if (found) std::memcpy(current.data(), entry->data.data() + (first - at), current.size());
                            if (resident.Block(first) == nullptr) {
                                Require(found, "a page stored through an address into an unbound heap mirror block has no store page");
                                store(first, current, maskedOriginal(*entry, at, first, current));
                                tally.spilledBytes.fetch_add(current.size(), std::memory_order_relaxed);
                                tally.comparedBytes.fetch_add(current.size(), std::memory_order_relaxed);
                                continue;
                            }
                            if (found) {
                                tally.gatheredBytes.fetch_add(current.size(), std::memory_order_relaxed);
                            } else {
                                Require(!Recorder::InCompletion(), "a page stored through an address into a resident heap mirror was not gathered");
                                resident.ReadDevice(first, current);
                                tally.readbackBytes.fetch_add(current.size(), std::memory_order_relaxed);
                            }
                            exact(first, current);
                        }
                    }
                } else {
                    const auto mapped = [&](std::uint64_t first, std::uint64_t last) { return mirror.buffer->Bytes().subspan(static_cast<std::size_t>(first - mirror.base), static_cast<std::size_t>(last - first)); };
                    for (const auto& [first, last] : addressStores ? clipPieces(declared, begin, served) : Pieces{{begin, served}}) {
                        const auto reference = heapReference(first);
                        Require(reference.size() == last - first, "heap mirror write-back has no reference");
                        if (storeRuns) tally.comparedBytes.fetch_add(last - first, std::memory_order_relaxed);
                        store(first, mapped(first, last), reference);
                        AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::BufferWriteBack, last - first);
                    }
                    const auto pages = storeRuns && storedPages.has_value() ? clipPieces(*storedPages, begin, served) : Pieces{};
                    constexpr std::uint64_t page = ShaderRecompiler::BdaAbi::StorePageBytes;
                    for (const auto& [from, to] : pages) {
                        for (auto at = from / page * page; at < to; at += page) {
                            const auto first = std::max(at, from);
                            const auto last = std::min(at + page, to);
                            const auto entry = std::lower_bound(storePageEntries.begin(), storePageEntries.end(), at, [](const StorePage& candidate, std::uint64_t address) { return candidate.address < address; });
                            Require(entry != storePageEntries.end() && entry->address == at, "a page stored through an address into a copy-backed heap mirror has no store mask");
                            const auto current = mapped(first, last);
                            store(first, current, maskedOriginal(*entry, at, first, current));
                            tally.maskedBytes.fetch_add(current.size(), std::memory_order_relaxed);
                            AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::BufferWriteBack, current.size());
                            tally.comparedBytes.fetch_add(current.size(), std::memory_order_relaxed);
                        }
                    }
                }
                if (runs != nullptr) Recorder::NoteWrittenBack(outside(stored, declared));
                continue;
            }
            const auto current = mirror.buffer->Bytes().subspan(offset, length);
            GuestMemory::WriteChanged(begin, current, std::span<const std::byte>(mirror.shadow).subspan(offset, length));
            std::memcpy(mirror.shadow.data() + offset, current.data(), length);
            AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::BufferWriteBack, length);
            continue;
        }
        if (region.gpuCopy) {
            Require(region.buffer != nullptr && end <= region.end, "write-back range exceeds its GPU owner");
            if (region.copiedBack) {
                // The GPU copied the written sub-range back into the import; page write watching
                // did not see it.
                StorageTexture::StampKeepingNewerResults(begin, static_cast<std::size_t>(end - begin), directWritesGeneration, [&] { return KeepNewerDepthUnits(begin, static_cast<std::size_t>(end - begin), directWritesOrder, [&] { return GuestMemory::MarkPossiblyWritten(begin, static_cast<std::size_t>(end - begin)); }); });
                continue;
            }
            static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
            if (region.deviceLocal) {
                // A staged region's use recorded no copy-back (it threw before RecordCopyBacks):
                // the results stay in the shadow, which has no mapping to store from; counted
                // once, when the build is destroyed or reused.
                continue;
            }
            // No copy-back was recorded (a synchronous draw): the staging bytes of the written
            // sub-range are stored whole, which is what the copy-back would have done. There is no
            // reference copy to diff against (the copy in never passed through the CPU).
            GuestMemory::Write(begin, region.buffer->Bytes().subspan(static_cast<std::size_t>(begin - region.begin), static_cast<std::size_t>(end - begin)));
            AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::BufferWriteBack, end - begin);
            if (profile) Copies().stagingStores.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        Require(region.buffer != nullptr && region.writable && end <= region.end, "write-back range exceeds its GPU owner");
        static const bool traceBig = std::getenv("APS5_TRACE_BIGBUF") != nullptr;
        if (traceBig && end - begin >= (1u << 20u)) std::fprintf(stderr, "[bigbuf] writeback 0x%llx+0x%llx sparse=%d\n", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin), region.sparse ? 1 : 0);
        if (!region.sparse) {
            const auto first = static_cast<std::size_t>(begin - region.begin);
            const auto length = static_cast<std::size_t>(end - begin);
            storeChanged(begin, region.buffer->Bytes().subspan(first, length), std::span<const std::byte>(region.uploaded).subspan(static_cast<std::size_t>(begin - region.uploadedBegin), length), GuestMemory::WriteChangedKeepingGuest);
            AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::BufferWriteBack, length);
            continue;
        }
        std::size_t packed = 0;
        for (const auto& [first, last] : region.backed) {
            const auto from = std::max(first, begin);
            const auto to = std::min(last, end);
            if (from < to) {
                const auto length = static_cast<std::size_t>(to - from);
                storeChanged(from, region.buffer->Bytes().subspan(static_cast<std::size_t>(from - region.begin), length), std::span<const std::byte>(region.uploaded).subspan(packed + static_cast<std::size_t>(from - first), length), GuestMemory::WriteChangedKeepingGuest);
                AgcDriver::PerformanceTrace::Transferred(AgcDriver::TransferReason::BufferWriteBack, length);
            }
            packed += static_cast<std::size_t>(last - first);
        }
    }
    committed = true;
    lease.clear();
    space.reset();
    releaseHeapReferences();
    heapReferenceCopies.clear();
    storedPages.reset();
    storePageEntries.clear();
    for (auto& ov : shadowOverlays) ov.pin.reset();
    shadowOverlays.clear();
}

std::optional<std::vector<std::pair<std::uint64_t, std::uint64_t>>> GuestBufferMemory::DirectRegions() const {
    if (!uploaded || committed || !shadowOverlays.empty()) return std::nullopt;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> result;
    if (space != nullptr) {
        for (const auto& region : space->base) {
            if (region.direct == nullptr && (region.mirror == nullptr || region.mirror->writable || region.mirror->heap)) return std::nullopt;
            result.emplace_back(region.begin, region.end);
        }
    }
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    const bool sameDevice = state.device == context.device;
    for (const auto& region : regions) {
        // A read-only mirror is as fixed as an import: its bytes and VkBuffer never change while its
        // A staged region is keyed by its import like one bound in place: the import is the source
        // of its copy-in and the destination of its copy-back, both recorded per use.
        const bool fixedMirror = region.mirror != nullptr && !region.mirror->writable && !region.mirror->heap;
        const bool staged = region.gpuCopy && region.deviceLocal;
        if (region.direct == nullptr && !fixedMirror && !staged) return std::nullopt;
        if (staged) {
            // A later use copies from `copySource` again, so it must still be the import serving
            // the range (the flush before the copy-in can retire and remake imports): the serial
            // the caller records names the current import, and its buffer must be that one.
            const auto* entry = sameDevice ? findImport(state, region.begin, region.end) : nullptr;
            if (entry == nullptr || entry->buffer != region.copySource) return std::nullopt;
        }
        if (region.direct != nullptr && (!sameDevice || findImport(state, region.begin, region.begin + 1) != region.direct)) return std::nullopt;
        result.emplace_back(region.begin, inPlaceEnd(region));
    }
    return result;
}

std::vector<GuestBufferMemory::CutRegion> GuestBufferMemory::CutRegions() const {
    std::vector<CutRegion> result;
    if (!uploaded || committed) return result;
    for (const auto& region : regions) {
        if (region.direct == nullptr || !region.runCut) continue;
        result.push_back({region.begin, region.end, inPlaceEnd(region)});
    }
    return result;
}

std::uint64_t GuestBufferMemory::inPlaceEnd(const Region& region) {
    return region.direct != nullptr && region.runCut ? std::min(region.end, region.direct->base + region.direct->bytes) : region.end;
}

bool GuestBufferMemory::addressWritable(const Region& region) {
    return region.direct != nullptr && region.writable;
}

void GuestBufferMemory::InPlaceReads(std::vector<std::pair<std::uint64_t, std::uint64_t>>& result) const {
    result.clear();
    if (!uploaded || committed) return;
    if (space != nullptr) {
        for (const auto& region : space->base) {
            if (region.direct != nullptr) result.emplace_back(region.begin, region.end);
        }
    }
    for (const auto& region : regions) {
        if (region.direct != nullptr) result.emplace_back(region.begin, inPlaceEnd(region));
    }
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> GuestBufferMemory::InPlaceReads() const {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> result;
    InPlaceReads(result);
    return result;
}

std::optional<GuestBufferMemory::SplitReads> GuestBufferMemory::SplitInPlaceReads() const {
    if (!uploaded || committed || space == nullptr || space->directReads == nullptr) return std::nullopt;
    SplitReads split{space->directReads, {}};
    for (const auto& region : regions) {
        if (region.direct != nullptr) split.own.emplace_back(region.begin, region.end);
    }
    return split;
}

bool GuestBufferMemory::InPlaceReadsOverlap(std::uint64_t address, std::size_t bytes) const {
    if (!uploaded || committed) return false;
    const auto end = address + bytes;
    const auto overlaps = [&](const auto& region, std::uint64_t regionEnd) { return region.direct != nullptr && address < regionEnd && region.begin < end; };
    if (space != nullptr && std::any_of(space->base.begin(), space->base.end(), [&](const auto& region) { return overlaps(region, region.end); })) return true;
    return std::any_of(regions.begin(), regions.end(), [&](const auto& region) { return overlaps(region, inPlaceEnd(region)); });
}

bool GuestBufferMemory::DescriptorRangesOverlap(std::uint64_t address, std::size_t bytes, std::span<const std::pair<std::uint64_t, std::uint64_t>> superseded) const {
    const auto end = address + bytes;
    const auto overlaps = [&](const auto& range) { return address < range.second && range.first < end; };
    if (std::any_of(writes.begin(), writes.end(), overlaps)) return true;
    std::vector<bool> used(superseded.size(), false);
    for (const auto& range : reads) {
        if (!overlaps(range)) continue;
        std::size_t match = 0;
        while (match < superseded.size() && (used[match] || superseded[match] != range)) ++match;
        if (match == superseded.size()) return true;
        used[match] = true;
    }
    return false;
}

void GuestBufferMemory::DeviceReads(std::vector<std::pair<std::uint64_t, std::uint64_t>>& result) const {
    result.clear();
    if (!uploaded || committed) return;
    if (space != nullptr) {
        for (const auto& region : space->base) {
            if (region.direct != nullptr || region.mirror != nullptr) result.emplace_back(region.begin, region.end);
        }
    }
    for (const auto& region : regions) {
        if (region.direct != nullptr || region.mirror != nullptr) result.emplace_back(region.begin, region.end);
    }
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> GuestBufferMemory::DeviceReads() const {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> result;
    DeviceReads(result);
    return result;
}

void GuestBufferMemory::AddressStores(std::vector<std::pair<std::uint64_t, std::uint64_t>>& result) const {
    result.clear();
    if (!uploaded || committed) return;
    if (space != nullptr) {
        for (const auto& region : space->base) {
            if (addressWritable(region)) result.emplace_back(region.begin, inPlaceEnd(region));
        }
    }
    for (const auto& region : regions) {
        if (addressWritable(region)) result.emplace_back(region.begin, inPlaceEnd(region));
    }
}

void GuestBufferMemory::RecordStagingCopies(Recorder& recorder) {
    ResidentBuffer::FlushChanged(context);
    publishIntoMirrors();
    if (!uploaded || committed) return;
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    std::vector<Region*> copies;
    if (std::any_of(regions.begin(), regions.end(), [](const Region& region) { return region.gpuCopy && region.deviceLocal && !region.copiedBack; })) recorder.CloseRunOwing(this);
    for (auto& region : regions) {
        if (!region.gpuCopy || !region.deviceLocal) continue;
        // The previous use's copy-back was recorded by its MarkGpuWrites (or never, when that use
        // threw first: counted); this use records its own after its work, from the shadow this
        // copy-in refills. The import is the one the region was taken from (the caller checked its
        // serial), so the copy source still stands.
        if (!region.copiedBack && profile) Copies().stagedLost.fetch_add(1, std::memory_order_relaxed);
        region.copiedBack = false;
        region.passShadow.reset();
        copies.push_back(&region);
    }
    if (copies.empty()) return;
    Require(Recorder::Active() == &recorder, "staging copies recorded into a recorder that is not the device's");
    for (const auto* region : copies) {
        recorder.OpenBatch();
        flushStorageOverViews(region->begin, region->end, "cached copied buffer region");
    }
    if (profile) Copies().stagedReused.fetch_add(copies.size(), std::memory_order_relaxed);
    recordGpuCopies(copies, false, false);
}

std::uint64_t ImageMirrorSerial(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address || !mirrorsEnabled()) return 0;
    // A replaced Range expires the mirror (findMirror), and a replacement mirror has a new serial.
    const auto mirror = findMirror(context, address, address + bytes);
    return mirror != nullptr && !mirror->writable ? mirror->serial : 0;
}

static std::uint64_t NextHostImportSerial() {
    static std::uint64_t serials = 0;
    return ++serials;
}

std::uint64_t HostImportSerial(const Context& context, std::uint64_t address, std::size_t bytes, bool reconcile) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return 0;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    // An import whose registered range changed must not be reused: reconcile first, as an upload
    // does (the walk only runs when the registry changed since the last one).
    if (reconcile && GuestAllocations::GuestAllocationsGeneration_nid_postfix() != state.refreshedGeneration && !refreshedFromLoggedChanges(context, state)) static_cast<void>(refreshImports(context, state, GuestAllocations::GuestAllocationsAcquire_nid_postfix()));
    auto found = state.imports.upper_bound(address);
    if (found == state.imports.begin()) return 0;
    --found;
    auto& entry = found->second;
    if (address < entry.base || address + bytes > entry.base + entry.bytes) return 0;
    // Serials are handed out on first use: a fresh import starts at 0, so one made after an earlier
    // import of the same range was dropped can never repeat that import's serial.
    if (entry.serial == 0) entry.serial = NextHostImportSerial();
    return entry.serial;
}

bool HostImportView(const Context& context, std::uint64_t address, std::size_t bytes, VkDescriptorBufferInfo& view, std::uint64_t& serial) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    auto found = state.imports.upper_bound(address);
    if (found == state.imports.begin()) return false;
    --found;
    auto& entry = found->second;
    if (entry.buffer == VK_NULL_HANDLE || address < entry.base || address + bytes > entry.base + entry.bytes) return false;
    const auto offset = address - (entry.base - entry.lead);
    const auto alignment = std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, 4);
    if (offset % alignment != 0) return false;
    if (entry.serial == 0) entry.serial = NextHostImportSerial();
    serial = entry.serial;
    view = {entry.buffer, static_cast<VkDeviceSize>(offset), static_cast<VkDeviceSize>(bytes)};
    return true;
}

bool HostImportsUnchanged(const Context& context, const HostImportsProof& proof) {
    if (proof.device == VK_NULL_HANDLE || proof.device != context.device) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return state.device == proof.device && state.epoch == proof.epoch && state.refreshedGeneration == proof.refreshedGeneration && !importsStale(context, state);
}

bool TouchHostImportsIfUnchanged(const Context& context, const HostImportsProof& proof, std::span<const HostImport* const> imports) {
    if (proof.device == VK_NULL_HANDLE || proof.device != context.device) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != proof.device || state.epoch != proof.epoch || state.refreshedGeneration != proof.refreshedGeneration || importsStale(context, state)) return false;
    for (const auto* import : imports) {
        import->lastUse = ++state.useCounter;
        noteImportUse(state, *import, 0, 0);
    }
    return true;
}

bool HostImportsReconciledUnchanged(const Context& context, const HostImportsProof& proof) {
    if (proof.device == VK_NULL_HANDLE || proof.device != context.device) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != proof.device) return false;
    if (GuestAllocations::GuestAllocationsGeneration_nid_postfix() != state.refreshedGeneration && !refreshedFromLoggedChanges(context, state)) refreshImports(context, state, GuestAllocations::GuestAllocationsAcquire_nid_postfix());
    return state.device == proof.device && state.epoch == proof.epoch && state.inserted == proof.inserted;
}

std::uint64_t RetiredImportSerial() {
    return retiredImports.load(std::memory_order_acquire);
}

void SetDeviceLocalFullForTests(bool full) {
    deviceLocalFullForTests.store(full, std::memory_order_relaxed);
}

std::uint64_t StagingShadowsRefused() {
    return Copies().stagingRefused.load(std::memory_order_relaxed);
}

std::uint64_t ChangedCopySnapshotBytes() {
    return changedCopySnapshotBytes.load(std::memory_order_relaxed);
}

std::uint64_t ChangedCopySnapshotsMade() {
    return changedCopySnapshotsMade.load(std::memory_order_relaxed);
}

HostImportsProof HostImportsIdentity(const Context& context) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (importsStale(context, state)) return {};
    return {state.device, state.epoch, state.refreshedGeneration, state.inserted};
}

}
