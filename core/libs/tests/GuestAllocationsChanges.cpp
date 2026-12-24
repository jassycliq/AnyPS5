#include "prx/libc/include/GuestAllocations.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Spans = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

constexpr std::size_t RegionBytes = 0x40000;
constexpr std::size_t Alignment = 0x10000;

void Require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "guest allocation changes: %s\n", message);
    std::exit(1);
}

std::uint64_t Generation() {
    return GuestAllocations::GuestAllocationsGeneration_nid_postfix();
}

bool Since(std::uint64_t since, Spans& spans, std::uint64_t& current) {
    spans.clear();
    return GuestAllocations::GuestAllocationsChangesSince_nid_no_patch(since, spans, current);
}

bool Covers(Spans spans, std::uint64_t begin, std::uint64_t end) {
    std::sort(spans.begin(), spans.end());
    auto reached = begin;
    for (const auto& [first, last] : spans) {
        if (first > reached) break;
        reached = std::max(reached, last);
        if (reached >= end) return true;
    }
    return reached >= end;
}

struct Region {
    std::unique_ptr<unsigned char[]> storage{new unsigned char[RegionBytes + Alignment]};
    unsigned char* base = reinterpret_cast<unsigned char*>((reinterpret_cast<std::uintptr_t>(storage.get()) + Alignment - 1) & ~(Alignment - 1));
    std::uint64_t At(std::size_t offset) const { return reinterpret_cast<std::uintptr_t>(base) + offset; }
};

void Logged(const Region& region) {
    Spans spans;
    std::uint64_t current = 0;
    Require(!Since(0, spans, current), "a generation older than the log is answered");
    const auto start = Generation();
    Require(Since(start, spans, current) && spans.empty() && current == start, "the current generation reports changes");
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base, 0x10000, true, true, false);
    }
    Require(Since(start, spans, current) && current == start + 1 && Covers(spans, region.At(0), region.At(0x10000)), "an added range is not logged");
    const auto added = current;
    {
        GuestAllocations::Mutation mutation;
        mutation.Protect(region.base + 0x4000, 0x4000, true, false, false, [] {});
    }
    Require(Since(added, spans, current) && Covers(spans, region.At(0), region.At(0x10000)), "a protection does not log the pieces it re-creates");
    Require(!Covers(spans, region.At(0x10000), region.At(0x10001)), "a protection logs memory outside its ranges");
    const auto protectedAt = current;
    {
        GuestAllocations::Mutation mutation;
        mutation.RequireUnpinned(region.base + 0x9000, 0x1000);
    }
    Require(Since(protectedAt, spans, current) && current == protectedAt + 1 && Covers(spans, region.At(0x8000), region.At(0x10000)), "a renewed backing is not logged over its whole range");
    const auto renewed = current;
    {
        GuestAllocations::Mutation mutation;
        mutation.Remove(region.base);
    }
    Require(Since(renewed, spans, current) && Covers(spans, region.At(0), region.At(0x10000)), "a removed allocation is not logged");
    const auto removed = current;
    GuestAllocations::GuestAllocationsInvalidate_nid_postfix(region.At(0x20000), 0x1000);
    Require(Since(removed, spans, current) && current == removed + 1 && Covers(spans, region.At(0x20000), region.At(0x21000)), "an invalidation is not logged");
    Require(Since(start, spans, current) && Covers(spans, region.At(0), region.At(0x10000)) && Covers(spans, region.At(0x20000), region.At(0x21000)), "older changes are not reported with newer ones");
}

void Overflow(const Region& region) {
    Spans spans;
    std::uint64_t current = 0;
    const auto old = Generation();
    for (std::size_t index = 0; index < 20000; ++index) GuestAllocations::GuestAllocationsInvalidate_nid_postfix(region.At(0x30000), 0x10);
    Require(!Since(old, spans, current), "a generation whose changes were dropped is answered");
    const auto recent = Generation();
    GuestAllocations::GuestAllocationsInvalidate_nid_postfix(region.At(0x31000), 0x10);
    Require(Since(recent, spans, current) && spans.size() == 1 && Covers(spans, region.At(0x31000), region.At(0x31010)), "a recent generation is refused after an overflow");
}

std::atomic<std::size_t> waitRounds{0};
std::atomic<unsigned char*> toggledGap{nullptr};
std::atomic<bool> gapAdded{false};

bool CountRound(std::uintptr_t, std::size_t) {
    waitRounds.fetch_add(1);
    std::this_thread::yield();
    return false;
}

bool ToggleGap(std::uintptr_t, std::size_t) {
    const bool add = !gapAdded.load();
    {
        GuestAllocations::Mutation mutation;
        if (add) mutation.Add(toggledGap.load(), 0x4000, true, true, false);
        else mutation.Remove(toggledGap.load());
    }
    gapAdded.store(add);
    waitRounds.fetch_add(1);
    return false;
}

void AwaitRounds(std::size_t rounds) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (waitRounds.load() < rounds && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    Require(waitRounds.load() >= rounds, "the waiting mutation stopped calling its pin waiter");
}

std::uint64_t Lapses() {
    return GuestAllocations::GuestAllocationsRetiringLapsesForTest_nid_no_patch();
}

void Retiring(const Region& region) {
    Spans spans;
    std::uint64_t current = 0;
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base, 0x10000, true, true, false);
    }
    const auto before = Generation();
    Require(!GuestAllocations::GuestAllocationsRetiring_nid_no_patch(), "a range is retiring before any mutation");
    auto pin = GuestAllocations::GuestAllocationsPinReadable_nid_no_patch(region.At(0x1000), 0x3000);
    Require(pin != nullptr && pin->address == region.At(0), "the readable pin misses its registered range");
    waitRounds.store(0);
    GuestAllocations::GuestAllocationsSetPinWaiter_nid_postfix(CountRound);
    const auto lapses = Lapses();
    std::atomic<bool> done{false};
    std::thread remover([&] {
        GuestAllocations::Mutation mutation;
        mutation.Remove(region.base);
        done.store(true);
    });
    bool refused = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!refused && std::chrono::steady_clock::now() < deadline) {
        refused = !Since(before, spans, current);
        if (!refused) std::this_thread::yield();
    }
    Require(refused, "changes are answered while a range waits for its lease");
    Require(GuestAllocations::GuestAllocationsRetiring_nid_no_patch(), "a range waiting for its lease is not reported retiring");
    AwaitRounds(16);
    Require(Lapses() == lapses, "a range waiting for its lease stopped being reported retiring between wait rounds");
    Require(!done.load(), "a leased range was removed");
    Require(GuestAllocations::GuestAllocationsPinReadable_nid_no_patch(region.At(0x1000), 0x1000) == nullptr, "a retiring range accepts a new pin");
    pin.reset();
    remover.join();
    GuestAllocations::GuestAllocationsSetPinWaiter_nid_postfix(nullptr);
    Require(!GuestAllocations::GuestAllocationsRetiring_nid_no_patch(), "a range stays retiring after its mutation ended");
    Require(Since(before, spans, current) && Covers(spans, region.At(0), region.At(0x10000)), "the removal after the lease is not logged");
}

void MultiRangeRetiring(const Region& region) {
    using GuestAllocations::GuestAllocationsPinReadable_nid_no_patch;
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base, 0x4000, true, true, false);
        mutation.Add(region.base + 0x8000, 0x4000, true, true, false);
    }
    const auto before = Generation();
    auto second = GuestAllocationsPinReadable_nid_no_patch(region.At(0x8000), 0x1000);
    Require(second != nullptr, "the second range could not be pinned");
    std::thread mutator([&] {
        GuestAllocations::Mutation mutation;
        mutation.RequireUnpinned(region.base, 0x4000);
        mutation.RequireUnpinned(region.base + 0x8000, 0x4000);
    });
    Spans spans;
    std::uint64_t current = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (Since(before, spans, current) && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    Require(!Since(before, spans, current), "the multi-range mutation did not wait for the second lease");
    const auto rechecked = GuestAllocationsPinReadable_nid_no_patch(region.At(0), 0x1000);
    second.reset();
    mutator.join();
    Require(rechecked == nullptr, "the first range accepted a fresh pin while the mutation waited for the second");
    Require(GuestAllocationsPinReadable_nid_no_patch(region.At(0), 0x1000) != nullptr, "the first range stayed retired after the mutation ended");
    Require(GuestAllocationsPinReadable_nid_no_patch(region.At(0x8000), 0x1000) != nullptr, "the second range stayed retired after the mutation ended");
    GuestAllocations::Mutation().Remove(region.base);
    GuestAllocations::Mutation().Remove(region.base + 0x8000);
}

void ChangedSpanRetiring(const Region& region) {
    using GuestAllocations::GuestAllocationsPinReadable_nid_no_patch;
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base, 0x4000, true, true, false);
        mutation.Add(region.base + 0x8000, 0x4000, true, true, false);
    }
    auto pin = GuestAllocationsPinReadable_nid_no_patch(region.At(0x8000), 0x1000);
    Require(pin != nullptr, "the second range could not be pinned");
    toggledGap.store(region.base + 0x4000);
    gapAdded.store(false);
    waitRounds.store(0);
    GuestAllocations::GuestAllocationsSetPinWaiter_nid_postfix(ToggleGap);
    const auto lapses = Lapses();
    std::thread mutator([&] {
        GuestAllocations::Mutation mutation;
        const auto deadline = GuestAllocations::GuestAllocationsPinDeadline_nid_postfix();
        GuestAllocations::Spans spans;
        do {
            spans.clear();
            mutation.ForRegistered(region.base, 0xc000, [&](const void* span, std::size_t bytes) { spans.emplace_back(reinterpret_cast<std::uintptr_t>(span), bytes); });
        } while (mutation.WaitedForPins(spans, deadline));
    });
    AwaitRounds(64);
    Require(Lapses() == lapses, "the retiring count fell to zero while a waiting mutation merged and split its spans");
    Require(GuestAllocations::GuestAllocationsRetiring_nid_no_patch(), "a mutation whose spans changed while it waited is not reported retiring");
    Require(GuestAllocationsPinReadable_nid_no_patch(region.At(0), 0x1000) == nullptr, "a range accepted a new pin while the waiting mutation changed its spans");
    pin.reset();
    mutator.join();
    GuestAllocations::GuestAllocationsSetPinWaiter_nid_postfix(nullptr);
    Require(!GuestAllocations::GuestAllocationsRetiring_nid_no_patch(), "a range stays retiring after a mutation with changed spans ended");
    if (gapAdded.load()) GuestAllocations::Mutation().Remove(region.base + 0x4000);
    GuestAllocations::Mutation().Remove(region.base);
    GuestAllocations::Mutation().Remove(region.base + 0x8000);
}

void ReadablePin(const Region& region) {
    using GuestAllocations::GuestAllocationsPinReadable_nid_no_patch;
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base, 0x10000, true, true, false);
        mutation.Protect(region.base + 0x4000, 0x4000, false, false, false, [] {});
    }
    Require(GuestAllocationsPinReadable_nid_no_patch(region.At(0x3000), 0x1000) != nullptr, "a readable range ending on the boundary is refused");
    Require(GuestAllocationsPinReadable_nid_no_patch(region.At(0x3000), 0x1001) == nullptr, "a pin crosses into a separate range");
    Require(GuestAllocationsPinReadable_nid_no_patch(region.At(0x4000), 0x1000) == nullptr, "an unreadable range is pinned");
    Require(GuestAllocationsPinReadable_nid_no_patch(region.At(0), 0) == nullptr, "an empty range is pinned");
    Require(GuestAllocationsPinReadable_nid_no_patch(std::numeric_limits<std::uintptr_t>::max() - 1u, 2u) == nullptr, "a wrapping range is pinned");
    Require(GuestAllocationsPinReadable_nid_no_patch(region.At(0x20000), 0x1000) == nullptr, "an unregistered range is pinned");
    GuestAllocations::Mutation().Remove(region.base);
}

bool Holds(const GuestAllocations::Lease& lease, std::uint64_t address) {
    return std::any_of(lease.begin(), lease.end(), [&](const auto& range) { return range->address <= address && address < range->address + range->bytes; });
}

bool Listed(std::uint64_t address) {
    const bool acquired = Holds(GuestAllocations::GuestAllocationsAcquire_nid_postfix(), address);
    Require(Holds(GuestAllocations::GuestAllocationsAcquireAll_nid_postfix(), address) == acquired, "the leases of readable and of all ranges differ on an expected unmap");
    const auto range = GuestAllocations::GuestAllocationsLookup_nid_postfix(static_cast<std::uintptr_t>(address), false);
    const GuestAllocations::Mapped mapped{range};
    Require(Holds(GuestAllocations::GuestAllocationsAcquireMapped_nid_no_patch(mapped), address) == acquired, "the lease of new mappings differs on an expected unmap");
    Require((GuestAllocations::GuestAllocationsPinReadable_nid_no_patch(static_cast<std::uintptr_t>(address), 1) != nullptr) == acquired, "a new pin differs from the leases on an expected unmap");
    Require(Holds(GuestAllocations::GuestAllocationsAcquireRegistered_nid_postfix(), address), "an expected unmap hides a registered range");
    return acquired;
}

void ExpectedUnmaps(const Region& region) {
    constexpr std::size_t block = 0x10000;
    const auto add = [&](std::size_t index) {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base + index * block, block, true, true, false);
    };
    const auto remove = [&](std::size_t index) {
        GuestAllocations::Mutation mutation;
        mutation.Remove(region.base + index * block);
    };
    const auto at = [&](std::size_t index) { return region.At(index * block); };
    for (std::size_t index = 0; index < 4; ++index) add(index);
    const std::array<std::pair<std::uintptr_t, std::size_t>, 3> unmaps{{{at(0), block}, {at(1), block}, {at(2), block / 2}}};
    Require(GuestAllocations::GuestAllocationsExpectUnmaps_nid_no_patch(unmaps.data(), unmaps.size()) == 0, "unmaps are expected without anything to wait for");
    GuestAllocations::GuestAllocationsSetPinWaiter_nid_postfix([](std::uintptr_t, std::size_t) { return true; });
    Require(GuestAllocations::GuestAllocationsExpectUnmaps_nid_no_patch(unmaps.data(), 1) == 0, "a single unmap is expected as a run");
    const auto token = GuestAllocations::GuestAllocationsExpectUnmaps_nid_no_patch(unmaps.data(), unmaps.size());
    Require(token != 0, "a run of unmaps is not expected");
    Spans spans;
    std::uint64_t current = 0;
    const auto expected = Generation();
    for (std::size_t index = 0; index < 4; ++index) Require(Listed(at(index)), "an expected unmap hides its range before anything waits");
    auto taken = GuestAllocations::GuestAllocationsTakeExpectedUnmaps_nid_no_patch(at(0), block);
    Require(taken.added == 3 && !taken.again && taken.spans.size() == 1 && taken.spans.front() == std::pair<std::uintptr_t, std::size_t>(at(0), 2 * block + block / 2), "a run of unmaps is not taken at once");
    Require(!Listed(at(0)) && !Listed(at(1)), "a new lease holds a range of the run");
    Require(Listed(at(2)) && Listed(at(3)), "a run of unmaps hides memory that stays mapped");
    Require(Since(expected, spans, current) && spans.empty() && current == expected, "taking a run of unmaps logs a change");
    remove(0);
    Require(Since(expected, spans, current) && Covers(spans, at(0), at(1)) && !Covers(spans, at(1), at(1) + 1), "an unmap of the run is not logged alone");
    add(0);
    Require(Listed(at(0)) && !Listed(at(1)), "memory mapped again inside the run stays hidden");
    taken = GuestAllocations::GuestAllocationsTakeExpectedUnmaps_nid_no_patch(at(1), block);
    Require(taken.added == 0 && taken.again && taken.spans.size() == 1 && taken.spans.front() == std::pair<std::uintptr_t, std::size_t>(at(1), block + block / 2), "a second wait inside the run is not reported");
    const auto before = Generation();
    GuestAllocations::GuestAllocationsEndExpectedUnmaps_nid_no_patch(token);
    Require(Listed(at(1)) && Listed(at(2)), "an unmap that never came keeps its range hidden");
    Require(Since(before, spans, current) && Covers(spans, at(1), at(2) + block / 2), "a range that came back is not logged");
    taken = GuestAllocations::GuestAllocationsTakeExpectedUnmaps_nid_no_patch(at(3), block);
    Require(taken.added == 0 && !taken.again && taken.spans.size() == 1 && Listed(at(3)), "an ended run is taken again");
    GuestAllocations::GuestAllocationsSetPinWaiter_nid_postfix(nullptr);
    for (std::size_t index = 0; index < 4; ++index) remove(index);
}

void Untracked() {
    Spans spans;
    std::uint64_t current = 0;
    const auto before = Generation();
    {
        GuestAllocations::Mutation mutation;
        mutation.RegisterMainImage();
    }
    Require(!Since(before, spans, current), "changes are answered across an image registration");
    const auto after = Generation();
    Require(Since(after, spans, current) && spans.empty(), "generations after an image registration are refused");
}

}

int main() {
    const Region region;
    Logged(region);
    Overflow(region);
    ReadablePin(region);
    Retiring(region);
    MultiRangeRetiring(region);
    ChangedSpanRetiring(region);
    ExpectedUnmaps(region);
    Untracked();
    return 0;
}
