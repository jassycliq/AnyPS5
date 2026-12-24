#include "prx/libSceAgcDriver/Graphics/include/PipelineBinaryPack.hpp"
#include "prx/libSceAgcDriver/Graphics/src/JournalFile.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace Binaries = AgcDriver::Graphics::PipelineBinaries;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

Binaries::Key KeyOf(std::uint8_t seed, std::uint32_t size = 20u) {
    Binaries::Key key;
    key.size = size;
    for (std::uint32_t index = 0; index < size; ++index) key.bytes[index] = static_cast<std::uint8_t>(seed + index * 7u);
    return key;
}

Binaries::Record Sample(std::uint64_t seed, const Binaries::Key& globalKey, std::uint8_t pipelineSeed = 0) {
    Binaries::Record record;
    record.identity = {0x1000u + seed, 0x2000u + seed * 3u, seed & 1u};
    record.pipelineKey = KeyOf(static_cast<std::uint8_t>(0x40u + seed + pipelineSeed), 32u);
    record.globalKey = globalKey;
    for (std::uint64_t index = 0; index < 1u + seed % 3u; ++index) {
        Binaries::Binary binary;
        binary.key = KeyOf(static_cast<std::uint8_t>(0x80u + seed * 4u + index + pipelineSeed), 16u);
        binary.data.resize(100u + seed * 37u + index * 5u);
        for (std::size_t at = 0; at < binary.data.size(); ++at) binary.data[at] = static_cast<std::byte>((at * 13u + seed + index + pipelineSeed) & 0xffu);
        record.binaries.push_back(std::move(binary));
    }
    return record;
}

std::vector<std::byte> ReadBytes(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::vector<char> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    std::vector<std::byte> out(bytes.size());
    if (!bytes.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

void WriteBytes(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    Require(static_cast<bool>(file), "cannot write " + path.string());
}

std::uint64_t FileSize(const std::filesystem::path& path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    return error ? 0u : size;
}

constexpr std::uint64_t Unlimited = std::uint64_t{1} << 40u;

void RoundTrips() {
    const auto global = KeyOf(1u, 32u);
    for (std::uint64_t seed = 0; seed < 6u; ++seed) {
        const auto record = Sample(seed, global);
        const auto payload = Binaries::EncodePayload(record);
        const auto decoded = Binaries::DecodePayload(payload);
        Require(decoded.has_value() && *decoded == record, "a record does not round-trip");
        const auto headOnly = Binaries::DecodePayload(payload, false);
        Require(headOnly.has_value() && headOnly->identity == record.identity && headOnly->pipelineKey == record.pipelineKey && headOnly->globalKey == record.globalKey && headOnly->binaries.size() == record.binaries.size() && headOnly->binaries[0].data.empty(), "a record read without its data does not keep its keys");
        for (std::size_t cut = 0; cut < payload.size(); cut += 7u) Require(!Binaries::DecodePayload(std::span(payload).first(cut)).has_value(), "a truncated record decodes");
        auto longer = payload;
        longer.push_back(std::byte{0});
        Require(!Binaries::DecodePayload(longer).has_value(), "a record with trailing bytes decodes");
    }
    auto empty = Sample(0, global);
    empty.binaries.clear();
    Require(!Binaries::DecodePayload(Binaries::EncodePayload(empty)).has_value(), "a record without binaries decodes");
    auto keyless = Sample(1, global);
    keyless.pipelineKey.size = 0u;
    Require(!Binaries::DecodePayload(Binaries::EncodePayload(keyless)).has_value(), "a record with an empty pipeline key decodes");
    auto oversized = Sample(1, global);
    oversized.globalKey.size = VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR + 1u;
    Require(!Binaries::DecodePayload(Binaries::EncodePayload(oversized)).has_value(), "a record with a global key longer than Vulkan allows decodes");
    auto emptyData = Sample(2, global);
    emptyData.binaries[0].data.clear();
    Require(!Binaries::DecodePayload(Binaries::EncodePayload(emptyData)).has_value(), "a record with an empty binary decodes");
    VkPipelineBinaryKeyKHR vulkan{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    vulkan.keySize = 12u;
    for (std::uint32_t index = 0; index < VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR; ++index) vulkan.key[index] = static_cast<std::uint8_t>(0xa0u + index);
    const auto key = Binaries::Key::Of(vulkan);
    Require(key.size == 12u && key.bytes[11] == 0xabu && key.bytes[12] == 0u, "a Vulkan key keeps bytes past its size");
    const auto back = key.Vulkan();
    Require(back.sType == VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR && back.keySize == 12u && std::memcmp(back.key, vulkan.key, 12u) == 0, "a key does not give back its Vulkan key");
    std::puts("pipeline binary pack records: records round-trip and malformed ones are refused");
}

void AppendAndReopen(const std::filesystem::path& directory) {
    const auto path = directory / "append.pack";
    const auto global = KeyOf(2u, 32u);
    const auto first = Sample(1, global);
    const auto second = Sample(2, global);
    {
        Binaries::Pack pack(path, global, Unlimited);
        const auto opened = pack.Open();
        Require(opened.records == 0u && opened.bytes == 0u && !opened.replaced, "a missing pack opens with records");
        Require(!pack.Find(first.identity, first.pipelineKey).has_value(), "an empty pack finds a record");
        std::uint64_t written = 0;
        Require(pack.Append(first, false, &written) == Binaries::AppendOutcome::Written && written == Binaries::FileHeaderBytes + Binaries::FrameRecord(first).size(), "the first record was not written with the file header");
        Require(pack.Append(second, false, &written) == Binaries::AppendOutcome::Written && written == Binaries::FrameRecord(second).size(), "the second record was not appended");
        Require(pack.Append(first, false) == Binaries::AppendOutcome::Present, "a record already in the pack was appended again");
        Require(pack.Records() == 2u && pack.Bytes() == FileSize(path), "the index does not match the file");
        const auto found = pack.Find(first.identity, first.pipelineKey);
        Require(found.has_value() && *found == first, "an appended record is not found whole");
    }
    Binaries::Pack reopened(path, global, Unlimited);
    const auto opened = reopened.Open();
    Require(opened.records == 2u && opened.damaged == 0u && opened.otherKeys == 0u && opened.cutBytes == 0u && opened.bytes == FileSize(path), "a reopened pack does not index its records");
    Require(reopened.Find(second.identity, second.pipelineKey) == second && reopened.Find(first.identity, first.pipelineKey) == first, "a reopened pack does not find its records");
    std::puts("pipeline binary pack append: records are appended once and found again after a reopen");
}

void TornTail(const std::filesystem::path& directory) {
    const auto path = directory / "torn.pack";
    const auto global = KeyOf(3u, 32u);
    {
        Binaries::Pack pack(path, global, Unlimited);
        static_cast<void>(pack.Open());
        for (std::uint64_t seed = 0; seed < 2u; ++seed) Require(pack.Append(Sample(seed, global), false) == Binaries::AppendOutcome::Written, "a record was not written");
    }
    const auto whole = FileSize(path);
    const auto third = Binaries::FrameRecord(Sample(2, global));
    auto bytes = ReadBytes(path);
    bytes.insert(bytes.end(), third.begin(), third.begin() + static_cast<std::ptrdiff_t>(third.size() / 2u));
    WriteBytes(path, bytes);
    Binaries::Pack pack(path, global, Unlimited);
    const auto opened = pack.Open();
    Require(opened.records == 2u && opened.cutBytes == third.size() / 2u && opened.bytes == whole && FileSize(path) == whole, "an unfinished record at the end was not cut: " + std::to_string(opened.cutBytes) + " bytes cut");
    Require(pack.Append(Sample(2, global), false) == Binaries::AppendOutcome::Written && pack.Records() == 3u, "a record was not appended after the cut");
    Binaries::Pack reopened(path, global, Unlimited);
    Require(reopened.Open().records == 3u && reopened.Find(Sample(2, global).identity, Sample(2, global).pipelineKey) == Sample(2, global), "the record appended after the cut is not found");
    auto grown = ReadBytes(path);
    const auto fourth = Binaries::FrameRecord(Sample(3, global));
    grown.insert(grown.end(), fourth.begin(), fourth.begin() + 40);
    WriteBytes(path, grown);
    Require(reopened.Append(Sample(4, global), false) == Binaries::AppendOutcome::Written && reopened.Records() == 4u, "an append did not cut another writer's unfinished record first");
    Binaries::Pack last(path, global, Unlimited);
    const auto settled = last.Open();
    Require(settled.records == 4u && settled.cutBytes == 0u && settled.damaged == 0u, "an append left an unfinished record in the pack");
    std::puts("pipeline binary pack torn tail: an unfinished record is cut at open and before an append");
}

void HashMismatchSkipped(const std::filesystem::path& directory) {
    const auto path = directory / "damaged.pack";
    const auto global = KeyOf(4u, 32u);
    std::vector<std::uint64_t> offsets;
    {
        Binaries::Pack pack(path, global, Unlimited);
        static_cast<void>(pack.Open());
        for (std::uint64_t seed = 0; seed < 3u; ++seed) {
            offsets.push_back(pack.Bytes() == 0u ? Binaries::FileHeaderBytes : pack.Bytes());
            Require(pack.Append(Sample(seed, global), false) == Binaries::AppendOutcome::Written, "a record was not written");
        }
    }
    auto bytes = ReadBytes(path);
    const auto damagedAt = offsets[1] + sizeof(AgcDriver::Graphics::JournalRecordHeader) + 40u;
    bytes[static_cast<std::size_t>(damagedAt)] ^= std::byte{0x5a};
    WriteBytes(path, bytes);
    Binaries::Pack pack(path, global, Unlimited);
    const auto opened = pack.Open();
    Require(opened.records == 2u && opened.damaged == 1u && opened.cutBytes == 0u && FileSize(path) == bytes.size(), "a record whose hash does not match was not skipped alone");
    Require(!pack.Find(Sample(1, global).identity, Sample(1, global).pipelineKey).has_value(), "a damaged record was found");
    Require(pack.Find(Sample(2, global).identity, Sample(2, global).pipelineKey) == Sample(2, global), "the record after a damaged one was lost");
    Require(pack.Append(Sample(1, global), false) == Binaries::AppendOutcome::Written && pack.Find(Sample(1, global).identity, Sample(1, global).pipelineKey) == Sample(1, global), "a damaged record could not be stored again");
    auto later = ReadBytes(path);
    later[static_cast<std::size_t>(offsets[2] + sizeof(AgcDriver::Graphics::JournalRecordHeader) + 60u)] ^= std::byte{0x33};
    WriteBytes(path, later);
    Require(!pack.Find(Sample(2, global).identity, Sample(2, global).pipelineKey).has_value() && pack.Damaged() == 2u && pack.Records() == 2u, "a record damaged after the open was found or kept in the index");
    std::puts("pipeline binary pack hash: a damaged record is skipped and the records after it are kept");
}

void GlobalKeyRefused(const std::filesystem::path& directory) {
    const auto path = directory / "devices.pack";
    const auto first = KeyOf(5u, 32u);
    const auto second = KeyOf(6u, 24u);
    {
        Binaries::Pack pack(path, first, Unlimited);
        static_cast<void>(pack.Open());
        for (std::uint64_t seed = 0; seed < 2u; ++seed) Require(pack.Append(Sample(seed, first), false) == Binaries::AppendOutcome::Written, "a record was not written");
        Require(pack.Append(Sample(5, second), false) == Binaries::AppendOutcome::Failed, "a record of another global key was appended");
    }
    Binaries::Pack other(path, second, Unlimited);
    const auto opened = other.Open();
    Require(opened.records == 0u && opened.otherKeys == 2u && opened.cutBytes == 0u, "records of another global key were indexed");
    auto mismatched = Sample(0, second);
    mismatched.identity = Sample(0, first).identity;
    mismatched.pipelineKey = Sample(0, first).pipelineKey;
    Require(!other.Find(mismatched.identity, mismatched.pipelineKey).has_value() && !other.Holds(mismatched.identity), "a record of another global key was found");
    Require(other.Append(mismatched, false) == Binaries::AppendOutcome::Written && other.Find(mismatched.identity, mismatched.pipelineKey) == mismatched, "a record of the second global key was not stored beside the first one's");
    Binaries::Pack back(path, first, Unlimited);
    const auto reopened = back.Open();
    Require(reopened.records == 2u && reopened.otherKeys == 1u && back.Find(Sample(0, first).identity, Sample(0, first).pipelineKey) == Sample(0, first), "the first global key does not keep its own records");
    std::puts("pipeline binary pack global key: records of another device or driver are never indexed or found");
}

void IndexLookup(const std::filesystem::path& directory) {
    const auto path = directory / "index.pack";
    const auto global = KeyOf(7u, 32u);
    Binaries::Pack pack(path, global, Unlimited);
    static_cast<void>(pack.Open());
    const auto base = Sample(3, global);
    auto otherKey = Sample(3, global, 9u);
    otherKey.identity = base.identity;
    Require(otherKey.pipelineKey != base.pipelineKey, "the samples share a pipeline key");
    Require(pack.Append(base, false) == Binaries::AppendOutcome::Written && pack.Append(otherKey, false) == Binaries::AppendOutcome::Written, "two pipeline keys of one identity were not both stored");
    Require(pack.Find(base.identity, base.pipelineKey) == base && pack.Find(otherKey.identity, otherKey.pipelineKey) == otherKey, "an identity's records are not told apart by their pipeline key");
    Require(!pack.Find(base.identity, KeyOf(0x11u, 32u)).has_value() && pack.Holds(base.identity), "an identity without the asked pipeline key was found");
    auto otherIdentity = base;
    otherIdentity.identity.variant ^= 2u;
    Require(!pack.Find(otherIdentity.identity, base.pipelineKey).has_value() && !pack.Holds(otherIdentity.identity), "another variant of the identity was found");
    auto replaced = base;
    replaced.binaries[0].data[0] ^= std::byte{0xff};
    Require(pack.Append(replaced, false) == Binaries::AppendOutcome::Present, "a present record was replaced without being asked to");
    Require(pack.Append(replaced, true) == Binaries::AppendOutcome::Written && pack.Find(base.identity, base.pipelineKey) == replaced && pack.Records() == 2u, "a replacing record does not take the place of the earlier one");
    pack.Forget(otherKey.identity, otherKey.pipelineKey);
    Require(!pack.Find(otherKey.identity, otherKey.pipelineKey).has_value() && pack.Append(otherKey, false) == Binaries::AppendOutcome::Written, "a forgotten record was still found or could not be stored again");
    Binaries::Pack reopened(path, global, Unlimited);
    Require(reopened.Open().records == 2u && reopened.Find(base.identity, base.pipelineKey) == replaced, "a reopened pack does not take the newest record of a key");
    std::puts("pipeline binary pack index: lookups need the identity and the pipeline key, and the newest record of a key wins");
}

void ForeignFilesAndCap(const std::filesystem::path& directory) {
    const auto global = KeyOf(8u, 32u);
    const auto foreign = directory / "foreign.pack";
    std::vector<std::byte> garbage(100u, std::byte{0x42});
    WriteBytes(foreign, garbage);
    {
        Binaries::Pack pack(foreign, global, Unlimited);
        const auto opened = pack.Open();
        Require(opened.replaced && opened.records == 0u && FileSize(foreign) == Binaries::FileHeaderBytes, "a file of another format was not replaced by an empty pack");
        Require(pack.Append(Sample(0, global), false) == Binaries::AppendOutcome::Written, "a record could not be appended to the replaced file");
    }
    const auto capped = directory / "capped.pack";
    const auto record = Sample(4, global);
    const auto room = Binaries::FileHeaderBytes + Binaries::FrameRecord(record).size();
    Binaries::Pack pack(capped, global, room + Binaries::FrameRecord(Sample(5, global)).size() - 8u);
    static_cast<void>(pack.Open());
    Require(!pack.Full(), "an empty pack under its cap says it is full");
    Require(pack.Append(record, false) == Binaries::AppendOutcome::Written && !pack.Full(), "a record that fits under the cap was refused, or filled a pack that still has room");
    Require(pack.Append(Sample(5, global), false) == Binaries::AppendOutcome::Full && FileSize(capped) == room && pack.Records() == 1u, "a record past the cap was written");
    Require(pack.Full(), "a pack that refused a record for its cap does not say it is full");
    Binaries::Pack none(directory / "none.pack", global, 0u);
    static_cast<void>(none.Open());
    Require(none.Full(), "a pack capped at nothing does not say it is full before its first append");
    std::puts("pipeline binary pack files: a file of another format starts over, and the size cap stops appends and marks the pack full");
}

}

void OpenWhileLocked(const std::filesystem::path& directory) {
    const auto path = directory / "locked.pack";
    const auto global = KeyOf(9u, 32u);
    {
        Binaries::Pack writer(path, global, Unlimited);
        static_cast<void>(writer.Open());
        for (std::uint64_t seed = 0; seed < 4u; ++seed) Require(writer.Append(Sample(seed, global), false) == Binaries::AppendOutcome::Written, "a record was not written");
    }
    auto lockPath = path;
    lockPath += ".lock";
    std::optional<AgcDriver::Graphics::JournalFileLock> held;
    held.emplace(lockPath);
    Require(held->Held(), "the test could not take the pack's lock file");
    Binaries::Pack reader(path, global, Unlimited);
    Binaries::OpenSummary summary;
    std::atomic<bool> opened{false};
    std::thread opener([&] {
        summary = reader.Open();
        opened.store(true);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!opened.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool openedWhileHeld = opened.load();
    held.reset();
    opener.join();
    Require(openedWhileHeld, "opening a pack with no unfinished record waited for its lock file, so another process's scan or append stalls the thread that opens it");
    Require(summary.records == 4u && summary.cutBytes == 0u && summary.locked && reader.Find(Sample(3, global).identity, Sample(3, global).pipelineKey) == Sample(3, global), "a pack opened while another holder had its lock file did not index its records");
    std::puts("pipeline binary pack open: a whole pack is scanned without its lock file, which is taken only to cut an unfinished record");
}

void FindAfterAnotherWriter(const std::filesystem::path& directory) {
    const auto path = directory / "shared.pack";
    const auto global = KeyOf(10u, 32u);
    Binaries::Pack reader(path, global, Unlimited);
    Require(reader.Open().records == 0u, "a pack that does not exist yet opened with records");
    Binaries::Pack writer(path, global, Unlimited);
    static_cast<void>(writer.Open());
    Require(writer.Append(Sample(0, global), false) == Binaries::AppendOutcome::Written, "the other writer's first record was not written");
    Require(reader.Find(Sample(0, global).identity, Sample(0, global).pipelineKey) == Sample(0, global), "a record another writer put in a pack that did not exist at the open was not found");
    Require(writer.Append(Sample(1, global), false) == Binaries::AppendOutcome::Written, "the other writer's second record was not written");
    auto lockPath = path;
    lockPath += ".lock";
    const AgcDriver::Graphics::JournalFileLock held(lockPath);
    Require(held.Held(), "the test could not take the pack's lock file");
    Require(reader.Find(Sample(1, global).identity, Sample(1, global).pipelineKey) == Sample(1, global) && reader.Records() == 2u, "a record another writer appended after this pack's last scan was not found, so its pipeline would be compiled again");
    Require(!reader.Find(Sample(2, global).identity, Sample(2, global).pipelineKey).has_value(), "a record no writer appended was found");
    std::puts("pipeline binary pack lookup: a miss first indexes what another writer appended since the last scan, without the lock file");
}

int main() {
    try {
        const auto directory = std::filesystem::temp_directory_path() / ("aps5-pipeline-binary-pack-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(directory);
        struct Cleanup {
            std::filesystem::path directory;
            ~Cleanup() {
                std::error_code error;
                std::filesystem::remove_all(directory, error);
            }
        } cleanup{directory};
        RoundTrips();
        AppendAndReopen(directory);
        TornTail(directory);
        HashMismatchSkipped(directory);
        GlobalKeyRefused(directory);
        IndexLookup(directory);
        ForeignFilesAndCap(directory);
        OpenWhileLocked(directory);
        FindAfterAnotherWriter(directory);
        std::puts("pipeline binary pack tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
