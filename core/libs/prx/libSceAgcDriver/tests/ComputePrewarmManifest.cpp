#include "prx/libSceAgcDriver/Graphics/include/ComputePrewarmManifest.hpp"
#include "prx/libSceAgcDriver/Graphics/src/JournalFile.hpp"
#include "ShaderCacheDirectory.hpp"
#include "tests/CommandLineArgument.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace AgcDriver::Graphics::PrewarmManifest;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

ProgramKey SampleKey(std::uint64_t seed) {
    return {0x1000u + seed, 0x2000u + seed * 3u, static_cast<std::uint32_t>(40u + seed), 0u};
}

PipelineRecord SamplePipeline(std::uint64_t version, std::uint64_t seed) {
    PipelineRecord record;
    record.sourceVersion = version;
    record.key = SampleKey(seed);
    record.sequence = seed;
    record.spirvWords = 600000u + seed;
    record.identity = {0x1111u + seed, 0x2222u + seed};
    record.pushBytes = 32u;
    record.hostSubgroupSize = 32u;
    record.flags = PipelineSpecialized | PipelineFullSubgroups;
    record.scratchPoolSlotDwords = 0u;
    record.workgroupMemoryDwords = 4u;
    record.classes.assign(32u, 0u);
    record.constants = {{8237u, 0u}, {8238u, 0xffffffffu}, {static_cast<std::uint32_t>(seed), 7u}};
    record.bindings = {{0u, 0u, ShaderRecompiler::DescriptorKind::StorageBuffer, ShaderRecompiler::DescriptorRole::GuestBuffers, 2u}, {0u, 3u, ShaderRecompiler::DescriptorKind::SampledImage, ShaderRecompiler::DescriptorRole::GuestImages, 1u}};
    return record;
}

ProgramRecord SampleProgram(std::uint64_t version, std::uint64_t seed) {
    ProgramRecord record;
    record.sourceVersion = version;
    record.key = SampleKey(seed);
    record.waveSize = 64u;
    record.flags = ProgramHasRequest;
    record.request = std::string(4096u, 'A') + std::to_string(seed);
    return record;
}

std::vector<std::byte> Framed(std::span<const Record> records) {
    auto bytes = NewFileHeader();
    for (const auto& record : records) {
        const AgcDriver::Graphics::JournalRecordHeader header{record.kind, 0u, record.payload.size(), ShaderRecompiler::HashBytes(record.payload)};
        const auto offset = bytes.size();
        bytes.resize(offset + sizeof(header));
        std::memcpy(bytes.data() + offset, &header, sizeof(header));
        bytes.insert(bytes.end(), record.payload.begin(), record.payload.end());
        bytes.resize(static_cast<std::size_t>(AgcDriver::Graphics::PaddedJournalBytes(bytes.size())));
    }
    return bytes;
}

void WriteBytes(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    Require(static_cast<bool>(file), "cannot write " + path.string());
}

std::vector<std::byte> ReadBytes(const std::filesystem::path& path) {
    std::vector<std::byte> bytes;
    Require(ShaderRecompiler::ReadWholeFile(path, bytes), "cannot read " + path.string());
    return bytes;
}

void RoundTrips() {
    const VersionRecord version{0x5aba23b8bbfd1a7cull, OriginImported, 1700000000};
    const auto decodedVersion = DecodeVersion(Encode(version).payload);
    Require(decodedVersion.has_value() && *decodedVersion == version, "a version record did not round trip");
    const auto program = SampleProgram(7u, 3u);
    const auto encodedProgram = Encode(program);
    Require(encodedProgram.payload.size() < program.request.size(), "a program record's request was not compressed");
    const auto decodedProgram = DecodeProgram(encodedProgram.payload);
    Require(decodedProgram.has_value() && *decodedProgram == program, "a program record did not round trip");
    const auto pipeline = SamplePipeline(7u, 3u);
    const auto decodedPipeline = DecodePipeline(Encode(pipeline).payload);
    Require(decodedPipeline.has_value() && *decodedPipeline == pipeline, "a pipeline record did not round trip");
    auto truncated = Encode(pipeline).payload;
    truncated.pop_back();
    Require(!DecodePipeline(truncated).has_value(), "a truncated pipeline record decoded");
    auto other = pipeline;
    other.constants.back().value ^= 1u;
    Require(PipelineRecordHash(other) != PipelineRecordHash(pipeline) && SpecializationHash(other.classes, other.constants) != SpecializationHash(pipeline.classes, pipeline.constants), "a pipeline record with another constant hashes like the first");
    auto relabelled = pipeline;
    relabelled.sequence += 100u;
    relabelled.identity.low ^= 1u;
    Require(PipelineRecordHash(relabelled) == PipelineRecordHash(pipeline), "a pipeline record's dedupe hash depends on its sequence or identity");
    std::puts("manifest round trips: version, program and pipeline records decode to what was encoded");
}

void TornTailAndBadHash(const std::filesystem::path& directory) {
    const auto path = directory / "torn.manifest";
    const std::vector<Record> records{Encode(VersionRecord{1u, OriginRecorded, 0}), Encode(SamplePipeline(1u, 1u)), Encode(SamplePipeline(1u, 2u))};
    auto bytes = Framed(records);
    const auto whole = bytes.size();
    const auto extra = Framed(std::vector<Record>{Encode(SamplePipeline(1u, 3u))});
    bytes.insert(bytes.end(), extra.begin() + static_cast<std::ptrdiff_t>(FileHeaderBytes), extra.begin() + static_cast<std::ptrdiff_t>(FileHeaderBytes + 40u));
    WriteBytes(path, bytes);
    const auto torn = Read(path);
    Require(torn.headerValid && torn.pipelines.size() == 2u && torn.validBytes == whole && torn.fileBytes == bytes.size(), "a torn tail was not left out of the read");
    Require(Append(path, std::vector<Record>{Encode(SamplePipeline(1u, 4u))}), "cannot append after a torn tail");
    const auto appended = Read(path);
    Require(appended.pipelines.size() == 3u && appended.validBytes == appended.fileBytes && appended.pipelines.back().sequence == 4u, "the append did not cut the torn tail before its record");
    auto corrupt = Framed(records);
    const auto secondPayload = FileHeaderBytes + AgcDriver::Graphics::PaddedJournalBytes(sizeof(AgcDriver::Graphics::JournalRecordHeader) + records[0].payload.size()) + sizeof(AgcDriver::Graphics::JournalRecordHeader);
    corrupt[secondPayload + 8u] ^= std::byte{1};
    const auto stopped = Parse(corrupt);
    Require(stopped.headerValid && stopped.versions.size() == 1u && stopped.pipelines.empty(), "a record with a bad hash did not stop the read");
    std::vector<std::byte> foreign = Framed(records);
    foreign[0] ^= std::byte{1};
    Require(!Parse(foreign).headerValid, "a file with another magic was read");
    std::puts("manifest tails: a torn tail is cut before the next append and a bad hash stops the read");
}

void Retention(const std::filesystem::path& directory) {
    const auto path = directory / "retention.manifest";
    std::vector<Record> records;
    const std::vector<std::uint64_t> versions{11u, 12u, 13u, 14u, 15u};
    for (const auto version : versions) {
        records.push_back(Encode(VersionRecord{version, OriginRecorded, 0}));
        records.push_back(Encode(SamplePipeline(version, version)));
    }
    records.push_back(Encode(SamplePipeline(12u, 99u)));
    records.push_back(Encode(SamplePipeline(20u, 1u)));
    WriteBytes(path, Framed(records));
    Require(Read(path).versionOrder == std::vector<std::uint64_t>{20u, 12u, 15u, 14u, 13u, 11u}, "the versions are not ordered by their newest record");
    Require(Compact(path, 20u, 2u), "the manifest could not be compacted");
    const auto kept = Read(path);
    std::set<std::uint64_t> left;
    for (const auto& pipeline : kept.pipelines) left.insert(pipeline.sourceVersion);
    Require(left == std::set<std::uint64_t>{20u, 12u, 15u} && kept.validBytes == kept.fileBytes, "compaction did not keep the current version and the two newest others");
    Require(Append(path, std::vector<Record>{Encode(SamplePipeline(20u, 2u))}) && Read(path).pipelines.size() == kept.pipelines.size() + 1u, "an append after compaction was lost");
    std::puts("manifest retention: compaction keeps the current version and the newest others");

    // A file holding only the versions compaction keeps is neither rewritten nor changed.
    const auto full = directory / "full.manifest";
    std::vector<Record> fullRecords;
    for (const auto version : {11u, 12u, 13u, 20u}) fullRecords.push_back(Encode(SamplePipeline(version, version)));
    WriteBytes(full, Framed(fullRecords));
    std::vector<std::byte> before;
    Require(ShaderRecompiler::ReadWholeFile(full, before), "cannot read the full manifest");
    std::error_code error;
    const auto written = std::filesystem::last_write_time(full, error);
    Require(!Compact(full, 20u, 3u), "a compaction that keeps every version reported a rewrite");
    std::vector<std::byte> after;
    Require(ShaderRecompiler::ReadWholeFile(full, after) && after == before && std::filesystem::last_write_time(full, error) == written, "a compaction that keeps every version rewrote the file");
    Require(Compact(full, 20u, 2u) && Read(full).pipelines.size() == 3u, "a compaction that drops the oldest version did not rewrite the file");
    std::puts("manifest retention: a file of only kept versions is not rewritten");
}

void Milestones(const std::filesystem::path& directory) {
    for (const std::uint64_t present : {1ull, 10ull, 100ull, 1000ull, 10000000000000000000ull}) Require(PresentMilestone(present), "present " + std::to_string(present) + " is not a milestone");
    for (const std::uint64_t present : {0ull, 2ull, 11ull, 99ull, 999ull, 1001ull, 18446744073709551615ull}) Require(!PresentMilestone(present), "present " + std::to_string(present) + " is a milestone");
    const MilestoneRecord milestone{0x5aba23b8bbfd1a7cull, 100u, 42u};
    const auto encoded = Encode(milestone);
    Require(encoded.kind == MilestoneKind && DecodeMilestone(encoded.payload) == std::optional<MilestoneRecord>(milestone), "a milestone record did not round trip");
    auto truncated = encoded.payload;
    truncated.pop_back();
    Require(!DecodeMilestone(truncated).has_value() && !DecodeMilestone(Encode(MilestoneRecord{1u, 15u, 3u}).payload).has_value(), "a truncated milestone record or one at another present decoded");
    const auto path = directory / "milestones.manifest";
    std::vector<Record> records{Encode(VersionRecord{41u, OriginRecorded, 0})};
    for (std::uint64_t sequence = 1u; sequence <= 6u; ++sequence) records.push_back(Encode(SamplePipeline(41u, sequence)));
    records.push_back(Encode(MilestoneRecord{41u, 1u, 2u}));
    records.push_back(Encode(MilestoneRecord{41u, 10u, 4u}));
    records.push_back(Encode(VersionRecord{42u, OriginRecorded, 0}));
    for (std::uint64_t sequence = 1u; sequence <= 3u; ++sequence) records.push_back(Encode(SamplePipeline(42u, sequence)));
    records.push_back(Encode(MilestoneRecord{42u, 1u, 1u}));
    records.push_back(Encode(MilestoneRecord{41u, 10u, 6u}));
    WriteBytes(path, Framed(records));
    const auto contents = Read(path);
    Require(contents.milestones.size() == 4u && contents.milestones.front() == MilestoneRecord{41u, 1u, 2u} && contents.pipelines.size() == 9u && contents.validBytes == contents.fileBytes, "the milestone records were not read beside the pipeline records");
    Require(contents.versionOrder == std::vector<std::uint64_t>{41u, 42u}, "a milestone record did not count as its version's newest record");
    const auto keptBy = [&](const PresentStop& stop) {
        std::vector<std::uint64_t> sequences;
        for (const auto& record : contents.pipelines) {
            if (stop.Keeps(record)) sequences.push_back(record.sequence);
        }
        return sequences;
    };
    const auto first = StopAtPresent(contents.milestones, 41u, 1u);
    Require(first.sourceVersion == 41u && first.present == 1u && first.sequence == std::optional<std::uint64_t>(2u) && keptBy(first) == std::vector<std::uint64_t>{1u, 2u}, "the stop at the first present did not keep the pipelines first used before it");
    const auto tenth = StopAtPresent(contents.milestones, 41u, 10u);
    Require(tenth.sequence == std::optional<std::uint64_t>(4u) && keptBy(tenth) == std::vector<std::uint64_t>{1u, 2u, 3u, 4u}, "the stop at present 10 did not take the version's first record of it, or kept another version's pipelines");
    const auto unreached = StopAtPresent(contents.milestones, 41u, 100u);
    Require(!unreached.sequence.has_value() && keptBy(unreached).size() == 6u, "a present the version never recorded did not keep all of its pipelines");
    const auto other = StopAtPresent(contents.milestones, 42u, 1u);
    Require(other.sequence == std::optional<std::uint64_t>(1u) && keptBy(other) == std::vector<std::uint64_t>{1u}, "the stop of another version used the first version's milestones");
    Require(Compact(path, 42u, 0u), "the milestone manifest could not be compacted");
    const auto compacted = Read(path);
    Require(compacted.milestones == std::vector<MilestoneRecord>{MilestoneRecord{42u, 1u, 1u}} && compacted.pipelines.size() == 3u, "compaction did not keep exactly the current version's milestones");
    Require(Append(path, std::vector<Record>{Encode(MilestoneRecord{42u, 10u, 3u})}) && Read(path).milestones.size() == 2u, "a milestone record appended after compaction was lost");
    std::puts("manifest milestones: presents at powers of ten round trip, and a stop keeps the pipelines a version first used before its first record of that present");
}

void WriterThread(const std::filesystem::path& directory) {
    const auto path = directory / "writer.manifest";
    {
        Writer writer(path);
        for (std::uint64_t seed = 0; seed < 16u; ++seed) writer.Enqueue([seed] { return std::optional<Record>(Encode(SamplePipeline(5u, seed))); });
        writer.Enqueue([] { return std::optional<Record>(); });
        writer.Flush();
        Require(writer.Written() == 16u && writer.Failures() == 0u, "the writer did not write its 16 records");
    }
    Require(Read(path).pipelines.size() == 16u, "the writer's records are not in the file");
    std::puts("manifest writer: queued records are written by its thread and flushed");
}

int RunSelf(const std::filesystem::path& self, const std::filesystem::path& file, const char* tag) {
#ifdef _WIN32
    return _wsystem((L"\"\"" + self.native() + L"\" --append \"" + file.native() + L"\" " + std::filesystem::path(tag).native() + L"\"").c_str());
#else
    return std::system(("\"" + self.string() + "\" --append \"" + file.string() + "\" " + tag).c_str());
#endif
}

int AppendMany(const std::filesystem::path& path, std::uint64_t version) {
    for (std::uint64_t seed = 0; seed < 200u; ++seed) {
        if (!Append(path, std::vector<Record>{Encode(SamplePipeline(version, seed))})) return 1;
    }
    return 0;
}

void TwoProcesses(const std::filesystem::path& self, const std::filesystem::path& directory) {
    const auto path = directory / "shared.manifest";
    int childStatus = -1;
    std::thread child([&] { childStatus = RunSelf(self, path, "31"); });
    const auto status = AppendMany(path, 30u);
    child.join();
    Require(status == 0 && childStatus == 0, "a writer process failed");
    const auto contents = Read(path);
    std::size_t first = 0;
    std::size_t second = 0;
    for (const auto& pipeline : contents.pipelines) (pipeline.sourceVersion == 30u ? first : second) += 1u;
    Require(first == 200u && second == 200u && contents.validBytes == contents.fileBytes, "two processes appending at once lost or tore records: " + std::to_string(first) + " and " + std::to_string(second));
    std::puts("manifest processes: two processes appending at once keep every record whole");
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--append") return AppendMany(ArgumentPath(argv, 2), std::strtoull(argv[3], nullptr, 10));
        const auto directory = std::filesystem::temp_directory_path() / ("aps5-prewarm-manifest-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(directory);
        struct Cleanup {
            std::filesystem::path directory;
            ~Cleanup() {
                std::error_code error;
                std::filesystem::remove_all(directory, error);
            }
        } cleanup{directory};
        RoundTrips();
        TornTailAndBadHash(directory);
        Retention(directory);
        Milestones(directory);
        WriterThread(directory);
        TwoProcesses(ArgumentPath(argv, 0), directory);
        std::puts("compute prewarm manifest tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
