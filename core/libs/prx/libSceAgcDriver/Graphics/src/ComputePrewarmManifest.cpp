#include "prx/libSceAgcDriver/Graphics/include/ComputePrewarmManifest.hpp"
#include "prx/libSceAgcDriver/Graphics/src/JournalFile.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <optional>
#include <span>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <zstd.h>

namespace AgcDriver::Graphics::PrewarmManifest {

namespace {

constexpr std::uint64_t MaxPayloadBytes = std::uint64_t{1} << 30u;
constexpr std::uint64_t MaxListItems = std::uint64_t{1} << 24u;

class Writer8 {
public:
    explicit Writer8(std::vector<std::byte>& out) : out(out) {}

    template<typename TValue>
    void Raw(const TValue& value) requires std::is_trivially_copyable_v<TValue> {
        const auto offset = out.size();
        out.resize(offset + sizeof(value));
        std::memcpy(out.data() + offset, &value, sizeof(value));
    }

    void U32(std::uint32_t value) { Raw(value); }
    void U64(std::uint64_t value) { Raw(value); }

    void Key(const ProgramKey& key) {
        U64(key.codeHash);
        U64(key.interfaceHash);
        U32(key.codeWords);
        U32(key.stage);
    }

private:
    std::vector<std::byte>& out;
};

class Reader8 {
public:
    explicit Reader8(std::span<const std::byte> bytes) : bytes(bytes) {}

    [[nodiscard]] bool Ok() const { return ok; }
    [[nodiscard]] bool Done() const { return ok && position == bytes.size(); }
    [[nodiscard]] std::span<const std::byte> Rest() const { return ok ? bytes.subspan(position) : std::span<const std::byte>{}; }

    template<typename TValue>
    [[nodiscard]] TValue Raw() requires std::is_trivially_copyable_v<TValue> {
        TValue value{};
        if (!ok || bytes.size() - position < sizeof(value)) {
            ok = false;
            return value;
        }
        std::memcpy(&value, bytes.data() + position, sizeof(value));
        position += sizeof(value);
        return value;
    }

    [[nodiscard]] std::uint32_t U32() { return Raw<std::uint32_t>(); }
    [[nodiscard]] std::uint64_t U64() { return Raw<std::uint64_t>(); }

    [[nodiscard]] std::size_t Count(std::size_t itemBytes) {
        const auto count = U64();
        if (!ok || count > MaxListItems || count > (bytes.size() - position) / itemBytes) {
            ok = false;
            return 0;
        }
        return static_cast<std::size_t>(count);
    }

    [[nodiscard]] ProgramKey Key() {
        ProgramKey key;
        key.codeHash = U64();
        key.interfaceHash = U64();
        key.codeWords = U32();
        key.stage = U32();
        return key;
    }

private:
    std::span<const std::byte> bytes;
    std::size_t position = 0;
    bool ok = true;
};

std::uint64_t mix(std::uint64_t hash, std::uint64_t value) {
    hash = (hash ^ value) * 0x9e3779b97f4a7c15ull;
    return hash ^ (hash >> 29u);
}

std::uint64_t configured(const char* name, std::uint64_t fallback) {
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') return fallback;
    char* end = nullptr;
    errno = 0;
    const auto value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || std::strchr(text, '-') != nullptr || errno == ERANGE) throw std::runtime_error(std::string("AGC prewarm manifest: ") + name + " must be a whole number");
    return value;
}

std::filesystem::path lockPath(const std::filesystem::path& path) {
    auto lock = path;
    lock += ".lock";
    return lock;
}

bool writeAll(const std::filesystem::path& path, std::span<const std::byte> bytes, bool append) {
    std::ofstream file(path, append ? std::ios::binary | std::ios::app : std::ios::binary | std::ios::trunc);
    if (!file) return false;
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.flush();
    return !file.fail();
}

void appendFramed(std::vector<std::byte>& out, const Record& record) {
    const JournalRecordHeader header{record.kind, 0u, record.payload.size(), ShaderRecompiler::HashBytes(record.payload)};
    const auto offset = out.size();
    out.resize(offset + sizeof(header));
    std::memcpy(out.data() + offset, &header, sizeof(header));
    out.insert(out.end(), record.payload.begin(), record.payload.end());
    out.resize(static_cast<std::size_t>(PaddedJournalBytes(out.size())));
}

bool headerValid(std::span<const std::byte> file) {
    if (file.size() < FileHeaderBytes) return false;
    std::uint32_t magic = 0;
    std::uint32_t format = 0;
    std::memcpy(&magic, file.data(), sizeof(magic));
    std::memcpy(&format, file.data() + 4, sizeof(format));
    return magic == FileMagic && format == FileFormat;
}

struct FileState {
    bool known = false;
    std::uint64_t validBytes = 0;
    // The source versions the file held when this process last read or compacted it, newest first.
    std::optional<std::vector<std::uint64_t>> versionOrder;
};

// Whether keeping the current version and the newest `keepVersions` others would drop a version.
bool dropsVersions(std::span<const std::uint64_t> versionOrder, std::uint64_t currentVersion, std::uint32_t keepVersions) {
    return static_cast<std::uint64_t>(std::ranges::count_if(versionOrder, [&](std::uint64_t version) { return version != currentVersion; })) > keepVersions;
}

std::mutex& fileStatesMutex() {
    static auto* mutex = new std::mutex;
    return *mutex;
}

std::map<std::filesystem::path, FileState>& fileStates() {
    static auto* states = new std::map<std::filesystem::path, FileState>;
    return *states;
}

bool appendLocked(const std::filesystem::path& path, std::span<const std::byte> batch) {
    std::error_code error;
    const auto exists = std::filesystem::exists(path, error);
    if (error) return false;
    std::uint64_t valid = 0;
    {
        std::lock_guard lock(fileStatesMutex());
        const auto& state = fileStates()[path];
        if (state.known) valid = state.validBytes;
    }
    bool fresh = !exists;
    if (!fresh) {
        const auto size = std::filesystem::file_size(path, error);
        if (error) return false;
        if (valid == 0 || size < valid) {
            std::vector<std::byte> header;
            if (size < FileHeaderBytes) fresh = true;
            else {
                std::ifstream input(path, std::ios::binary);
                header.resize(FileHeaderBytes);
                if (!input.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()))) return false;
                fresh = !headerValid(header);
                valid = FileHeaderBytes;
            }
        }
        if (!fresh && size > valid) {
            const auto tail = ValidJournalTail(path, valid, size, MilestoneKind);
            if (tail < size) {
                std::filesystem::resize_file(path, tail, error);
                if (error) return false;
            }
            valid = tail;
        }
    }
    if (fresh) {
        auto bytes = NewFileHeader();
        bytes.insert(bytes.end(), batch.begin(), batch.end());
        if (!writeAll(path, bytes, false)) return false;
        valid = bytes.size();
    } else {
        if (!writeAll(path, batch, true)) return false;
        valid += batch.size();
    }
    std::lock_guard lock(fileStatesMutex());
    auto& state = fileStates()[path];
    state.known = true;
    state.validBytes = valid;
    if (fresh) state.versionOrder.reset();
    return true;
}

}

std::uint64_t ProgramKeyHash(const ProgramKey& key) {
    std::uint64_t hash = 0x70726f6772616d00ull;
    for (const auto value : {key.codeHash, key.interfaceHash, static_cast<std::uint64_t>(key.codeWords), static_cast<std::uint64_t>(key.stage)}) hash = mix(hash, value);
    return hash;
}

std::uint64_t SpecializationHash(std::span<const std::uint32_t> classes, std::span<const ShaderRecompiler::PipelineSpecializationConstant> constants) {
    std::uint64_t hash = mix(0x7370656369616c00ull, classes.size());
    for (const auto value : classes) hash = mix(hash, value);
    hash = mix(hash, constants.size());
    for (const auto& constant : constants) hash = mix(hash, (static_cast<std::uint64_t>(constant.id) << 32u) | constant.value);
    return hash;
}

std::uint64_t PipelineRecordHash(const PipelineRecord& record) {
    auto hash = mix(ProgramKeyHash(record.key), record.sourceVersion);
    hash = mix(hash, SpecializationHash(record.classes, record.constants));
    hash = mix(hash, record.bindings.size());
    for (const auto& binding : record.bindings) {
        hash = mix(hash, (static_cast<std::uint64_t>(binding.descriptorSet) << 32u) | binding.binding);
        hash = mix(hash, (static_cast<std::uint64_t>(binding.kind) << 40u) | (static_cast<std::uint64_t>(binding.role) << 32u) | binding.count);
    }
    hash = mix(hash, record.pushBytes);
    hash = mix(hash, record.constantLayout);
    return mix(hash, (record.flags & PipelineSpecialized) != 0u ? 1u : 0u);
}

Record Encode(const VersionRecord& record) {
    Record encoded{VersionKind, {}};
    Writer8 writer(encoded.payload);
    writer.U64(record.sourceVersion);
    writer.U32(record.origin);
    writer.U32(0u);
    writer.Raw(record.folderLastUsed);
    return encoded;
}

Record Encode(const ProgramRecord& record) {
    Record encoded{ProgramKind, {}};
    Writer8 writer(encoded.payload);
    writer.U64(record.sourceVersion);
    writer.Key(record.key);
    writer.U32(record.waveSize);
    writer.U32(record.flags);
    writer.U64(record.request.size());
    if (!record.request.empty()) {
        const auto offset = encoded.payload.size();
        encoded.payload.resize(offset + ZSTD_compressBound(record.request.size()));
        const auto compressed = ZSTD_compress(encoded.payload.data() + offset, encoded.payload.size() - offset, record.request.data(), record.request.size(), 3);
        if (ZSTD_isError(compressed)) throw std::runtime_error("AGC prewarm manifest: cannot compress a program's request");
        encoded.payload.resize(offset + compressed);
    }
    return encoded;
}

Record Encode(const PipelineRecord& record) {
    Record encoded{PipelineKind, {}};
    Writer8 writer(encoded.payload);
    writer.U64(record.sourceVersion);
    writer.Key(record.key);
    writer.U64(record.sequence);
    writer.U64(record.spirvWords);
    writer.U64(record.identity.low);
    writer.U64(record.identity.high);
    writer.U32(record.pushBytes);
    writer.U32(record.hostSubgroupSize);
    writer.U32(record.flags);
    writer.U32(record.scratchPoolSlotDwords);
    writer.U32(record.workgroupMemoryDwords);
    writer.U32(record.constantLayout);
    writer.U64(record.classes.size());
    for (const auto value : record.classes) writer.U32(value);
    writer.U64(record.constants.size());
    for (const auto& constant : record.constants) {
        writer.U32(constant.id);
        writer.U32(constant.value);
    }
    writer.U64(record.bindings.size());
    for (const auto& binding : record.bindings) {
        writer.U32(binding.descriptorSet);
        writer.U32(binding.binding);
        writer.U32(static_cast<std::uint32_t>(binding.kind));
        writer.U32(static_cast<std::uint32_t>(binding.role));
        writer.U32(binding.count);
    }
    return encoded;
}

Record Encode(const MilestoneRecord& record) {
    Record encoded{MilestoneKind, {}};
    Writer8 writer(encoded.payload);
    writer.U64(record.sourceVersion);
    writer.U64(record.present);
    writer.U64(record.sequence);
    return encoded;
}

std::optional<VersionRecord> DecodeVersion(std::span<const std::byte> payload) {
    Reader8 reader(payload);
    VersionRecord record;
    record.sourceVersion = reader.U64();
    record.origin = reader.U32();
    static_cast<void>(reader.U32());
    record.folderLastUsed = reader.Raw<std::int64_t>();
    if (!reader.Done() || record.origin > OriginImported) return std::nullopt;
    return record;
}

std::optional<ProgramRecord> DecodeProgram(std::span<const std::byte> payload, bool withRequest) {
    Reader8 reader(payload);
    ProgramRecord record;
    record.sourceVersion = reader.U64();
    record.key = reader.Key();
    record.waveSize = reader.U32();
    record.flags = reader.U32();
    const auto requestBytes = reader.U64();
    if (!reader.Ok() || requestBytes > MaxPayloadBytes) return std::nullopt;
    const auto frame = reader.Rest();
    if (requestBytes == 0u) {
        if (!frame.empty()) return std::nullopt;
        return record;
    }
    if (ZSTD_getFrameContentSize(frame.data(), frame.size()) != requestBytes) return std::nullopt;
    if (!withRequest) return record;
    record.request.resize(static_cast<std::size_t>(requestBytes));
    const auto expanded = ZSTD_decompress(record.request.data(), record.request.size(), frame.data(), frame.size());
    if (ZSTD_isError(expanded) || expanded != requestBytes) return std::nullopt;
    return record;
}

std::optional<PipelineRecord> DecodePipeline(std::span<const std::byte> payload) {
    Reader8 reader(payload);
    PipelineRecord record;
    record.sourceVersion = reader.U64();
    record.key = reader.Key();
    record.sequence = reader.U64();
    record.spirvWords = reader.U64();
    record.identity.low = reader.U64();
    record.identity.high = reader.U64();
    record.pushBytes = reader.U32();
    record.hostSubgroupSize = reader.U32();
    record.flags = reader.U32();
    record.scratchPoolSlotDwords = reader.U32();
    record.workgroupMemoryDwords = reader.U32();
    record.constantLayout = reader.U32();
    record.classes.resize(reader.Count(sizeof(std::uint32_t)));
    for (auto& value : record.classes) value = reader.U32();
    record.constants.resize(reader.Count(2u * sizeof(std::uint32_t)));
    for (auto& constant : record.constants) {
        constant.id = reader.U32();
        constant.value = reader.U32();
    }
    record.bindings.resize(reader.Count(5u * sizeof(std::uint32_t)));
    for (auto& binding : record.bindings) {
        binding.descriptorSet = reader.U32();
        binding.binding = reader.U32();
        binding.kind = static_cast<ShaderRecompiler::DescriptorKind>(reader.U32());
        binding.role = static_cast<ShaderRecompiler::DescriptorRole>(reader.U32());
        binding.count = reader.U32();
    }
    if (!reader.Done()) return std::nullopt;
    return record;
}

std::optional<MilestoneRecord> DecodeMilestone(std::span<const std::byte> payload) {
    Reader8 reader(payload);
    MilestoneRecord record;
    record.sourceVersion = reader.U64();
    record.present = reader.U64();
    record.sequence = reader.U64();
    if (!reader.Done() || !PresentMilestone(record.present)) return std::nullopt;
    return record;
}

bool PresentMilestone(std::uint64_t present) {
    for (std::uint64_t milestone = 1u;; milestone *= 10u) {
        if (milestone == present) return true;
        if (milestone > present / 10u) return false;
    }
}

PresentStop StopAtPresent(std::span<const MilestoneRecord> milestones, std::uint64_t sourceVersion, std::uint64_t present) {
    PresentStop stop{sourceVersion, present, std::nullopt};
    const auto first = std::ranges::find_if(milestones, [&](const MilestoneRecord& record) { return record.sourceVersion == sourceVersion && record.present == present; });
    if (first != milestones.end()) stop.sequence = first->sequence;
    return stop;
}

bool PresentStop::Keeps(const PipelineRecord& record) const {
    return record.sourceVersion == sourceVersion && (!sequence.has_value() || record.sequence <= *sequence);
}

std::vector<std::byte> NewFileHeader() {
    std::vector<std::byte> header(FileHeaderBytes, std::byte{0});
    std::memcpy(header.data(), &FileMagic, sizeof(FileMagic));
    std::memcpy(header.data() + 4, &FileFormat, sizeof(FileFormat));
    return header;
}

Contents Parse(std::span<const std::byte> file, bool withRequests) {
    Contents contents;
    contents.fileBytes = file.size();
    if (!headerValid(file)) return contents;
    contents.headerValid = true;
    std::uint64_t cursor = FileHeaderBytes;
    contents.validBytes = cursor;
    std::map<std::uint64_t, std::size_t> lastPosition;
    std::size_t position = 0;
    while (cursor + sizeof(JournalRecordHeader) <= file.size()) {
        JournalRecordHeader header;
        std::memcpy(&header, file.data() + cursor, sizeof(header));
        const auto payloadOffset = cursor + sizeof(JournalRecordHeader);
        if (header.kind == 0u || header.kind > MilestoneKind || header.payloadBytes > file.size() - payloadOffset) break;
        const auto end = PaddedJournalBytes(payloadOffset + header.payloadBytes);
        if (end > file.size()) break;
        const auto payload = file.subspan(static_cast<std::size_t>(payloadOffset), static_cast<std::size_t>(header.payloadBytes));
        if (ShaderRecompiler::HashBytes(payload) != header.payloadHash) break;
        std::uint64_t version = 0;
        if (header.kind == VersionKind) {
            auto record = DecodeVersion(payload);
            if (!record) break;
            version = record->sourceVersion;
            contents.versions.push_back(*record);
        } else if (header.kind == ProgramKind) {
            auto record = DecodeProgram(payload, withRequests);
            if (!record) break;
            version = record->sourceVersion;
            contents.programs.push_back(std::move(*record));
        } else if (header.kind == PipelineKind) {
            auto record = DecodePipeline(payload);
            if (!record) break;
            version = record->sourceVersion;
            contents.pipelines.push_back(std::move(*record));
        } else {
            auto record = DecodeMilestone(payload);
            if (!record) break;
            version = record->sourceVersion;
            contents.milestones.push_back(*record);
        }
        lastPosition[version] = position++;
        cursor = end;
        contents.validBytes = end;
    }
    std::vector<std::pair<std::size_t, std::uint64_t>> order;
    for (const auto& [version, last] : lastPosition) order.emplace_back(last, version);
    std::ranges::sort(order, std::greater<>{});
    for (const auto& [last, version] : order) contents.versionOrder.push_back(version);
    return contents;
}

std::filesystem::path DefaultPath() {
    const auto directory = ShaderRecompiler::ShaderCacheDirectory();
    if (directory.empty()) return {};
#ifdef _WIN32
    std::error_code error;
    const auto native = ShaderRecompiler::NativeCachePath_nid_no_patch(directory, error);
    if (error) return {};
    return native / "compute-prewarm.manifest";
#else
    return directory / "compute-prewarm.manifest";
#endif
}

bool Enabled() {
    const char* off = std::getenv("APS5_NO_PREWARM_MANIFEST");
    return (off == nullptr || *off == '\0' || std::strcmp(off, "0") == 0) && !DefaultPath().empty();
}

std::uint64_t MaxBytes() {
    return std::min<std::uint64_t>(configured("APS5_PREWARM_MANIFEST_MAX_MIB", 256u), std::uint64_t{1} << 30u) << 20u;
}

std::uint32_t KeptVersions() {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(configured("APS5_PREWARM_VERSIONS", 3u), 64u));
}

Contents Read(const std::filesystem::path& path, bool withRequests) {
    std::vector<std::byte> bytes;
    const JournalFileLock lock(lockPath(path));
    std::error_code error;
    if (!std::filesystem::exists(path, error)) return {};
    if (!ShaderRecompiler::ReadWholeFile(path, bytes)) return {};
    auto contents = Parse(bytes, withRequests);
    if (contents.headerValid) {
        std::lock_guard stateLock(fileStatesMutex());
        fileStates()[path] = {true, contents.validBytes, contents.versionOrder};
    }
    return contents;
}

bool Append(const std::filesystem::path& path, std::span<const Record> records) {
    if (records.empty()) return true;
    std::vector<std::byte> batch;
    for (const auto& record : records) appendFramed(batch, record);
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    const JournalFileLock lock(lockPath(path));
    if (!lock.Held()) return false;
    return appendLocked(path, batch);
}

bool Compact(const std::filesystem::path& path, std::uint64_t currentVersion, std::uint32_t keepVersions) {
    const JournalFileLock lock(lockPath(path));
    if (!lock.Held()) return false;
    std::vector<std::byte> bytes;
    if (!ShaderRecompiler::ReadWholeFile(path, bytes)) return false;
    const auto contents = Parse(bytes, false);
    if (!contents.headerValid) return false;
    if (!dropsVersions(contents.versionOrder, currentVersion, keepVersions)) {
        // Nothing would be dropped: rewriting the file would only cost a write of all of it.
        std::lock_guard stateLock(fileStatesMutex());
        fileStates()[path] = {true, contents.validBytes, contents.versionOrder};
        return false;
    }
    std::set<std::uint64_t> kept{currentVersion};
    std::uint32_t others = 0;
    for (const auto version : contents.versionOrder) {
        if (version == currentVersion) continue;
        if (others == keepVersions) break;
        kept.insert(version);
        ++others;
    }
    std::vector<std::byte> out = NewFileHeader();
    std::uint64_t cursor = FileHeaderBytes;
    while (cursor + sizeof(JournalRecordHeader) <= contents.validBytes) {
        JournalRecordHeader header;
        std::memcpy(&header, bytes.data() + cursor, sizeof(header));
        const auto end = PaddedJournalBytes(cursor + sizeof(JournalRecordHeader) + header.payloadBytes);
        std::uint64_t version = 0;
        std::memcpy(&version, bytes.data() + cursor + sizeof(JournalRecordHeader), sizeof(version));
        if (kept.contains(version)) out.insert(out.end(), bytes.begin() + static_cast<std::ptrdiff_t>(cursor), bytes.begin() + static_cast<std::ptrdiff_t>(end));
        cursor = end;
    }
    auto temporary = path;
    temporary += ".compact";
    if (!writeAll(temporary, out, false) || !ReplaceJournalFile(temporary, path)) {
        std::error_code error;
        std::filesystem::remove(temporary, error);
        return false;
    }
    std::vector<std::uint64_t> keptOrder;
    for (const auto version : contents.versionOrder) {
        if (kept.contains(version)) keptOrder.push_back(version);
    }
    std::lock_guard stateLock(fileStatesMutex());
    fileStates()[path] = {true, out.size(), std::move(keptOrder)};
    return true;
}

std::optional<RekeyCounts> Rekey(const std::filesystem::path& path, const std::map<ProgramKey, ProgramKey>& keys) {
    RekeyCounts counts;
    if (keys.empty()) return counts;
    const JournalFileLock lock(lockPath(path));
    if (!lock.Held()) return std::nullopt;
    std::vector<std::byte> bytes;
    if (!ShaderRecompiler::ReadWholeFile(path, bytes)) return std::nullopt;
    const auto contents = Parse(bytes, false);
    if (!contents.headerValid) return std::nullopt;
    std::vector<std::byte> out = NewFileHeader();
    std::uint64_t cursor = FileHeaderBytes;
    while (cursor + sizeof(JournalRecordHeader) <= contents.validBytes) {
        JournalRecordHeader header;
        std::memcpy(&header, bytes.data() + cursor, sizeof(header));
        const auto payloadOffset = cursor + sizeof(JournalRecordHeader);
        const auto end = PaddedJournalBytes(payloadOffset + header.payloadBytes);
        const std::span<const std::byte> payload(bytes.data() + payloadOffset, static_cast<std::size_t>(header.payloadBytes));
        std::optional<Record> rewritten;
        if (header.kind == ProgramKind) {
            if (auto record = DecodeProgram(payload, true); record.has_value() && keys.contains(record->key)) {
                record->key = keys.at(record->key);
                rewritten = Encode(*record);
                ++counts.programs;
            }
        } else if (header.kind == PipelineKind) {
            if (auto record = DecodePipeline(payload); record.has_value() && keys.contains(record->key)) {
                record->key = keys.at(record->key);
                rewritten = Encode(*record);
                ++counts.pipelines;
            }
        }
        if (rewritten.has_value()) appendFramed(out, *rewritten);
        else out.insert(out.end(), bytes.begin() + static_cast<std::ptrdiff_t>(cursor), bytes.begin() + static_cast<std::ptrdiff_t>(end));
        cursor = end;
    }
    if (counts.programs + counts.pipelines == 0u) return counts;
    auto temporary = path;
    temporary += ".rekey";
    if (!writeAll(temporary, out, false) || !ReplaceJournalFile(temporary, path)) {
        std::error_code error;
        std::filesystem::remove(temporary, error);
        return std::nullopt;
    }
    std::lock_guard stateLock(fileStatesMutex());
    fileStates()[path] = {true, out.size(), contents.versionOrder};
    return counts;
}

struct Writer::State {
    std::filesystem::path path;
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable idle;
    std::deque<std::function<std::optional<Record>()>> queue;
    bool writing = false;
    bool stopping = false;
    std::atomic<std::uint64_t> written{0};
    std::atomic<std::uint64_t> failures{0};
    std::uint64_t compactedAt = 0;
    std::thread thread;

    void Run() {
        for (;;) {
            std::vector<std::function<std::optional<Record>()>> builds;
            {
                std::unique_lock lock(mutex);
                wake.wait(lock, [&] { return stopping || !queue.empty(); });
                if (queue.empty()) return;
                while (!queue.empty()) {
                    builds.push_back(std::move(queue.front()));
                    queue.pop_front();
                }
                writing = true;
            }
            std::vector<Record> records;
            for (auto& build : builds) {
                try {
                    if (auto record = build()) records.push_back(std::move(*record));
                } catch (const std::exception& error) {
                    if (failures.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[prewarm] a manifest record could not be made: %s\n", error.what());
                }
            }
            try {
                if (!records.empty()) {
                    std::error_code error;
                    const auto size = std::filesystem::exists(path, error) ? std::filesystem::file_size(path, error) : 0u;
                    std::uint64_t batch = 0;
                    for (const auto& record : records) batch += PaddedJournalBytes(sizeof(JournalRecordHeader) + record.payload.size());
                    const auto maximum = MaxBytes();
                    if (!error && size + batch > maximum && size >= compactedAt + maximum / 4u) {
                        const auto current = ShaderRecompiler::ShaderDiskCache::SourceVersion();
                        std::optional<std::vector<std::uint64_t>> known;
                        {
                            std::lock_guard stateLock(fileStatesMutex());
                            if (const auto found = fileStates().find(path); found != fileStates().end()) known = found->second.versionOrder;
                        }
                        // The versions this process already read from the file tell whether a
                        // compaction would drop one; without them, Compact reads the file once.
                        if (!known.has_value() || dropsVersions(*known, current, KeptVersions())) static_cast<void>(Compact(path, current, KeptVersions()));
                        compactedAt = std::filesystem::exists(path, error) ? std::filesystem::file_size(path, error) : 0u;
                        if (error || compactedAt == 0u) compactedAt = size;
                    }
                    if (Append(path, records)) written.fetch_add(records.size(), std::memory_order_relaxed);
                    else if (failures.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[prewarm] cannot write %s\n", path.string().c_str());
                }
            } catch (const std::exception& error) {
                if (failures.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[prewarm] cannot write %s: %s\n", path.string().c_str(), error.what());
            }
            {
                std::lock_guard lock(mutex);
                writing = false;
                if (queue.empty()) idle.notify_all();
            }
        }
    }
};

Writer::Writer(std::filesystem::path path) : state(std::make_shared<State>()) {
    state->path = std::move(path);
    state->thread = Libc::StartHostThread([state = state] { state->Run(); });
}

Writer::~Writer() {
    {
        std::lock_guard lock(state->mutex);
        state->stopping = true;
    }
    state->wake.notify_all();
    if (state->thread.joinable()) state->thread.join();
}

void Writer::Enqueue(std::function<std::optional<Record>()> build) {
    {
        std::lock_guard lock(state->mutex);
        state->queue.push_back(std::move(build));
    }
    state->wake.notify_one();
}

void Writer::Flush() {
    std::unique_lock lock(state->mutex);
    state->idle.wait(lock, [&] { return state->queue.empty() && !state->writing; });
}

std::uint64_t Writer::Written() const {
    return state->written.load(std::memory_order_relaxed);
}

std::uint64_t Writer::Failures() const {
    return state->failures.load(std::memory_order_relaxed);
}

}
