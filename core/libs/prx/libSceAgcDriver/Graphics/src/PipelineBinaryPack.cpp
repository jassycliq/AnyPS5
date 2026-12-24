#include "prx/libSceAgcDriver/Graphics/include/PipelineBinaryPack.hpp"
#include "prx/libSceAgcDriver/Graphics/src/JournalFile.hpp"
#include "ShaderCacheDirectory.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <system_error>
#include <type_traits>

namespace AgcDriver::Graphics::PipelineBinaries {

namespace {

class Output {
public:
    explicit Output(std::vector<std::byte>& out) : out(out) {}

    template<typename TValue>
    void Raw(const TValue& value) requires std::is_trivially_copyable_v<TValue> {
        Bytes(std::as_bytes(std::span(&value, 1)));
    }

    void Bytes(std::span<const std::byte> bytes) {
        out.insert(out.end(), bytes.begin(), bytes.end());
    }

    void KeyOf(const Key& key) {
        Raw(key.size);
        Raw(key.bytes);
    }

private:
    std::vector<std::byte>& out;
};

class Input {
public:
    explicit Input(std::span<const std::byte> bytes) : bytes(bytes) {}

    [[nodiscard]] bool Done() const { return ok && position == bytes.size(); }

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

    [[nodiscard]] std::span<const std::byte> Take(std::uint64_t count) {
        if (!ok || count > bytes.size() - position) {
            ok = false;
            return {};
        }
        const auto taken = bytes.subspan(position, static_cast<std::size_t>(count));
        position += static_cast<std::size_t>(count);
        return taken;
    }

    [[nodiscard]] Key KeyOf() {
        Key key;
        key.size = Raw<std::uint32_t>();
        key.bytes = Raw<decltype(key.bytes)>();
        if (!key.Valid()) ok = false;
        return key;
    }

private:
    std::span<const std::byte> bytes;
    std::size_t position = 0;
    bool ok = true;
};

std::filesystem::path lockPathOf(const std::filesystem::path& path) {
    auto lock = path;
    lock += ".lock";
    return lock;
}

bool headerMatches(std::span<const std::byte> header) {
    if (header.size() < FileHeaderBytes) return false;
    std::uint32_t magic = 0;
    std::uint32_t format = 0;
    std::memcpy(&magic, header.data(), sizeof(magic));
    std::memcpy(&format, header.data() + sizeof(magic), sizeof(format));
    return magic == FileMagic && format == FileFormat;
}

bool writeAll(const std::filesystem::path& path, std::span<const std::byte> bytes, bool append) {
    std::ofstream file(path, append ? std::ios::binary | std::ios::app : std::ios::binary | std::ios::trunc);
    if (!file) return false;
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.flush();
    return !file.fail();
}

}

Key Key::Of(const VkPipelineBinaryKeyKHR& key) {
    Key result;
    result.size = std::min<std::uint32_t>(key.keySize, static_cast<std::uint32_t>(result.bytes.size()));
    std::copy_n(key.key, result.size, result.bytes.begin());
    return result;
}

VkPipelineBinaryKeyKHR Key::Vulkan() const {
    VkPipelineBinaryKeyKHR key{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    key.keySize = size;
    std::copy(bytes.begin(), bytes.end(), key.key);
    return key;
}

std::vector<std::byte> EncodePayload(const Record& record) {
    std::vector<std::byte> payload;
    Output output(payload);
    output.Raw(record.identity.low);
    output.Raw(record.identity.high);
    output.Raw(record.identity.variant);
    output.KeyOf(record.pipelineKey);
    output.KeyOf(record.globalKey);
    output.Raw(static_cast<std::uint32_t>(record.binaries.size()));
    for (const auto& binary : record.binaries) {
        output.KeyOf(binary.key);
        output.Raw(static_cast<std::uint64_t>(binary.data.size()));
        output.Bytes(binary.data);
    }
    return payload;
}

std::optional<Record> DecodePayload(std::span<const std::byte> payload, bool withData) {
    Input input(payload);
    Record record;
    record.identity.low = input.Raw<std::uint64_t>();
    record.identity.high = input.Raw<std::uint64_t>();
    record.identity.variant = input.Raw<std::uint64_t>();
    record.pipelineKey = input.KeyOf();
    record.globalKey = input.KeyOf();
    const auto count = input.Raw<std::uint32_t>();
    if (count == 0u || count > MaxBinaries) return std::nullopt;
    record.binaries.resize(count);
    for (auto& binary : record.binaries) {
        binary.key = input.KeyOf();
        const auto bytes = input.Raw<std::uint64_t>();
        if (bytes == 0u) return std::nullopt;
        const auto data = input.Take(bytes);
        if (withData) binary.data.assign(data.begin(), data.end());
    }
    if (!input.Done()) return std::nullopt;
    return record;
}

std::vector<std::byte> FrameRecord(const Record& record) {
    const auto payload = EncodePayload(record);
    const JournalRecordHeader header{PipelineKind, 0u, payload.size(), ShaderRecompiler::HashBytes(payload)};
    std::vector<std::byte> framed(sizeof(header));
    std::memcpy(framed.data(), &header, sizeof(header));
    framed.insert(framed.end(), payload.begin(), payload.end());
    framed.resize(static_cast<std::size_t>(PaddedJournalBytes(framed.size())));
    return framed;
}

std::vector<std::byte> NewFileHeader() {
    std::vector<std::byte> header(FileHeaderBytes, std::byte{0});
    std::memcpy(header.data(), &FileMagic, sizeof(FileMagic));
    std::memcpy(header.data() + sizeof(FileMagic), &FileFormat, sizeof(FileFormat));
    return header;
}

Pack::Pack(std::filesystem::path path, Key globalKey, std::uint64_t maxBytes) : path(std::move(path)), lockPath(lockPathOf(this->path)), globalKey(globalKey), maxBytes(maxBytes) {}

OpenSummary Pack::Open() {
    const auto started = std::chrono::steady_clock::now();
    std::lock_guard appendLock(appendMutex);
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    auto summary = openLocked(false);
    summary.locked = true;
    const auto size = fileSize();
    bool valid = false;
    std::uint64_t known = 0;
    {
        std::shared_lock lock(indexMutex);
        valid = headerValid;
        known = validBytes;
    }
    if (!size.has_value() || (valid ? *size != known : *size != 0u)) {
        const JournalFileLock fileLock(lockPath);
        if (!fileLock.Held()) {
            summary.locked = false;
        } else if (const auto current = fileSize(); !valid || !current.has_value() || *current < known) {
            summary = openLocked(true);
        } else {
            OpenSummary tail;
            scanLocked(known, *current, true, tail);
            summary.damaged += tail.damaged;
            summary.otherKeys += tail.otherKeys;
            summary.cutBytes += tail.cutBytes;
            summary.records = Records();
            summary.bytes = Bytes();
        }
    }
    summary.scanMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    return summary;
}

std::optional<std::uint64_t> Pack::fileSize() const {
    std::error_code error;
    const bool exists = std::filesystem::exists(path, error);
    if (error) return std::nullopt;
    if (!exists) return std::uint64_t{0};
    const auto size = std::filesystem::file_size(path, error);
    if (error) return std::nullopt;
    return size;
}

void Pack::catchUp() {
    const auto size = fileSize();
    bool valid = false;
    std::uint64_t known = 0;
    {
        std::shared_lock lock(indexMutex);
        valid = headerValid;
        known = validBytes;
    }
    if (!size.has_value()) return;
    if (!valid) {
        if (*size != 0u) static_cast<void>(openLocked(false));
        return;
    }
    if (*size <= known) return;
    OpenSummary ignored;
    scanLocked(known, *size, false, ignored);
}

bool Pack::refresh() {
    std::unique_lock appendLock(appendMutex, std::try_to_lock);
    if (!appendLock.owns_lock()) return false;
    const auto before = Bytes();
    catchUp();
    return Bytes() != before;
}

std::optional<Pack::Entry> Pack::lookup(const Identity& identity, const Key& pipelineKey) const {
    std::shared_lock lock(indexMutex);
    const auto found = index.find({identity, pipelineKey});
    if (found == index.end()) return std::nullopt;
    return found->second;
}

OpenSummary Pack::openLocked(bool exclusive) {
    OpenSummary summary;
    summary.locked = exclusive;
    {
        std::unique_lock lock(indexMutex);
        index.clear();
        validBytes = 0;
        headerValid = false;
    }
    std::error_code error;
    if (!std::filesystem::exists(path, error) || error) return summary;
    const auto size = std::filesystem::file_size(path, error);
    if (error || size == 0u) return summary;
    std::vector<std::byte> header(FileHeaderBytes);
    bool valid = false;
    if (size >= FileHeaderBytes) {
        std::ifstream file(path, std::ios::binary);
        valid = file && file.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size())) && headerMatches(header);
    }
    if (!valid) {
        if (!exclusive || !writeAll(path, NewFileHeader(), false)) return summary;
        summary.replaced = true;
        summary.cutBytes = size;
        std::unique_lock lock(indexMutex);
        headerValid = true;
        validBytes = FileHeaderBytes;
        summary.bytes = validBytes;
        return summary;
    }
    {
        std::unique_lock lock(indexMutex);
        headerValid = true;
        validBytes = FileHeaderBytes;
    }
    scanLocked(FileHeaderBytes, size, exclusive, summary);
    summary.records = Records();
    summary.bytes = Bytes();
    return summary;
}

void Pack::scanLocked(std::uint64_t from, std::uint64_t size, bool exclusive, OpenSummary& summary) {
    std::uint64_t cursor = from;
    std::uint64_t skipped = 0;
    std::vector<std::pair<IndexKey, Entry>> found;
    {
        std::ifstream file(path, std::ios::binary);
        if (file) file.seekg(static_cast<std::streamoff>(cursor));
        std::vector<std::byte> payload;
        while (file && cursor + sizeof(JournalRecordHeader) <= size) {
            JournalRecordHeader header;
            if (!file.read(reinterpret_cast<char*>(&header), sizeof(header))) break;
            const auto payloadOffset = cursor + sizeof(JournalRecordHeader);
            if (header.kind != PipelineKind || header.payloadBytes == 0u || header.payloadBytes > MaxRecordBytes || header.payloadBytes > size - payloadOffset) break;
            const auto end = PaddedJournalBytes(payloadOffset + header.payloadBytes);
            if (end > size) break;
            payload.resize(static_cast<std::size_t>(header.payloadBytes));
            if (!file.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()))) break;
            if (!file.seekg(static_cast<std::streamoff>(end))) break;
            const auto record = ShaderRecompiler::HashBytes(payload) == header.payloadHash ? DecodePayload(payload, false) : std::nullopt;
            if (!record.has_value()) {
                if (!exclusive) break;
                ++skipped;
                cursor = end;
                continue;
            }
            cursor = end;
            if (record->globalKey != globalKey) {
                ++summary.otherKeys;
                continue;
            }
            found.push_back({{record->identity, record->pipelineKey}, {payloadOffset, header.payloadBytes, header.payloadHash}});
        }
    }
    summary.damaged += skipped;
    damaged.fetch_add(skipped, std::memory_order_relaxed);
    if (cursor < size && exclusive) {
        std::error_code error;
        std::filesystem::resize_file(path, cursor, error);
        if (!error) summary.cutBytes += size - cursor;
    }
    std::unique_lock lock(indexMutex);
    for (const auto& [key, entry] : found) index.insert_or_assign(key, entry);
    validBytes = cursor;
}

std::optional<Record> Pack::Find(const Identity& identity, const Key& pipelineKey) {
    auto indexed = lookup(identity, pipelineKey);
    if (!indexed.has_value() && refresh()) indexed = lookup(identity, pipelineKey);
    if (!indexed.has_value()) return std::nullopt;
    const auto entry = *indexed;
    std::vector<std::byte> payload(static_cast<std::size_t>(entry.payloadBytes));
    bool read = false;
    {
        std::ifstream file(path, std::ios::binary);
        read = file && file.seekg(static_cast<std::streamoff>(entry.offset)) && file.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    std::optional<Record> record;
    if (read && ShaderRecompiler::HashBytes(payload) == entry.payloadHash) record = DecodePayload(payload, true);
    if (record.has_value() && record->identity == identity && record->pipelineKey == pipelineKey && record->globalKey == globalKey) return record;
    damaged.fetch_add(1, std::memory_order_relaxed);
    std::unique_lock lock(indexMutex);
    const auto found = index.find({identity, pipelineKey});
    if (found != index.end() && found->second.offset == entry.offset) index.erase(found);
    return std::nullopt;
}

bool Pack::Holds(const Identity& identity) const {
    std::shared_lock lock(indexMutex);
    const auto found = index.lower_bound({identity, Key{}});
    return found != index.end() && found->first.first == identity;
}

void Pack::Forget(const Identity& identity, const Key& pipelineKey) {
    std::unique_lock lock(indexMutex);
    index.erase({identity, pipelineKey});
}

AppendOutcome Pack::Append(const Record& record, bool replace, std::uint64_t* writtenBytes) {
    if (record.globalKey != globalKey || !record.pipelineKey.Valid() || record.binaries.empty() || record.binaries.size() > MaxBinaries) return AppendOutcome::Failed;
    const auto framed = FrameRecord(record);
    JournalRecordHeader header;
    std::memcpy(&header, framed.data(), sizeof(header));
    if (header.payloadBytes > MaxRecordBytes) return AppendOutcome::Failed;
    std::lock_guard appendLock(appendMutex);
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    catchUp();
    const JournalFileLock fileLock(lockPath);
    if (!fileLock.Held()) return AppendOutcome::Failed;
    error.clear();
    const bool exists = std::filesystem::exists(path, error);
    if (error) return AppendOutcome::Failed;
    const auto size = exists ? std::filesystem::file_size(path, error) : 0u;
    if (error) return AppendOutcome::Failed;
    bool known = false;
    std::uint64_t valid = 0;
    {
        std::shared_lock lock(indexMutex);
        known = headerValid;
        valid = validBytes;
    }
    OpenSummary ignored;
    if (!known || size < valid) static_cast<void>(openLocked(true));
    else if (size > valid) scanLocked(valid, size, true, ignored);
    const bool present = std::filesystem::exists(path, error);
    const auto current = !error && present ? std::filesystem::file_size(path, error) : 0u;
    if (error) return AppendOutcome::Failed;
    bool fresh = false;
    std::uint64_t start = 0;
    {
        std::shared_lock lock(indexMutex);
        if (!replace && index.contains({record.identity, record.pipelineKey})) return AppendOutcome::Present;
        fresh = !headerValid;
        if (!fresh && current != validBytes) return AppendOutcome::Failed;
        start = fresh ? FileHeaderBytes : validBytes;
    }
    if (start + framed.size() > maxBytes) {
        full.store(true, std::memory_order_relaxed);
        return AppendOutcome::Full;
    }
    bool written = false;
    if (fresh) {
        auto bytes = NewFileHeader();
        bytes.insert(bytes.end(), framed.begin(), framed.end());
        written = writeAll(path, bytes, false);
    } else {
        written = writeAll(path, framed, true);
    }
    if (!written) {
        std::filesystem::resize_file(path, fresh ? 0u : start, error);
        return AppendOutcome::Failed;
    }
    {
        std::unique_lock lock(indexMutex);
        headerValid = true;
        validBytes = start + framed.size();
        index.insert_or_assign({record.identity, record.pipelineKey}, Entry{start + sizeof(JournalRecordHeader), header.payloadBytes, header.payloadHash});
    }
    if (writtenBytes != nullptr) *writtenBytes = framed.size() + (fresh ? FileHeaderBytes : 0u);
    return AppendOutcome::Written;
}

std::uint64_t Pack::Records() const {
    std::shared_lock lock(indexMutex);
    return index.size();
}

std::uint64_t Pack::Bytes() const {
    std::shared_lock lock(indexMutex);
    return validBytes;
}

std::uint64_t Pack::Damaged() const {
    return damaged.load(std::memory_order_relaxed);
}

bool Pack::Full() const {
    return full.load(std::memory_order_relaxed) || maxBytes <= std::max<std::uint64_t>(Bytes(), FileHeaderBytes);
}

}
