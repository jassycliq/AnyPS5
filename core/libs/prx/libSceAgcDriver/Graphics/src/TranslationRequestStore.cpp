#include "prx/libSceAgcDriver/Graphics/include/TranslationRequestStore.hpp"
#include "CacheKey.hpp"
#include "prx/libSceAgcDriver/Graphics/src/JournalFile.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include "zstd.h"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace AgcDriver::Graphics::TranslationStore {

namespace {

constexpr std::uint64_t FileMagic = 0x5251545335535041ull;
constexpr std::uint32_t LastKnownKind = static_cast<std::uint32_t>(Kind::FolderImported);
constexpr std::uint8_t ZstdCompression = 1u;

struct FileHeader {
    std::uint64_t magic;
    std::uint32_t format;
    std::uint32_t reserved;
    std::array<std::uint64_t, 2> spare;
};
static_assert(sizeof(FileHeader) == 32 && std::is_trivially_copyable_v<FileHeader>);

class Writer {
public:
    explicit Writer(std::vector<std::byte>& out) : out(out) {}

    template<typename TValue>
    void Value(TValue value) requires (std::is_arithmetic_v<TValue> || std::is_enum_v<TValue>) {
        if constexpr (std::is_same_v<TValue, bool>) {
            Raw(static_cast<std::uint8_t>(value ? 1u : 0u));
        } else if constexpr (std::is_enum_v<TValue>) {
            Raw(static_cast<std::underlying_type_t<TValue>>(value));
        } else {
            Raw(value);
        }
    }

    void Bytes(std::span<const std::byte> bytes) {
        Value<std::uint64_t>(bytes.size());
        out.insert(out.end(), bytes.begin(), bytes.end());
    }

    void Text(std::string_view text) { Bytes(std::as_bytes(std::span(text.data(), text.size()))); }

    template<typename TValue>
    void Values(std::span<const TValue> values) {
        Value<std::uint64_t>(values.size());
        for (const auto value : values) Value(value);
    }

private:
    template<typename TValue>
    void Raw(TValue value) {
        const auto offset = out.size();
        out.resize(offset + sizeof(value));
        std::memcpy(out.data() + offset, &value, sizeof(value));
    }

    std::vector<std::byte>& out;
};

class Reader {
public:
    explicit Reader(std::span<const std::byte> bytes) : bytes(bytes) {}

    template<typename TValue>
    TValue Value() requires (std::is_arithmetic_v<TValue> || std::is_enum_v<TValue>) {
        if constexpr (std::is_same_v<TValue, bool>) {
            const auto value = Raw<std::uint8_t>();
            if (value > 1u) ok = false;
            return value == 1u;
        } else if constexpr (std::is_enum_v<TValue>) {
            return static_cast<TValue>(Raw<std::underlying_type_t<TValue>>());
        } else {
            return Raw<TValue>();
        }
    }

    std::span<const std::byte> Bytes() {
        const auto size = Value<std::uint64_t>();
        if (!ok || size > bytes.size() - position) {
            ok = false;
            return {};
        }
        const auto span = bytes.subspan(position, static_cast<std::size_t>(size));
        position += static_cast<std::size_t>(size);
        return span;
    }

    std::string Text() {
        const auto span = Bytes();
        return std::string(reinterpret_cast<const char*>(span.data()), span.size());
    }

    template<typename TValue>
    std::vector<TValue> Values(std::size_t limit) {
        const auto size = Value<std::uint64_t>();
        if (!ok || size > limit || size > bytes.size() - position) {
            ok = false;
            return {};
        }
        std::vector<TValue> values(static_cast<std::size_t>(size));
        for (auto& value : values) value = Value<TValue>();
        return values;
    }

    [[nodiscard]] bool Ok() const { return ok; }
    [[nodiscard]] bool Done() const { return ok && position == bytes.size(); }
    [[nodiscard]] std::span<const std::byte> Rest() const { return bytes.subspan(position); }

private:
    template<typename TValue>
    TValue Raw() {
        TValue value{};
        if (!ok || bytes.size() - position < sizeof(value)) {
            ok = false;
            return value;
        }
        std::memcpy(&value, bytes.data() + position, sizeof(value));
        position += sizeof(value);
        return value;
    }

    std::span<const std::byte> bytes;
    std::size_t position = 0;
    bool ok = true;
};

std::vector<std::byte> compress(std::span<const std::byte> raw) {
    std::vector<std::byte> out(ZSTD_compressBound(raw.size()));
    const auto written = ZSTD_compress(out.data(), out.size(), raw.data(), raw.size(), 3);
    if (ZSTD_isError(written)) throw std::runtime_error(std::string("translation request store: zstd: ") + ZSTD_getErrorName(written));
    out.resize(written);
    return out;
}

std::optional<std::vector<std::byte>> decompress(std::span<const std::byte> compressed, std::uint64_t rawBytes) {
    if (rawBytes > (std::uint64_t{1} << 31u)) return std::nullopt;
    std::vector<std::byte> raw(static_cast<std::size_t>(rawBytes));
    const auto written = ZSTD_decompress(raw.data(), raw.size(), compressed.data(), compressed.size());
    if (ZSTD_isError(written) || written != raw.size()) return std::nullopt;
    return raw;
}

void writeRequestId(Writer& writer, const RequestId& id) {
    writer.Value(id[0]);
    writer.Value(id[1]);
}

RequestId readRequestId(Reader& reader) {
    return {reader.Value<std::uint64_t>(), reader.Value<std::uint64_t>()};
}

void writeCodeId(Writer& writer, const CodeId& id) {
    writer.Value(id.hash[0]);
    writer.Value(id.hash[1]);
    writer.Value(id.words);
}

CodeId readCodeId(Reader& reader) {
    CodeId id;
    id.hash[0] = reader.Value<std::uint64_t>();
    id.hash[1] = reader.Value<std::uint64_t>();
    id.words = reader.Value<std::uint64_t>();
    return id;
}

std::optional<TargetRecord> decodeTarget(std::span<const std::byte> payload) {
    Reader reader(payload);
    if (reader.Value<std::uint32_t>() != 1u) return std::nullopt;
    TargetRecord record;
    record.targetId = reader.Value<std::uint64_t>();
    record.vendorId = reader.Value<std::uint32_t>();
    record.deviceId = reader.Value<std::uint32_t>();
    record.deviceName = reader.Text();
    record.driver = reader.Text();
    record.process = reader.Value<ProcessKind>();
    record.gcn = reader.Value<std::uint8_t>();
    record.layoutVersion = reader.Value<std::uint32_t>();
    record.sourceVersion = reader.Value<std::uint64_t>();
    for (auto& digest : record.targetDigests) digest = reader.Value<std::uint64_t>();
    const auto switches = reader.Bytes();
    record.switches.assign(switches.begin(), switches.end());
    if (!reader.Ok()) return std::nullopt;
    return record;
}

std::optional<RequestRecord> decodeRequest(std::span<const std::byte> payload, bool withCompact) {
    Reader reader(payload);
    RequestRecord record;
    record.id = readRequestId(reader);
    record.sourceVersion = reader.Value<std::uint64_t>();
    record.layoutVersion = reader.Value<std::uint32_t>();
    record.targetId = reader.Value<std::uint64_t>();
    record.code = readCodeId(reader);
    record.origin = reader.Value<Origin>();
    record.flags = reader.Value<std::uint8_t>();
    record.entryAddress = reader.Value<std::uint64_t>();
    record.planAddress = reader.Value<std::uint64_t>();
    record.firstUseMilliseconds = reader.Value<std::uint64_t>();
    record.expectedEntryBytes = reader.Value<std::uint64_t>();
    record.stage = reader.Value<std::uint32_t>();
    record.waveSize = reader.Value<std::uint32_t>();
    record.codecVersion = reader.Value<std::uint32_t>();
    const auto compression = reader.Value<std::uint8_t>();
    const auto rawBytes = reader.Value<std::uint64_t>();
    const auto compact = reader.Bytes();
    if (!reader.Done() || compression != ZstdCompression) return std::nullopt;
    if (withCompact) {
        auto raw = decompress(compact, rawBytes);
        if (!raw.has_value()) return std::nullopt;
        record.compact = std::move(*raw);
    }
    return record;
}

std::optional<SeenRecord> decodeSeen(std::span<const std::byte> payload) {
    Reader reader(payload);
    SeenRecord record;
    record.id = readRequestId(reader);
    record.sourceVersion = reader.Value<std::uint64_t>();
    record.runId = reader.Value<std::uint64_t>();
    record.rank = reader.Value<std::uint64_t>();
    record.milliseconds = reader.Value<std::uint64_t>();
    record.hit = reader.Value<bool>();
    if (!reader.Done()) return std::nullopt;
    return record;
}

std::optional<AliasRecord> decodeAlias(std::span<const std::byte> payload) {
    Reader reader(payload);
    AliasRecord record;
    record.recorded = readRequestId(reader);
    record.current = readRequestId(reader);
    if (!reader.Done()) return std::nullopt;
    return record;
}

std::optional<FolderRecord> decodeFolder(std::span<const std::byte> payload) {
    Reader reader(payload);
    FolderRecord record;
    record.sourceVersion = reader.Value<std::uint64_t>();
    record.entries = reader.Value<std::uint64_t>();
    record.newestEntry = reader.Value<std::int64_t>();
    record.imported = reader.Value<std::uint64_t>();
    const auto reasons = reader.Value<std::uint64_t>();
    if (!reader.Ok() || reasons > 256u) return std::nullopt;
    for (std::uint64_t index = 0; index < reasons; ++index) {
        auto reason = reader.Text();
        const auto count = reader.Value<std::uint64_t>();
        record.refused.emplace_back(std::move(reason), count);
    }
    if (!reader.Done()) return std::nullopt;
    return record;
}

std::uint64_t fileSize(const std::filesystem::path& path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    return error ? 0u : static_cast<std::uint64_t>(size);
}

// The leading bytes of a record a scan does not read whole: a code record's id.
constexpr std::size_t PeekBytes = 24u;

// Reads the store from `from` to its end, calling `record` for each framed record whose payload
// `wants` asks for (read and hash-checked) or, for the others, with the payload's first PeekBytes
// and only its framing checked. Returns the end of the last valid record.
std::uint64_t scan(const std::filesystem::path& path, std::uint64_t from, const std::function<bool(Kind, std::uint64_t)>& wants, const std::function<void(Kind, std::uint64_t, std::uint64_t, std::span<const std::byte>)>& record) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return from;
    const auto size = fileSize(path);
    std::uint64_t cursor = from;
    std::vector<std::byte> payload;
    while (cursor + sizeof(JournalRecordHeader) <= size) {
        file.seekg(static_cast<std::streamoff>(cursor));
        JournalRecordHeader header{};
        if (!file.read(reinterpret_cast<char*>(&header), sizeof(header))) break;
        const auto payloadOffset = cursor + sizeof(JournalRecordHeader);
        if (header.kind == 0u || header.payloadBytes > size - payloadOffset) break;
        const auto end = PaddedJournalBytes(payloadOffset + header.payloadBytes);
        if (end > size) break;
        const auto kind = static_cast<Kind>(header.kind);
        if (wants(kind, header.payloadBytes)) {
            payload.resize(static_cast<std::size_t>(header.payloadBytes));
            if (!file.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()))) break;
            if (ShaderRecompiler::HashBytes(payload) != header.payloadHash) break;
            record(kind, payloadOffset, header.payloadBytes, payload);
        } else {
            payload.resize(static_cast<std::size_t>(std::min<std::uint64_t>(PeekBytes, header.payloadBytes)));
            if (!file.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()))) break;
            record(kind, payloadOffset, header.payloadBytes, payload);
        }
        cursor = end;
    }
    return cursor;
}

bool validHeader(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    FileHeader header{};
    if (!file.read(reinterpret_cast<char*>(&header), sizeof(header))) return false;
    return header.magic == FileMagic && header.format == FormatVersion;
}

struct AppendState {
    std::mutex mutex;
    std::filesystem::path path;
    std::uint64_t knownEnd = 0;
};

AppendState& appendState() {
    static auto* state = new AppendState();
    return *state;
}

}

std::filesystem::path DefaultPath() {
    const auto root = ShaderRecompiler::ShaderCacheDirectory();
    return root.empty() ? std::filesystem::path() : root / std::string(FileName);
}

RequestId RequestIdOf(std::span<const std::byte> diskKey) {
    const auto versionless = ShaderRecompiler::ShaderDiskCache::VersionlessKey(diskKey);
    return ShaderRecompiler::HashBytes<2>(versionless, {0x7472713031ull, 0x7472713032ull});
}

CodeId CodeIdOf(std::span<const std::uint32_t> code) {
    return {ShaderRecompiler::HashBytes<2>(std::as_bytes(code), {0x636f646531ull, 0x636f646532ull}), code.size()};
}

Contents Read(const std::filesystem::path& path, ReadMode mode) {
    Contents contents;
    if (!validHeader(path)) return contents;
    const auto wants = [&](Kind kind, std::uint64_t bytes) {
        if (kind == Kind::Code) return false;
        if (static_cast<std::uint32_t>(kind) > LastKnownKind) return bytes <= (std::uint64_t{1} << 26u);
        return true;
    };
    contents.validBytes = scan(path, sizeof(FileHeader), wants, [&](Kind kind, std::uint64_t offset, std::uint64_t bytes, std::span<const std::byte> payload) {
        switch (kind) {
            case Kind::Target:
                if (auto record = decodeTarget(payload)) contents.targets.push_back(std::move(*record));
                else ++contents.undecodable;
                return;
            case Kind::Code: {
                if (payload.size() < PeekBytes) return;
                Reader reader(payload);
                const auto id = readCodeId(reader);
                contents.code.try_emplace(id, CodeLocation{offset, bytes});
                return;
            }
            case Kind::Request:
                if (auto record = decodeRequest(payload, mode == ReadMode::Full)) contents.requests.push_back(std::move(*record));
                else ++contents.undecodable;
                return;
            case Kind::Seen:
                if (auto record = decodeSeen(payload)) contents.seen.push_back(*record);
                else ++contents.undecodable;
                return;
            case Kind::Alias:
                if (auto record = decodeAlias(payload)) contents.aliases.push_back(*record);
                else ++contents.undecodable;
                return;
            case Kind::FolderImported:
                if (auto record = decodeFolder(payload)) contents.folders.push_back(std::move(*record));
                else ++contents.undecodable;
                return;
            case Kind::Specialization:
            default:
                ++contents.unknownRecords;
                return;
        }
    });
    return contents;
}

std::optional<std::vector<std::uint32_t>> ReadCode(const std::filesystem::path& path, const CodeLocation& location, const CodeId& id) {
    std::ifstream file(path, std::ios::binary);
    if (!file || location.bytes > (std::uint64_t{1} << 31u)) return std::nullopt;
    std::vector<std::byte> payload(static_cast<std::size_t>(location.bytes));
    file.seekg(static_cast<std::streamoff>(location.offset - sizeof(JournalRecordHeader)));
    JournalRecordHeader header{};
    if (!file.read(reinterpret_cast<char*>(&header), sizeof(header)) || header.kind != static_cast<std::uint32_t>(Kind::Code) || header.payloadBytes != location.bytes) return std::nullopt;
    if (!file.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size())) || ShaderRecompiler::HashBytes(payload) != header.payloadHash) return std::nullopt;
    Reader reader(payload);
    if (readCodeId(reader) != id) return std::nullopt;
    const auto compression = reader.Value<std::uint8_t>();
    const auto rawBytes = reader.Value<std::uint64_t>();
    const auto compressed = reader.Bytes();
    if (!reader.Done() || compression != ZstdCompression || rawBytes != id.words * sizeof(std::uint32_t)) return std::nullopt;
    auto raw = decompress(compressed, rawBytes);
    if (!raw.has_value()) return std::nullopt;
    std::vector<std::uint32_t> words(static_cast<std::size_t>(id.words));
    std::memcpy(words.data(), raw->data(), raw->size());
    if (CodeIdOf(words) != id) return std::nullopt;
    return words;
}

Record Encode(const TargetRecord& record) {
    Record out{Kind::Target, {}};
    Writer writer(out.payload);
    writer.Value<std::uint32_t>(1u);
    writer.Value(record.targetId);
    writer.Value(record.vendorId);
    writer.Value(record.deviceId);
    writer.Text(record.deviceName);
    writer.Text(record.driver);
    writer.Value(record.process);
    writer.Value(record.gcn);
    writer.Value(record.layoutVersion);
    writer.Value(record.sourceVersion);
    for (const auto digest : record.targetDigests) writer.Value(digest);
    writer.Bytes(record.switches);
    return out;
}

Record EncodeCode(const CodeId& id, std::span<const std::uint32_t> words) {
    Record out{Kind::Code, {}};
    Writer writer(out.payload);
    writeCodeId(writer, id);
    writer.Value(ZstdCompression);
    writer.Value<std::uint64_t>(words.size_bytes());
    writer.Bytes(compress(std::as_bytes(words)));
    return out;
}

Record Encode(const RequestRecord& record) {
    Record out{Kind::Request, {}};
    Writer writer(out.payload);
    writeRequestId(writer, record.id);
    writer.Value(record.sourceVersion);
    writer.Value(record.layoutVersion);
    writer.Value(record.targetId);
    writeCodeId(writer, record.code);
    writer.Value(record.origin);
    writer.Value(record.flags);
    writer.Value(record.entryAddress);
    writer.Value(record.planAddress);
    writer.Value(record.firstUseMilliseconds);
    writer.Value(record.expectedEntryBytes);
    writer.Value(record.stage);
    writer.Value(record.waveSize);
    writer.Value(record.codecVersion);
    writer.Value(ZstdCompression);
    writer.Value<std::uint64_t>(record.compact.size());
    writer.Bytes(compress(record.compact));
    return out;
}

Record Encode(const SeenRecord& record) {
    Record out{Kind::Seen, {}};
    Writer writer(out.payload);
    writeRequestId(writer, record.id);
    writer.Value(record.sourceVersion);
    writer.Value(record.runId);
    writer.Value(record.rank);
    writer.Value(record.milliseconds);
    writer.Value(record.hit);
    return out;
}

Record Encode(const AliasRecord& record) {
    Record out{Kind::Alias, {}};
    Writer writer(out.payload);
    writeRequestId(writer, record.recorded);
    writeRequestId(writer, record.current);
    return out;
}

Record Encode(const FolderRecord& record) {
    Record out{Kind::FolderImported, {}};
    Writer writer(out.payload);
    writer.Value(record.sourceVersion);
    writer.Value(record.entries);
    writer.Value(record.newestEntry);
    writer.Value(record.imported);
    writer.Value<std::uint64_t>(record.refused.size());
    for (const auto& [reason, count] : record.refused) {
        writer.Text(reason);
        writer.Value(count);
    }
    return out;
}

bool Append(const std::filesystem::path& path, std::span<const Record> records) {
    if (path.empty() || records.empty()) return !path.empty();
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    auto lockPath = path;
    lockPath += ".lock";
    JournalFileLock lock(lockPath);
    if (!lock.Held()) return false;
    auto& state = appendState();
    std::lock_guard guard(state.mutex);
    auto size = fileSize(path);
    if (size == 0u) {
        std::ofstream create(path, std::ios::binary | std::ios::trunc);
        const FileHeader header{FileMagic, FormatVersion, 0u, {}};
        if (!create.write(reinterpret_cast<const char*>(&header), sizeof(header))) return false;
        create.close();
        size = sizeof(FileHeader);
        state.path = path;
        state.knownEnd = size;
    } else if (!validHeader(path)) {
        std::fprintf(stderr, "[translation-store] %s is not a translation request store of format %u; nothing recorded\n", path.string().c_str(), FormatVersion);
        return false;
    }
    std::uint64_t end = size;
    if (state.path != path || state.knownEnd != size) {
        const auto from = state.path == path && state.knownEnd <= size ? state.knownEnd : sizeof(FileHeader);
        end = scan(path, from, [](Kind, std::uint64_t) { return true; }, [](Kind, std::uint64_t, std::uint64_t, std::span<const std::byte>) {});
    }
    if (end < size) {
        std::filesystem::resize_file(path, end, error);
        if (error) return false;
    }
    std::vector<std::byte> bytes;
    for (const auto& record : records) {
        const JournalRecordHeader header{static_cast<std::uint32_t>(record.kind), 0u, record.payload.size(), ShaderRecompiler::HashBytes(record.payload)};
        const auto offset = bytes.size();
        bytes.resize(offset + sizeof(header));
        std::memcpy(bytes.data() + offset, &header, sizeof(header));
        bytes.insert(bytes.end(), record.payload.begin(), record.payload.end());
        bytes.resize(static_cast<std::size_t>(PaddedJournalBytes(bytes.size())), std::byte{0});
    }
    std::ofstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!file) return false;
    file.seekp(static_cast<std::streamoff>(end));
    if (!file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) return false;
    file.flush();
    if (!file) return false;
    state.path = path;
    state.knownEnd = end + bytes.size();
    return true;
}

namespace {

// Fields of the compact request. An id is never reused: a field whose meaning or encoding changes
// gets a new one, and a reader gives a field it does not find its default.
enum class Field : std::uint16_t {
    Stage = 1,
    Header = 2,
    WaveSize = 3,
    UserDataBase = 4,
    UserData = 5,
    Compute = 6,
    Pixel = 7,
    Vertex = 8,
    FloatMode = 9,
    Fallbacks = 10,
    SplitState = 11,
    SampleFlags = 12,
    Layout = 13,
    Graphics = 14,
    Mesh = 15,
    Tessellation = 16,
    Draw = 17,
    MeshBarycentrics = 18,
    EmulateBarycentrics = 19,
    TargetMerges = 20,
    UseCache = 21,
    HeaderAddress = 22,
};

class FieldWriter {
public:
    explicit FieldWriter(std::vector<std::byte>& out) : out(out) {}

    template<typename TFill>
    void Field(TranslationStore::Field id, TFill&& fill) {
        std::vector<std::byte> payload;
        Writer writer(payload);
        fill(writer);
        Writer header(out);
        header.Value(static_cast<std::uint16_t>(id));
        header.Value<std::uint32_t>(static_cast<std::uint32_t>(payload.size()));
        out.insert(out.end(), payload.begin(), payload.end());
    }

private:
    std::vector<std::byte>& out;
};

template<typename TValue, std::size_t TSize>
void writeArray(Writer& writer, const std::array<TValue, TSize>& values) {
    for (const auto value : values) writer.Value(value);
}

template<typename TValue, std::size_t TSize>
void readArray(Reader& reader, std::array<TValue, TSize>& values) {
    for (auto& value : values) value = reader.Value<TValue>();
}

void writePixel(Writer& writer, const ShaderRecompiler::ShaderPixelStageInfo& pixel) {
    writer.Value(pixel.interpolatorCount);
    writeArray(writer, pixel.interpolatorSettings);
    writer.Value(pixel.wave32);
    writer.Value(pixel.inputAddr);
    for (const bool value : {pixel.hasPerspectiveCenterVgpr, pixel.perspectiveCentroid, pixel.posX, pixel.posY, pixel.posZ, pixel.posW, pixel.frontFace, pixel.frontFaceAllBits, pixel.ancillary, pixel.sampleShading, pixel.noPerspective, pixel.linearCentroid, pixel.pixelKillEnable, pixel.depthExportEnable}) writer.Value(value);
    writer.Value(std::bit_cast<std::uint32_t>(pixel.depthExportMin));
    writer.Value(std::bit_cast<std::uint32_t>(pixel.depthExportMax));
    writer.Value(pixel.sampleMaskExportEnable);
    writer.Value(pixel.earlyZ);
    writer.Value(pixel.executeOnNoop);
    writer.Value(pixel.conservativeZExport);
    writer.Value(pixel.orderedPixelShader);
    writeArray(writer, pixel.targetOutputMode);
    writeArray(writer, pixel.targetExportMapping);
    for (const auto packing : pixel.targetExportPacking) writer.Value(packing);
    writer.Value(pixel.dualSourceBlend);
    writer.Value(pixel.alphaToCoverage);
    writer.Value(pixel.stencilRefExportEnable);
    writer.Value(pixel.stencilOperationValueExport);
    writer.Value(pixel.rasterPrimitive);
    writer.Value(pixel.layerExported);
    writer.Value(pixel.ditheredAlphaToCoverage);
    writer.Value(pixel.ditheredAlphaSamples);
    writer.Value(pixel.singleSampleDither);
    writer.Value(pixel.quadPixelMask);
    writeArray(writer, pixel.quadSampleMask);
    writer.Value(pixel.reversedBlend);
    writer.Value(pixel.iteratesSamples);
    writer.Value(pixel.positionLocation);
    writeArray(writer, pixel.sampleLocations);
    writeArray(writer, pixel.sampleOrder);
}

void readPixel(Reader& reader, ShaderRecompiler::ShaderPixelStageInfo& pixel) {
    pixel.interpolatorCount = reader.Value<std::uint32_t>();
    readArray(reader, pixel.interpolatorSettings);
    pixel.wave32 = reader.Value<bool>();
    pixel.inputAddr = reader.Value<std::uint32_t>();
    for (bool* value : {&pixel.hasPerspectiveCenterVgpr, &pixel.perspectiveCentroid, &pixel.posX, &pixel.posY, &pixel.posZ, &pixel.posW, &pixel.frontFace, &pixel.frontFaceAllBits, &pixel.ancillary, &pixel.sampleShading, &pixel.noPerspective, &pixel.linearCentroid, &pixel.pixelKillEnable, &pixel.depthExportEnable}) *value = reader.Value<bool>();
    pixel.depthExportMin = std::bit_cast<float>(reader.Value<std::uint32_t>());
    pixel.depthExportMax = std::bit_cast<float>(reader.Value<std::uint32_t>());
    pixel.sampleMaskExportEnable = reader.Value<bool>();
    pixel.earlyZ = reader.Value<bool>();
    pixel.executeOnNoop = reader.Value<bool>();
    pixel.conservativeZExport = reader.Value<ShaderRecompiler::ConservativeZExport>();
    pixel.orderedPixelShader = reader.Value<bool>();
    readArray(reader, pixel.targetOutputMode);
    readArray(reader, pixel.targetExportMapping);
    for (auto& packing : pixel.targetExportPacking) packing = reader.Value<ShaderRecompiler::ColorExportPacking>();
    pixel.dualSourceBlend = reader.Value<bool>();
    pixel.alphaToCoverage = reader.Value<bool>();
    pixel.stencilRefExportEnable = reader.Value<bool>();
    pixel.stencilOperationValueExport = reader.Value<bool>();
    pixel.rasterPrimitive = reader.Value<ShaderRecompiler::RasterPrimitive>();
    pixel.layerExported = reader.Value<bool>();
    pixel.ditheredAlphaToCoverage = reader.Value<bool>();
    pixel.ditheredAlphaSamples = reader.Value<std::uint8_t>();
    pixel.singleSampleDither = reader.Value<ShaderRecompiler::SingleSampleDither>();
    pixel.quadPixelMask = reader.Value<std::uint8_t>();
    readArray(reader, pixel.quadSampleMask);
    pixel.reversedBlend = reader.Value<std::uint32_t>();
    pixel.iteratesSamples = reader.Value<bool>();
    pixel.positionLocation = reader.Value<ShaderRecompiler::PixelPositionLocation>();
    readArray(reader, pixel.sampleLocations);
    readArray(reader, pixel.sampleOrder);
}

void writeMerges(Writer& writer, const std::vector<ShaderRecompiler::TargetMerge>& merges) {
    writer.Value<std::uint64_t>(merges.size());
    for (const auto& merge : merges) {
        writer.Value(merge.target);
        writer.Value(merge.mask);
        writer.Value(merge.samples);
        writer.Value(merge.packing);
        writer.Value(merge.blendControl);
        writer.Value(merge.layered);
        writer.Value(merge.firstSlice);
        writer.Value(merge.lastSlice);
        writeArray(writer, merge.descriptor);
        writer.Value(merge.depthStencilWrites);
        writer.Value(merge.depthStencilTests);
        const auto& blend = merge.blend;
        writer.Value(blend.enabled);
        writer.Value(blend.snorm);
        for (const auto value : {blend.colorSource, blend.colorDestination, blend.colorOperation, blend.alphaSource, blend.alphaDestination, blend.alphaOperation, blend.writeMask}) writer.Value(value);
        writeArray(writer, blend.constants);
    }
}

bool readMerges(Reader& reader, std::vector<ShaderRecompiler::TargetMerge>& merges) {
    const auto count = reader.Value<std::uint64_t>();
    if (!reader.Ok() || count > 8u) return false;
    merges.resize(static_cast<std::size_t>(count));
    for (auto& merge : merges) {
        merge.target = reader.Value<std::uint8_t>();
        merge.mask = reader.Value<std::uint32_t>();
        merge.samples = reader.Value<std::uint8_t>();
        merge.packing = reader.Value<ShaderRecompiler::ColorExportPacking>();
        merge.blendControl = reader.Value<std::uint32_t>();
        merge.layered = reader.Value<bool>();
        merge.firstSlice = reader.Value<std::uint32_t>();
        merge.lastSlice = reader.Value<std::uint32_t>();
        readArray(reader, merge.descriptor);
        merge.depthStencilWrites = reader.Value<bool>();
        merge.depthStencilTests = reader.Value<bool>();
        auto& blend = merge.blend;
        blend.enabled = reader.Value<bool>();
        blend.snorm = reader.Value<bool>();
        for (auto* value : {&blend.colorSource, &blend.colorDestination, &blend.colorOperation, &blend.alphaSource, &blend.alphaDestination, &blend.alphaOperation, &blend.writeMask}) *value = reader.Value<std::uint8_t>();
        readArray(reader, blend.constants);
    }
    return reader.Ok();
}

void writeVertex(Writer& writer, const ShaderRecompiler::ShaderVertexStageInfo& vertex) {
    const auto count = std::min<std::uint32_t>(vertex.resourcesNum, ShaderRecompiler::ShaderVertexStageInfo::MaxResources);
    writer.Value(vertex.resourcesNum);
    for (std::uint32_t index = 0; index < count; ++index) {
        writeArray(writer, vertex.resources[index].fields);
        const auto& destination = vertex.resourcesDst[index];
        writer.Value(destination.registerStart);
        writer.Value(destination.registersNum);
        writer.Value(destination.attrId);
        writer.Value(destination.fetchIndex);
    }
    writer.Value(vertex.fetchAttribReg);
    writer.Value(vertex.fetchBufferReg);
    writer.Value(vertex.fetchEmbedded);
    writer.Value(vertex.paClVsOutCntl);
    writer.Value(vertex.depthRemapMode);
    writer.Value(vertex.pointList);
    writer.Value(std::bit_cast<std::uint32_t>(vertex.pointSize));
    writer.Value(std::bit_cast<std::uint32_t>(vertex.pointSizeMin));
    writer.Value(std::bit_cast<std::uint32_t>(vertex.pointSizeMax));
}

bool readVertex(Reader& reader, ShaderRecompiler::ShaderVertexStageInfo& vertex) {
    vertex.resourcesNum = reader.Value<std::uint32_t>();
    if (vertex.resourcesNum > ShaderRecompiler::ShaderVertexStageInfo::MaxResources) return false;
    for (std::uint32_t index = 0; index < vertex.resourcesNum; ++index) {
        readArray(reader, vertex.resources[index].fields);
        auto& destination = vertex.resourcesDst[index];
        destination.registerStart = reader.Value<std::int32_t>();
        destination.registersNum = reader.Value<std::int32_t>();
        destination.attrId = reader.Value<std::int32_t>();
        destination.fetchIndex = reader.Value<std::uint32_t>();
    }
    vertex.fetchAttribReg = reader.Value<std::uint32_t>();
    vertex.fetchBufferReg = reader.Value<std::uint32_t>();
    vertex.fetchEmbedded = reader.Value<bool>();
    vertex.paClVsOutCntl = reader.Value<std::uint32_t>();
    vertex.depthRemapMode = reader.Value<std::uint32_t>();
    vertex.pointList = reader.Value<bool>();
    vertex.pointSize = std::bit_cast<float>(reader.Value<std::uint32_t>());
    vertex.pointSizeMin = std::bit_cast<float>(reader.Value<std::uint32_t>());
    vertex.pointSizeMax = std::bit_cast<float>(reader.Value<std::uint32_t>());
    return reader.Ok();
}

}

std::vector<std::byte> EncodeCompactRequest(const ShaderRecompiler::RecompileRequest& request) {
    std::vector<std::byte> out;
    FieldWriter fields(out);
    const auto& context = request.context;
    fields.Field(Field::Stage, [&](Writer& writer) { writer.Value(static_cast<std::uint32_t>(request.shader.stage)); });
    if (!request.shader.header.empty()) fields.Field(Field::Header, [&](Writer& writer) { writer.Bytes(request.shader.header); });
    if (request.shader.headerAddress != 0u) fields.Field(Field::HeaderAddress, [&](Writer& writer) { writer.Value(request.shader.headerAddress); });
    fields.Field(Field::WaveSize, [&](Writer& writer) { writer.Value(context.waveSize); });
    fields.Field(Field::UserDataBase, [&](Writer& writer) { writer.Value(context.userDataBaseRegister); });
    fields.Field(Field::UserData, [&](Writer& writer) { writer.Values(context.userData); });
    if (context.compute) {
        fields.Field(Field::Compute, [&](Writer& writer) {
            const auto& compute = *context.compute;
            writeArray(writer, compute.numThreads);
            writer.Value(compute.ldsSizeDwords);
            writeArray(writer, compute.groupIdEnable);
            writer.Value(compute.tgSizeEnable);
            writer.Value(compute.threadIdComponentCount);
            writeArray(writer, compute.partialThreads);
            writer.Value(compute.scratchDwords);
            writer.Value(compute.granulatedVgprCount);
            writer.Value(compute.sharedVgprBlocks);
        });
    }
    if (context.pixel) {
        fields.Field(Field::Pixel, [&](Writer& writer) { writePixel(writer, *context.pixel); });
        fields.Field(Field::TargetMerges, [&](Writer& writer) { writeMerges(writer, context.pixel->targetMerges); });
    }
    if (context.vertex) fields.Field(Field::Vertex, [&](Writer& writer) { writeVertex(writer, *context.vertex); });
    if (context.floatMode) {
        fields.Field(Field::FloatMode, [&](Writer& writer) {
            writer.Value(context.floatMode->floatMode);
            writer.Value(context.floatMode->dx10Clamp);
            writer.Value(context.floatMode->ieeeMode);
            writer.Value(context.floatMode->fp16Overflow);
        });
    }
    fields.Field(Field::Fallbacks, [&](Writer& writer) { writer.Values(context.linkedCallFallbacks); });
    fields.Field(Field::SplitState, [&](Writer& writer) { writer.Values(context.splitState); });
    fields.Field(Field::SampleFlags, [&](Writer& writer) {
        writer.Value(context.convertedSamples);
        writer.Value(context.layerRowSamples);
    });
    fields.Field(Field::Layout, [&](Writer& writer) {
        writer.Value(request.layout.descriptorSet);
        writer.Value(request.layout.firstBinding);
        writer.Value(request.layout.pushConstantOffsetBytes);
        writer.Value(request.layout.pushConstantSizeBytes);
    });
    fields.Field(Field::UseCache, [&](Writer& writer) { writer.Value(request.useCache); });
    if (request.graphics) {
        const auto& graphics = *request.graphics;
        fields.Field(Field::Graphics, [&](Writer& writer) { writer.Value(graphics.firstUserSgpr); });
        if (graphics.mesh) {
            fields.Field(Field::Mesh, [&](Writer& writer) {
                const auto& mesh = *graphics.mesh;
                for (const auto value : {mesh.inputPrimitive, mesh.primitivesPerGroup, mesh.verticesPerGroup, mesh.maxVertices, mesh.maxPrimitives, mesh.threadsPerGroup, mesh.ldsSizeDwords, mesh.provokingVertex, mesh.esgsItemSize, mesh.outputPrimitiveSize, mesh.verticesPerPrimitive}) writer.Value(value);
            });
        }
        if (graphics.tessellation) {
            fields.Field(Field::Tessellation, [&](Writer& writer) {
                const auto& tessellation = *graphics.tessellation;
                for (const auto value : {tessellation.inputControlPoints, tessellation.outputControlPoints, tessellation.domain, tessellation.partitioning, tessellation.outputTopology, tessellation.patchesPerGroup, tessellation.primitiveGroupSize, tessellation.instancePatches}) writer.Value(value);
                writer.Value(tessellation.breakAtInstance);
                writer.Value(tessellation.drawParameters);
                writer.Value(tessellation.mergedHull);
            });
        }
        fields.Field(Field::Draw, [&](Writer& writer) {
            writer.Value(graphics.draw.indexAddress);
            writer.Value(graphics.draw.indexCount);
            writer.Value(graphics.draw.indexElementBytes);
            writer.Value(graphics.draw.instanceCount);
        });
        if (graphics.meshBarycentrics) {
            fields.Field(Field::MeshBarycentrics, [&](Writer& writer) {
                const auto& barycentrics = *graphics.meshBarycentrics;
                writer.Value(barycentrics.emulation.active);
                writer.Value(barycentrics.emulation.smooth);
                writer.Value(barycentrics.emulation.linear);
                writer.Value(barycentrics.emulation.smoothOffset);
                writer.Value<std::uint64_t>(barycentrics.parameters.size());
                for (const auto& parameter : barycentrics.parameters) {
                    writer.Value(parameter.location);
                    writer.Value(parameter.sourceLocation);
                    for (const bool value : {parameter.flat, parameter.perVertex, parameter.custom, parameter.flatP10, parameter.vertexOrder, parameter.flatP20}) writer.Value(value);
                }
            });
        }
        if (graphics.emulateBarycentrics) fields.Field(Field::EmulateBarycentrics, [&](Writer& writer) { writer.Value(true); });
    }
    return out;
}

std::unique_ptr<CompactRequest> DecodeCompactRequest(std::span<const std::byte> compact, std::uint32_t codecVersion, std::span<const std::uint32_t> code, std::uint64_t address, const ShaderRecompiler::SpirvTarget& target) {
    if (codecVersion == 0u || codecVersion > CompactCodecVersion) return nullptr;
    auto decoded = std::make_unique<CompactRequest>();
    auto& request = decoded->request;
    auto& context = request.context;
    std::optional<std::uint32_t> stage;
    Reader fields(compact);
    while (!fields.Rest().empty()) {
        const auto id = static_cast<Field>(fields.Value<std::uint16_t>());
        const auto bytes = fields.Value<std::uint32_t>();
        if (!fields.Ok() || bytes > fields.Rest().size()) return nullptr;
        const auto payload = fields.Rest().first(bytes);
        Reader reader(payload);
        switch (id) {
            case Field::Stage: stage = reader.Value<std::uint32_t>(); break;
            case Field::Header: {
                const auto header = reader.Bytes();
                decoded->header.assign(header.begin(), header.end());
                break;
            }
            case Field::HeaderAddress: request.shader.headerAddress = reader.Value<std::uint64_t>(); break;
            case Field::WaveSize: context.waveSize = reader.Value<std::uint32_t>(); break;
            case Field::UserDataBase: context.userDataBaseRegister = reader.Value<std::uint32_t>(); break;
            case Field::UserData: decoded->userData = reader.Values<std::uint32_t>(0x10000u); break;
            case Field::Compute: {
                ShaderRecompiler::ShaderComputeStageInfo compute{};
                readArray(reader, compute.numThreads);
                compute.ldsSizeDwords = reader.Value<std::uint32_t>();
                readArray(reader, compute.groupIdEnable);
                compute.tgSizeEnable = reader.Value<bool>();
                compute.threadIdComponentCount = reader.Value<std::uint32_t>();
                readArray(reader, compute.partialThreads);
                compute.scratchDwords = reader.Value<std::uint32_t>();
                compute.granulatedVgprCount = reader.Value<std::uint32_t>();
                compute.sharedVgprBlocks = reader.Value<std::uint32_t>();
                context.compute = compute;
                break;
            }
            case Field::Pixel: {
                ShaderRecompiler::ShaderPixelStageInfo pixel{};
                if (context.pixel) pixel.targetMerges = std::move(context.pixel->targetMerges);
                readPixel(reader, pixel);
                context.pixel = std::move(pixel);
                break;
            }
            case Field::TargetMerges: {
                if (!context.pixel) context.pixel = ShaderRecompiler::ShaderPixelStageInfo{};
                if (!readMerges(reader, context.pixel->targetMerges)) return nullptr;
                break;
            }
            case Field::Vertex: {
                ShaderRecompiler::ShaderVertexStageInfo vertex{};
                if (!readVertex(reader, vertex)) return nullptr;
                context.vertex = vertex;
                break;
            }
            case Field::FloatMode: {
                ShaderRecompiler::ShaderFloatMode mode;
                mode.floatMode = reader.Value<std::uint32_t>();
                mode.dx10Clamp = reader.Value<bool>();
                mode.ieeeMode = reader.Value<bool>();
                mode.fp16Overflow = reader.Value<bool>();
                context.floatMode = mode;
                break;
            }
            case Field::Fallbacks: decoded->fallbacks = reader.Values<std::uint32_t>(0x100000u); break;
            case Field::SplitState: decoded->splitState = reader.Values<std::uint32_t>(0x100000u); break;
            case Field::SampleFlags:
                context.convertedSamples = reader.Value<bool>();
                context.layerRowSamples = reader.Value<bool>();
                break;
            case Field::Layout:
                request.layout.descriptorSet = reader.Value<std::uint32_t>();
                request.layout.firstBinding = reader.Value<std::uint32_t>();
                request.layout.pushConstantOffsetBytes = reader.Value<std::uint32_t>();
                request.layout.pushConstantSizeBytes = reader.Value<std::uint32_t>();
                break;
            case Field::UseCache: request.useCache = reader.Value<bool>(); break;
            case Field::Graphics:
                if (!request.graphics) request.graphics.emplace();
                request.graphics->firstUserSgpr = reader.Value<std::uint32_t>();
                break;
            case Field::Mesh: {
                if (!request.graphics) request.graphics.emplace();
                ShaderRecompiler::MeshConfiguration mesh{};
                for (auto* value : {&mesh.inputPrimitive, &mesh.primitivesPerGroup, &mesh.verticesPerGroup, &mesh.maxVertices, &mesh.maxPrimitives, &mesh.threadsPerGroup, &mesh.ldsSizeDwords, &mesh.provokingVertex, &mesh.esgsItemSize, &mesh.outputPrimitiveSize}) *value = reader.Value<std::uint32_t>();
                if (codecVersion >= 2u) mesh.verticesPerPrimitive = reader.Value<std::uint32_t>();
                request.graphics->mesh = mesh;
                break;
            }
            case Field::Tessellation: {
                if (!request.graphics) request.graphics.emplace();
                ShaderRecompiler::TessellationConfiguration tessellation{};
                for (auto* value : {&tessellation.inputControlPoints, &tessellation.outputControlPoints, &tessellation.domain, &tessellation.partitioning, &tessellation.outputTopology, &tessellation.patchesPerGroup, &tessellation.primitiveGroupSize, &tessellation.instancePatches}) *value = reader.Value<std::uint32_t>();
                tessellation.breakAtInstance = reader.Value<bool>();
                tessellation.drawParameters = reader.Value<bool>();
                tessellation.mergedHull = reader.Value<bool>();
                request.graphics->tessellation = tessellation;
                break;
            }
            case Field::Draw:
                if (!request.graphics) request.graphics.emplace();
                request.graphics->draw.indexAddress = reader.Value<std::uint64_t>();
                request.graphics->draw.indexCount = reader.Value<std::uint32_t>();
                request.graphics->draw.indexElementBytes = reader.Value<std::uint32_t>();
                request.graphics->draw.instanceCount = reader.Value<std::uint32_t>();
                break;
            case Field::MeshBarycentrics: {
                if (!request.graphics) request.graphics.emplace();
                ShaderRecompiler::MeshBarycentricLayout barycentrics;
                barycentrics.emulation.active = reader.Value<bool>();
                barycentrics.emulation.smooth = reader.Value<bool>();
                barycentrics.emulation.linear = reader.Value<bool>();
                barycentrics.emulation.smoothOffset = reader.Value<bool>();
                const auto count = reader.Value<std::uint64_t>();
                if (count > 64u) return nullptr;
                for (std::uint64_t index = 0; index < count; ++index) {
                    ShaderRecompiler::FragmentParameter parameter{};
                    parameter.location = reader.Value<std::uint32_t>();
                    parameter.sourceLocation = reader.Value<std::uint32_t>();
                    for (bool* value : {&parameter.flat, &parameter.perVertex, &parameter.custom, &parameter.flatP10, &parameter.vertexOrder, &parameter.flatP20}) *value = reader.Value<bool>();
                    barycentrics.parameters.push_back(parameter);
                }
                request.graphics->meshBarycentrics = std::move(barycentrics);
                break;
            }
            case Field::EmulateBarycentrics:
                if (!request.graphics) request.graphics.emplace();
                request.graphics->emulateBarycentrics = reader.Value<bool>();
                break;
            default:
                // A field of this codec version that this build does not know: a newer codec is
                // refused above, so this is a corrupt record.
                return nullptr;
        }
        if (!reader.Done()) return nullptr;
        fields = Reader(fields.Rest().subspan(bytes));
    }
    if (!stage.has_value() || *stage > static_cast<std::uint32_t>(ShaderRecompiler::ShaderStage::Mesh)) return nullptr;
    decoded->code.assign(code.begin(), code.end());
    decoded->memory[0] = {address, std::as_bytes(std::span<const std::uint32_t>(decoded->code))};
    request.shader = {static_cast<ShaderRecompiler::ShaderStage>(*stage), address, decoded->code, request.shader.headerAddress, decoded->header};
    context.userData = decoded->userData;
    context.memory = std::span<const ShaderRecompiler::MemoryRegion>(decoded->memory);
    context.linkedCallFallbacks = decoded->fallbacks;
    context.splitState = decoded->splitState;
    request.target = target;
    return decoded;
}

std::uint64_t TargetDigest(const ShaderRecompiler::SpirvTarget& target) {
    static constexpr std::array<std::uint32_t, 1> EndProgram{0xbf810000u};
    ShaderRecompiler::RecompileRequest request{};
    request.shader = {ShaderRecompiler::ShaderStage::Compute, 0u, EndProgram, 0u, {}};
    request.context.waveSize = 64u;
    request.context.compute = ShaderRecompiler::ShaderComputeStageInfo{};
    request.target = target;
    std::vector<std::uint64_t> words;
    ShaderRecompiler::RecompileCacheKey::Build(request, words);
    return ShaderRecompiler::HashBytes(std::as_bytes(std::span<const std::uint64_t>(words)), 0x74617267ull);
}

}
