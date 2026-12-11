#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TESTS_FOREIGNCACHEENTRYFIXTURE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TESTS_FOREIGNCACHEENTRYFIXTURE_HPP

#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

namespace ForeignCacheEntryFixture {

constexpr std::uint32_t EntryMagic = 0x43535041u;
constexpr std::size_t HeaderBytes = 48u;
constexpr std::size_t PayloadAlignment = 8u;
constexpr std::uint32_t TablesSlimFormat = 102u;
constexpr std::uint32_t TexelBytesGroupMultiplierFormat = 122u;

struct Entry {
    std::uint32_t format = 0;
    std::uint64_t sourceVersion = 0;
    std::vector<std::byte> key;
    std::vector<std::byte> payload;
};

template<typename TValue>
void Put(std::vector<std::byte>& out, TValue value) {
    const auto offset = out.size();
    out.resize(offset + sizeof(value));
    std::memcpy(out.data() + offset, &value, sizeof(value));
}

template<typename TValue>
TValue At(std::span<const std::byte> bytes, std::size_t offset) {
    TValue value{};
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

inline std::size_t PayloadOffset(std::size_t keyBytes) {
    return (HeaderBytes + keyBytes + PayloadAlignment - 1u) / PayloadAlignment * PayloadAlignment;
}

inline std::vector<std::byte> Encode(const Entry& entry) {
    std::vector<std::byte> file;
    Put(file, EntryMagic);
    Put(file, entry.format);
    Put(file, entry.sourceVersion);
    Put<std::uint64_t>(file, entry.key.size());
    Put<std::uint64_t>(file, entry.payload.size());
    Put(file, ShaderRecompiler::HashBytes(entry.key));
    Put(file, ShaderRecompiler::HashBytes(entry.payload));
    file.insert(file.end(), entry.key.begin(), entry.key.end());
    file.resize(PayloadOffset(entry.key.size()), std::byte{0});
    file.insert(file.end(), entry.payload.begin(), entry.payload.end());
    return file;
}

inline std::optional<Entry> Decode(std::span<const std::byte> file) {
    if (file.size() < HeaderBytes || At<std::uint32_t>(file, 0) != EntryMagic) return std::nullopt;
    Entry entry;
    entry.format = At<std::uint32_t>(file, 4);
    entry.sourceVersion = At<std::uint64_t>(file, 8);
    const auto keyBytes = At<std::uint64_t>(file, 16);
    const auto payloadBytes = At<std::uint64_t>(file, 24);
    if (keyBytes > file.size() - HeaderBytes) return std::nullopt;
    const auto payloadOffset = PayloadOffset(static_cast<std::size_t>(keyBytes));
    if (payloadOffset > file.size() || payloadBytes != file.size() - payloadOffset) return std::nullopt;
    const auto key = file.subspan(HeaderBytes, static_cast<std::size_t>(keyBytes));
    const auto payload = file.subspan(payloadOffset);
    if (ShaderRecompiler::HashBytes(key) != At<std::uint64_t>(file, 32) || ShaderRecompiler::HashBytes(payload) != At<std::uint64_t>(file, 40)) return std::nullopt;
    entry.key.assign(key.begin(), key.end());
    entry.payload.assign(payload.begin(), payload.end());
    return entry;
}

inline bool KeyNamesFormat(std::span<const std::byte> key) {
    return key.size() >= 2u * sizeof(std::uint32_t) && At<std::uint32_t>(key, 0) == EntryMagic;
}

inline void SetKeyFormat(std::vector<std::byte>& key, std::uint32_t format) {
    std::memcpy(key.data() + sizeof(std::uint32_t), &format, sizeof(format));
}

inline std::size_t ArtifactModuleBytes(std::span<const std::byte> payload) {
    constexpr std::size_t prefix = sizeof(std::uint32_t) + sizeof(std::uint64_t);
    if (payload.size() < prefix) return 0;
    const auto words = At<std::uint64_t>(payload, sizeof(std::uint32_t));
    if (words > (payload.size() - prefix) / sizeof(std::uint32_t)) return 0;
    return prefix + static_cast<std::size_t>(words) * sizeof(std::uint32_t);
}

inline std::vector<std::byte> ArtifactModule(std::uint32_t runtimeAbiVersion, std::span<const std::uint32_t> words, std::span<const std::byte> tail) {
    std::vector<std::byte> payload;
    Put(payload, runtimeAbiVersion);
    Put<std::uint64_t>(payload, words.size());
    const auto bytes = std::as_bytes(words);
    payload.insert(payload.end(), bytes.begin(), bytes.end());
    payload.insert(payload.end(), tail.begin(), tail.end());
    return payload;
}

inline std::vector<std::byte> ModuleWithCutTail(std::span<const std::byte> payload) {
    const auto module = ArtifactModuleBytes(payload);
    if (module == 0u || module == payload.size()) return {};
    return {payload.begin(), payload.begin() + static_cast<std::ptrdiff_t>(module) + 1};
}

inline std::vector<std::byte> ResultWithoutTablesSlim(std::span<const std::byte> result, std::size_t shaderDataUserWords) {
    constexpr std::size_t emptyBindlessTables = sizeof(std::uint64_t);
    const auto tail = emptyBindlessTables + sizeof(std::uint32_t) + sizeof(std::uint64_t) + shaderDataUserWords * sizeof(std::uint32_t);
    if (result.size() < tail + 1u) return {};
    const auto slim = result.size() - tail - 1u;
    if (std::to_integer<std::uint8_t>(result[slim]) > 1u || At<std::uint64_t>(result, slim + 1u) != 0u || At<std::uint64_t>(result, slim + 1u + emptyBindlessTables + sizeof(std::uint32_t)) != shaderDataUserWords) return {};
    std::vector<std::byte> earlier(result.begin(), result.begin() + static_cast<std::ptrdiff_t>(slim));
    earlier.insert(earlier.end(), result.begin() + static_cast<std::ptrdiff_t>(slim) + 1, result.end());
    return earlier;
}


// The result in the layout of an earlier format: those before TexelBytesGroupMultiplierFormat hold no group multiplier, and those before
// TablesSlimFormat no imageTablesSlim byte either.
inline std::vector<std::byte> ResultInLayout(std::span<const std::byte> result, std::uint32_t format) {
    ShaderRecompiler::RecompileResult decoded;
    if (!ShaderRecompiler::ShaderDiskCache::DecodeResult(result, decoded)) return {};
    std::vector<std::byte> layout(result.begin(), result.end());
    if (format < TexelBytesGroupMultiplierFormat) {
        auto shifted = decoded;
        shifted.groupMultiplier ^= 1u;
        std::vector<std::byte> other;
        ShaderRecompiler::ShaderDiskCache::EncodeResult(shifted, other);
        if (other.size() != layout.size()) return {};
        const auto at = static_cast<std::size_t>(std::ranges::mismatch(layout, other).in1 - layout.begin());
        if (at + sizeof(std::uint32_t) > layout.size() || !std::equal(layout.begin() + static_cast<std::ptrdiff_t>(at + sizeof(std::uint32_t)), layout.end(), other.begin() + static_cast<std::ptrdiff_t>(at + sizeof(std::uint32_t)))) return {};
        layout.erase(layout.begin() + static_cast<std::ptrdiff_t>(at), layout.begin() + static_cast<std::ptrdiff_t>(at + sizeof(std::uint32_t)));
    }
    if (format < TablesSlimFormat) layout = ResultWithoutTablesSlim(layout, decoded.shaderDataUserWords.size());
    return layout;
}

}

#endif
