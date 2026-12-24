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

}

#endif
