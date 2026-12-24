#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_SRC_JOURNALFILE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_SRC_JOURNALFILE_HPP

#include "ShaderCacheDirectory.hpp"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <system_error>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace AgcDriver::Graphics {

struct JournalRecordHeader {
    std::uint32_t kind;
    std::uint32_t reserved;
    std::uint64_t payloadBytes;
    std::uint64_t payloadHash;
};
static_assert(sizeof(JournalRecordHeader) == 24 && std::is_trivially_copyable_v<JournalRecordHeader>);

inline constexpr std::uint64_t JournalRecordAlignment = 8u;

inline std::uint64_t PaddedJournalBytes(std::uint64_t bytes) {
    return (bytes + JournalRecordAlignment - 1u) / JournalRecordAlignment * JournalRecordAlignment;
}

inline bool ReplaceJournalFile(const std::filesystem::path& temporary, const std::filesystem::path& target) {
#ifdef _WIN32
    return ::MoveFileExW(temporary.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    std::error_code error;
    std::filesystem::rename(temporary, target, error);
    return !error;
#endif
}

class JournalFileLock {
public:
    explicit JournalFileLock(const std::filesystem::path& path) {
#ifdef _WIN32
        handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) return;
        OVERLAPPED overlapped{};
        if (!LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &overlapped)) {
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
        }
#else
        descriptor = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (descriptor >= 0 && ::flock(descriptor, LOCK_EX) != 0) {
            ::close(descriptor);
            descriptor = -1;
        }
#endif
    }

    ~JournalFileLock() {
#ifdef _WIN32
        if (handle == INVALID_HANDLE_VALUE) return;
        OVERLAPPED overlapped{};
        UnlockFileEx(handle, 0, 1, 0, &overlapped);
        CloseHandle(handle);
#else
        if (descriptor < 0) return;
        ::flock(descriptor, LOCK_UN);
        ::close(descriptor);
#endif
    }

    JournalFileLock(const JournalFileLock&) = delete;
    JournalFileLock& operator=(const JournalFileLock&) = delete;

#ifdef _WIN32
    bool Held() const { return handle != INVALID_HANDLE_VALUE; }
#else
    bool Held() const { return descriptor >= 0; }
#endif

private:
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int descriptor = -1;
#endif
};

inline std::uint64_t ValidJournalRecords(std::span<const std::byte> bytes, std::uint32_t lastKind) {
    std::uint64_t cursor = 0;
    std::uint64_t valid = 0;
    while (cursor + sizeof(JournalRecordHeader) <= bytes.size()) {
        JournalRecordHeader record;
        std::memcpy(&record, bytes.data() + cursor, sizeof(record));
        const auto payloadOffset = cursor + sizeof(JournalRecordHeader);
        if (record.kind == 0 || record.kind > lastKind || record.payloadBytes > bytes.size() - payloadOffset) break;
        const auto end = PaddedJournalBytes(payloadOffset + record.payloadBytes);
        if (end > bytes.size()) break;
        if (ShaderRecompiler::HashBytes(bytes.subspan(static_cast<std::size_t>(payloadOffset), static_cast<std::size_t>(record.payloadBytes))) != record.payloadHash) break;
        valid = end;
        cursor = end;
    }
    return valid;
}

inline std::uint64_t ValidJournalTail(const std::filesystem::path& path, std::uint64_t from, std::uint64_t size, std::uint32_t lastKind) {
    if (size <= from) return from;
    std::ifstream file(path, std::ios::binary);
    if (!file) return from;
    file.seekg(static_cast<std::streamoff>(from));
    std::vector<std::byte> bytes(static_cast<std::size_t>(size - from));
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (static_cast<std::uint64_t>(file.gcount()) != bytes.size()) return from;
    return from + ValidJournalRecords(bytes, lastKind);
}

}

#endif
