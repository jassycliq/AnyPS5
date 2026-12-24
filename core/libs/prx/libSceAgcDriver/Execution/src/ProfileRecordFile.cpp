#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/TraceFile.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <system_error>
#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <sys/stat.h>
#endif

namespace AgcDriver {

namespace {

std::optional<std::filesystem::path> StderrFile() {
#ifdef _WIN32
    const HANDLE handle = ::GetStdHandle(STD_ERROR_HANDLE);
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE || ::GetFileType(handle) != FILE_TYPE_DISK) return std::nullopt;
    std::wstring path(MAX_PATH, L'\0');
    auto length = ::GetFinalPathNameByHandleW(handle, path.data(), static_cast<DWORD>(path.size()), FILE_NAME_NORMALIZED);
    if (length >= path.size()) {
        path.resize(length);
        length = ::GetFinalPathNameByHandleW(handle, path.data(), static_cast<DWORD>(path.size()), FILE_NAME_NORMALIZED);
    }
    if (length == 0 || length >= path.size()) return std::nullopt;
    path.resize(length);
    if (path.starts_with(LR"(\\?\UNC\)")) path.replace(0, 8, LR"(\\)");
    else if (path.starts_with(LR"(\\?\)")) path.erase(0, 4);
    return std::filesystem::path(path);
#elif defined(__linux__)
    struct stat status{};
    if (::fstat(2, &status) != 0 || !S_ISREG(status.st_mode)) return std::nullopt;
    std::error_code error;
    auto path = std::filesystem::read_symlink("/proc/self/fd/2", error);
    if (error) return std::nullopt;
    return path;
#else
    return std::nullopt;
#endif
}

std::string Shown(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}

std::optional<std::filesystem::path> RecordPath() {
    if (auto log = StderrFile()) return log->replace_extension(".profile.jsonl");
    if (std::getenv("APS5_TRACE_DIR") == nullptr) return std::nullopt;
    return TraceFile::Directory() / "aps5-profile.jsonl";
}

std::function<void(std::string_view)> RecordWriter() {
    struct State {
        std::FILE* file = nullptr;
        bool opened = false;
        ~State() {
            if (file != nullptr) std::fclose(file);
        }
    };
    auto state = std::make_shared<State>();
    return [state](std::string_view text) {
        if (!state->opened) {
            state->opened = true;
            const auto path = RecordPath();
            if (!path) {
                ProfileOutput_nid_no_patch().Print("[profile-output] stderr is not a file and APS5_TRACE_DIR is not set, so this run writes no JSON records\n");
                return;
            }
#ifdef _WIN32
            state->file = ::_wfopen(path->c_str(), L"wb");
#else
            state->file = std::fopen(path->c_str(), "wb");
#endif
            ProfileOutput_nid_no_patch().Print(state->file != nullptr ? "[profile-output] JSON records of the profile lines go to %s\n" : "[profile-output] could not open %s, so this run writes no JSON records\n", Shown(*path).c_str());
        }
        if (state->file == nullptr) return;
        if (std::fwrite(text.data(), 1, text.size(), state->file) != text.size() || std::fflush(state->file) != 0) {
            std::fclose(state->file);
            state->file = nullptr;
            ProfileOutput_nid_no_patch().Print("[profile-output] writing JSON records failed, so this run writes no more\n");
        }
    };
}

struct InstallRecordWriter {
    InstallRecordWriter() { profileRecordWriterFactory.store(&RecordWriter, std::memory_order_release); }
} installRecordWriter;

}

}
