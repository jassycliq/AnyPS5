#include "prx/libSceAgcDriver/Execution/include/ComputePrewarm.hpp"
#include "prx/libSceAgcDriver/Execution/include/Retranslate.hpp"
#include "prx/libSceAgcDriver/Execution/include/TranslationRecorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TranslationRequestStore.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ComputePrewarmManifest.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

namespace Prewarm = AgcDriver::ComputePrewarm;
namespace Manifest = AgcDriver::Graphics::PrewarmManifest;

struct Options {
    std::optional<std::filesystem::path> cacheDirectory;
    std::vector<std::filesystem::path> environmentFiles;
    std::vector<std::filesystem::path> busyFiles;
    std::vector<std::filesystem::path> busyProcesses;
    std::optional<std::uint64_t> expectVersion;
    std::uint32_t workers = Prewarm::DefaultPrecompileWorkers();
    std::optional<std::uint64_t> reserveMebibytes;
    std::optional<std::uint64_t> untilPresent;
    std::uint32_t importVersions = 2;
    bool import = true;
    bool importOnly = false;
    bool list = false;
    bool json = false;
    bool retranslate = false;
    bool retranslateOnly = false;
    bool noBusyCheck = false;
    std::uint32_t translateWorkers = std::clamp<std::uint32_t>(std::thread::hardware_concurrency(), 1u, 64u);
    std::uint64_t minFreeGigabytes = 20;
    std::optional<std::filesystem::path> store;
    std::optional<std::uint64_t> verifyExisting;
    std::optional<std::filesystem::path> importImages;
    std::optional<std::uint64_t> verifyImages;
    std::vector<std::string> arguments;
};

[[noreturn]] void Usage(const std::string& problem) {
    std::fprintf(stderr, "agc_compute_precompile: %s\nusage: agc_compute_precompile [--cache-dir DIR] [--env-file FILE]... [--busy-file FILE]... [--busy-process EXE]... [--expect-version HEX] [--workers N] [--reserve-mb M] [--until-present N] [--import-versions K] [--no-import] [--import-only] [--list [--json]] [--retranslate | --retranslate-only] [--translate-workers N] [--min-free-gb G] [--store PATH] [--no-busy-check] [--verify-existing N] [--import-images DIR [--verify-images N]]\n", problem.c_str());
    std::exit(2);
}

std::uint64_t Number(std::string_view text, int base, const char* what) {
    std::uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) Usage(std::string(what) + " must be a whole number");
    return value;
}

void SetVariable(const std::string& name, const std::string& value) {
#ifdef _WIN32
    if (_putenv_s(name.c_str(), value.c_str()) != 0) throw std::runtime_error("cannot set " + name);
#else
    if (setenv(name.c_str(), value.c_str(), 1) != 0) throw std::runtime_error("cannot set " + name);
#endif
}

void SetPathVariable(const char* name, const std::filesystem::path& value) {
#ifdef _WIN32
    if (_wputenv_s(std::filesystem::path(name).wstring().c_str(), value.wstring().c_str()) != 0) throw std::runtime_error(std::string("cannot set ") + name);
#else
    if (setenv(name, value.c_str(), 1) != 0) throw std::runtime_error(std::string("cannot set ") + name);
#endif
}

void ApplyEnvironmentFile(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path.string());
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;
        const auto equals = line.find('=', first);
        if (equals == std::string::npos) throw std::runtime_error(path.string() + ": a line is not NAME=VALUE: " + line);
        auto name = line.substr(first, equals - first);
        while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) name.pop_back();
        if (name.empty()) throw std::runtime_error(path.string() + ": a line has no name: " + line);
        SetVariable(name, line.substr(equals + 1));
    }
}

Options Parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) options.arguments.emplace_back(argv[index]);
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        const auto value = [&]() -> std::string_view {
            if (index + 1 >= argc) Usage(std::string(argument) + " needs a value");
            return argv[++index];
        };
        if (argument == "--cache-dir") options.cacheDirectory = std::filesystem::path(value());
        else if (argument == "--env-file") options.environmentFiles.emplace_back(value());
        else if (argument == "--busy-file") options.busyFiles.emplace_back(value());
        else if (argument == "--busy-process") options.busyProcesses.emplace_back(value());
        else if (argument == "--expect-version") options.expectVersion = Number(value(), 16, "--expect-version");
        else if (argument == "--workers") options.workers = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(Number(value(), 10, "--workers"), 1u, 64u));
        else if (argument == "--reserve-mb") options.reserveMebibytes = Number(value(), 10, "--reserve-mb");
        else if (argument == "--until-present") options.untilPresent = Number(value(), 10, "--until-present");
        else if (argument == "--import-versions") options.importVersions = static_cast<std::uint32_t>(std::min<std::uint64_t>(Number(value(), 10, "--import-versions"), 64u));
        else if (argument == "--no-import") options.import = false;
        else if (argument == "--import-only") options.importOnly = true;
        else if (argument == "--list") options.list = true;
        else if (argument == "--json") options.json = true;
        else if (argument == "--retranslate") options.retranslate = true;
        else if (argument == "--no-retranslate") options.retranslate = false;
        else if (argument == "--retranslate-only") options.retranslateOnly = true;
        else if (argument == "--no-busy-check") options.noBusyCheck = true;
        else if (argument == "--translate-workers") options.translateWorkers = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(Number(value(), 10, "--translate-workers"), 1u, 64u));
        else if (argument == "--min-free-gb") options.minFreeGigabytes = Number(value(), 10, "--min-free-gb");
        else if (argument == "--store") options.store = std::filesystem::path(value());
        else if (argument == "--verify-existing") options.verifyExisting = Number(value(), 10, "--verify-existing");
        else if (argument == "--import-images") options.importImages = std::filesystem::path(value());
        else if (argument == "--verify-images") options.verifyImages = Number(value(), 10, "--verify-images");
        else Usage("unknown option " + std::string(argument));
    }
    if (options.verifyImages.has_value() && !options.importImages.has_value()) Usage("--verify-images needs --import-images DIR, the folder of stored shader images");
    if (options.verifyImages.has_value() && options.verifyExisting.has_value()) Usage("--verify-images and --verify-existing are separate runs");
    if ((options.retranslate || options.retranslateOnly || options.importImages.has_value()) && options.busyFiles.empty() && options.busyProcesses.empty() && !options.noBusyCheck) Usage("the translation pass needs --busy-file or --busy-process, so it never runs while the title does (or --no-busy-check)");
    if (options.retranslateOnly && options.list && options.json) Usage("--json lists the pipeline predictions, not the translation pass");
    if (options.json && !options.list) Usage("--json needs --list");
    if (options.importOnly && !options.import) Usage("--import-only and --no-import exclude each other");
    if (options.untilPresent.has_value() && !Manifest::PresentMilestone(*options.untilPresent)) Usage("--until-present must be 1, 10, 100 or a further power of ten, the presents the manifest records");
    if (options.untilPresent.has_value() && options.importOnly) Usage("--until-present needs a precompile, not --import-only");
    return options;
}

std::string Hex(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
    return text;
}

std::vector<std::filesystem::path> EarlierFolders(const std::filesystem::path& root, std::uint64_t current, std::uint32_t newest) {
    struct Folder {
        std::filesystem::path path;
        std::filesystem::file_time_type used;
    };
    std::vector<Folder> folders;
    std::error_code error;
    for (std::filesystem::directory_iterator item(root, error), end; !error && item != end; item.increment(error)) {
        const auto name = item->path().filename().string();
        std::error_code entryError;
        if (name.size() != 16u || name == Hex(current) || name.find_first_not_of("0123456789abcdef") != std::string::npos || !std::filesystem::exists(item->path() / "pipelines.journal", entryError)) continue;
        auto used = std::filesystem::last_write_time(item->path() / "last-used", entryError);
        if (entryError) used = std::filesystem::last_write_time(item->path(), entryError);
        folders.push_back({item->path(), used});
    }
    std::ranges::sort(folders, {}, &Folder::used);
    if (folders.size() > newest) folders.erase(folders.begin(), folders.end() - newest);
    std::vector<std::filesystem::path> paths;
    for (const auto& folder : folders) paths.push_back(folder.path);
    return paths;
}

std::vector<std::filesystem::path> VersionFolders(const std::filesystem::path& root, std::uint64_t current, std::uint32_t newest) {
    struct Folder {
        std::filesystem::path path;
        std::filesystem::file_time_type used;
    };
    std::vector<Folder> folders;
    std::error_code error;
    for (std::filesystem::directory_iterator item(root, error), end; !error && item != end; item.increment(error)) {
        const auto name = item->path().filename().string();
        std::error_code entryError;
        if (name.size() != 16u || name == Hex(current) || name.find_first_not_of("0123456789abcdef") != std::string::npos || !std::filesystem::is_directory(item->path(), entryError)) continue;
        auto used = std::filesystem::last_write_time(item->path() / "last-used", entryError);
        if (entryError) used = std::filesystem::last_write_time(item->path(), entryError);
        folders.push_back({item->path(), used});
    }
    std::ranges::sort(folders, {}, &Folder::used);
    if (folders.size() > newest) folders.erase(folders.begin(), folders.end() - newest);
    std::vector<std::filesystem::path> paths;
    for (const auto& folder : folders) paths.push_back(folder.path);
    return paths;
}

std::string Quoted(const std::string& argument) {
    if (!argument.empty() && argument.find_first_of(" \t\"") == std::string::npos) return argument;
    std::string quoted = "\"";
    std::size_t backslashes = 0;
    for (const char character : argument) {
        if (character == '\\') {
            ++backslashes;
            continue;
        }
        if (character == '"') quoted.append(backslashes * 2u + 1u, '\\');
        else quoted.append(backslashes, '\\');
        backslashes = 0;
        quoted.push_back(character);
    }
    quoted.append(backslashes * 2u, '\\');
    quoted.push_back('"');
    return quoted;
}

// Runs the translation pass in a child process of this executable, at below-normal priority, so
// everything it allocated is gone before the pipelines are built and a translator crash cannot take
// the pipeline phase down. Returns the child's exit status, or -1 when it crashed or did not start.
int RunChild(const char* self, const Options& options, bool importOnly) {
    std::vector<std::string> arguments{self};
    for (const auto& argument : options.arguments) {
        if (argument == "--retranslate" || argument == "--import-only") continue;
        arguments.push_back(argument);
    }
    arguments.emplace_back("--retranslate-only");
    if (importOnly) arguments.emplace_back("--import-only");
    std::fflush(stdout);
    std::fflush(stderr);
#ifdef _WIN32
    std::string command;
    for (const auto& argument : arguments) command += (command.empty() ? "" : " ") + Quoted(argument);
    std::wstring wide(static_cast<std::size_t>(MultiByteToWideChar(CP_UTF8, 0, command.c_str(), -1, nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, command.c_str(), -1, wide.data(), static_cast<int>(wide.size()));
    const HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job != nullptr) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
    }
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(nullptr, wide.data(), nullptr, nullptr, TRUE, BELOW_NORMAL_PRIORITY_CLASS | CREATE_SUSPENDED, nullptr, nullptr, &startup, &process)) {
        if (job != nullptr) CloseHandle(job);
        return -1;
    }
    if (job != nullptr) AssignProcessToJobObject(job, process.hProcess);
    ResumeThread(process.hThread);
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD status = 0;
    GetExitCodeProcess(process.hProcess, &status);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    if (job != nullptr) CloseHandle(job);
    return status <= 4u ? static_cast<int>(status) : -1;
#else
    std::string command = "nice -n 5";
    for (const auto& argument : arguments) command += " '" + argument + "'";
    const auto status = std::system(command.c_str());
    return status >= 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

void PrintImport(const std::filesystem::path& folder, const AgcDriver::Retranslate::ImportSummary& summary, double seconds) {
    if (summary.alreadyImported) {
        std::printf("translation import %s: already imported\n", folder.filename().string().c_str());
        return;
    }
    std::string refused;
    for (const auto& [reason, count] : summary.refused) refused += (refused.empty() ? "" : ", ") + std::to_string(count) + " " + reason;
    static constexpr std::array<const char*, 8> names{"compute", "vertex", "hull", "domain", "geometry", "pixel", "local", "mesh"};
    std::string stages;
    for (std::size_t stage = 0; stage < names.size(); ++stage) {
        if (summary.importedByStage[stage] != 0u) stages += (stages.empty() ? "" : ", ") + std::to_string(summary.importedByStage[stage]) + " " + names[stage];
    }
    std::printf("translation import %s: %llu variant entries, %llu imported (%s), %llu already stored, refused: %s%s%s in %.1f s\n", folder.filename().string().c_str(), static_cast<unsigned long long>(summary.variants), static_cast<unsigned long long>(summary.imported), stages.empty() ? "none" : stages.c_str(), static_cast<unsigned long long>(summary.alreadyStored), refused.empty() ? "none" : refused.c_str(), summary.captured ? "; marked captured" : "", summary.storeFailed ? "; WRITING THE STORE FAILED" : "", seconds);
}

void PrintImageImport(const std::filesystem::path& folder, const AgcDriver::Retranslate::ImageImportSummary& summary, double seconds) {
    static constexpr std::array<const char*, 8> names{"compute", "vertex", "hull", "domain", "geometry", "pixel", "local", "mesh"};
    std::string types;
    for (std::size_t type = 0; type < summary.imagesByType.size(); ++type) {
        if (summary.imagesByType[type] != 0u) types += (types.empty() ? "" : ", ") + std::to_string(summary.imagesByType[type]) + " type " + std::to_string(type);
    }
    std::string stages;
    for (std::size_t stage = 0; stage < names.size(); ++stage) {
        if (summary.importedByStage[stage] != 0u) stages += (stages.empty() ? "" : ", ") + std::to_string(summary.importedByStage[stage]) + " " + names[stage];
    }
    std::printf("image import %s: %llu shader images (%s), %llu other files skipped; %llu images planned requests; %llu requests imported (%s), %llu already stored%s in %.1f s\n", folder.string().c_str(), static_cast<unsigned long long>(summary.images), types.empty() ? "none" : types.c_str(), static_cast<unsigned long long>(summary.otherFiles), static_cast<unsigned long long>(summary.planned), static_cast<unsigned long long>(summary.imported), stages.empty() ? "none" : stages.c_str(), static_cast<unsigned long long>(summary.alreadyStored), summary.storeFailed ? "; WRITING THE STORE FAILED" : "", seconds);
    std::vector<std::pair<std::uint64_t, std::string>> refused;
    for (const auto& [reason, count] : summary.refused) refused.emplace_back(count, reason);
    std::sort(refused.begin(), refused.end(), [](const auto& left, const auto& right) { return left.first != right.first ? left.first > right.first : left.second < right.second; });
    std::uint64_t rest = 0;
    for (std::size_t index = 0; index < refused.size(); ++index) {
        if (index < 12u) std::printf("  not imported: %llu %s\n", static_cast<unsigned long long>(refused[index].first), refused[index].second.c_str());
        else rest += refused[index].first;
    }
    if (rest != 0u) std::printf("  not imported: %llu for %zu other reasons\n", static_cast<unsigned long long>(rest), refused.size() - 12u);
}

int RunTranslationPass(const Options& options, const std::filesystem::path& root, std::uint64_t version, const std::function<std::optional<std::string>()>& busy) {
    namespace Retranslate = AgcDriver::Retranslate;
    const auto store = options.store.value_or(AgcDriver::Graphics::TranslationStore::DefaultPath());
    const bool defaultStore = !options.store.has_value();
    AgcDriver::VulkanDevice device(AgcDriver::VulkanDevice::Retranslate{});
    std::printf("translation pass: device %s, driver %s, store %s\n", device.DeviceName().c_str(), device.DriverInfo().c_str(), store.string().c_str());
    if (options.verifyExisting.has_value()) {
        const auto summary = Retranslate::VerifyExisting(device, store, *options.verifyExisting);
        std::printf("verify: %llu entries compared, %llu identical, %llu differ; %llu plans compared, %llu differ; %llu not translated\n", static_cast<unsigned long long>(summary.compared), static_cast<unsigned long long>(summary.matched), static_cast<unsigned long long>(summary.mismatched), static_cast<unsigned long long>(summary.planCompared), static_cast<unsigned long long>(summary.planMismatched), static_cast<unsigned long long>(summary.failed));
        return summary.mismatched != 0u || summary.planMismatched != 0u || summary.compared == 0u ? 1 : 0;
    }
    if (options.verifyImages.has_value()) {
        const auto images = Retranslate::VerifyImages(device, *options.importImages, store, *options.verifyImages);
        const auto& summary = images.compare;
        std::printf("verify images: %llu images, %llu requests, %llu with title entries; %llu entries compared, %llu identical, %llu differ; %llu plans compared, %llu differ; %llu not translated\n", static_cast<unsigned long long>(images.images), static_cast<unsigned long long>(images.requests), static_cast<unsigned long long>(images.titleEntries), static_cast<unsigned long long>(summary.compared), static_cast<unsigned long long>(summary.matched), static_cast<unsigned long long>(summary.mismatched), static_cast<unsigned long long>(summary.planCompared), static_cast<unsigned long long>(summary.planMismatched), static_cast<unsigned long long>(summary.failed));
        return summary.mismatched != 0u || summary.planMismatched != 0u || summary.compared == 0u ? 1 : 0;
    }
    if (options.import) {
        for (const auto& folder : VersionFolders(root, version, options.importVersions)) {
            if (const auto reason = busy()) {
                std::fprintf(stderr, "agc_compute_precompile: stopped before importing %s: %s\n", folder.filename().string().c_str(), reason->c_str());
                return 3;
            }
            const auto started = std::chrono::steady_clock::now();
            const auto summary = Retranslate::ImportFolder(device, folder, store, defaultStore);
            if (!summary.has_value()) {
                std::printf("translation import %s: not a readable version folder\n", folder.filename().string().c_str());
                continue;
            }
            PrintImport(folder, *summary, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        }
    }
    if (options.importImages.has_value()) {
        if (const auto reason = busy()) {
            std::fprintf(stderr, "agc_compute_precompile: stopped before importing shader images: %s\n", reason->c_str());
            return 3;
        }
        const auto started = std::chrono::steady_clock::now();
        const auto summary = Retranslate::ImportImages(device, *options.importImages, store);
        PrintImageImport(*options.importImages, summary, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        if (summary.storeFailed) return 1;
    }
    if (options.importOnly) return 0;
    Retranslate::PassOptions pass;
    pass.store = store;
    pass.workers = options.translateWorkers;
    if (options.reserveMebibytes.has_value()) pass.reserveBytes = *options.reserveMebibytes << 20u;
    pass.minFreeBytes = options.minFreeGigabytes << 30u;
    pass.list = options.list;
    pass.busy = busy;
    const auto summary = Retranslate::RunPass(device, pass);
    std::string refused;
    for (const auto& [reason, count] : summary.refused) refused += (refused.empty() ? "" : ", ") + std::to_string(count) + " " + reason;
    if (options.list) {
        std::printf("translation pass: %llu requests selected; refused: %s\n", static_cast<unsigned long long>(summary.selected), refused.empty() ? "none" : refused.c_str());
        return summary.selected == 0u ? 4 : 0;
    }
    std::printf("translation pass: %llu requests selected, %llu written (%.1f MiB), %llu already present, %llu plans written, %llu plans withheld, %llu aliases, %llu failed; refused: %s; memory held back %llu times, lowest free %llu MiB; %.1f s\n", static_cast<unsigned long long>(summary.selected), static_cast<unsigned long long>(summary.written), static_cast<double>(summary.bytesWritten) / 1048576.0, static_cast<unsigned long long>(summary.present), static_cast<unsigned long long>(summary.plansWritten), static_cast<unsigned long long>(summary.plansWithheld), static_cast<unsigned long long>(summary.aliases), static_cast<unsigned long long>(summary.failed), refused.empty() ? "none" : refused.c_str(), static_cast<unsigned long long>(summary.memoryHeld), static_cast<unsigned long long>(summary.lowestFreeBytes >> 20u), summary.seconds);
    if (const auto totals = ShaderRecompiler::ShaderDiskCache::Totals(); true) {
        static constexpr std::array<const char*, 8> names{"compute", "vertex", "hull", "domain", "geometry", "pixel", "local", "mesh"};
        std::string times;
        for (std::size_t stage = 0; stage < names.size(); ++stage) {
            if (totals.compiles[stage] != 0u) times += (times.empty() ? "" : ", ") + std::string(names[stage]) + " " + std::to_string(totals.compiles[stage]) + " in " + std::to_string(static_cast<long long>(totals.compileNanoseconds[stage] / 1000000000ull)) + " s";
        }
        std::printf("translation pass: summed translation time %s\n", times.empty() ? "none" : times.c_str());
    }
    if (summary.busy.has_value()) {
        std::fprintf(stderr, "agc_compute_precompile: the translation pass stopped: %s\n", summary.busy->c_str());
        return 3;
    }
    if (summary.stopped.has_value()) {
        std::fprintf(stderr, "agc_compute_precompile: the translation pass stopped: %s\n", summary.stopped->c_str());
        return 1;
    }
    if (summary.selected == 0u) {
        std::printf("translation pass: nothing recorded for this GPU and these settings\n");
        return 4;
    }
    return summary.failed != 0u ? 1 : 0;
}

class BusyCheck {
public:
    BusyCheck(std::vector<std::filesystem::path> files, std::vector<std::filesystem::path> processes) : files(std::move(files)), processes(std::move(processes)) {}

    std::optional<std::string> operator()() {
        std::lock_guard lock(mutex);
        const auto now = std::chrono::steady_clock::now();
        if (!reason.has_value() && (!checked.has_value() || now - *checked >= std::chrono::seconds(1))) {
            reason = Prewarm::BusyReason(files, processes);
            checked = now;
        }
        return reason;
    }

private:
    std::vector<std::filesystem::path> files;
    std::vector<std::filesystem::path> processes;
    std::mutex mutex;
    std::optional<std::chrono::steady_clock::time_point> checked;
    std::optional<std::string> reason;
};

void PrintCounters(const char* what, const Prewarm::Counters& counters) {
    std::printf("%s: %llu predicted, %llu built, %llu already present, %llu refused by specialization ids, %llu by binding shape, %llu by push constants, %llu by classes, %llu failed, memory held back %llu times, most running %llu, lowest free %llu MiB, lowest commit headroom %llu MiB\n", what, static_cast<unsigned long long>(counters.predicted), static_cast<unsigned long long>(counters.built), static_cast<unsigned long long>(counters.present), static_cast<unsigned long long>(counters.refusedIds), static_cast<unsigned long long>(counters.refusedShape), static_cast<unsigned long long>(counters.refusedPush), static_cast<unsigned long long>(counters.refusedClasses), static_cast<unsigned long long>(counters.failed), static_cast<unsigned long long>(counters.memoryHeld), static_cast<unsigned long long>(counters.peakRunning), static_cast<unsigned long long>(counters.lowestFreeBytes >> 20u), static_cast<unsigned long long>(counters.lowestCommitBytes >> 20u));
}

int Run(const char* self, const Options& options) {
    AgcDriver::TranslationRecorder::Disable();
    const auto busy = [check = std::make_shared<BusyCheck>(options.busyFiles, options.busyProcesses)] { return (*check)(); };
    if (const auto reason = busy()) {
        std::fprintf(stderr, "agc_compute_precompile: not starting: %s\n", reason->c_str());
        return 3;
    }
    for (const auto& file : options.environmentFiles) ApplyEnvironmentFile(file);
    SetVariable("ANYPS5_NO_SHADER_CACHE", "0");
    if (options.cacheDirectory.has_value()) SetPathVariable("ANYPS5_SHADER_CACHE_DIR", *options.cacheDirectory);
    const auto root = ShaderRecompiler::ShaderCacheDirectory();
    if (root.empty()) throw std::runtime_error("the shader cache directory is not set");
    const auto version = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    std::printf("shader cache %s, source version %s\n", root.string().c_str(), Hex(version).c_str());
    if (options.expectVersion.has_value() && *options.expectVersion != version) {
        std::fprintf(stderr, "agc_compute_precompile: this build and environment give source version %s, not %s; run it with the title's settings (--env-file)\n", Hex(version).c_str(), Hex(*options.expectVersion).c_str());
        return 4;
    }
    int status = 0;
    if (options.retranslateOnly || options.verifyExisting.has_value() || options.importImages.has_value()) {
        status = RunTranslationPass(options, root, version, busy);
        ShaderRecompiler::ShaderDiskCache::Flush();
        ShaderRecompiler::ShaderDiskCache::Shutdown();
        return status;
    }
    if (options.retranslate) {
        const auto child = RunChild(self, options, options.importOnly);
        if (child == 3) return 3;
        if (child == 4) std::printf("translation pass: nothing to translate for this GPU and these settings\n");
        else if (child != 0) {
            std::fprintf(stderr, "agc_compute_precompile: the translation pass %s\n", child < 0 ? "crashed" : "had failures");
            status = 1;
        }
        if (options.importOnly) return status;
    }
    {
        AgcDriver::VulkanDevice device(AgcDriver::VulkanDevice::Precompile{});
        std::printf("device %s, driver %s\n", device.DeviceName().c_str(), device.DriverInfo().c_str());
        if (options.import) {
            const auto target32 = device.ComputeTarget(32u);
            const auto target64 = device.ComputeTarget(64u);
            for (const auto& folder : EarlierFolders(root, version, options.importVersions)) {
                if (const auto reason = busy()) {
                    std::fprintf(stderr, "agc_compute_precompile: stopped before importing %s: %s\n", folder.filename().string().c_str(), reason->c_str());
                    status = 3;
                    break;
                }
                const auto started = std::chrono::steady_clock::now();
                const auto summary = Prewarm::ImportVersionFolder(folder, Manifest::DefaultPath(), &target32, &target64);
                if (!summary.has_value()) {
                    std::printf("import %s: no readable journal of this build's format\n", folder.filename().string().c_str());
                    continue;
                }
                if (summary->inManifest) {
                    std::printf("import %s: %llu journaled compute pipelines, already in the manifest, in %.1f s\n", folder.filename().string().c_str(), static_cast<unsigned long long>(summary->journalPipelines), std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
                    continue;
                }
                std::printf("import %s: %llu journaled compute pipelines, %llu linked, %llu pipeline records, %llu program requests, %llu programs not rebuilt (%llu specialized and %llu compute variant entries), %llu versions used later kept newer, in %.1f s\n", folder.filename().string().c_str(), static_cast<unsigned long long>(summary->journalPipelines), static_cast<unsigned long long>(summary->linkedPipelines), static_cast<unsigned long long>(summary->pipelineRecords), static_cast<unsigned long long>(summary->programRecords), static_cast<unsigned long long>(summary->programsUnparsed), static_cast<unsigned long long>(summary->specializedEntries), static_cast<unsigned long long>(summary->variantEntries), static_cast<unsigned long long>(summary->laterVersions), std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
            }
        }
        if (!options.importOnly && status == 0) {
            Prewarm::PrecompileOptions precompile;
            precompile.workers = options.workers;
            precompile.listOnly = options.list;
            precompile.untilPresent = options.untilPresent;
            precompile.busy = busy;
            if (options.reserveMebibytes.has_value()) precompile.reserveBytes = *options.reserveMebibytes << 20u;
            const auto started = std::chrono::steady_clock::now();
            const auto summary = Prewarm::Precompile(device, precompile);
            if (!options.json && options.untilPresent.has_value()) {
                if (!summary.stop.has_value()) std::printf("until present %llu: the manifest holds no earlier source version\n", static_cast<unsigned long long>(*options.untilPresent));
                else if (summary.stop->sequence.has_value()) std::printf("until present %llu: source version %s had first used its pipelines up to sequence %llu by then; %llu predicted pipelines left out\n", static_cast<unsigned long long>(*options.untilPresent), Hex(summary.stop->sourceVersion).c_str(), static_cast<unsigned long long>(*summary.stop->sequence), static_cast<unsigned long long>(summary.leftOut));
                else std::printf("until present %llu: source version %s recorded no such present, so all of its pipelines are kept; %llu predicted pipelines of other versions left out\n", static_cast<unsigned long long>(*options.untilPresent), Hex(summary.stop->sourceVersion).c_str(), static_cast<unsigned long long>(summary.leftOut));
            }
            if (options.json) {
                std::printf("{\"sourceVersion\":\"%s\",\"programs\":%llu,\"predictions\":%llu,\"leftOut\":%llu}\n", Hex(version).c_str(), static_cast<unsigned long long>(summary.programs), static_cast<unsigned long long>(summary.predictions), static_cast<unsigned long long>(summary.leftOut));
            } else if (options.list) {
                std::printf("%llu programs with a request predict %llu compute pipelines\n", static_cast<unsigned long long>(summary.programs), static_cast<unsigned long long>(summary.predictions));
            } else {
                std::printf("%llu programs prepared, %llu failed, %llu made for another target; %.1f s\n", static_cast<unsigned long long>(summary.programsPrepared), static_cast<unsigned long long>(summary.programsFailed), static_cast<unsigned long long>(summary.programsOtherTarget), std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
                PrintCounters("pipelines", summary.counters);
                if (const auto binaries = device.PipelineBinaryTotals()) std::printf("pipeline binaries: %llu made from stored binaries, %llu appended (%.1f MiB), %llu not stored, %llu left to the pipeline cache, %llu write failures; %llu pipelines, %.1f MiB in the pack\n", static_cast<unsigned long long>(binaries->hits), static_cast<unsigned long long>(binaries->appended), static_cast<double>(binaries->appendedBytes) / 1048576.0, static_cast<unsigned long long>(binaries->unstored), static_cast<unsigned long long>(binaries->cached), static_cast<unsigned long long>(binaries->writeFailures), static_cast<unsigned long long>(binaries->records), static_cast<double>(binaries->packBytes) / 1048576.0);
                if (summary.programsFailed != 0u || summary.counters.failed != 0u) status = 1;
            }
            if (summary.busy.has_value()) {
                std::fprintf(stderr, "agc_compute_precompile: stopped: %s; %llu predicted pipelines built\n", summary.busy->c_str(), static_cast<unsigned long long>(summary.counters.built));
                status = 3;
            }
        }
    }
    ShaderRecompiler::ShaderDiskCache::Flush();
    ShaderRecompiler::ShaderDiskCache::Shutdown();
    Prewarm::Flush();
    return status;
}

}

int main(int argc, char** argv) {
    int status = 1;
    try {
        status = Run(argv[0], Parse(argc, argv));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_compute_precompile: %s\n", error.what());
    }
    try {
        Prewarm::StopDiagnosticOutput();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_compute_precompile: %s\n", error.what());
        if (status == 0) status = 1;
    }
    return status;
}
