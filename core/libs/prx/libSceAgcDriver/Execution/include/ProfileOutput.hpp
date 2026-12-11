#pragma once
#include "prx/libc/include/HostThread.hpp"
#include "prx/libc/include/LogFile.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace AgcDriver {

class ProfileOutput {
public:
    explicit ProfileOutput(std::function<void(std::string_view)> writer, std::size_t capacity = 4 * 1024 * 1024) : writer(std::move(writer)), capacity(capacity) {
        if (!this->writer || capacity == 0) throw std::invalid_argument("invalid profile output writer or capacity");
        worker = Libc::StartHostThread([this] { run(); });
    }

    ~ProfileOutput() {
        Stop();
    }

    void Stop() {
        std::lock_guard stopLock(stopMutex);
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        changed.notify_one();
        if (worker.joinable()) worker.join();
    }

    bool Write(std::string text) {
        {
            std::lock_guard lock(mutex);
            if (failure) std::rethrow_exception(failure);
            if (stopping) return false;
            if (text.empty()) return true;
            if (text.size() > capacity - bytes) {
                ++dropped;
                changed.notify_one();
                return false;
            }
            const auto size = text.size();
            pending.push_back(std::move(text));
            bytes += size;
        }
        changed.notify_one();
        return true;
    }

    void Print(const char* text) { Print("%s", text); }

    template<typename... TArgs>
    void Print(const char* format, TArgs... args) {
        std::array<char, 2048> local{};
        const auto size = std::snprintf(local.data(), local.size(), format, args...);
        if (size < 0) throw std::runtime_error("profile output formatting failed");
        if (static_cast<std::size_t>(size) < local.size()) {
            Write(std::string(local.data(), size));
        } else if (static_cast<std::size_t>(size) > capacity) {
            std::lock_guard lock(mutex);
            if (failure) std::rethrow_exception(failure);
            if (stopping) return;
            ++dropped;
            changed.notify_one();
        } else {
            std::vector<char> text(static_cast<std::size_t>(size) + 1);
            if (std::snprintf(text.data(), text.size(), format, args...) != size) throw std::runtime_error("profile output formatting changed");
            Write(std::string(text.data(), size));
        }
    }

    void Flush() {
        std::unique_lock lock(mutex);
        idle.wait(lock, [&] { return failure || (pending.empty() && !writing && dropped == 0); });
        if (failure) std::rethrow_exception(failure);
    }

private:
    void run() noexcept {
        try {
            for (;;) {
                std::string batch;
                std::size_t consumed = 0;
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock, [&] { return stopping || !pending.empty() || dropped != 0; });
                    if (stopping && pending.empty() && dropped == 0) return;
                    while (!pending.empty() && (batch.empty() || batch.size() + pending.front().size() <= 65536)) {
                        consumed += pending.front().size();
                        batch += pending.front();
                        pending.pop_front();
                    }
                    if (dropped != 0) {
                        batch += "[profile-output] dropped " + std::to_string(dropped) + " chunks because the diagnostic writer fell behind\n";
                        dropped = 0;
                    }
                    writing = true;
                }
                writer(batch);
                {
                    std::lock_guard lock(mutex);
                    bytes -= consumed;
                    writing = false;
                }
                idle.notify_all();
            }
        } catch (...) {
            {
                std::lock_guard lock(mutex);
                failure = std::current_exception();
                writing = false;
            }
            idle.notify_all();
        }
    }

    std::function<void(std::string_view)> writer;
    const std::size_t capacity;
    std::mutex stopMutex;
    std::mutex mutex;
    std::condition_variable changed;
    std::condition_variable idle;
    std::deque<std::string> pending;
    std::size_t bytes = 0;
    std::size_t dropped = 0;
    bool writing = false;
    bool stopping = false;
    std::exception_ptr failure;
    std::thread worker;
};

inline void AppendProfileJsonString(std::string& out, std::string_view text) {
    out += '"';
    for (const char character : text) {
        const auto byte = static_cast<unsigned char>(character);
        if (character == '"' || character == '\\') {
            out += '\\';
            out += character;
        } else if (character == '\n') {
            out += "\\n";
        } else if (character == '\t') {
            out += "\\t";
        } else if (byte < 0x20 || byte == 0x7f) {
            std::array<char, 8> escaped{};
            std::snprintf(escaped.data(), escaped.size(), "\\u%04x", static_cast<unsigned>(byte));
            out += escaped.data();
        } else {
            out += character;
        }
    }
    out += '"';
}

inline bool IsProfileJsonNumber(std::string_view token) {
    const auto digit = [&](std::size_t at) { return at < token.size() && token[at] >= '0' && token[at] <= '9'; };
    std::size_t at = 0;
    if (at < token.size() && token[at] == '-') ++at;
    if (!digit(at)) return false;
    if (token[at] == '0') ++at;
    else while (digit(at)) ++at;
    if (at < token.size() && token[at] == '.') {
        if (!digit(++at)) return false;
        while (digit(at)) ++at;
    }
    if (at < token.size() && (token[at] == 'e' || token[at] == 'E')) {
        ++at;
        if (at < token.size() && (token[at] == '+' || token[at] == '-')) ++at;
        if (!digit(at)) return false;
        while (digit(at)) ++at;
    }
    return at == token.size();
}

inline bool ParseProfileFormat(std::string_view format, std::vector<std::string>& specs) {
    for (std::size_t at = 0; at < format.size(); ++at) {
        if (format[at] != '%') continue;
        if (at + 1 < format.size() && format[at + 1] == '%') {
            ++at;
            continue;
        }
        const auto end = format.find_first_not_of("-+ #'0123456789.hljztLq", at + 1);
        if (end == std::string_view::npos || format[end] == '*') return false;
        specs.emplace_back(format.substr(at, end - at + 1));
        at = end;
    }
    return true;
}

template<typename... TArgs>
std::string FormatProfileText(const char* format, TArgs... args) {
    const auto size = std::snprintf(nullptr, 0, format, args...);
    if (size < 0) throw std::runtime_error("profile record formatting failed");
    std::vector<char> text(static_cast<std::size_t>(size) + 1);
    if (std::snprintf(text.data(), text.size(), format, args...) != size) throw std::runtime_error("profile record formatting changed");
    return std::string(text.data(), static_cast<std::size_t>(size));
}

template<typename TValue>
void AppendProfileValue(std::string& out, const std::string& spec, TValue value) {
    const auto text = FormatProfileText(spec.c_str(), value);
    const auto first = text.find_first_not_of(' ');
    const auto token = first == std::string::npos ? std::string_view{} : std::string_view(text).substr(first, text.find_last_not_of(' ') - first + 1);
    if (std::string_view("diufFeEgG").find(spec.back()) != std::string_view::npos && IsProfileJsonNumber(token)) out += token;
    else AppendProfileJsonString(out, text);
}

inline std::string_view ProfileTag(std::string_view text) {
    if (text.empty() || text.front() != '[') return {};
    const auto end = text.find(']');
    if (end == std::string_view::npos || end > 48) return {};
    const auto tag = text.substr(1, end - 1);
    return tag.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string_view::npos ? tag : std::string_view{};
}

class ProfileRecords {
public:
    static constexpr std::size_t FormatLimit = 4096;

    explicit ProfileRecords(std::function<void(std::string_view)> writer, std::size_t capacity = 4 * 1024 * 1024) : start(std::chrono::steady_clock::now()), output(std::move(writer), capacity) {}

    void Stop() { output.Stop(); }

    void Flush() { output.Flush(); }

    void Record(const char* text) {
        std::string format;
        for (const char* at = text; *at != '\0'; ++at) {
            format += *at;
            if (*at == '%') format += '%';
        }
        add(format, {}, text, true);
    }

    template<typename... TArgs>
    void Record(const char* format, TArgs... args) {
        auto text = FormatProfileText(format, args...);
        std::vector<std::string> specs;
        std::string values;
        const bool structured = ParseProfileFormat(format, specs) && specs.size() == sizeof...(TArgs);
        if (structured) {
            std::size_t index = 0;
            const auto append = [&](auto value) {
                if (index != 0) values += ',';
                AppendProfileValue(values, specs[index++], value);
            };
            (append(args), ...);
        }
        add(format, std::move(values), std::move(text), structured);
    }

private:
    struct Line {
        std::string format;
        std::string values;
        std::string text;
        bool structured = true;
    };

    void add(std::string_view format, std::string values, std::string_view text, bool structured) {
        std::lock_guard lock(mutex);
        const auto thread = std::this_thread::get_id();
        auto& line = lines[thread];
        line.format += format;
        if (!values.empty()) {
            if (!line.values.empty()) line.values += ',';
            line.values += values;
        }
        line.text += text;
        line.structured = line.structured && structured;
        if (line.text.empty() || line.text.back() != '\n') return;
        std::string record;
        if (!begun) {
            record += "{\"profile\":\"aps5\",\"schema\":1}\n";
            begun = true;
        }
        auto known = formats.find(line.format);
        if (known == formats.end() && formats.size() < FormatLimit) {
            known = formats.emplace(line.format, formats.size()).first;
            record += "{\"f\":" + std::to_string(known->second) + ",\"format\":";
            AppendProfileJsonString(record, known->first);
            record += "}\n";
        }
        std::array<char, 48> head{};
        std::snprintf(head.data(), head.size(), "{\"t\":%.3f,\"tag\":", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        record += head.data();
        AppendProfileJsonString(record, ProfileTag(line.text));
        if (known != formats.end()) {
            record += ",\"f\":" + std::to_string(known->second);
        } else {
            record += ",\"format\":";
            AppendProfileJsonString(record, line.format);
        }
        record += line.structured ? ",\"v\":[" + line.values + "]" : std::string(",\"v\":null");
        record += ",\"text\":";
        AppendProfileJsonString(record, std::string_view(line.text).substr(0, line.text.size() - 1));
        record += "}\n";
        lines.erase(thread);
        output.Write(std::move(record));
    }

    const std::chrono::steady_clock::time_point start;
    std::mutex mutex;
    std::unordered_map<std::thread::id, Line> lines;
    std::unordered_map<std::string, std::size_t> formats;
    bool begun = false;
    ProfileOutput output;
};

inline std::atomic<ProfileOutput*> createdProfileOutput{nullptr};
inline std::atomic<ProfileRecords*> createdProfileRecords{nullptr};

inline ProfileOutput& ProfileOutput_nid_no_patch() {
    static ProfileOutput output([](std::string_view text) {
        if (!log_file::LogFileWriteStreamWhole_nid_no_patch(stderr, text.data(), text.size())) throw std::runtime_error("profile output write failed");
    });
    createdProfileOutput.store(&output, std::memory_order_release);
    return output;
}

using ProfileRecordWriterFactory = std::function<void(std::string_view)> (*)();
inline std::atomic<ProfileRecordWriterFactory> profileRecordWriterFactory{nullptr};

inline ProfileRecords* ProfileRecords_nid_no_patch() {
    const auto factory = profileRecordWriterFactory.load(std::memory_order_acquire);
    if (factory == nullptr) return nullptr;
    static ProfileRecords records(factory());
    createdProfileRecords.store(&records, std::memory_order_release);
    return &records;
}

inline void StopProfileOutput_nid_no_patch() {
    if (auto* records = createdProfileRecords.load(std::memory_order_acquire)) records->Stop();
    if (auto* output = createdProfileOutput.load(std::memory_order_acquire)) output->Stop();
}

template<typename... TArgs>
void ProfilePrint_nid_no_patch(const char* format, TArgs... args) {
    ProfileOutput_nid_no_patch().Print(format, args...);
    if (auto* records = ProfileRecords_nid_no_patch()) records->Record(format, args...);
}

}
