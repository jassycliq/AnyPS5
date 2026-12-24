#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_JSONTEXT_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_JSONTEXT_HPP

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace AgcDriver {

class JsonValue {
public:
    static JsonValue Parse(std::string_view text) {
        Reader reader{text};
        auto value = reader.Value(0);
        reader.Blanks();
        if (!reader.text.empty()) throw std::runtime_error("JSON: text after the value");
        return value;
    }

    const JsonValue* Find(std::string_view name) const {
        for (const auto& [key, member] : held<Object>("an object")) {
            if (key == name) return &member;
        }
        return nullptr;
    }

    const JsonValue& At(std::string_view name) const {
        if (const auto* const found = Find(name)) return *found;
        throw std::runtime_error("JSON: no member \"" + std::string(name) + "\"");
    }

    bool Null() const { return std::holds_alternative<std::nullptr_t>(value); }
    bool Truth() const { return held<bool>("a truth value"); }
    std::uint64_t Number() const { return held<std::uint64_t>("a whole number"); }
    const std::string& Text() const { return held<std::string>("a string"); }
    const std::vector<JsonValue>& Items() const { return held<std::vector<JsonValue>>("an array"); }
    const std::vector<std::pair<std::string, JsonValue>>& Members() const { return held<Object>("an object"); }

private:
    using Object = std::vector<std::pair<std::string, JsonValue>>;

    struct Reader {
        static constexpr std::size_t MaxDepth = 32;

        std::string_view text;

        void Blanks() {
            while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n')) text.remove_prefix(1);
        }

        bool Take(std::string_view token) {
            Blanks();
            if (!text.starts_with(token)) return false;
            text.remove_prefix(token.size());
            return true;
        }

        void Expect(std::string_view token) {
            if (!Take(token)) throw std::runtime_error("JSON: expected " + std::string(token) + " at \"" + std::string(text.substr(0, 16)) + "\"");
        }

        std::string String() {
            Expect("\"");
            std::string result;
            for (;;) {
                if (text.empty()) throw std::runtime_error("JSON: a string has no end");
                const auto letter = text.front();
                text.remove_prefix(1);
                if (letter == '"') return result;
                if (letter != '\\') {
                    result += letter;
                    continue;
                }
                if (text.empty() || (text.front() != '"' && text.front() != '\\' && text.front() != '/')) throw std::runtime_error("JSON: unsupported escape in a string");
                result += text.front();
                text.remove_prefix(1);
            }
        }

        JsonValue Number() {
            JsonValue result;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result.value.emplace<std::uint64_t>());
            if (error != std::errc{}) throw std::runtime_error("JSON: expected a value at \"" + std::string(text.substr(0, 16)) + "\"");
            text.remove_prefix(static_cast<std::size_t>(end - text.data()));
            if (!text.empty() && (text.front() == '.' || text.front() == 'e' || text.front() == 'E')) throw std::runtime_error("JSON: a number is not whole");
            return result;
        }

        JsonValue Value(std::size_t depth) {
            if (depth > MaxDepth) throw std::runtime_error("JSON: nested too deeply");
            JsonValue result;
            if (Take("{")) {
                auto& members = result.value.emplace<Object>();
                while (!Take("}")) {
                    if (!members.empty()) Expect(",");
                    Blanks();
                    auto key = String();
                    Expect(":");
                    members.emplace_back(std::move(key), Value(depth + 1));
                }
                return result;
            }
            if (Take("[")) {
                auto& items = result.value.emplace<std::vector<JsonValue>>();
                while (!Take("]")) {
                    if (!items.empty()) Expect(",");
                    items.push_back(Value(depth + 1));
                }
                return result;
            }
            if (Take("null")) return result;
            if (const bool truth = Take("true"); truth || Take("false")) {
                result.value = truth;
                return result;
            }
            if (!text.empty() && text.front() == '"') {
                result.value = String();
                return result;
            }
            return Number();
        }
    };

    template <typename T>
    const T& held(const char* expected) const {
        if (const auto* const found = std::get_if<T>(&value)) return *found;
        throw std::runtime_error(std::string("JSON: a value is not ") + expected);
    }

    std::variant<std::nullptr_t, bool, std::uint64_t, std::string, std::vector<JsonValue>, Object> value = nullptr;
};

}

#endif
