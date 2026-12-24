#include "PassInputs.hpp"
#include <fstream>
#include <stdexcept>

namespace AgcDriver {

namespace {

constexpr std::uint64_t ReadElement = 1;
constexpr std::uint64_t WrittenElement = 2;
constexpr std::uint64_t AtomicElement = 4;

std::uint32_t wordOf(const JsonValue& value) {
    const auto number = value.Number();
    if (number > 0xffffffffu) throw std::runtime_error("a word needs more than 32 bits");
    return static_cast<std::uint32_t>(number);
}

template <std::size_t Count>
std::array<std::uint32_t, Count> wordsAt(const std::vector<JsonValue>& items, std::size_t first = 0) {
    std::array<std::uint32_t, Count> words{};
    for (std::size_t word = 0; word < Count; ++word) words[word] = wordOf(items.at(first + word));
    return words;
}

ElementAccess accessOf(const JsonValue& value) {
    const auto flags = value.Number();
    return {(flags & ReadElement) != 0, (flags & WrittenElement) != 0, (flags & AtomicElement) != 0};
}

template <class Visit>
void eachIn(const JsonValue& entry, std::string_view name, const Visit& visit) {
    const auto* const list = entry.Find(name);
    if (list == nullptr) return;
    for (const auto& item : list->Items()) visit(item);
}

BindingSet setIn(const JsonValue& entry) {
    BindingSet set;
    set.stage = entry.At("stage").Text();
    eachIn(entry, "buffers", [&](const JsonValue& item) {
        const auto& values = item.Items();
        set.buffers.push_back({wordsAt<4>(values), accessOf(values.at(4)), wordOf(values.at(5)), wordOf(values.at(6))});
    });
    eachIn(entry, "images", [&](const JsonValue& item) { set.images.push_back({wordsAt<8>(item.Items()), accessOf(item.Items().at(8))}); });
    eachIn(entry, "samplers", [&](const JsonValue& item) { set.samplers.push_back(wordsAt<4>(item.Items())); });
    eachIn(entry, "tables", [&](const JsonValue& item) { set.tables.push_back(item.Text()); });
    eachIn(entry, "heap_tables", [&](const JsonValue& item) {
        const auto& values = item.Items();
        const auto shape = wordsAt<3>(values, 1);
        set.heapTables.push_back({values.at(0).Number(), shape[0], shape[1], shape[2]});
    });
    eachIn(entry, "registered", [&](const JsonValue& item) { set.registered.push_back({wordsAt<8>(item.Items()), item.Items().at(8).Number()}); });
    eachIn(entry, "vertices", [&](const JsonValue& item) {
        const auto& values = item.Items();
        set.vertices.push_back({wordsAt<4>(values), wordOf(values.at(4)), wordOf(values.at(5))});
    });
    eachIn(entry, "constants", [&](const JsonValue& item) { set.constants.push_back(wordOf(item)); });
    eachIn(entry, "user_data", [&](const JsonValue& item) { set.userData.emplace_back(wordOf(item.Items().at(0)), wordOf(item.Items().at(1))); });
    if (const auto* const raw = entry.Find("raw")) set.raw = accessOf(*raw);
    return set;
}

}

PassInputs::PassInputs(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file.is_open()) throw std::runtime_error("pass record: cannot open " + path.string());
    std::size_t number = 0;
    for (std::string line; std::getline(file, line);) {
        ++number;
        try {
            read(line);
        } catch (const std::exception& error) {
            throw std::runtime_error("pass record: " + path.string() + " line " + std::to_string(number) + ": " + error.what());
        }
    }
}

void PassInputs::read(std::string_view line) {
    const auto entry = JsonValue::Parse(line);
    if (const auto* const id = entry.Find("set")) {
        sets.emplace(id->Text(), setIn(entry));
        return;
    }
    if (const auto* const id = entry.Find("table")) {
        auto& images = imageTables[id->Text()];
        eachIn(entry, "images", [&](const JsonValue& item) { images.push_back(wordsAt<8>(item.Items())); });
        return;
    }
    RecordedWork item;
    item.pass = entry.At("pass").Text();
    item.offset = entry.At("offset").Number();
    for (const auto& [stage, hash] : entry.At("programs").Members()) item.programs.emplace_back(stage, hash.Null() ? "unregistered" : hash.Text());
    eachIn(entry, "sets", [&](const JsonValue& id) {
        const auto found = sets.find(id.Text());
        if (found == sets.end()) throw std::runtime_error("the work names a set that no earlier line holds");
        item.sets.push_back(&found->second);
    });
    eachIn(entry, "walked", [&](const JsonValue& range) { item.walked.emplace_back(range.Items().at(0).Number(), range.Items().at(1).Number()); });
    if (const auto* const index = entry.Find("index")) item.index = IndexRange{index->Items().at(0).Number(), wordOf(index->Items().at(1)), wordOf(index->Items().at(2))};
    if (const auto* const draw = entry.Find("draw")) {
        const auto amounts = wordsAt<4>(draw->Items());
        item.draw = DrawAmounts{amounts[0], amounts[1], amounts[2], amounts[3]};
    }
    if (const auto* const indirect = entry.Find("indirect")) {
        const auto& values = indirect->Items();
        const auto shape = wordsAt<3>(values, 1);
        item.indirect = IndirectRecords{values.at(0).Number(), shape[0], shape[1], shape[2], values.size() > 4 ? std::optional(values[4].Number()) : std::nullopt};
    }
    const auto [found, added] = byPass.try_emplace(item.pass, work.size(), 0);
    if (!added && found->second.first + found->second.second != work.size()) throw std::runtime_error("the work of pass " + item.pass + " is not listed in one piece");
    ++found->second.second;
    work.push_back(std::move(item));
}

std::span<const RecordedWork> PassInputs::Of(const std::string& pass) const {
    const auto found = byPass.find(pass);
    if (found == byPass.end()) return {};
    return std::span(work).subspan(found->second.first, found->second.second);
}

const std::vector<std::array<std::uint32_t, 8>>* PassInputs::Images(const std::string& table) const {
    const auto found = imageTables.find(table);
    return found == imageTables.end() ? nullptr : &found->second;
}

}
