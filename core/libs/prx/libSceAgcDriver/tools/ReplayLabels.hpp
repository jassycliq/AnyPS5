#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_REPLAYLABELS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_REPLAYLABELS_HPP

#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <optional>
#include <span>

namespace AgcDriver {

class ReplayLabels {
public:
    static constexpr std::size_t History = 16;

    void Clear() {
        labels.clear();
    }

    void Stored(std::span<const StoredLabel> stores, std::uint64_t accepted) {
        for (const auto& store : stores) {
            auto& label = labels[store.address];
            if (label.values.size() == History) label.values.pop_front();
            label.values.push_back(store.value);
            label.accepted = accepted;
            ++label.stores;
            label.replaced.reset();
        }
    }

    std::size_t Restore(std::uint64_t address, std::span<std::byte> recorded, const std::byte* memory, std::uint64_t finished) {
        std::size_t kept = 0;
        for (auto entry = labels.lower_bound(address); entry != labels.end() && entry->first + sizeof(std::uint32_t) <= address + recorded.size(); ++entry) {
            auto& label = entry->second;
            if (label.accepted <= finished) {
                label.replaced.reset();
                continue;
            }
            const auto offset = static_cast<std::size_t>(entry->first - address);
            std::uint32_t restored = 0;
            std::uint32_t current = 0;
            std::memcpy(&restored, recorded.data() + offset, sizeof(restored));
            std::memcpy(&current, memory + offset, sizeof(current));
            if (restored == current || current != label.values.back()) continue;
            if (std::ranges::find(label.values, restored) == label.values.end()) {
                label.replaced = current;
                continue;
            }
            std::memcpy(recorded.data() + offset, &current, sizeof(current));
            ++kept;
        }
        return kept;
    }

    std::uint64_t Stores(std::uint64_t address, std::size_t bytes) const {
        std::uint64_t stores = 0;
        for (auto entry = labels.lower_bound(address); entry != labels.end() && entry->first < address + bytes; ++entry) stores += entry->second.stores;
        return stores;
    }

    std::optional<std::uint64_t> Replaced(std::uint64_t address, std::size_t bytes, std::uint64_t current) const {
        bool replaced = false;
        for (auto entry = labels.lower_bound(address); entry != labels.end() && entry->first < address + bytes; ++entry) {
            if (!entry->second.replaced) continue;
            const auto shift = (entry->first - address) * 8;
            current = (current & ~(0xffffffffull << shift)) | (static_cast<std::uint64_t>(*entry->second.replaced) << shift);
            replaced = true;
        }
        return replaced ? std::optional(current) : std::nullopt;
    }

private:
    struct Label {
        std::deque<std::uint32_t> values;
        std::uint64_t accepted = 0;
        std::uint64_t stores = 0;
        std::optional<std::uint32_t> replaced;
    };

    std::map<std::uint64_t, Label> labels;
};

}

#endif
