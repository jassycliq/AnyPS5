#include "RecordedDispatches.hpp"
#include "JsonText.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <map>
#include <stdexcept>

namespace AgcDriver {

namespace {

using Registers = std::unordered_map<std::uint32_t, std::uint32_t>;

namespace Register {

constexpr std::uint32_t FirstGroup = 0x204;
constexpr std::uint32_t GroupThreads = 0x207;
constexpr std::uint32_t Program = 0x20c;
constexpr std::uint32_t Resources = 0x212;
constexpr std::uint32_t Scratch = 0x218;
constexpr std::uint32_t MoreResources = 0x228;
constexpr std::uint32_t UserData = 0x240;
constexpr std::uint32_t BorderColors = 0x380;

}

namespace Initiator {

constexpr std::uint32_t PartialGroups = 0x2;
constexpr std::uint32_t FromFirstGroup = 0x4;
constexpr std::uint32_t CountsThreads = 0x20;
constexpr std::uint32_t Wave32 = 0x8000;

}

constexpr std::uint32_t LocalShareUnit = 512;
constexpr std::uint32_t ScratchUnit = 1024;
constexpr std::uint32_t VectorRegisterUnit = 4;
constexpr std::uint32_t SharedRegisterUnit = 8;

struct Queue {
    Registers shader;
    Registers userConfig;
};

void apply(Registers& registers, const JsonValue& changes) {
    for (const auto& change : changes.Items()) {
        const auto offset = static_cast<std::uint32_t>(change.Items().at(0).Number());
        const auto& value = change.Items().at(1);
        if (value.Null()) registers.erase(offset);
        else registers.insert_or_assign(offset, static_cast<std::uint32_t>(value.Number()));
    }
}

std::uint32_t valueOf(const Registers& registers, std::uint32_t offset) {
    const auto found = registers.find(offset);
    return found == registers.end() ? 0u : found->second;
}

std::uint32_t bits(std::uint32_t value, std::uint32_t first, std::uint32_t count) {
    return (value >> first) & ((1u << count) - 1u);
}

std::uint64_t pageAddress(const Registers& registers, std::uint32_t offset) {
    return (static_cast<std::uint64_t>(valueOf(registers, offset)) << 8u) | (static_cast<std::uint64_t>(valueOf(registers, offset + 1u) & 0xffu) << 40u);
}

ShaderReference::ComputeDispatch dispatchOf(const Queue& queue, std::uint32_t initiator, const std::array<std::uint32_t, 3>& amounts) {
    const auto first = valueOf(queue.shader, Register::Resources);
    const auto second = valueOf(queue.shader, Register::Resources + 1u);
    ShaderReference::ComputeDispatch dispatch;
    dispatch.programAddress = pageAddress(queue.shader, Register::Program);
    dispatch.waveSize = (initiator & Initiator::Wave32) != 0 ? 32u : 64u;
    dispatch.floatState = {static_cast<std::uint8_t>(bits(first, 12, 8)), bits(first, 21, 1) != 0, bits(first, 23, 1) != 0, bits(first, 26, 1) != 0};
    for (std::uint32_t axis = 0; axis < 3; ++axis) {
        const auto threads = valueOf(queue.shader, Register::GroupThreads + axis);
        const auto full = std::max(bits(threads, 0, 16), 1u);
        const auto start = (initiator & Initiator::FromFirstGroup) != 0 ? 0u : valueOf(queue.shader, Register::FirstGroup + axis);
        auto end = amounts[axis];
        if ((initiator & Initiator::CountsThreads) != 0) {
            dispatch.partialThreads[axis] = end % full;
            end = end / full + (dispatch.partialThreads[axis] != 0 ? 1u : 0u);
        } else if ((initiator & Initiator::PartialGroups) != 0) dispatch.partialThreads[axis] = bits(threads, 16, 16);
        dispatch.groupThreads[axis] = full;
        dispatch.firstGroup[axis] = start;
        dispatch.groupCount[axis] = end > start ? end - start : 0u;
        dispatch.groupIdEnable[axis] = bits(second, 7u + axis, 1) != 0;
    }
    dispatch.groupSizeEnable = bits(second, 10, 1) != 0;
    dispatch.threadIdComponents = bits(second, 11, 2) + 1u;
    dispatch.localShareBytes = bits(second, 15, 9) * LocalShareUnit;
    if (bits(second, 0, 1) != 0) dispatch.scratchBytesPerThread = bits(valueOf(queue.shader, Register::Scratch), 12, 13) * ScratchUnit / dispatch.waveSize;
    dispatch.firstSharedVectorRegister = (bits(first, 0, 6) + 1u) * VectorRegisterUnit;
    dispatch.sharedVectorRegisters = bits(valueOf(queue.shader, Register::MoreResources), 0, 4) * SharedRegisterUnit;
    for (std::uint32_t index = 0; index < bits(second, 1, 5); ++index) dispatch.userData.push_back(valueOf(queue.shader, Register::UserData + index));
    dispatch.borderColorTable = pageAddress(queue.userConfig, Register::BorderColors);
    return dispatch;
}

}

RecordedDispatches::RecordedDispatches(const std::filesystem::path& packets, const PassRecord& record) {
    std::ifstream file(packets);
    if (!file.is_open()) throw std::runtime_error("cannot open " + packets.string());
    std::map<std::string, Queue> queues;
    std::size_t number = 0;
    for (std::string line; std::getline(file, line);) {
        ++number;
        try {
            const auto packet = JsonValue::Parse(line);
            const auto& id = packet.At("pass").Text();
            auto& queue = queues[id.substr(0, id.find('.'))];
            apply(queue.shader, packet.At("shader"));
            apply(queue.userConfig, packet.At("user_config"));
            const auto* const pass = record.Find(id);
            if (pass == nullptr || pass->kind != "dispatch" || !pass->groups) continue;
            dispatches.insert_or_assign(id, dispatchOf(queue, static_cast<std::uint32_t>(packet.At("words").Items().back().Number()), *pass->groups));
        } catch (const std::exception& error) {
            throw std::runtime_error(packets.string() + " line " + std::to_string(number) + ": " + error.what());
        }
    }
}

const ShaderReference::ComputeDispatch* RecordedDispatches::Of(const std::string& pass) const {
    const auto found = dispatches.find(pass);
    return found == dispatches.end() ? nullptr : &found->second;
}

}
