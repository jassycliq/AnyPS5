#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_CAPTURESLOTS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_CAPTURESLOTS_HPP

#include "CaptureSide.hpp"
#include <array>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace AgcDriver {

struct Slot {
    std::string name;
    std::array<SlotSource, 2> sources;
    bool sameThing = true;
};

struct ComparedSlot {
    Slot slot;
    std::array<SlotState, 2> states;
    std::vector<Finding> findings;
};

std::vector<Finding> CompareStates(const Slot& slot, const SlotState& first, const SlotState& second);

class SlotCollector {
public:
    explicit SlotCollector(bool outputs) : outputs(outputs) {}

    void Work(const RecordedWork& first, const RecordedWork& second);
    void Targets(const std::vector<TargetSurface>& first, const std::vector<TargetSurface>& second);
    std::vector<Slot> Take() { return std::move(slots); }

private:
    void add(std::string name, SlotSource first, SlotSource second, bool sameThing = true);
    void addSets(const BindingSet& first, const BindingSet& second);
    void addRegistered(const BindingSet& first, const BindingSet& second);

    bool outputs;
    std::set<std::string> known;
    std::vector<Slot> slots;
};

}

#endif
