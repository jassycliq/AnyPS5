#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_RECORDEDDISPATCHES_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_RECORDEDDISPATCHES_HPP

#include "PassRecord.hpp"
#include "ShaderReference/ComputeInterpreter.hpp"
#include <filesystem>
#include <string>
#include <unordered_map>

namespace AgcDriver {

class RecordedDispatches {
public:
    RecordedDispatches(const std::filesystem::path& packets, const PassRecord& record);

    const ShaderReference::ComputeDispatch* Of(const std::string& pass) const;

private:
    std::unordered_map<std::string, ShaderReference::ComputeDispatch> dispatches;
};

}

#endif
