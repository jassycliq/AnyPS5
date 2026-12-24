#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_CAPTURECLOCKS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_CAPTURECLOCKS_HPP

#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace AgcDriverTools {

enum class ClockFormat : std::uint8_t { Float32, Float64, Unsigned32, Unsigned64 };

enum class ClockPace : std::uint8_t { Steady, Timed, Uneven };

inline constexpr std::size_t ClockPaces = 3;

struct ClockReading {
    std::uint64_t frame = 0;
    std::uint64_t bits = 0;
    double value = 0;

    bool operator==(const ClockReading&) const = default;
};

struct CaptureClock {
    ClockFormat format = ClockFormat::Float32;
    ClockPace pace = ClockPace::Uneven;
    std::uint64_t address = 0;
    std::uint64_t copies = 0;
    std::uint32_t lag = 0;
    std::uint32_t skipped = 0;
    double rate = 0;
    double steadyError = 0;
    double timedError = 0;
    std::optional<double> before;
    std::vector<ClockReading> readings;
};

struct FrameSignature {
    std::uint64_t frame = 0;
    std::vector<std::pair<float, std::uint64_t>> values;
};

struct CaptureClocks {
    std::vector<double> seconds;
    std::vector<CaptureClock> clocks;
    std::vector<FrameSignature> signatures;
    std::uint64_t changedLines = 0;
    bool guestTime = false;
};

CaptureClocks FindCaptureClocks(const AgcDriver::FrameCaptureReader& reader);

}

#endif
