#ifndef CORE_SHADER_REFERENCE_SRC_IMAGEACCESS_HPP
#define CORE_SHADER_REFERENCE_SRC_IMAGEACCESS_HPP

#include "Execution.hpp"
#include "ImageView.hpp"
#include <cstdint>
#include <string>

namespace ShaderReference {

enum class AddressShape : std::uint8_t { Line, Plane, Volume, Cube, LineArray, PlaneArray, PlaneSamples, PlaneSamplesArray };

class ImageAccess {
public:
    ImageAccess(Context& context, const Instruction& instruction);

    template <typename Function> void ForLanes(Function function) const {
        const auto exec = context.wave.Exec();
        for (std::uint32_t lane = 0; lane < context.wave.lanes; ++lane) {
            if (((exec >> lane) & 1u) != 0) function(lane);
        }
    }

    [[nodiscard]] std::uint32_t AddressWord(std::uint32_t lane, std::uint32_t index) const;
    [[nodiscard]] std::uint32_t AddressPart(std::uint32_t lane, std::uint32_t firstWord, std::uint32_t index, bool shortParts) const;
    [[nodiscard]] std::uint32_t Coordinates() const;
    [[nodiscard]] bool Is(AddressShape shape) const { return addressShape == shape; }
    [[nodiscard]] bool AddressesSlices() const;
    [[nodiscard]] ImageWords ImageRegisters() const;
    [[nodiscard]] SamplerWords SamplerRegisters() const;

    [[nodiscard]] std::uint32_t Data(std::uint32_t lane, std::uint32_t index) const;
    void Write(std::uint32_t lane, std::uint32_t index, std::uint32_t value) const;
    void WriteChannels(std::uint32_t lane, const ElementWords& channels) const;
    [[nodiscard]] ElementWords ReadChannels(std::uint32_t lane) const;

    [[nodiscard]] ElementWords Selected(const ImageView& view, const ElementWords& channels, bool comparison = false) const;
    [[nodiscard]] ElementWords Fetch(const TexelFormat& format, const TexelPlace& place, bool halfResults) const;
    [[nodiscard]] bool Stop(const std::string& reason) const;
    [[nodiscard]] bool Usable(const ImageView& view) const;
    void CountCompressed(const ImageView& view) const;

    Context& context;
    const Instruction& instruction;
    std::uint32_t mask;
    bool half;
    bool shortAddress;
    bool returns;
    bool unnormalized;

private:
    AddressShape addressShape;
    std::uint32_t extraWords;
    std::uint32_t address;
    std::uint32_t data;
};

[[nodiscard]] bool ExecuteTexelAccess(const ImageAccess& access);
[[nodiscard]] bool ExecuteImageSample(const ImageAccess& access);
[[nodiscard]] bool ExecuteRayTest(const ImageAccess& access, std::uint64_t instructionAddress);

}

#endif
