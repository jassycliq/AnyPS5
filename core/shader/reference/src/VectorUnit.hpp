#ifndef CORE_SHADER_REFERENCE_SRC_VECTORUNIT_HPP
#define CORE_SHADER_REFERENCE_SRC_VECTORUNIT_HPP

#include "Execution.hpp"
#include <tuple>
#include <utility>

namespace ShaderReference {

namespace LaneType {

struct U16 { using Word = std::uint32_t; };
struct U32 { using Word = std::uint32_t; };
struct U64 { using Word = std::uint64_t; };
struct I64 { using Word = std::uint64_t; };
struct Bits32 { using Word = std::uint32_t; };
struct F16 { using Word = std::uint32_t; using Format = Half; };
struct F32 { using Word = std::uint32_t; using Format = Single; };
struct F64 { using Word = std::uint64_t; using Format = Double; };

}

template <typename T> using Lanes = std::array<typename T::Word, MaxLanes>;

class VectorUnit {
public:
    VectorUnit(Context& context, const Operation& operation);

    bool Execute();

private:
    bool executeCompare();
    bool executeShort();
    bool executeUnary();
    bool executeLong();
    bool executePacked();
    bool executeRelative();
    bool executeDivide();
    template <typename T> bool divideScale();
    template <typename T> bool divideFuse();
    bool executeByteSums();

    bool compareFloats(std::uint32_t predicate, bool writesExec);
    template <typename T> bool compareFormat(std::uint32_t predicate, bool writesExec);
    template <typename T> bool compareClass(bool writesExec);
    template <typename T, bool Signed> bool compareIntegers(std::uint32_t predicate, bool writesExec);
    bool finishCompare(std::uint64_t result, bool writesExec);

    bool readFirstLane();
    bool readLane();
    bool writeLane();
    bool swap();
    bool conditionalMask();
    bool addWithCarry(bool subtract, bool reversed, bool carryIn);
    bool multiplyAddWide(bool isSigned);
    bool permuteAcrossLanes(bool acrossRows);
    bool countMaskedBits(bool high);
    bool alignWords(bool bytes);
    bool fusedMix(std::uint32_t resultHalf);
    template <typename Function> bool packed(std::uint32_t sources, Function function, bool isFloat);

    void selectLanes();
    [[nodiscard]] std::uint32_t scalarLane(const Operand& operand) const;
    [[nodiscard]] std::uint32_t localDirect() const;
    void loadRaw(std::uint32_t index, Lanes<LaneType::U32>& lanes) const;
    [[nodiscard]] Lanes<LaneType::U32> loadWhole(std::uint32_t index) const;
    template <typename T> [[nodiscard]] Lanes<T> load(std::uint32_t index) const;
    template <typename T> void store(Lanes<T> lanes);
    void storeRaw(const Lanes<LaneType::U32>& lanes);
    template <typename T> [[nodiscard]] Lanes<T> accumulator() const;
    template <typename T> [[nodiscard]] typename T::Word applyModifiers(typename T::Word value, const Operand& operand) const;

    template <typename F> [[nodiscard]] typename F::Word finishFloat(typename F::Word bits) const;

    [[nodiscard]] bool active(std::uint32_t lane) const { return ((mask >> lane) & 1u) != 0; }

    template <typename Out, typename... In, typename Function> bool apply(Function function) { return applyIndexed<Out, In...>(function, std::index_sequence_for<In...>{}); }

    template <typename Out, typename... In, typename Function, std::size_t... Index> bool applyIndexed(Function function, std::index_sequence<Index...>) {
        const std::tuple<Lanes<In>...> sources{load<In>(static_cast<std::uint32_t>(Index))...};
        Lanes<Out> results{};
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            if (active(lane)) results[lane] = function(std::get<Index>(sources)[lane]...);
        }
        store<Out>(results);
        return true;
    }

    Context& context;
    Wave& wave;
    const Operation& operation;
    const VectorOperation& vector;
    std::uint64_t mask;
    std::uint64_t zeroed = 0;
    bool flushesResults = false;
    bool roundsToNearest = false;
    std::array<std::uint8_t, MaxLanes> sourceLanes{};
};

}

#endif
