#include "ShaderReference/ComputeInterpreter.hpp"
#include "Execution.hpp"
#include "ImageView.hpp"
#include <algorithm>
#include <deque>
#include <limits>
#include <optional>
#include <unordered_map>

namespace ShaderReference {

namespace {

constexpr std::uint64_t SliceInstructions = 1ull << 14u;
constexpr std::uint32_t SpareVectorRegisters = 16;
constexpr std::uint32_t GroupWaveShift = 6;
constexpr std::uint32_t GroupWaveCopyShift = 20;
constexpr std::uint32_t FirstWaveBit = 1u << 31u;

class Program {
public:
    Program(MemoryPort& memory, ExecutionReport& report) : memory(memory), report(report) {}

    const Operation* At(std::uint64_t address) {
        const auto found = operations.find(address);
        return found != operations.end() ? found->second : decode(address);
    }

    const Operation* After(const Operation& operation) {
        if (operation.following == nullptr) const_cast<Operation&>(operation).following = At(operation.next);
        return operation.following;
    }

private:
    const Operation* decode(std::uint64_t address) {
        std::array<std::uint32_t, MaxInstructionWords> words{};
        std::size_t count = 0;
        const auto faults = report.faultCount;
        const auto recorded = report.faults.size();
        while (count < words.size() && memory.Read(address + count * 4u, &words[count], 4)) ++count;
        report.faultCount = faults;
        report.faults.resize(std::min(report.faults.size(), recorded));
        const auto instruction = DecodeInstruction(std::span(words).first(count), 0);
        if (count == 0 || (instruction && instruction->words > count)) return fail(StopReason::UnreadableProgram, address, "the program is not readable");
        if (!instruction) return fail(StopReason::UndecodableInstruction, address, "no instruction has this encoding");
        Operation operation;
        operation.instruction = *instruction;
        operation.address = address;
        operation.next = address + instruction->words * 4u;
        switch (instruction->encoding) {
        case Encoding::VOP1:
        case Encoding::VOP2:
        case Encoding::VOPC:
        case Encoding::VOP3:
        case Encoding::VOP3P: operation.vector = DecodeVector(*instruction); break;
        default: break;
        }
        storage.push_back(operation);
        operations.emplace(address, &storage.back());
        return &storage.back();
    }

    const Operation* fail(StopReason reason, std::uint64_t address, std::string detail) {
        report.stop = reason;
        report.stopAddress = address;
        report.stopDetail = std::move(detail);
        return nullptr;
    }

    MemoryPort& memory;
    ExecutionReport& report;
    std::deque<Operation> storage;
    std::unordered_map<std::uint64_t, const Operation*> operations;
};

class GroupRunner {
public:
    GroupRunner(const ComputeDispatch& dispatch, GuestMemory& guest, const ExecutionLimits& limits, ExecutionReport& report, RayObserver* rays) : dispatch(dispatch), limits(limits), report(report), rays(rays), memory(guest, report), program(memory, report) {}

    bool Run(const std::array<std::uint32_t, 3>& group, const std::array<std::uint32_t, 3>& threads) {
        start(group, threads);
        const auto last = report.instructions > std::numeric_limits<std::uint64_t>::max() - limits.instructionsPerGroup ? std::numeric_limits<std::uint64_t>::max() : report.instructions + limits.instructionsPerGroup;
        for (auto alive = waves.size(); alive != 0;) {
            alive = 0;
            std::size_t waiting = 0;
            for (auto& wave : waves) {
                if (wave.ended) continue;
                if (!wave.atBarrier && !runSlice(wave)) return false;
                if (wave.ended) continue;
                ++alive;
                if (wave.atBarrier) ++waiting;
            }
            if (waiting == alive) {
                for (auto& wave : waves) wave.atBarrier = false;
            }
            if (alive != 0 && report.instructions >= last) {
                report.stop = StopReason::InstructionLimit;
                report.stopAddress = waves.front().pc;
                report.stopDetail = "the work group did not end within the instruction limit";
                return false;
            }
        }
        return true;
    }

private:
    void start(const std::array<std::uint32_t, 3>& group, const std::array<std::uint32_t, 3>& threads) {
        const auto count = threads[0] * threads[1] * threads[2];
        const auto lanes = dispatch.waveSize;
        const auto waveCount = (count + lanes - 1u) / lanes;
        share.assign(dispatch.localShareBytes, std::byte{0});
        waves.resize(waveCount);
        for (std::uint32_t index = 0; index < waveCount; ++index) {
            auto& wave = waves[index];
            wave = {};
            wave.lanes = lanes;
            wave.index = index;
            wave.pc = dispatch.programAddress;
            wave.mode = dispatch.floatState.modeBits | (dispatch.floatState.dx10Clamp ? ModeBit::Dx10Clamp : 0u) | (dispatch.floatState.ieee ? ModeBit::Ieee : 0u) | (dispatch.floatState.halfOverflowSaturates ? ModeBit::HalfOverflow : 0u);
            wave.vectors.assign(static_cast<std::size_t>(VectorRegisters + SpareVectorRegisters) * MaxLanes, 0u);
            wave.scratch.assign(static_cast<std::size_t>(dispatch.scratchBytesPerThread) * lanes, std::byte{0});
            wave.firstShared = dispatch.firstSharedVectorRegister;
            wave.lastShared = std::min(VectorRegisters, dispatch.firstSharedVectorRegister + dispatch.sharedVectorRegisters);
            setScalars(wave, group, waveCount);
            setThreads(wave, threads, count);
        }
    }

    void setScalars(Wave& wave, const std::array<std::uint32_t, 3>& group, std::uint32_t waveCount) const {
        std::uint32_t next = 0;
        const auto append = [&](std::uint32_t value) {
            if (next < ScalarCode::GeneralRegisters) wave.scalars[next++] = value;
        };
        for (const auto value : dispatch.userData) append(value);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            if (dispatch.groupIdEnable[axis]) append(group[axis]);
        }
        if (dispatch.groupSizeEnable) append(waveCount | (wave.index << GroupWaveShift) | (wave.index << GroupWaveCopyShift) | (wave.index == 0 ? FirstWaveBit : 0u));
    }

    void setThreads(Wave& wave, const std::array<std::uint32_t, 3>& threads, std::uint32_t count) const {
        std::uint64_t exec = 0;
        for (std::uint32_t lane = 0; lane < wave.lanes; ++lane) {
            const auto thread = wave.index * wave.lanes + lane;
            if (thread >= count) break;
            exec |= 1ull << lane;
            const std::array<std::uint32_t, 3> position{thread % threads[0], thread / threads[0] % threads[1], thread / threads[0] / threads[1]};
            for (std::uint32_t axis = 0; axis < std::min(dispatch.threadIdComponents, 3u); ++axis) wave.Vector(axis, lane) = position[axis];
        }
        wave.SetPair(ScalarCode::ExecLow, exec);
    }

    bool execute(Context& context, const Operation& operation) {
        switch (operation.instruction.encoding) {
        case Encoding::SOP1:
        case Encoding::SOP2:
        case Encoding::SOPC:
        case Encoding::SOPK:
        case Encoding::SOPP: return ExecuteScalar(context, operation);
        case Encoding::VOP1:
        case Encoding::VOP2:
        case Encoding::VOPC:
        case Encoding::VOP3:
        case Encoding::VOP3P: return ExecuteVector(context, operation);
        case Encoding::DS: return ExecuteDataShare(context, operation);
        case Encoding::SMEM: return ExecuteScalarMemory(context, operation);
        case Encoding::MUBUF:
        case Encoding::MTBUF: return ExecuteBuffer(context, operation);
        case Encoding::FLAT:
        case Encoding::GLOBAL:
        case Encoding::SCRATCH: return ExecuteFlat(context, operation);
        case Encoding::MIMG: return ExecuteImage(context, operation);
        default: return false;
        }
    }

    bool runSlice(Wave& wave) {
        Context context{wave, memory, share, images, dispatch, report, rays};
        const auto* operation = program.At(wave.pc);
        for (std::uint64_t count = 0; count < SliceInstructions; ++count) {
            if (operation == nullptr) return false;
            memory.At(operation->address);
            wave.pc = operation->next;
            ++report.instructions;
            if (!execute(context, *operation)) {
                report.stop = StopReason::UnsupportedInstruction;
                report.stopAddress = operation->address;
                report.stopDetail = report.stopDetail.empty() ? FormName(operation->instruction) : FormName(operation->instruction) + ": " + report.stopDetail;
                return false;
            }
            if (wave.ended || wave.atBarrier) return true;
            operation = wave.pc == operation->next ? program.After(*operation) : program.At(wave.pc);
        }
        return true;
    }

    const ComputeDispatch& dispatch;
    const ExecutionLimits& limits;
    ExecutionReport& report;
    RayObserver* rays;
    MemoryPort memory;
    Program program;
    std::vector<std::byte> share;
    ImageViews images;
    std::vector<Wave> waves;
};

}

std::string_view NameOf(UnmeasuredRule rule) {
    switch (rule) {
    case UnmeasuredRule::MisalignedLocalAccess: return "misaligned local memory access";
    case UnmeasuredRule::MisalignedLocalAtomic: return "misaligned local memory atomic";
    case UnmeasuredRule::MisalignedGuestAccess: return "misaligned flat or global access";
    case UnmeasuredRule::MisalignedFlatLocalAccess: return "misaligned flat access to local memory or scratch";
    case UnmeasuredRule::MisalignedBufferAccess: return "misaligned raw buffer access";
    case UnmeasuredRule::MisalignedBufferElement: return "misaligned formatted buffer element";
    case UnmeasuredRule::PartialBufferElementRange: return "range of a partly read buffer element";
    case UnmeasuredRule::FlatInstructionOffset: return "offset of a flat instruction";
    case UnmeasuredRule::BlockAlphaInterpolation: return "interpolated single-channel block value";
    case UnmeasuredRule::ThreeChannelStoreOrder: return "channel order of a store to a three-channel image";
    case UnmeasuredRule::SampleIndexPastCount: return "sample index past the sample count";
    case UnmeasuredRule::FilteredLastBits: return "last bits of a filtered sample";
    case UnmeasuredRule::QuadLevel: return "level of a sample from the lanes of its quad";
    case UnmeasuredRule::AnisotropicFootprint: return "footprint of an anisotropic sample";
    case UnmeasuredRule::CubeCornerBlend: return "blend of the three texels at a cube corner";
    case UnmeasuredRule::GatherLevel: return "level of a level-zero gather whose sampler asks for another";
    case UnmeasuredRule::CompareReferenceTie: return "code of a 16-bit comparison reference halfway between two codes";
    case UnmeasuredRule::CompressionKeys: return "texel of a compressed image, whose compression keys are not read";
    case UnmeasuredRule::RayTriangleLastBits: return "last bits of a ray's distance to a triangle";
    case UnmeasuredRule::Count: break;
    }
    return "unknown rule";
}

ExecutionReport RunCompute(const ComputeDispatch& dispatch, GuestMemory& memory, const ExecutionLimits& limits, RayObserver* rays) {
    ExecutionReport report;
    GroupRunner runner(dispatch, memory, limits, report, rays);
    const auto threadsAt = [&](std::size_t axis, std::uint32_t group) {
        const bool last = group + 1u == dispatch.firstGroup[axis] + dispatch.groupCount[axis];
        return last && dispatch.partialThreads[axis] != 0 ? dispatch.partialThreads[axis] : dispatch.groupThreads[axis];
    };
    const auto end = [&](std::size_t axis) { return dispatch.firstGroup[axis] + dispatch.groupCount[axis]; };
    for (auto z = dispatch.firstGroup[2]; z != end(2); ++z) {
        for (auto y = dispatch.firstGroup[1]; y != end(1); ++y) {
            for (auto x = dispatch.firstGroup[0]; x != end(0); ++x) {
                if (!runner.Run({x, y, z}, {threadsAt(0, x), threadsAt(1, y), threadsAt(2, z)})) return report;
            }
        }
    }
    return report;
}

}
