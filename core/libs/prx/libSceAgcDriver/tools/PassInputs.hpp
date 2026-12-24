#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSINPUTS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_PASSINPUTS_HPP

#include "JsonText.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace AgcDriver {

struct ElementAccess {
    bool read = false;
    bool written = false;
    bool atomic = false;
};

struct BoundBuffer {
    std::array<std::uint32_t, 4> words{};
    ElementAccess access;
    std::uint32_t readBound = 0;
    std::uint32_t readExtent = 0;
};

struct BoundImage {
    std::array<std::uint32_t, 8> words{};
    ElementAccess access;
};

struct RegisteredImage {
    std::array<std::uint32_t, 8> words{};
    std::uint64_t descriptorAddress = 0;
};

struct HeapTable {
    std::uint64_t base = 0;
    std::uint32_t records = 0;
    std::uint32_t stride = 0;
    std::uint32_t dwords = 0;
};

struct BoundVertices {
    std::array<std::uint32_t, 4> words{};
    std::uint32_t location = 0;
    std::uint32_t fetchIndex = 0;
};

struct BindingSet {
    std::string stage;
    std::vector<BoundBuffer> buffers;
    std::vector<BoundImage> images;
    std::vector<std::array<std::uint32_t, 4>> samplers;
    std::vector<std::string> tables;
    std::vector<HeapTable> heapTables;
    std::vector<RegisteredImage> registered;
    std::vector<BoundVertices> vertices;
    std::vector<std::uint32_t> constants;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> userData;
    ElementAccess raw;
};

struct IndexRange {
    std::uint64_t address = 0;
    std::uint32_t count = 0;
    std::uint32_t size = 0;
};

struct DrawAmounts {
    std::uint32_t count = 0;
    std::uint32_t instances = 0;
    std::uint32_t first = 0;
    std::uint32_t firstInstance = 0;
};

struct IndirectRecords {
    std::uint64_t address = 0;
    std::uint32_t recordBytes = 0;
    std::uint32_t stride = 0;
    std::uint32_t count = 0;
    std::optional<std::uint64_t> countAddress;
};

struct RecordedWork {
    std::string pass;
    std::uint64_t offset = 0;
    std::vector<std::pair<std::string, std::string>> programs;
    std::vector<const BindingSet*> sets;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> walked;
    std::optional<IndexRange> index;
    std::optional<DrawAmounts> draw;
    std::optional<IndirectRecords> indirect;
};

class PassInputs {
public:
    explicit PassInputs(const std::filesystem::path& path);

    const std::vector<RecordedWork>& Work() const { return work; }
    std::span<const RecordedWork> Of(const std::string& pass) const;
    const std::vector<std::array<std::uint32_t, 8>>* Images(const std::string& table) const;

private:
    void read(std::string_view line);

    std::vector<RecordedWork> work;
    std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> byPass;
    std::unordered_map<std::string, BindingSet> sets;
    std::unordered_map<std::string, std::vector<std::array<std::uint32_t, 8>>> imageTables;
};

}

#endif
