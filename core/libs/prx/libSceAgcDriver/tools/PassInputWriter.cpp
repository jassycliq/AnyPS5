#include "PassInputWriter.hpp"
#include "CapturedMemory.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace AgcDriver {

namespace {

using ShaderRecompiler::DescriptorRole;

constexpr std::size_t BufferWords = 4;
constexpr std::size_t ImageWords = 8;
constexpr std::size_t SamplerWords = 4;
constexpr std::uint32_t ReadElement = 1;
constexpr std::uint32_t WrittenElement = 2;
constexpr std::uint32_t AtomicElement = 4;

std::string_view nameOf(ShaderRecompiler::ShaderStage stage) {
    switch (stage) {
    case ShaderRecompiler::ShaderStage::Compute: return "compute";
    case ShaderRecompiler::ShaderStage::Vertex: return "vertex";
    case ShaderRecompiler::ShaderStage::TessellationControl: return "hull";
    case ShaderRecompiler::ShaderStage::TessellationEvaluation: return "domain";
    case ShaderRecompiler::ShaderStage::Geometry: return "geometry";
    case ShaderRecompiler::ShaderStage::Fragment: return "pixel";
    case ShaderRecompiler::ShaderStage::Local: return "local";
    case ShaderRecompiler::ShaderStage::Mesh: return "mesh";
    }
    throw std::runtime_error("pass record: unknown shader stage");
}

std::string hexadecimal(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
    return text;
}

class ListText {
public:
    void Add(std::uint64_t value) {
        separate();
        std::array<char, 20> digits{};
        text.append(digits.data(), std::to_chars(digits.data(), digits.data() + digits.size(), value).ptr);
    }

    void Add(std::span<const std::uint32_t> words) {
        for (const auto word : words) Add(word);
    }

    void Add(const ListText& list) {
        separate();
        text += list.Text();
    }

    void AddName(std::string_view name) {
        separate();
        text += '"';
        text += name;
        text += '"';
    }

    bool Empty() const { return text.size() == 1; }
    std::string Text() const { return text + "]"; }

private:
    void separate() {
        if (!Empty()) text += ',';
    }

    std::string text = "[";
};

void appendField(std::string& text, std::string_view name, const ListText& list) {
    if (list.Empty()) return;
    text += ",\"";
    text += name;
    text += "\":" + list.Text();
}

std::uint32_t numberAt(const std::vector<std::uint32_t>& numbers, std::size_t element) {
    return element < numbers.size() ? numbers[element] : 0u;
}

bool flagAt(const ShaderRecompiler::ElementFlags& flags, std::size_t element, bool missing) {
    return element < flags.size() ? flags[element] : missing;
}

std::span<const std::uint32_t> elementAt(const ShaderRecompiler::DescriptorBinding& binding, std::size_t element, std::size_t words) {
    const std::span<const std::uint32_t> descriptor(binding.guestDescriptor);
    if ((element + 1) * words > descriptor.size()) throw std::runtime_error("pass record: a descriptor binding is shorter than its count");
    return descriptor.subspan(element * words, words);
}

ListText bufferElement(const ShaderRecompiler::DescriptorBinding& binding, std::size_t element) {
    ListText list;
    list.Add(elementAt(binding, element, BufferWords));
    list.Add((flagAt(binding.bufferRead, element, false) ? ReadElement : 0u) | (flagAt(binding.bufferWritten, element, true) ? WrittenElement : 0u) | (flagAt(binding.bufferAtomic, element, false) ? AtomicElement : 0u));
    list.Add(numberAt(binding.bufferReadBound, element));
    list.Add(numberAt(binding.bufferReadExtent, element));
    return list;
}

ListText imageElement(const ShaderRecompiler::DescriptorBinding& binding, std::size_t element) {
    ListText list;
    list.Add(elementAt(binding, element, ImageWords));
    const bool written = flagAt(binding.imageWritten, element, false);
    const bool atomic = flagAt(binding.imageAtomic, element, false);
    list.Add((written || atomic ? 0u : ReadElement) | (written ? WrittenElement : 0u) | (atomic ? AtomicElement : 0u));
    return list;
}

ListText userData(const ShaderRecompiler::RecompileResult& program, std::span<const std::uint32_t> data) {
    ListText list;
    const auto count = std::min(program.shaderDataUserWords.size(), data.size());
    for (std::size_t word = 0; word < count; ++word) {
        ListText entry;
        entry.Add(program.shaderDataUserWords[word]);
        entry.Add(data[word]);
        list.Add(entry);
    }
    return list;
}

ListText walkedRanges(std::span<const Graphics::GuestMemorySnapshot> walked) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> runs;
    runs.reserve(walked.size());
    for (const auto& region : walked) {
        if (!region.bytes.empty()) runs.emplace_back(region.address, region.address + region.bytes.size());
    }
    std::ranges::sort(runs);
    ListText list;
    for (std::size_t index = 0; index < runs.size();) {
        const auto first = runs[index].first;
        auto last = runs[index].second;
        for (++index; index < runs.size() && runs[index].first <= last; ++index) last = std::max(last, runs[index].second);
        ListText range;
        range.Add(first);
        range.Add(last - first);
        list.Add(range);
    }
    return list;
}

void appendDraw(std::string& text, const Pm4::DrawParameters& draw) {
    ListText index;
    if (draw.indexed) {
        index.Add(draw.indexAddress);
        index.Add(draw.indexCount);
        index.Add(draw.indexSize);
    }
    appendField(text, "index", index);
    ListText amounts;
    for (const auto value : {draw.indexCount, draw.instanceCount, draw.firstVertex, draw.firstInstance}) amounts.Add(value);
    appendField(text, "draw", amounts);
    if (!draw.indirect) return;
    ListText indirect;
    indirect.Add(draw.indirect->arguments);
    for (const auto value : {draw.indirect->recordBytes, draw.indirect->stride, draw.indirect->count}) indirect.Add(value);
    if (draw.indirect->countIndirect) indirect.Add(draw.indirect->countAddress);
    appendField(text, "indirect", indirect);
}

}

PassInputWriter::PassInputWriter(const std::filesystem::path& path) : file(path, std::ios::trunc) {
    if (!file.is_open()) throw std::runtime_error("pass record: cannot create " + path.string());
}

std::string PassInputWriter::storeOnce(std::string_view kind, std::string_view body) {
    const auto hash = ContentHash(reinterpret_cast<const std::byte*>(body.data()), body.size());
    auto id = hexadecimal(hash);
    if (stored.insert(hash).second) file << "{\"" << kind << "\":\"" << id << '"' << body << "}\n";
    return id;
}

std::string PassInputWriter::tableOf(std::string_view name, std::span<const std::uint32_t> words, std::size_t elementWords) {
    ListText elements;
    for (std::size_t at = 0; at + elementWords <= words.size(); at += elementWords) {
        ListText element;
        element.Add(words.subspan(at, elementWords));
        elements.Add(element);
    }
    std::string body;
    appendField(body, name, elements);
    return storeOnce("table", body);
}

std::string PassInputWriter::setOf(const Graphics::CompiledShader& stage) {
    const auto& program = *stage.program;
    ListText buffers;
    ListText images;
    ListText samplers;
    ListText tables;
    ListText constants;
    std::uint32_t raw = 0;
    std::vector<std::uint32_t> data(program.pushConstants.size() / sizeof(std::uint32_t));
    if (!data.empty()) std::memcpy(data.data(), program.pushConstants.data(), data.size() * sizeof(std::uint32_t));
    for (const auto& binding : program.bindings) {
        switch (binding.role) {
        case DescriptorRole::GuestBuffers:
            for (std::uint32_t element = 0; element < binding.count; ++element) buffers.Add(bufferElement(binding, element));
            break;
        case DescriptorRole::GuestImages:
            for (std::uint32_t element = 0; element < binding.count; ++element) images.Add(imageElement(binding, element));
            break;
        case DescriptorRole::GuestSamplers:
            for (std::uint32_t element = 0; element < binding.count; ++element) {
                ListText sampler;
                sampler.Add(elementAt(binding, element, SamplerWords));
                samplers.Add(sampler);
            }
            break;
        case DescriptorRole::ImageTable:
        case DescriptorRole::ImageStorageTable:
            tables.AddName(tableOf("images", binding.guestDescriptor, ImageWords));
            break;
        case DescriptorRole::SamplerTable:
            tables.AddName(tableOf("samplers", binding.guestDescriptor, SamplerWords));
            break;
        case DescriptorRole::FlattenedSrt:
            constants.Add(binding.guestDescriptor);
            break;
        case DescriptorRole::ShaderData:
            data = binding.guestDescriptor;
            break;
        case DescriptorRole::BdaPagetable:
            raw = program.bdaWrites ? ReadElement | WrittenElement : ReadElement;
            break;
        case DescriptorRole::Gds:
        case DescriptorRole::FaultBuffer:
        case DescriptorRole::ImageTableMap:
            break;
        }
    }
    ListText heapTables;
    for (const auto& table : program.bindlessTables) {
        ListText entry;
        entry.Add(table.base);
        for (const auto value : {table.records, table.stride, table.dwords}) entry.Add(value);
        heapTables.Add(entry);
    }
    ListText registered;
    if (stage.registeredImageViews != nullptr) {
        for (const auto& view : *stage.registeredImageViews) {
            ListText entry;
            entry.Add(view.effective.dwords);
            entry.Add(view.address);
            registered.Add(entry);
        }
    }
    ListText vertices;
    for (const auto& attribute : program.vertexAttributes) {
        ListText entry;
        entry.Add(attribute.resource.fields);
        entry.Add(attribute.location);
        entry.Add(attribute.fetchIndex);
        vertices.Add(entry);
    }
    std::string body = ",\"stage\":\"";
    body += nameOf(stage.stage);
    body += '"';
    appendField(body, "buffers", buffers);
    appendField(body, "images", images);
    appendField(body, "samplers", samplers);
    appendField(body, "tables", tables);
    appendField(body, "heap_tables", heapTables);
    appendField(body, "registered", registered);
    appendField(body, "vertices", vertices);
    appendField(body, "constants", constants);
    appendField(body, "user_data", userData(program, data));
    if (raw != 0) body += ",\"raw\":" + std::to_string(raw);
    return storeOnce("set", body);
}

void PassInputWriter::Write(std::string_view pass, std::size_t offset, const ProgramHashes& programs, const ObservedWork& work) {
    std::string line = "{\"pass\":\"";
    line += pass;
    line += "\",\"offset\":" + std::to_string(offset);
    if (packet != line) {
        packet = line;
        packetLines.clear();
    }
    line += ",\"programs\":{";
    for (const auto& [stage, hash] : programs) {
        line += line.back() == '{' ? "\"" : ",\"";
        line += stage;
        line += hash ? "\":\"" + hexadecimal(*hash) + '"' : std::string("\":null");
    }
    line += '}';
    ListText sets;
    for (const auto& stage : work.stages) {
        if (stage.program != nullptr) sets.AddName(setOf(stage));
    }
    appendField(line, "sets", sets);
    appendField(line, "walked", walkedRanges(work.walked));
    if (work.draw != nullptr) appendDraw(line, *work.draw);
    line += "}\n";
    if (packetLines.insert(ContentHash(reinterpret_cast<const std::byte*>(line.data()), line.size())).second) file << line;
}

void PassInputWriter::Finish() {
    file.flush();
    if (!file.good()) throw std::runtime_error("pass record: cannot write the inputs of the passes");
}

}
