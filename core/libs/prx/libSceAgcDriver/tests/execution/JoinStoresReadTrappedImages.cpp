#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestTextureResource.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureDetiler.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureTiling.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "VulkanTestDevice.hpp"
#include "../WatchedBlock.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#include <io.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace {

using namespace AgcDriver::Graphics;
namespace Memory = AgcDriver::GuestMemory;

#if defined(__linux__) || defined(_WIN32)
constexpr std::size_t Piece = 65536;
constexpr std::size_t Low = std::size_t{16} << 20u;
constexpr std::size_t Bytes = std::size_t{64} << 20u;
constexpr std::size_t ImageOffset = std::size_t{40} << 20u;

class StderrCapture {
public:
    StderrCapture() {
        std::fflush(stderr);
        file = std::tmpfile();
        if (file == nullptr) throw std::runtime_error("cannot open a temporary file for stderr");
        saved = dup(fileno(stderr));
        dup2(fileno(file), fileno(stderr));
    }

    std::string Finish() {
        std::fflush(stderr);
        dup2(saved, fileno(stderr));
        close(saved);
        std::rewind(file);
        std::string text;
        char buffer[4096];
        for (std::size_t read = 0; (read = std::fread(buffer, 1, sizeof(buffer), file)) != 0;) text.append(buffer, read);
        std::fclose(file);
        std::fwrite(text.data(), 1, text.size(), stderr);
        return text;
    }

private:
    std::FILE* file = nullptr;
    int saved = -1;
};

bool Trapped(std::uint64_t address, std::size_t bytes) {
    const auto* pointer = reinterpret_cast<const void*>(address);
    if (!GuestWriteWatch::GuestWriteWatchBeginUntrappedAccess_nid_postfix(pointer, bytes)) return true;
    GuestWriteWatch::GuestWriteWatchEndUntrappedAccess_nid_postfix(pointer, bytes);
    return false;
}

int JoinStoresReadTrappedImages() {
    if (std::getenv("APS5_NO_LABEL_READ_TRAP") != nullptr) {
        std::cout << "skipped, APS5_NO_LABEL_READ_TRAP turns the label read traps off\n";
        return VulkanTestSkipped;
    }
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    auto context = device->graphicsContext();
    if (context.hostImportAlignment == 0) {
        std::cout << "skipped, the device has no host imports\n";
        return VulkanTestSkipped;
    }
    context.hostImportAlignment = Piece;
    context.memoryPolicy.readTrapsOverHostPointerImports = true;
    const auto decided = PrepareImportWatch(context);
    SetImportWatch(context, ImportWatch::Watch);
    struct Restore {
        const Context& context;
        ImportWatch decided;
        ~Restore() { SetImportWatch(context, decided); }
    } restore{context, decided};
    void* block = AllocateWatched(Bytes, Piece);
    if (block == nullptr) {
        std::cout << "skipped, no write watching\n";
        return VulkanTestSkipped;
    }
    std::memset(block, 0x5a, Bytes);
    const auto first = reinterpret_cast<std::uint64_t>(block);
    auto* high = static_cast<std::byte*>(block) + Low;
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(block, Low, true, true, true);
        mutation.Add(high, Bytes - Low, true, true, true);
    }
    SetHostImportWindow(std::uint64_t{8} << 20u);
    TextureDetiler detiler(context);
    context.detiler = &detiler;
    GuestTextureResource resource{};
    resource.baseAddress = first + ImageOffset;
    resource.width = 32;
    resource.height = 32;
    resource.mipCount = 1;
    resource.tileMode = TextureTileMode::kLinear;
    resource.dimension = TextureDimension::k2D;
    resource.format = 56;
    resource.dstSelX = 4;
    resource.dstSelY = 5;
    resource.dstSelZ = 6;
    resource.dstSelW = 7;
    const auto layout = DescribeSurface(resource);
    const auto imageBytes = static_cast<std::size_t>(layout.guestBytes);
    bool importedImage = false;
    bool trappedImage = false;
    bool joined = false;
    bool released = false;
    std::string text;
    {
        const std::lock_guard gpu(Memory::GpuMutex());
        importedImage = HostImportFor(context, resource.baseAddress, imageBytes) != nullptr;
        if (importedImage) {
            auto image = StorageTexture::Create(context, detiler, resource, 0);
            image->MarkDirty();
            StorageTexture::StoreReadbackBeforeLabel("label");
            trappedImage = Trapped(resource.baseAddress, imageBytes);
            if (trappedImage) {
                StderrCapture capture;
                {
                    GuestBufferMemory memory(context);
                    memory.AddReadable(first + Low - (std::size_t{8} << 20u), std::size_t{40} << 20u);
                    memory.Upload(false);
                }
                text = capture.Finish();
                joined = ExistingHostImportFor(context, first, Bytes) != nullptr;
                released = !Trapped(resource.baseAddress, imageBytes) && !image->Dirty();
            }
            StorageTexture::FlushPending(resource.baseAddress, imageBytes, nullptr, "test");
            device->WaitIdle();
        }
        ClearHostImports(context.device);
    }
    {
        GuestAllocations::Mutation mutation;
        mutation.Remove(block);
        mutation.Remove(high);
    }
    SetHostImportWindow(0);
    ReleaseWatched(block, Bytes);
    if (!importedImage) {
        std::cout << "skipped, the image's allocation was not imported\n";
        return VulkanTestSkipped;
    }
    if (!trappedImage) {
        std::cout << "skipped, the label did not trap the image's reads\n";
        return VulkanTestSkipped;
    }
    if (!joined) throw std::runtime_error("a large region across two allocations was copied instead of joined: the join met a label read trap and the trapped image was not stored first");
    if (!released) throw std::runtime_error("the join was made but the trapped image is still trapped or pending");
    char expected[240];
    std::snprintf(expected, sizeof(expected), "join of 0x%llx+0x%llx (64 MiB, for a 40 MiB region) had read traps over it: 1 trapped images, 1 stored and released, 0 held by queued draw reads; then joined", static_cast<unsigned long long>(first), static_cast<unsigned long long>(Bytes));
    if (text.find(expected) == std::string::npos) throw std::runtime_error("the join made after storing the trapped image printed no line saying so");
    std::cout << "a join refused over a label read trap stored the trapped image and was made\n";
    return 0;
}

int SmallJoinAfterLabelStore() {
    if (std::getenv("APS5_NO_LABEL_READ_TRAP") != nullptr) return VulkanTestSkipped;
    constexpr std::size_t SmallLow = std::size_t{128} << 10u;
    constexpr std::size_t SmallBytes = std::size_t{640} << 10u;
    constexpr std::size_t SmallImageOffset = std::size_t{512} << 10u;
    constexpr std::size_t RegionOffset = SmallLow - Piece;
    constexpr std::size_t RegionBytes = std::size_t{128} << 10u;
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    auto context = device->graphicsContext();
    if (context.hostImportAlignment == 0) {
        std::cout << "skipped, the device has no host imports\n";
        return VulkanTestSkipped;
    }
    context.hostImportAlignment = Piece;
    context.memoryPolicy.readTrapsOverHostPointerImports = true;
    const auto decided = PrepareImportWatch(context);
    SetImportWatch(context, ImportWatch::Watch);
    struct Restore {
        const Context& context;
        ImportWatch decided;
        ~Restore() { SetImportWatch(context, decided); }
    } restore{context, decided};
    void* block = AllocateWatched(SmallBytes, Piece);
    if (block == nullptr) {
        std::cout << "skipped, no write watching\n";
        return VulkanTestSkipped;
    }
    std::memset(block, 0x5a, SmallBytes);
    const auto first = reinterpret_cast<std::uint64_t>(block);
    auto* high = static_cast<std::byte*>(block) + SmallLow;
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(block, SmallLow, true, true, true);
        mutation.Add(high, SmallBytes - SmallLow, true, true, true);
    }
    SetHostImportWindow(std::uint64_t{8} << 20u);
    TextureDetiler detiler(context);
    context.detiler = &detiler;
    GuestTextureResource resource{};
    resource.baseAddress = first + SmallImageOffset;
    resource.width = 32;
    resource.height = 32;
    resource.mipCount = 1;
    resource.tileMode = TextureTileMode::kLinear;
    resource.dimension = TextureDimension::k2D;
    resource.format = 56;
    resource.dstSelX = 4;
    resource.dstSelY = 5;
    resource.dstSelZ = 6;
    resource.dstSelW = 7;
    const auto imageBytes = static_cast<std::size_t>(DescribeSurface(resource).guestBytes);
    bool separate = false;
    bool trappedImage = false;
    bool joinedAtFirst = false;
    bool storedAtLabel = false;
    bool joined = false;
    std::string text;
    {
        const std::lock_guard gpu(Memory::GpuMutex());
        const auto* low = HostImportFor(context, first, SmallLow);
        const auto* upper = HostImportFor(context, first + SmallLow, SmallBytes - SmallLow);
        separate = low != nullptr && upper != nullptr && low != upper && ExistingHostImportFor(context, first, SmallBytes) == nullptr;
        if (separate) {
            auto image = StorageTexture::Create(context, detiler, resource, 0);
            image->MarkDirty();
            StorageTexture::StoreReadbackBeforeLabel("label");
            trappedImage = Trapped(resource.baseAddress, imageBytes);
            if (trappedImage) {
                StderrCapture capture;
                const auto upload = [&] {
                    GuestBufferMemory memory(context);
                    memory.AddWritable(first + RegionOffset, RegionBytes);
                    memory.Upload(false);
                };
                upload();
                joinedAtFirst = ExistingHostImportFor(context, first, SmallBytes) != nullptr;
                StorageTexture::StoreReadbackBeforeLabel("label");
                storedAtLabel = !Trapped(resource.baseAddress, imageBytes) && !image->Dirty();
                upload();
                text = capture.Finish();
                joined = ExistingHostImportFor(context, first, SmallBytes) != nullptr;
            }
            StorageTexture::FlushPending(resource.baseAddress, imageBytes, nullptr, "test");
            device->WaitIdle();
        }
        ClearHostImports(context.device);
    }
    {
        GuestAllocations::Mutation mutation;
        mutation.Remove(block);
        mutation.Remove(high);
    }
    SetHostImportWindow(0);
    ReleaseWatched(block, SmallBytes);
    if (!separate) {
        std::cout << "skipped, the two small allocations were not imported apart\n";
        return VulkanTestSkipped;
    }
    if (!trappedImage) {
        std::cout << "skipped, the label did not trap the image's reads\n";
        return VulkanTestSkipped;
    }
    if (joinedAtFirst) throw std::runtime_error("a small join across two imports was made over a label read trap at the first upload");
    if (!storedAtLabel) throw std::runtime_error("the label after a small join refused over a read trap trapped the image again instead of storing it");
    if (!joined) throw std::runtime_error("the upload after the label that stored the image still did not join the two imports");
    char refused[200];
    std::snprintf(refused, sizeof(refused), "host import of 0x%llx+0x%llx refused over read traps on its pages; remembered", static_cast<unsigned long long>(first), static_cast<unsigned long long>(SmallBytes));
    if (text.find(refused) == std::string::npos) throw std::runtime_error("the refused small join printed no line saying it was remembered");
    if (text.find("label stored 1 pending images inside host import runs refused over their read traps") == std::string::npos) throw std::runtime_error("the label that stored the image printed no line saying so");
    std::cout << "a small join across two imports refused over a label read trap was made after the next label stored the image\n";
    return 0;
}
#endif

}

int main() {
    try {
#if defined(__linux__) || defined(_WIN32)
        const auto large = JoinStoresReadTrappedImages();
        const auto small = SmallJoinAfterLabelStore();
        if (large != 0 && large != VulkanTestSkipped) return large;
        if (small != 0 && small != VulkanTestSkipped) return small;
        return large == VulkanTestSkipped && small == VulkanTestSkipped ? VulkanTestSkipped : 0;
#else
        std::cout << "skipped, this platform has no label read traps over host imports\n";
        return 77;
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
