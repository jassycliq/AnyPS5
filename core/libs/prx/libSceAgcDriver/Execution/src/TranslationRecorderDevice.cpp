#include "prx/libSceAgcDriver/Execution/include/TranslationRecorder.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "CacheKey.hpp"
#include "RdnaDecoder/RdnaInstructionDecoder.hpp"
#include "ShaderDiskCache.hpp"

namespace AgcDriver::TranslationRecorder {

namespace Store = Graphics::TranslationStore;

Store::TargetRecord DeviceTargetRecord(const VulkanDevice& device, Store::ProcessKind process) {
    Store::TargetRecord target;
    target.vendorId = device.VendorId();
    target.deviceId = device.PhysicalDeviceId();
    target.deviceName = device.DeviceName();
    target.driver = device.DriverInfo();
    target.process = process;
    target.gcn = ShaderRecompiler::GcnGuestShaders() ? 1u : 0u;
    target.layoutVersion = ShaderRecompiler::RecompileCacheKey::LayoutVersion;
    target.sourceVersion = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    target.targetDigests = {Store::TargetDigest(device.Target()), Store::TargetDigest(device.ComputeTarget(32u)), Store::TargetDigest(device.ComputeTarget(64u))};
    target.switches = SwitchTail();
    target.targetId = TargetIdOf(target);
    return target;
}

void Start(const VulkanDevice& device) {
    if (!ShaderRecompiler::ShaderDiskCache::Enabled()) return;
    StartRecording(DeviceTargetRecord(device, Store::ProcessKind::Title), Store::DefaultPath());
}

}
