# libSceAgcDriver

## change - [Table S#s]
- [Table S#s](../../../core/libs/prx/libSceAgcDriver/Graphics/src/ShaderResources.cpp) that clamp to transparent black use an extra Vulkan sampler per distinct entry for integer image views. Entries using Vulkan clamp-to-border fault when a guest axis needs half-border or mirrored-border coordinate handling, or their sampler variants exceed device capacity.
