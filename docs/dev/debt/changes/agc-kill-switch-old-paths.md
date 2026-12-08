# libSceAgcDriver

## add Functional

- [Kill-switched old paths](../../../core/libs/prx/libSceAgcDriver/Graphics/src/RuntimeSwitches.cpp) (libSceAgcDriver): the locked GPU waits (`APS5_NO_UNLOCKED_PACKET_SYNC`, `APS5_NO_UNLOCKED_SITE_SYNC`, `APS5_NO_UNLOCKED_RESOURCE_SYNC`, `APS5_NO_UNLOCKED_REFRESH_SYNC`, `APS5_NO_INDIRECT_LEASE_PREWAIT`, `APS5_NO_LABEL_READBACK_PREWAIT`), the full heap refreshes (`APS5_NO_SPACE_REFRESH_MEMO`, `APS5_NO_MIRROR_MEMO_REVISIT`, `APS5_NO_REVISIT_PRUNE`, `APS5_NO_REVISIT_REFLAG`, `APS5_NO_REFRESH_SKIP_CLEAN`, `APS5_NO_REFRESH_SKIP_OPEN`, `APS5_NO_SPACE_PATCH_PEEK`) and the early indirect record read without the recorder check (`APS5_NO_SETTLED_EARLY_RECORDS`) are kept only as kill switches for their faster defaults, untested since. Closes when: each default has held over a few boots and its switch and old path are removed. Labels: code, no-test
