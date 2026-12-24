# libSceAgcDriver

## add Functional

- [Compute prewarm](../../../core/libs/prx/libSceAgcDriver/Execution/src/ComputePrewarm.cpp) (libSceAgcDriver): the memory gate reads free host memory only on Windows (`HostMemoryNow`); elsewhere predicted pipelines start by worker count alone (`APS5_PREWARM_THREADS`). A dispatch waiting for a prewarm build raises that worker's priority only on Windows. The per-build estimates (`APS5_PREWARM_GIANT_MB`, `APS5_PREWARM_SMALL_MB`) are read from a memory graph, not measured per compile. A running driver compile cannot be cancelled, so a device's teardown waits for the prewarm builds in progress. Closes when: free memory is read and worker priority raised on Linux and macOS, and the estimates are measured with `agc_compute_pipeline_replay` per large module.
- [Compute precompile](../../../core/libs/prx/libSceAgcDriver/tools/ComputePrecompile.cpp) (libSceAgcDriver): `--busy-process` lists the running processes only on Windows and Linux (`ComputePrewarm::ProcessRunningFrom`); elsewhere it refuses to start instead of checking. Closes when: processes are listed on macOS.
