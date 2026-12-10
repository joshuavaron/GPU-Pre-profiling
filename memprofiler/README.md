# memprofiler

Records GPU memory allocation events and reports per-device peak usage.
It is a standalone C library with no dependency on CUDA or fakecuda: the caller
(eventually fakecuda's `memory.c`) reports each allocation and free.

## Usage

```bash
make         # build/libmemprof.a
make test    # unit tests + JSON validity check of an example report
```

```c
#include "memprof.h"

memprof_t *m = memprof_create(num_devices);
memprof_alloc(m, device, ptr, size, MEMPROF_DEVICE);   // after a successful allocation
memprof_free(m, ptr);                                   // after a successful free
memprof_alloc_failed(m, device, size);                  // allocator returned OOM
memprof_mark_incomplete(m, "cudaMallocAsync");          // an untracked alloc path was used

memprof_write_json(m, stdout);
memprof_write_text(m, stderr);
memprof_destroy(m);
```

Link with `build/libmemprof.a -pthread`. All functions are thread-safe.

## What it tracks

- **Per device:** current and peak bytes of device memory, current and peak
  managed memory, alloc/free counts, and failed allocations (count and the
  largest failed request).
- **Combined peak:** the peak of device memory summed across devices. This is
  the peak of the sum, which can be less than the sum of per-device peaks.
- **Host pinned memory:** current and peak, kept separate from device memory.
- **Incomplete runs:** `memprof_mark_incomplete` records why some allocations
  weren't seen. The report then says peaks are lower bounds.
- **Anomalies** (counted and reported; the profiled job never aborts):
  - `unknown_frees`: a pointer that isn't live was freed, including double frees.
  - `invalid_args`: out-of-range device or unknown kind. The event is ignored.
  - `duplicate_allocs`: a pointer that is already live was allocated again.
    The old allocation is treated as freed and replaced by the new one.
  - `null_allocs`: `ptr == NULL` with `size > 0`. The event is ignored.

  `alloc(NULL, 0)` and `free(NULL)` are no-ops, matching CUDA.

The profiler keeps its own pointer → allocation map, so `free` takes only a
pointer, the same as `cudaFree`.

## Report formats

`memprof_write_text`:

```
memprof: 3 devices, combined peak 38.0 GiB  [INCOMPLETE: peaks are lower bounds]
  device         peak      current    allocs     frees  failed  largest failed
       0     26.0 GiB     20.0 GiB         2         1       0               -
       1     18.0 GiB     18.0 GiB         2         0       1       150.0 GiB
       2          0 B          0 B         0         0       0               -
  managed: device 1 peak 1.0 GiB, current 1.0 GiB
  host pinned: peak 2.0 GiB, current 2.0 GiB
  incomplete: cudaMallocAsync (x1)
  anomalies: 1 unknown frees, 0 invalid args, 0 duplicate allocs, 0 null allocs
```

`memprof_write_json` produces the same data with exact byte counts. The
top-level keys are `format_version`, `complete`, `num_devices`,
`peak_total_bytes`, `current_total_bytes`, `live_allocations`, `devices[]`,
`host_pinned`, `incomplete_reasons[]`, `incomplete_reasons_dropped` and
`anomalies`. Run `make test` and look at `build/example_report.json` for a
full example.

# occprof

Tracks theoretical SM occupancy per kernel, per device. Like memprof it is a
standalone state machine. The caller (eventually fakecuda) reports events:
memprof sees alloc/free, and occprof sees a kernel begin and end. Each device
keeps a registry of the kernels that ran on it, with each kernel's current,
max and min occupancy. `make` builds `build/liboccprof.a`, and `make test`
covers both profilers.

occprof has three layers. Each one only uses the layers below it:

| Layer | Files | Job |
|---|---|---|
| Calculations | `occprof_calc.{c,h}` | Theoretical occupancy of one launch, from the launch configuration and device limits, following CUDA's rules. Pure functions with no state. |
| State machine | `occprof.{c,h}` | Begin/end events and per-device kernel registries. Queries and snapshots. |
| Output | `occprof_report.{c,h}` | JSON and text reports, kernel ids, and demangling. Uses only the public snapshot API. |

```c
#include "occprof.h"
#include "occprof_report.h"

occprof_device_limits lim[N];
for (int i = 0; i < N; i++)
  occprof_limits_for_arch(prop[i].major, prop[i].minor, prop[i].multiProcessorCount, &lim[i]);
occprof_t *o = occprof_create(N, lim);

occprof_launch_config c;
occprof_launch_config_init(&c);        // every kernel attribute starts as OCCPROF_UNKNOWN
memcpy(c.grid, &grid, sizeof c.grid);  // dim3 -> unsigned[3]
memcpy(c.block, &block, sizeof c.block);
c.dynamic_smem = shmem;
c.func.regs_per_thread = attr.numRegs; // fill in whatever is known
c.func.static_smem = attr.sharedSizeBytes;
occprof_launch_id id = occprof_kernel_begin(o, device, module_path, mangled_name, &c);
/* ... */
occprof_kernel_end(o, id);             // when the launch is considered finished

occprof_mark_incomplete(o, "cudaGraphLaunch");   // an unhooked launch path was used
occprof_write_json(o, stdout);
occprof_write_text(o, stderr);
occprof_destroy(o);
```

Link with `build/liboccprof.a -pthread` (plus `-ldl` on Linux). The state
machine and report functions are thread safe and treat a NULL profiler as a
no-op. To calculate one launch without recording it, call
`occprof_compute(&limits, &config, &result)` from `occprof_calc.h`. The
result includes each of the five limits and the limiter.

## What it calculates

Kernels never run under fakecuda, so occprof calculates **theoretical
occupancy**: the share of an SM's warp slots a kernel can fill, given its
launch configuration and resource use.

```
theoretical occupancy = blocks per SM × warps per block ÷ max warps per SM
```

Blocks per SM is the smallest of five limits, following the rules in CUDA's
`cuda_occupancy.h` for sm_70 and later:

- **Warps:** max warps per SM ÷ warps per block.
- **Registers:** registers are allocated per warp in 256-register units from
  one of 4 SM sub-partitions. A block whose warps, rounded up to a multiple of
  4, would need more than `regsPerBlock` is rejected, as the hardware does.
- **Shared memory:** static + dynamic + the per-block reservation, rounded to
  the allocation unit. The SM's shared memory is the carveout the driver would
  configure: the kernel's carveout preference (or, without one, its cache
  config) rounded up to a supported size, grown to fit one block if needed.
- **Block slots:** max blocks per SM.
- **Named barriers:** 2 per block slot, divided by the barriers each block uses.

The resource that sets the minimum is the launch's *limiter*; ties go to
warps, then registers, shared memory, blocks, barriers.

This is the same per-SM number that `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
and ncu's "Theoretical Occupancy" give. It doesn't depend on grid size, on how
long the kernel runs, or on how thread block clusters are placed on the GPU.
Cluster launches are checked for validity (shape, grid divisibility, size
limits) but don't change the result.

**Missing inputs:** any kernel attribute can be `OCCPROF_UNKNOWN`. occprof
then assumes the most permissive value, so the result is an upper bound, and
counts the launch under that input, per kernel and in total. The report shows
how many launches had every occupancy input and lists the missing ones.

Launches CUDA would reject are not recorded. `occprof_kernel_begin` returns 0
and counts them as `invalid_args`: bad
dimensions, launch bounds, too many registers or too much shared memory, bad
cluster shapes, and cooperative grids larger than the GPU can hold at once.
Launches where one block can't fit on an SM count as `unschedulable_launches`.

Device limits come from `occprof_limits_for_arch` (7.0, 7.5, 8.0, 8.6, 8.7,
8.9, 9.0) or can be filled in by hand for other GPUs.

## The state machine

Each launch is a *begin* event followed by an *end* event, like an
allocation and its free in memprof. `occprof_kernel_begin` calculates the
launch's occupancy, records it under its kernel and returns a launch id.
`occprof_kernel_end(id)` marks the launch finished. Ids are never reused.

A kernel is identified by **(module, mangled name)**. The same name in two
modules (two `.cubin`s or JIT-compiled variants) is treated as two kernels.
`NULL` becomes `"(unknown)"` / `"(unnamed)"`. Each device has its own
registry, so a kernel that runs on two GPUs appears once per device.

For each kernel on each device occprof keeps:

- **current:** the highest theoretical occupancy among the kernel's launches
  that are running right now, or 0 when none are. When the highest one ends,
  current drops to the next highest that is still running.
- **max / min:** the highest and lowest occupancy over all launches so far.
  These don't change when a launch ends.
- **launches, running**, the **limiter** of the most recent launch, the
  number of launches with complete inputs, and launches missing each input.

Each device also counts its launches and running launches. The summary has
totals and anomalies. There is no device-wide occupancy figure: occupancy
belongs to a kernel's launch, and the theoretical number doesn't say how
concurrent kernels share an SM. Achieved occupancy isn't modeled yet. It
would use the same begin/end events.

Up to 1024 kernels are kept per device. Launches of further kernels still
count toward the device's launches and running launches, as
`untracked_kernel_launches`.

**Anomalies** are counted and otherwise ignored:

- `invalid_args`: bad device or config, or a launch CUDA would reject.
- `unschedulable_launches`: one block can't fit on an SM.
- `unknown_ends`: an end for an id that isn't running, either because it was
  never issued or was already ended.
- `internal_errors`: out of memory. This also marks the report incomplete.

**Incomplete runs:** `occprof_mark_incomplete(reason)` works as in memprof.

**Queries:** `occprof_get_summary`, `occprof_get_device_stats`,
`occprof_get_device_limits`, `occprof_get_kernel_stats` (by index, in
first-seen order) and `occprof_get_incomplete_reason`.
`occprof_snapshot_take` copies the whole state under a single lock. Strings in
the stats and snapshots belong to the profiler and stay valid until
`occprof_destroy`.

## What fakecuda needs to provide

For the results to be exact, each launch needs everything below. Nothing here
requires a GPU, but most of it isn't captured by fakecuda yet.

### Per launch

| Input | Source in CUDA | fakecuda today |
|---|---|---|
| Mangled kernel name | registration (`__cudaRegisterFunction`, `deviceFun`) | ✅ stored at registration (`struct reg` `.name` in `launch.c`); pass it, not the demangled name used for logging |
| Module | the fatbinary the kernel was registered from (`__cudaRegisterFatBinary`), or the `CUmodule` in the driver API | ❌ not tracked; pass a path or a stable label per fatbinary |
| End of a launch | kernels never run, so fakecuda must choose a point: e.g. the next sync on the launch's stream or device, or immediately after begin | ❌ no notion of completion. Without ends, `current` stays at the highest occupancy launched |
| Grid, block, dynamic shared memory | launch arguments | ✅ provided (runtime-API launches only) |
| Cooperative flag | `cudaLaunchCooperativeKernel`, or `cudaLaunchAttributeCooperative` | ⚠️ the API is distinct; the `cudaLaunchKernelExC` attribute is ignored |
| Cluster dimensions (validation only) | `cudaLaunchAttributeClusterDimension` in `cudaLaunchKernelExC`, or compile-time `__cluster_dims__` in the cubin | ❌ launch attributes are ignored |
| Launches through the driver API (Triton, NVRTC, cuBLAS/cuDNN internals) | `cuModuleLoadData` / `cuModuleGetFunction` / `cuLaunchKernel(Ex)` | ❌ not implemented; until it is, call `occprof_mark_incomplete` |
| Launches inside CUDA graphs | stream capture, `cudaGraphAddKernelNode`, `cudaGraphLaunch` | ❌ stubs only; until then, call `occprof_mark_incomplete` |

### Per kernel: compiled resource usage

These are in the cubin's ELF sections. fakecuda receives the fatbinary in
`__cudaRegisterFatBinary` (and the image in `cuModuleLoadData`) but doesn't
parse it. A cubin for the target architecture is needed: register counts differ
between architectures. A fatbinary that only has PTX for the target would need
compiling with `ptxas`, which needs the CUDA toolkit but no GPU.

| Input | Where it is | fakecuda today |
|---|---|---|
| `regs_per_thread` | `.nv.info.<kernel>` (`EIATTR_REGCOUNT`); `cuobjdump --dump-resource-usage` | ❌ `cudaFuncGetAttributes` reports a fixed 32 |
| `static_smem` | size of the `.nv.shared.<kernel>` section | ❌ reports 0 |
| `max_threads_per_block` | launch bounds (`EIATTR_MAX_THREADS`), also capped by register use | ❌ reports the device maximum |
| `num_barriers` | `.nv.info.<kernel>` (`EIATTR_NUM_BARRIERS`) | ❌ |

### Per kernel: runtime attributes

These are set by the program and need to be stored per kernel. fakecuda's
`cudaFuncSetAttribute` and `cudaFuncSetCacheConfig` currently accept and
discard them, and `cudaDeviceSetCacheConfig` and the `cuFunc*` driver
equivalents are stubs.

| Input | Set by | Default when never set |
|---|---|---|
| `max_dynamic_smem` | `cudaFuncAttributeMaxDynamicSharedMemorySize` | 48 KiB − static shared memory |
| `carveout` | `cudaFuncAttributePreferredSharedMemoryCarveout` | `OCCPROF_CARVEOUT_DEFAULT` |
| `cache_config` | `cudaFuncSetCacheConfig`; if that is `PreferNone`, `cudaDeviceSetCacheConfig` | `OCCPROF_CACHE_PREFER_NONE` |
| `non_portable_cluster` | `cudaFuncAttributeNonPortableClusterSizeAllowed` | 0 |

Once fakecuda tracks these calls, it should pass the default for kernels that
never had the attribute set, not `OCCPROF_UNKNOWN`.

### Per device

| Input | Source | fakecuda today |
|---|---|---|
| Compute capability, SM count, per-SM and per-block limits | `cudaDeviceProp` → `occprof_limits_for_arch` | ✅ emulates an H200 (9.0, 132 SMs) |
| Supported carveout sizes, register and shared memory granularity, reserved shared memory | CUDA Programming Guide per architecture; built into `occprof_limits_for_arch` | ✅ via the preset |

## Report formats

`occprof_write_text` lists each device's kernels by launch count (top 20 per
device). Modules are shown by basename and names are demangled:

```
occprof: 2 devices, 13 launches, 1 running  [INCOMPLETE: some launches not seen]
  (theoretical occupancy per SM; current = highest among running launches;
   inputs complete for 12 of 13 launches, the rest are upper bounds)
  device 0 (cc 9.0, 132 SMs): 7 launches, 1 running, 3 kernels
    id           launches  running  current      max      min  last limiter   kernel
    k-a1809831          5        0        -    50.0%    25.0%  registers      kernels.cubin: void gemm<128>(float const*, float const*, float*, int)
    k-e079fa63          1        0        -    50.0%    50.0%  shared_memory  kernels.cubin: softmax(float*, int)
    k-49d99379          1        1    75.0%    75.0%    75.0%  registers      extra.cubin: vector_add
  device 1 (cc 9.0, 132 SMs): 6 launches, 0 running, 2 kernels
    id           launches  running  current      max      min  last limiter   kernel
    k-a1809831          5        0        -    50.0%    25.0%  registers      kernels.cubin: void gemm<128>(float const*, float const*, float*, int)
    k-e079fa63          1        0        -    50.0%    50.0%  shared_memory  kernels.cubin: softmax(float*, int)
  missing inputs (upper bounds), launches: static_smem (1)
  incomplete: cudaGraphLaunch (x1)
  anomalies: none
```

`current` is `-` when the kernel has nothing running. The **id** is `k-`
followed by 8 hex digits, hashed from module and mangled name
(`occprof_kernel_id`). It is stable across runs and devices, so the same
kernel has the same id in every report. To see which kernel an id refers to,
look it up in the JSON.

`occprof_write_json` (`format_version` 4) has every kernel, with full names
and occupancies as fractions. Top-level keys: `format_version`, `complete`,
`num_devices`, `launches`, `running`, `exact_launches`, `missing_inputs`,
`devices[]`, `incomplete_reasons[]`, `incomplete_reasons_dropped`, `anomalies`.
Each device has `device`, `compute_capability`, `sm_count`,
`max_warps_per_sm`, `launches`, `running`, `untracked_kernel_launches`, and
`kernels[]`. Each kernel has `id`, `module`, `name` (mangled),
`display_name` (demangled, or the name itself if it isn't mangled),
`launches`, `running`, `current_occupancy`, `max_occupancy`,
`min_occupancy`, `last_limiter`, `exact_launches` and `missing_inputs`. Run
`make test` and look at `build/example_occ_report.json` for a full example.

`occprof_write_json_snapshot` and `occprof_write_text_snapshot` format a
snapshot you already took.

**Demangling** (`occprof_demangle`) uses the C++ runtime's
`__cxa_demangle`, found with `dlsym`. It is already loaded in any C++ program;
otherwise occprof tries `libstdc++.so.6` or `libc++abi`. If none is
available, reports show mangled names.
