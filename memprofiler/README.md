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

Records kernel launches and reports modeled SM occupancy per device and per
kernel. Like memprof it is standalone: the caller (eventually fakecuda) reports
each accepted launch. It lives in `occprof.{c,h}` and builds to
`build/liboccprof.a`; `make` and `make test` cover both profilers.

```c
#include "occprof.h"

occprof_device_limits lim[N];
for (int i = 0; i < N; i++)
  occprof_limits_for_arch(prop[i].major, prop[i].minor, prop[i].multiProcessorCount, &lim[i]);
occprof_t *o = occprof_create(N, lim);

occprof_launch_desc d;
occprof_launch_desc_init(&d);          // every function attribute starts as OCCPROF_UNKNOWN
d.kernel = name;
memcpy(d.grid, &grid, sizeof d.grid);  // dim3 -> unsigned[3]
memcpy(d.block, &block, sizeof d.block);
d.dynamic_smem = shmem;
d.func.regs_per_thread = attr.numRegs; // fill in whatever is known
d.func.static_smem = attr.sharedSizeBytes;
occprof_launch(o, device, &d);

occprof_mark_incomplete(o, "cudaGraphLaunch");   // an unhooked launch path was used
occprof_write_json(o, stdout);
occprof_write_text(o, stderr);
occprof_destroy(o);
```

`occprof_compute(&limits, &desc, &result)` runs the model for one launch
without recording it. Link with `build/liboccprof.a -pthread`. All functions
are thread-safe.

## The model

Kernels never run under fakecuda, so occupancy is computed rather than measured.

**Theoretical occupancy** follows the rules in CUDA's `cuda_occupancy.h` for
sm_70 and later. Blocks per SM is the smallest of these limits:

- **Warps:** max warps per SM ÷ warps per block.
- **Registers:** registers are allocated per warp in 256-register units from one
  of 4 SM sub-partitions. A block whose warps, rounded up to a multiple of 4,
  would need more than `regsPerBlock` is rejected, as the hardware does.
- **Shared memory:** static + dynamic + the per-block reservation, rounded to
  the allocation unit. The SM's shared memory is the carveout the driver would
  configure: the kernel's carveout preference (or, without one, its cache
  config) rounded up to a supported size, grown to fit one block if needed.
- **Block slots:** max blocks per SM.
- **Named barriers:** 2 per block slot, divided by the barriers each block uses.

Thread block clusters are then placed per GPC, because a cluster's blocks must
all be resident in one GPC. This can leave SMs idle (limiter `cluster`).
Theoretical occupancy = resident blocks × warps per block ÷ (SMs × max warps
per SM).

**Achieved occupancy (modeled)** assumes every block takes the same time, so
the grid runs in `waves = ceil(blocks / resident blocks)` rounds, and
achieved = blocks × warps per block ÷ (waves × SMs × max warps per SM). It
averages over every SM for the kernel's whole duration; ncu's achieved
occupancy covers active SM cycles only, so it ignores idle SMs.

**Weighting:** means across launches are weighted by modeled SM-time,
`sm_waves = waves × sm_count`. Launches are assumed not to overlap.

**Missing inputs:** any function attribute can be `OCCPROF_UNKNOWN`. occprof
then assumes the most permissive value, so the result is an upper bound, and
counts the launch under that input. The report shows how many launches had
every occupancy input, and lists the missing ones.

Launches CUDA would reject are counted as `invalid_args` instead: bad
dimensions, launch bounds, too many registers or too much shared memory, bad
cluster shapes, and cooperative grids larger than one wave. Launches whose
block or cluster can't fit at all count as `unschedulable_launches`.

Device limits come from `occprof_limits_for_arch` (7.0, 7.5, 8.0, 8.6, 8.7,
8.9, 9.0) or can be filled in by hand for other GPUs.

## What fakecuda needs to provide

For the theoretical numbers to be exact, each launch needs everything below.
Nothing here requires a GPU, but most of it isn't captured by fakecuda yet.

### Per launch

| Input | Source in CUDA | fakecuda today |
|---|---|---|
| Kernel name | registration (`__cudaRegisterFunction`) | ✅ provided |
| Grid, block, dynamic shared memory | launch arguments | ✅ provided (runtime-API launches only) |
| Cooperative flag | `cudaLaunchCooperativeKernel`, or `cudaLaunchAttributeCooperative` | ⚠️ the API is distinct; the `cudaLaunchKernelExC` attribute is ignored |
| Cluster dimensions | `cudaLaunchAttributeClusterDimension` in `cudaLaunchKernelExC`, or compile-time `__cluster_dims__` in the cubin | ❌ launch attributes are ignored |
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
| GPC layout (SMs per GPC) | Not in `cudaDeviceProp`, and it varies from chip to chip because of floorsweeping. Measure it on the real target GPU (for example, by probing `cudaOccupancyMaxActiveClusters` with different cluster sizes) and give it to fakecuda as configuration. | ❌ needed only for cluster launches |
| Effective SM count under MIG or MPS | the MIG instance's `cudaDeviceProp`; `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` | ❌ fakecuda would need to emulate both |

### Not covered: timing

Durations aren't needed for theoretical occupancy. The modeled achieved
occupancy and the SM-time weighting still assume equal-length blocks and no
overlap between kernels. Making those accurate needs kernel durations (from a
calibration table measured on real hardware, or a cost model), which fakecuda
can pass along but can't produce.

## What it tracks

- **Per device, per kernel name and in total:** launches, blocks, SM-time,
  weighted mean achieved and theoretical occupancy, min/max achieved, launches
  by limiter, launches with complete inputs, and launches missing each input.
  Up to 1024 kernel names are stored; launches of later names still count
  toward device totals (`untracked_kernel_launches`).
- **Incomplete runs:** `occprof_mark_incomplete`, as in memprof.
- **Anomalies:** `invalid_args` and `unschedulable_launches`, counted and
  otherwise ignored.

## Report formats

`occprof_write_text`:

```
occprof: 3 devices, 12 launches, achieved 33.3%, theoretical 35.3%  [INCOMPLETE: some launches not seen]
  (modeled; means weighted by SM-time; inputs complete for 10 of 12 launches, the rest are upper bounds)
  device    cc   launches          blocks  achieved  theoretical      min      max  limited by warps/regs/smem/blocks/barriers/cluster
       0   9.0          4           56800     31.3%        31.5%     5.9%    37.3%  0/0/4/0/0/0
       1   9.0          4            8212     78.3%       100.0%     3.8%    97.0%  4/0/0/0/0/0
       2   9.0          4             656      6.6%        31.2%     0.8%    12.5%  0/0/2/2/0/0
  kernels by SM-time (top 6 of 6):
     sm-time   launches  achieved  theoretical  exact  limiter        name
       74.4%          2     37.3%        37.5%    yes  shared_memory  void gemm_kernel<float, 128, 128>(...)
       17.8%          2      5.9%         6.2%    yes  shared_memory  softmax_kernel
        4.4%          2     97.0%       100.0%    yes  warps          void elementwise_add<float>(...)
        1.1%          2     12.5%        12.5%    yes  shared_memory  flash_attention_fwd
        1.1%          2      3.8%       100.0%    yes  warps          layer_norm_kernel
        1.1%          2      0.8%        50.0%     no  blocks         (unnamed)
  missing inputs (upper bounds), launches: registers (2), static_smem (2), barriers (2), carveout (2)
  unchecked limits, launches: max_threads_per_block (2), max_dynamic_smem (2)
  incomplete: cudaGraphLaunch (x1)
  anomalies: 1 invalid args, 0 unschedulable launches
```

In this example, `softmax_kernel` asks for an L1 cache preference, which
shrinks the carveout to 8 KiB: one block per SM. The `(unnamed)` launch has
only what fakecuda can describe today, so its 50% is an upper bound.

`occprof_write_json` (`format_version` 2) has the same data, with occupancies
as fractions (`null` when there were no launches) and kernels sorted by
SM-time. The top-level keys are `format_version`, `complete`, `num_devices`,
`total`, `devices[]`, `kernels[]`, `untracked_kernel_launches`,
`incomplete_reasons[]`, `incomplete_reasons_dropped` and `anomalies`. Each
stats object includes `limiters`, `exact_launches` and `missing_inputs`. Run
`make test` and look at `build/example_occ_report.json` for a full example.
