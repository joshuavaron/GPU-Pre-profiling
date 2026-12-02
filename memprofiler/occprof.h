#pragma once
/*
 * Records kernel launches and reports per-device and per-kernel SM occupancy.
 * It does not depend on CUDA or fakecuda; the caller reports each launch.
 *
 * Kernels are never executed (fakecuda only validates launches), so nothing is
 * measured. Occupancy is modeled from the launch, the kernel's compiled
 * resource usage and the device's limits:
 *
 *   theoretical  Blocks that fit on one SM, limited by warp slots, registers,
 *                shared memory (including the carveout the driver would pick),
 *                block slots and named barriers, following the rules of CUDA's
 *                cuda_occupancy.h for sm_70+. Thread block clusters are then
 *                placed per GPC. theoretical = resident blocks x warps per block
 *                / (sm_count x max warps per SM).
 *
 *   achieved     Theoretical occupancy after wave quantization. Assuming every
 *                block takes the same time T, the grid runs in
 *                waves = ceil(blocks / resident blocks) rounds, so
 *                  achieved = blocks * warps_per_block
 *                             / (waves * sm_count * max_warps_per_sm).
 *                This averages over every SM for the kernel's whole duration, so
 *                idle SMs in a small grid or a partial last wave lower it. (ncu's
 *                achieved occupancy averages over active SM cycles only.)
 *
 * Averages across launches are weighted by modeled SM-time,
 * sm_waves = waves * sm_count (in units of T). Launches are assumed not to
 * overlap.
 *
 * Inputs the caller can't supply are passed as OCCPROF_UNKNOWN. Occupancy is
 * then computed with the most permissive assumption, so it is an upper bound,
 * and the launch is counted under that input in the "missing" statistics.
 *
 * All functions are thread-safe. Passing a NULL profiler is a no-op (queries
 * return -1 or zeroed results). Bad events never abort: they are counted and
 * appear in the report as anomalies.
 */
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct occprof occprof_t;

/* Marks an int input as not known. */
#define OCCPROF_UNKNOWN INT_MIN

#define OCCPROF_MAX_CARVEOUTS 16
#define OCCPROF_MAX_GPCS 32

/* ---- device limits ---- */

/* The comments name the matching cudaDeviceProp field where one exists. */
typedef struct {
  int cc_major, cc_minor;          /* compute capability (reported, not used in the model) */
  int sm_count;                    /* multiProcessorCount (after MIG / MPS limits) */
  int warp_size;                   /* warpSize */
  int max_threads_per_block;       /* maxThreadsPerBlock */
  unsigned max_block_dim[3];       /* maxThreadsDim */
  unsigned max_grid_dim[3];        /* maxGridSize */
  int max_warps_per_sm;            /* maxThreadsPerMultiProcessor / warpSize */
  int max_blocks_per_sm;           /* maxBlocksPerMultiProcessor */
  int regs_per_sm;                 /* regsPerMultiprocessor */
  int max_regs_per_block;          /* regsPerBlock */
  int max_regs_per_thread;         /* 255 on sm_70+ */
  int reg_alloc_unit;              /* registers are allocated per warp in multiples of this (256) */
  int reg_partitions;              /* SM sub-partitions (4 on sm_70+) */
  size_t smem_per_sm;              /* sharedMemPerMultiprocessor: the largest carveout */
  size_t smem_per_block_optin;     /* sharedMemPerBlockOptin */
  size_t reserved_smem_per_block;  /* reservedSharedMemPerBlock (1 KiB on sm_80+) */
  size_t smem_alloc_unit;          /* shared memory allocation granularity */
  /* Shared memory sizes the L1/shared carveout can be set to, ascending. With
   * none, the carveout is fixed at smem_per_sm. */
  int num_carveouts;
  size_t carveouts[OCCPROF_MAX_CARVEOUTS];
  /* Thread block clusters (sm_90+). Sizes <= 1 mean clusters aren't supported. */
  int max_cluster_size;            /* portable limit (8) */
  int max_cluster_size_nonportable;/* with cudaFuncAttributeNonPortableClusterSizeAllowed (16) */
  /* SMs in each GPC; a cluster's blocks must all run in one GPC. num_gpcs == 0
   * means unknown: clusters are then placed as if the GPU were one GPC.
   * When given, the counts must add up to sm_count. */
  int num_gpcs;
  int sms_per_gpc[OCCPROF_MAX_GPCS];
} occprof_device_limits;

/* Fills *out for a known architecture (7.0, 7.5, 8.0, 8.6, 8.7, 8.9, 9.0) with
 * the given SM count. The GPC layout is left unknown. Returns 0, or -1 for an
 * unknown architecture or a NULL out. */
int occprof_limits_for_arch(int cc_major, int cc_minor, int sm_count, occprof_device_limits *out);

/* The H200 (9.0, 132 SMs) that fakecuda emulates. */
void occprof_limits_h200(occprof_device_limits *out);

/* num_devices >= 0; limits points to num_devices entries (may be NULL when
 * num_devices == 0). Returns NULL on invalid arguments or out of memory. */
occprof_t *occprof_create(int num_devices, const occprof_device_limits *limits);
void occprof_destroy(occprof_t *o);

/* ---- launches ---- */

/* Shared memory carveout values (cudaFuncAttributePreferredSharedMemoryCarveout). */
#define OCCPROF_CARVEOUT_DEFAULT (-1) /* no preference; 0..100 is a percentage */

/* Cache preference, numbered like cudaFuncCache. */
enum {
  OCCPROF_CACHE_PREFER_NONE = 0,
  OCCPROF_CACHE_PREFER_SHARED = 1,
  OCCPROF_CACHE_PREFER_L1 = 2,
  OCCPROF_CACHE_PREFER_EQUAL = 3,
};

/* Per-kernel attributes. Every field may be OCCPROF_UNKNOWN. */
typedef struct {
  int regs_per_thread;      /* cudaFuncAttributes::numRegs */
  int static_smem;          /* cudaFuncAttributes::sharedSizeBytes */
  int max_threads_per_block;/* cudaFuncAttributes::maxThreadsPerBlock (launch bounds) */
  int num_barriers;         /* named barriers the kernel uses (1 for __syncthreads, max 16) */
  int max_dynamic_smem;     /* cudaFuncAttributeMaxDynamicSharedMemorySize; the CUDA
                               default is 48 KiB - static_smem */
  int carveout;             /* cudaFuncAttributePreferredSharedMemoryCarveout:
                               OCCPROF_CARVEOUT_DEFAULT or 0..100 */
  int cache_config;         /* effective cache preference: the kernel's
                               cudaFuncSetCacheConfig, or the device's when that is
                               PREFER_NONE. Used only when carveout is DEFAULT. */
  int non_portable_cluster; /* cudaFuncAttributeNonPortableClusterSizeAllowed: 0 or 1 */
} occprof_func_attrs;

typedef struct {
  const char *kernel;     /* kernel name; NULL is recorded as "(unnamed)" */
  unsigned grid[3];
  unsigned block[3];
  unsigned cluster[3];    /* cluster dimensions in blocks; {1,1,1} or {0,0,0} means none */
  size_t dynamic_smem;
  int cooperative;        /* cudaLaunchCooperativeKernel: every block must be resident at once */
  occprof_func_attrs func;
} occprof_launch_desc;

/* Sets a 1x1x1 launch with no cluster and every function attribute unknown.
 * Always start from this rather than zeroing: 0 is a meaningful value for
 * several attributes. */
void occprof_launch_desc_init(occprof_launch_desc *d);

/* Inputs a launch can be missing. The first OCCPROF_NUM_OCCUPANCY_INPUTS
 * change the occupancy result (it becomes an upper bound); the rest are only
 * used to reject launches CUDA would reject. */
typedef enum {
  OCCPROF_IN_REGISTERS = 0,      /* func.regs_per_thread */
  OCCPROF_IN_STATIC_SMEM,        /* func.static_smem (assumed 0) */
  OCCPROF_IN_BARRIERS,           /* func.num_barriers (assumed 1) */
  OCCPROF_IN_CARVEOUT,           /* func.carveout or func.cache_config (assumed max shared) */
  OCCPROF_IN_GPC_LAYOUT,         /* limits.sms_per_gpc, for cluster launches */
  OCCPROF_IN_MAX_THREADS,        /* func.max_threads_per_block */
  OCCPROF_IN_MAX_DYNAMIC_SMEM,   /* func.max_dynamic_smem */
  OCCPROF_IN_CLUSTER_PORTABILITY,/* func.non_portable_cluster, for cluster launches */
  OCCPROF_NUM_INPUTS,
} occprof_input;
#define OCCPROF_NUM_OCCUPANCY_INPUTS 5

typedef enum {
  OCCPROF_LIMIT_WARPS = 0,       /* warp slots per SM */
  OCCPROF_LIMIT_REGISTERS,       /* register file */
  OCCPROF_LIMIT_SHARED_MEM,      /* shared memory carveout */
  OCCPROF_LIMIT_BLOCKS,          /* block slots per SM */
  OCCPROF_LIMIT_BARRIERS,        /* named barriers per SM */
  OCCPROF_LIMIT_CLUSTER,         /* clusters don't fill every SM (GPC placement) */
  OCCPROF_NUM_LIMITERS,
} occprof_limiter;

typedef struct {
  int warps_per_block;
  int cluster_size;        /* 1 when the launch has no cluster */
  /* Blocks per SM allowed by each resource (INT_MAX when that resource can't
   * limit), and the minimum of them. */
  int limit_warps, limit_regs, limit_smem, limit_blocks, limit_barriers;
  int blocks_per_sm;
  size_t smem_per_block;   /* allocated, including the reserved part */
  size_t smem_carveout;    /* shared memory per SM the driver would configure */
  uint64_t max_clusters;   /* resident clusters on the GPU (0 without clusters) */
  uint64_t active_blocks;  /* resident blocks on the GPU */
  occprof_limiter limiter; /* ties go to the lower enum value; CLUSTER when cluster
                              placement leaves block slots unused */
  uint64_t waves;
  uint64_t sm_waves;       /* waves * sm_count: the launch's weight */
  double theoretical;      /* 0..1 */
  double achieved;         /* 0..1, <= theoretical */
  unsigned missing;        /* bit (1u << occprof_input) per unknown input that was needed */
} occprof_launch_result;

#define OCCPROF_OK 0
#define OCCPROF_INVALID (-1)       /* CUDA would reject the launch */
#define OCCPROF_UNSCHEDULABLE (-2) /* valid per block, but a block or cluster doesn't fit */

/* Computes occupancy for one launch without recording it. Returns OCCPROF_OK,
 * OCCPROF_INVALID or OCCPROF_UNSCHEDULABLE; *out is filled only on OCCPROF_OK. */
int occprof_compute(const occprof_device_limits *limits, const occprof_launch_desc *launch,
                    occprof_launch_result *out);

/* ---- events ---- */

/* A launch the runtime accepted. Invalid or unschedulable launches are counted
 * as anomalies and otherwise ignored. */
void occprof_launch(occprof_t *o, int device, const occprof_launch_desc *launch);

/* Marks the run as incomplete: some launches were not reported (for example,
 * a launch API that isn't hooked was called). Repeated reasons are
 * de-duplicated and counted. */
void occprof_mark_incomplete(occprof_t *o, const char *reason);

/* ---- queries ---- */

typedef struct {
  uint64_t launches;
  uint64_t blocks;
  double sm_waves;                   /* total weight */
  double achieved, theoretical;      /* SM-time weighted means; 0 when launches == 0 */
  double achieved_min, achieved_max; /* over launches; 0 when launches == 0 */
  uint64_t limiters[OCCPROF_NUM_LIMITERS]; /* launches by limiting resource */
  uint64_t exact;                    /* launches missing no occupancy input */
  uint64_t missing[OCCPROF_NUM_INPUTS];    /* launches missing each input */
} occprof_stats;

typedef struct {
  const char *name; /* owned by the profiler; valid until occprof_destroy */
  occprof_stats stats;
} occprof_kernel_stats;

typedef struct {
  int num_devices;
  occprof_stats total;          /* all devices combined */
  int num_kernels;              /* distinct kernel names stored (at most 1024) */
  uint64_t untracked_launches;  /* launches of names that didn't fit in the kernel table:
                                   counted in device stats, not in any kernel */

  /* anomalies */
  uint64_t invalid_args;        /* bad device, NULL descriptor, or OCCPROF_INVALID */
  uint64_t unschedulable;       /* OCCPROF_UNSCHEDULABLE */
  uint64_t internal_errors;     /* the profiler itself ran out of memory; marks the run incomplete */

  int incomplete;               /* nonzero: some launches were not seen */
} occprof_summary;

/* Each returns 0, or -1 if the index is out of range. */
int occprof_get_device_stats(const occprof_t *o, int device, occprof_stats *out);
int occprof_get_kernel_stats(const occprof_t *o, int index, occprof_kernel_stats *out);
void occprof_get_summary(const occprof_t *o, occprof_summary *out);

/* ---- reports ---- */

/* Each returns 0, or -1 on a write error. */
int occprof_write_json(const occprof_t *o, FILE *out);
int occprof_write_text(const occprof_t *o, FILE *out);

#ifdef __cplusplus
}
#endif
