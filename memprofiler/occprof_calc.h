#pragma once
/*
 * occprof calculations: theoretical SM occupancy of one kernel launch.
 *
 * Pure functions with no state and no allocation, so they are safe to call
 * from any thread. They don't depend on CUDA.
 *
 *   theoretical occupancy = blocks per SM x warps per block / max warps per SM
 *
 * Blocks per SM is the smallest of the limits set by warp slots, registers,
 * shared memory (including the carveout the driver would pick), block slots
 * and named barriers, following the rules of CUDA's cuda_occupancy.h for
 * sm_70+. This is the same per-SM number that
 * cudaOccupancyMaxActiveBlocksPerMultiprocessor and ncu's "Theoretical
 * Occupancy" give: it doesn't depend on grid size, how long the kernel runs,
 * or how thread block clusters are placed on the GPU.
 *
 * Inputs the caller can't supply are passed as OCCPROF_UNKNOWN. Occupancy is
 * then computed with the most permissive assumption, so it is an upper bound,
 * and the result's `missing` mask says which inputs were needed.
 */
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Marks an int input as not known. */
#define OCCPROF_UNKNOWN INT_MIN

#define OCCPROF_MAX_CARVEOUTS 16

/* ---- device limits ---- */

/* The comments name the matching cudaDeviceProp field where one exists. */
typedef struct {
  int cc_major, cc_minor;          /* compute capability (reported, not used in the calculation) */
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
  /* Thread block clusters (sm_90+), used only to reject invalid launches.
   * Sizes <= 1 mean clusters aren't supported. */
  int max_cluster_size;            /* portable limit (8) */
  int max_cluster_size_nonportable;/* with cudaFuncAttributeNonPortableClusterSizeAllowed (16) */
} occprof_device_limits;

/* Fills *out for a known architecture (7.0, 7.5, 8.0, 8.6, 8.7, 8.9, 9.0) with
 * the given SM count. Returns 0, or -1 for an unknown architecture or a NULL out. */
int occprof_limits_for_arch(int cc_major, int cc_minor, int sm_count, occprof_device_limits *out);

/* The H200 (9.0, 132 SMs) that fakecuda emulates. */
void occprof_limits_h200(occprof_device_limits *out);

/* Returns 1 if the limits are usable (positive sizes, ascending carveouts, ...), else 0. */
int occprof_limits_valid(const occprof_device_limits *limits);

/* ---- launch configuration ---- */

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

/* One launch: its arguments plus the launched kernel's attributes. */
typedef struct {
  unsigned grid[3];
  unsigned block[3];
  unsigned cluster[3];    /* cluster dimensions in blocks; {1,1,1} or {0,0,0} means none */
  size_t dynamic_smem;
  int cooperative;        /* cudaLaunchCooperativeKernel: every block must be resident at once */
  occprof_func_attrs func;
} occprof_launch_config;

/* Sets a 1x1x1 launch with no cluster and every function attribute unknown.
 * Always start from this rather than zeroing: 0 is a meaningful value for
 * several attributes. */
void occprof_launch_config_init(occprof_launch_config *c);

/* ---- result ---- */

/* Inputs a launch can be missing. The first OCCPROF_NUM_OCCUPANCY_INPUTS
 * change the occupancy result (it becomes an upper bound); the rest are only
 * used to reject launches CUDA would reject. */
typedef enum {
  OCCPROF_IN_REGISTERS = 0,      /* func.regs_per_thread */
  OCCPROF_IN_STATIC_SMEM,        /* func.static_smem (assumed 0) */
  OCCPROF_IN_BARRIERS,           /* func.num_barriers (assumed 1) */
  OCCPROF_IN_CARVEOUT,           /* func.carveout or func.cache_config (assumed max shared) */
  OCCPROF_IN_MAX_THREADS,        /* func.max_threads_per_block */
  OCCPROF_IN_MAX_DYNAMIC_SMEM,   /* func.max_dynamic_smem */
  OCCPROF_IN_CLUSTER_PORTABILITY,/* func.non_portable_cluster, for cluster launches */
  OCCPROF_NUM_INPUTS,
} occprof_input;
#define OCCPROF_NUM_OCCUPANCY_INPUTS 4
#define OCCPROF_OCCUPANCY_INPUTS_MASK ((1u << OCCPROF_NUM_OCCUPANCY_INPUTS) - 1)

typedef enum {
  OCCPROF_LIMIT_WARPS = 0,       /* warp slots per SM */
  OCCPROF_LIMIT_REGISTERS,       /* register file */
  OCCPROF_LIMIT_SHARED_MEM,      /* shared memory carveout */
  OCCPROF_LIMIT_BLOCKS,          /* block slots per SM */
  OCCPROF_LIMIT_BARRIERS,        /* named barriers per SM */
  OCCPROF_NUM_LIMITERS,
} occprof_limiter;

/* Names used in reports: "registers", "static_smem", ...; "warps", "registers", ...
 * NULL for an out-of-range value. */
const char *occprof_input_name(occprof_input input);
const char *occprof_limiter_name(occprof_limiter limiter);

typedef struct {
  int warps_per_block;
  /* Blocks per SM allowed by each resource (INT_MAX when that resource can't
   * limit), and the minimum of them. */
  int limit_warps, limit_regs, limit_smem, limit_blocks, limit_barriers;
  int blocks_per_sm;
  int warps_per_sm;        /* blocks_per_sm * warps_per_block */
  size_t smem_per_block;   /* allocated, including the reserved part */
  size_t smem_carveout;    /* shared memory per SM the driver would configure */
  occprof_limiter limiter; /* ties go to the lower enum value */
  double theoretical;      /* warps_per_sm / max warps per SM, 0..1 */
  unsigned missing;        /* bit (1u << occprof_input) per unknown input that was needed */
} occprof_launch_result;

#define OCCPROF_OK 0
#define OCCPROF_INVALID (-1)       /* CUDA would reject the launch */
#define OCCPROF_UNSCHEDULABLE (-2) /* valid per block, but one block doesn't fit on an SM */

/* Computes theoretical occupancy for one launch. Returns OCCPROF_OK,
 * OCCPROF_INVALID or OCCPROF_UNSCHEDULABLE; *out is filled only on OCCPROF_OK. */
int occprof_compute(const occprof_device_limits *limits, const occprof_launch_config *config,
                    occprof_launch_result *out);

#ifdef __cplusplus
}
#endif
