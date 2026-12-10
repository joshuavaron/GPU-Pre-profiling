/*
 * occprof: per-device, per-kernel theoretical SM occupancy tracker.
 *
 * Like memprof, occprof is a state machine driven by events. memprof sees
 * alloc/free; occprof sees kernel begin/end. Each device keeps a registry of
 * the kernels that ran on it. For each kernel it tracks:
 *
 *   current  the highest theoretical occupancy among that kernel's launches
 *            that are running right now (0 when none are running)
 *   max/min  the highest and lowest theoretical occupancy over all of its
 *            launches so far
 *
 * Theoretical occupancy comes from the calculations library (occprof_calc.h).
 * The JSON and text reports, and name demangling, are in occprof_report.h.
 *
 * Kernels are identified by (module, mangled name): the same name in two
 * modules is two kernels. Achieved occupancy is not modeled yet; it would
 * hang off the same begin/end events.
 *
 * All functions are thread safe and accept a NULL profiler as a no-op.
 * Bad events never abort; they are counted as anomalies.
 */
#ifndef OCCPROF_H
#define OCCPROF_H

#include <stdint.h>

#include "occprof_calc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct occprof occprof_t;

/* Identifies one launch between begin and end. 0 means "no launch". */
typedef uint64_t occprof_launch_id;

/* Kernel registry capacity per device. Launches of further kernels are
 * counted in occprof_device_stats.untracked_launches. */
#define OCCPROF_MAX_KERNELS_PER_DEVICE 1024

/* limits: one entry per device (see occprof_limits_for_arch); it is copied,
 * and every entry must pass occprof_limits_valid(). It may be NULL only when
 * num_devices is 0. Returns NULL on bad arguments or out of memory. */
occprof_t *occprof_create(int num_devices, const occprof_device_limits *limits);
void occprof_destroy(occprof_t *o);

/* ---- events ---- */

/* A kernel launch began on `device`. module and kernel (the mangled name)
 * are copied; NULL becomes "(unknown)" and "(unnamed)". Returns the id to
 * pass to occprof_kernel_end, or 0 if the launch was rejected: bad
 * arguments, an invalid configuration (counted as invalid_args) or zero
 * blocks per SM (counted as unschedulable). */
occprof_launch_id occprof_kernel_begin(occprof_t *o, int device, const char *module,
                                       const char *kernel, const occprof_launch_config *config);

/* The launch finished. An id of 0 is ignored. An id that is not running
 * (never issued, or already ended) is counted in unknown_ends. */
void occprof_kernel_end(occprof_t *o, occprof_launch_id id);

/* Records that some launches were not seen (e.g. a path the hooks don't
 * cover). Reasons are de-duplicated; the first 32 distinct ones are kept. */
void occprof_mark_incomplete(occprof_t *o, const char *reason);

/* ---- queries ---- */

typedef struct {
  const char *module; /* owned by the profiler; valid until occprof_destroy */
  const char *name;   /* mangled name, same lifetime */
  uint64_t launches;
  uint64_t running;
  double current; /* 0 when not running */
  double max, min;
  occprof_limiter last_limiter; /* limiter of the most recent launch */
  uint64_t exact;               /* launches with every input known */
  uint64_t missing[OCCPROF_NUM_INPUTS];
} occprof_kernel_stats;

typedef struct {
  uint64_t launches;
  uint64_t running;
  int num_kernels;
  uint64_t untracked_launches; /* launches of kernels beyond the registry cap */
} occprof_device_stats;

typedef struct {
  int num_devices;
  uint64_t launches, running, exact;
  uint64_t missing[OCCPROF_NUM_INPUTS];
  uint64_t invalid_args, unschedulable, unknown_ends, internal_errors;
  int num_reasons;
  uint64_t reasons_dropped;
  int incomplete; /* some launches may not have been seen */
} occprof_summary;

/* Each returns 0, or -1 for a NULL argument or an out-of-range index. */
int occprof_get_device_stats(const occprof_t *o, int device, occprof_device_stats *out);
int occprof_get_device_limits(const occprof_t *o, int device, occprof_device_limits *out);
/* index is in first-seen order, 0 .. num_kernels - 1 */
int occprof_get_kernel_stats(const occprof_t *o, int device, int index, occprof_kernel_stats *out);
/* text is owned by the profiler; valid until occprof_destroy */
int occprof_get_incomplete_reason(const occprof_t *o, int index, const char **text,
                                  uint64_t *count);
void occprof_get_summary(const occprof_t *o, occprof_summary *out); /* zeroed if o is NULL */

/* ---- snapshots: the whole state, consistent, taken under one lock ---- */

typedef struct {
  occprof_device_limits limits;
  occprof_device_stats stats;
  occprof_kernel_stats *kernels; /* stats.num_kernels entries, first-seen order */
} occprof_device_snapshot;

typedef struct {
  const char *text; /* owned by the profiler; valid until occprof_destroy */
  uint64_t count;
} occprof_reason;

typedef struct {
  occprof_summary summary;
  occprof_device_snapshot *devices; /* summary.num_devices entries */
  occprof_reason *reasons;          /* summary.num_reasons entries */
} occprof_snapshot;

/* NULL if o is NULL or memory runs out. Free with occprof_snapshot_free. */
occprof_snapshot *occprof_snapshot_take(const occprof_t *o);
void occprof_snapshot_free(occprof_snapshot *s);

#ifdef __cplusplus
}
#endif

#endif
