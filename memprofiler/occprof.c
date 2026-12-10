#define _POSIX_C_SOURCE 200809L
#include "occprof.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define MAX_REASONS 32
#define MAP_MIN_CAP 1024
#define KTAB_CAP (2 * OCCPROF_MAX_KERNELS_PER_DEVICE) /* power of two, load <= 1/2 */

/* One kernel in a device's registry. Occupancy is kept in warps per SM and
 * converted to a fraction of max_warps_per_sm when queried. */
struct kernel {
  char *module, *name;
  uint64_t hash;
  uint64_t launches, running, exact;
  uint64_t missing[OCCPROF_NUM_INPUTS];
  /* running_by_warps[w]: running launches with w warps per SM, w in 0..max_warps_per_sm */
  uint64_t *running_by_warps;
  int current_warps; /* highest w with running_by_warps[w] > 0, else 0 */
  int max_warps, min_warps;
  occprof_limiter last_limiter;
};

struct device {
  occprof_device_limits limits;
  struct kernel *kernels;
  int n_kernels, cap_kernels;
  int ktab[KTAB_CAP]; /* index into kernels, -1 for an empty slot */
  uint64_t launches, running, untracked_launches;
};

/* A running launch. */
struct run {
  occprof_launch_id id; /* 0 marks an empty slot */
  int device;
  int kernel; /* -1 if the kernel isn't in the registry */
  int warps;
};

struct reason {
  char *text;
  uint64_t count;
};

struct occprof {
  pthread_mutex_t lock;
  int num_devices;
  struct device *devices;

  /* running launches, keyed by id */
  struct run *map;
  size_t map_cap, map_count;
  occprof_launch_id next_id;

  uint64_t launches, exact;
  uint64_t missing[OCCPROF_NUM_INPUTS];
  uint64_t invalid_args, unschedulable, unknown_ends, internal_errors;

  struct reason reasons[MAX_REASONS];
  int n_reasons;
  uint64_t reasons_dropped;
};

/* Queries take a const profiler but still need its lock. */
static pthread_mutex_t *lock_of(const occprof_t *o) { return (pthread_mutex_t *)&o->lock; }

static int valid_device(const struct occprof *o, int device) {
  return device >= 0 && device < o->num_devices;
}

/* ---- running-launch map: open addressing, linear probing, load factor <= 1/2 ---- */

static size_t home(occprof_launch_id id, size_t cap) {
  uint64_t h = id;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return (size_t)h & (cap - 1);
}

static size_t map_find(const struct occprof *o, occprof_launch_id id) {
  for (size_t i = home(id, o->map_cap);; i = (i + 1) & (o->map_cap - 1)) {
    if (o->map[i].id == id) return i;
    if (!o->map[i].id) return SIZE_MAX;
  }
}

static void map_place(struct run *map, size_t cap, struct run r) {
  size_t i = home(r.id, cap);
  while (map[i].id) i = (i + 1) & (cap - 1);
  map[i] = r;
}

/* r.id must not already be in the map. Returns -1 if growing the map fails. */
static int map_insert(struct occprof *o, struct run r) {
  if (2 * (o->map_count + 1) > o->map_cap) {
    size_t cap = 2 * o->map_cap;
    struct run *map = calloc(cap, sizeof *map);
    if (!map) return -1;
    for (size_t i = 0; i < o->map_cap; i++)
      if (o->map[i].id) map_place(map, cap, o->map[i]);
    free(o->map);
    o->map = map;
    o->map_cap = cap;
  }
  map_place(o->map, o->map_cap, r);
  o->map_count++;
  return 0;
}

/* Backward-shift deletion, as in memprof: no tombstones. */
static void map_remove_at(struct occprof *o, size_t i) {
  size_t mask = o->map_cap - 1;
  for (size_t j = (i + 1) & mask; o->map[j].id; j = (j + 1) & mask) {
    size_t k = home(o->map[j].id, o->map_cap);
    /* The entry at j must stay put if its home slot lies cyclically in (i, j]. */
    int stays = i <= j ? (i < k && k <= j) : (i < k || k <= j);
    if (stays) continue;
    o->map[i] = o->map[j];
    i = j;
  }
  o->map[i].id = 0;
  o->map_count--;
}

/* ---- kernel registry ---- */

/* FNV-1a over module, a separator that can't appear in a C string, then name. */
static uint64_t kernel_hash(const char *module, const char *name) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (const char *p = module; *p; p++) h = (h ^ (unsigned char)*p) * 0x100000001b3ULL;
  h = (h ^ 0xffu) * 0x100000001b3ULL;
  for (const char *p = name; *p; p++) h = (h ^ (unsigned char)*p) * 0x100000001b3ULL;
  return h;
}

/* Index of the kernel in d's registry, adding it if needed. Returns -1 when
 * the registry is full (untracked) or on out of memory (*oom set). */
static int kernel_index(struct device *d, const char *module, const char *name, int *oom) {
  uint64_t h = kernel_hash(module, name);
  size_t i = (size_t)h & (KTAB_CAP - 1);
  for (; d->ktab[i] >= 0; i = (i + 1) & (KTAB_CAP - 1)) {
    const struct kernel *k = &d->kernels[d->ktab[i]];
    if (k->hash == h && strcmp(k->name, name) == 0 && strcmp(k->module, module) == 0)
      return d->ktab[i];
  }
  if (d->n_kernels == OCCPROF_MAX_KERNELS_PER_DEVICE) return -1;

  if (d->n_kernels == d->cap_kernels) {
    int cap = d->cap_kernels ? 2 * d->cap_kernels : 16;
    struct kernel *ks = realloc(d->kernels, (size_t)cap * sizeof *ks);
    if (!ks) goto oom;
    d->kernels = ks;
    d->cap_kernels = cap;
  }
  struct kernel k = {0};
  k.hash = h;
  k.module = strdup(module);
  k.name = strdup(name);
  k.running_by_warps = calloc((size_t)d->limits.max_warps_per_sm + 1, sizeof *k.running_by_warps);
  if (!k.module || !k.name || !k.running_by_warps) {
    free(k.module);
    free(k.name);
    free(k.running_by_warps);
    goto oom;
  }
  d->kernels[d->n_kernels] = k;
  d->ktab[i] = d->n_kernels;
  return d->n_kernels++;
oom:
  *oom = 1;
  return -1;
}

static void kernel_run_started(struct kernel *k, int warps) {
  k->running++;
  k->running_by_warps[warps]++;
  if (warps > k->current_warps) k->current_warps = warps;
}

static void kernel_run_ended(struct kernel *k, int warps) {
  k->running--;
  if (--k->running_by_warps[warps] == 0 && warps == k->current_warps)
    while (k->current_warps > 0 && !k->running_by_warps[k->current_warps]) k->current_warps--;
}

/* ---- lifecycle ---- */

static void free_devices(struct device *devices, int n) {
  if (!devices) return;
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < devices[i].n_kernels; j++) {
      free(devices[i].kernels[j].module);
      free(devices[i].kernels[j].name);
      free(devices[i].kernels[j].running_by_warps);
    }
    free(devices[i].kernels);
  }
  free(devices);
}

occprof_t *occprof_create(int num_devices, const occprof_device_limits *limits) {
  if (num_devices < 0 || (num_devices > 0 && !limits)) return NULL;
  for (int i = 0; i < num_devices; i++)
    if (!occprof_limits_valid(&limits[i])) return NULL;

  struct occprof *o = calloc(1, sizeof *o);
  if (!o) return NULL;
  o->num_devices = num_devices;
  o->devices = calloc(num_devices ? (size_t)num_devices : 1, sizeof *o->devices);
  o->map_cap = MAP_MIN_CAP;
  o->map = calloc(o->map_cap, sizeof *o->map);
  if (!o->devices || !o->map || pthread_mutex_init(&o->lock, NULL) != 0) {
    free(o->devices);
    free(o->map);
    free(o);
    return NULL;
  }
  for (int i = 0; i < num_devices; i++) {
    struct device *d = &o->devices[i];
    d->limits = limits[i];
    memset(d->ktab, 0xff, sizeof d->ktab); /* all -1 */
  }
  return o;
}

void occprof_destroy(occprof_t *o) {
  if (!o) return;
  for (int i = 0; i < o->n_reasons; i++) free(o->reasons[i].text);
  free_devices(o->devices, o->num_devices);
  pthread_mutex_destroy(&o->lock);
  free(o->map);
  free(o);
}

/* ---- events ---- */

occprof_launch_id occprof_kernel_begin(occprof_t *o, int device, const char *module,
                                       const char *kernel, const occprof_launch_config *config) {
  if (!o) return 0;
  if (!module) module = "(unknown)";
  if (!kernel) kernel = "(unnamed)";
  occprof_launch_id id = 0;
  pthread_mutex_lock(&o->lock);

  occprof_launch_result r;
  int rc = config && valid_device(o, device)
               ? occprof_compute(&o->devices[device].limits, config, &r)
               : OCCPROF_INVALID;
  if (rc == OCCPROF_UNSCHEDULABLE) {
    o->unschedulable++;
  } else if (rc != OCCPROF_OK) {
    o->invalid_args++;
  } else {
    struct device *d = &o->devices[device];
    o->launches++;
    d->launches++;
    if (!r.missing) o->exact++;
    for (int i = 0; i < OCCPROF_NUM_INPUTS; i++)
      if (r.missing & (1u << i)) o->missing[i]++;

    int oom = 0;
    int ki = kernel_index(d, module, kernel, &oom);
    if (oom) o->internal_errors++;
    struct kernel *k = ki >= 0 ? &d->kernels[ki] : NULL;
    if (k) {
      k->launches++;
      if (!r.missing) k->exact++;
      for (int i = 0; i < OCCPROF_NUM_INPUTS; i++)
        if (r.missing & (1u << i)) k->missing[i]++;
      if (k->launches == 1 || r.warps_per_sm > k->max_warps) k->max_warps = r.warps_per_sm;
      if (k->launches == 1 || r.warps_per_sm < k->min_warps) k->min_warps = r.warps_per_sm;
      k->last_limiter = r.limiter;
    } else {
      d->untracked_launches++;
    }

    /* Ids are never reused, so a late end for an old launch can't match a new one. */
    struct run run = {++o->next_id, device, ki, r.warps_per_sm};
    if (map_insert(o, run) == 0) {
      id = run.id;
      d->running++;
      if (k) kernel_run_started(k, r.warps_per_sm);
    } else {
      o->internal_errors++; /* counted as a launch, but never shown as running */
    }
  }

  pthread_mutex_unlock(&o->lock);
  return id;
}

void occprof_kernel_end(occprof_t *o, occprof_launch_id id) {
  if (!o || !id) return;
  pthread_mutex_lock(&o->lock);
  size_t i = map_find(o, id);
  if (i == SIZE_MAX) {
    o->unknown_ends++;
  } else {
    struct run run = o->map[i];
    map_remove_at(o, i);
    struct device *d = &o->devices[run.device];
    d->running--;
    if (run.kernel >= 0) kernel_run_ended(&d->kernels[run.kernel], run.warps);
  }
  pthread_mutex_unlock(&o->lock);
}

void occprof_mark_incomplete(occprof_t *o, const char *reason) {
  if (!o) return;
  if (!reason) reason = "(unspecified)";
  pthread_mutex_lock(&o->lock);
  int i = 0;
  while (i < o->n_reasons && strcmp(o->reasons[i].text, reason) != 0) i++;
  if (i < o->n_reasons) {
    o->reasons[i].count++;
  } else if (o->n_reasons == MAX_REASONS) {
    o->reasons_dropped++;
  } else {
    char *text = strdup(reason);
    if (text)
      o->reasons[o->n_reasons++] = (struct reason){text, 1};
    else
      o->internal_errors++;
  }
  pthread_mutex_unlock(&o->lock);
}

/* ---- queries ---- */

static void summary_locked(const struct occprof *o, occprof_summary *s) {
  memset(s, 0, sizeof *s);
  s->num_devices = o->num_devices;
  s->launches = o->launches;
  s->running = o->map_count;
  s->exact = o->exact;
  memcpy(s->missing, o->missing, sizeof s->missing);
  s->invalid_args = o->invalid_args;
  s->unschedulable = o->unschedulable;
  s->unknown_ends = o->unknown_ends;
  s->internal_errors = o->internal_errors;
  s->num_reasons = o->n_reasons;
  s->reasons_dropped = o->reasons_dropped;
  s->incomplete = o->n_reasons > 0 || o->reasons_dropped > 0 || o->internal_errors > 0;
}

static void device_stats_locked(const struct device *d, occprof_device_stats *s) {
  *s = (occprof_device_stats){d->launches, d->running, d->n_kernels, d->untracked_launches};
}

static void kernel_stats_locked(const struct device *d, const struct kernel *k,
                                occprof_kernel_stats *s) {
  double max_warps = d->limits.max_warps_per_sm;
  memset(s, 0, sizeof *s);
  s->module = k->module;
  s->name = k->name;
  s->launches = k->launches;
  s->running = k->running;
  s->current = k->current_warps / max_warps;
  s->max = k->max_warps / max_warps;
  s->min = k->min_warps / max_warps;
  s->last_limiter = k->last_limiter;
  s->exact = k->exact;
  memcpy(s->missing, k->missing, sizeof s->missing);
}

int occprof_get_device_stats(const occprof_t *o, int device, occprof_device_stats *out) {
  if (!o || !out || !valid_device(o, device)) return -1;
  pthread_mutex_lock(lock_of(o));
  device_stats_locked(&o->devices[device], out);
  pthread_mutex_unlock(lock_of(o));
  return 0;
}

int occprof_get_device_limits(const occprof_t *o, int device, occprof_device_limits *out) {
  if (!o || !out || !valid_device(o, device)) return -1;
  *out = o->devices[device].limits; /* never changes after create */
  return 0;
}

int occprof_get_kernel_stats(const occprof_t *o, int device, int index, occprof_kernel_stats *out) {
  if (!o || !out || !valid_device(o, device)) return -1;
  int rc = -1;
  pthread_mutex_lock(lock_of(o));
  const struct device *d = &o->devices[device];
  if (index >= 0 && index < d->n_kernels) {
    kernel_stats_locked(d, &d->kernels[index], out);
    rc = 0;
  }
  pthread_mutex_unlock(lock_of(o));
  return rc;
}

int occprof_get_incomplete_reason(const occprof_t *o, int index, const char **text,
                                  uint64_t *count) {
  if (!o || !text || !count) return -1;
  int rc = -1;
  pthread_mutex_lock(lock_of(o));
  if (index >= 0 && index < o->n_reasons) {
    *text = o->reasons[index].text;
    *count = o->reasons[index].count;
    rc = 0;
  }
  pthread_mutex_unlock(lock_of(o));
  return rc;
}

void occprof_get_summary(const occprof_t *o, occprof_summary *out) {
  if (!out) return;
  memset(out, 0, sizeof *out);
  if (!o) return;
  pthread_mutex_lock(lock_of(o));
  summary_locked(o, out);
  pthread_mutex_unlock(lock_of(o));
}

/* ---- snapshots ---- */

void occprof_snapshot_free(occprof_snapshot *s) {
  if (!s) return;
  for (int i = 0; s->devices && i < s->summary.num_devices; i++) free(s->devices[i].kernels);
  free(s->devices);
  free(s->reasons);
  free(s);
}

occprof_snapshot *occprof_snapshot_take(const occprof_t *o) {
  if (!o) return NULL;
  occprof_snapshot *s = calloc(1, sizeof *s);
  if (!s) return NULL;
  pthread_mutex_lock(lock_of(o));
  summary_locked(o, &s->summary);
  s->devices = calloc(o->num_devices ? (size_t)o->num_devices : 1, sizeof *s->devices);
  s->reasons = calloc(o->n_reasons ? (size_t)o->n_reasons : 1, sizeof *s->reasons);
  int ok = s->devices && s->reasons;
  for (int i = 0; ok && i < o->num_devices; i++) {
    const struct device *d = &o->devices[i];
    occprof_device_snapshot *ds = &s->devices[i];
    ds->limits = d->limits;
    device_stats_locked(d, &ds->stats);
    ds->kernels = calloc(d->n_kernels ? (size_t)d->n_kernels : 1, sizeof *ds->kernels);
    if (!ds->kernels) {
      ok = 0;
      break;
    }
    for (int j = 0; j < d->n_kernels; j++) kernel_stats_locked(d, &d->kernels[j], &ds->kernels[j]);
  }
  for (int i = 0; ok && i < o->n_reasons; i++)
    s->reasons[i] = (occprof_reason){o->reasons[i].text, o->reasons[i].count};
  pthread_mutex_unlock(lock_of(o));
  if (!ok) {
    occprof_snapshot_free(s);
    return NULL;
  }
  return s;
}
