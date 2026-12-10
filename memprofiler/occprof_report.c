#define _GNU_SOURCE /* RTLD_DEFAULT on glibc */
#include "occprof_report.h"

#include <dlfcn.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#ifndef RTLD_DEFAULT
#define RTLD_DEFAULT ((void *)0)
#endif

#define TEXT_TOP_KERNELS 20 /* per device */
#define TEXT_NAME_WIDTH 80

/* ---- kernel ids ---- */

const char *occprof_kernel_id(const char *module, const char *name, char *buf, size_t len) {
  if (!buf || len < OCCPROF_KERNEL_ID_LEN) return NULL;
  if (!module) module = "(unknown)";
  if (!name) name = "(unnamed)";
  /* 32-bit FNV-1a over module, a byte that can't appear in a C string, then name */
  uint32_t h = 0x811c9dc5u;
  for (const char *p = module; *p; p++) h = (h ^ (unsigned char)*p) * 0x01000193u;
  h = (h ^ 0xffu) * 0x01000193u;
  for (const char *p = name; *p; p++) h = (h ^ (unsigned char)*p) * 0x01000193u;
  snprintf(buf, len, "k-%08" PRIx32, h);
  return buf;
}

/* ---- demangling ---- */

typedef char *(*demangle_fn)(const char *mangled, char *buf, size_t *len, int *status);

static demangle_fn demangler;
static pthread_once_t demangler_once = PTHREAD_ONCE_INIT;

static void find_demangler(void) {
  /* Already linked in (any C++ program), else try the usual runtime libraries. */
  static const char *const libs[] = {"libstdc++.so.6", "libc++abi.so.1", "libc++abi.dylib",
                                     "/usr/lib/libc++abi.dylib"};
  void *sym = dlsym(RTLD_DEFAULT, "__cxa_demangle");
  for (size_t i = 0; !sym && i < sizeof libs / sizeof *libs; i++) {
    void *h = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
    if (h) sym = dlsym(h, "__cxa_demangle"); /* handle kept open for the process lifetime */
  }
  /* ISO C has no object-to-function pointer conversion; POSIX guarantees this works. */
  memcpy(&demangler, &sym, sizeof demangler);
}

char *occprof_demangle(const char *name) {
  if (!name || strncmp(name, "_Z", 2) != 0) return NULL;
  pthread_once(&demangler_once, find_demangler);
  if (!demangler) return NULL;
  int status = -1;
  char *out = demangler(name, NULL, NULL, &status);
  if (status != 0) {
    free(out);
    return NULL;
  }
  return out;
}

/* ---- shared helpers ---- */

/* Kernel indices by launch count, most first; ties keep first-seen order. */
struct order {
  uint64_t launches;
  int index;
};

static int by_launches_desc(const void *a, const void *b) {
  const struct order *x = a, *y = b;
  if (x->launches != y->launches) return x->launches < y->launches ? 1 : -1;
  return (x->index > y->index) - (x->index < y->index);
}

/* NULL on out of memory, or when there are no kernels. */
static struct order *kernel_order(const occprof_device_snapshot *d) {
  int n = d->stats.num_kernels;
  if (n <= 0) return NULL;
  struct order *ord = malloc((size_t)n * sizeof *ord);
  if (!ord) return NULL;
  for (int i = 0; i < n; i++) ord[i] = (struct order){d->kernels[i].launches, i};
  qsort(ord, (size_t)n, sizeof *ord, by_launches_desc);
  return ord;
}

static const char *basename_of(const char *path) {
  const char *slash = strrchr(path, '/');
  return slash ? slash + 1 : path;
}

/* ---- JSON ---- */

static void json_string(FILE *f, const char *s) {
  fputc('"', f);
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\')
      fprintf(f, "\\%c", c);
    else if (c < 0x20)
      fprintf(f, "\\u%04x", c);
    else
      fputc(c, f);
  }
  fputc('"', f);
}

static void json_missing(FILE *f, const uint64_t missing[OCCPROF_NUM_INPUTS]) {
  fputc('{', f);
  for (int i = 0; i < OCCPROF_NUM_INPUTS; i++)
    fprintf(f, "%s\"%s\": %" PRIu64, i ? ", " : "", occprof_input_name((occprof_input)i),
            missing[i]);
  fputc('}', f);
}

static void json_kernel(FILE *f, const occprof_kernel_stats *k) {
  char id[OCCPROF_KERNEL_ID_LEN];
  char *display = occprof_demangle(k->name);
  fprintf(f, "{\"id\": \"%s\", \"module\": ",
          occprof_kernel_id(k->module, k->name, id, sizeof id));
  json_string(f, k->module);
  fputs(", \"name\": ", f);
  json_string(f, k->name);
  fputs(", \"display_name\": ", f);
  json_string(f, display ? display : k->name);
  free(display);
  fprintf(f,
          ", \"launches\": %" PRIu64 ", \"running\": %" PRIu64 ", \"current_occupancy\": %.6f"
          ", \"max_occupancy\": %.6f, \"min_occupancy\": %.6f, \"last_limiter\": \"%s\""
          ", \"exact_launches\": %" PRIu64 ", \"missing_inputs\": ",
          k->launches, k->running, k->current, k->max, k->min,
          occprof_limiter_name(k->last_limiter), k->exact);
  json_missing(f, k->missing);
  fputc('}', f);
}

int occprof_write_json_snapshot(const occprof_snapshot *snap, FILE *f) {
  if (!snap || !f) return -1;
  const occprof_summary *s = &snap->summary;
  int rc = 0;

  fprintf(f, "{\n");
  fprintf(f, "  \"format_version\": 4,\n");
  fprintf(f, "  \"complete\": %s,\n", s->incomplete ? "false" : "true");
  fprintf(f, "  \"num_devices\": %d,\n", s->num_devices);
  fprintf(f, "  \"launches\": %" PRIu64 ",\n", s->launches);
  fprintf(f, "  \"running\": %" PRIu64 ",\n", s->running);
  fprintf(f, "  \"exact_launches\": %" PRIu64 ",\n", s->exact);
  fprintf(f, "  \"missing_inputs\": ");
  json_missing(f, s->missing);
  fprintf(f, ",\n");

  fprintf(f, "  \"devices\": [");
  for (int i = 0; i < s->num_devices; i++) {
    const occprof_device_snapshot *d = &snap->devices[i];
    fprintf(f,
            "%s\n    {\"device\": %d, \"compute_capability\": \"%d.%d\", \"sm_count\": %d, "
            "\"max_warps_per_sm\": %d, \"launches\": %" PRIu64 ", \"running\": %" PRIu64
            ", \"untracked_kernel_launches\": %" PRIu64 ",\n     \"kernels\": [",
            i ? "," : "", i, d->limits.cc_major, d->limits.cc_minor, d->limits.sm_count,
            d->limits.max_warps_per_sm, d->stats.launches, d->stats.running,
            d->stats.untracked_launches);
    struct order *ord = kernel_order(d);
    if (!ord && d->stats.num_kernels > 0) rc = -1; /* out of memory: first-seen order */
    for (int j = 0; j < d->stats.num_kernels; j++) {
      fprintf(f, "%s\n       ", j ? "," : "");
      json_kernel(f, &d->kernels[ord ? ord[j].index : j]);
    }
    free(ord);
    fprintf(f, "%s]}", d->stats.num_kernels ? "\n     " : "");
  }
  fprintf(f, "%s],\n", s->num_devices ? "\n  " : "");

  fprintf(f, "  \"incomplete_reasons\": [");
  for (int i = 0; i < s->num_reasons; i++) {
    fprintf(f, "%s\n    {\"reason\": ", i ? "," : "");
    json_string(f, snap->reasons[i].text);
    fprintf(f, ", \"count\": %" PRIu64 "}", snap->reasons[i].count);
  }
  fprintf(f, "%s],\n", s->num_reasons ? "\n  " : "");
  fprintf(f, "  \"incomplete_reasons_dropped\": %" PRIu64 ",\n", s->reasons_dropped);

  fprintf(f,
          "  \"anomalies\": {\"invalid_args\": %" PRIu64 ", \"unschedulable_launches\": %" PRIu64
          ", \"unknown_ends\": %" PRIu64 ", \"internal_errors\": %" PRIu64 "}\n",
          s->invalid_args, s->unschedulable, s->unknown_ends, s->internal_errors);
  fprintf(f, "}\n");
  return ferror(f) ? -1 : rc;
}

/* ---- text ---- */

static const char *fmt_pct(char *buf, size_t len, double v) {
  snprintf(buf, len, "%.1f%%", 100 * v);
  return buf;
}

/* Prints "<label>name (n), ..." for inputs in [from, to) that any launch was missing. */
static void text_missing(FILE *f, const uint64_t missing[OCCPROF_NUM_INPUTS], const char *label,
                         int from, int to) {
  int any = 0;
  for (int i = from; i < to; i++) {
    if (!missing[i]) continue;
    fprintf(f, "%s%s (%" PRIu64 ")", any ? ", " : label, occprof_input_name((occprof_input)i),
            missing[i]);
    any = 1;
  }
  if (any) fputc('\n', f);
}

static void text_kernel(FILE *f, const occprof_kernel_stats *k) {
  char id[OCCPROF_KERNEL_ID_LEN], cur[16], max[16], min[16], label[TEXT_NAME_WIDTH + 1];
  char *display = occprof_demangle(k->name);
  int n = snprintf(label, sizeof label, "%s: %s", basename_of(k->module),
                   display ? display : k->name);
  free(display);
  if (n >= (int)sizeof label) memcpy(label + sizeof label - 4, "...", 4);
  fprintf(f, "    %-10s  %9" PRIu64 "  %7" PRIu64 "  %7s  %7s  %7s  %-13s  %s\n",
          occprof_kernel_id(k->module, k->name, id, sizeof id), k->launches, k->running,
          k->running ? fmt_pct(cur, sizeof cur, k->current) : "-", fmt_pct(max, sizeof max, k->max),
          fmt_pct(min, sizeof min, k->min), occprof_limiter_name(k->last_limiter), label);
}

int occprof_write_text_snapshot(const occprof_snapshot *snap, FILE *f) {
  if (!snap || !f) return -1;
  const occprof_summary *s = &snap->summary;
  int rc = 0;

  fprintf(f, "occprof: %d device%s, %" PRIu64 " launch%s, %" PRIu64 " running%s\n",
          s->num_devices, s->num_devices == 1 ? "" : "s", s->launches,
          s->launches == 1 ? "" : "es", s->running,
          s->incomplete ? "  [INCOMPLETE: some launches not seen]" : "");
  fprintf(f, "  (theoretical occupancy per SM; current = highest among running launches;\n"
             "   inputs complete for %" PRIu64 " of %" PRIu64
             " launches, the rest are upper bounds)\n",
          s->exact, s->launches);

  for (int i = 0; i < s->num_devices; i++) {
    const occprof_device_snapshot *d = &snap->devices[i];
    int nk = d->stats.num_kernels;
    fprintf(f, "  device %d (cc %d.%d, %d SMs): %" PRIu64 " launch%s, %" PRIu64
               " running, %d kernel%s\n",
            i, d->limits.cc_major, d->limits.cc_minor, d->limits.sm_count, d->stats.launches,
            d->stats.launches == 1 ? "" : "es", d->stats.running, nk, nk == 1 ? "" : "s");
    if (nk > 0) {
      struct order *ord = kernel_order(d);
      if (!ord) rc = -1; /* out of memory: first-seen order */
      int shown = nk < TEXT_TOP_KERNELS ? nk : TEXT_TOP_KERNELS;
      fprintf(f, "    %-10s  %9s  %7s  %7s  %7s  %7s  %-13s  %s\n", "id", "launches", "running",
              "current", "max", "min", "last limiter", "kernel");
      for (int j = 0; j < shown; j++) text_kernel(f, &d->kernels[ord ? ord[j].index : j]);
      if (shown < nk) fprintf(f, "    ... %d more kernel%s\n", nk - shown, nk - shown == 1 ? "" : "s");
      free(ord);
    }
    if (d->stats.untracked_launches)
      fprintf(f, "    %" PRIu64 " launches of kernels beyond the first %d are not broken out\n",
              d->stats.untracked_launches, OCCPROF_MAX_KERNELS_PER_DEVICE);
  }

  text_missing(f, s->missing, "  missing inputs (upper bounds), launches: ", 0,
               OCCPROF_NUM_OCCUPANCY_INPUTS);
  text_missing(f, s->missing, "  unchecked limits, launches: ", OCCPROF_NUM_OCCUPANCY_INPUTS,
               OCCPROF_NUM_INPUTS);

  for (int i = 0; i < s->num_reasons; i++)
    fprintf(f, "  incomplete: %s (x%" PRIu64 ")\n", snap->reasons[i].text, snap->reasons[i].count);
  if (s->reasons_dropped)
    fprintf(f, "  incomplete: %" PRIu64 " more reasons not recorded\n", s->reasons_dropped);
  if (s->internal_errors)
    fprintf(f, "  incomplete: profiler ran out of memory %" PRIu64 " times\n", s->internal_errors);

  if (s->invalid_args || s->unschedulable || s->unknown_ends)
    fprintf(f,
            "  anomalies: %" PRIu64 " invalid args, %" PRIu64 " unschedulable launches, %" PRIu64
            " unknown ends\n",
            s->invalid_args, s->unschedulable, s->unknown_ends);
  else
    fprintf(f, "  anomalies: none\n");
  return ferror(f) ? -1 : rc;
}

/* ---- from a live profiler ---- */

int occprof_write_json(const occprof_t *o, FILE *f) {
  if (!o || !f) return -1;
  occprof_snapshot *s = occprof_snapshot_take(o);
  if (!s) return -1;
  int rc = occprof_write_json_snapshot(s, f);
  occprof_snapshot_free(s);
  return rc;
}

int occprof_write_text(const occprof_t *o, FILE *f) {
  if (!o || !f) return -1;
  occprof_snapshot *s = occprof_snapshot_take(o);
  if (!s) return -1;
  int rc = occprof_write_text_snapshot(s, f);
  occprof_snapshot_free(s);
  return rc;
}
