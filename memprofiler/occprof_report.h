/*
 * occprof reports: the JSON and text dumps, kernel ids, and name demangling.
 *
 * This layer only uses occprof's public snapshot API. The write functions
 * take a snapshot (one lock) and format it without holding the lock.
 */
#ifndef OCCPROF_REPORT_H
#define OCCPROF_REPORT_H

#include <stddef.h>
#include <stdio.h>

#include "occprof.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Each returns 0, or -1 on a NULL argument, out of memory, or a write error. */
int occprof_write_json(const occprof_t *o, FILE *f);
int occprof_write_text(const occprof_t *o, FILE *f);
int occprof_write_json_snapshot(const occprof_snapshot *s, FILE *f);
int occprof_write_text_snapshot(const occprof_snapshot *s, FILE *f);

/* The demangled form of an Itanium-mangled name ("_Z..."), in a malloc'd
 * string the caller frees. NULL if the name isn't mangled, no demangler
 * (__cxa_demangle) is available, or demangling fails. */
char *occprof_demangle(const char *name);

/* Writes a short, stable kernel id, "k-" plus 8 hex digits hashed from
 * module and name, into buf and returns buf. Returns NULL if buf is NULL or
 * len < OCCPROF_KERNEL_ID_LEN. A NULL module or name hashes as "(unknown)"
 * or "(unnamed)", matching occprof_kernel_begin. */
#define OCCPROF_KERNEL_ID_LEN 11
const char *occprof_kernel_id(const char *module, const char *name, char *buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif
