#define _GNU_SOURCE
#include "fakecuda.h"
#include <dlfcn.h>
#include <fnmatch.h>
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

#define MAX_PATTERNS 32

static ssize_t (*real_write)(int, const void *, size_t);
static ssize_t (*real_pwrite)(int, const void *, size_t, off_t);
static ssize_t (*real_pwrite64)(int, const void *, size_t, off64_t);
static ssize_t (*real_writev)(int, const struct iovec *, int);

static char *patterns[MAX_PATTERNS];
static int npatterns;

#define LOGGED_FDS 4096
static unsigned char logged[LOGGED_FDS];
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void nolog_init(void) {
  real_write = dlsym(RTLD_NEXT, "write");
  real_pwrite = dlsym(RTLD_NEXT, "pwrite");
  real_pwrite64 = dlsym(RTLD_NEXT, "pwrite64");
  real_writev = dlsym(RTLD_NEXT, "writev");

  const char *env = getenv("FAKECUDA_NOLOG");
  if (!env || !*env) return;
  char *list = strdup(env);
  if (!list) return;
  for (char *save, *p = strtok_r(list, ":", &save); p && npatterns < MAX_PATTERNS;
       p = strtok_r(NULL, ":", &save))
    patterns[npatterns++] = p;
}

static int should_drop(int fd) {
  pthread_once(&once, nolog_init);
  if (!npatterns || fd < 0) return 0;

  char link[64], path[PATH_MAX];
  snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
  ssize_t n = readlink(link, path, sizeof path - 1);
  if (n < 0) return 0;
  path[n] = 0;

  int drop = 0;
  for (int i = 0; i < npatterns && !drop; i++) drop = fnmatch(patterns[i], path, 0) == 0;
  if (fake_log && fd < LOGGED_FDS && logged[fd] != drop) {
    logged[fd] = drop;
    if (drop) FAKE_LOG("nolog: dropping writes to fd %d (%s)", fd, path);
  }
  return drop;
}

ssize_t write(int fd, const void *buf, size_t count) {
  if (should_drop(fd)) return count;
  return real_write(fd, buf, count);
}

ssize_t pwrite(int fd, const void *buf, size_t count, off_t off) {
  if (should_drop(fd)) return count;
  return real_pwrite(fd, buf, count, off);
}

ssize_t pwrite64(int fd, const void *buf, size_t count, off64_t off) {
  if (should_drop(fd)) return count;
  return real_pwrite64(fd, buf, count, off);
}

ssize_t writev(int fd, const struct iovec *iov, int iovcnt) {
  if (should_drop(fd)) {
    ssize_t total = 0;
    for (int i = 0; i < iovcnt; i++) total += iov[i].iov_len;
    return total;
  }
  return real_writev(fd, iov, iovcnt);
}
