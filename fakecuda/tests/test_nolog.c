#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

static int failures;
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
  else printf("ok   %s\n", #cond); } while (0)

static char dir[] = "/tmp/fakecuda-nolog-XXXXXX";

static long size_after_writes(const char *name) {
  char path[256];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return -1;
  struct iovec iov[2] = {{"ab", 2}, {"cd", 2}};
  int ok = write(fd, "hello", 5) == 5 && pwrite(fd, "xy", 2, 5) == 2 && writev(fd, iov, 2) == 4;
  close(fd);
  struct stat st;
  long size = stat(path, &st) == 0 ? (long)st.st_size : -1;
  unlink(path);
  return ok ? size : -2;
}

int main(void) {
  if (!mkdtemp(dir)) return 1;
  CHECK(size_after_writes("run.log") == 0);
  CHECK(size_after_writes("data.bin") == 9);
  CHECK(size_after_writes("run.log") == 0);
  rmdir(dir);
  return failures != 0;
}
