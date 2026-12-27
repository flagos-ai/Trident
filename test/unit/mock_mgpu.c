// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Use a file so the test doesn't hold a second dlopen reference to this DSO.
static void event(char code) {
  FILE *file = fopen(EVENTS, "a");
  fputc(code, file);
  fclose(file);
}

static int module, function;

void *mgpuModuleLoad(void *data, size_t size) {
  event('L');
  if ((size == 3 && !memcmp(data, "a\0b", 3)) ||
      (size == 10 && !memcmp(data, "0123456789", 10)))
    return &module;
  return NULL;
}

void *mgpuModuleGetFunction(void *handle, const char *name) {
  event('G');
  if (handle == &module && (!strcmp(name, "f") || !strcmp(name, "long_function")))
    return &function;
  return NULL;
}

void mgpuModuleUnload(void *handle) { event(handle == &module ? 'U' : '!'); }

void mgpuLaunchKernel(void *fn, intptr_t gx, intptr_t gy, intptr_t gz,
                      intptr_t bx, intptr_t by, intptr_t bz, int32_t shared,
                      void *stream, void **args, void **extra, size_t count) {
  event(fn == &function && gx == 1 && bx == 32 && shared == 512 ? 'K' : '!');
}
