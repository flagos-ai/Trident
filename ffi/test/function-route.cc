// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
// Standalone runtime regression test; link with TridentFFI and tvm_ffi.
#include "trident/ffi/LaunchView.h"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>

extern "C" {
int32_t trident_kernel_args(const TVMFFIAny *, const TVMFFIAny *, void **,
                            size_t *, const char **) noexcept;
void *trident_route_create() noexcept;
void trident_route_destroy(void *) noexcept;
int32_t trident_route_clear(void *) noexcept;
}
static void check(bool condition) {
  if (!condition) {
    std::cerr << "function-route runtime check failed\n";
    std::abort();
  }
}
static void drain() {
  TVMFFIObjectHandle error = nullptr;
  TVMFFIErrorMoveFromRaised(&error);
  if (error)
    TVMFFIObjectDecRef(error);
}
static_assert(sizeof(TridentLaunchView) == 104 &&
              alignof(TridentLaunchView) == 8);
static_assert(offsetof(TridentLaunchView, owned_entry) == 0);
static_assert(offsetof(TridentLaunchView, function) == 8);
static_assert(offsetof(TridentLaunchView, grid_id) == 16);
static_assert(offsetof(TridentLaunchView, abi_id) == 24);
static_assert(offsetof(TridentLaunchView, block_x) == 32);
static_assert(offsetof(TridentLaunchView, block_y) == 40);
static_assert(offsetof(TridentLaunchView, block_z) == 48);
static_assert(offsetof(TridentLaunchView, cluster_x) == 56);
static_assert(offsetof(TridentLaunchView, cluster_y) == 64);
static_assert(offsetof(TridentLaunchView, cluster_z) == 72);
static_assert(offsetof(TridentLaunchView, shared_bytes) == 80);
static_assert(offsetof(TridentLaunchView, kind) == 88);
static_assert(offsetof(TridentLaunchView, device) == 96);

static void testLaunchRecords(int32_t count, int64_t hash) {
  using namespace tvm::ffi;
  auto fake =
      Function::GetGlobalRequired("trident.runtime.make_fake_kernel_entry");
  auto make = Function::GetGlobalRequired("trident.runtime.make_launch_record");
  constexpr int32_t device = 1;
  auto kernel = fake(1234, device, 90);
  auto record = [&](const Any &k, int grid = 2) {
    return make(k, grid, -1, Array<int64_t>{32, 2, 1}, Array<int64_t>{2, 1, 1},
                1024, 1, Array<int64_t>{2, 0}, 3)
        .cast<ObjectRef>();
  };
  for (int64_t invalid : {-1, 3, 65536}) {
    try {
      make(kernel, 0, -1, Array<int64_t>{32, 1, 1}, Array<int64_t>{1, 1, 1}, 0,
           0, Array<int64_t>{invalid}, 3);
      check(false);
    } catch (const std::exception &) {
      drain();
    }
  }
  auto a = record(kernel), same = record(kernel), b = record(kernel, 3),
       other = record(fake(1234, device, 90));
  auto *state = trident_route_create();
  check(state != nullptr);
  int64_t key[20] = {};
  auto install = [&](const ObjectRef &r) {
    auto value = AnyView(r).CopyToTVMFFIAny();
    return trident_route_install_v3(state, hash, key, count, &value);
  };
  auto error = [](int result) {
    check(result == -1);
    TVMFFIObjectHandle err = nullptr;
    TVMFFIErrorMoveFromRaised(&err);
    check(err != nullptr);
    TVMFFIObjectDecRef(err);
  };
  auto miss = [&](void *map, int64_t h, const int64_t *words, int size,
                  int code) {
    TridentLaunchView v, zero{};
    std::memset(&v, 0xff, sizeof(v));
    int result = trident_route_lookup_v3(map, h, words, size, &v);
    check(result == code && std::memcmp(&v, &zero, sizeof(v)) == 0);
    if (code == -1)
      error(result);
  };
  auto hit = [&](int64_t h, int grid) {
    TridentLaunchView v{};
    check(trident_route_lookup_v3(state, h, key, count, &v) == 0);
    check(v.owned_entry && v.function == reinterpret_cast<void *>(1234) &&
          v.grid_id == grid && v.abi_id == -1 && v.block_x == 32 &&
          v.block_y == 2 && v.block_z == 1 && v.cluster_x == 2 &&
          v.cluster_y == 1 && v.cluster_z == 1 && v.shared_bytes == 1024 &&
          v.kind == 1 && v.device == device);
    return v.owned_entry;
  };
  auto release = [](void *lease) {
    const uint16_t *slots = nullptr;
    int32_t n = 0;
    check(trident_route_slot_map_v3(lease, &slots, &n) == 0 && n == 2 &&
          slots[0] == 2 && slots[1] == 0);
    trident_route_release_v3(lease);
  };
  auto value = AnyView(a).CopyToTVMFFIAny();
  miss(nullptr, hash, key, count, -1);
  miss(state, hash, nullptr, count, -1);
  miss(state, hash, key, 0, -1);
  error(trident_route_lookup_v3(state, hash, key, count, nullptr));
  error(trident_route_clear(nullptr));
  error(trident_route_install_v3(nullptr, hash, key, count, &value));
  error(trident_route_install_v3(state, hash, nullptr, count, &value));
  error(trident_route_install_v3(state, hash, key, -1, &value));
  error(trident_route_install_v3(state, hash, key, count, nullptr));
  auto invalid = value;
  invalid.v_obj = nullptr;
  error(trident_route_install_v3(state, hash, key, count, &invalid));
  error(install(kernel.cast<ObjectRef>()));
  miss(state, hash, key, count, 1);

  auto fixed = make(kernel, 0, 1, Array<int64_t>{32, 1, 1},
                    Array<int64_t>{1, 1, 1}, 0, 0)
                   .cast<ObjectRef>();
  check(install(fixed) == 0);
  TridentLaunchView direct{};
  check(trident_route_lookup_v3(state, hash, key, count, &direct) == 0);
  check(direct.abi_id == 1 && direct.kind == 0 && direct.shared_bytes == 0);
  const uint16_t *slots = nullptr;
  int32_t n = 0;
  error(trident_route_slot_map_v3(direct.owned_entry, &slots, &n));
  trident_route_release_v3(direct.owned_entry);
  check(trident_route_clear(state) == 0);
  auto refs = a.use_count();
  check(install(a) == 0 && install(same) == 0);
  error(trident_route_install_v3(state, hash, key, count - 1, &value));
  miss(state, hash, key, count - 1, -1);

  // Only the last word differs, including for heap-stored keys.
  key[count - 1] = 1;
  miss(state, hash, key, count, 1);
  check(install(b) == 0 && install(b) == 0);
  // Probe past the second entry across signed and unsigned boundaries.
  int64_t adjacent = static_cast<int64_t>(static_cast<uint64_t>(hash) + 1);
  key[count - 1] = 2;
  check(trident_route_install_v3(state, adjacent, key, count, &value) == 0);
  release(hit(adjacent, 2));
  key[count - 1] = 1;
  release(hit(hash, 3));
  key[count - 1] = 0;
  auto lease = hit(hash, 2);
  key[count - 1] = 1;
  error(install(a));
  key[count - 1] = 0;
  miss(state, hash, key, count, 1);
  key[count - 1] = 1;
  miss(state, hash, key, count, 1);
  key[count - 1] = 2;
  miss(state, adjacent, key, count, 1);
  check(a.use_count() == refs + 1);
  release(lease);
  check(a.use_count() == refs);
  check(install(a) == 0);
  error(install(other));
  miss(state, hash, key, count, 1);
  // Conflict and explicit clear both reset the expected key length.
  check(trident_route_install_v3(state, hash, key, 1, &value) == 0);
  TridentLaunchView single{};
  check(trident_route_lookup_v3(state, hash, key, 1, &single) == 0);
  release(single.owned_entry);
  check(trident_route_clear(state) == 0);
  check(install(a) == 0);
  lease = hit(hash, 2);
  check(trident_route_clear(state) == 0);
  check(install(a) == 0);
  auto lease2 = hit(hash, 2);
  trident_route_destroy(state);
  check(a.use_count() == refs + 2);
  release(lease);
  release(lease2);
  check(a.use_count() == refs);
  trident_route_release_v3(nullptr);
}

static void testKernelArgs() {
  using namespace tvm::ffi;
  for (size_t n : {1, 7, 8, 32}) {
    Bytes binary(std::string(n, '\0').data(), n);
    String name(std::string(n, 'x').data(), n);
    auto image = AnyView(binary).CopyToTVMFFIAny();
    auto symbol = AnyView(name).CopyToTVMFFIAny();
    void *data;
    size_t size;
    const char *cstr;
    check(trident_kernel_args(&image, &symbol, &data, &size, &cstr) == 0);
    check(size == n && std::memcmp(data, binary.data(), n) == 0);
    check(std::strcmp(cstr, name.c_str()) == 0);
    if (n <= 7)
      check(data == image.v_bytes && cstr == symbol.v_bytes);
    String invalid(std::string(n, '\0'));
    symbol = AnyView(invalid).CopyToTVMFFIAny();
    check(trident_kernel_args(&image, &symbol, &data, &size, &cstr) == -1);
    drain();
  }
}

int main() {
  testKernelArgs();
  testLaunchRecords(2, 42);
  testLaunchRecords(16, INT64_MAX);
  testLaunchRecords(20, -1);
  trident_route_destroy(nullptr);
  std::cout << "function-route runtime checks passed\n";
}
