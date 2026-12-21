// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
// Standalone runtime regression test; link with TridentFFI and tvm_ffi.
#include "trident/ffi/Exception.h"
#include "trident/ffi/LaunchView.h"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string_view>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>

extern "C" {
void *trident_route_create() noexcept;
void trident_route_destroy(void *) noexcept;
int32_t trident_route_clear(void *) noexcept;
int32_t trident_route_install_v2(void *, int64_t, const int64_t *, int32_t,
                                 const TVMFFIAny *) noexcept;
int32_t trident_route_try_call_v2(void *, int64_t, const int64_t *, int32_t,
                                  const TVMFFIAny *, int32_t,
                                  TVMFFIAny *) noexcept;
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
static TVMFFIAny view(const tvm::ffi::Function &fn) {
  return tvm::ffi::AnyView(fn).CopyToTVMFFIAny();
}

static void testFullKeys() {
  void *state = trident_route_create();
  check(state != nullptr);
  const int64_t a[] = {91, 1}, b[] = {91, 0}, c[] = {91, 2}, d[] = {92, 0};
  int callsA = 0, callsB = 0;
  auto fnA = tvm::ffi::Function::FromTyped([&]() { ++callsA; });
  auto fnB = tvm::ffi::Function::FromTyped([&]() { ++callsB; });
  auto anyA = view(fnA), anyB = view(fnB);
  auto hit = [&](int64_t hash, const int64_t *words,
                 const tvm::ffi::Function &expected, int32_t count = 2) {
    auto refs = expected.use_count();
    int &calls = expected.same_as(fnA) ? callsA : callsB;
    int before = calls;
    TVMFFIAny out{};
    check(trident_route_try_call_v2(state, hash, words, count, nullptr, 0,
                                    &out) == 0);
    check(out.type_index == kTVMFFINone && out.zero_padding == 0 &&
          out.v_int64 == 0);
    check(calls == before + 1);
    check(expected.use_count() == refs);
  };
  auto noHit = [&](void *map, int64_t hash, const int64_t *words, int32_t count,
                   int32_t status) {
    TVMFFIAny out = anyA;
    out.zero_padding = 42;
    check(trident_route_try_call_v2(map, hash, words, count, nullptr, 0,
                                    &out) == status);
    check(out.type_index == kTVMFFINone && out.zero_padding == 0 &&
          out.v_int64 == 0);
    if (status == -1)
      drain();
  };
  auto error = [](int32_t status) {
    check(status == -1);
    drain();
  };
  noHit(nullptr, 42, a, 2, -1);
  noHit(state, 42, nullptr, 2, -1);
  noHit(state, 42, a, 0, -1);
  TVMFFIAny invalidOut{};
  error(trident_route_try_call_v2(state, 42, a, 2, nullptr, 0, nullptr));
  error(trident_route_try_call_v2(state, 42, a, 2, nullptr, -1, &invalidOut));
  error(trident_route_try_call_v2(state, 42, a, 2, nullptr, 1, &invalidOut));
  error(trident_route_install_v2(nullptr, 42, a, 2, &anyA));
  error(trident_route_install_v2(state, 42, nullptr, 2, &anyA));
  error(trident_route_install_v2(state, 42, a, -1, &anyA));
  error(trident_route_install_v2(state, 42, a, 2, nullptr));
  TVMFFIAny invalid{};
  error(trident_route_install_v2(state, 42, a, 2, &invalid));
  invalid.type_index = kTVMFFIFunction;
  error(trident_route_install_v2(state, 42, a, 2, &invalid));

  for (int64_t hash : {int64_t{42}, INT64_MAX, int64_t{-1}}) {
    // Exercise both the signed boundary and unsigned wraparound.
    int64_t adjacent = static_cast<int64_t>(static_cast<uint64_t>(hash) + 1);
    check(trident_route_install_v2(state, hash, a, 2, &anyA) == 0);
    check(trident_route_install_v2(state, hash, b, 2, &anyB) == 0);
    check(trident_route_install_v2(state, hash, b, 2, &anyB) == 0);
    check(trident_route_install_v2(state, adjacent, d, 2, &anyA) == 0);
    error(trident_route_install_v2(state, hash, a, 1, &anyA));
    noHit(state, hash, a, 1, -1);
    callsA = callsB = 0;
    hit(hash, a, fnA);
    hit(hash, b, fnB);
    noHit(state, hash, c, 2, 1);
    hit(adjacent, d, fnA);
    check(callsA == 2 && callsB == 1);

    error(trident_route_install_v2(state, hash, b, 2, &anyA));
    noHit(state, hash, a, 2, 1);
    noHit(state, hash, b, 2, 1);
    noHit(state, adjacent, d, 2, 1);
    check(trident_route_install_v2(state, hash, b, 1, &anyB) == 0);
    hit(hash, b, fnB, 1);
    check(trident_route_clear(state) == 0);
    noHit(state, hash, b, 1, 1);
  }
  // Same hash and first 19 words. Only the last heap-stored word differs.
  int64_t longKey[20] = {};
  callsA = callsB = 0;
  check(trident_route_install_v2(state, 42, longKey, 20, &anyA) == 0);
  hit(42, longKey, fnA, 20);
  longKey[19] = 1;
  noHit(state, 42, longKey, 20, 1);
  check(trident_route_install_v2(state, 42, longKey, 20, &anyB) == 0);
  hit(42, longKey, fnB, 20);
  longKey[19] = 0;
  hit(42, longKey, fnA, 20);
  check(callsA == 2 && callsB == 1);
  check(trident_route_clear(state) == 0);

  // Destruction on conflict can reenter the map and replace the raised error.
  bool released = false;
  {
    auto owner = std::shared_ptr<int>(new int(0), [&](int *value) {
      released = true;
      noHit(state, 42, a, 1, 1);
      TVMFFIErrorSetRaisedFromCStr("RuntimeError", "destructor error");
      delete value;
    });
    auto retained = tvm::ffi::Function::FromTyped([owner]() {});
    auto retainedAny = view(retained);
    check(trident_route_install_v2(state, 42, a, 2, &retainedAny) == 0);
  }
  check(!released);
  check(trident_route_install_v2(state, 42, a, 2, &anyB) == -1);
  check(released);
  TVMFFIObjectHandle raised = nullptr;
  TVMFFIErrorMoveFromRaised(&raised);
  check(raised != nullptr);
  auto message = TVMFFIErrorGetCellPtr(raised)->message;
  check(std::string_view(message.data, message.size) ==
        "trident route map conflict for key");
  TVMFFIObjectDecRef(raised);
  trident_route_destroy(state);
}

static int32_t install(void *state, int64_t key, const TVMFFIAny *fn) {
  return trident_route_install_v2(state, key, &key, 1, fn);
}

static int32_t tryCall(void *state, int64_t key, TVMFFIAny *out) {
  return trident_route_try_call_v2(state, key, &key, 1, nullptr, 0, out);
}

static void testLauncherErrors() {
  void *state = trident_route_create();
  const int64_t key = 123;
  TVMFFIObjectHandle handle = nullptr;
  auto launcher = [](void *, const TVMFFIAny *args, int32_t nargs,
                     TVMFFIAny *result) {
    check(nargs == 1 && args[0].type_index == kTVMFFIInt);
    auto owner = std::shared_ptr<int>(new int(0), [](int *p) {
      delete p;
      TVMFFIErrorSetRaisedFromCStr("RuntimeError", "destructor error");
    });
    auto unexpected = tvm::ffi::Function::FromTyped([owner]() {});
    *result = view(unexpected);
    TVMFFIObjectIncRef(result->v_obj);
    if (args[0].v_int64 == 2)
      TVMFFIErrorSetRaisedFromCStr("ValueError", "launcher error");
    return args[0].v_int64 == 0 ? 0 : -1;
  };
  check(TVMFFIFunctionCreate(nullptr, launcher, nullptr, &handle) == 0);
  TVMFFIAny fn{};
  fn.type_index = kTVMFFIFunction;
  fn.v_obj = static_cast<TVMFFIObject *>(handle);
  check(install(state, key, &fn) == 0);
  TVMFFIObjectDecRef(handle);
  auto expect = [&](int mode, std::string_view kind, std::string_view message) {
    TVMFFIAny arg{}, out{};
    arg.type_index = kTVMFFIInt;
    arg.v_int64 = mode;
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "stale");
    check(trident_route_try_call_v2(state, key, &key, 1, &arg, 1, &out) == -1);
    check(out.type_index == kTVMFFINone);
    TVMFFIObjectHandle error = nullptr;
    TVMFFIErrorMoveFromRaised(&error);
    check(error != nullptr);
    auto *cell = TVMFFIErrorGetCellPtr(error);
    check(std::string_view(cell->kind.data, cell->kind.size) == kind);
    check(std::string_view(cell->message.data, cell->message.size) == message);
    TVMFFIObjectDecRef(error);
  };
  expect(0, "TypeError", "trident launcher returned unexpected non-None value");
  expect(1, "RuntimeError", "trident launcher returned non-zero status");
  expect(2, "ValueError", "launcher error");
  trident_route_destroy(state);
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

static void testLaunchRecords(int32_t count) {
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
  auto fn = Function::FromTyped([] {});
  auto fnAny = view(fn);
  auto *state = trident_route_create();
  int64_t key[20] = {};
  auto install = [&](const ObjectRef &r) {
    auto value = AnyView(r).CopyToTVMFFIAny();
    return trident_route_install_v3(state, -1, key, count, &value);
  };
  auto error = [](int result) {
    check(result == -1);
    TVMFFIObjectHandle err = nullptr;
    TVMFFIErrorMoveFromRaised(&err);
    check(err != nullptr);
    TVMFFIObjectDecRef(err);
  };
  auto miss = [&](int size, int code) {
    TridentLaunchView v, zero{};
    std::memset(&v, 0xff, sizeof(v));
    int result = trident_route_lookup_v3(state, -1, key, size, &v);
    check(result == code && std::memcmp(&v, &zero, sizeof(v)) == 0);
    if (code == -1)
      error(result);
  };
  auto hit = [&](int grid) {
    TridentLaunchView v{};
    check(trident_route_lookup_v3(state, -1, key, count, &v) == 0);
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
  miss(count, 1);
  error(install(fn));
  check(trident_route_install_v2(state, -1, key, count, &fnAny) == 0);
  error(install(a));
  miss(count, -1);
  check(trident_route_clear(state) == 0);
  auto fixed = make(kernel, 0, 1, Array<int64_t>{32, 1, 1},
                    Array<int64_t>{1, 1, 1}, 0, 0)
                   .cast<ObjectRef>();
  check(install(fixed) == 0);
  TridentLaunchView direct{};
  check(trident_route_lookup_v3(state, -1, key, count, &direct) == 0);
  check(direct.abi_id == 1 && direct.kind == 0 && direct.shared_bytes == 0);
  const uint16_t *slots = nullptr;
  int32_t n = 0;
  error(trident_route_slot_map_v3(direct.owned_entry, &slots, &n));
  trident_route_release_v3(direct.owned_entry);
  check(trident_route_clear(state) == 0);
  auto refs = a.use_count();
  check(install(a) == 0 && install(same) == 0);
  error(trident_route_install_v2(state, 42, key, count, &fnAny));
  TVMFFIAny out{};
  error(trident_route_try_call_v2(state, -1, key, count, nullptr, 0, &out));
  miss(count - 1, -1);
  key[count - 1] = 1;
  miss(count, 1);
  check(install(b) == 0);
  release(hit(3));
  key[count - 1] = 0;
  auto lease = hit(2);
  error(install(b));
  miss(count, 1);
  key[count - 1] = 1;
  miss(count, 1);
  check(a.use_count() == refs + 1);
  release(lease);
  check(a.use_count() == refs);
  check(install(a) == 0);
  error(install(other));
  miss(count, 1);
  check(install(a) == 0);
  lease = hit(2);
  check(trident_route_clear(state) == 0);
  check(install(a) == 0);
  auto lease2 = hit(2);
  trident_route_destroy(state);
  check(a.use_count() == refs + 2);
  release(lease);
  release(lease2);
  check(a.use_count() == refs);
  trident_route_release_v3(nullptr);
}

int main() {
  testLaunchRecords(16);
  testLaunchRecords(20);
  testLauncherErrors();
  testFullKeys();
  void *state = trident_route_create();
  check(state != nullptr);
  TVMFFIAny out{};
  check(tryCall(state, 1, &out) == 1);
  check(out.type_index == kTVMFFINone);
  int calls = 0;
  auto fn = tvm::ffi::Function::FromTyped([&]() { ++calls; });
  auto fnAny = view(fn);
  check(install(state, 1, &fnAny) == 0);
  check(install(state, 1, &fnAny) == 0);
  const auto refs = fn.use_count();
  TVMFFIErrorSetRaisedFromCStr("RuntimeError", "stale");
  check(tryCall(state, 1, &out) == 0);
  check(calls == 1 && out.type_index == kTVMFFINone);
  check(fn.use_count() == refs);
  TVMFFIObjectHandle stale = nullptr;
  TVMFFIErrorMoveFromRaised(&stale);
  check(stale == nullptr);
  auto other = tvm::ffi::Function::FromTyped([]() {});
  auto otherAny = view(other);
  check(install(state, 1, &otherAny) == -1);
  drain();
  check(tryCall(state, 1, &out) == 1);
  auto bad = tvm::ffi::Function::FromTyped([]() { return 42; });
  auto badAny = view(bad);
  check(install(state, 2, &badAny) == 0);
  check(tryCall(state, 2, &out) == -1);
  check(out.type_index == kTVMFFINone);
  drain();
  auto fail = tvm::ffi::Function::FromTyped(
      []() { TVM_FFI_THROW(RuntimeError) << "launcher failure"; });
  auto failAny = view(fail);
  check(install(state, 3, &failAny) == 0);
  check(tryCall(state, 3, &out) == -1);
  check(out.type_index == kTVMFFINone);
  drain();
  auto guard = tvm::ffi::Function::FromTyped(
      []() { return trident::runtime::Exception("GuardMiss"); });
  auto guardAny = view(guard);
  check(install(state, 4, &guardAny) == 0);
  check(tryCall(state, 4, &out) == -1);
  check(out.type_index == trident::runtime::ExceptionObj::RuntimeTypeIndex());
  check(reinterpret_cast<trident::runtime::ExceptionObj *>(out.v_obj)
            ->GetKind() == "LauncherGuardMiss");
  TVMFFIObjectDecRef(out.v_obj);
  // The map owns the only reference at entry. Clearing it during the call
  // must not destroy the active launcher.
  std::weak_ptr<int> lifetime;
  {
    auto owner = std::make_shared<int>(0);
    lifetime = owner;
    auto reentrant = tvm::ffi::Function::FromTyped([&, owner]() {
      check(trident_route_clear(state) == 0);
      check(!lifetime.expired());
    });
    auto reentrantAny = view(reentrant);
    check(install(state, 5, &reentrantAny) == 0);
  }
  check(tryCall(state, 5, &out) == 0);
  check(lifetime.expired());
  // Final Function destruction can reenter the state while clear releases it.
  bool released = false;
  {
    auto owner = std::shared_ptr<int>(new int(0), [&](int *value) {
      released = true;
      check(trident_route_clear(state) == 0);
      delete value;
    });
    auto retained = tvm::ffi::Function::FromTyped([owner]() {});
    auto retainedAny = view(retained);
    check(install(state, 500, &retainedAny) == 0);
  }
  check(!released);
  check(tryCall(state, 500, &out) == 0);
  check(trident_route_clear(state) == 0);
  check(released);
  check(tryCall(state, 1, &out) == 1);
  check(install(nullptr, 0, &fnAny) == -1);
  drain();
  check(tryCall(nullptr, 0, &out) == -1);
  check(out.type_index == kTVMFFINone);
  drain();
  trident_route_destroy(state);
  trident_route_destroy(nullptr);
  std::cout << "function-route runtime checks passed\n";
}
