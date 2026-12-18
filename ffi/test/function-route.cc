// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
// Standalone runtime regression test; link with TridentFFI and tvm_ffi.
#include "trident/ffi/Exception.h"
#include <cstdlib>
#include <iostream>
#include <memory>
#include <thread>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>
#include <vector>

extern "C" {
void *trident_route_create() noexcept;
void trident_route_destroy(void *) noexcept;
int32_t trident_route_clear(void *) noexcept;
int32_t trident_route_install(void *, int64_t, const TVMFFIAny *) noexcept;
int32_t trident_route_try_call(void *, int64_t, const TVMFFIAny *, int32_t,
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
int main() {
  void *state = trident_route_create();
  check(state != nullptr);
  TVMFFIAny out{};
  check(trident_route_try_call(state, 1, nullptr, 0, &out) == 1);
  check(out.type_index == kTVMFFINone);
  int calls = 0;
  auto fn = tvm::ffi::Function::FromTyped([&]() { ++calls; });
  auto fnAny = view(fn);
  check(trident_route_install(state, 1, &fnAny) == 0);
  check(trident_route_install(state, 1, &fnAny) == 0);
  TVMFFIErrorSetRaisedFromCStr("RuntimeError", "stale");
  check(trident_route_try_call(state, 1, nullptr, 0, &out) == 0);
  check(calls == 1 && out.type_index == kTVMFFINone);
  TVMFFIObjectHandle stale = nullptr;
  TVMFFIErrorMoveFromRaised(&stale);
  check(stale == nullptr);
  auto other = tvm::ffi::Function::FromTyped([]() {});
  auto otherAny = view(other);
  check(trident_route_install(state, 1, &otherAny) == -1);
  drain();
  check(trident_route_try_call(state, 1, nullptr, 0, &out) == 1);
  auto bad = tvm::ffi::Function::FromTyped([]() { return 42; });
  auto badAny = view(bad);
  check(trident_route_install(state, 2, &badAny) == 0);
  check(trident_route_try_call(state, 2, nullptr, 0, &out) == -1);
  check(out.type_index == kTVMFFINone);
  drain();
  auto fail = tvm::ffi::Function::FromTyped(
      []() { TVM_FFI_THROW(RuntimeError) << "launcher failure"; });
  auto failAny = view(fail);
  check(trident_route_install(state, 3, &failAny) == 0);
  check(trident_route_try_call(state, 3, nullptr, 0, &out) == -1);
  check(out.type_index == kTVMFFINone);
  drain();
  auto guard = tvm::ffi::Function::FromTyped(
      []() { return trident::runtime::Exception("GuardMiss"); });
  auto guardAny = view(guard);
  check(trident_route_install(state, 4, &guardAny) == 0);
  check(trident_route_try_call(state, 4, nullptr, 0, &out) == -1);
  check(out.type_index == trident::runtime::ExceptionObj::RuntimeTypeIndex());
  check(reinterpret_cast<trident::runtime::ExceptionObj *>(out.v_obj)
            ->GetKind() == "LauncherGuardMiss");
  TVMFFIObjectDecRef(out.v_obj);
  // The callback can mutate its own map: execution must not hold a read lock.
  auto reentrant = tvm::ffi::Function::FromTyped(
      [&]() { check(trident_route_clear(state) == 0); });
  auto reentrantAny = view(reentrant);
  check(trident_route_install(state, 5, &reentrantAny) == 0);
  check(trident_route_try_call(state, 5, nullptr, 0, &out) == 0);
  std::vector<std::thread> writers;
  for (int i = 0; i < 4; ++i)
    writers.emplace_back([&, i]() {
      for (int j = 0; j < 100; ++j)
        check(trident_route_install(state, i * 100 + j, &otherAny) == 0);
    });
  for (auto &writer : writers)
    writer.join();
  for (int i = 0; i < 400; ++i)
    check(trident_route_try_call(state, i, nullptr, 0, &out) == 0);
  check(trident_route_clear(state) == 0);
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
    check(trident_route_install(state, 500, &retainedAny) == 0);
  }
  check(!released);
  check(trident_route_try_call(state, 500, nullptr, 0, &out) == 0);
  check(trident_route_clear(state) == 0);
  check(released);
  check(trident_route_try_call(state, 1, nullptr, 0, &out) == 1);
  check(trident_route_install(nullptr, 0, &fnAny) == -1);
  drain();
  check(trident_route_try_call(nullptr, 0, nullptr, 0, &out) == -1);
  check(out.type_index == kTVMFFINone);
  drain();
  trident_route_destroy(state);
  trident_route_destroy(nullptr);
  std::cout << "function-route runtime checks passed\n";
}
