//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident/ffi/Exception.h"
#include "trident/ffi/LaunchView.h"
#include <ATen/DLConvertor.h>
#include <ATen/core/TensorBody.h>
#include <ATen/ops/empty_strided.h>
#include <Python.h> // IWYU pragma: keep
#include <algorithm>
#include <atomic>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <dlfcn.h>
#include <dlpack/dlpack.h>
#include <new>
#include <optional>
#include <pystate.h>
#include <stdexcept>
#include <torch/csrc/Layout.h>
#include <torch/csrc/MemoryFormat.h>
#include <torch/csrc/inductor/aoti_torch/c/macros.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <tvm/ffi/any.h>
#include <tvm/ffi/container/array.h>
#if __has_include(<tvm/ffi/base_detail.h>)
#include <tvm/ffi/base_detail.h>
#else
#include <tvm/ffi/base_details.h>
#endif
#include <tvm/ffi/c_api.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/memory.h>
#include <tvm/ffi/object.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/type_traits.h>
#include <utility>
#include <vector>

// X-Macro: (DLDataTypeCode, bits, aoti_torch_dtype_* function name)
#define TRIDENT_TVMFFI_DTYPE_PAIR(X)                                           \
  X(kDLBfloat, 16, aoti_torch_dtype_bfloat16)                                  \
  X(kDLBool, 8, aoti_torch_dtype_bool)                                         \
  X(kDLComplex, 32, aoti_torch_dtype_complex32)                                \
  X(kDLComplex, 64, aoti_torch_dtype_complex64)                                \
  X(kDLComplex, 128, aoti_torch_dtype_complex128)                              \
  X(kDLFloat, 16, aoti_torch_dtype_float16)                                    \
  X(kDLFloat, 32, aoti_torch_dtype_float32)                                    \
  X(kDLFloat, 64, aoti_torch_dtype_float64)                                    \
  X(kDLFloat8_e4m3fn, 8, aoti_torch_dtype_float8_e4m3fn)                       \
  X(kDLFloat8_e5m2, 8, aoti_torch_dtype_float8_e5m2)                           \
  X(kDLInt, 8, aoti_torch_dtype_int8)                                          \
  X(kDLInt, 16, aoti_torch_dtype_int16)                                        \
  X(kDLInt, 32, aoti_torch_dtype_int32)                                        \
  X(kDLInt, 64, aoti_torch_dtype_int64)                                        \
  X(kDLUInt, 8, aoti_torch_dtype_uint8)                                        \
  X(kDLUInt, 16, aoti_torch_dtype_uint16)                                      \
  X(kDLUInt, 32, aoti_torch_dtype_uint32)                                      \
  X(kDLUInt, 64, aoti_torch_dtype_uint64)

// X-Macro: (DLDeviceType, aoti_torch_device_type_* function name)
#define TRIDENT_TVMFFI_DEVICE_PAIR(X)                                          \
  X(kDLCPU, aoti_torch_device_type_cpu)                                        \
  X(kDLCUDA, aoti_torch_device_type_cuda)

namespace trident::runtime {

namespace {
std::atomic<int64_t> modulesLoaded{0}, modulesUnloaded{0};

// Resolve once on the first real load. Keep the driver resident through
// shutdown because FFI objects may outlive other static destructors.
struct Driver {
  void *library;
  template <typename T> T resolve(const char *name) {
    void *symbol = library ? dlsym(library, name) : nullptr;
    if (!symbol && library &&
        !std::strcmp(name, "cuDevicePrimaryCtxRelease_v2"))
      symbol = dlsym(library, "cuDevicePrimaryCtxRelease");
    if (!symbol)
      throw std::runtime_error(std::string("CUDA driver unavailable: ") + name);
    return reinterpret_cast<T>(symbol);
  }
#define CUDA_ENTRY(name, symbol)                                               \
  decltype(&name) name##Fn = resolve<decltype(&name)>(symbol)
  CUDA_ENTRY(cuInit, "cuInit");
  CUDA_ENTRY(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
  CUDA_ENTRY(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2");
  CUDA_ENTRY(cuCtxPushCurrent, "cuCtxPushCurrent_v2");
  CUDA_ENTRY(cuCtxPopCurrent, "cuCtxPopCurrent_v2");
  CUDA_ENTRY(cuCtxSynchronize, "cuCtxSynchronize");
  CUDA_ENTRY(cuModuleLoadData, "cuModuleLoadData");
  CUDA_ENTRY(cuModuleGetFunction, "cuModuleGetFunction");
  CUDA_ENTRY(cuModuleUnload, "cuModuleUnload");
  CUDA_ENTRY(cuFuncSetAttribute, "cuFuncSetAttribute");
#undef CUDA_ENTRY
};

Driver &driver() {
  static void *library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  static Driver instance{library};
  return instance;
}

void checkCuda(CUresult result, const char *operation) {
  if (result != CUDA_SUCCESS)
    throw std::runtime_error(std::string(operation) +
                             " failed with CUDA error " +
                             std::to_string(result));
}

struct CurrentContext {
  explicit CurrentContext(CUcontext ctx) {
    checkCuda(driver().cuCtxPushCurrentFn(ctx), "cuCtxPushCurrent");
  }
  ~CurrentContext() {
    CUcontext unused;
    driver().cuCtxPopCurrentFn(&unused);
  }
};
} // namespace

class KernelEntryObj : public tvm::ffi::Object {
public:
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("trident.ffi.KernelEntry", KernelEntryObj,
                                    tvm::ffi::Object);
  static constexpr TVMFFISEqHashKind _type_s_eq_hash_kind =
      kTVMFFISEqHashKindUniqueInstance;

  void *module = nullptr;
  void *function = nullptr;
  int32_t device, arch;
  bool owns_module = false;
  CUcontext context = nullptr;

  KernelEntryObj(int32_t device, int32_t arch) : device(device), arch(arch) {}

  ~KernelEntryObj() noexcept {
    if (!context)
      return;
    auto &cuda = driver();
    if (owns_module && cuda.cuCtxPushCurrentFn(context) == CUDA_SUCCESS) {
      // The lease protects submission only. Wait for asynchronous work on
      // final destruction, never on a normal route hit.
      if (cuda.cuCtxSynchronizeFn() != CUDA_ERROR_DEINITIALIZED &&
          cuda.cuModuleUnloadFn(static_cast<CUmodule>(module)) == CUDA_SUCCESS)
        ++modulesUnloaded;
      CUcontext unused;
      cuda.cuCtxPopCurrentFn(&unused);
    }
    cuda.cuDevicePrimaryCtxReleaseFn(device);
  }
};

class KernelEntry : public tvm::ffi::ObjectRef {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(KernelEntry,
                                                tvm::ffi::ObjectRef,
                                                KernelEntryObj);
  explicit KernelEntry(tvm::ffi::ObjectPtr<KernelEntryObj> entry)
      : ObjectRef(std::move(entry)) {}
};

static KernelEntry loadKernel(const tvm::ffi::Bytes &cubin,
                              const tvm::ffi::String &name, int32_t device,
                              int32_t arch) {
  if (cubin.size() == 0 || name.empty() ||
      std::memchr(name.data(), 0, name.size()))
    throw std::invalid_argument("invalid cubin or kernel name");
  auto entry = tvm::ffi::make_object<KernelEntryObj>(device, arch);
  auto &cuda = driver();
  checkCuda(cuda.cuInitFn(0), "cuInit");
  CUcontext context;
  checkCuda(cuda.cuDevicePrimaryCtxRetainFn(&context, device),
            "cuDevicePrimaryCtxRetain");
  entry->context = context;
  CurrentContext scope(context);
  CUmodule module;
  checkCuda(cuda.cuModuleLoadDataFn(&module, cubin.data()), "cuModuleLoadData");
  entry->module = module;
  entry->owns_module = true;
  ++modulesLoaded;
  CUfunction function;
  checkCuda(cuda.cuModuleGetFunctionFn(&function, module, name.c_str()),
            "cuModuleGetFunction");
  entry->function = function;
  return KernelEntry(std::move(entry));
}

class LaunchRecordObj : public tvm::ffi::Object {
public:
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("trident.ffi.LaunchRecord", LaunchRecordObj,
                                    tvm::ffi::Object);
  static constexpr TVMFFISEqHashKind _type_s_eq_hash_kind =
      kTVMFFISEqHashKindUniqueInstance;

  KernelEntry kernel;
  int64_t grid_id, abi_id;
  int64_t block[3], cluster[3];
  int64_t shared_bytes, kind;
  std::vector<uint16_t> slot_map;

  explicit LaunchRecordObj(KernelEntry kernel) : kernel(std::move(kernel)) {}

  bool sameSemanticsAs(const LaunchRecordObj &other) const {
    return kernel.same_as(other.kernel) &&
           kernel->device == other.kernel->device &&
           kernel->arch == other.kernel->arch &&
           kernel->function == other.kernel->function &&
           grid_id == other.grid_id && abi_id == other.abi_id &&
           std::equal(block, block + 3, other.block) &&
           std::equal(cluster, cluster + 3, other.cluster) &&
           shared_bytes == other.shared_bytes && kind == other.kind &&
           slot_map == other.slot_map;
  }
};

class LaunchRecord : public tvm::ffi::ObjectRef {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(LaunchRecord, tvm::ffi::ObjectRef,
                                             LaunchRecordObj);
};

// make_launch_record(kernel, grid_id, abi_id, block, cluster, shared_bytes,
//                    kind [, slot_map, candidate_count])
static void makeLaunchRecord(tvm::ffi::PackedArgs args, tvm::ffi::Any *out) {
  using Array = tvm::ffi::Array<int64_t>;
  if (args.size() != 7 && args.size() != 9)
    throw std::invalid_argument("expected 7 or 9 launch record arguments");
  auto kernel = args[0].cast<KernelEntry>();
  auto r = tvm::ffi::make_object<LaunchRecordObj>(kernel);
  r->grid_id = args[1].cast<int64_t>();
  r->abi_id = args[2].cast<int64_t>();
  auto block = args[3].cast<Array>(), cluster = args[4].cast<Array>();
  r->shared_bytes = args[5].cast<int64_t>();
  r->kind = args[6].cast<int64_t>();
  if (r->grid_id < 0 || r->abi_id < -1 || block.size() != 3 ||
      cluster.size() != 3 || r->shared_bytes < 0 ||
      r->shared_bytes > INT32_MAX || (r->kind != 0 && r->kind != 1) ||
      (r->abi_id == -1) != (args.size() == 9))
    throw std::invalid_argument("invalid launch metadata");
  bool clustered = false;
  for (int i = 0; i < 3; ++i) {
    r->block[i] = block[i];
    r->cluster[i] = cluster[i];
    if (block[i] <= 0 || block[i] > INT32_MAX || cluster[i] <= 0 ||
        cluster[i] > INT32_MAX)
      throw std::invalid_argument("invalid block or cluster dimensions");
    clustered |= cluster[i] > 1;
  }
  if (r->abi_id == -1) {
    auto slots = args[7].cast<Array>();
    auto count = args[8].cast<int64_t>();
    if (count < 0 || count > UINT16_MAX + 1 || slots.size() > UINT16_MAX + 1)
      throw std::invalid_argument("invalid slot count");
    for (int64_t index : slots) {
      if (index < 0 || index >= count)
        throw std::invalid_argument("invalid launch source slot");
      r->slot_map.push_back(static_cast<uint16_t>(index));
    }
  }
  if (clustered && !r->kind)
    throw std::invalid_argument("non-unit cluster requires cluster launch");
  if (clustered && kernel->owns_module) {
    CurrentContext scope(kernel->context);
    checkCuda(driver().cuFuncSetAttributeFn(
                  static_cast<CUfunction>(kernel->function),
                  CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
              "cuFuncSetAttribute");
  }
  *out = LaunchRecord(std::move(r));
}

class RouteEntryObj : public tvm::ffi::Object {
public:
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("trident.ffi.RouteEntry", RouteEntryObj,
                                    tvm::ffi::Object);
  static constexpr TVMFFISEqHashKind _type_s_eq_hash_kind =
      kTVMFFISEqHashKindUniqueInstance;

  static constexpr int32_t kInlineWords = 16;
  int64_t inline_words[kInlineWords];
  std::vector<int64_t> heap_words;
  int32_t count = 0;
  tvm::ffi::Function fn;
  LaunchRecord record;
  bool is_launch_record = false;

  RouteEntryObj(const int64_t *words, int32_t count, LaunchRecord value)
      : RouteEntryObj(words, count, tvm::ffi::Function()) {
    record = std::move(value);
    is_launch_record = true;
  }

  RouteEntryObj(const int64_t *words, int32_t count, tvm::ffi::Function fn)
      : count(count), fn(std::move(fn)) {
    if (count <= kInlineWords)
      std::memcpy(inline_words, words, count * sizeof(*words));
    else
      heap_words.assign(words, words + count);
  }

  bool matches(const int64_t *words, int32_t length) const noexcept {
    const auto *saved =
        count <= kInlineWords ? inline_words : heap_words.data();
    return count == length &&
           std::memcmp(saved, words, count * sizeof(*words)) == 0;
  }
};

class RouteEntry : public tvm::ffi::ObjectRef {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(RouteEntry, tvm::ffi::ObjectRef,
                                                RouteEntryObj);

  template <typename T>
  RouteEntry(const int64_t *words, int32_t count, T fn)
      : ObjectRef(tvm::ffi::make_object<RouteEntryObj>(words, count,
                                                       std::move(fn))) {}
};

} // namespace trident::runtime

namespace {
struct FunctionRouteState {
  tvm::ffi::Map<int64_t, trident::runtime::RouteEntry> entries;
  int32_t expected_count = -1;
  bool is_launch_record = false;
};

void clearRoutes(FunctionRouteState &state) {
  // Final function destruction may reenter the map or change the raised error.
  FunctionRouteState old;
  std::swap(state.entries, old.entries);
  state.expected_count = -1;
  state.is_launch_record = false;
}

enum class ProbeResult { Empty, Found, Error };

ProbeResult locateSlot(const FunctionRouteState &state, int64_t hash,
                       const int64_t *words, int32_t count, int64_t &outSlot,
                       std::optional<trident::runtime::RouteEntry> &outEntry) {
  uint64_t slot = static_cast<uint64_t>(hash);
  for (size_t remaining = state.entries.size() + 1; remaining; --remaining) {
    outSlot = static_cast<int64_t>(slot);
    auto existing = state.entries.Get(outSlot);
    if (!existing) {
      outEntry.reset();
      return ProbeResult::Empty;
    }
    if ((*existing)->matches(words, count)) {
      outEntry = std::move(existing);
      return ProbeResult::Found;
    }
    slot += 1ULL;
  }
  return ProbeResult::Error;
}

int32_t routeError(const char *kind, const char *message) noexcept {
  TVMFFIErrorSetRaisedFromCStr(kind, message);
  return -1;
}

void releaseRouteValue(TVMFFIAny &value) noexcept {
  if (value.type_index >= kTVMFFIStaticObjectBegin && value.v_obj != nullptr)
    TVMFFIObjectDecRef(value.v_obj);
}
} // namespace

extern "C" __attribute__((visibility("default"))) void *
trident_route_create() noexcept {
  try {
    return new (std::nothrow) FunctionRouteState();
  } catch (...) {
    return nullptr;
  }
}

extern "C" __attribute__((visibility("default"))) void
trident_route_destroy(void *raw) noexcept {
  if (!raw)
    return;
  try {
    delete static_cast<FunctionRouteState *>(raw);
  } catch (...) {
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_clear(void *raw) noexcept {
  if (!raw)
    return routeError("RuntimeError", "trident route state is null");
  try {
    clearRoutes(*static_cast<FunctionRouteState *>(raw));
    return 0;
  } catch (...) {
    return routeError("RuntimeError", "trident route clear failed");
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_install_v2(void *raw, int64_t hash, const int64_t *words,
                         int32_t count, const TVMFFIAny *fnAny) noexcept {
  if (!raw || !words || count <= 0 || !fnAny)
    return routeError("RuntimeError",
                      "invalid arguments to trident_route_install_v2");
  if (fnAny->type_index != kTVMFFIFunction || !fnAny->v_obj)
    return routeError("TypeError",
                      "trident route install requires a TVM-FFI Function");
  try {
    auto opt = tvm::ffi::AnyView::CopyFromTVMFFIAny(*fnAny)
                   .try_cast<tvm::ffi::Function>();
    if (!opt || !opt->defined())
      return routeError("TypeError",
                        "trident route install requires a TVM-FFI Function");
    tvm::ffi::Function fn = *opt;
    auto *state = static_cast<FunctionRouteState *>(raw);
    if (state->is_launch_record)
      return routeError("TypeError", "cannot mix function and launch routes");
    if (state->expected_count >= 0 && count != state->expected_count)
      return routeError("RuntimeError", "trident route key length mismatch");
    int64_t slot;
    std::optional<trident::runtime::RouteEntry> entry;
    auto result = locateSlot(*state, hash, words, count, slot, entry);
    if (result == ProbeResult::Error)
      return routeError("RuntimeError", "trident route probe failed");
    if (result == ProbeResult::Found) {
      if ((*entry)->fn.same_as(fn))
        return 0;
      entry.reset();
      clearRoutes(*state);
      return routeError("RuntimeError", "trident route map conflict for key");
    }

    state->entries.Set(
        slot, trident::runtime::RouteEntry(words, count, std::move(fn)));
    if (state->expected_count < 0)
      state->expected_count = count;
    return 0;
  } catch (...) {
    return routeError("RuntimeError", "trident route install failed");
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_try_call_v2(void *raw, int64_t hash, const int64_t *words,
                          int32_t count, const TVMFFIAny *args, int32_t nargs,
                          TVMFFIAny *out) noexcept {
  if (out) {
    *out = {};
    out->type_index = kTVMFFINone;
  }
  if (!raw || !out || !words || count <= 0 || nargs < 0 || (nargs > 0 && !args))
    return routeError("RuntimeError",
                      "invalid arguments to trident_route_try_call_v2");
  try {
    auto *state = static_cast<FunctionRouteState *>(raw);
    if (state->is_launch_record)
      return routeError("TypeError", "cannot mix function and launch routes");
    if (state->expected_count >= 0 && count != state->expected_count)
      return routeError("RuntimeError", "trident route key length mismatch");
    TVMFFIAny callOut{};
    callOut.type_index = kTVMFFINone;
    TVMFFIObjectHandle err = nullptr;
    int rc;
    {
      // Keep the launcher alive even if it clears its own map.
      int64_t slot;
      std::optional<trident::runtime::RouteEntry> entry;
      auto result = locateSlot(*state, hash, words, count, slot, entry);
      if (result == ProbeResult::Empty)
        return 1;
      if (result == ProbeResult::Error)
        return routeError("RuntimeError", "trident route probe failed");
      TVMFFIObjectHandle stale = nullptr;
      TVMFFIErrorMoveFromRaised(&stale);
      if (stale)
        TVMFFIObjectDecRef(stale);
      rc = TVMFFIFunctionCall(
          const_cast<void *>(static_cast<const void *>((*entry)->fn.get())),
          const_cast<TVMFFIAny *>(args), nargs, &callOut);
      // Destructors of the launcher and its result can overwrite TLS.
      if (rc != 0)
        TVMFFIErrorMoveFromRaised(&err);
    }
    if (rc != 0) {
      releaseRouteValue(callOut);
      if (!err)
        return routeError("RuntimeError",
                          "trident launcher returned non-zero status");
      TVMFFIErrorSetRaised(err);
      TVMFFIObjectDecRef(err);
      return -1;
    }
    if (callOut.type_index == kTVMFFINone)
      return 0;
    if (callOut.type_index ==
            trident::runtime::ExceptionObj::RuntimeTypeIndex() &&
        callOut.v_obj) {
      auto *exc = reinterpret_cast<const trident::runtime::ExceptionObj *>(
          callOut.v_obj);
      if (exc->GetKind() == "GuardMiss") {
        releaseRouteValue(callOut);
        trident::runtime::Exception wrapped("LauncherGuardMiss");
        out->type_index = trident::runtime::ExceptionObj::RuntimeTypeIndex();
        out->v_obj = reinterpret_cast<TVMFFIObject *>(
            const_cast<trident::runtime::ExceptionObj *>(wrapped.get()));
        TVMFFIObjectIncRef(out->v_obj);
      } else {
        *out = callOut;
      }
      return -1;
    }
    releaseRouteValue(callOut);
    return routeError("TypeError",
                      "trident launcher returned unexpected non-None value");
  } catch (...) {
    return routeError("RuntimeError", "trident route call failed");
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_install(void *raw, int64_t key, const TVMFFIAny *fnAny) noexcept {
  return trident_route_install_v2(raw, key, &key, 1, fnAny);
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_try_call(void *raw, int64_t key, const TVMFFIAny *args,
                       int32_t nargs, TVMFFIAny *out) noexcept {
  return trident_route_try_call_v2(raw, key, &key, 1, args, nargs, out);
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_install_v3(void *raw, int64_t hash, const int64_t *words,
                         int32_t count, const TVMFFIAny *recordAny) noexcept {
  using namespace trident::runtime;
  if (!raw || !words || count <= 0 || !recordAny)
    return routeError("RuntimeError",
                      "invalid arguments to trident_route_install_v3");
  if (recordAny->type_index != LaunchRecordObj::RuntimeTypeIndex() ||
      !recordAny->v_obj)
    return routeError("TypeError",
                      "trident route install requires a LaunchRecord");
  try {
    auto record =
        tvm::ffi::AnyView::CopyFromTVMFFIAny(*recordAny).cast<LaunchRecord>();
    auto *state = static_cast<FunctionRouteState *>(raw);
    if (state->expected_count >= 0 && !state->is_launch_record)
      return routeError("TypeError", "cannot mix function and launch routes");
    if (state->expected_count >= 0 && state->expected_count != count)
      return routeError("RuntimeError", "trident route key length mismatch");
    int64_t slot;
    std::optional<RouteEntry> entry;
    auto result = locateSlot(*state, hash, words, count, slot, entry);
    if (result == ProbeResult::Error)
      return routeError("RuntimeError", "trident route probe failed");
    if (result == ProbeResult::Found) {
      if ((*entry)->record->sameSemanticsAs(*record.get()))
        return 0;
      entry.reset();
      clearRoutes(*state);
      return routeError("RuntimeError", "trident route map conflict for key");
    }
    state->entries.Set(slot, RouteEntry(words, count, std::move(record)));
    state->expected_count = count;
    state->is_launch_record = true;
    return 0;
  } catch (...) {
    return routeError("RuntimeError", "trident route install failed");
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_lookup_v3(void *raw, int64_t hash, const int64_t *words,
                        int32_t count, TridentLaunchView *out) noexcept {
  using namespace trident::runtime;
  if (out)
    *out = {};
  if (!raw || !words || count <= 0 || !out)
    return routeError("RuntimeError",
                      "invalid arguments to trident_route_lookup_v3");
  try {
    auto *state = static_cast<FunctionRouteState *>(raw);
    if (state->expected_count >= 0 && !state->is_launch_record)
      return routeError("TypeError", "cannot mix function and launch routes");
    if (state->expected_count >= 0 && state->expected_count != count)
      return routeError("RuntimeError", "trident route key length mismatch");
    int64_t slot;
    std::optional<RouteEntry> entry;
    auto result = locateSlot(*state, hash, words, count, slot, entry);
    if (result == ProbeResult::Empty)
      return 1;
    if (result == ProbeResult::Error)
      return routeError("RuntimeError", "trident route probe failed");
    const auto &r = (*entry)->record;
    auto *owned = const_cast<RouteEntryObj *>(entry->get());
    TVMFFIObjectIncRef(owned);
    *out = {owned,
            r->kernel->function,
            r->grid_id,
            r->abi_id,
            r->block[0],
            r->block[1],
            r->block[2],
            r->cluster[0],
            r->cluster[1],
            r->cluster[2],
            r->shared_bytes,
            r->kind,
            r->kernel->device};
    return 0;
  } catch (...) {
    return routeError("RuntimeError", "trident route lookup failed");
  }
}

extern "C" __attribute__((visibility("default"))) void
trident_route_release_v3(void *owned) noexcept {
  if (owned)
    TVMFFIObjectDecRef(owned);
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_slot_map_v3(void *owned, const uint16_t **slots,
                          int32_t *count) noexcept {
  if (!owned || !slots || !count)
    return routeError("RuntimeError",
                      "invalid arguments to trident_route_slot_map_v3");
  auto *entry = static_cast<trident::runtime::RouteEntryObj *>(owned);
  if (!entry->is_launch_record || entry->record->abi_id != -1)
    return routeError("TypeError", "expected indexed launch record");
  const auto &map = entry->record->slot_map;
  *slots = map.data();
  *count = static_cast<int32_t>(map.size());
  return 0;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  using namespace trident::runtime;
  namespace refl = tvm::ffi::reflection;
  refl::ObjectDef<trident::runtime::RouteEntryObj>();
  refl::ObjectDef<KernelEntryObj>();
  refl::ObjectDef<LaunchRecordObj>();
  refl::GlobalDef()
      .def("trident.runtime.load_kernel_entry", loadKernel)
      .def("trident.runtime.make_fake_kernel_entry",
           [](int64_t handle, int32_t device, int32_t arch) {
             if (!handle)
               throw std::invalid_argument("null fake handle");
             auto entry = tvm::ffi::make_object<KernelEntryObj>(device, arch);
             entry->function = reinterpret_cast<void *>(handle);
             return KernelEntry(std::move(entry));
           })
      .def_packed("trident.runtime.make_launch_record", makeLaunchRecord)
      .def("trident.runtime.kernel_resource_stats",
           [] {
             return tvm::ffi::Map<tvm::ffi::String, int64_t>{
                 {"modules_loaded", modulesLoaded.load()},
                 {"modules_unloaded", modulesUnloaded.load()}};
           })
      .def("trident.runtime.tensor_clone",
           [](const tvm::ffi::Tensor &source) -> tvm::ffi::Tensor {
             const at::Tensor source_tensor = at::fromDLPack(source.ToDLPack());
             const at::Tensor result = at::empty_strided(
                 source_tensor.sizes(), source_tensor.strides(),
                 source_tensor.options());
             result.copy_(source_tensor);
             return tvm::ffi::Tensor::FromDLPack(at::toDLPack(result));
           })
      .def("trident.runtime.tensor_copy_",
           [](const tvm::ffi::Tensor &destination,
              const tvm::ffi::Tensor &source) {
             const at::Tensor destination_tensor =
                 at::fromDLPack(destination.ToDLPack());
             const at::Tensor source_tensor = at::fromDLPack(source.ToDLPack());
             destination_tensor.copy_(source_tensor);
           })
      .def("trident.runtime.tensor_to_tvm_ffi_object",
           [](void *input_ptr) -> tvm::ffi::Tensor {
             AtenTensorHandle input = static_cast<AtenTensorHandle>(input_ptr);
             int64_t ndim;
             int64_t *sizes;
             int64_t *strides;
             void *data;
             int32_t torch_dtype;
             int32_t torch_device_type;
             int32_t device_index;
             int64_t storage_offset;
             const int32_t status =
                 aoti_torch_get_dim(input, &ndim) |
                 aoti_torch_get_sizes(input, &sizes) |
                 aoti_torch_get_strides(input, &strides) |
                 aoti_torch_get_data_ptr(input, &data) |
                 aoti_torch_get_dtype(input, &torch_dtype) |
                 aoti_torch_get_device_type(input, &torch_device_type) |
                 aoti_torch_get_device_index(input, &device_index) |
                 aoti_torch_get_storage_offset(input, &storage_offset);
             assert(status == 0);
             DLDataType dl_dtype{};
             bool dtype_matched = false;
#define X(dlpack_code, dlpack_bits, torch_fn)                                  \
  if (torch_dtype == torch_fn()) {                                             \
    dl_dtype = DLDataType{dlpack_code, dlpack_bits, /*lanes=*/1};              \
    dtype_matched = true;                                                      \
  }
             TRIDENT_TVMFFI_DTYPE_PAIR(X)
#undef X
             if (!dtype_matched) {
               dl_dtype = DLDataType{kDLFloat, 32, 1};
             }

             DLDeviceType dl_device = kDLCPU;
             bool device_matched = false;
#define X(dlpack_device, torch_fn)                                             \
  if (torch_device_type == torch_fn()) {                                       \
    dl_device = dlpack_device;                                                 \
    device_matched = true;                                                     \
  }
             TRIDENT_TVMFFI_DEVICE_PAIR(X)
#undef X
             if (!device_matched) {
               dl_device = kDLCPU;
             }

             DLManagedTensor *managed = static_cast<DLManagedTensor *>(
                 std::malloc(sizeof(DLManagedTensor)));
             if (managed == nullptr) {
               throw std::bad_alloc();
             }
             managed->dl_tensor.data = data;
             managed->dl_tensor.device = DLDevice{dl_device, device_index};
             managed->dl_tensor.ndim = static_cast<int32_t>(ndim);
             managed->dl_tensor.dtype = dl_dtype;
             managed->dl_tensor.shape = sizes;
             managed->dl_tensor.strides = strides;
             managed->dl_tensor.byte_offset = storage_offset;
             managed->manager_ctx = input;
             managed->deleter = [](DLManagedTensor *self) {
               if (self != nullptr) {
                 if (self->manager_ctx != nullptr) {
                   aoti_torch_delete_tensor_object(
                       static_cast<AtenTensorHandle>(self->manager_ctx));
                 }
                 std::free(self);
               }
             };
             return tvm::ffi::Tensor::FromDLPack(managed);
           })
      .def("trident.runtime.torch_enum_to_int",
           [](const tvm::ffi::AnyView &value) -> int64_t {
             if (value.type_index() != kTVMFFIOpaquePyObject) {
               TVM_FFI_THROW(TypeError)
                   << "expected torch.layout or torch.memory_format";
             }
             const TVMFFIAny data = value.CopyToTVMFFIAny();
             // The opaque cell follows the TVM FFI object header. The owning
             // argument keeps its Python object alive for this call.
             const TVMFFIOpaqueObjectCell *cell =
                 reinterpret_cast<const TVMFFIOpaqueObjectCell *>(
                     static_cast<const TVMFFIObject *>(data.v_obj) + 1);
             const PyGILState_STATE gil = PyGILState_Ensure();
             PyObject *object = static_cast<PyObject *>(cell->handle);
             std::optional<int64_t> result;
             // Only non-throwing type checks and enum reads occur while holding
             // the GIL.
             if (THPLayout_Check(object)) {
               result = static_cast<int64_t>(
                   reinterpret_cast<THPLayout *>(object)->layout);
             } else if (THPMemoryFormat_Check(object)) {
               result = static_cast<int64_t>(
                   reinterpret_cast<THPMemoryFormat *>(object)->memory_format);
             }
             PyGILState_Release(gil);
             if (result) {
               return *result;
             }
             TVM_FFI_THROW(TypeError)
                 << "expected torch.layout or torch.memory_format";
           })
      .def("trident.runtime.tvm_ffi_device_to_torch_device_type",
           [](int32_t dl_device_type) -> int32_t {
#define X(dlpack_device, torch_fn)                                             \
  if (dl_device_type == (dlpack_device)) {                                     \
    return torch_fn();                                                         \
  }
             TRIDENT_TVMFFI_DEVICE_PAIR(X)
#undef X
             throw std::runtime_error("unsupported DLPack device type");
           })
      .def("trident.runtime.torch_device_for_abi",
           [](const std::string &spec) -> DLDevice {
             return at::torchDeviceToDLDevice(c10::Device(spec));
           })
      .def("trident.runtime.tvm_ffi_to_torch_type",
           [](DLDataType dtype) -> int32_t {
#define X(dlpack_code, dlpack_bits, torch_fn)                                  \
  if (dtype.code == (dlpack_code) && dtype.bits == (dlpack_bits)) {            \
    return torch_fn();                                                         \
  }
             TRIDENT_TVMFFI_DTYPE_PAIR(X)
#undef X
             return -1;
           });
}

#undef TRIDENT_TVMFFI_DTYPE_PAIR
#undef TRIDENT_TVMFFI_DEVICE_PAIR
