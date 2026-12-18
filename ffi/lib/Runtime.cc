//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident/ffi/Exception.h"
#include <ATen/DLConvertor.h>
#include <ATen/core/TensorBody.h>
#include <ATen/ops/empty_strided.h>
#include <Python.h> // IWYU pragma: keep
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <dlpack/dlpack.h>
#include <mutex>
#include <new>
#include <optional>
#include <pystate.h>
#include <shared_mutex>
#include <stdexcept>
#include <torch/csrc/Layout.h>
#include <torch/csrc/MemoryFormat.h>
#include <torch/csrc/inductor/aoti_torch/c/macros.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <tvm/ffi/any.h>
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
#include <tvm/ffi/reflection/registry.h>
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

namespace {
struct RouteMapState {
  mutable std::shared_mutex mu;
  tvm::ffi::Map<int64_t, int64_t> entries;
};
} // namespace

// These symbols are resolved directly by the ORC JIT, independently of the
// cold-path TVM-FFI registry. Never allow exceptions across that C ABI.
extern "C" __attribute__((visibility("default"))) void *
trident_route_map_create() noexcept {
  try {
    return new (std::nothrow) RouteMapState();
  } catch (...) {
    return nullptr;
  }
}

extern "C" __attribute__((visibility("default"))) void
trident_route_map_destroy(void *raw) noexcept {
  if (raw == nullptr)
    return;
  try {
    delete static_cast<RouteMapState *>(raw);
  } catch (...) {
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_map_lookup(void *raw, int64_t key) noexcept {
  if (raw == nullptr)
    return -1;
  try {
    auto *state = static_cast<RouteMapState *>(raw);
    std::shared_lock<std::shared_mutex> lock(state->mu);
    auto value = state->entries.Get(key);
    if (!value)
      return 0;
    if (*value <= 0 || *value > INT32_MAX)
      return -2;
    return static_cast<int32_t>(*value);
  } catch (...) {
    return -1;
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_map_insert(void *raw, int64_t key, int32_t id) noexcept {
  if (raw == nullptr || id <= 0)
    return -1;
  try {
    auto *state = static_cast<RouteMapState *>(raw);
    std::unique_lock<std::shared_mutex> lock(state->mu);
    if (auto existing = state->entries.Get(key))
      return *existing == static_cast<int64_t>(id) ? 0 : 1;
    state->entries.Set(key, static_cast<int64_t>(id));
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_map_erase(void *raw, int64_t key) noexcept {
  if (raw == nullptr)
    return -1;
  try {
    auto *state = static_cast<RouteMapState *>(raw);
    std::unique_lock<std::shared_mutex> lock(state->mu);
    state->entries.erase(key);
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_map_clear(void *raw) noexcept {
  if (raw == nullptr)
    return -1;
  try {
    auto *state = static_cast<RouteMapState *>(raw);
    std::unique_lock<std::shared_mutex> lock(state->mu);
    state->entries.clear();
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_map_copy(void *dst_raw, void *src_raw) noexcept {
  if (dst_raw == nullptr || src_raw == nullptr)
    return -1;
  if (dst_raw == src_raw)
    return 0;
  try {
    auto *src = static_cast<RouteMapState *>(src_raw);
    auto *dst = static_cast<RouteMapState *>(dst_raw);
    std::vector<std::pair<int64_t, int64_t>> snapshot;
    {
      std::shared_lock<std::shared_mutex> lock(src->mu);
      snapshot.reserve(src->entries.size());
      for (auto [key, value] : src->entries) {
        if (value <= 0 || value > INT32_MAX)
          return -2;
        snapshot.emplace_back(key, value);
      }
    }
    std::unique_lock<std::shared_mutex> lock(dst->mu);
    for (auto [key, value] : snapshot)
      dst->entries.Set(key, value);
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" __attribute__((visibility("default"))) int64_t
trident_route_map_size(void *raw) noexcept {
  if (raw == nullptr)
    return -1;
  try {
    auto *state = static_cast<RouteMapState *>(raw);
    std::shared_lock<std::shared_mutex> lock(state->mu);
    return static_cast<int64_t>(state->entries.size());
  } catch (...) {
    return -1;
  }
}

namespace {
struct FunctionRouteState {
  mutable std::shared_mutex mu;
  tvm::ffi::Map<int64_t, tvm::ffi::Function> entries;
};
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
    auto *state = static_cast<FunctionRouteState *>(raw);
    tvm::ffi::Map<int64_t, tvm::ffi::Function> oldEntries;
    {
      std::unique_lock lock(state->mu);
      std::swap(state->entries, oldEntries);
    }
    return 0;
  } catch (...) {
    return routeError("RuntimeError", "trident route clear failed");
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_install(void *raw, int64_t key, const TVMFFIAny *fnAny) noexcept {
  if (!raw || !fnAny)
    return routeError("RuntimeError",
                      "invalid arguments to trident_route_install");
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
    // Declare the displaced snapshot before the lock so even exception
    // unwinding releases references only after unlocking.
    tvm::ffi::Map<int64_t, tvm::ffi::Function> next;
    bool conflict = false;
    {
      std::unique_lock lock(state->mu);
      if (auto existing = state->entries.Get(key)) {
        if (existing->same_as(fn))
          return 0;
        std::swap(state->entries, next);
        conflict = true;
      } else {
        next = state->entries;
        next.Set(key, fn);
        std::swap(state->entries, next);
      }
    }
    if (conflict) {
      // Release every displaced Function before raising the diagnostic: a
      // keep-alive destructor may itself call into TVM-FFI and affect TLS.
      next = tvm::ffi::Map<int64_t, tvm::ffi::Function>();
      return routeError("RuntimeError", "trident route map conflict for key");
    }
    return 0;
  } catch (...) {
    return routeError("RuntimeError", "trident route install failed");
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
trident_route_try_call(void *raw, int64_t key, const TVMFFIAny *args,
                       int32_t nargs, TVMFFIAny *out) noexcept {
  if (out) {
    out->type_index = kTVMFFINone;
    out->zero_padding = 0;
    out->v_int64 = 0;
  }
  if (!raw || !out || nargs < 0 || (nargs > 0 && !args))
    return routeError("RuntimeError",
                      "invalid arguments to trident_route_try_call");
  try {
    auto *state = static_cast<FunctionRouteState *>(raw);
    tvm::ffi::Function fn;
    {
      std::shared_lock lock(state->mu);
      auto found = state->entries.Get(key);
      if (!found)
        return 1;
      fn = *found;
    }
    if (!fn.defined())
      return routeError("RuntimeError",
                        "trident route map contains null function");
    TVMFFIObjectHandle stale = nullptr;
    TVMFFIErrorMoveFromRaised(&stale);
    if (stale)
      TVMFFIObjectDecRef(stale);
    TVMFFIAny callOut{};
    callOut.type_index = kTVMFFINone;
    int rc = TVMFFIFunctionCall(
        const_cast<void *>(static_cast<const void *>(fn.get())),
        const_cast<TVMFFIAny *>(args), nargs, &callOut);
    if (rc != 0) {
      releaseRouteValue(callOut);
      TVMFFIObjectHandle err = nullptr;
      TVMFFIErrorMoveFromRaised(&err);
      if (err) {
        TVMFFIErrorSetRaised(err);
        TVMFFIObjectDecRef(err);
      } else {
        TVMFFIErrorSetRaisedFromCStr(
            "RuntimeError", "trident launcher returned non-zero status");
      }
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

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("trident.runtime.route_map_lookup",
           [](int64_t ptr, int64_t key) {
             return trident_route_map_lookup(
                 reinterpret_cast<void *>(static_cast<uintptr_t>(ptr)), key);
           })
      .def("trident.runtime.route_map_insert",
           [](int64_t ptr, int64_t key, int32_t id) {
             return trident_route_map_insert(
                 reinterpret_cast<void *>(static_cast<uintptr_t>(ptr)), key,
                 id);
           })
      .def("trident.runtime.route_map_erase",
           [](int64_t ptr, int64_t key) {
             return trident_route_map_erase(
                 reinterpret_cast<void *>(static_cast<uintptr_t>(ptr)), key);
           })
      .def("trident.runtime.route_map_clear",
           [](int64_t ptr) {
             return trident_route_map_clear(
                 reinterpret_cast<void *>(static_cast<uintptr_t>(ptr)));
           })
      .def("trident.runtime.route_map_copy",
           [](int64_t dst_ptr, int64_t src_ptr) {
             return trident_route_map_copy(
                 reinterpret_cast<void *>(static_cast<uintptr_t>(dst_ptr)),
                 reinterpret_cast<void *>(static_cast<uintptr_t>(src_ptr)));
           })
      .def("trident.runtime.route_map_size",
           [](int64_t ptr) {
             return trident_route_map_size(
                 reinterpret_cast<void *>(static_cast<uintptr_t>(ptr)));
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
