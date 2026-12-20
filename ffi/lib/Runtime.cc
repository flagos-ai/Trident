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
#include <cstring>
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

  RouteEntry(const int64_t *words, int32_t count, tvm::ffi::Function fn)
      : ObjectRef(tvm::ffi::make_object<RouteEntryObj>(words, count,
                                                       std::move(fn))) {}
};

} // namespace trident::runtime

namespace {
struct FunctionRouteState {
  tvm::ffi::Map<int64_t, trident::runtime::RouteEntry> entries;
  int32_t expected_count = -1;
};

void clearRoutes(FunctionRouteState &state) {
  // Final function destruction may reenter the map or change the raised error.
  FunctionRouteState old;
  std::swap(state.entries, old.entries);
  state.expected_count = -1;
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

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::ObjectDef<trident::runtime::RouteEntryObj>();
  refl::GlobalDef()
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
