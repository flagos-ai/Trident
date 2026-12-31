//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident-c/core/TVMFFIABITypes.h" // NOLINT(misc-include-cleaner)
#include "trident-c/core/Dialects.h"
#include <mlir-c/IR.h>
#include <mlir/Bindings/Python/NanobindAdaptors.h>

namespace nb = nanobind;
using mlir::python::nanobind_adaptors::mlir_type_subclass;

namespace {

template <typename GetFn, typename IsaFn, typename TypeIDFn>
void bindSimpleType(nb::module_ &module, char const *className, GetFn getType,
                    IsaFn isaType, TypeIDFn getTypeID) {
  mlir_type_subclass typeClass(module, className, isaType, getTypeID);
  typeClass.def_staticmethod(
      "get", [getType](MlirContext context) { return getType(context); },
      nb::arg("context").none() = nb::none());
}

} // namespace

NB_MODULE(_tvm_ffi_abi, module) {
  module.doc() = "TVM FFI ABI dialect bindings";
#define BIND_GENERIC_TYPE(Name)                                                \
  bindSimpleType(module, #Name "Type", mlirTVMFFIABI##Name##TypeGet,           \
                 mlirTypeIsATVMFFIABI##Name##Type,                             \
                 mlirTVMFFIABI##Name##TypeGetTypeID)

  BIND_GENERIC_TYPE(Any);
  BIND_GENERIC_TYPE(Array);
  BIND_GENERIC_TYPE(Bool);
  BIND_GENERIC_TYPE(DType);
  BIND_GENERIC_TYPE(Device);
  BIND_GENERIC_TYPE(Exception);
  BIND_GENERIC_TYPE(Float);
  BIND_GENERIC_TYPE(Function);
  BIND_GENERIC_TYPE(Int);
  BIND_GENERIC_TYPE(None);
  BIND_GENERIC_TYPE(Object);
  BIND_GENERIC_TYPE(PackArguments);
  BIND_GENERIC_TYPE(RawStr);
  BIND_GENERIC_TYPE(SmallStr);
  BIND_GENERIC_TYPE(Str);
  BIND_GENERIC_TYPE(Tensor);

#undef BIND_GENERIC_TYPE

  module.def(
      "register_dialect",
      [](MlirContext context, bool load) {
        MlirDialectHandle const handle = mlirGetDialectHandle__tvm_ffi_abi__();
        mlirDialectHandleRegisterDialect(handle, context);
        if (load) {
          mlirDialectHandleLoadDialect(handle, context);
        }
      },
      nb::arg("context").none() = nb::none(), nb::arg("load") = true);
}
