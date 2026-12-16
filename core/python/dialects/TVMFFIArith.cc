// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

#include "trident-c/core/Dialects.h"
#include <mlir-c/IR.h>
#include <mlir/Bindings/Python/NanobindAdaptors.h>

namespace nb = nanobind;

NB_MODULE(_tvm_ffi_arith, module) {
  module.doc() = "TVM FFI arithmetic dialect bindings";
  module.def(
      "register_dialect",
      [](MlirContext context, bool load) {
        MlirDialectHandle const handle =
            mlirGetDialectHandle__tvm_ffi_arith__();
        mlirDialectHandleRegisterDialect(handle, context);
        if (load) {
          mlirDialectHandleLoadDialect(handle, context);
        }
      },
      nb::arg("context").none() = nb::none(), nb::arg("load") = true);
}
