//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident-c/core/TVMFFIMonadTypes.h"
#include "trident-c/core/Dialects.h"
#include <mlir-c/Diagnostics.h>
#include <mlir-c/IR.h>
#include <mlir-c/Support.h>
#include <mlir/Bindings/Python/NanobindAdaptors.h>
#include <string>

namespace nb = nanobind;

namespace {

class DiagnosticCapture {
public:
  explicit DiagnosticCapture(MlirContext context)
      : context(context), handler(mlirContextAttachDiagnosticHandler(
                              context, handle, this, nullptr)) {}
  ~DiagnosticCapture() {
    mlirContextDetachDiagnosticHandler(context, handler);
  }

  std::string const &message() const { return diagnostics; }

private:
  static void append(MlirStringRef text, void *userData) {
    static_cast<DiagnosticCapture *>(userData)->diagnostics.append(text.data,
                                                                   text.length);
  }
  static MlirLogicalResult handle(MlirDiagnostic diagnostic, void *userData) {
    mlirDiagnosticPrint(diagnostic, append, userData);
    return mlirLogicalResultSuccess();
  }

  MlirContext context;
  MlirDiagnosticHandlerID handler;
  std::string diagnostics;
};

} // namespace

NB_MODULE(_tvm_ffi_monad, module) {
  module.doc() = "TVM FFI monad dialect bindings";
  mlir::python::nanobind_adaptors::mlir_type_subclass resultType(
      module, "ResultType", mlirTypeIsATVMFFIMonadResultType,
      mlirTVMFFIMonadResultTypeGetTypeID);
  resultType
      .def_staticmethod(
          "get",
          [](MlirType payload, MlirContext context) -> MlirType {
            DiagnosticCapture diagnostics(context);
            const MlirType type = mlirTVMFFIMonadResultTypeGetChecked(
                mlirLocationUnknownGet(context), payload);
            if (mlirTypeIsNull(type)) {
              throw nb::value_error(diagnostics.message().c_str());
            }
            return type;
          },
          nb::arg("payload_type"), nb::kw_only(),
          nb::arg("context").none() = nb::none())
      .def_property_readonly("payload_type", [](MlirType type) {
        return mlirTVMFFIMonadResultTypeGetPayloadType(type);
      });

  module.def(
      "register_dialect",
      [](MlirContext context, bool load) {
        MlirDialectHandle const handle =
            mlirGetDialectHandle__tvm_ffi_monad__();
        mlirDialectHandleRegisterDialect(handle, context);
        if (load) {
          mlirDialectHandleLoadDialect(handle, context);
        }
      },
      nb::arg("context").none() = nb::none(), nb::arg("load") = true);
}
