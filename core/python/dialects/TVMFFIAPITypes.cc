//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident-c/core/TVMFFIAPITypes.h"
#include "trident-c/core/Dialects.h"
#include <cstdint>
#include <mlir-c/Diagnostics.h>
#include <mlir-c/IR.h>
#include <mlir-c/Support.h>
#include <mlir/Bindings/Python/NanobindAdaptors.h>
#include <nanobind/stl/vector.h> // IWYU pragma: keep
#include <string>
#include <vector>

namespace nb = nanobind;
using mlir::python::nanobind_adaptors::mlir_type_subclass;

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

template <typename GetFn, typename IsaFn, typename TypeIDFn>
void bindSimpleType(nb::module_ &module, char const *className, GetFn getType,
                    IsaFn isaType, TypeIDFn getTypeID) {
  mlir_type_subclass typeClass(module, className, isaType, getTypeID);
  typeClass.def_staticmethod(
      "get", [getType](MlirContext context) { return getType(context); },
      nb::arg("context").none() = nb::none());
}

void bindArrayType(nb::module_ &module) {
  mlir_type_subclass typeClass(module, "ArrayType",
                               mlirTypeIsATVMFFIAPIArrayType,
                               mlirTVMFFIAPIArrayTypeGetTypeID);
  typeClass
      .def_staticmethod(
          "get",
          [](MlirType element, MlirContext context) -> MlirType {
            DiagnosticCapture diagnostics(context);
            const MlirType type = mlirTVMFFIAPIArrayTypeGetChecked(
                mlirLocationUnknownGet(context), element);
            if (mlirTypeIsNull(type)) {
              throw nb::value_error(diagnostics.message().c_str());
            }
            return type;
          },
          nb::arg("element_type"), nb::kw_only(),
          nb::arg("context").none() = nb::none())
      .def_property_readonly("element_type", [](MlirType type) {
        return mlirTVMFFIAPIArrayTypeGetElementType(type);
      });
}

template <typename CheckedFn, typename NumTypesFn, typename GetTypeFn,
          typename IsaFn, typename TypeIDFn>
void bindAggregateType(nb::module_ &module, char const *className,
                       CheckedFn checkedGet, NumTypesFn getNumTypes,
                       GetTypeFn getType, IsaFn isaType, TypeIDFn getTypeID) {
  mlir_type_subclass typeClass(module, className, isaType, getTypeID);
  typeClass.def_staticmethod(
      "get",
      [checkedGet](const std::vector<MlirType> &types,
                   MlirContext context) -> MlirType {
        DiagnosticCapture diagnostics(context);
        const MlirType type = checkedGet(
            mlirLocationUnknownGet(context), static_cast<intptr_t>(types.size()),
            types.data());
        if (mlirTypeIsNull(type)) {
          throw nb::value_error(diagnostics.message().c_str());
        }
        return type;
      },
      nb::arg("types"), nb::kw_only(),
      nb::arg("context").none() = nb::none());
  typeClass.def_property_readonly(
      "types", [getNumTypes, getType](MlirType type) -> nb::tuple {
        nb::list members;
        const intptr_t size = getNumTypes(type);
        for (intptr_t index = 0; index < size; ++index) {
          members.append(getType(type, index));
        }
        return nb::tuple(members);
      });
}

} // namespace

NB_MODULE(_tvm_ffi_api, module) {
  module.doc() = "TVM FFI API dialect bindings";
#define BIND_GENERIC_TYPE(Name)                                                \
  bindSimpleType(module, #Name "Type", mlirTVMFFIAPI##Name##TypeGet,          \
                 mlirTypeIsATVMFFIAPI##Name##Type,                             \
                 mlirTVMFFIAPI##Name##TypeGetTypeID)

  BIND_GENERIC_TYPE(Any);
  BIND_GENERIC_TYPE(Exception);
  BIND_GENERIC_TYPE(Function);
  BIND_GENERIC_TYPE(Str);
  BIND_GENERIC_TYPE(Tensor);

#undef BIND_GENERIC_TYPE

  bindArrayType(module);
  bindAggregateType(module, "TupleType", mlirTVMFFIAPITupleTypeGetChecked,
                    mlirTVMFFIAPITupleTypeGetNumTypes,
                    mlirTVMFFIAPITupleTypeGetType,
                    mlirTypeIsATVMFFIAPITupleType,
                    mlirTVMFFIAPITupleTypeGetTypeID);
  bindAggregateType(module, "UnionType", mlirTVMFFIAPIUnionTypeGetChecked,
                    mlirTVMFFIAPIUnionTypeGetNumTypes,
                    mlirTVMFFIAPIUnionTypeGetType,
                    mlirTypeIsATVMFFIAPIUnionType,
                    mlirTVMFFIAPIUnionTypeGetTypeID);

  module.def(
      "register_dialect",
      [](MlirContext context, bool load) {
        MlirDialectHandle const handle = mlirGetDialectHandle__tvm_ffi_api__();
        mlirDialectHandleRegisterDialect(handle, context);
        if (load) {
          mlirDialectHandleLoadDialect(handle, context);
        }
      },
      nb::arg("context").none() = nb::none(), nb::arg("load") = true);
}
