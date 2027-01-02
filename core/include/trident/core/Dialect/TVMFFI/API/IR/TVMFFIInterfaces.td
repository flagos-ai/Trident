#ifndef TRIDENT_TVMFFI_API_INTERFACES_TD_
#define TRIDENT_TVMFFI_API_INTERFACES_TD_
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

include "mlir/IR/OpBase.td"

def TVMFFIAPI_SpecializationAttrInterface
    : AttrInterface<"SpecializationAttrInterface"> {
  let cppNamespace = "::trident::tvm_ffi::api";
  // clang-format off
  let description = [{
    Describes a Triton argument specialization and materializes its runtime
    precondition when one is required.
  }];
  // clang-format on
  let methods =
      [InterfaceMethod<"Builds the specialization check on the un-truncated "
                       "source operand, or returns a "
                       "null value when "
                       "the specialization has no runtime precondition.",
                       "::mlir::Value", "buildCheck",
                       (ins "::mlir::OpBuilder &":$builder,
                           "::mlir::Location":$loc, "::mlir::Value":$operand)>,
       InterfaceMethod<
           "Returns the native type used to evaluate this specialization.",
           "::mlir::Type", "getTargetType", (ins)>];
}

def TVMFFIAPI_ClassificationAttrInterface
    : AttrInterface<"ClassificationAttrInterface"> {
  let cppNamespace = "::trident::tvm_ffi::api";
  let methods =
      [InterfaceMethod<"Returns the dispatch operand index.", "int64_t",
                       "getOperandIndex", (ins)>,
       InterfaceMethod<"Prepare the source before checking bounds.",
                       "::mlir::Value", "prepareOperand",
                       (ins "::mlir::OpBuilder &":$builder,
                           "::mlir::Location":$loc, "::mlir::Value":$operand)>,
       InterfaceMethod<"Return the precondition or a null value.",
                       "::mlir::Value", "buildCheck",
                       (ins "::mlir::OpBuilder &":$builder,
                           "::mlir::Location":$loc, "::mlir::Value":$operand)>,
       InterfaceMethod<"Encode a checked source as one non-negative i64.",
                       "::mlir::Value", "buildClassification",
                       (ins "::mlir::OpBuilder &":$builder,
                           "::mlir::Location":$loc, "::mlir::Value":$operand)>];
}

#endif
