//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef TRIDENT_CORE_DIALECT_TVMFFI_API_IR_TVMFFIATTRS_TD_
#define TRIDENT_CORE_DIALECT_TVMFFI_API_IR_TVMFFIATTRS_TD_

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/CommonAttrConstraints.td"
include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIBase.td"
include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIInterfaces.td"

def TVMFFIAPI_ConstantSpecializationAttr
    : AttrDef<TVMFFIAPI_Dialect, "ConstantSpecialization",
              [DeclareAttrInterfaceMethods<
                  TVMFFIAPI_SpecializationAttrInterface>]> {
  let mnemonic = "constant_specialization";
  let summary = "Triton constant specialization assumption";
  let parameters = (ins "::mlir::Attribute":$value);
  // clang-format off
  let assemblyFormat = [{ `<` `value` `=` $value `>` }];
  // clang-format on
  let genVerifyDecl = 1;
}

def TVMFFIAPI_KernelSpecializationArrayAttr
    : TypedArrayAttrBase<TVMFFIAPI_SpecializationAttrInterface,
                         "array of Triton argument specializations">;

def TVMFFIAPI_VariableSpecializationAttr
    : AttrDef<TVMFFIAPI_Dialect, "VariableSpecialization",
              [DeclareAttrInterfaceMethods<
                  TVMFFIAPI_SpecializationAttrInterface>]> {
  let mnemonic = "variable_specialization";
  let summary = "Triton variable specialization assumption";
  let parameters = (ins "::mlir::TypeAttr":$kind,
      DefaultValuedParameter<"uint64_t", "1">:$divisibility,
      DefaultValuedParameter<"bool", "false">:$isUnsigned,
      DefaultValuedParameter<"int64_t", "-1">:$dtypeCode,
      DefaultValuedParameter<"int64_t", "0">:$dtypeBits,
      DefaultValuedParameter<"int64_t", "0">:$dtypeLanes,
      DefaultValuedParameter<"bool", "false">:$excludeOne,
      DefaultValuedParameter<"uint64_t", "1">:$notDivisible,
      DefaultValuedParameter<"bool", "false">:$excludeI32);
  let extraClassDeclaration = [{
    bool isPhysicalOnly() const {
      return getDivisibility() == 1 && getNotDivisible() == 1 &&
             getDtypeCode() < 0 && !getExcludeOne() && !getExcludeI32();
    }
  }];
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def TVMFFIAPI_IntegerClassificationAttr
    : AttrDef<TVMFFIAPI_Dialect, "IntegerClassification",
              [DeclareAttrInterfaceMethods<
                  TVMFFIAPI_ClassificationAttrInterface>]> {
  let mnemonic = "integer_classification";
  let parameters = (ins "int64_t":$operand_index,
      DefaultValuedParameter<
                        "mlir::StringAttr",
                        "::mlir::StringAttr::get($_ctxt, \"none\")">:$bucket,
      DefaultValuedParameter<"int64_t", "INT64_MIN">:$min_value,
      DefaultValuedParameter<"int64_t", "INT64_MAX">:$max_value,
      DefaultValuedParameter<"bool", "false">:$lower_proven,
      DefaultValuedParameter<"bool", "false">:$upper_proven,
      DefaultValuedParameter<"bool", "false">:$specialize_one,
      DefaultValuedParameter<"uint64_t", "1">:$divisibility,
      DefaultValuedParameter<"bool", "false">:$abi_class);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def TVMFFIAPI_TensorClassificationAttr
    : AttrDef<TVMFFIAPI_Dialect, "TensorClassification",
              [DeclareAttrInterfaceMethods<
                  TVMFFIAPI_ClassificationAttrInterface>]> {
  let mnemonic = "tensor_classification";
  let parameters = (ins "int64_t":$operand_index,
      DefaultValuedParameter<"bool", "false">:$include_dtype,
      DefaultValuedParameter<"uint64_t", "1">:$divisibility);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def TVMFFIAPI_SingletonClassificationAttr
    : AttrDef<TVMFFIAPI_Dialect, "SingletonClassification",
              [DeclareAttrInterfaceMethods<
                  TVMFFIAPI_ClassificationAttrInterface>]> {
  let mnemonic = "singleton_classification";
  let parameters = (ins "int64_t":$operand_index);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def TVMFFIAPI_FunctionRouteAttr : AttrDef<TVMFFIAPI_Dialect, "FunctionRoute"> {
  let mnemonic = "function_route";
  let summary = "Ordered route fields for dynamic launch record lookup";
  let parameters = (ins "mlir::StringAttr":$site, "mlir::ArrayAttr":$fields);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

#endif // TRIDENT_CORE_DIALECT_TVMFFI_API_IR_TVMFFIATTRS_TD_
