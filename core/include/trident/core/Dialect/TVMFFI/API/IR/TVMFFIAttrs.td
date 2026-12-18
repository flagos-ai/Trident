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
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def TVMFFIAPI_IntRangeGuardAttr
    : AttrDef<TVMFFIAPI_Dialect, "IntRangeGuard",
              [DeclareAttrInterfaceMethods<
                  TVMFFIAPI_SpecializationAttrInterface>]> {
  let mnemonic = "int_range_guard";
  let parameters = (ins "int64_t":$lower, "int64_t":$upper);
  let assemblyFormat = "`<` `lower` `=` $lower `,` `upper` `=` $upper `>`";
  let genVerifyDecl = 1;
}

def TVMFFIAPI_OperandGuardAttr : AttrDef<TVMFFIAPI_Dialect, "OperandGuard"> {
  let mnemonic = "operand_guard";
  let parameters = (ins "int64_t":$index,
      "::trident::tvm_ffi::api::SpecializationAttrInterface":$guard);
  let assemblyFormat = "`<` `index` `=` $index `,` `guard` `=` $guard `>`";
  let genVerifyDecl = 1;
}

def TVMFFIAPI_RouteMapAttr : AttrDef<TVMFFIAPI_Dialect, "RouteMap"> {
  let mnemonic = "route_map";
  let summary = "Module-global route map for dynamic Triton dispatch";
  let parameters = (ins "::mlir::StringAttr":$site,
      "int64_t":$operandIndex,
      "int64_t":$minValue, "int64_t":$maxValue,
      "::mlir::StringAttr":$strategy, "::mlir::StringAttr":$jitMode,
      "::mlir::ArrayAttr":$residualGuards);
  // clang-format off
  let assemblyFormat = [{
    `<` `site` `=` $site `,`
    `operand_index` `=` $operandIndex `,` `min_value` `=` $minValue `,`
    `max_value` `=` $maxValue `,` `strategy` `=` $strategy `,`
    `jit_mode` `=` $jitMode `,` `residual_guards` `=` $residualGuards `>`
  }];
  // clang-format on
  let genVerifyDecl = 1;
}

def TVMFFIAPI_RouteFieldAttr : AttrDef<TVMFFIAPI_Dialect, "RouteField"> {
  let mnemonic = "route_field";
  let parameters = (ins "int64_t":$operand_index,
      "int64_t":$min_value, "int64_t":$max_value,
      "mlir::StringAttr":$strategy, "mlir::StringAttr":$jit_mode,
      "int64_t":$bit_offset, "int64_t":$bit_width);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def TVMFFIAPI_FunctionRouteAttr : AttrDef<TVMFFIAPI_Dialect, "FunctionRoute"> {
  let mnemonic = "function_route";
  let summary = "Lossless packed key for module-global function dispatch";
  let parameters = (ins "mlir::StringAttr":$site,
      "mlir::ArrayAttr":$fields, "mlir::ArrayAttr":$residual_guards,
      "mlir::DenseI32ArrayAttr":$schema_indices);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

#endif // TRIDENT_CORE_DIALECT_TVMFFI_API_IR_TVMFFIATTRS_TD_
