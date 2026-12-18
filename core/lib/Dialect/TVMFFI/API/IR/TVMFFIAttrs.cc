//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIAttrs.h"
#include "trident/core/Dialect/DLPack/IR/DLPackOps.h"
#include "trident/core/Dialect/DLPack/IR/DLPackTypes.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFITypes.h"
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/Support/TVMFFITypes.h"
#include <cstdint>
#include <llvm/ADT/APInt.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/STLFunctionalExtras.h>
#include <llvm/ADT/SmallSet.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <llvm/ADT/StringSet.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/LLVMIR/LLVMAttrs.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/LLVMIR/LLVMTypes.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributeInterfaces.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/DialectImplementation.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/Types.h>
#include <mlir/IR/Value.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>

namespace trident::tvm_ffi::api {

// Recursive traversal mirrors the nested tuple attribute structure.
// NOLINTBEGIN(misc-no-recursion)
static mlir::Value buildConstantValue(mlir::OpBuilder &builder,
                                      mlir::Location loc,
                                      mlir::Attribute value) {
  return llvm::TypeSwitch<mlir::Attribute, mlir::Value>(value)
      .Case<mlir::UnitAttr>([&](mlir::UnitAttr) -> mlir::Value {
        return tvm_ffi::abi::ConstantNoneOp::create(builder, loc);
      })
      .Case<mlir::ArrayAttr>([&](mlir::ArrayAttr array) -> mlir::Value {
        llvm::SmallVector<mlir::Value> const elements = llvm::map_to_vector(
            array, [&](mlir::Attribute element) -> mlir::Value {
              return buildConstantValue(builder, loc, element);
            });
        tvm_ffi::abi::FunctionGetGlobalOp handle =
            tvm_ffi::abi::FunctionGetGlobalOp::create(
                builder, loc,
                tvm_ffi::abi::FunctionType::get(builder.getContext()),
                "ffi.Array");
        tvm_ffi::abi::FunctionCallOp call =
            tvm_ffi::abi::FunctionCallOp::create(
                builder, loc,
                tvm_ffi::abi::ArrayType::get(builder.getContext()),
                handle.getResult(), elements);
        tvm_ffi::abi::ObjectDecRefOp::create(builder, loc, handle.getResult());
        for (mlir::Value const element : llvm::reverse(elements)) {
          if (mlir::isa<tvm_ffi::abi::ArrayType>(element.getType())) {
            tvm_ffi::abi::ObjectDecRefOp::create(builder, loc, element);
          }
        }
        return call.getResult();
      })
      .Case<mlir::FloatAttr>([&](mlir::FloatAttr floating) -> mlir::Value {
        return tvm_ffi::abi::ConstantFloatOp::create(builder, loc, floating);
      })
      .Case<mlir::IntegerAttr>([&](mlir::IntegerAttr integer) -> mlir::Value {
        if (integer.getType().isInteger(1)) {
          return tvm_ffi::abi::ConstantBoolOp::create(
              builder, loc, integer.getValue().getBoolValue());
        }
        return tvm_ffi::abi::ConstantIntOp::create(builder, loc, integer);
      })
      .Case<mlir::StringAttr>([&](mlir::StringAttr string) -> mlir::Value {
        return tvm_ffi::abi::ConstantRawStrOp::create(builder, loc, string);
      });
}

static mlir::Type getConstantValueType(mlir::Attribute value,
                                       mlir::MLIRContext *context) {
  return llvm::TypeSwitch<mlir::Attribute, mlir::Type>(value)
      .Case<mlir::UnitAttr>([&](mlir::UnitAttr) -> mlir::Type {
        return tvm_ffi::abi::NoneType::get(context);
      })
      .Case<mlir::ArrayAttr>([&](mlir::ArrayAttr) -> mlir::Type {
        return tvm_ffi::abi::ArrayType::get(context);
      })
      .Case<mlir::FloatAttr>([&](mlir::FloatAttr) -> mlir::Type {
        return tvm_ffi::abi::FloatType::get(context);
      })
      .Case<mlir::IntegerAttr>([&](mlir::IntegerAttr integer) -> mlir::Type {
        if (integer.getType().isInteger(1)) {
          return tvm_ffi::abi::BoolType::get(context);
        }
        return tvm_ffi::abi::IntType::get(context);
      })
      .Case<mlir::StringAttr>([&](mlir::StringAttr) -> mlir::Type {
        return tvm_ffi::abi::RawStrType::get(context);
      });
}

static bool isValidConstantValue(mlir::Attribute value) {
  if (mlir::isa<mlir::StringAttr, mlir::UnitAttr>(value)) {
    return true;
  }
  if (auto array = mlir::dyn_cast<mlir::ArrayAttr>(value)) {
    return llvm::all_of(array, isValidConstantValue);
  }
  auto typed = mlir::dyn_cast<mlir::TypedAttr>(value);
  if (!typed) {
    return false;
  }
  mlir::Type const type = typed.getType();
  return type.isInteger(1) || type.isInteger(64) || type.isF64();
}
// NOLINTEND(misc-no-recursion)

mlir::Value ConstantSpecializationAttr::buildCheck(mlir::OpBuilder &builder,
                                                   mlir::Location loc,
                                                   mlir::Value operand) const {
  if (auto integer = mlir::dyn_cast<mlir::IntegerAttr>(getValue())) {
    if ((operand.getType().isInteger(64) || operand.getType().isInteger(1)) &&
        operand.getType() == integer.getType()) {
      auto expected = mlir::arith::ConstantOp::create(builder, loc, integer);
      return mlir::arith::CmpIOp::create(
          builder, loc, mlir::arith::CmpIPredicate::eq, operand, expected);
    }
  }
  if (auto floating = mlir::dyn_cast<mlir::FloatAttr>(getValue())) {
    if (operand.getType().isF64() && floating.getType().isF64()) {
      auto expected = mlir::arith::ConstantOp::create(builder, loc, floating);
      return mlir::arith::CmpFOp::create(
          builder, loc, mlir::arith::CmpFPredicate::OEQ, operand, expected);
    }
  }
  mlir::Value const expected = buildConstantValue(builder, loc, getValue());
  mlir::Value const matches =
      mlir::isa<TVMFFICOpaqueABIType>(operand.getType())
          ? tvm_ffi::api::EqOp::create(builder, loc, operand, expected)
                .getResult()
          : tvm_ffi::abi::EqOp::create(builder, loc, operand, expected)
                .getResult();
  if (mlir::isa<tvm_ffi::abi::ArrayType>(expected.getType())) {
    tvm_ffi::abi::ObjectDecRefOp::create(builder, loc, expected);
  }
  return matches;
}

mlir::Type ConstantSpecializationAttr::getTargetType() const {
  return getConstantValueType(getValue(), getContext());
}

mlir::LogicalResult ConstantSpecializationAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    mlir::Attribute value) {
  if (isValidConstantValue(value)) {
    return mlir::success();
  }
  return emitError() << "constant specialization requires an i1, i64, f64, "
                        "string, or tuple value (or None)";
}

mlir::Attribute VariableSpecializationAttr::parse(mlir::AsmParser &parser,
                                                  mlir::Type) {
  mlir::TypeAttr kind;
  uint64_t divisibility = 1, notDivisible = 1;
  bool isUnsigned = false, excludeOne = false, excludeI32 = false;
  int64_t dtypeCode = -1, dtypeBits = 0, dtypeLanes = 0;
  if (parser.parseLess() || parser.parseKeyword("kind") ||
      parser.parseEqual() || parser.parseAttribute(kind))
    return {};
  llvm::StringSet<> seen;
  while (mlir::succeeded(parser.parseOptionalComma())) {
    llvm::StringRef key;
    if (parser.parseKeyword(&key) || parser.parseEqual())
      return {};
    if (!seen.insert(key).second) {
      parser.emitError(parser.getCurrentLocation(), "duplicate parameter ")
          << key;
      return {};
    }
    auto parseBool = [&](bool &value) -> mlir::LogicalResult {
      llvm::StringRef spelling;
      if (parser.parseKeyword(&spelling))
        return mlir::failure();
      if (spelling != "true" && spelling != "false")
        return parser.emitError(parser.getCurrentLocation(),
                                "expected true or false");
      value = spelling == "true";
      return mlir::success();
    };
    mlir::LogicalResult result = mlir::failure();
    if (key == "divisibility")
      result = parser.parseInteger(divisibility);
    else if (key == "not_divisible")
      result = parser.parseInteger(notDivisible);
    else if (key == "is_unsigned")
      result = parseBool(isUnsigned);
    else if (key == "exclude_one")
      result = parseBool(excludeOne);
    else if (key == "exclude_i32")
      result = parseBool(excludeI32);
    else if (key == "dtype_code")
      result = parser.parseInteger(dtypeCode);
    else if (key == "dtype_bits")
      result = parser.parseInteger(dtypeBits);
    else if (key == "dtype_lanes")
      result = parser.parseInteger(dtypeLanes);
    else {
      parser.emitError(parser.getCurrentLocation(), "unknown parameter ")
          << key;
      return {};
    }
    if (mlir::failed(result))
      return {};
  }
  if (parser.parseGreater())
    return {};
  return parser.getChecked<VariableSpecializationAttr>(
      parser.getContext(), kind, divisibility, isUnsigned, dtypeCode, dtypeBits,
      dtypeLanes, excludeOne, notDivisible, excludeI32);
}

void VariableSpecializationAttr::print(mlir::AsmPrinter &printer) const {
  printer << "<kind = " << getKind();
  if (getDivisibility() != 1)
    printer << ", divisibility = " << getDivisibility();
  if (getIsUnsigned())
    printer << ", is_unsigned = true";
  if (getDtypeCode() != -1)
    printer << ", dtype_code = " << getDtypeCode();
  if (getDtypeBits() != 0)
    printer << ", dtype_bits = " << getDtypeBits();
  if (getDtypeLanes() != 0)
    printer << ", dtype_lanes = " << getDtypeLanes();
  if (getExcludeOne())
    printer << ", exclude_one = true";
  if (getNotDivisible() != 1)
    printer << ", not_divisible = " << getNotDivisible();
  if (getExcludeI32())
    printer << ", exclude_i32 = true";
  printer << ">";
}

mlir::LogicalResult VariableSpecializationAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    mlir::TypeAttr kind, uint64_t divisibility, bool isUnsigned,
    int64_t dtypeCode, int64_t dtypeBits, int64_t dtypeLanes, bool excludeOne,
    uint64_t notDivisible, bool excludeI32) {
  if (divisibility < 1 || notDivisible < 1)
    return emitError() << "divisibility and not_divisible must be at least 1";
  if (divisibility > 1 && divisibility == notDivisible)
    return emitError() << "contradictory divisibility and not_divisible";
  if ((isUnsigned || excludeOne || excludeI32) &&
      !mlir::isa<mlir::IntegerType>(kind.getValue()))
    return emitError()
           << "is_unsigned, exclude_one and exclude_i32 require integer kind";
  if (excludeI32 && !kind.getValue().isInteger(64))
    return emitError() << "exclude_i32 requires i64 kind";
  bool unset = dtypeCode == -1 && dtypeBits == 0 && dtypeLanes == 0;
  if (!unset && !(dtypeCode >= 0 && dtypeCode <= 255 && dtypeBits >= 1 &&
                  dtypeBits <= 255 && dtypeLanes >= 1 && dtypeLanes <= 65535 &&
                  mlir::isa<mlir::LLVM::LLVMPointerType>(kind.getValue())))
    return emitError()
           << "dtype fields must all be valid and require pointer kind";
  return mlir::success();
}

static mlir::Value unwrapInteger(mlir::OpBuilder &builder, mlir::Location loc,
                                 mlir::Value source) {
  if (mlir::isa<TVMFFINumericType>(source.getType()))
    source = tvm_ffi::abi::GetOp::create(builder, loc, source);
  return source;
}

mlir::Value VariableSpecializationAttr::buildCheck(mlir::OpBuilder &builder,
                                                   mlir::Location loc,
                                                   mlir::Value source) const {
  if (mlir::isa<mlir::FloatType, tvm_ffi::abi::FloatType>(source.getType()))
    return {};
  if (mlir::isa<mlir::LLVM::LLVMPointerType>(source.getType()) &&
      getDivisibility() == 1 && getNotDivisible() == 1)
    return {};
  mlir::Value condition;
  auto combine = [&](mlir::Value check) {
    condition =
        condition ? mlir::arith::AndIOp::create(builder, loc, condition, check)
                        .getResult()
                  : check;
  };
  auto constant = [&](int64_t value) -> mlir::Value {
    return mlir::arith::ConstantIntOp::create(builder, loc, value, 64);
  };
  auto compare = [&](mlir::Value value, mlir::arith::CmpIPredicate predicate,
                     int64_t bound) -> mlir::Value {
    return mlir::arith::CmpIOp::create(builder, loc, predicate, value,
                                       constant(bound));
  };
  bool pointer = false;
  mlir::Value value = source;
  if (mlir::isa<TensorType, tvm_ffi::abi::TensorType>(source.getType())) {
    if (getDtypeBits() == 0 && getDivisibility() == 1 && getNotDivisible() == 1)
      return {};
    auto objectType = tvm_ffi::abi::ObjectType::get(builder.getContext());
    mlir::Value object =
        mlir::isa<TensorType>(source.getType())
            ? tvm_ffi::api::GetOp::create(builder, loc, objectType, source)
                  .getResult()
            : tvm_ffi::abi::GetOp::create(builder, loc, objectType, source)
                  .getResult();
    mlir::Value tensor = tvm_ffi::abi::AsOp::create(
        builder, loc, dlpack::DLTensorType::get(builder.getContext()), object);
    if (getDtypeBits() > 0) {
      auto dtype = dlpack::TensorDTypeOp::create(builder, loc, tensor);
      int64_t expectedFields[] = {getDtypeCode(), getDtypeBits(),
                                  getDtypeLanes()};
      for (auto [field, expected] :
           llvm::zip(dtype.getResults(), expectedFields)) {
        auto c = mlir::arith::ConstantIntOp::create(
            builder, loc, expected,
            mlir::cast<mlir::IntegerType>(field.getType()).getWidth());
        combine(mlir::arith::CmpIOp::create(
            builder, loc, mlir::arith::CmpIPredicate::eq, field, c));
      }
    }
    if (getDivisibility() == 1 && getNotDivisible() == 1)
      return condition;
    value = dlpack::TensorDataOp::create(
        builder, loc, mlir::LLVM::LLVMPointerType::get(builder.getContext()),
        tensor);
  }
  if (mlir::isa<mlir::LLVM::LLVMPointerType>(value.getType())) {
    pointer = true;
    value = mlir::LLVM::PtrToIntOp::create(builder, loc, builder.getI64Type(),
                                           value);
  } else {
    value = unwrapInteger(builder, loc, value);
    if (!mlir::isa<mlir::IntegerType>(value.getType()))
      return {};
    bool wasBool = value.getType().isInteger(1);
    if (wasBool) {
      if (getExcludeOne() || getDivisibility() > 1 || getNotDivisible() > 1)
        value = mlir::arith::ExtUIOp::create(builder, loc, builder.getI64Type(),
                                             value);
      else
        return {};
    }
    if (value.getType().isInteger(64)) {
      if (auto kind = mlir::dyn_cast<mlir::IntegerType>(getKind().getValue());
          kind && !wasBool) {
        unsigned width = kind.getWidth();
        if (getIsUnsigned()) {
          combine(compare(value, mlir::arith::CmpIPredicate::sge, 0));
          if (width < 64)
            combine(compare(value, mlir::arith::CmpIPredicate::sle,
                            static_cast<int64_t>((uint64_t(1) << width) - 1)));
        } else if (width < 64) {
          combine(compare(value, mlir::arith::CmpIPredicate::sge,
                          -(int64_t(1) << (width - 1))));
          combine(compare(value, mlir::arith::CmpIPredicate::sle,
                          (int64_t(1) << (width - 1)) - 1));
        }
      }
      if (getExcludeI32())
        combine(mlir::arith::OrIOp::create(
            builder, loc,
            compare(value, mlir::arith::CmpIPredicate::slt, -2147483648LL),
            compare(value, mlir::arith::CmpIPredicate::sgt, 2147483647LL)));
      if (getExcludeOne())
        combine(compare(value, mlir::arith::CmpIPredicate::ne, 1));
    }
  }
  for (auto [divisor, predicate] :
       {std::pair<uint64_t, mlir::arith::CmpIPredicate>{
            getDivisibility(), mlir::arith::CmpIPredicate::eq},
        {getNotDivisible(), mlir::arith::CmpIPredicate::ne}}) {
    if (divisor <= 1)
      continue;
    // A positive uint64 divisor outside the signed range cannot be passed
    // to remsi: its signed bit pattern would change the predicate.
    if (!pointer && divisor >= (uint64_t(1) << 63)) {
      mlir::Value divisible = compare(value, mlir::arith::CmpIPredicate::eq, 0);
      if (divisor == (uint64_t(1) << 63))
        divisible = mlir::arith::OrIOp::create(
            builder, loc, divisible,
            compare(value, mlir::arith::CmpIPredicate::eq, INT64_MIN));
      if (predicate == mlir::arith::CmpIPredicate::ne)
        divisible = mlir::arith::XOrIOp::create(
            builder, loc, divisible,
            mlir::arith::ConstantIntOp::create(builder, loc, 1, 1));
      combine(divisible);
      continue;
    }
    mlir::Value remainder =
        pointer
            ? mlir::arith::RemUIOp::create(
                  builder, loc, value, constant(static_cast<int64_t>(divisor)))
                  .getResult()
            : mlir::arith::RemSIOp::create(
                  builder, loc, value, constant(static_cast<int64_t>(divisor)))
                  .getResult();
    combine(compare(remainder, predicate, 0));
  }
  return condition;
}

mlir::Type VariableSpecializationAttr::getTargetType() const {
  return getKind().getValue();
}

mlir::LogicalResult IntRangeGuardAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError, int64_t lower,
    int64_t upper) {
  if (lower > upper)
    return emitError() << "lower must not exceed upper";
  return mlir::success();
}

mlir::Type IntRangeGuardAttr::getTargetType() const {
  return mlir::IntegerType::get(getContext(), 64);
}

mlir::Value IntRangeGuardAttr::buildCheck(mlir::OpBuilder &builder,
                                          mlir::Location loc,
                                          mlir::Value source) const {
  source = unwrapInteger(builder, loc, source);
  if (source.getType().isInteger(1))
    source = mlir::arith::ExtUIOp::create(builder, loc, builder.getI64Type(),
                                          source);
  else if (auto integer = mlir::dyn_cast<mlir::IntegerType>(source.getType());
           integer && integer.getWidth() < 64)
    source = mlir::arith::ExtSIOp::create(builder, loc, builder.getI64Type(),
                                          source);
  auto lower = mlir::arith::ConstantIntOp::create(builder, loc, getLower(), 64);
  if (getLower() == getUpper())
    return mlir::arith::CmpIOp::create(
        builder, loc, mlir::arith::CmpIPredicate::eq, source, lower);
  auto upper = mlir::arith::ConstantIntOp::create(builder, loc, getUpper(), 64);
  auto ge = mlir::arith::CmpIOp::create(
      builder, loc, mlir::arith::CmpIPredicate::sge, source, lower);
  auto le = mlir::arith::CmpIOp::create(
      builder, loc, mlir::arith::CmpIPredicate::sle, source, upper);
  return mlir::arith::AndIOp::create(builder, loc, ge, le);
}

mlir::LogicalResult OperandGuardAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError, int64_t index,
    SpecializationAttrInterface) {
  if (index < 0)
    return emitError() << "operand index must be nonnegative";
  return mlir::success();
}

mlir::LogicalResult
RouteMapAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                     mlir::StringAttr site, int64_t operandIndex,
                     int64_t minValue, int64_t maxValue,
                     mlir::StringAttr strategy, mlir::StringAttr jitMode,
                     mlir::ArrayAttr residualGuards) {
  if (site.getValue().empty())
    return emitError() << "site must be nonempty";
  if (operandIndex < 0)
    return emitError() << "operand_index must be nonnegative";
  if (minValue < 0 || minValue > maxValue)
    return emitError()
           << "min_value must be nonnegative and no greater than max_value";
  if (maxValue > 2147483647)
    return emitError() << "max_value must not exceed INT32_MAX";
  auto strategyValue = strategy.getValue();
  if (strategyValue != "align32" && strategyValue != "log" &&
      strategyValue != "exact")
    return emitError() << "strategy must be align32, log, or exact";
  if (strategyValue == "log" && minValue < 1)
    return emitError() << "log strategy requires min_value >= 1";
  if (jitMode.getValue() != "none" && jitMode.getValue() != "align16")
    return emitError() << "jit_mode must be none or align16";
  for (mlir::Attribute guard : residualGuards)
    if (!mlir::isa<OperandGuardAttr>(guard))
      return emitError()
             << "each residual_guards element must be an operand_guard";
  return mlir::success();
}

mlir::LogicalResult
RouteFieldAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                       int64_t operandIndex, int64_t minValue, int64_t maxValue,
                       mlir::StringAttr strategy, mlir::StringAttr jitMode,
                       int64_t bitOffset, int64_t bitWidth) {
  if (operandIndex < 0)
    return emitError() << "operand_index must be nonnegative";
  if (minValue > maxValue)
    return emitError() << "min_value must be no greater than max_value";
  if (bitOffset < 0 || bitWidth < 1 || bitWidth > 63 ||
      bitOffset > 63 - bitWidth)
    return emitError() << "bit range must fit within 63 bits";
  auto kind = strategy.getValue();
  auto jit = jitMode.getValue();
  __int128 maxCode;
  if (kind == "jit_only") {
    if (jit != "align16" && jit != "align16_one")
      return emitError() << "jit_only requires jit_mode align16 or align16_one";
    maxCode = jit == "align16" ? 1 : 2;
  } else {
    if (jit != "none" && jit != "align16")
      return emitError() << "jit_mode must be none or align16";
    __int128 maxRow;
    if (kind == "exact") {
      maxRow =
          static_cast<__int128>(maxValue) - static_cast<__int128>(minValue);
    } else if (kind == "align32" || kind == "log") {
      if (maxValue > 2147483647)
        return emitError() << "max_value must not exceed INT32_MAX";
      if (minValue < (kind == "log" ? 1 : 0))
        return emitError() << kind << " strategy requires min_value >= "
                           << (kind == "log" ? 1 : 0);
      if (maxValue <= 1)
        maxRow = maxValue;
      else if (kind == "log" || maxValue <= 32)
        maxRow = 1 + (64 - __builtin_clzll(maxValue - 1));
      else
        maxRow = 6 + ((maxValue - 1) >> 5);
    } else {
      return emitError() << "strategy must be align32, log, exact, or jit_only";
    }
    maxCode = jit == "align16" ? maxRow * 2 + 1 : maxRow;
  }
  if (maxCode >= (static_cast<__int128>(1) << bitWidth))
    return emitError() << "max_code exceeds bit_width capacity";
  return mlir::success();
}

mlir::LogicalResult FunctionRouteAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    mlir::StringAttr site, mlir::ArrayAttr fields,
    mlir::ArrayAttr residualGuards, mlir::DenseI32ArrayAttr schemaIndices) {
  if (site.getValue().empty())
    return emitError() << "site must be nonempty";
  if (fields.empty())
    return emitError() << "fields must be nonempty";
  llvm::SmallDenseSet<int64_t> operands;
  uint64_t used = 0;
  for (mlir::Attribute attr : fields) {
    auto field = mlir::dyn_cast<RouteFieldAttr>(attr);
    if (!field)
      return emitError() << "each fields element must be a route_field";
    if (!operands.insert(field.getOperandIndex()).second)
      return emitError() << "fields must not contain duplicate operand_index";
    uint64_t mask = ((1ULL << field.getBitWidth()) - 1ULL)
                    << field.getBitOffset();
    if ((used & mask) != 0)
      return emitError() << "fields bit ranges must not overlap";
    used |= mask;
  }
  for (mlir::Attribute guard : residualGuards)
    if (!mlir::isa<OperandGuardAttr>(guard))
      return emitError()
             << "each residual_guards element must be an operand_guard";
  llvm::SmallDenseSet<int32_t> seen;
  for (int32_t index : schemaIndices.asArrayRef()) {
    if (index < 0)
      return emitError() << "schema_indices must be nonnegative";
    if (!seen.insert(index).second)
      return emitError() << "schema_indices must not contain duplicates";
  }
  return mlir::success();
}

} // namespace trident::tvm_ffi::api
