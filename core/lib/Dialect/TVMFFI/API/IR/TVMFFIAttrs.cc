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
#include <llvm/ADT/TypeSwitch.h>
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

static mlir::Value unpackTensor(mlir::OpBuilder &builder, mlir::Location loc,
                                mlir::Value source) {
  auto objectType = tvm_ffi::abi::ObjectType::get(builder.getContext());
  mlir::Value object =
      mlir::isa<TensorType>(source.getType())
          ? tvm_ffi::api::GetOp::create(builder, loc, objectType, source)
                .getResult()
          : tvm_ffi::abi::GetOp::create(builder, loc, objectType, source)
                .getResult();
  return tvm_ffi::abi::AsOp::create(
      builder, loc, dlpack::DLTensorType::get(builder.getContext()), object);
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
    auto tensor = unpackTensor(builder, loc, source);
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

mlir::LogicalResult IntegerClassificationAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    int64_t operandIndex, mlir::StringAttr bucket, int64_t minValue,
    int64_t maxValue, bool, bool, bool specializeOne, uint64_t divisibility,
    bool abiClass) {
  if (operandIndex < 0)
    return emitError() << "operand_index must be nonnegative";
  if (minValue > maxValue)
    return emitError() << "min_value must be no greater than max_value";

  auto kind = bucket.getValue();
  if (divisibility != 1 && divisibility != 16)
    return emitError() << "divisibility must be 1 or 16";
  if (kind == "none") {
    if (!specializeOne && divisibility == 1 && !abiClass &&
        minValue == INT64_MIN && maxValue == INT64_MAX)
      return emitError() << "empty integer classification";
  } else {
    if (abiClass)
      return emitError() << "abi_class requires bucket none";
    if (specializeOne)
      return emitError() << "specialize_one requires bucket none";
    if (kind == "exact") {
      __int128 span = static_cast<__int128>(maxValue) - minValue;
      if ((divisibility == 16 ? 2 * span + 1 : span) > INT64_MAX)
        return emitError() << "exact field code must fit in signed i64";
    } else if (kind == "align32" || kind == "log") {
      if (maxValue > INT32_MAX)
        return emitError() << "max_value must not exceed INT32_MAX";
      if (minValue < (kind == "log" ? 1 : 0))
        return emitError() << kind << " bucket requires min_value >= "
                           << (kind == "log" ? 1 : 0);
    } else {
      return emitError() << "unknown bucket: " << kind;
    }
  }
  return mlir::success();
}

mlir::Value IntegerClassificationAttr::prepareOperand(mlir::OpBuilder &builder,
                                                      mlir::Location loc,
                                                      mlir::Value m) const {
  auto i64 = builder.getI64Type();
  if (mlir::isa<abi::IntType, abi::BoolType>(m.getType()))
    m = abi::GetOp::create(builder, loc, m);
  auto width = mlir::cast<mlir::IntegerType>(m.getType()).getWidth();
  if (width == 1)
    m = mlir::arith::ExtUIOp::create(builder, loc, i64, m);
  else if (width < 64)
    m = mlir::arith::ExtSIOp::create(builder, loc, i64, m);

  return m;
}

mlir::Value IntegerClassificationAttr::buildCheck(mlir::OpBuilder &builder,
                                                  mlir::Location loc,
                                                  mlir::Value m) const {
  auto constant = [&](int64_t value) -> mlir::Value {
    return mlir::arith::ConstantIntOp::create(builder, loc, value, 64);
  };
  auto compare = [&](mlir::Value value, mlir::arith::CmpIPredicate pred,
                     int64_t bound) -> mlir::Value {
    return mlir::arith::CmpIOp::create(builder, loc, pred, value,
                                       constant(bound));
  };
  mlir::Value encodable;
  auto require = [&](mlir::Value condition) {
    encodable = encodable ? mlir::arith::AndIOp::create(builder, loc, encodable,
                                                        condition)
                                .getResult()
                          : condition;
  };
  if (!getLowerProven() && getMinValue() != INT64_MIN)
    require(compare(m, mlir::arith::CmpIPredicate::sge, getMinValue()));
  if (!getUpperProven() && getMaxValue() != INT64_MAX)
    require(compare(m, mlir::arith::CmpIPredicate::sle, getMaxValue()));

  return encodable;
}

mlir::Value IntegerClassificationAttr::buildClassification(
    mlir::OpBuilder &builder, mlir::Location loc, mlir::Value m) const {
  auto i64 = builder.getI64Type();
  auto constant = [&](int64_t value) -> mlir::Value {
    return mlir::arith::ConstantIntOp::create(builder, loc, value, 64);
  };
  auto compare = [&](mlir::Value value, mlir::arith::CmpIPredicate pred,
                     int64_t bound) -> mlir::Value {
    return mlir::arith::CmpIOp::create(builder, loc, pred, value,
                                       constant(bound));
  };

  auto bucket = getBucket().getValue();
  mlir::Value row;
  if (bucket == "none") {
    if (getDivisibility() == 1 && !getSpecializeOne()) {
      row = constant(0);
    } else if (getDivisibility() == 1) {
      auto one = compare(m, mlir::arith::CmpIPredicate::eq, 1);
      row = mlir::arith::ExtUIOp::create(builder, loc, i64, one);
    } else {
      auto low = mlir::arith::AndIOp::create(builder, loc, m, constant(15));
      auto divisible = compare(low, mlir::arith::CmpIPredicate::eq, 0);
      if (getSpecializeOne()) {
        auto nonOne = mlir::arith::SelectOp::create(builder, loc, divisible,
                                                    constant(2), constant(1));
        row = mlir::arith::SelectOp::create(
            builder, loc, compare(m, mlir::arith::CmpIPredicate::eq, 1),
            constant(0), nonOne);
      } else {
        row = mlir::arith::ExtUIOp::create(builder, loc, i64, divisible);
      }
    }
    if (getAbiClass()) {
      auto wide = mlir::arith::OrIOp::create(
          builder, loc, compare(m, mlir::arith::CmpIPredicate::slt, INT32_MIN),
          compare(m, mlir::arith::CmpIPredicate::sgt, INT32_MAX));
      auto offset = mlir::arith::SelectOp::create(builder, loc, wide,
                                                  constant(3), constant(0));
      row = mlir::arith::AddIOp::create(builder, loc, offset, row);
    }
  } else if (bucket == "align32") {
    mlir::Value small = constant(6);
    for (auto [bound, value] : {std::pair<int64_t, int64_t>{16, 5},
                                {8, 4},
                                {4, 3},
                                {2, 2},
                                {1, 1},
                                {0, 0}})
      small = mlir::arith::SelectOp::create(
          builder, loc, compare(m, mlir::arith::CmpIPredicate::sle, bound),
          constant(value), small);
    auto minusOne = mlir::arith::SubIOp::create(builder, loc, m, constant(1));
    auto shifted =
        mlir::arith::ShRUIOp::create(builder, loc, minusOne, constant(5));
    auto large =
        mlir::arith::AddIOp::create(builder, loc, constant(6), shifted);
    row = mlir::arith::SelectOp::create(
        builder, loc, compare(m, mlir::arith::CmpIPredicate::sgt, 32), large,
        small);
  } else if (bucket == "log") {
    auto minusOne = mlir::arith::SubIOp::create(builder, loc, m, constant(1));
    auto leading = mlir::LLVM::CountLeadingZerosOp::create(builder, loc, i64,
                                                           minusOne, false);
    auto bits =
        mlir::arith::SubIOp::create(builder, loc, constant(64), leading);
    row = mlir::arith::AddIOp::create(builder, loc, constant(1), bits);
  } else {
    row = mlir::arith::SubIOp::create(builder, loc, m, constant(getMinValue()));
  }

  if (bucket == "none" || getDivisibility() == 1)
    return row;
  auto low = mlir::arith::AndIOp::create(builder, loc, m, constant(15));
  auto divisible = compare(low, mlir::arith::CmpIPredicate::eq, 0);
  auto col = mlir::arith::ExtUIOp::create(builder, loc, i64, divisible);
  auto shifted = mlir::arith::ShLIOp::create(builder, loc, row, constant(1));
  return mlir::arith::OrIOp::create(builder, loc, shifted, col);
}

mlir::LogicalResult TensorClassificationAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    int64_t operandIndex, bool includeDtype, uint64_t divisibility) {
  if (operandIndex < 0)
    return emitError() << "operand_index must be nonnegative";
  if (divisibility != 1 && divisibility != 16)
    return emitError() << "divisibility must be 1 or 16";
  if (!includeDtype && divisibility == 1)
    return emitError() << "empty tensor classification";
  return mlir::success();
}

mlir::Value TensorClassificationAttr::buildClassification(
    mlir::OpBuilder &builder, mlir::Location loc, mlir::Value operand) const {
  auto i64 = builder.getI64Type();
  auto constant = [&](int64_t value) -> mlir::Value {
    return mlir::arith::ConstantIntOp::create(builder, loc, value, 64);
  };

  bool pointer = mlir::isa<mlir::LLVM::LLVMPointerType>(operand.getType());
  auto tensor = pointer ? operand : unpackTensor(builder, loc, operand);
  mlir::Value dtype;
  if (getIncludeDtype()) {
    auto components = dlpack::TensorDTypeOp::create(builder, loc, tensor);
    auto extend = [&](mlir::Value value) -> mlir::Value {
      return mlir::arith::ExtUIOp::create(builder, loc, i64, value);
    };
    dtype = extend(components.getCode());
    auto bits = mlir::arith::ShLIOp::create(
        builder, loc, extend(components.getBits()), constant(8));
    auto lanes = mlir::arith::ShLIOp::create(
        builder, loc, extend(components.getLanes()), constant(16));
    dtype = mlir::arith::OrIOp::create(builder, loc, dtype, bits);
    dtype = mlir::arith::OrIOp::create(builder, loc, dtype, lanes);

    if (getDivisibility() == 1)
      return dtype;
  }
  mlir::Value data = tensor;
  if (!pointer)
    data = dlpack::TensorDataOp::create(
        builder, loc, mlir::LLVM::LLVMPointerType::get(getContext()), tensor);
  auto addr = mlir::LLVM::PtrToIntOp::create(builder, loc, i64, data);
  auto low = mlir::arith::AndIOp::create(builder, loc, addr, constant(15));
  auto aligned = mlir::arith::CmpIOp::create(
      builder, loc, mlir::arith::CmpIPredicate::eq, low, constant(0));
  mlir::Value word = mlir::arith::ExtUIOp::create(builder, loc, i64, aligned);
  if (dtype) {
    auto shifted =
        mlir::arith::ShLIOp::create(builder, loc, dtype, constant(1));
    word = mlir::arith::OrIOp::create(builder, loc, shifted, word);
  }

  return word;
}

mlir::LogicalResult SingletonClassificationAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    int64_t operandIndex) {
  if (operandIndex < 0)
    return emitError() << "operand_index must be nonnegative";
  return mlir::success();
}

mlir::Value SingletonClassificationAttr::buildClassification(
    mlir::OpBuilder &builder, mlir::Location loc, mlir::Value) const {
  return mlir::arith::ConstantIntOp::create(builder, loc, 0, 64);
}

mlir::Value
TensorClassificationAttr::prepareOperand(mlir::OpBuilder &, mlir::Location,
                                         mlir::Value operand) const {
  return operand;
}

mlir::Value TensorClassificationAttr::buildCheck(mlir::OpBuilder &,
                                                 mlir::Location,
                                                 mlir::Value) const {
  return {};
}

mlir::Value
SingletonClassificationAttr::prepareOperand(mlir::OpBuilder &, mlir::Location,
                                            mlir::Value operand) const {
  return operand;
}

mlir::Value SingletonClassificationAttr::buildCheck(mlir::OpBuilder &,
                                                    mlir::Location,
                                                    mlir::Value) const {
  return {};
}

mlir::LogicalResult FunctionRouteAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    mlir::StringAttr site, mlir::ArrayAttr fields) {
  if (site.getValue().empty())
    return emitError() << "site must be nonempty";
  if (fields.empty())
    return emitError() << "fields must be nonempty";
  llvm::SmallDenseSet<int64_t> operands;
  for (mlir::Attribute attr : fields) {
    auto field = mlir::dyn_cast<ClassificationAttrInterface>(attr);
    if (!field)
      return emitError() << "each fields element must be a classification";
    if (mlir::isa<SingletonClassificationAttr>(field) && fields.size() != 1)
      return emitError() << "singleton must be the sole field";
    if (!operands.insert(field.getOperandIndex()).second)
      return emitError() << "fields must not contain duplicate operand_index";
  }
  return mlir::success();
}

} // namespace trident::tvm_ffi::api
