//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFITypes.h"
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFITypes.h"
#include "trident/core/Dialect/TVMFFI/Support/TVMFFIInterfaces.h"
#include "trident/core/Dialect/TVMFFI/Support/TVMFFITypes.h"
#include "trident/core/Utils/InferTypeProperties.h"
#include <cassert>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMTypes.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/Block.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypeInterfaces.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/OpDefinition.h>
#include <mlir/IR/OpImplementation.h>
#include <mlir/IR/OperationSupport.h>
#include <mlir/IR/Region.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/IR/Types.h>
#include <mlir/IR/Value.h>
#include <mlir/IR/ValueRange.h>
#include <mlir/Support/LLVM.h>
#include <optional>
#include <string>

namespace trident::tvm_ffi::api {

mlir::OpFoldResult DowncastOp::fold(FoldAdaptor) {
  if (UpcastOp upcast = getValue().getDefiningOp<UpcastOp>();
      upcast && upcast.getValue().getType() == getType()) {
    return upcast.getValue();
  } else if (getValue().getType() == getType()) {
    return getValue();
  } else {
    return {};
  }
}

mlir::OpFoldResult GetOp::fold(FoldAdaptor) {
  if (abi::ToOp to = getOperand().getDefiningOp<abi::ToOp>()) {
    return to.getValue();
  } else if (abi::ConstantBoolOp constant =
                 getOperand().getDefiningOp<abi::ConstantBoolOp>()) {
    return constant.getValueAttr();
  } else if (abi::ConstantFloatOp constant =
                 getOperand().getDefiningOp<abi::ConstantFloatOp>()) {
    return constant.getValueAttr();
  } else if (abi::ConstantIntOp constant =
                 getOperand().getDefiningOp<abi::ConstantIntOp>()) {
    return constant.getValueAttr();
  } else {
    return {};
  }
}

mlir::LogicalResult
TupleUnconstructOp::fold(FoldAdaptor,
                         llvm::SmallVectorImpl<mlir::OpFoldResult> &results) {
  TupleConstructOp construct = getContainer().getDefiningOp<TupleConstructOp>();
  // Empty projections are removed by DCE, not an in-place fold.
  if (!construct || getElements().empty()) {
    return mlir::failure();
  }
  llvm::append_range(results, construct.getElements());
  return mlir::success();
}

mlir::OpFoldResult UpcastOp::fold(FoldAdaptor) {
  return getValue().getType() == getType() ? getValue() : mlir::OpFoldResult{};
}

bool CallOp::isCompatibleReturnTypes(mlir::TypeRange lhs, mlir::TypeRange rhs) {
  return lhs.size() == 2 && rhs.size() == 2 && lhs[0] == rhs[0] &&
         mlir::isa<AnyType, abi::AnyType>(lhs[1]) &&
         mlir::isa<AnyType, abi::AnyType>(rhs[1]);
}

bool PackCallOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                         mlir::TypeRange rhs) {
  return CallOp::isCompatibleReturnTypes(lhs, rhs);
}

bool PackGetOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                        mlir::TypeRange rhs) {
  return lhs.size() == 1 && rhs.size() == 1 &&
         mlir::isa<AnyType, abi::AnyType>(lhs[0]) &&
         mlir::isa<AnyType, abi::AnyType>(rhs[0]);
}

bool ExceptionOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                          mlir::TypeRange rhs) {
  return lhs.size() == 1 && rhs.size() == 1 &&
         mlir::isa<ExceptionType, abi::ExceptionType>(lhs[0]) &&
         mlir::isa<ExceptionType, abi::ExceptionType>(rhs[0]);
}

bool FunctionGetGlobalOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                                  mlir::TypeRange rhs) {
  return lhs.size() == 1 && rhs.size() == 1 &&
         mlir::isa<FunctionType, abi::FunctionType>(lhs[0]) &&
         mlir::isa<FunctionType, abi::FunctionType>(rhs[0]);
}

bool TensorCloneOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                            mlir::TypeRange rhs) {
  return lhs.size() == 1 && rhs.size() == 1 &&
         mlir::isa<TensorType, abi::TensorType>(lhs[0]) &&
         mlir::isa<TensorType, abi::TensorType>(rhs[0]);
}

bool TensorLiteralOp::isCompatibleReturnTypes(mlir::TypeRange lhs,
                                              mlir::TypeRange rhs) {
  return lhs.size() == 1 && rhs.size() == 1 &&
         mlir::isa<TensorType, abi::TensorType>(lhs[0]) &&
         mlir::isa<TensorType, abi::TensorType>(rhs[0]);
}

mlir::LogicalResult ArrayCreateOp::verify() {
  ArrayType const type = getResult().getType();
  if (!llvm::all_of(getElements(), [&](mlir::Value value) -> bool {
        return value.getType() == type.getElementType();
      })) {
    return emitOpError("elements must match the array element type");
  }
  return mlir::success();
}

mlir::Block *PackFuncOp::addEntryBlock(mlir::OpBuilder &builder) {
  if (mlir::Block *entry = getEntryBlock()) {
    return entry;
  }
  llvm::SmallVector<mlir::Location> const locations(getArgumentTypes().size(),
                                                    getLoc());
  return builder.createBlock(&getBody(), {}, getArgumentTypes(), locations);
}

mlir::Block *PackFuncOp::getEntryBlock() {
  mlir::Region &body = getBody();
  return body.empty() ? nullptr : &body.front();
}

mlir::LogicalResult PackFuncOp::verify() {
  if (getArgumentTypes().size() != 1 ||
      !mlir::isa<abi::PackArgumentsType>(getArgumentTypes().front())) {
    return emitOpError("requires exactly one pack.arguments input");
  }
  if (getResultTypes().size() != 1 ||
      !mlir::isa<TVMFFICABIType>(getResultTypes().front())) {
    return emitOpError("function must return exactly one C ABI value");
  }
  return mlir::success();
}

mlir::LogicalResult PackCallOp::verify() {
  mlir::Operation *callee = mlir::SymbolTable::lookupNearestSymbolFrom(
      getOperation(), getCalleeAttr());
  if (!callee) {
    // Function conversion replaces packed definitions with their ABI symbols.
    std::string const name = "__tvm_ffi_" + getCallee().str();
    callee = mlir::SymbolTable::lookupNearestSymbolFrom(
        getOperation(), mlir::StringAttr::get(getContext(), name));
  }
  if (mlir::isa_and_nonnull<PackFuncOp, mlir::func::FuncOp>(callee)) {
    return mlir::success();
  }
  if (mlir::isa_and_nonnull<FuncOp>(callee)) {
    return mlir::success();
  }
  return emitOpError("callee must be a local packed entry");
}

mlir::Block *FuncOp::addEntryBlock(mlir::OpBuilder &builder) {
  if (mlir::Block *entry = getEntryBlock()) {
    return entry;
  }
  llvm::SmallVector<mlir::Location> const locations(getArgumentTypes().size(),
                                                    getLoc());
  return builder.createBlock(&getBody(), {}, getArgumentTypes(), locations);
}

mlir::Block *FuncOp::getEntryBlock() {
  mlir::Region &body = getBody();
  return body.empty() ? nullptr : &body.front();
}

mlir::LogicalResult FuncOp::verify() {
  if (llvm::any_of(getArgumentTypes(), [](mlir::Type type) -> bool {
        return mlir::isa<abi::PackArgumentsType>(type);
      })) {
    return emitOpError("pack.arguments inputs require pack.func");
  }
  if (getResultTypes().size() != 1 ||
      !mlir::isa<TVMFFICABIType>(getResultTypes().front())) {
    return emitOpError("function must return exactly one C ABI value; use a "
                       "tuple for multiple values and None for no value");
  }
  return mlir::success();
}

mlir::LogicalResult GetOp::inferReturnTypes(
    mlir::MLIRContext *, std::optional<mlir::Location>,
    mlir::ValueRange operands, mlir::DictionaryAttr,
    trident::InferTypeProperties, mlir::RegionRange,
    llvm::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  if (operands.size() != 1) {
    return mlir::failure();
  }
  mlir::Type const inputType = operands.front().getType();
  auto nativeTypeInterface =
      mlir::dyn_cast<TVMFFINativeTypeInterface>(inputType);
  if (!nativeTypeInterface) {
    return mlir::failure();
  }
  inferredReturnTypes.push_back(nativeTypeInterface.getNativeType());
  return mlir::success();
}

mlir::LogicalResult GetOp::verify() {
  mlir::Type const tvmFFIType = getOperand().getType();
  mlir::Type const resultType = getResult().getType();
  auto nativeTypeInterface =
      mlir::dyn_cast<TVMFFINativeTypeInterface>(tvmFFIType);
  return nativeTypeInterface &&
                 nativeTypeInterface.getNativeType() == resultType
             ? mlir::success()
             : emitOpError("unsupported get from ")
                   << tvmFFIType << " to " << resultType;
}

mlir::ParseResult KernelLaunchOp::parseKernelArguments(
    mlir::OpAsmParser &parser,
    llvm::SmallVectorImpl<mlir::OpAsmParser::UnresolvedOperand> &operands,
    llvm::SmallVectorImpl<mlir::Type> &types,
    mlir::ArrayAttr &specializations) {
  llvm::SmallVector<mlir::Attribute> parsedSpecializations;

  do {
    mlir::OpAsmParser::UnresolvedOperand operand;
    if (parser.parseOperand(operand) || parser.parseColon()) {
      return mlir::failure();
    }

    mlir::Type type;
    if (parser.parseType(type)) {
      return mlir::failure();
    }

    mlir::Attribute specialization;
    if (parser.parseAttribute(specialization)) {
      return mlir::failure();
    }
    parsedSpecializations.push_back(specialization);
    operands.push_back(operand);
    types.push_back(type);
  } while (mlir::succeeded(parser.parseOptionalComma()));

  specializations =
      mlir::ArrayAttr::get(parser.getContext(), parsedSpecializations);
  return mlir::success();
}

void KernelLaunchOp::printKernelArguments(mlir::OpAsmPrinter &printer,
                                          mlir::Operation *op [[maybe_unused]],
                                          mlir::OperandRange operands,
                                          mlir::TypeRange types,
                                          mlir::ArrayAttr specializations) {
  assert(operands.size() == types.size());
  assert(specializations.size() == operands.size());

  llvm::interleaveComma(llvm::enumerate(llvm::zip(operands, types)),
                        printer.getStream(), [&](auto indexedOperandAndType) {
                          auto [index, operandsAndType] = indexedOperandAndType;
                          auto [operand, type] = operandsAndType;
                          printer.printOperand(operand);
                          printer << " : ";
                          printer.printType(type);
                          printer << ' ';
                          printer.printAttribute(specializations[index]);
                        });
}

template <typename Op> static mlir::LogicalResult verifyLaunch(Op op) {
  if (!mlir::isa<abi::NoneType>(
          mlir::cast<TVMFFIResultTypeInterface>(op.getResult().getType())
              .getPayloadType())) {
    return op.emitOpError("must return Result<None>");
  }
  if (op.getSpecializations().size() != op.getKernelOperands().size()) {
    return op.emitOpError(
        "specializations and kernel operands must have the same size");
  }
  return mlir::success();
}

mlir::LogicalResult KernelLaunchOp::verify() { return verifyLaunch(*this); }

mlir::LogicalResult DynamicKernelLaunchOp::verify() {
  return verifyLaunch(*this);
}

mlir::LogicalResult DynamicIndexedKernelLaunchOp::verify() {
  // A guard-only operand would shift every subsequent source index.
  for (auto attr : getSpecializations())
    if (!mlir::isa<VariableSpecializationAttr>(attr))
      return emitOpError("indexed slots require variable specializations");
  return verifyLaunch(*this);
}

mlir::ParseResult TritonDispatchOp::parseDispatchOperandTypes(
    mlir::OpAsmParser &parser, llvm::SmallVectorImpl<mlir::Type> &types) {
  if (parser.parseLParen())
    return mlir::failure();
  if (mlir::succeeded(parser.parseOptionalRParen()))
    return mlir::success();
  do {
    mlir::Type type;
    if (parser.parseType(type))
      return mlir::failure();
    types.push_back(type);
  } while (mlir::succeeded(parser.parseOptionalComma()));
  return parser.parseRParen();
}

void TritonDispatchOp::printDispatchOperandTypes(mlir::OpAsmPrinter &printer,
                                                 mlir::Operation *,
                                                 mlir::TypeRange types) {
  printer << "(";
  llvm::interleaveComma(types, printer,
                        [&](mlir::Type type) { printer.printType(type); });
  printer << ")";
}

mlir::LogicalResult TritonDispatchOp::verify() {
  auto resultType =
      mlir::dyn_cast<TVMFFIResultTypeInterface>(getResult().getType());
  if (!resultType || !mlir::isa<abi::NoneType>(resultType.getPayloadType()))
    return emitOpError("must return Result<None>");
  if (getRegions().empty())
    return emitOpError(
        "requires at least one region for the trailing fallback");
  auto functionRoute = getFunctionRouteAttr();
  if (!functionRoute && getRegions().size() != getCases().size() + 1)
    return emitOpError(
        "region count must equal cases count plus one trailing fallback");
  if (functionRoute && (!getCases().empty() || getNumRegions() > 2))
    return emitOpError("function_route requires empty cases and one fallback "
                       "region, optionally followed by a hit region");
  auto verifyGuard = [&](OperandGuardAttr operandGuard) -> mlir::LogicalResult {
    int64_t index = operandGuard.getIndex();
    if (index < 0 ||
        static_cast<uint64_t>(index) >= getDispatchOperands().size())
      return emitOpError("operand guard index is out of bounds");
    mlir::Type type = getDispatchOperands()[index].getType();
    auto guard = operandGuard.getGuard();
    if (mlir::isa<IntRangeGuardAttr>(guard) &&
        !mlir::isa<mlir::IntegerType, abi::IntType, abi::BoolType>(type))
      return emitOpError("int_range_guard requires an integer or TVM FFI "
                         "int/bool operand");
    if (auto variable = mlir::dyn_cast<VariableSpecializationAttr>(guard);
        variable && variable.getDtypeBits() > 0 &&
        !mlir::isa<TensorType, abi::TensorType>(type))
      return emitOpError("dtype specialization requires a tensor operand");
    return mlir::success();
  };
  if (functionRoute) {
    for (auto attr : functionRoute.getFields()) {
      auto field = mlir::cast<RouteFieldAttr>(attr);
      int64_t index = field.getOperandIndex();
      if (static_cast<uint64_t>(index) >= getDispatchOperands().size())
        return emitOpError("function_route operand_index is out of bounds");
      mlir::Type type = getDispatchOperands()[index].getType();
      if (field.getStrategy().getValue() == "ptr_align16") {
        if (!mlir::isa<TensorType, abi::TensorType,
                       mlir::LLVM::LLVMPointerType>(type))
          return emitOpError(
              "ptr_align16 requires a tensor or LLVM pointer operand");
        continue;
      }
      if (!mlir::isa<mlir::IntegerType, abi::IntType, abi::BoolType>(type))
        return emitOpError(
            "function_route requires an integer or TVM FFI int/bool operand");
      if (auto integer = mlir::dyn_cast<mlir::IntegerType>(type);
          integer && integer.getWidth() > 64)
        return emitOpError(
            "function_route operand integer width must not exceed 64 bits");
    }
    for (int32_t schemaIndex : functionRoute.getSchemaIndices().asArrayRef()) {
      if (static_cast<uint64_t>(schemaIndex) >= getDispatchOperands().size())
        return emitOpError("function_route schema_index is out of bounds");
      if (!mlir::isa<TVMFFICABIType>(
              getDispatchOperands()[schemaIndex].getType()))
        return emitOpError(
            "function_route schema operands must be TVM FFI C ABI types");
    }
    for (mlir::Attribute guard : functionRoute.getResidualGuards())
      if (mlir::failed(verifyGuard(mlir::cast<OperandGuardAttr>(guard))))
        return mlir::failure();
  }
  for (mlir::Attribute entry : getCases()) {
    auto clauses = mlir::dyn_cast<mlir::ArrayAttr>(entry);
    if (!clauses || clauses.empty())
      return emitOpError("each case must be a non-empty array of clauses");
    for (mlir::Attribute clauseAttr : clauses) {
      auto clause = mlir::dyn_cast<mlir::ArrayAttr>(clauseAttr);
      if (!clause)
        return emitOpError("each clause must be an array of operand guards");
      for (mlir::Attribute guardAttr : clause) {
        auto operandGuard = mlir::dyn_cast<OperandGuardAttr>(guardAttr);
        if (!operandGuard)
          return emitOpError("each clause element must be an operand_guard");
        if (mlir::failed(verifyGuard(operandGuard)))
          return mlir::failure();
      }
    }
  }
  for (mlir::Region &region : getRegions()) {
    if (!region.hasOneBlock())
      return emitOpError("each region must contain exactly one block");
    mlir::Block &block = region.front();
    if (functionRoute && &region != &getRegions().front()) {
      auto ptr = mlir::LLVM::LLVMPointerType::get(getContext());
      auto args = block.getArguments();
      if (args.size() != 13 || args.front().getType() != ptr ||
          args[11].getType() != ptr ||
          !args[12].getType().isSignlessInteger(64) ||
          !llvm::all_of(args.slice(1, 10), [](mlir::Value arg) {
            return arg.getType().isSignlessInteger(64);
          }))
        return emitOpError("function_route hit requires !llvm.ptr, ten i64 "
                           "values, a !llvm.ptr lease and an i64 device");
    } else if (functionRoute) {
      if (block.getNumArguments() != functionRoute.getFields().size() + 1 ||
          !block.getArgument(0).getType().isInteger(1) ||
          !llvm::all_of(block.getArguments().drop_front(), [](mlir::Value arg) {
            return arg.getType().isInteger(64);
          }))
        return emitOpError("function_route fallback requires i1 followed by "
                           "one i64 per field");
    } else if (block.getNumArguments() != 0)
      return emitOpError("dispatch region blocks must have no arguments");
    auto yield = block.empty() ? DispatchYieldOp{}
                               : mlir::dyn_cast<DispatchYieldOp>(block.back());
    if (!yield)
      return emitOpError("each region must terminate with dispatch_yield");
    if (yield.getValue().getType() != getResult().getType())
      return emitOpError(
          "dispatch_yield value type must match the dispatch result");
  }
  return mlir::success();
}

mlir::LogicalResult CallOp::verify() {
  auto matches = [](mlir::Type actual, mlir::Type expected) -> bool {
    return actual == expected;
  };
  FuncOp function = mlir::SymbolTable::lookupNearestSymbolFrom<FuncOp>(
      getOperation(), getCalleeAttr());
  if (function) {
    if (function.getArgumentTypes().size() != getNumOperands() ||
        !llvm::all_of(llvm::zip(getOperandTypes(), function.getArgumentTypes()),
                      [&](auto pair) -> bool {
                        auto [actual, expected] = pair;
                        return matches(actual, expected);
                      })) {
      return emitOpError("operand types must match the callee arguments");
    }
  }
  // After function conversion the implementation has one output slot and an
  // i32 status.
  mlir::func::FuncOp lowered =
      mlir::SymbolTable::lookupNearestSymbolFrom<mlir::func::FuncOp>(
          getOperation(), getCalleeAttr());
  if (lowered) {
    mlir::FunctionType const signature = lowered.getFunctionType();
    if (signature.getNumInputs() != getNumOperands() + 1 ||
        !llvm::all_of(
            llvm::zip(getOperandTypes(), signature.getInputs().drop_back()),
            [&](auto pair) -> bool {
              auto [actual, expected] = pair;
              return matches(actual, expected);
            }) ||
        !mlir::isa<mlir::LLVM::LLVMPointerType>(signature.getInputs().back()) ||
        signature.getNumResults() != 1 ||
        !signature.getResult(0).isSignlessInteger(32)) {
      return emitOpError(
          "operand types must match the lowered callee arguments");
    }
  }
  return mlir::success();
}

mlir::LogicalResult IsaOp::verify() {
  mlir::Type const target = getTarget();
  if (!mlir::isa<TVMFFITypeIndexInterface, ArrayType, ExceptionType,
                 FunctionType, TensorType, TupleType>(target)) {
    return emitOpError("target must have a concrete runtime type index");
  }
  return mlir::success();
}

mlir::LogicalResult TensorLiteralOp::verify() {
  if (!mlir::isa<mlir::DenseElementsAttr>(getValue())) {
    return emitOpError("requires a dense elements attribute");
  }
  mlir::RankedTensorType const type =
      mlir::dyn_cast<mlir::RankedTensorType>(getValue().getType());
  if (!type || !type.hasStaticShape()) {
    return emitOpError("requires a statically shaped ranked tensor literal");
  }
  if (!mlir::isa<mlir::FloatType, mlir::IntegerType>(type.getElementType())) {
    return emitOpError(
        "requires an integer, boolean, or floating-point element type");
  }
  return mlir::success();
}

mlir::LogicalResult RouteTryCallOp::verify() {
  if (getWords().empty())
    return emitOpError("requires at least one route word");
  return mlir::success();
}

mlir::LogicalResult RouteInstallRecordOp::verify() {
  if (getWords().empty())
    return emitOpError("requires at least one route word");
  return mlir::success();
}

mlir::LogicalResult RouteInstallOp::verify() {
  if (getWords().empty())
    return emitOpError("requires at least one route word");
  return mlir::success();
}

} // namespace trident::tvm_ffi::api
