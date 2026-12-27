//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident/core/Dialect/TVMFFI/API/Transforms/LowerTVMFFIAPIKernelLaunch.h"
#include "trident/core/Conversion/Utils/TVMFFIUtils.h"
#include "trident/core/Dialect/DLPack/IR/DLPackDialect.h"
#include "trident/core/Dialect/DLPack/IR/DLPackOps.h"
#include "trident/core/Dialect/DLPack/IR/DLPackTypes.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFIDialect.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFITypes.h"
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIAttrs.h"
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIDialect.h" // NOLINT(misc-include-cleaner)
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIInterfaces.h"
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFITypes.h"
#include "trident/core/Dialect/TVMFFI/Monad/IR/TVMFFIDialect.h"
#include "trident/core/Dialect/TVMFFI/Monad/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/Support/TVMFFITypes.h"
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlow.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlowOps.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/LLVMIR/LLVMTypes.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinDialect.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypeInterfaces.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>
#include <mlir/Transforms/DialectConversion.h>
#include <type_traits>
#include <utility>

namespace trident::tvm_ffi::api {

#define GEN_PASS_DEF_LOWERTVMFFIAPIKERNELLAUNCH
#include "trident/core/Dialect/TVMFFI/API/Transforms/Passes.h.inc"

// DLTensor::data already includes the view offset for kernel arguments.
static mlir::Value getTensorData(mlir::OpBuilder &builder, mlir::Location loc,
                                 mlir::Value input, mlir::Type resultType) {
  auto objectType = abi::ObjectType::get(builder.getContext());
  mlir::Value object =
      mlir::isa<abi::TensorType>(input.getType())
          ? abi::GetOp::create(builder, loc, objectType, input).getResult()
          : GetOp::create(builder, loc, objectType, input).getResult();
  mlir::Value tensor = abi::AsOp::create(
      builder, loc, dlpack::DLTensorType::get(builder.getContext()), object);
  return dlpack::TensorDataOp::create(builder, loc, resultType, tensor);
}

// Mix full words with FNV-1a using wrapping i64 arithmetic. The runtime
// compares all words for equality even when the hashes match.
static mlir::Value emitRouteHash(mlir::OpBuilder &builder, mlir::Location loc,
                                 mlir::ValueRange words) {
  uint64_t seed = 0xcbf29ce484222325ULL ^ words.size();
  mlir::Value hash = mlir::arith::ConstantIntOp::create(
      builder, loc, static_cast<int64_t>(seed), 64);
  auto prime =
      mlir::arith::ConstantIntOp::create(builder, loc, 0x100000001b3LL, 64);
  for (auto word : words) {
    hash = mlir::arith::XOrIOp::create(builder, loc, hash, word);
    hash = mlir::arith::MulIOp::create(builder, loc, hash, prime);
  }
  auto shift = mlir::arith::ConstantIntOp::create(builder, loc, 32, 64);
  auto high = mlir::arith::ShRUIOp::create(builder, loc, hash, shift);
  return mlir::arith::XOrIOp::create(builder, loc, hash, high);
}

/// Classify before lookup. Only misses and out-of-domain inputs reach the
/// callback. A hit always returns its launch result after releasing the lease.
class LowerTVMFFIAPITritonDispatchOp final
    : public mlir::OpConversionPattern<TritonDispatchOp> {
public:
  LowerTVMFFIAPITritonDispatchOp(mlir::TypeConverter &converter,
                                 mlir::MLIRContext *context)
      : OpConversionPattern(converter, context, mlir::PatternBenefit(2)) {}

  mlir::LogicalResult
  matchAndRewrite(TritonDispatchOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Location loc = op.getLoc();
    auto route = op.getFunctionRouteAttr();
    auto module = op->getParentOfType<mlir::ModuleOp>();
    std::string siteName =
        trident::conversion::utils::sanitizeFunctionRouteSite(
            route.getSite().getValue());
    // All dispatch sites in this engine share one packed loader.
    constexpr llvm::StringLiteral loader("__trident_load_kernel");
    auto any = AnyType::get(getContext());
    auto integer = abi::IntType::get(getContext());
    auto type = rewriter.getFunctionType({any, any, integer, integer}, {any});
    if (auto existing = module.lookupSymbol(loader)) {
      auto function = mlir::dyn_cast<FuncOp>(existing);
      if (!function || function.getFunctionType() != type ||
          !function->hasAttr("trident.kernel_loader"))
        return op.emitOpError("kernel loader symbol collision");
    } else {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(module.getBody());
      auto function = FuncOp::create(rewriter, loc, loader, type);
      function->setAttr("trident.kernel_loader", rewriter.getUnitAttr());
      rewriter.setInsertionPointToStart(function.addEntryBlock(rewriter));
      auto args = function.getArguments();
      auto entry = LoadKernelEntryOp::create(
          rewriter, loc, rewriter.getI32Type(), any, args[0], args[1],
          abi::GetOp::create(rewriter, loc, args[2]),
          abi::GetOp::create(rewriter, loc, args[3]));
      auto zero = mlir::arith::ConstantIntOp::create(rewriter, loc, 0, 32);
      auto success = mlir::arith::CmpIOp::create(rewriter, loc,
                                                 mlir::arith::CmpIPredicate::eq,
                                                 entry.getStatus(), zero);
      auto yes = abi::ConstantBoolOp::create(rewriter, loc, true);
      auto no = abi::ConstantBoolOp::create(rewriter, loc, false);
      auto flag =
          mlir::arith::SelectOp::create(rewriter, loc, success, yes, no);
      ReturnOp::create(rewriter, loc, flag, entry.getEntry());
    }
    // These public packed entries stay with the Host module, so neither
    // installation nor clearing exposes the borrowed state pointer.
    for (bool install : {true, false}) {
      std::string name = (install ? "install_" : "clear_") + siteName;
      llvm::SmallVector<mlir::Type> inputs;
      if (install) {
        inputs.assign(route.getFields().size(),
                      abi::IntType::get(getContext()));
        inputs.push_back(AnyType::get(getContext()));
      }
      auto expectedType =
          rewriter.getFunctionType(inputs, {abi::NoneType::get(getContext())});
      if (auto existing = module.lookupSymbol(name)) {
        auto function = mlir::dyn_cast<FuncOp>(existing);
        if (!function || function.getFunctionType() != expectedType ||
            function->getAttrOfType<mlir::StringAttr>(
                "trident.function_route.site") != route.getSite())
          return op.emitOpError("function route cold entry symbol collision: ")
                 << name;
        continue;
      }
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(module.getBody());
      auto function = FuncOp::create(rewriter, loc, name, expectedType);
      function->setAttr("trident.function_route.site", route.getSite());
      rewriter.setInsertionPointToStart(function.addEntryBlock(rewriter));
      auto ref = abi::FunctionRouteGetOp::create(
          rewriter, loc, abi::RouteMapRefType::get(getContext()),
          route.getSite());
      mlir::Value status;
      if (install) {
        llvm::SmallVector<mlir::Value> words;
        for (auto arg : function.getArguments().drop_back())
          words.push_back(abi::GetOp::create(rewriter, loc, arg));
        auto hash = emitRouteHash(rewriter, loc, words);
        status = RouteInstallRecordOp::create(
            rewriter, loc, rewriter.getI32Type(), ref, hash,
            function.getArguments().back(), words);
      } else {
        status =
            RouteClearOp::create(rewriter, loc, rewriter.getI32Type(), ref);
      }
      auto zero = mlir::arith::ConstantIntOp::create(rewriter, loc, 0, 32);
      auto success = mlir::arith::CmpIOp::create(
          rewriter, loc, mlir::arith::CmpIPredicate::eq, status, zero);
      auto yes = abi::ConstantBoolOp::create(rewriter, loc, true);
      auto no = abi::ConstantBoolOp::create(rewriter, loc, false);
      auto flag =
          mlir::arith::SelectOp::create(rewriter, loc, success, yes, no);
      auto none = abi::ConstantNoneOp::create(rewriter, loc);
      auto payload =
          UpcastOp::create(rewriter, loc, AnyType::get(getContext()), none);
      ReturnOp::create(rewriter, loc, flag, payload);
    }
    auto i64 = rewriter.getI64Type();
    // Preserve the result ownership boundary until API-to-ABI inserts
    // retain/release operations. Inlining this CFG early turns its yields
    // into bare branches and releases exception payloads before their use.
    auto execute = mlir::scf::ExecuteRegionOp::create(
        rewriter, loc, op->getResultTypes(), rewriter.getUnitAttr());
    auto *entry = rewriter.createBlock(&execute.getRegion());
    auto *lookup = rewriter.createBlock(&execute.getRegion());
    auto *classify = rewriter.createBlock(&execute.getRegion());
    auto *hit = rewriter.createBlock(&execute.getRegion());
    auto *error = rewriter.createBlock(&execute.getRegion());
    auto fallbackTypes = op.getFallbackRegion().getArgumentTypes();
    auto *fallback = rewriter.createBlock(
        &execute.getRegion(), {}, fallbackTypes,
        llvm::SmallVector<mlir::Location>(fallbackTypes.size(), loc));
    rewriter.setInsertionPointToStart(entry);
    auto constant = [&](int64_t value) -> mlir::Value {
      return mlir::arith::ConstantIntOp::create(rewriter, loc, value, 64);
    };
    auto fields = route.getFields().getAsRange<ClassificationAttrInterface>();
    llvm::SmallVector<mlir::Value> sources;
    mlir::Value encodable;
    for (auto field : fields) {
      auto operand = op.getDispatchOperands()[field.getOperandIndex()];
      auto source = field.prepareOperand(rewriter, loc, operand);
      sources.push_back(source);
      if (auto check = field.buildCheck(rewriter, loc, source))
        encodable = encodable ? mlir::arith::AndIOp::create(rewriter, loc,
                                                            encodable, check)
                                    .getResult()
                              : check;
    }
    if (encodable) {
      auto noLearn = mlir::arith::ConstantIntOp::create(rewriter, loc, 0, 1);
      llvm::SmallVector<mlir::Value> invalidArgs{noLearn};
      invalidArgs.append(sources.size(), constant(0));
      mlir::cf::CondBranchOp::create(rewriter, loc, encodable, lookup,
                                     mlir::ValueRange{}, fallback, invalidArgs);
    } else {
      mlir::cf::BranchOp::create(rewriter, loc, lookup);
    }
    rewriter.setInsertionPointToStart(lookup);
    llvm::SmallVector<mlir::Value> words;
    for (auto [field, source] : llvm::zip_equal(fields, sources))
      words.push_back(field.buildClassification(rewriter, loc, source));
    auto hash = emitRouteHash(rewriter, loc, words);
    auto ref = abi::FunctionRouteGetOp::create(
        rewriter, loc, abi::RouteMapRefType::get(getContext()),
        route.getSite());
    auto ptr = mlir::LLVM::LLVMPointerType::get(getContext());
    llvm::SmallVector<mlir::Type> types{rewriter.getI32Type(), ptr, ptr};
    types.append(11, i64);
    auto record =
        abi::RouteLookupOp::create(rewriter, loc, types, ref, hash, words);
    auto status = record.getStatus();
    auto missStatus = mlir::arith::ConstantIntOp::create(rewriter, loc, 1, 32);
    auto miss = mlir::arith::CmpIOp::create(
        rewriter, loc, mlir::arith::CmpIPredicate::eq, status, missStatus);
    auto learn = mlir::arith::ConstantIntOp::create(rewriter, loc, 1, 1);
    llvm::SmallVector<mlir::Value> missArgs{learn};
    llvm::append_range(missArgs, words);
    mlir::cf::CondBranchOp::create(rewriter, loc, miss, fallback, missArgs,
                                   classify, mlir::ValueRange{});
    rewriter.setInsertionPointToStart(classify);
    auto hitStatus = mlir::arith::ConstantIntOp::create(rewriter, loc, 0, 32);
    auto success = mlir::arith::CmpIOp::create(
        rewriter, loc, mlir::arith::CmpIPredicate::eq, status, hitStatus);
    mlir::cf::CondBranchOp::create(rewriter, loc, success, hit, error);
    rewriter.setInsertionPointToStart(hit);
    {
      auto &body = op.getHitRegion().front();
      auto yield = mlir::cast<DispatchYieldOp>(body.getTerminator());
      auto result = yield.getValue();
      rewriter.eraseOp(yield);
      // Lookup returns the lease first after status; the hit region
      // borrows it just before the device for indexed launches.
      llvm::SmallVector<mlir::Value> args(
          record->getResults().drop_front(2).drop_back());
      args.push_back(record.getLease());
      args.push_back(record.getDevice());
      rewriter.inlineBlockBefore(&body, hit, hit->end(), args);
      // The region computes a Result, so Pure and Fail both flow through
      // this cleanup before transferring ownership of the result.
      abi::RouteReleaseOp::create(rewriter, loc, record.getLease());
      mlir::scf::YieldOp::create(rewriter, loc, result);
      rewriter.setInsertionPointToStart(error);
      auto tlsMarker = abi::ConstantBoolOp::create(rewriter, loc, true);
      auto boxed = UpcastOp::create(rewriter, loc, AnyType::get(getContext()),
                                    tlsMarker);
      auto fail = tvm_ffi::monad::FailOp::create(
          rewriter, loc, op->getResultTypes(), boxed.getResult());
      mlir::scf::YieldOp::create(rewriter, loc, fail.getResults());
    }
    rewriter.setInsertionPointToStart(fallback);
    auto &body = op.getFallbackRegion();
    auto yield = mlir::cast<DispatchYieldOp>(body.front().getTerminator());
    auto result = yield.getValue();
    rewriter.eraseOp(yield);
    rewriter.inlineBlockBefore(&body.front(), fallback, fallback->end(),
                               fallback->getArguments());
    mlir::scf::YieldOp::create(rewriter, loc, result);
    rewriter.replaceOp(op, execute.getResults());
    return mlir::success();
  }
};

/// Expand specialization contracts into checks and explicit Monad Results.
template <typename LaunchOp>
class LowerTVMFFIAPIKernelLaunchOp final
    : public mlir::OpConversionPattern<LaunchOp> {
public:
  using Base = mlir::OpConversionPattern<LaunchOp>;
  using Base::Base;

  mlir::LogicalResult
  matchAndRewrite(LaunchOp op, typename Base::OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    // The dispatch must move this launch into its selected branch first.
    if (op->template getParentOfType<TritonDispatchOp>())
      return rewriter.notifyMatchFailure(op,
                                         "enclosing dispatch must lower first");
    mlir::Location const loc = op.getLoc();
    mlir::ArrayAttr const specializations = op.getSpecializationsAttr();
    auto materializeOperand =
        [&](tvm_ffi::api::SpecializationAttrInterface specialization,
            mlir::Value source) -> mlir::Value {
      mlir::Type const kind = specialization.getTargetType();
      return source.getType() == kind
                 ? source
                 : this->getTypeConverter()->materializeTargetConversion(
                       rewriter, loc, kind, source);
    };
    mlir::Value allChecks;
    if constexpr (std::is_same_v<LaunchOp, KernelLaunchOp>)
      allChecks = mlir::arith::ConstantIntOp::create(rewriter, loc, 1, 1);
    for (auto [specialization, source] :
         llvm::zip(specializations
                       .getAsRange<tvm_ffi::api::SpecializationAttrInterface>(),
                   op.getKernelOperands())) {
      mlir::Value check;
      if constexpr (std::is_same_v<LaunchOp, KernelLaunchOp>) {
        check = specialization.buildCheck(rewriter, loc, source);
      } else if constexpr (std::is_same_v<LaunchOp,
                                          DynamicIndexedKernelLaunchOp>) {
        // Route classification and installation validate the selected slots.
        // Unselected candidates can have incompatible ranges.
        continue;
      } else if (auto param =
                     mlir::dyn_cast<VariableSpecializationAttr>(specialization);
                 !param || !param.isPhysicalOnly()) {
        check = specialization.buildCheck(rewriter, loc, source);
      } else {
        // A route hit selects the specialization. Check only the physical
        // range of the chosen launch parameter before narrowing.
        auto kind = mlir::dyn_cast<mlir::IntegerType>(param.getTargetType());
        if (!kind)
          continue;
        mlir::Value input = source;
        bool const runtimeInt = mlir::isa<abi::IntType>(input.getType());
        if (runtimeInt && kind.getWidth() == 64 && !param.getIsUnsigned())
          continue;
        if (runtimeInt)
          input = abi::GetOp::create(rewriter, loc, input);
        auto integer = mlir::dyn_cast<mlir::IntegerType>(input.getType());
        if (!integer || integer.getWidth() == 1)
          continue;
        auto sourceWidth = integer.getWidth();
        auto width = kind.getWidth();
        if (sourceWidth > 64 || width > 64)
          return op.emitOpError(
              "dynamic integer parameters must fit in 64 bits");
        // Native values already packed to the slot width retain their bits.
        if (!runtimeInt && sourceWidth <= width)
          continue;
        if (sourceWidth < 64)
          input = mlir::arith::ExtSIOp::create(rewriter, loc,
                                               rewriter.getI64Type(), input);
        auto fits = [&](mlir::arith::CmpIPredicate pred, int64_t bound) {
          auto value =
              mlir::arith::ConstantIntOp::create(rewriter, loc, bound, 64);
          return mlir::arith::CmpIOp::create(rewriter, loc, pred, input, value);
        };
        if (param.getIsUnsigned()) {
          check = fits(mlir::arith::CmpIPredicate::sge, 0);
          if (width < sourceWidth)
            check = mlir::arith::AndIOp::create(
                rewriter, loc, check,
                fits(mlir::arith::CmpIPredicate::sle,
                     (uint64_t(1) << width) - 1));
        } else {
          int64_t limit = int64_t(1) << (width - 1);
          check = mlir::arith::AndIOp::create(
              rewriter, loc, fits(mlir::arith::CmpIPredicate::sge, -limit),
              fits(mlir::arith::CmpIPredicate::sle, limit - 1));
        }
      }
      if (check) {
        allChecks = allChecks ? mlir::arith::AndIOp::create(rewriter, loc,
                                                            allChecks, check)
                                    .getResult()
                              : check;
      }
    }
    mlir::scf::IfOp branch;
    if (allChecks) {
      branch = mlir::scf::IfOp::create(rewriter, loc, op->getResultTypes(),
                                       allChecks, true);
      rewriter.setInsertionPointToStart(branch.elseBlock());
      tvm_ffi::monad::FailOp rejected =
          tvm_ffi::monad::FailOp::create(rewriter, loc, op->getResultTypes());
      mlir::scf::YieldOp::create(rewriter, loc, rejected.getResults());
      rewriter.setInsertionPointToStart(branch.thenBlock());
    }
    // TODO: Materialized native values can borrow storage from their source
    // objects and must not outlive or cross blocks independently of them.
    // Add a block-transfer check for borrowed values so future conversions
    // cannot accidentally reuse the guard materialization in this block.
    llvm::SmallVector<mlir::Value> operands;
    for (auto [specialization, source] : llvm::make_filter_range(
             llvm::zip(
                 specializations
                     .getAsRange<tvm_ffi::api::SpecializationAttrInterface>(),
                 op.getKernelOperands()),
             [](auto it) -> bool {
               auto [specialization, source] = it;
               return !mlir::isa<tvm_ffi::api::ConstantSpecializationAttr>(
                   specialization);
             })) {
      mlir::Value const operand = materializeOperand(specialization, source);
      if (!operand) {
        return op.emitOpError("failed to materialize a native kernel operand");
      }
      operands.push_back(operand);
    }
    if constexpr (std::is_same_v<LaunchOp, KernelLaunchOp>) {
      tvm_ffi::abi::NativeKernelLaunchOp::create(
          rewriter, loc, op.getKernelAttr(), adaptor.getGridSizeX(),
          adaptor.getGridSizeY(), adaptor.getGridSizeZ(),
          adaptor.getBlockSizeX(), adaptor.getBlockSizeY(),
          adaptor.getBlockSizeZ(), adaptor.getClusterSizeX(),
          adaptor.getClusterSizeY(), adaptor.getClusterSizeZ(),
          adaptor.getDynamicSharedMemorySize(), operands);
    } else {
      auto shared =
          mlir::arith::TruncIOp::create(rewriter, loc, rewriter.getI32Type(),
                                        adaptor.getDynamicSharedMemorySize());
      mlir::Value status;
      if constexpr (std::is_same_v<LaunchOp, DynamicIndexedKernelLaunchOp>) {
        status =
            abi::DynamicIndexedNativeKernelLaunchOp::create(
                rewriter, loc, rewriter.getI32Type(), adaptor.getLease(),
                adaptor.getFunction(), adaptor.getGridSizeX(),
                adaptor.getGridSizeY(), adaptor.getGridSizeZ(),
                adaptor.getBlockSizeX(), adaptor.getBlockSizeY(),
                adaptor.getBlockSizeZ(), adaptor.getClusterSizeX(),
                adaptor.getClusterSizeY(), adaptor.getClusterSizeZ(), shared,
                adaptor.getLaunchKind(), adaptor.getExpectedDevice(), operands)
                .getStatus();
      } else {
        status =
            abi::DynamicNativeKernelLaunchOp::create(
                rewriter, loc, rewriter.getI32Type(), adaptor.getFunction(),
                adaptor.getGridSizeX(), adaptor.getGridSizeY(),
                adaptor.getGridSizeZ(), adaptor.getBlockSizeX(),
                adaptor.getBlockSizeY(), adaptor.getBlockSizeZ(),
                adaptor.getClusterSizeX(), adaptor.getClusterSizeY(),
                adaptor.getClusterSizeZ(), shared, adaptor.getLaunchKind(),
                adaptor.getExpectedDevice(), operands)
                .getStatus();
      }
      for (auto name :
           {"trident.supports_cluster", "trident.supports_set_default_device"})
        if (auto attr = op->getAttr(name))
          status.getDefiningOp()->setAttr(name, attr);
      auto zero = mlir::arith::ConstantIntOp::create(rewriter, loc, 0, 32);
      auto ok = mlir::arith::CmpIOp::create(
          rewriter, loc, mlir::arith::CmpIPredicate::eq, status, zero);
      auto checked = mlir::scf::IfOp::create(rewriter, loc,
                                             op->getResultTypes(), ok, true);
      if (branch)
        mlir::scf::YieldOp::create(rewriter, loc, checked.getResults());
      else
        branch = checked;
      rewriter.setInsertionPointToStart(checked.elseBlock());
      auto fail = monad::FailOp::create(rewriter, loc, op->getResultTypes());
      mlir::scf::YieldOp::create(rewriter, loc, fail.getResults());
      rewriter.setInsertionPointToStart(checked.thenBlock());
    }
    mlir::Value const none =
        tvm_ffi::abi::ConstantNoneOp::create(rewriter, loc);
    tvm_ffi::monad::PureOp result = tvm_ffi::monad::PureOp::create(
        rewriter, loc, op.getResult().getType(), none);
    mlir::scf::YieldOp::create(rewriter, loc,
                               mlir::ValueRange{result.getOutput()});
    rewriter.replaceOp(op, branch.getResults());
    return mlir::success();
  }
};

class LowerTVMFFIAPIKernelLaunchPass final
    : public impl::LowerTVMFFIAPIKernelLaunchBase<
          LowerTVMFFIAPIKernelLaunchPass> {
public:
  void runOnOperation() final {
    mlir::ConversionTarget target(getContext());
    mlir::TypeConverter typeConverter;
    typeConverter.addConversion(
        [](mlir::Type type) -> mlir::Type { return type; });
    typeConverter.addTargetMaterialization([](mlir::OpBuilder &builder,
                                              mlir::Type resultType,
                                              mlir::ValueRange inputs,
                                              mlir::Location loc)
                                               -> mlir::Value {
      if (inputs.size() != 1) {
        return {};
      }
      mlir::Value input = inputs.front();
      if (mlir::isa<tvm_ffi::api::TensorType, tvm_ffi::abi::TensorType>(
              input.getType())) {
        if (!mlir::isa<mlir::LLVM::LLVMPointerType>(resultType)) {
          return {};
        }
        return getTensorData(builder, loc, input, resultType);
      }
      if (mlir::isa<tvm_ffi::TVMFFINumericType>(input.getType())) {
        input = tvm_ffi::abi::GetOp::create(builder, loc, input);
      }
      mlir::Type const inputType = input.getType();
      if (inputType == resultType) {
        return input;
      }
      if (auto integer = mlir::dyn_cast<mlir::IntegerType>(inputType)) {
        auto targetInteger = mlir::dyn_cast<mlir::IntegerType>(resultType);
        if (!targetInteger) {
          return {};
        }
        if (integer.getWidth() > targetInteger.getWidth()) {
          return mlir::arith::TruncIOp::create(builder, loc, resultType, input);
        }
        if (integer.isInteger(1)) {
          return mlir::arith::ExtUIOp::create(builder, loc, resultType, input);
        }
        return mlir::arith::ExtSIOp::create(builder, loc, resultType, input);
      }
      if (mlir::isa<mlir::FloatType>(inputType) &&
          mlir::isa<mlir::FloatType>(resultType)) {
        return mlir::arith::TruncFOp::create(builder, loc, resultType, input);
      }
      return {};
    });

    target.addIllegalOp<KernelLaunchOp, DynamicKernelLaunchOp,
                        DynamicIndexedKernelLaunchOp, TritonDispatchOp,
                        DispatchYieldOp>();
    target.addLegalDialect<
        dlpack::DLPackDialect, mlir::BuiltinDialect, mlir::LLVM::LLVMDialect,
        mlir::arith::ArithDialect, mlir::cf::ControlFlowDialect,
        mlir::func::FuncDialect, mlir::scf::SCFDialect,
        tvm_ffi::abi::TVMFFIABIDialect, tvm_ffi::api::TVMFFIAPIDialect,
        tvm_ffi::monad::TVMFFIMonadDialect>();

    mlir::RewritePatternSet patterns(&getContext());
    populateLowerTVMFFIAPIKernelLaunchConversionPatterns(patterns,
                                                         typeConverter);

    if (mlir::failed(mlir::applyPartialConversion(getOperation(), target,
                                                  std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

void populateLowerTVMFFIAPIKernelLaunchConversionPatterns(
    mlir::RewritePatternSet &patterns, mlir::TypeConverter &typeConverter) {
  patterns.add<LowerTVMFFIAPITritonDispatchOp,
               LowerTVMFFIAPIKernelLaunchOp<KernelLaunchOp>,
               LowerTVMFFIAPIKernelLaunchOp<DynamicKernelLaunchOp>,
               LowerTVMFFIAPIKernelLaunchOp<DynamicIndexedKernelLaunchOp>>(
      typeConverter, patterns.getContext());
}

} // namespace trident::tvm_ffi::api
