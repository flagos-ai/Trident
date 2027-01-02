// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

#include "trident/core/Dialect/TVMFFI/Monad/Transforms/LowerTVMFFIMonad.h" // NOLINT(misc-include-cleaner)
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFIDialect.h" // NOLINT(misc-include-cleaner)
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFITypes.h"
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIDialect.h" // NOLINT(misc-include-cleaner)
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/API/IR/TVMFFITypes.h"
#include "trident/core/Dialect/TVMFFI/Monad/IR/TVMFFIDialect.h" // NOLINT(misc-include-cleaner)
#include "trident/core/Dialect/TVMFFI/Monad/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/Monad/IR/TVMFFITypes.h"
#include "trident/core/Utils/BranchConversion.h"
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlow.h> // NOLINT(misc-include-cleaner)
#include <mlir/Dialect/ControlFlow/IR/ControlFlowOps.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Func/Transforms/FuncConversions.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SCF/Transforms/Patterns.h>
#include <mlir/IR/AttrTypeSubElements.h>
#include <mlir/IR/Block.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h> // NOLINT(misc-include-cleaner)
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Operation.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Region.h>
#include <mlir/IR/Value.h>
#include <mlir/IR/ValueRange.h>
#include <mlir/Interfaces/FunctionInterfaces.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>
#include <mlir/Transforms/DialectConversion.h>
#include <utility>

namespace trident::tvm_ffi::monad {
#define GEN_PASS_DEF_LOWERTVMFFIMONAD
#include "trident/core/Dialect/TVMFFI/Monad/Transforms/Passes.h.inc"

namespace {

api::TupleType resultTupleType(mlir::MLIRContext *context) {
  return api::TupleType::get(
      context, {abi::BoolType::get(context), api::AnyType::get(context)});
}

// Result construction borrows its payload; the runtime tuple retains it.
mlir::Value makeTuple(mlir::OpBuilder &builder, mlir::Location loc,
                      bool success, mlir::Value payload) {
  mlir::Value const flag = abi::ConstantBoolOp::create(builder, loc, success);
  payload = builder.createOrFold<api::UpcastOp>(
      loc, api::AnyType::get(builder.getContext()), payload);
  api::TupleConstructOp tuple = api::TupleConstructOp::create(
      builder, loc, resultTupleType(builder.getContext()),
      mlir::ValueRange{flag, payload});
  return tuple;
}

class LowerPureOp final : public mlir::OpConversionPattern<PureOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(PureOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(
        op, makeTuple(rewriter, op.getLoc(), true, adaptor.getValue()));
    return mlir::success();
  }
};

class LowerFailOp final : public mlir::OpConversionPattern<FailOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(FailOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Value const none =
        op.getError()
            ? adaptor.getError()
            : abi::ConstantNoneOp::create(rewriter, op.getLoc()).getResult();
    llvm::SmallVector<mlir::Value> const results = llvm::map_to_vector(
        op.getOutputs(), [&rewriter, &op, &none](mlir::Value) -> mlir::Value {
          return makeTuple(rewriter, op.getLoc(), false, none);
        });
    rewriter.replaceOp(op, results);
    return mlir::success();
  }
};

class LowerUnpackOp final : public mlir::OpConversionPattern<UnpackOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(UnpackOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    api::TupleUnconstructOp tuple = api::TupleUnconstructOp::create(
        rewriter, op.getLoc(),
        mlir::TypeRange{abi::BoolType::get(rewriter.getContext()),
                        api::AnyType::get(rewriter.getContext())},
        adaptor.getInput());
    mlir::Value const success = abi::GetOp::create(
        rewriter, op.getLoc(), rewriter.getI1Type(), tuple.getElements()[0]);
    rewriter.replaceOp(op, {success, tuple.getElements()[1]});
    return mlir::success();
  }
};

class LowerCallOp final : public mlir::OpConversionPattern<CallOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(CallOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Location const loc = op.getLoc();
    api::CallOp call = api::CallOp::create(
        rewriter, loc, abi::BoolType::get(rewriter.getContext()),
        api::AnyType::get(rewriter.getContext()), op.getCalleeAttr(),
        adaptor.getOperands(), op.getArgAttrsAttr(), nullptr);
    call->setAttrs(op->getAttrs());
    if (mlir::ArrayAttr const attributes = op.getResAttrsAttr();
        attributes && !attributes.empty()) {
      call.setResAttrsAttr(rewriter.getArrayAttr(
          {rewriter.getDictionaryAttr({}), attributes[0]}));
    }
    rewriter.replaceOpWithNewOp<api::TupleConstructOp>(
        op, resultTupleType(rewriter.getContext()), call.getResults());
    return mlir::success();
  }
};

class LowerBindOp final : public mlir::OpConversionPattern<BindOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(BindOp bind, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::TypeConverter const &converter = *getTypeConverter();
    llvm::SmallVector<mlir::Type> resultTypes;
    if (mlir::failed(
            converter.convertTypes(bind.getResultTypes(), resultTypes)) ||
        mlir::failed(rewriter.convertRegionTypes(&bind.getBody(), converter))) {
      return mlir::failure();
    }
    mlir::Location const loc = bind.getLoc();
    mlir::Value ready = mlir::arith::ConstantIntOp::create(rewriter, loc, 1, 1);
    llvm::SmallVector<mlir::Value> successes;
    llvm::SmallVector<mlir::Value> const unpacked = llvm::map_to_vector(
        adaptor.getInputs(), [&](mlir::Value input) -> mlir::Value {
          api::TupleUnconstructOp unpack = api::TupleUnconstructOp::create(
              rewriter, loc,
              mlir::TypeRange{abi::BoolType::get(rewriter.getContext()),
                              api::AnyType::get(rewriter.getContext())},
              input);
          mlir::Value const success = abi::GetOp::create(
              rewriter, loc, rewriter.getI1Type(), unpack.getElements()[0]);
          successes.push_back(success);
          ready =
              rewriter.createOrFold<mlir::arith::AndIOp>(loc, ready, success);
          return unpack.getElements()[1];
        });
    mlir::scf::IfOp branch = mlir::scf::IfOp::create(
        rewriter, loc, resultTypes, ready, !resultTypes.empty());
    if (resultTypes.empty()) {
      rewriter.eraseOp(branch.thenBlock()->getTerminator());
    }
    rewriter.setInsertionPointToStart(branch.thenBlock());
    mlir::Block &body = *bind.getEntryBlock();
    llvm::SmallVector<mlir::Value> const payloads =
        llvm::map_to_vector(llvm::zip_equal(unpacked, body.getArguments()),
                            [&](const auto &entry) -> mlir::Value {
                              auto [value, argument] = entry;
                              return rewriter.createOrFold<api::DowncastOp>(
                                  loc, argument.getType(), value);
                            });
    // Move rather than clone the continuation, as in SCF structural conversion.
    // Its yield is converted separately using the remapped operands.
    rewriter.mergeBlocks(&body, branch.thenBlock(), payloads);
    if (!resultTypes.empty()) {
      rewriter.setInsertionPointToStart(branch.elseBlock());
      if (unpacked.empty()) {
        FailOp failed =
            FailOp::create(rewriter, loc, bind.getResultTypes(), mlir::Value{});
        mlir::scf::YieldOp::create(rewriter, loc, failed.getResults());
        rewriter.replaceOp(bind, branch.getResults());
        return mlir::success();
      }
      // This block executes only on failure, so at least one input failed.
      mlir::Value payload = unpacked.back();
      for (size_t i = unpacked.size() - 1; i > 0; --i)
        payload = mlir::arith::SelectOp::create(rewriter, loc, successes[i - 1],
                                                payload, unpacked[i - 1]);
      if (resultTypes.size() > 1) {
        // A shared payload already handles None; avoid duplicating multiple
        // result constructions in an additional branch.
        llvm::SmallVector<mlir::Value> failed;
        for (mlir::Type type : resultTypes) {
          (void)type;
          failed.push_back(makeTuple(rewriter, loc, false, payload));
        }
        mlir::scf::YieldOp::create(rewriter, loc, failed);
        rewriter.replaceOp(bind, branch.getResults());
        return mlir::success();
      }
      // Keep the established None failure construction for TLS-only errors.
      mlir::Value isNone = api::IsaOp::create(
          rewriter, loc, payload, abi::NoneType::get(rewriter.getContext()));
      mlir::scf::IfOp failure =
          mlir::scf::IfOp::create(rewriter, loc, resultTypes, isNone, true);
      rewriter.setInsertionPointToStart(failure.thenBlock());
      FailOp noneFailure = FailOp::create(rewriter, loc, bind.getResultTypes());
      mlir::scf::YieldOp::create(rewriter, loc, noneFailure.getResults());
      rewriter.setInsertionPointToStart(failure.elseBlock());
      llvm::SmallVector<mlir::Value> failed;
      for (mlir::Type type : resultTypes) {
        (void)type;
        failed.push_back(makeTuple(rewriter, loc, false, payload));
      }
      mlir::scf::YieldOp::create(rewriter, loc, failed);
      rewriter.setInsertionPointAfter(failure);
      mlir::scf::YieldOp::create(rewriter, loc, failure.getResults());
    }
    rewriter.replaceOp(bind, branch.getResults());
    return mlir::success();
  }
};

class LowerYieldOp final : public mlir::OpConversionPattern<YieldOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(YieldOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::DictionaryAttr const attributes = op->getAttrDictionary();
    mlir::scf::YieldOp const replacement =
        rewriter.replaceOpWithNewOp<mlir::scf::YieldOp>(op,
                                                        adaptor.getValues());
    replacement->setAttrs(attributes);
    return mlir::success();
  }
};

class LowerExecuteRegionOp final
    : public mlir::OpConversionPattern<mlir::scf::ExecuteRegionOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(mlir::scf::ExecuteRegionOp op, OpAdaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    llvm::SmallVector<mlir::Type> types;
    if (mlir::failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), types)) ||
        mlir::failed(rewriter.convertRegionTypes(&op.getRegion(),
                                                 *getTypeConverter()))) {
      return mlir::failure();
    }
    mlir::scf::ExecuteRegionOp replacement = mlir::scf::ExecuteRegionOp::create(
        rewriter, op.getLoc(), types, op.getNoInlineAttr());
    replacement->setAttrs(op->getAttrs());
    rewriter.inlineRegionBefore(op.getRegion(), replacement.getRegion(),
                                replacement.getRegion().end());
    rewriter.replaceOp(op, replacement.getResults());
    return mlir::success();
  }
};

// These regionless operations keep their semantics; only operands and results
// change. Region-bearing operations use their own structural conversions below.
template <typename OpTy>
class GenericOpPattern final : public mlir::OpConversionPattern<OpTy> {
public:
  using mlir::OpConversionPattern<OpTy>::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::FailureOr<mlir::Operation *> replacement = mlir::convertOpResultTypes(
        op, adaptor.getOperands(), *this->getTypeConverter(), rewriter);
    if (mlir::failed(replacement)) {
      return mlir::failure();
    }
    rewriter.replaceOp(op, (*replacement)->getResults());
    return mlir::success();
  }
};

class LowerTVMFFIMonadPass final
    : public impl::LowerTVMFFIMonadBase<LowerTVMFFIMonadPass> {
  void runOnOperation() final {
    mlir::Operation *op = getOperation();
    mlir::TypeConverter converter;
    mlir::ConversionTarget target(getContext());
    mlir::RewritePatternSet patterns(&getContext());
    populateLowerTVMFFIMonadConversionPatterns(target, converter, patterns);
    if (mlir::failed(
            mlir::applyPartialConversion(op, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    mlir::AttrTypeReplacer replacer;
    replacer.addReplacement([&](mlir::Type type) -> mlir::Type {
      return converter.convertType(type);
    });
    replacer.recursivelyReplaceElementsIn(op);
  }
};

} // namespace

void populateLowerTVMFFIMonadConversionPatterns(
    mlir::ConversionTarget &target, mlir::TypeConverter &converter,
    mlir::RewritePatternSet &patterns) {
  mlir::MLIRContext *context = patterns.getContext();
  converter.addConversion([](mlir::Type type) -> mlir::Type { return type; });
  converter.addConversion(
      [context](ResultType) -> mlir::Type { return resultTupleType(context); });
  converter.addConversion(
      [&converter, context](mlir::FunctionType type) -> mlir::Type {
        llvm::SmallVector<mlir::Type> inputs, outputs;
        if (mlir::failed(converter.convertTypes(type.getInputs(), inputs)) ||
            mlir::failed(converter.convertTypes(type.getResults(), outputs))) {
          return {};
        }
        return mlir::FunctionType::get(context, inputs, outputs);
      });

  target.addIllegalOp<CallOp, BindOp, FailOp, PureOp, UnpackOp, YieldOp>();
  target.markUnknownOpDynamicallyLegal([&](mlir::Operation *operation) -> bool {
    return converter.isLegal(operation) &&
           llvm::all_of(operation->getRegions(),
                        [&](mlir::Region &region) -> bool {
                          return converter.isLegal(&region);
                        });
  });
  target.addDynamicallyLegalOp<api::FuncOp, mlir::func::FuncOp>(
      [&](mlir::Operation *operation) -> bool {
        mlir::FunctionOpInterface function =
            mlir::cast<mlir::FunctionOpInterface>(operation);
        mlir::Region &body = function.getFunctionBody();
        return converter.isLegal(function.getFunctionType()) &&
               (body.empty() ||
                converter.isLegal(body.front().getArgumentTypes()));
      });
  patterns.add<LowerBindOp, LowerCallOp, LowerExecuteRegionOp, LowerFailOp,
               LowerPureOp, LowerUnpackOp, LowerYieldOp,
               GenericOpPattern<mlir::func::CallOp>,
               GenericOpPattern<mlir::func::ReturnOp>>(converter, context);
  // Preserve yield attributes instead of using the upstream structural rewrite.
  patterns.add<GenericOpPattern<mlir::scf::YieldOp>>(converter, context,
                                                     mlir::PatternBenefit(2));
  mlir::populateFunctionOpInterfaceTypeConversionPattern<api::FuncOp>(
      patterns, converter);
  mlir::populateFunctionOpInterfaceTypeConversionPattern<mlir::func::FuncOp>(
      patterns, converter);
  mlir::scf::populateSCFStructuralTypeConversionsAndLegality(converter,
                                                             patterns, target);
  target.addDynamicallyLegalOp<mlir::scf::YieldOp>(
      [&](mlir::scf::YieldOp op) -> bool { return converter.isLegal(op); });
  trident::populateCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                          target);
}

} // namespace trident::tvm_ffi::monad
