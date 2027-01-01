//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident/core/Conversion/TVMFFIABIToLLVM/TVMFFIABIToLLVM.h"
#include "trident/core/Conversion/Utils/AOTICAPIDescriptors.h"
#include "trident/core/Conversion/Utils/Check.h"
#include "trident/core/Conversion/Utils/TVMFFICAPIDescriptors.h"
#include "trident/core/Conversion/Utils/TVMFFIUtils.h"
#include "trident/core/Dialect/DLPack/IR/DLPackTypes.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFIDialect.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFIOps.h"
#include "trident/core/Dialect/TVMFFI/ABI/IR/TVMFFITypes.h"
#include "trident/core/Dialect/TVMFFI/Support/TVMFFIInterfaces.h"
#include "trident/core/Dialect/TVMFFI/Support/TVMFFITypes.h"
#include "trident/core/Utils/BranchConversion.h"
#include <c10/core/Device.h>
#include <dlpack/dlpack.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <llvm/ADT/TypeSwitch.h>
#include <mlir/Conversion/ArithToLLVM/ArithToLLVM.h>
#include <mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h>
#include <mlir/Conversion/LLVMCommon/TypeConverter.h>
#include <mlir/Conversion/UBToLLVM/UBToLLVM.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlow.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlowOps.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Func/Transforms/FuncConversions.h>
#include <mlir/Dialect/LLVMIR/LLVMAttrs.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/LLVMIR/LLVMTypes.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinDialect.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/DialectRegistry.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>
#include <mlir/Transforms/DialectConversion.h>
#include <torch/headeronly/macros/Export.h>
#include <tvm/ffi/c_api.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

namespace at {
TORCH_API DLDevice torchDeviceToDLDevice(c10::Device device);
} // namespace at

namespace trident::conversion {

#define GEN_PASS_DEF_CONVERTTVMFFIABITOLLVM
#include "TVMFFIABIToLLVMPDLLPatterns.h.inc"
#include "trident/core/Conversion/Passes.h.inc"

namespace {

mlir::Value createConstantABI(mlir::ConversionPatternRewriter &rewriter,
                              mlir::Location loc, int32_t typeIndex,
                              mlir::Value payload) {
  mlir::LLVM::LLVMStructType const anyTy =
      tvm_ffi::TVMFFICABIType::getLLVMType(rewriter.getContext());
  mlir::IntegerType const i32Ty = rewriter.getI32Type();
  mlir::Value result = mlir::LLVM::UndefOp::create(rewriter, loc, anyTy);
  result = mlir::LLVM::InsertValueOp::create(
      rewriter, loc, result,
      mlir::LLVM::ConstantOp::create(rewriter, loc, i32Ty, typeIndex),
      llvm::ArrayRef<int64_t>{0});
  result = mlir::LLVM::InsertValueOp::create(
      rewriter, loc, result,
      mlir::LLVM::ConstantOp::create(rewriter, loc, i32Ty, 0),
      llvm::ArrayRef<int64_t>{1});
  result = mlir::LLVM::InsertValueOp::create(rewriter, loc, result, payload,
                                             llvm::ArrayRef<int64_t>{2});
  return result;
}

class ConvertAsOp final : public mlir::OpConversionPattern<tvm_ffi::abi::AsOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::AsOp op, tvm_ffi::abi::AsOpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Location const loc = op.getLoc();
    mlir::MLIRContext *ctx = rewriter.getContext();
    mlir::LLVM::LLVMPointerType const ptrTy =
        mlir::LLVM::LLVMPointerType::get(ctx);
    mlir::IntegerType const i8Ty = rewriter.getI8Type();
    mlir::LLVM::LLVMStructType const tensorTy =
        dlpack::DLTensorType::getLLVMType(ctx);
    mlir::Value const tensorPtr = mlir::LLVM::GEPOp::create(
        rewriter, loc, ptrTy, i8Ty, adaptor.getObject(),
        llvm::ArrayRef<mlir::LLVM::GEPArg>{sizeof(TVMFFIObject)});
    rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(op, tensorTy, tensorPtr);
    return mlir::success();
  }
};

class ConvertFunctionRouteGetOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::FunctionRouteGetOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::FunctionRouteGetOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    auto state = utils::loadModuleFunctionRoute(
        rewriter, op.getLoc(), op->getParentOfType<mlir::ModuleOp>(),
        op.getSite());
    if (mlir::failed(state))
      return mlir::failure();
    rewriter.replaceOp(op, *state);
    return mlir::success();
  }
};

class ConvertRouteClearOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::RouteClearOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::RouteClearOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    auto callee = utils::getOrCreateCAPI<int32_t (*)(void *)>(
        op->getParentOfType<mlir::ModuleOp>(), "trident_route_clear");
    if (mlir::failed(callee))
      return mlir::failure();
    rewriter.replaceOpWithNewOp<mlir::LLVM::CallOp>(
        op, *callee, mlir::ValueRange{adaptor.getMap()});
    return mlir::success();
  }
};

static std::pair<mlir::Value, mlir::Value>
storeRouteWords(mlir::OpBuilder &builder, mlir::Location loc,
                mlir::ValueRange words) {
  auto ptrTy = mlir::LLVM::LLVMPointerType::get(builder.getContext());
  auto i64 = builder.getI64Type();
  auto count = mlir::LLVM::ConstantOp::create(
      builder, loc, builder.getI32Type(), words.size());
  auto data = mlir::LLVM::AllocaOp::create(builder, loc, ptrTy, i64, count);
  for (auto [index, word] : llvm::enumerate(words)) {
    auto slot = mlir::LLVM::GEPOp::create(
        builder, loc, ptrTy, i64, data,
        llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<int32_t>(index)});
    mlir::LLVM::StoreOp::create(builder, loc, word, slot);
  }
  return {data, count};
}

// Both v3 calls have a stack-only payload. The lookup returns scalars and
// a retained entry, never a pointer into the LaunchView itself.
template <typename Op>
class ConvertRecordRouteOp final : public mlir::OpConversionPattern<Op> {
public:
  using mlir::OpConversionPattern<Op>::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor a,
                  mlir::ConversionPatternRewriter &b) const override {
    using namespace mlir;
    constexpr bool lookup = std::is_same_v<Op, tvm_ffi::abi::RouteLookupOp>;
    auto callee = utils::getOrCreateCAPI<int32_t (*)(
        void *, int64_t, const int64_t *, int32_t, void *)>(
        op->template getParentOfType<ModuleOp>(),
        lookup ? "trident_route_lookup" : "trident_route_install");
    if (failed(callee))
      return failure();
    auto loc = op.getLoc();
    auto ptr = LLVM::LLVMPointerType::get(b.getContext());
    Value stack = LLVM::StackSaveOp::create(b, loc, ptr);
    auto [words, count] = storeRouteWords(b, loc, a.getWords());
    Value one = LLVM::ConstantOp::create(b, loc, b.getI64Type(), 1);
    SmallVector<Type> fields{ptr, ptr};
    fields.append(11, b.getI64Type());
    auto type = lookup
                    ? LLVM::LLVMStructType::getLiteral(b.getContext(), fields)
                    : tvm_ffi::TVMFFICABIType::getLLVMType(b.getContext());
    Value slot = LLVM::AllocaOp::create(b, loc, ptr, type, one);
    if constexpr (!lookup)
      LLVM::StoreOp::create(b, loc, a.getRecord(), slot);
    Value status = LLVM::CallOp::create(
                       b, loc, *callee,
                       ValueRange{a.getMap(), a.getHash(), words, count, slot})
                       .getResult();
    SmallVector<Value> results{status};
    if constexpr (lookup) {
      for (auto [index, field] : llvm::enumerate(fields)) {
        Value address = LLVM::GEPOp::create(
            b, loc, ptr, type, slot,
            ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(index)});
        results.push_back(LLVM::LoadOp::create(b, loc, field, address));
      }
    }
    LLVM::StackRestoreOp::create(b, loc, stack);
    b.replaceOp(op, results);
    return success();
  }
};

class ConvertRouteReleaseOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::RouteReleaseOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::RouteReleaseOp op, OpAdaptor a,
                  mlir::ConversionPatternRewriter &b) const override {
    auto callee = utils::getOrCreateCAPI<void (*)(void *)>(
        op->getParentOfType<mlir::ModuleOp>(), "trident_route_release");
    if (mlir::failed(callee))
      return mlir::failure();
    b.replaceOpWithNewOp<mlir::LLVM::CallOp>(op, *callee,
                                             mlir::ValueRange{a.getLease()});
    return mlir::success();
  }
};

static bool capability(mlir::Operation *op, llvm::StringRef name) {
  auto attr = op->getAttrOfType<mlir::BoolAttr>(name);
  if (!attr)
    attr = op->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>(
        name);
  return !attr || attr.getValue();
}

static mlir::LogicalResult
setDefaultDevice(mlir::Operation *op, mlir::OpBuilder &b, mlir::Value device) {
  if (!capability(op, "trident.supports_set_default_device"))
    return mlir::success();
  auto set = utils::getOrCreateCAPI<void (*)(int32_t)>(
      op->getParentOfType<mlir::ModuleOp>(), "mgpuSetDefaultDevice");
  if (failed(set))
    return mlir::failure();
  mlir::LLVM::CallOp::create(b, op->getLoc(), *set, mlir::ValueRange{device});
  return mlir::success();
}

class ConvertLoadKernelEntryOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::LoadKernelEntryOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::LoadKernelEntryOp op, OpAdaptor a,
                  mlir::ConversionPatternRewriter &b) const override {
    using namespace mlir;
    auto module = op->getParentOfType<ModuleOp>();
    auto extract = utils::getOrCreateCAPI<int32_t (*)(void *, void *, void **,
                                                      size_t *, const char **)>(
        module, "trident_kernel_args");
    auto load = utils::getOrCreateCAPI<void *(*)(void *, size_t)>(
        module, "mgpuModuleLoad");
    auto lookup = utils::getOrCreateCAPI<void *(*)(void *, const char *)>(
        module, "mgpuModuleGetFunction");
    auto unload =
        utils::getOrCreateCAPI<void (*)(void *)>(module, "mgpuModuleUnload");
    auto error = utils::getOrCreateCAPI<int32_t (*)(int32_t)>(
        module, "trident_kernel_error");
    auto create = utils::getOrCreateCAPI<int32_t (*)(
        void *, void *, int32_t, int32_t, int32_t, void (*)(void *), void *)>(
        module, "trident_kernel_entry_create");
    if (failed(extract) || failed(load) || failed(lookup) || failed(unload) ||
        failed(error) || failed(create))
      return failure();

    auto loc = op.getLoc();
    auto ptr = LLVM::LLVMPointerType::get(b.getContext());
    auto i32 = b.getI32Type(), i64 = b.getI64Type();
    auto any = tvm_ffi::TVMFFICABIType::getLLVMType(b.getContext());
    auto constant = [&](int n) -> Value {
      return LLVM::ConstantOp::create(b, loc, i32, n);
    };
    Value zero = constant(0), one = constant(1);
    auto slot = [&](Type type) -> Value {
      return LLVM::AllocaOp::create(b, loc, ptr, type, one);
    };
    // Keep both Any values addressable for inline byte/string storage.
    Value binary = slot(any), name = slot(any), out = slot(any);
    Value data = slot(ptr), size = slot(i64), cstr = slot(ptr);
    LLVM::StoreOp::create(b, loc, a.getBinary(), binary);
    LLVM::StoreOp::create(b, loc, a.getName(), name);
    LLVM::StoreOp::create(b, loc, LLVM::ZeroOp::create(b, loc, any), out);
    auto call = [&](LLVM::LLVMFuncOp fn, ValueRange args) -> Value {
      return LLVM::CallOp::create(b, loc, fn, args).getResult();
    };
    auto eq = [&](Value lhs, Value rhs) -> Value {
      return LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, lhs, rhs);
    };
    Value status = call(*extract, {binary, name, data, size, cstr});
    Value null = LLVM::ZeroOp::create(b, loc, ptr);
    Block *entry = b.getInsertionBlock();
    Block *done = b.splitBlock(entry, op->getIterator());
    Block *open = b.createBlock(done), *resolve = b.createBlock(done);
    Block *wrap = b.createBlock(done), *loadFail = b.createBlock(done);
    Block *lookupFail = b.createBlock(done), *wrapFail = b.createBlock(done);
    Block *exit = b.createBlock(done);
    exit->addArgument(i32, loc);
    b.setInsertionPointToEnd(entry);
    LLVM::CondBrOp::create(b, loc, eq(status, zero), open, ValueRange{}, exit,
                           ValueRange{status});
    b.setInsertionPointToEnd(open);
    Value device = LLVM::TruncOp::create(b, loc, i32, a.getDevice());
    if (failed(setDefaultDevice(op, b, device)))
      return failure();
    Value handle = call(*load, {LLVM::LoadOp::create(b, loc, ptr, data),
                                LLVM::LoadOp::create(b, loc, i64, size)});
    LLVM::CondBrOp::create(b, loc, eq(handle, null), loadFail, resolve);
    b.setInsertionPointToEnd(loadFail);
    LLVM::BrOp::create(b, loc, ValueRange{call(*error, {one})}, exit);
    b.setInsertionPointToEnd(resolve);
    Value function =
        call(*lookup, {handle, LLVM::LoadOp::create(b, loc, ptr, cstr)});
    LLVM::CondBrOp::create(b, loc, eq(function, null), lookupFail, wrap);
    b.setInsertionPointToEnd(lookupFail);
    LLVM::CallOp::create(b, loc, *unload, ValueRange{handle});
    LLVM::BrOp::create(b, loc, ValueRange{call(*error, {constant(2)})}, exit);
    b.setInsertionPointToEnd(wrap);
    int flags = capability(op, "trident.supports_cluster") ? 1 : 0;
    Value arch = LLVM::TruncOp::create(b, loc, i32, a.getArch());
    Value callback = LLVM::AddressOfOp::create(b, loc, *unload);
    Value result = call(*create, {handle, function, device, arch,
                                  constant(flags), callback, out});
    LLVM::CondBrOp::create(b, loc, eq(result, zero), exit, ValueRange{zero},
                           wrapFail, ValueRange{});
    b.setInsertionPointToEnd(wrapFail);
    LLVM::CallOp::create(b, loc, *unload, ValueRange{handle});
    LLVM::BrOp::create(b, loc, ValueRange{result}, exit);
    b.setInsertionPointToEnd(exit);
    Value value = LLVM::LoadOp::create(b, loc, any, out);
    LLVM::BrOp::create(b, loc, done);
    b.replaceOp(op, ValueRange{exit->getArgument(0), value});
    return success();
  }
};

template <typename Op>
class ConvertDynamicLaunchOp final : public mlir::OpConversionPattern<Op> {
public:
  using mlir::OpConversionPattern<Op>::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor a,
                  mlir::ConversionPatternRewriter &b) const override {
    using namespace mlir;
    constexpr bool indexed =
        std::is_same_v<Op, tvm_ffi::abi::DynamicIndexedNativeKernelLaunchOp>;
    auto module = op->template getParentOfType<ModuleOp>();
    auto getDevice = utils::getOrCreateAOTITorchGetCurrentDeviceIndex(module);
    auto getStream = utils::getOrCreateTVMFFIEnvGetStream(module);
    auto launch = utils::getOrCreateCAPI<void (*)(
        void *, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t,
        int32_t, void *, void **, void **, size_t)>(module, "mgpuLaunchKernel");
    bool supportsCluster = capability(op, "trident.supports_cluster");
    if (failed(getDevice) || failed(getStream) || failed(launch))
      return failure();

    auto loc = op.getLoc();
    auto ptr = LLVM::LLVMPointerType::get(b.getContext());
    auto i32 = b.getI32Type(), i64 = b.getI64Type();
    auto constant = [&](int64_t n) -> Value {
      return LLVM::ConstantOp::create(b, loc, i64, n);
    };
    Value zero = constant(0), one = constant(1), two = constant(2);
    Value stack = LLVM::StackSaveOp::create(b, loc, ptr);
    Block *entry = b.getInsertionBlock();
    Block *done = b.splitBlock(entry, op->getIterator());
    auto block = [&]() {
      return b.createBlock(done->getParent(), done->getIterator());
    };
    Block *pack = block(), *normal = block(),
          *cluster = supportsCluster ? block() : nullptr, *cleanup = block();
    b.setInsertionPointToEnd(entry);
    Value ok = LLVM::ConstantOp::create(b, loc, i32, 0);
    SmallVector<Value> successArgs;
    if (op->getNumResults()) {
      cleanup->addArgument(i32, loc);
      successArgs.push_back(ok);
    }
    Value mismatch = LLVM::ConstantOp::create(b, loc, i32, -1);
    auto plainLaunch = [&]() -> Value {
      return LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq,
                                  a.getLaunchKind(), zero);
    };
    if (!supportsCluster) {
      // Reject unsupported kinds even for an empty grid.
      Block *checkGrid = b.createBlock(pack);
      b.setInsertionPointToEnd(entry);
      LLVM::CondBrOp::create(
          b, loc, plainLaunch(), checkGrid, ValueRange{}, cleanup,
          op->getNumResults() ? ValueRange{mismatch} : ValueRange{});
      b.setInsertionPointToEnd(checkGrid);
    }
    Value gx = a.getGridSizeX(), gy = a.getGridSizeY(), gz = a.getGridSizeZ();
    Value cx = a.getClusterSizeX(), cy = a.getClusterSizeY(),
          cz = a.getClusterSizeZ();
    auto positive = [&](Value v) -> Value {
      return LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::sgt, v, zero);
    };
    Value active = LLVM::AndOp::create(b, loc, positive(gx), positive(gy));
    active = LLVM::AndOp::create(b, loc, active, positive(gz));
    LLVM::CondBrOp::create(b, loc, active, pack, ValueRange{}, cleanup,
                           successArgs);
    b.setInsertionPointToEnd(pack);
    Value deviceSlot = LLVM::AllocaOp::create(b, loc, ptr, i32, one);
    Value deviceStatus =
        LLVM::CallOp::create(b, loc, *getDevice, ValueRange{deviceSlot})
            .getResult();
    Value ready =
        LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, deviceStatus, ok);
    Block *validate = b.createBlock(normal);
    b.setInsertionPointToEnd(pack);
    LLVM::CondBrOp::create(b, loc, ready, validate, ValueRange{}, cleanup,
                           op->getNumResults() ? ValueRange{deviceStatus}
                                               : ValueRange{});
    b.setInsertionPointToEnd(validate);
    Value device = LLVM::LoadOp::create(b, loc, i32, deviceSlot);
    Value current = LLVM::SExtOp::create(b, loc, i64, device);
    Value matches = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq,
                                         current, a.getExpectedDevice());
    Block *prepare = b.createBlock(normal);
    b.setInsertionPointToEnd(validate);
    LLVM::CondBrOp::create(b, loc, matches, prepare, ValueRange{}, cleanup,
                           op->getNumResults() ? ValueRange{mismatch}
                                               : ValueRange{});
    b.setInsertionPointToEnd(prepare);
    if (failed(setDefaultDevice(op, b, device)))
      return failure();
    auto dlType =
        module->template getAttrOfType<IntegerAttr>("trident.dl_device_type");
    Value deviceType = LLVM::ConstantOp::create(
        b, loc, i32, dlType ? dlType.getInt() : kDLCUDA);
    Value stream =
        LLVM::CallOp::create(b, loc, *getStream, ValueRange{deviceType, device})
            .getResult();

    auto element = [&](Value array, Value index, Type type) -> Value {
      return LLVM::GEPOp::create(b, loc, ptr, type, array,
                                 ArrayRef<LLVM::GEPArg>{index});
    };
    auto storeArg = [&](Value array, Value index, Value value) {
      Value slot = LLVM::AllocaOp::create(b, loc, ptr, value.getType(), one);
      LLVM::StoreOp::create(b, loc, value, slot);
      LLVM::StoreOp::create(b, loc, slot, element(array, index, ptr));
    };
    Value n = constant(a.getKernelOperands().size());
    Value count = indexed ? n : constant(a.getKernelOperands().size() + 2);
    Value args = LLVM::AllocaOp::create(b, loc, ptr, ptr, count);
    for (auto [index, operand] : llvm::enumerate(a.getKernelOperands()))
      storeArg(args, constant(index), operand);

    if constexpr (indexed) {
      // The lease pins the slot map. Check each source index against this
      // host's candidate list before dereferencing the candidate pointer.
      auto query = utils::getOrCreateCAPI<int32_t (*)(
          void *, const uint16_t **, int32_t *)>(module,
                                                 "trident_route_slot_map");
      if (failed(query))
        return failure();
      Value base = args, capacity = n;
      Value slotsOut = LLVM::AllocaOp::create(b, loc, ptr, ptr, one);
      Value sizeOut = LLVM::AllocaOp::create(b, loc, ptr, i32, one);
      Value status =
          LLVM::CallOp::create(b, loc, *query,
                               ValueRange{a.getLease(), slotsOut, sizeOut})
              .getResult();
      Value valid =
          LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, status, ok);
      Block *init = b.createBlock(normal);
      Block *loop = b.createBlock(normal);
      Value index = loop->addArgument(i64, loc);
      Block *check = b.createBlock(normal);
      Block *copy = b.createBlock(normal);
      Block *tail = b.createBlock(normal);
      b.setInsertionPointToEnd(prepare);
      LLVM::CondBrOp::create(b, loc, valid, init, ValueRange{}, cleanup,
                             ValueRange{status});
      b.setInsertionPointToEnd(init);
      Value slots = LLVM::LoadOp::create(b, loc, ptr, slotsOut);
      Value size = LLVM::LoadOp::create(b, loc, i32, sizeOut);
      n = LLVM::ZExtOp::create(b, loc, i64, size);
      count = LLVM::AddOp::create(b, loc, n, two);
      args = LLVM::AllocaOp::create(b, loc, ptr, ptr, count);
      LLVM::BrOp::create(b, loc, ValueRange{zero}, loop);
      b.setInsertionPointToEnd(loop);
      Value more =
          LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ult, index, n);
      LLVM::CondBrOp::create(b, loc, more, check, tail);
      b.setInsertionPointToEnd(check);
      auto i16 = b.getIntegerType(16);
      Value source =
          LLVM::LoadOp::create(b, loc, i16, element(slots, index, i16));
      Value offset = LLVM::ZExtOp::create(b, loc, i64, source);
      Value inRange = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ult,
                                           offset, capacity);
      Value invalid = LLVM::ConstantOp::create(b, loc, i32, -1);
      LLVM::CondBrOp::create(b, loc, inRange, copy, ValueRange{}, cleanup,
                             ValueRange{invalid});
      b.setInsertionPointToEnd(copy);
      Value address =
          LLVM::LoadOp::create(b, loc, ptr, element(base, offset, ptr));
      LLVM::StoreOp::create(b, loc, address, element(args, index, ptr));
      Value next = LLVM::AddOp::create(b, loc, index, one);
      LLVM::BrOp::create(b, loc, ValueRange{next}, loop);
      b.setInsertionPointToEnd(tail);
    }

    storeArg(args, n, zero);
    storeArg(args, LLVM::AddOp::create(b, loc, n, one), zero);
    Value null = LLVM::ZeroOp::create(b, loc, ptr);
    if (supportsCluster)
      LLVM::CondBrOp::create(b, loc, plainLaunch(), normal, cluster);
    else
      LLVM::BrOp::create(b, loc, normal);
    auto emit = [&](LLVM::LLVMFuncOp callee, SmallVector<Value> operands) {
      operands.append({a.getBlockSizeX(), a.getBlockSizeY(), a.getBlockSizeZ(),
                       a.getDynamicSharedMemorySize(), stream, args, null,
                       count});
      LLVM::CallOp::create(b, loc, callee, operands);
      LLVM::BrOp::create(b, loc, successArgs, cleanup);
    };
    b.setInsertionPointToEnd(normal);
    emit(*launch, {a.getFunction(), gx, gy, gz});
    if (supportsCluster) {
      b.setInsertionPointToEnd(cluster);
      auto launchCluster = utils::getOrCreateCAPI<void (*)(
          void *, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t,
          intptr_t, intptr_t, intptr_t, int32_t, void *, void **, void **,
          size_t)>(module, "mgpuLaunchClusterKernel");
      if (failed(launchCluster))
        return failure();
      emit(*launchCluster,
           {a.getFunction(), cx, cy, cz, LLVM::MulOp::create(b, loc, gx, cx),
            LLVM::MulOp::create(b, loc, gy, cy),
            LLVM::MulOp::create(b, loc, gz, cz)});
    }
    b.setInsertionPointToEnd(cleanup);
    LLVM::StackRestoreOp::create(b, loc, stack);
    LLVM::BrOp::create(b, loc, done);
    b.replaceOp(op, cleanup->getArguments());
    return success();
  }
};

class ConvertPackSizeOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::PackSizeOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::PackSizeOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Value const count = mlir::LLVM::ExtractValueOp::create(
        rewriter, op.getLoc(), rewriter.getI32Type(), adaptor.getArguments(),
        llvm::ArrayRef<int64_t>{1});
    rewriter.replaceOpWithNewOp<mlir::LLVM::SExtOp>(op, rewriter.getI64Type(),
                                                    count);
    return mlir::success();
  }
};

class ConvertPackGetOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::PackGetOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::PackGetOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Location const loc = op.getLoc();
    mlir::Type const i64 = rewriter.getI64Type();
    mlir::Type const ptr =
        mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    mlir::Type const any =
        tvm_ffi::TVMFFICABIType::getLLVMType(rewriter.getContext());
    mlir::Value const count = mlir::LLVM::ExtractValueOp::create(
        rewriter, loc, rewriter.getI32Type(), adaptor.getArguments(),
        llvm::ArrayRef<int64_t>{1});
    mlir::Value const size =
        mlir::LLVM::SExtOp::create(rewriter, loc, i64, count);
    mlir::Value const zero =
        mlir::LLVM::ConstantOp::create(rewriter, loc, i64, 0);
    mlir::Value const nonnegative = mlir::LLVM::ICmpOp::create(
        rewriter, loc, mlir::LLVM::ICmpPredicate::sge, adaptor.getIndex(),
        zero);
    mlir::Value const below = mlir::LLVM::ICmpOp::create(
        rewriter, loc, mlir::LLVM::ICmpPredicate::slt, adaptor.getIndex(),
        size);
    mlir::Value const valid =
        mlir::LLVM::AndOp::create(rewriter, loc, nonnegative, below);
    mlir::cf::AssertOp::create(rewriter, loc, valid,
                               "packed argument index out of bounds");
    mlir::Value const data = mlir::LLVM::ExtractValueOp::create(
        rewriter, loc, ptr, adaptor.getArguments(), llvm::ArrayRef<int64_t>{0});
    mlir::Value const slot = mlir::LLVM::GEPOp::create(
        rewriter, loc, ptr, any, data,
        llvm::ArrayRef<mlir::LLVM::GEPArg>{adaptor.getIndex()});
    rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(op, any, slot);
    return mlir::success();
  }
};

class ConvertConstantDTypeOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::ConstantDTypeOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::ConstantDTypeOp op,
                  tvm_ffi::abi::ConstantDTypeOpAdaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::ArrayAttr const attr = op.getValue();
    const int64_t code = mlir::cast<mlir::IntegerAttr>(attr[0]).getInt() & 0xff;
    const int64_t bits = mlir::cast<mlir::IntegerAttr>(attr[1]).getInt() & 0xff;
    const int64_t lanes =
        mlir::cast<mlir::IntegerAttr>(attr[2]).getInt() & 0xffff;
    const int64_t packed = code | (bits << 8) | (lanes << 16);
    mlir::Value const payload = mlir::LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI64Type(), packed);
    rewriter.replaceOp(
        op,
        createConstantABI(rewriter, op.getLoc(),
                          tvm_ffi::abi::DTypeType::getTypeIndex(), payload));
    return mlir::success();
  }
};

class ConvertConstantDeviceOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::ConstantDeviceOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::ConstantDeviceOp op,
                  tvm_ffi::abi::ConstantDeviceOpAdaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Location const loc = op.getLoc();
    mlir::IntegerType const i64Ty = rewriter.getI64Type();
    c10::Device const device = op.getValue().str();
    DLDevice const dlDevice = at::torchDeviceToDLDevice(device);
    mlir::LLVM::LLVMStructType const dlDeviceTy =
        dlpack::DLDeviceType::getLLVMType(rewriter.getContext());
    mlir::Value deviceValue =
        mlir::LLVM::UndefOp::create(rewriter, loc, dlDeviceTy);
    deviceValue = mlir::LLVM::InsertValueOp::create(
        rewriter, loc, deviceValue,
        mlir::LLVM::ConstantOp::create(
            rewriter, loc, rewriter.getI32Type(),
            static_cast<int32_t>(dlDevice.device_type)),
        llvm::ArrayRef<int64_t>{0});
    deviceValue = mlir::LLVM::InsertValueOp::create(
        rewriter, loc, deviceValue,
        mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                       dlDevice.device_id),
        llvm::ArrayRef<int64_t>{1});
    mlir::LLVM::LLVMPointerType const ptrTy =
        mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    mlir::Value const deviceSlot = mlir::LLVM::AllocaOp::create(
        rewriter, loc, ptrTy, dlDeviceTy,
        mlir::LLVM::ConstantOp::create(rewriter, loc, i64Ty, 1));
    mlir::LLVM::StoreOp::create(rewriter, loc, deviceValue, deviceSlot);
    mlir::Value const payload =
        mlir::LLVM::LoadOp::create(rewriter, loc, i64Ty, deviceSlot);
    rewriter.replaceOp(
        op,
        createConstantABI(rewriter, loc,
                          tvm_ffi::abi::DeviceType::getTypeIndex(), payload));
    return mlir::success();
  }
};

class ConvertConstantRawStrOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::ConstantRawStrOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::ConstantRawStrOp op,
                  tvm_ffi::abi::ConstantRawStrOpAdaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Value const stringPtr =
        utils::getString(rewriter, op.getLoc(), op.getValue());
    mlir::Value const payload = mlir::LLVM::PtrToIntOp::create(
        rewriter, op.getLoc(), rewriter.getI64Type(), stringPtr);
    rewriter.replaceOp(
        op,
        createConstantABI(rewriter, op.getLoc(),
                          tvm_ffi::abi::RawStrType::getTypeIndex(), payload));
    return mlir::success();
  }
};

class ConvertEqOp final : public mlir::OpConversionPattern<tvm_ffi::abi::EqOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::EqOp op, tvm_ffi::abi::EqOpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Location const loc = op.getLoc();
    mlir::IntegerType const i32Ty = rewriter.getI32Type();
    mlir::IntegerType const i64Ty = rewriter.getI64Type();
    mlir::ModuleOp const module = op->getParentOfType<mlir::ModuleOp>();
    if (!module) {
      return op.emitError("failed to get parent ModuleOp");
    }

    mlir::LLVM::LLVMPointerType const ptrTy =
        mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    mlir::LLVM::LLVMStructType const anyTy =
        tvm_ffi::TVMFFICABIType::getLLVMType(rewriter.getContext());
    mlir::Value const one =
        mlir::LLVM::ConstantOp::create(rewriter, loc, i64Ty, 1);
    mlir::Value const lhsStorage =
        mlir::LLVM::AllocaOp::create(rewriter, loc, ptrTy, anyTy, one);
    mlir::Value const rhsStorage =
        mlir::LLVM::AllocaOp::create(rewriter, loc, ptrTy, anyTy, one);
    mlir::LLVM::StoreOp::create(rewriter, loc, adaptor.getLhs(), lhsStorage);
    mlir::LLVM::StoreOp::create(rewriter, loc, adaptor.getRhs(), rhsStorage);
    mlir::Value const mapFreeVars =
        tvm_ffi::abi::IntType::build(rewriter, loc, 0);
    mlir::Value const skipTensorContent =
        tvm_ffi::abi::IntType::build(rewriter, loc, 0);
    mlir::FailureOr<mlir::Value> result =
        conversion::utils::callTVMFFIGlobalFunction(
            rewriter, loc, module, "ffi.StructuralEqual",
            {lhsStorage, rhsStorage, mapFreeVars, skipTensorContent});
    if (mlir::failed(result)) {
      return op.emitError("failed to call ffi.StructuralEqual");
    }
    mlir::Value const resultPayloadI64 =
        tvm_ffi::TVMFFIABIType::load(rewriter, loc, result.value());
    mlir::Value const resultPayload =
        mlir::LLVM::TruncOp::create(rewriter, loc, i32Ty, resultPayloadI64);
    rewriter.replaceOpWithNewOp<mlir::arith::CmpIOp>(
        op, mlir::arith::CmpIPredicate::ne, resultPayload,
        mlir::arith::ConstantOp::create(rewriter, loc, i32Ty,
                                        rewriter.getI32IntegerAttr(0)));
    return mlir::success();
  }
};

class ConvertExceptionOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::ExceptionOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::ExceptionOp op,
                  tvm_ffi::abi::ExceptionOpAdaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::ModuleOp module = op->getParentOfType<mlir::ModuleOp>();
    if (!module) {
      return op.emitError("failed to get parent ModuleOp");
    }
    mlir::MLIRContext *context = rewriter.getContext();
    mlir::Location const loc = op.getLoc();
    mlir::IntegerType const i32Ty = rewriter.getIntegerType(32);
    mlir::IntegerType const i64Ty = rewriter.getIntegerType(64);
    mlir::LLVM::LLVMPointerType const ptrTy =
        mlir::LLVM::LLVMPointerType::get(context);
    mlir::LLVM::LLVMStructType const anyTy =
        tvm_ffi::TVMFFICABIType::getLLVMType(context);
    mlir::Value const kindPtr = utils::getString(rewriter, loc, op.getKind());
    mlir::Value exceptionArg =
        mlir::LLVM::UndefOp::create(rewriter, loc, anyTy);
    exceptionArg = mlir::LLVM::InsertValueOp::create(
        rewriter, loc, exceptionArg,
        mlir::LLVM::ConstantOp::create(rewriter, loc, i32Ty, 8),
        llvm::ArrayRef<int64_t>{0});
    exceptionArg = mlir::LLVM::InsertValueOp::create(
        rewriter, loc, exceptionArg,
        mlir::LLVM::ConstantOp::create(rewriter, loc, i32Ty, 0),
        llvm::ArrayRef<int64_t>{1});
    exceptionArg = mlir::LLVM::InsertValueOp::create(
        rewriter, loc, exceptionArg,
        mlir::LLVM::PtrToIntOp::create(rewriter, loc, i64Ty, kindPtr),
        llvm::ArrayRef<int64_t>{2});
    mlir::Value const kindSlot = mlir::LLVM::AllocaOp::create(
        rewriter, loc, ptrTy, anyTy,
        mlir::LLVM::ConstantOp::create(rewriter, loc, i64Ty, 1));
    mlir::LLVM::StoreOp::create(rewriter, loc, exceptionArg, kindSlot);
    mlir::FailureOr<mlir::Value> resultSlot =
        conversion::utils::callTVMFFIGlobalFunction(
            rewriter, loc, module, "trident.ffi.Exception",
            llvm::ArrayRef<mlir::Value>{kindSlot});
    if (mlir::failed(resultSlot)) {
      return op.emitError("failed to create TVM FFI exception");
    }
    mlir::Value const exception =
        mlir::LLVM::LoadOp::create(rewriter, loc, anyTy, resultSlot.value())
            .getResult();
    rewriter.replaceOp(op, exception);
    return mlir::success();
  }
};

class ConvertFunctionCallOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::FunctionCallOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::FunctionCallOp op,
                  tvm_ffi::abi::FunctionCallOpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Value const nonnull = mlir::LLVM::ICmpOp::create(
        rewriter, op.getLoc(), mlir::LLVM::ICmpPredicate::ne,
        adaptor.getCallee(),
        mlir::LLVM::ZeroOp::create(
            rewriter, op.getLoc(),
            mlir::LLVM::LLVMPointerType::get(rewriter.getContext())));
    if (mlir::failed(utils::emitLLVMAssert(rewriter, op.getLoc(), nonnull))) {
      return op.emitError("failed to assert non-null function handle");
    }
    mlir::ModuleOp const module = op->getParentOfType<mlir::ModuleOp>();
    mlir::LLVM::LLVMStructType anyTy =
        tvm_ffi::TVMFFICABIType::getLLVMType(rewriter.getContext());
    mlir::LLVM::LLVMPointerType ptrTy =
        mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    mlir::IntegerType const i64Ty = rewriter.getI64Type();
    mlir::Value const count = mlir::LLVM::ConstantOp::create(
        rewriter, op.getLoc(), i64Ty,
        static_cast<int64_t>(adaptor.getArguments().size()));
    mlir::Value slots = mlir::LLVM::AllocaOp::create(rewriter, op.getLoc(),
                                                     ptrTy, anyTy, count);
    llvm::SmallVector<mlir::Value> const slotPtrs = llvm::map_to_vector(
        llvm::enumerate(adaptor.getArguments()),
        [&](auto indexedArgument) -> mlir::Value {
          auto [i, argument] = indexedArgument;
          mlir::Value slot = mlir::LLVM::GEPOp::create(
              rewriter, op.getLoc(), ptrTy, anyTy, slots,
              llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<int32_t>(i)});
          mlir::LLVM::StoreOp::create(rewriter, op.getLoc(), argument, slot);
          return slot;
        });
    mlir::Value const resultSlot = mlir::LLVM::AllocaOp::create(
        rewriter, op.getLoc(), ptrTy, anyTy,
        mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(), i64Ty, 1));
    mlir::LLVM::StoreOp::create(
        rewriter, op.getLoc(),
        mlir::LLVM::ZeroOp::create(rewriter, op.getLoc(), anyTy), resultSlot);
    mlir::FailureOr<mlir::Value> status = conversion::utils::callTVMFFIFunction(
        rewriter, op.getLoc(), module, adaptor.getCallee(), slotPtrs,
        resultSlot);
    if (mlir::failed(status)) {
      return op.emitError("failed to lower TVM FFI function call");
    }
    mlir::Value const zero = mlir::LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI32Type(), 0);
    mlir::Value const success = mlir::LLVM::ICmpOp::create(
        rewriter, op.getLoc(), mlir::LLVM::ICmpPredicate::eq, status.value(),
        zero);
    if (mlir::failed(utils::emitLLVMAssert(rewriter, op.getLoc(), success))) {
      return op.emitError("failed to assert function call success");
    }
    rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(op, anyTy, resultSlot);
    return mlir::success();
  }
};

class ConvertFunctionGetGlobalOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::FunctionGetGlobalOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::FunctionGetGlobalOp op,
                  tvm_ffi::abi::FunctionGetGlobalOpAdaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::ModuleOp const module = op->getParentOfType<mlir::ModuleOp>();
    mlir::FailureOr<std::tuple<mlir::Value, mlir::Value>> function =
        conversion::utils::getTVMFFIGlobalFunction(rewriter, op.getLoc(),
                                                   module, op.getName());
    if (mlir::failed(function)) {
      return op.emitError("failed to get TVM FFI global function");
    }
    auto [handle, status] = *function;
    mlir::Value const zero = mlir::LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI32Type(), 0);
    mlir::Value const success = mlir::LLVM::ICmpOp::create(
        rewriter, op.getLoc(), mlir::LLVM::ICmpPredicate::eq, status, zero);
    if (mlir::failed(utils::emitLLVMAssert(rewriter, op.getLoc(), success))) {
      return op.emitError("failed to assert global lookup success");
    }
    mlir::Value const nonnull = mlir::LLVM::ICmpOp::create(
        rewriter, op.getLoc(), mlir::LLVM::ICmpPredicate::ne, handle,
        mlir::LLVM::ZeroOp::create(
            rewriter, op.getLoc(),
            mlir::LLVM::LLVMPointerType::get(rewriter.getContext())));
    if (mlir::failed(utils::emitLLVMAssert(rewriter, op.getLoc(), nonnull))) {
      return op.emitError("failed to assert non-null global handle");
    }
    rewriter.replaceOp(op, handle);
    return mlir::success();
  }
};

class ConvertGetOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::GetOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::GetOp op, tvm_ffi::abi::GetOpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Location const loc = op.getLoc();
    mlir::MLIRContext *ctx = rewriter.getContext();
    mlir::Type const operandType = op.getOperand().getType();
    mlir::Type const resultType = op.getResult().getType();

    mlir::Value const payload = mlir::LLVM::ExtractValueOp::create(
        rewriter, loc, rewriter.getI64Type(), adaptor.getOperand(),
        llvm::ArrayRef<int64_t>{2});

    if (mlir::isa<tvm_ffi::abi::BoolType>(operandType) &&
        resultType.isSignlessInteger(1)) {
      rewriter.replaceOpWithNewOp<mlir::LLVM::TruncOp>(op, resultType, payload);
    } else if (mlir::isa<tvm_ffi::abi::FloatType>(operandType) &&
               mlir::isa<mlir::FloatType>(resultType)) {
      rewriter.replaceOpWithNewOp<mlir::LLVM::BitcastOp>(op, resultType,
                                                         payload);
    } else if (mlir::isa<tvm_ffi::abi::IntType>(operandType) &&
               mlir::isa<mlir::IntegerType>(resultType)) {
      rewriter.replaceOp(op, payload);
    } else if (mlir::isa<tvm_ffi::TVMFFIObjectType>(operandType) &&
               mlir::isa<tvm_ffi::abi::ObjectType>(resultType)) {
      rewriter.replaceOpWithNewOp<mlir::LLVM::IntToPtrOp>(
          op, mlir::LLVM::LLVMPointerType::get(ctx), payload);
    } else {
      return op.emitOpError("unsupported get from ")
             << operandType << " to " << resultType;
    }
    return mlir::success();
  }
};

template <typename Op, auto GetCallee>
class ConvertRefOp final : public mlir::OpConversionPattern<Op> {
public:
  using mlir::OpConversionPattern<Op>::OpConversionPattern;
  mlir::LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Location const loc = op.getLoc();
    mlir::ModuleOp module = op->template getParentOfType<mlir::ModuleOp>();
    if (!module) {
      return op.emitError("failed to get parent ModuleOp");
    }
    mlir::FailureOr<mlir::LLVM::LLVMFuncOp> callee = GetCallee(module);
    if (mlir::failed(callee)) {
      return op.emitError("failed to declare TVM FFI reference operation");
    }

    mlir::LLVM::LLVMPointerType const ptrTy =
        mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    mlir::Value handle = adaptor.getObject();
    if (!mlir::isa<tvm_ffi::abi::FunctionType, tvm_ffi::abi::ObjectType>(
            op.getObject().getType())) {
      mlir::Value const payload = mlir::LLVM::ExtractValueOp::create(
          rewriter, loc, adaptor.getObject(), llvm::ArrayRef<int64_t>{2});
      handle = mlir::LLVM::IntToPtrOp::create(rewriter, loc, ptrTy, payload);
    }

    // A !tvm_ffi.c.any value can contain a scalar, so inspect its ABI
    // TypeIndex before passing the payload to ObjectIncRef/ObjectDecRef.
    // Statically typed TVM FFI objects retain the direct call path.
    mlir::Value ready = mlir::LLVM::ICmpOp::create(
        rewriter, loc, mlir::LLVM::ICmpPredicate::ne, handle,
        mlir::LLVM::ZeroOp::create(rewriter, loc, ptrTy));
    if (!mlir::isa<tvm_ffi::abi::ObjectType, tvm_ffi::abi::FunctionType>(
            op.getObject().getType())) {
      mlir::Value const typeIndex = mlir::LLVM::ExtractValueOp::create(
          rewriter, loc, rewriter.getI32Type(), adaptor.getObject(),
          llvm::ArrayRef<int64_t>{0});
      mlir::Value const isObject = mlir::LLVM::ICmpOp::create(
          rewriter, loc, mlir::LLVM::ICmpPredicate::uge, typeIndex,
          mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                         kTVMFFIStaticObjectBegin));
      ready = mlir::LLVM::AndOp::create(rewriter, loc, ready, isObject);
    }
    mlir::Block *currentBlock = rewriter.getInsertionBlock();
    mlir::Block *continuation =
        rewriter.splitBlock(currentBlock, op->getIterator());
    mlir::Block *callBlock = rewriter.createBlock(currentBlock->getParent(),
                                                  continuation->getIterator());
    rewriter.setInsertionPointToEnd(currentBlock);
    mlir::LLVM::CondBrOp::create(rewriter, loc, ready, callBlock, continuation);
    rewriter.setInsertionPointToEnd(callBlock);
    mlir::LLVM::CallOp::create(rewriter, loc, callee.value(),
                               mlir::ValueRange{handle});
    mlir::LLVM::BrOp::create(rewriter, loc, continuation);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

class ConvertIsaOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::IsaOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::IsaOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    tvm_ffi::TVMFFITypeIndexInterface const indexed =
        mlir::dyn_cast<tvm_ffi::TVMFFITypeIndexInterface>(op.getTarget());
    if (!indexed) {
      return op.emitOpError(
          "requires convert-tvm-ffi-api-to-abi before LLVM conversion");
    }
    mlir::Value const tag = mlir::LLVM::ExtractValueOp::create(
        rewriter, op.getLoc(), rewriter.getI32Type(), adaptor.getValue(),
        llvm::ArrayRef<int64_t>{0});
    mlir::Value const expected = mlir::LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI32Type(), indexed.getTypeIndex());
    rewriter.replaceOpWithNewOp<mlir::LLVM::ICmpOp>(
        op, mlir::LLVM::ICmpPredicate::eq, tag, expected);
    return mlir::success();
  }
};

class ConvertTVMFFIDowncastOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::DowncastOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::DowncastOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    if (op.getValue().getType() == op.getType()) {
      rewriter.replaceOp(op, adaptor.getValue());
      return mlir::success();
    }
    mlir::Location const loc = op.getLoc();
    mlir::Value const tag = mlir::LLVM::ExtractValueOp::create(
        rewriter, loc, rewriter.getI32Type(), adaptor.getValue(),
        llvm::ArrayRef<int64_t>{0});
    llvm::SmallVector<mlir::Type> const types{op.getType()};
    mlir::Value condition = mlir::LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getI1Type(), false);
    for (mlir::Type const type : types) {
      tvm_ffi::TVMFFITypeIndexInterface const indexed =
          mlir::dyn_cast<tvm_ffi::TVMFFITypeIndexInterface>(type);
      if (!indexed) {
        return op.emitOpError(
            "requires convert-tvm-ffi-api-to-abi before LLVM conversion");
      }
      int32_t const index = indexed.getTypeIndex();
      mlir::Value const expected = mlir::LLVM::ConstantOp::create(
          rewriter, loc, rewriter.getI32Type(), index);
      mlir::Value const matches = mlir::LLVM::ICmpOp::create(
          rewriter, loc, mlir::LLVM::ICmpPredicate::eq, tag, expected);
      condition = mlir::LLVM::OrOp::create(rewriter, loc, condition, matches);
    }
    if (mlir::failed(utils::emitLLVMAssert(rewriter, loc, condition))) {
      return op.emitError("failed to emit LLVM assertion");
    }
    mlir::Value value = adaptor.getValue();
    if (mlir::isa<tvm_ffi::abi::FunctionType>(op.getType())) {
      mlir::Value const payload = mlir::LLVM::ExtractValueOp::create(
          rewriter, loc, rewriter.getI64Type(), value,
          llvm::ArrayRef<int64_t>{2});
      value = mlir::LLVM::IntToPtrOp::create(
          rewriter, loc,
          mlir::LLVM::LLVMPointerType::get(rewriter.getContext()), payload);
    }
    rewriter.replaceOp(op, value);
    return mlir::success();
  }
};

class ConvertTVMFFIABIToLLVMPass final
    : public impl::ConvertTVMFFIABIToLLVMBase<ConvertTVMFFIABIToLLVMPass> {
public:
  void runOnOperation() final {
    mlir::MLIRContext &context = getContext();
    mlir::ConversionTarget target(context);
    mlir::LLVMTypeConverter typeConverter(&context);
    mlir::RewritePatternSet patterns(&context);

    populateTVMFFIABIToLLVMConversionPatterns(target, typeConverter, patterns);
    mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
    mlir::ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);
    mlir::populateFunctionOpInterfaceTypeConversionPattern<mlir::func::FuncOp>(
        patterns, typeConverter);
    mlir::populateCallOpTypeConversionPattern(patterns, typeConverter);
    mlir::populateReturnOpTypeConversionPattern(patterns, typeConverter);
    trident::populateCFStructuralTypeConversionsAndLegality(typeConverter,
                                                            patterns, target);
    target.addLegalDialect<mlir::BuiltinDialect, mlir::LLVM::LLVMDialect,
                           mlir::arith::ArithDialect,
                           mlir::cf::ControlFlowDialect,
                           mlir::func::FuncDialect, mlir::scf::SCFDialect>();
    target.addDynamicallyLegalOp<mlir::arith::SelectOp>(
        [&](mlir::arith::SelectOp op) -> bool {
          return typeConverter.isLegal(op.getOperation());
        });
    target.addDynamicallyLegalOp<mlir::func::FuncOp>(
        [&](mlir::func::FuncOp op) -> bool {
          if (!typeConverter.isSignatureLegal(op.getFunctionType()))
            return false;
          // A function can have an already-legal external signature while
          // control-flow blocks created by earlier lowering still carry ABI
          // types. Run function conversion for those bodies as well so their
          // block arguments are converted before branch operands are lowered.
          for (mlir::Block &block : op.getBody())
            for (mlir::BlockArgument argument : block.getArguments())
              if (!typeConverter.isLegal(argument.getType()))
                return false;
          return true;
        });
    target.addDynamicallyLegalOp<mlir::func::CallOp>(
        [&](mlir::func::CallOp op) -> bool {
          return typeConverter.isLegal(op);
        });
    target.addDynamicallyLegalOp<mlir::func::ReturnOp>(
        [&](mlir::func::ReturnOp op) -> bool {
          return mlir::isLegalForReturnOpTypeConversionPattern(op,
                                                               typeConverter);
        });
    if (mlir::failed(mlir::applyPartialConversion(getOperation(), target,
                                                  std::move(patterns)))) {
      signalPassFailure();
      return;
    }
  }
};

class ConvertTVMFFIUpcastOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::UpcastOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::UpcastOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Value value = adaptor.getValue();
    if (mlir::isa<tvm_ffi::abi::FunctionType>(op.getValue().getType()) &&
        op.getValue().getType() != op.getType()) {
      mlir::Value const payload = mlir::LLVM::PtrToIntOp::create(
          rewriter, op.getLoc(), rewriter.getI64Type(), value);
      value = createConstantABI(rewriter, op.getLoc(),
                                tvm_ffi::abi::FunctionType::getTypeIndex(),
                                payload);
    }
    rewriter.replaceOp(op, value);
    return mlir::success();
  }
};

class ConvertTensorCloneOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::TensorCloneOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::TensorCloneOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::ModuleOp module = op->getParentOfType<mlir::ModuleOp>();
    if (!module) {
      return op.emitError("failed to get parent ModuleOp");
    }
    mlir::Location const loc = op.getLoc();
    mlir::LLVM::LLVMStructType const anyTy =
        tvm_ffi::TVMFFICABIType::getLLVMType(rewriter.getContext());
    mlir::LLVM::LLVMPointerType const ptrTy =
        mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    mlir::Value const one =
        mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), 1);
    mlir::Value const sourceSlot =
        mlir::LLVM::AllocaOp::create(rewriter, loc, ptrTy, anyTy, one);
    mlir::LLVM::StoreOp::create(rewriter, loc, adaptor.getTensor(), sourceSlot);
    mlir::FailureOr<mlir::Value> resultSlot =
        conversion::utils::callTVMFFIGlobalFunction(
            rewriter, loc, module, "trident.runtime.tensor_clone",
            {sourceSlot});
    if (mlir::failed(resultSlot)) {
      return op.emitError("failed to call TVM FFI tensor clone helper");
    }
    rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(op, anyTy,
                                                    resultSlot.value());
    return mlir::success();
  }
};

class ConvertTensorCopyOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::TensorCopyOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::TensorCopyOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::ModuleOp module = op->getParentOfType<mlir::ModuleOp>();
    if (!module) {
      return op.emitError("failed to get parent ModuleOp");
    }
    mlir::Location const loc = op.getLoc();
    mlir::LLVM::LLVMStructType const anyTy =
        tvm_ffi::TVMFFICABIType::getLLVMType(rewriter.getContext());
    mlir::LLVM::LLVMPointerType const ptrTy =
        mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    mlir::Value const one =
        mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), 1);
    mlir::Value const destinationSlot =
        mlir::LLVM::AllocaOp::create(rewriter, loc, ptrTy, anyTy, one);
    mlir::Value const sourceSlot =
        mlir::LLVM::AllocaOp::create(rewriter, loc, ptrTy, anyTy, one);
    mlir::LLVM::StoreOp::create(rewriter, loc, adaptor.getDestination(),
                                destinationSlot);
    mlir::LLVM::StoreOp::create(rewriter, loc, adaptor.getSource(), sourceSlot);
    if (mlir::failed(conversion::utils::callTVMFFIGlobalFunction(
            rewriter, loc, module, "trident.runtime.tensor_copy_",
            {destinationSlot, sourceSlot}))) {
      return op.emitError("failed to call TVM FFI tensor copy helper");
    }
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

class ConvertTensorLiteralOp final
    : public mlir::OpConversionPattern<tvm_ffi::abi::TensorLiteralOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::TensorLiteralOp op,
                  tvm_ffi::abi::TensorLiteralOpAdaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::DenseElementsAttr const dense =
        mlir::cast<mlir::DenseElementsAttr>(op.getValue());
    mlir::RankedTensorType const denseType =
        mlir::cast<mlir::RankedTensorType>(dense.getType());
    mlir::Location loc = op.getLoc();
    mlir::ModuleOp module = op->getParentOfType<mlir::ModuleOp>();
    mlir::MLIRContext *context = rewriter.getContext();
    mlir::LLVM::LLVMPointerType ptrType =
        mlir::LLVM::LLVMPointerType::get(context);
    mlir::IntegerType const i8Type = rewriter.getI8Type();
    mlir::IntegerType i32Type = rewriter.getI32Type();
    mlir::IntegerType const i64Type = rewriter.getI64Type();

    int64_t elementBits;
    int32_t dtypeCode;
    if (mlir::FloatType floatType =
            mlir::dyn_cast<mlir::FloatType>(denseType.getElementType())) {
      elementBits = floatType.getWidth();
      dtypeCode = kDLFloat;
    } else if (mlir::IntegerType const integerType =
                   mlir::dyn_cast<mlir::IntegerType>(
                       denseType.getElementType())) {
      elementBits =
          integerType.isSignlessInteger(1) ? 8 : integerType.getWidth();
      dtypeCode = integerType.isSignlessInteger(1)
                      ? kDLBool
                      : (integerType.isUnsignedInteger() ? kDLUInt : kDLInt);
    } else {
      return op.emitError("unsupported literal element type");
    }

    mlir::Value const dtypeArgument =
        tvm_ffi::abi::DTypeType::build(rewriter, loc, dtypeCode, elementBits);
    mlir::FailureOr<mlir::Value> dtypeResult =
        conversion::utils::callTVMFFIGlobalFunction(
            rewriter, loc, module, "trident.runtime.tvm_ffi_to_torch_type",
            {dtypeArgument});
    if (mlir::failed(dtypeResult)) {
      return op.emitError("failed to call TVM FFI dtype conversion helper");
    }
    mlir::Value const dtypePayload =
        tvm_ffi::TVMFFIABIType::load(rewriter, loc, dtypeResult.value());
    mlir::Value const dtype =
        mlir::LLVM::TruncOp::create(rewriter, loc, i32Type, dtypePayload);
    llvm::ArrayRef<int64_t> const shape = denseType.getShape();
    mlir::Value const rank = mlir::LLVM::ConstantOp::create(
        rewriter, loc, i64Type, static_cast<int64_t>(shape.size()));
    mlir::Value const shapeCount = mlir::LLVM::ConstantOp::create(
        rewriter, loc, i64Type, static_cast<int64_t>(shape.size()));
    mlir::Value const sizes = mlir::LLVM::AllocaOp::create(
        rewriter, loc, ptrType, i64Type, shapeCount);
    mlir::Value const strides = mlir::LLVM::AllocaOp::create(
        rewriter, loc, ptrType, i64Type, shapeCount);
    int64_t stride = 1;
    for (int64_t index = static_cast<int64_t>(shape.size()) - 1; index >= 0;
         --index) {
      mlir::Value const sizeSlot = mlir::LLVM::GEPOp::create(
          rewriter, loc, ptrType, i64Type, sizes,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<int32_t>(index)});
      mlir::Value const strideSlot = mlir::LLVM::GEPOp::create(
          rewriter, loc, ptrType, i64Type, strides,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<int32_t>(index)});
      mlir::LLVM::StoreOp::create(
          rewriter, loc,
          mlir::LLVM::ConstantOp::create(rewriter, loc, i64Type, shape[index]),
          sizeSlot);
      mlir::LLVM::StoreOp::create(
          rewriter, loc,
          mlir::LLVM::ConstantOp::create(rewriter, loc, i64Type, stride),
          strideSlot);
      stride *= shape[index];
    }

    mlir::Type storageType = denseType.getElementType();
    if (mlir::IntegerType const integerType =
            mlir::dyn_cast<mlir::IntegerType>(storageType);
        integerType && integerType.isSignlessInteger(1)) {
      storageType = i8Type;
    }
    mlir::Value const elementCount = mlir::LLVM::ConstantOp::create(
        rewriter, loc, i64Type, dense.getNumElements());
    mlir::Value data = mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType,
                                                    storageType, elementCount);
    auto storeElement = [&](int64_t index, mlir::Attribute value) {
      mlir::Value const slot = mlir::LLVM::GEPOp::create(
          rewriter, loc, ptrType, storageType, data,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<int32_t>(index)});
      mlir::LLVM::StoreOp::create(
          rewriter, loc,
          mlir::LLVM::ConstantOp::create(rewriter, loc, storageType, value),
          slot);
    };
    if (mlir::isa<mlir::FloatType>(storageType)) {
      for (auto [index, value] :
           llvm::enumerate(dense.getValues<llvm::APFloat>())) {
        storeElement(static_cast<int64_t>(index),
                     mlir::FloatAttr::get(storageType, value));
      }
    } else {
      for (auto [index, value] :
           llvm::enumerate(dense.getValues<llvm::APInt>())) {
        if (mlir::cast<mlir::IntegerType>(denseType.getElementType())
                .isSignlessInteger(1)) {
          value = llvm::APInt(8, value.getBoolValue());
        }
        storeElement(static_cast<int64_t>(index),
                     mlir::IntegerAttr::get(storageType, value));
      }
    }

    auto convertDevice =
        [&](int32_t deviceType) -> mlir::FailureOr<mlir::Value> {
      mlir::Value const argument = tvm_ffi::abi::IntType::build(
          rewriter, loc,
          mlir::LLVM::ConstantOp::create(rewriter, loc, i32Type, deviceType));
      mlir::FailureOr<mlir::Value> result =
          conversion::utils::callTVMFFIGlobalFunction(
              rewriter, loc, module,
              "trident.runtime.tvm_ffi_device_to_torch_device_type",
              {argument});
      if (mlir::failed(result)) {
        return mlir::failure();
      }
      mlir::Value const deviceTypePayload =
          tvm_ffi::TVMFFIABIType::load(rewriter, loc, result.value());
      return mlir::LLVM::TruncOp::create(rewriter, loc, i32Type,
                                         deviceTypePayload)
          .getResult();
    };
    mlir::Value const one =
        mlir::LLVM::ConstantOp::create(rewriter, loc, i64Type, 1);
    mlir::Value const zeroI32 =
        mlir::LLVM::ConstantOp::create(rewriter, loc, i32Type, 0);
    mlir::Value const zeroI64 =
        mlir::LLVM::ConstantOp::create(rewriter, loc, i64Type, 0);
    mlir::Value const deviceIndexSlot =
        mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, i32Type, one);
    mlir::LLVM::CallOp::create(
        rewriter, loc,
        TRIDENT_CHECK_FAILURE(
            conversion::utils::getOrCreateAOTITorchGetCurrentDeviceIndex(
                module)),
        deviceIndexSlot);
    mlir::Value const deviceIndex =
        mlir::LLVM::LoadOp::create(rewriter, loc, i32Type, deviceIndexSlot);
    mlir::Value const cpuOutput =
        mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, ptrType, one);
    mlir::LLVM::CallOp::create(
        rewriter, loc,
        TRIDENT_CHECK_FAILURE(
            conversion::utils::getOrCreateAOTITorchCreateTensorFromBlob(
                module)),
        mlir::ValueRange{data, rank, sizes, strides, zeroI64, dtype,
                         TRIDENT_CHECK_FAILURE(convertDevice(kDLCPU)), zeroI32,
                         cpuOutput});
    mlir::Value const cpuTensor =
        mlir::LLVM::LoadOp::create(rewriter, loc, ptrType, cpuOutput);
    mlir::Value const cudaOutput =
        mlir::LLVM::AllocaOp::create(rewriter, loc, ptrType, ptrType, one);
    mlir::LLVM::CallOp::create(
        rewriter, loc,
        TRIDENT_CHECK_FAILURE(
            conversion::utils::getOrCreateAOTITorchEmptyStrided(module)),
        mlir::ValueRange{rank, sizes, strides, dtype,
                         TRIDENT_CHECK_FAILURE(convertDevice(kDLCUDA)),
                         deviceIndex, cudaOutput});
    mlir::Value const tensor =
        mlir::LLVM::LoadOp::create(rewriter, loc, ptrType, cudaOutput);
    mlir::LLVM::CallOp::create(
        rewriter, loc,
        TRIDENT_CHECK_FAILURE(
            conversion::utils::getOrCreateAOTITorchCopy_(module)),
        mlir::ValueRange{tensor, cpuTensor, zeroI32});
    mlir::LLVM::CallOp::create(
        rewriter, loc,
        TRIDENT_CHECK_FAILURE(
            conversion::utils::getOrCreateAOTITorchDeleteTensorObject(module)),
        cpuTensor);

    mlir::Value const tensorArgument =
        tvm_ffi::abi::IntType::build(rewriter, loc, 0);
    mlir::Value const opaquePtrTypeIndex = mlir::LLVM::ConstantOp::create(
        rewriter, loc, i32Type, kTVMFFIOpaquePtr);
    mlir::LLVM::StoreOp::create(
        rewriter, loc, opaquePtrTypeIndex,
        mlir::LLVM::GEPOp::create(rewriter, loc, ptrType,
                                  tvm_ffi::TVMFFICABIType::getLLVMType(context),
                                  tensorArgument,
                                  llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 0}));
    mlir::Value const opaquePtrPayload =
        mlir::LLVM::PtrToIntOp::create(rewriter, loc, i64Type, tensor);
    mlir::LLVM::StoreOp::create(
        rewriter, loc, opaquePtrPayload,
        mlir::LLVM::GEPOp::create(rewriter, loc, ptrType,
                                  tvm_ffi::TVMFFICABIType::getLLVMType(context),
                                  tensorArgument,
                                  llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 2}));
    mlir::FailureOr<mlir::Value> result =
        conversion::utils::callTVMFFIGlobalFunction(
            rewriter, loc, module, "trident.runtime.tensor_to_tvm_ffi_object",
            {tensorArgument});
    if (mlir::failed(result)) {
      return op.emitError("failed to call TVM FFI tensor conversion helper");
    }
    rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(
        op, tvm_ffi::TVMFFICABIType::getLLVMType(context), result.value());
    return mlir::success();
  }
};

class ConvertToOp final : public mlir::OpConversionPattern<tvm_ffi::abi::ToOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(tvm_ffi::abi::ToOp op, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    mlir::Location const loc = op.getLoc();
    mlir::Value value = adaptor.getValue();
    mlir::Type const resultType = op.getResult().getType();
    mlir::IntegerType const i64Ty = rewriter.getI64Type();
    int32_t typeIndex;
    if (mlir::isa<tvm_ffi::abi::BoolType>(resultType)) {
      value = mlir::LLVM::ZExtOp::create(rewriter, loc, i64Ty, value);
      typeIndex = tvm_ffi::abi::BoolType::getTypeIndex();
    } else if (mlir::isa<tvm_ffi::abi::FloatType>(resultType)) {
      value = mlir::LLVM::BitcastOp::create(rewriter, loc, i64Ty, value);
      typeIndex = tvm_ffi::abi::FloatType::getTypeIndex();
    } else if (mlir::isa<tvm_ffi::abi::IntType>(resultType) &&
               value.getType().isSignlessInteger(64)) {
      typeIndex = tvm_ffi::abi::IntType::getTypeIndex();
    } else {
      return mlir::failure();
    }
    rewriter.replaceOp(op, createConstantABI(rewriter, loc, typeIndex, value));
    return mlir::success();
  }
};

struct TVMFFIABIToLLVMDialectInterface final
    : public mlir::ConvertToLLVMPatternInterface {
  explicit TVMFFIABIToLLVMDialectInterface(mlir::Dialect *dialect)
      : ConvertToLLVMPatternInterface(dialect) {}

  void populateConvertToLLVMConversionPatterns(
      mlir::ConversionTarget &target, mlir::LLVMTypeConverter &typeConverter,
      mlir::RewritePatternSet &patterns) const final {
    populateTVMFFIABIToLLVMConversionPatterns(target, typeConverter, patterns);
  }
};

} // namespace

void populateTVMFFIABIToLLVMConversionPatterns(
    mlir::ConversionTarget &target, mlir::LLVMTypeConverter &typeConverter,
    mlir::RewritePatternSet &patterns) {
  typeConverter.addConversion([](mlir::Type type) -> std::optional<mlir::Type> {
    return llvm::TypeSwitch<mlir::Type, std::optional<mlir::Type>>(type)
        .Case<tvm_ffi::abi::PackArgumentsType>(
            [](tvm_ffi::abi::PackArgumentsType type)
                -> std::optional<mlir::Type> {
              return mlir::LLVM::LLVMStructType::getLiteral(
                  type.getContext(),
                  {mlir::LLVM::LLVMPointerType::get(type.getContext()),
                   mlir::IntegerType::get(type.getContext(), 32)});
            })
        .Case<dlpack::DLTensorType>(
            [](dlpack::DLTensorType type) -> std::optional<mlir::Type> {
              return dlpack::DLTensorType::getLLVMType(type.getContext());
            })
        .Case<tvm_ffi::abi::FunctionType, tvm_ffi::abi::ObjectType,
              tvm_ffi::abi::RouteMapRefType>(
            [](mlir::Type type) -> std::optional<mlir::Type> {
              return mlir::LLVM::LLVMPointerType::get(type.getContext());
            })
        .Case<tvm_ffi::TVMFFICOpaqueABIType>(
            [](tvm_ffi::TVMFFICOpaqueABIType) -> std::optional<mlir::Type> {
              return std::nullopt;
            })
        .Case<tvm_ffi::TVMFFICABIType>(
            [](tvm_ffi::TVMFFICABIType type) -> std::optional<mlir::Type> {
              return tvm_ffi::TVMFFICABIType::getLLVMType(type.getContext());
            })
        .Default([](mlir::Type) -> std::optional<mlir::Type> {
          return std::nullopt;
        });
  });
  mlir::registerConversionPDLFunctions(patterns);
  populateGeneratedPDLLPatterns(patterns,
                                mlir::PDLConversionConfig(&typeConverter));
  patterns.add<
      ConvertAsOp, ConvertConstantDTypeOp, ConvertConstantDeviceOp,
      ConvertConstantRawStrOp, ConvertEqOp, ConvertExceptionOp,
      ConvertFunctionCallOp, ConvertFunctionGetGlobalOp, ConvertGetOp,
      ConvertIsaOp, ConvertPackGetOp, ConvertPackSizeOp,
      ConvertFunctionRouteGetOp, ConvertRouteClearOp, ConvertLoadKernelEntryOp,
      ConvertRecordRouteOp<tvm_ffi::abi::RouteInstallRecordOp>,
      ConvertRecordRouteOp<tvm_ffi::abi::RouteLookupOp>, ConvertRouteReleaseOp,
      ConvertDynamicLaunchOp<tvm_ffi::abi::DynamicNativeKernelLaunchOp>,
      ConvertDynamicLaunchOp<tvm_ffi::abi::DynamicIndexedNativeKernelLaunchOp>,
      ConvertRefOp<tvm_ffi::abi::ObjectDecRefOp,
                   &conversion::utils::getOrCreateTVMFFIObjectDecRef>,
      ConvertRefOp<tvm_ffi::abi::ObjectIncRefOp,
                   &conversion::utils::getOrCreateTVMFFIObjectIncRef>,
      ConvertTVMFFIDowncastOp, ConvertTVMFFIUpcastOp, ConvertTensorCloneOp,
      ConvertTensorCopyOp, ConvertTensorLiteralOp, ConvertToOp>(
      typeConverter, patterns.getContext());
  target.addIllegalDialect<tvm_ffi::abi::TVMFFIABIDialect>();
}

void registerConvertTVMFFIABIToLLVMInterface(mlir::DialectRegistry &registry) {
  registry.addExtension(
      +[](mlir::MLIRContext *, tvm_ffi::abi::TVMFFIABIDialect *dialect) {
        dialect->addInterfaces<TVMFFIABIToLLVMDialectInterface>();
      });
}

} // namespace trident::conversion
