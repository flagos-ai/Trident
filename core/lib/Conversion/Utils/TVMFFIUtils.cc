//===----------------------------------------------------------------------===//
//
// Part of the Trident project, under the MIT License.

// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "trident/core/Conversion/Utils/TVMFFIUtils.h"
#include "trident/core/Conversion/Utils/StdLibCAPIDescriptors.h"
#include "trident/core/Conversion/Utils/TVMFFICAPIDescriptors.h"
#include "trident/core/Dialect/TVMFFI/Support/TVMFFITypes.h"
#include <cstddef>
#include <cstdint>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/STLFunctionalExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Support/FormatVariadic.h>
#include <mlir/Dialect/LLVMIR/LLVMAttrs.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/LLVMIR/LLVMTypes.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/Block.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Types.h>
#include <mlir/IR/Value.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>
#include <string>
#include <tuple>

namespace trident::conversion::utils {

/// Get or create the module-level global caching the handle of \p funcName.
static mlir::FailureOr<mlir::LLVM::GlobalOp>
getOrCreateTVMFFIGlobalHandle(mlir::ModuleOp moduleOp,
                              llvm::StringRef funcName) {
  mlir::MLIRContext *ctx = moduleOp.getContext();
  mlir::Type const ptrTy = mlir::LLVM::LLVMPointerType::get(ctx);
  std::string const globalName =
      llvm::formatv("__trident_tvm_ffi_handle_{0}", funcName);

  if (mlir::LLVM::GlobalOp existing =
          moduleOp.lookupSymbol<mlir::LLVM::GlobalOp>(globalName)) {
    if (existing.getGlobalType() != ptrTy) {
      return existing.emitError("cached TVM FFI handle has incompatible type");
    }
    return existing;
  }

  mlir::OpBuilder builder(ctx);
  builder.setInsertionPointToStart(moduleOp.getBody());
  return mlir::LLVM::GlobalOp::create(builder, moduleOp.getLoc(), ptrTy,
                                      /*isConstant=*/false,
                                      mlir::LLVM::Linkage::Internal, globalName,
                                      mlir::LLVM::ZeroAttr::get(ctx));
}

/// Get or create a `void ()` module-level function whose body is emitted by
/// \p buildBody. \p description names the function in diagnostics.
static mlir::FailureOr<mlir::LLVM::LLVMFuncOp> getOrCreateTVMFFIHandleLifecycle(
    mlir::ModuleOp moduleOp, llvm::StringRef prefix, llvm::StringRef funcName,
    llvm::function_ref<mlir::LogicalResult(mlir::OpBuilder &, mlir::Location)>
        buildBody,
    llvm::StringRef description) {
  mlir::MLIRContext *ctx = moduleOp.getContext();
  mlir::Location const loc = moduleOp.getLoc();
  mlir::LLVM::LLVMFunctionType const functionType =
      mlir::LLVM::LLVMFunctionType::get(mlir::LLVM::LLVMVoidType::get(ctx), {});
  std::string const symbolName = llvm::formatv("{0}{1}", prefix, funcName);

  if (mlir::LLVM::LLVMFuncOp existing =
          moduleOp.lookupSymbol<mlir::LLVM::LLVMFuncOp>(symbolName)) {
    if (existing.getFunctionType() != functionType) {
      return existing.emitError() << "cached TVM FFI handle " << description
                                  << " has incompatible type";
    }
    return existing;
  }

  mlir::OpBuilder builder(ctx);
  builder.setInsertionPointToEnd(moduleOp.getBody());
  mlir::LLVM::LLVMFuncOp function = mlir::LLVM::LLVMFuncOp::create(
      builder, loc, symbolName, functionType, mlir::LLVM::Linkage::Internal);
  builder.setInsertionPointToStart(function.addEntryBlock(builder));
  if (mlir::failed(buildBody(builder, loc))) {
    function.erase();
    return mlir::failure();
  }
  mlir::LLVM::ReturnOp::create(builder, loc, mlir::ValueRange{});
  return function;
}

/// Resolve \p funcName once at load time and cache the handle and the lookup
/// status in module-level storage.
static mlir::LogicalResult
buildTVMFFIHandleCtorBody(mlir::OpBuilder &builder, mlir::Location loc,
                          mlir::ModuleOp moduleOp, llvm::StringRef funcName,
                          mlir::LLVM::GlobalOp handleGlobal) {
  mlir::MLIRContext *ctx = moduleOp.getContext();
  mlir::IntegerType const i64Ty = mlir::IntegerType::get(ctx, 64);
  mlir::LLVM::LLVMPointerType const ptrTy =
      mlir::LLVM::LLVMPointerType::get(ctx);
  mlir::LLVM::LLVMStructType const byteArrayTy =
      mlir::LLVM::LLVMStructType::getLiteral(ctx, {ptrTy, i64Ty});

  mlir::FailureOr<mlir::LLVM::LLVMFuncOp> getGlobal =
      getOrCreateTVMFFIFunctionGetGlobal(moduleOp);
  if (mlir::failed(getGlobal)) {
    return mlir::failure();
  }

  mlir::Value const namePtr = getString(builder, loc, funcName);
  mlir::Value const one =
      mlir::LLVM::ConstantOp::create(builder, loc, i64Ty, 1);
  mlir::Value const nameSlot =
      mlir::LLVM::AllocaOp::create(builder, loc, ptrTy, byteArrayTy, one);
  mlir::LLVM::StoreOp::create(
      builder, loc, namePtr,
      mlir::LLVM::GEPOp::create(builder, loc, ptrTy, byteArrayTy, nameSlot,
                                llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 0}));
  mlir::LLVM::StoreOp::create(
      builder, loc,
      mlir::LLVM::ConstantOp::create(builder, loc, i64Ty,
                                     static_cast<int64_t>(funcName.size())),
      mlir::LLVM::GEPOp::create(builder, loc, ptrTy, byteArrayTy, nameSlot,
                                llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 1}));

  mlir::Value const funcSlot =
      mlir::LLVM::AllocaOp::create(builder, loc, ptrTy, ptrTy, one);
  mlir::LLVM::StoreOp::create(
      builder, loc, mlir::LLVM::ZeroOp::create(builder, loc, ptrTy), funcSlot);
  mlir::LLVM::CallOp::create(builder, loc, getGlobal.value(),
                             {nameSlot, funcSlot});
  mlir::LLVM::StoreOp::create(
      builder, loc, mlir::LLVM::LoadOp::create(builder, loc, ptrTy, funcSlot),
      mlir::LLVM::AddressOfOp::create(builder, loc, handleGlobal));
  return mlir::success();
}

/// Release the cached handle at unload time.
static mlir::LogicalResult
buildTVMFFIHandleDtorBody(mlir::OpBuilder &builder, mlir::Location loc,
                          mlir::ModuleOp moduleOp,
                          mlir::LLVM::GlobalOp handleGlobal) {
  mlir::LLVM::LLVMPointerType const ptrTy =
      mlir::LLVM::LLVMPointerType::get(moduleOp.getContext());

  mlir::FailureOr<mlir::LLVM::LLVMFuncOp> decRef =
      getOrCreateTVMFFIObjectDecRef(moduleOp);
  if (mlir::failed(decRef)) {
    return mlir::failure();
  }
  mlir::Value const handle = mlir::LLVM::LoadOp::create(
      builder, loc, ptrTy,
      mlir::LLVM::AddressOfOp::create(builder, loc, handleGlobal));
  mlir::LLVM::CallOp::create(builder, loc, decRef.value(), {handle});
  return mlir::success();
}

/// Add \p ctor to the module's `llvm.mlir.global_ctors`, unless already listed.
static void registerGlobalCtor(mlir::ModuleOp moduleOp,
                               mlir::LLVM::LLVMFuncOp ctor) {
  for (mlir::LLVM::GlobalCtorsOp list :
       moduleOp.getOps<mlir::LLVM::GlobalCtorsOp>()) {
    if (llvm::any_of(list.getCtors(), [&](mlir::Attribute attr) {
          auto symbol = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(attr);
          return symbol && symbol.getValue() == ctor.getSymName();
        })) {
      return;
    }
  }

  mlir::OpBuilder builder(moduleOp.getContext());
  builder.setInsertionPointToEnd(moduleOp.getBody());
  // Constructors run in ascending priority order, so the maximum resolves
  // handles last on load.
  mlir::LLVM::GlobalCtorsOp::create(
      builder, moduleOp.getLoc(),
      builder.getArrayAttr({mlir::FlatSymbolRefAttr::get(moduleOp.getContext(),
                                                         ctor.getSymName())}),
      builder.getArrayAttr({builder.getI32IntegerAttr(65535)}),
      builder.getArrayAttr({mlir::LLVM::ZeroAttr::get(moduleOp.getContext())}));
}

/// Add \p dtor to the module's `llvm.mlir.global_dtors`, unless already listed.
static void registerGlobalDtor(mlir::ModuleOp moduleOp,
                               mlir::LLVM::LLVMFuncOp dtor) {
  for (mlir::LLVM::GlobalDtorsOp list :
       moduleOp.getOps<mlir::LLVM::GlobalDtorsOp>()) {
    if (llvm::any_of(list.getDtors(), [&](mlir::Attribute attr) {
          auto symbol = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(attr);
          return symbol && symbol.getValue() == dtor.getSymName();
        })) {
      return;
    }
  }

  mlir::OpBuilder builder(moduleOp.getContext());
  builder.setInsertionPointToEnd(moduleOp.getBody());
  // Destructors run in descending priority order, so the maximum releases
  // handles first on unload.
  mlir::LLVM::GlobalDtorsOp::create(
      builder, moduleOp.getLoc(),
      builder.getArrayAttr({mlir::FlatSymbolRefAttr::get(moduleOp.getContext(),
                                                         dtor.getSymName())}),
      builder.getArrayAttr({builder.getI32IntegerAttr(65535)}),
      builder.getArrayAttr({mlir::LLVM::ZeroAttr::get(moduleOp.getContext())}));
}

// Preserve ordinary site IDs verbatim. The dot reserves a disjoint namespace
// for hex-encoded sites, so punctuation cannot alias another site's state.
static std::string sanitizeRouteMapSite(llvm::StringRef site) {
  if (llvm::all_of(site, [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
      }))
    return site.str();
  std::string result = "encoded.";
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char c : site) {
    result += hex[c >> 4];
    result += hex[c & 15];
  }
  return result;
}

mlir::FailureOr<mlir::Value> loadModuleRouteMap(mlir::OpBuilder &builder,
                                                mlir::Location loc,
                                                mlir::ModuleOp moduleOp,
                                                llvm::StringRef site) {
  auto *ctx = moduleOp.getContext();
  auto ptrTy = mlir::LLVM::LLVMPointerType::get(ctx);
  std::string name = sanitizeRouteMapSite(site);
  std::string globalName = "__trident_route_map_" + name;
  auto global = moduleOp.lookupSymbol<mlir::LLVM::GlobalOp>(globalName);
  if (global && global.getGlobalType() != ptrTy)
    return global.emitError("route map global has incompatible type");
  if (!global) {
    mlir::OpBuilder globalBuilder(ctx);
    globalBuilder.setInsertionPointToStart(moduleOp.getBody());
    global = mlir::LLVM::GlobalOp::create(
        globalBuilder, moduleOp.getLoc(), ptrTy, false,
        mlir::LLVM::Linkage::Internal, globalName,
        mlir::LLVM::ZeroAttr::get(ctx));
  }
  auto create =
      getOrCreateCAPI<void *(*)()>(moduleOp, "trident_route_map_create");
  auto destroy =
      getOrCreateCAPI<void (*)(void *)>(moduleOp, "trident_route_map_destroy");
  if (mlir::failed(create) || mlir::failed(destroy))
    return mlir::failure();
  auto ctor = getOrCreateTVMFFIHandleLifecycle(
      moduleOp, "__trident_route_map_ctor_", name,
      [&](mlir::OpBuilder &b, mlir::Location l) {
        auto ptr = mlir::LLVM::CallOp::create(b, l, *create, mlir::ValueRange{})
                       .getResult();
        auto slot = mlir::LLVM::AddressOfOp::create(b, l, global);
        mlir::LLVM::StoreOp::create(b, l, ptr, slot);
        return mlir::success();
      },
      "route map constructor");
  if (mlir::failed(ctor))
    return mlir::failure();
  auto dtor = getOrCreateTVMFFIHandleLifecycle(
      moduleOp, "__trident_route_map_dtor_", name,
      [&](mlir::OpBuilder &b, mlir::Location l) {
        auto slot = mlir::LLVM::AddressOfOp::create(b, l, global);
        auto ptr = mlir::LLVM::LoadOp::create(b, l, ptrTy, slot);
        mlir::LLVM::StoreOp::create(
            b, l, mlir::LLVM::ZeroOp::create(b, l, ptrTy), slot);
        mlir::LLVM::CallOp::create(b, l, *destroy, mlir::ValueRange{ptr});
        return mlir::success();
      },
      "route map destructor");
  if (mlir::failed(dtor))
    return mlir::failure();
  registerGlobalCtor(moduleOp, *ctor);
  registerGlobalDtor(moduleOp, *dtor);
  auto getterTy = mlir::LLVM::LLVMFunctionType::get(ptrTy, {});
  std::string getterName = "__trident_get_routes_" + name;
  auto getter = moduleOp.lookupSymbol<mlir::LLVM::LLVMFuncOp>(getterName);
  if (getter && getter.getFunctionType() != getterTy)
    return getter.emitError("route map getter has incompatible type");
  if (!getter) {
    mlir::OpBuilder b(ctx);
    b.setInsertionPointToEnd(moduleOp.getBody());
    getter =
        mlir::LLVM::LLVMFuncOp::create(b, moduleOp.getLoc(), getterName,
                                       getterTy, mlir::LLVM::Linkage::External);
    b.setInsertionPointToStart(getter.addEntryBlock(b));
    auto slot = mlir::LLVM::AddressOfOp::create(b, loc, global);
    auto ptr = mlir::LLVM::LoadOp::create(b, loc, ptrTy, slot);
    mlir::LLVM::ReturnOp::create(b, loc, mlir::ValueRange{ptr});
  }
  auto slot = mlir::LLVM::AddressOfOp::create(builder, loc, global);
  return mlir::LLVM::LoadOp::create(builder, loc, ptrTy, slot).getResult();
}

std::string sanitizeFunctionRouteSite(llvm::StringRef site) {
  return sanitizeRouteMapSite(site);
}

mlir::FailureOr<mlir::Value> loadModuleFunctionRoute(mlir::OpBuilder &builder,
                                                     mlir::Location loc,
                                                     mlir::ModuleOp moduleOp,
                                                     llvm::StringRef site) {
  auto *ctx = moduleOp.getContext();
  auto ptrTy = mlir::LLVM::LLVMPointerType::get(ctx);
  std::string name = sanitizeFunctionRouteSite(site);
  std::string globalName = "__trident_function_route_" + name;
  auto global = moduleOp.lookupSymbol<mlir::LLVM::GlobalOp>(globalName);
  if (global && global.getGlobalType() != ptrTy)
    return global.emitError("function route global has incompatible type");
  if (!global) {
    mlir::OpBuilder globalBuilder(ctx);
    globalBuilder.setInsertionPointToStart(moduleOp.getBody());
    global = mlir::LLVM::GlobalOp::create(
        globalBuilder, moduleOp.getLoc(), ptrTy, false,
        mlir::LLVM::Linkage::Internal, globalName,
        mlir::LLVM::ZeroAttr::get(ctx));
  }
  auto create = getOrCreateCAPI<void *(*)()>(moduleOp, "trident_route_create");
  auto destroy =
      getOrCreateCAPI<void (*)(void *)>(moduleOp, "trident_route_destroy");
  if (mlir::failed(create) || mlir::failed(destroy))
    return mlir::failure();
  auto ctor = getOrCreateTVMFFIHandleLifecycle(
      moduleOp, "__trident_function_route_ctor_", name,
      [&](mlir::OpBuilder &b, mlir::Location l) {
        auto ptr = mlir::LLVM::CallOp::create(b, l, *create, mlir::ValueRange{})
                       .getResult();
        auto slot = mlir::LLVM::AddressOfOp::create(b, l, global);
        mlir::LLVM::StoreOp::create(b, l, ptr, slot);
        return mlir::success();
      },
      "function route constructor");
  if (mlir::failed(ctor))
    return mlir::failure();
  auto dtor = getOrCreateTVMFFIHandleLifecycle(
      moduleOp, "__trident_function_route_dtor_", name,
      [&](mlir::OpBuilder &b, mlir::Location l) {
        auto slot = mlir::LLVM::AddressOfOp::create(b, l, global);
        auto ptr = mlir::LLVM::LoadOp::create(b, l, ptrTy, slot);
        mlir::LLVM::StoreOp::create(
            b, l, mlir::LLVM::ZeroOp::create(b, l, ptrTy), slot);
        mlir::LLVM::CallOp::create(b, l, *destroy, mlir::ValueRange{ptr});
        return mlir::success();
      },
      "function route destructor");
  if (mlir::failed(dtor))
    return mlir::failure();
  registerGlobalCtor(moduleOp, *ctor);
  registerGlobalDtor(moduleOp, *dtor);
  auto slot = mlir::LLVM::AddressOfOp::create(builder, loc, global);
  return mlir::LLVM::LoadOp::create(builder, loc, ptrTy, slot).getResult();
}

/// Resolve \p funcName into the module-level cache and load the handle it
/// holds. The module owns that reference for its whole lifetime, so the
/// returned handle is borrowed.
static mlir::FailureOr<mlir::Value>
loadCachedTVMFFIGlobalHandle(mlir::OpBuilder &builder, mlir::Location loc,
                             mlir::ModuleOp moduleOp,
                             llvm::StringRef funcName) {
  mlir::FailureOr<mlir::LLVM::GlobalOp> handleGlobal =
      getOrCreateTVMFFIGlobalHandle(moduleOp, funcName);
  if (mlir::failed(handleGlobal)) {
    return mlir::failure();
  }

  mlir::FailureOr<mlir::LLVM::LLVMFuncOp> ctor =
      getOrCreateTVMFFIHandleLifecycle(
          moduleOp, "__trident_tvm_ffi_ctor_", funcName,
          [&](mlir::OpBuilder &bodyBuilder,
              mlir::Location bodyLoc) -> mlir::LogicalResult {
            return buildTVMFFIHandleCtorBody(bodyBuilder, bodyLoc, moduleOp,
                                             funcName, handleGlobal.value());
          },
          "constructor");
  if (mlir::failed(ctor)) {
    return mlir::failure();
  }
  mlir::FailureOr<mlir::LLVM::LLVMFuncOp> dtor =
      getOrCreateTVMFFIHandleLifecycle(
          moduleOp, "__trident_tvm_ffi_dtor_", funcName,
          [&](mlir::OpBuilder &bodyBuilder,
              mlir::Location bodyLoc) -> mlir::LogicalResult {
            return buildTVMFFIHandleDtorBody(bodyBuilder, bodyLoc, moduleOp,
                                             handleGlobal.value());
          },
          "destructor");
  if (mlir::failed(dtor)) {
    return mlir::failure();
  }
  registerGlobalCtor(moduleOp, ctor.value());
  registerGlobalDtor(moduleOp, dtor.value());

  return mlir::LLVM::LoadOp::create(
             builder, loc,
             mlir::LLVM::LLVMPointerType::get(moduleOp.getContext()),
             mlir::LLVM::AddressOfOp::create(builder, loc,
                                             handleGlobal.value()))
      .getResult();
}

mlir::FailureOr<mlir::Value>
callTVMFFIGlobalFunction(mlir::OpBuilder &builder, mlir::Location loc,
                         mlir::ModuleOp moduleOp, llvm::StringRef funcName,
                         llvm::ArrayRef<mlir::Value> args) {
  mlir::MLIRContext *ctx = builder.getContext();
  mlir::IntegerType const i32Ty = mlir::IntegerType::get(ctx, 32);
  mlir::IntegerType const i64Ty = mlir::IntegerType::get(ctx, 64);
  mlir::LLVM::LLVMPointerType const ptrTy =
      mlir::LLVM::LLVMPointerType::get(ctx);
  mlir::LLVM::LLVMStructType const anyTy =
      tvm_ffi::TVMFFICABIType::getLLVMType(ctx);
  const size_t numArgsCount = args.size();

  // Allocate contiguous args array and copy each pre-built slot.
  mlir::Value const argsArray = mlir::LLVM::AllocaOp::create(
      builder, loc, ptrTy, anyTy,
      mlir::LLVM::ConstantOp::create(builder, loc, i64Ty,
                                     static_cast<int64_t>(numArgsCount)));
  for (auto [i, arg] : llvm::enumerate(args)) {
    mlir::Value const dst = mlir::LLVM::GEPOp::create(
        builder, loc, ptrTy, anyTy, argsArray,
        llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<int32_t>(i)});
    mlir::Value const loaded =
        mlir::LLVM::LoadOp::create(builder, loc, anyTy, arg);
    mlir::LLVM::StoreOp::create(builder, loc, loaded, dst);
  }

  mlir::Value const numArgs = mlir::LLVM::ConstantOp::create(
      builder, loc, i32Ty, static_cast<int64_t>(numArgsCount));
  return callTVMFFIGlobalFunction(builder, loc, moduleOp, funcName, argsArray,
                                  numArgs);
}

mlir::FailureOr<std::tuple<mlir::Value, mlir::Value>>
getTVMFFIGlobalFunction(mlir::OpBuilder &builder, mlir::Location loc,
                        mlir::ModuleOp moduleOp, llvm::StringRef funcName) {
  mlir::MLIRContext *ctx = builder.getContext();
  mlir::IntegerType const i32Ty = mlir::IntegerType::get(ctx, 32);
  mlir::LLVM::LLVMPointerType const ptrTy =
      mlir::LLVM::LLVMPointerType::get(ctx);

  mlir::FailureOr<mlir::Value> cachedHandle =
      loadCachedTVMFFIGlobalHandle(builder, loc, moduleOp, funcName);
  if (mlir::failed(cachedHandle)) {
    return mlir::failure();
  }
  mlir::Value const handle = cachedHandle.value();
  // The cached reference belongs to the module, so retain one for the caller.
  // `FunctionGetGlobalOp` keeps its default `Owned` result contract, and the
  // constructing layer pairs this retain with an explicit release.
  mlir::FailureOr<mlir::LLVM::LLVMFuncOp> incRef =
      getOrCreateTVMFFIObjectIncRef(moduleOp);
  if (mlir::failed(incRef)) {
    return mlir::failure();
  }
  mlir::FailureOr<mlir::LLVM::LLVMFuncOp> setError =
      getOrCreateTVMFFIErrorSetRaisedFromCStr(moduleOp);
  if (mlir::failed(setError)) {
    return mlir::failure();
  }
  // A missing global is reported as success with a null handle by TVM FFI.
  // Establish an error on the calling thread before propagating failure.
  mlir::Block *current = builder.getInsertionBlock();
  mlir::Block *continuation = current->splitBlock(builder.getInsertionPoint());
  mlir::Value const status = continuation->addArgument(i32Ty, loc);
  mlir::Block *resolved =
      builder.createBlock(current->getParent(), continuation->getIterator());
  mlir::Block *missing =
      builder.createBlock(current->getParent(), current->getParent()->end());
  builder.setInsertionPointToEnd(current);
  mlir::Value const nonnull = mlir::LLVM::ICmpOp::create(
      builder, loc, mlir::LLVM::ICmpPredicate::ne, handle,
      mlir::LLVM::ZeroOp::create(builder, loc, ptrTy));
  mlir::LLVM::CondBrOp::create(builder, loc, nonnull, resolved, missing);
  builder.setInsertionPointToStart(resolved);
  mlir::LLVM::CallOp::create(builder, loc, incRef.value(), {handle});
  mlir::Value const zero =
      mlir::LLVM::ConstantOp::create(builder, loc, i32Ty, 0);
  mlir::LLVM::BrOp::create(builder, loc, mlir::ValueRange{zero}, continuation);
  builder.setInsertionPointToStart(missing);
  mlir::Value const kind = getString(builder, loc, "RuntimeError");
  mlir::Value const message = getString(
      builder, loc, ("TVM FFI global function not found: " + funcName).str());
  mlir::LLVM::CallOp::create(builder, loc, setError.value(), {kind, message});
  mlir::Value const failed =
      mlir::LLVM::ConstantOp::create(builder, loc, i32Ty, -1);
  mlir::LLVM::BrOp::create(builder, loc, mlir::ValueRange{failed},
                           continuation);
  builder.setInsertionPointToStart(continuation);
  return std::make_tuple(handle, status);
}

mlir::FailureOr<mlir::Value>
callTVMFFIFunction(mlir::OpBuilder &builder, mlir::Location loc,
                   mlir::ModuleOp moduleOp, mlir::Value funcHandle,
                   llvm::ArrayRef<mlir::Value> args, mlir::Value resultSlot) {
  mlir::MLIRContext *ctx = builder.getContext();
  mlir::IntegerType const i32Ty = mlir::IntegerType::get(ctx, 32);
  mlir::IntegerType const i64Ty = mlir::IntegerType::get(ctx, 64);
  mlir::LLVM::LLVMPointerType const ptrTy =
      mlir::LLVM::LLVMPointerType::get(ctx);
  mlir::LLVM::LLVMStructType const anyTy =
      tvm_ffi::TVMFFICABIType::getLLVMType(ctx);
  mlir::Value const argsArray = mlir::LLVM::AllocaOp::create(
      builder, loc, ptrTy, anyTy,
      mlir::LLVM::ConstantOp::create(builder, loc, i64Ty,
                                     static_cast<int64_t>(args.size())));
  for (auto [index, arg] : llvm::enumerate(args)) {
    mlir::Value const dst = mlir::LLVM::GEPOp::create(
        builder, loc, ptrTy, anyTy, argsArray,
        llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<int32_t>(index)});
    mlir::Value const load =
        mlir::LLVM::LoadOp::create(builder, loc, anyTy, arg);
    mlir::LLVM::StoreOp::create(builder, loc, load, dst);
  }
  mlir::Value const numArgs = mlir::LLVM::ConstantOp::create(
      builder, loc, i32Ty, static_cast<int32_t>(args.size()));
  return callTVMFFIFunction(builder, loc, moduleOp, funcHandle, argsArray,
                            numArgs, resultSlot);
}

mlir::FailureOr<mlir::Value>
callTVMFFIFunction(mlir::OpBuilder &builder, mlir::Location loc,
                   mlir::ModuleOp moduleOp, mlir::Value funcHandle,
                   mlir::Value argsArray, mlir::Value numArgs,
                   mlir::Value resultSlot) {
  mlir::FailureOr<mlir::LLVM::LLVMFuncOp> ffiCall =
      getOrCreateTVMFFIFunctionCall(moduleOp);
  if (mlir::failed(ffiCall)) {
    return mlir::failure();
  }
  mlir::LLVM::CallOp call =
      mlir::LLVM::CallOp::create(builder, loc, ffiCall.value(),
                                 {funcHandle, argsArray, numArgs, resultSlot});
  return call.getResult();
}

mlir::FailureOr<mlir::Value>
callTVMFFIGlobalFunction(mlir::OpBuilder &builder, mlir::Location loc,
                         mlir::ModuleOp moduleOp, llvm::StringRef funcName,
                         mlir::Value argsArray, mlir::Value numArgs) {
  mlir::MLIRContext *ctx = builder.getContext();
  mlir::IntegerType const i32Ty = mlir::IntegerType::get(ctx, 32);
  mlir::LLVM::LLVMStructType const anyTy =
      tvm_ffi::TVMFFICABIType::getLLVMType(ctx);
  mlir::IntegerType const i64Ty = mlir::IntegerType::get(ctx, 64);
  mlir::LLVM::LLVMPointerType const ptrTy =
      mlir::LLVM::LLVMPointerType::get(ctx);
  // The module holds the cached reference for its whole lifetime and
  // the call cannot outlive it, so borrowing the handle is enough.
  mlir::FailureOr<mlir::Value> cachedHandle =
      loadCachedTVMFFIGlobalHandle(builder, loc, moduleOp, funcName);
  if (mlir::failed(cachedHandle)) {
    return mlir::failure();
  }
  mlir::Value const handle = cachedHandle.value();

  mlir::Value const zero32 =
      mlir::LLVM::ConstantOp::create(builder, loc, i32Ty, 0);
  mlir::Value resultSlot = mlir::LLVM::AllocaOp::create(
      builder, loc, ptrTy, anyTy,
      mlir::LLVM::ConstantOp::create(builder, loc, i64Ty, 1));
  mlir::LLVM::StoreOp::create(
      builder, loc, zero32,
      mlir::LLVM::GEPOp::create(builder, loc, ptrTy, anyTy, resultSlot,
                                llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 0}));
  mlir::LLVM::StoreOp::create(
      builder, loc, zero32,
      mlir::LLVM::GEPOp::create(builder, loc, ptrTy, anyTy, resultSlot,
                                llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 1}));
  mlir::LLVM::StoreOp::create(
      builder, loc, mlir::LLVM::ConstantOp::create(builder, loc, i64Ty, 0),
      mlir::LLVM::GEPOp::create(builder, loc, ptrTy, anyTy, resultSlot,
                                llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 2}));
  if (mlir::failed(callTVMFFIFunction(builder, loc, moduleOp, handle, argsArray,
                                      numArgs, resultSlot))) {
    return mlir::failure();
  }
  return resultSlot;
}

mlir::LogicalResult emitLLVMAssert(mlir::RewriterBase &rewriter,
                                   mlir::Location loc, mlir::Value condition) {
  mlir::Block *current = rewriter.getInsertionBlock();
  mlir::ModuleOp const module =
      current->getParentOp()->getParentOfType<mlir::ModuleOp>();
  if (!module) {
    return mlir::failure();
  }
  mlir::FailureOr<mlir::LLVM::LLVMFuncOp> abortFunction =
      getOrCreateAbort(module);
  if (mlir::failed(abortFunction)) {
    return mlir::failure();
  }
  mlir::Block *continuation =
      rewriter.splitBlock(current, rewriter.getInsertionPoint());
  mlir::Block *failure =
      rewriter.createBlock(current->getParent(), continuation->getIterator());
  rewriter.setInsertionPointToEnd(current);
  mlir::LLVM::CondBrOp::create(rewriter, loc, condition, continuation, failure);
  rewriter.setInsertionPointToEnd(failure);
  // TODO: Print an error message before aborting.
  mlir::LLVM::CallOp::create(rewriter, loc, abortFunction.value(),
                             mlir::ValueRange{});
  mlir::LLVM::UnreachableOp::create(rewriter, loc);
  rewriter.setInsertionPointToStart(continuation);
  return mlir::success();
}

mlir::Value getString(mlir::OpBuilder &builder, mlir::Location loc,
                      llvm::StringRef content) {
  mlir::MLIRContext *context = builder.getContext();
  const mlir::Type ptrTy = mlir::LLVM::LLVMPointerType::get(context);
  const mlir::Type i8Ty = mlir::IntegerType::get(context, 8);
  const mlir::Value length = mlir::LLVM::ConstantOp::create(
      builder, loc, mlir::IntegerType::get(context, 64),
      static_cast<int64_t>(content.size() + 1));
  const mlir::Value stringPtr =
      mlir::LLVM::AllocaOp::create(builder, loc, ptrTy, i8Ty, length);
  for (auto [index, character] : llvm::enumerate(llvm::concat<int8_t>(
           llvm::map_range(content,
                           [](char character) -> int8_t {
                             return static_cast<int8_t>(character);
                           }),
           llvm::ArrayRef<int8_t>{0}))) {
    const mlir::Value elementPtr = mlir::LLVM::GEPOp::create(
        builder, loc, ptrTy, i8Ty, stringPtr,
        llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<int32_t>(index)});
    mlir::LLVM::StoreOp::create(
        builder, loc,
        mlir::LLVM::ConstantOp::create(builder, loc, i8Ty, character),
        elementPtr);
  }
  return stringPtr;
}

} // namespace trident::conversion::utils
