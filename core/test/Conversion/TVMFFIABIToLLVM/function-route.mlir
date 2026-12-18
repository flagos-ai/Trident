// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --convert-tvm-ffi-abi-to-llvm --verify-each > %t
// RUN: FileCheck %s < %t
// RUN: FileCheck %s --check-prefix=UNIQUE < %t
// RUN: FileCheck %s --check-prefix=ABSENT < %t

// CHECK-DAG: llvm.func @trident_route_create() -> !llvm.ptr
// CHECK-DAG: llvm.func @trident_route_destroy(!llvm.ptr)
// CHECK-DAG: llvm.func @trident_route_install(!llvm.ptr, i64, !llvm.ptr) -> i32
// CHECK-DAG: llvm.func @trident_route_clear(!llvm.ptr) -> i32
// CHECK-DAG: llvm.func @trident_route_try_call(!llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr) -> i32
// CHECK-DAG: llvm.mlir.global internal @__trident_function_route_site(#llvm.zero)
// CHECK-LABEL: func.func @routes(
// CHECK: llvm.mlir.addressof @__trident_function_route_site
// CHECK: llvm.load
// CHECK: llvm.ptrtoint
// CHECK: llvm.insertvalue
// CHECK: llvm.store
// CHECK: llvm.call @trident_route_install
// CHECK: llvm.call @trident_route_clear
// CHECK: llvm.alloca
// CHECK: llvm.store
// CHECK: llvm.mlir.zero : !llvm.struct<(i32, i32, i64)>
// CHECK: llvm.store
// CHECK: llvm.call @trident_route_try_call
// CHECK: llvm.load
// CHECK: llvm.mlir.zero : !llvm.ptr
// CHECK: llvm.call @trident_route_try_call
// CHECK-LABEL: llvm.func internal @__trident_function_route_ctor_site()
// CHECK: llvm.call @trident_route_create
// CHECK: llvm.store
// CHECK-LABEL: llvm.func internal @__trident_function_route_dtor_site()
// CHECK: %[[SLOT:.*]] = llvm.mlir.addressof @__trident_function_route_site
// CHECK: %[[STATE:.*]] = llvm.load %[[SLOT]]
// CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: llvm.store %[[NULL]], %[[SLOT]]
// CHECK-NEXT: llvm.call @trident_route_destroy(%[[STATE]])
// CHECK: llvm.mlir.global_ctors ctors = [@__trident_function_route_ctor_site]
// CHECK: llvm.mlir.global_dtors dtors = [@__trident_function_route_dtor_site]
// UNIQUE-COUNT-1: llvm.mlir.global internal @__trident_function_route_site(
// UNIQUE-NOT: llvm.mlir.global internal @__trident_function_route_site(
// ABSENT-NOT: __trident_get_routes_
// ABSENT-NOT: assert
// ABSENT-NOT: tvm_ffi_abi.

func.func @routes(%key: i64, %fn: !tvm_ffi_abi.function, %arg: !tvm_ffi_abi.any) -> (i32, !tvm_ffi_abi.any) {
  %map = tvm_ffi_abi.function_route.get "site" : !tvm_ffi_abi.route_map_ref
  %install = tvm_ffi_abi.route.install %map, %key, %fn : (!tvm_ffi_abi.route_map_ref, i64, !tvm_ffi_abi.function) -> i32
  %clear = tvm_ffi_abi.route.clear %map : (!tvm_ffi_abi.route_map_ref) -> i32
  %status, %payload = tvm_ffi_abi.route.try_call %map, %key, %arg, %fn : (!tvm_ffi_abi.route_map_ref, i64, !tvm_ffi_abi.any, !tvm_ffi_abi.function) -> (i32, !tvm_ffi_abi.any)
  %again = tvm_ffi_abi.function_route.get "site" : !tvm_ffi_abi.route_map_ref
  %status0, %payload0 = tvm_ffi_abi.route.try_call %again, %key : (!tvm_ffi_abi.route_map_ref, i64) -> (i32, !tvm_ffi_abi.any)
  return %status, %payload : i32, !tvm_ffi_abi.any
}
