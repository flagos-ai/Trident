// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --convert-tvm-ffi-abi-to-llvm --verify-each > %t
// RUN: FileCheck %s < %t
// RUN: FileCheck %s --check-prefix=UNIQUE < %t
// RUN: FileCheck %s --check-prefix=ABSENT < %t

// CHECK-DAG: llvm.func @trident_route_create() -> !llvm.ptr
// CHECK-DAG: llvm.func @trident_route_destroy(!llvm.ptr)
// CHECK-DAG: llvm.func @trident_route_install_v3(!llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr) -> i32
// CHECK-DAG: llvm.func @trident_route_clear(!llvm.ptr) -> i32
// CHECK-DAG: llvm.mlir.global internal @__trident_function_route_site(#llvm.zero)
// CHECK-LABEL: func.func @routes(
// CHECK-SAME: %[[HASH:[a-zA-Z0-9_]+]]: i64, %[[W0:[a-zA-Z0-9_]+]]: i64, %[[W1:[a-zA-Z0-9_]+]]: i64
// CHECK: llvm.mlir.addressof @__trident_function_route_site
// CHECK: llvm.load
// CHECK: %[[K:.*]] = llvm.mlir.constant(2 : i32)
// CHECK: %[[WORDS:.*]] = llvm.alloca %[[K]] x i64
// CHECK: %[[S0:.*]] = llvm.getelementptr %[[WORDS]][0]
// CHECK: llvm.store %[[W0]], %[[S0]]
// CHECK: %[[S1:.*]] = llvm.getelementptr %[[WORDS]][1]
// CHECK: llvm.store %[[W1]], %[[S1]]
// CHECK: llvm.call @trident_route_install_v3(%{{.*}}, %[[HASH]], %[[WORDS]], %[[K]],
// CHECK: llvm.call @trident_route_clear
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
// ABSENT-NOT: trident_route_try_call
// ABSENT-NOT: trident_route_lookup
// ABSENT-NOT: TVMFFIFunctionCall
// ABSENT-NOT: trident_route_install(
// ABSENT-NOT: assert
// ABSENT-NOT: tvm_ffi_abi.

func.func @routes(%hash: i64, %w0: i64, %w1: i64, %record: !tvm_ffi_abi.any) -> (i32, i32) {
  %map = tvm_ffi_abi.function_route.get "site" : !tvm_ffi_abi.route_map_ref
  %install = tvm_ffi_abi.route.install_record %map, %hash, %record, %w0, %w1 : (!tvm_ffi_abi.route_map_ref, i64, !tvm_ffi_abi.any, i64, i64) -> i32
  %again = tvm_ffi_abi.function_route.get "site" : !tvm_ffi_abi.route_map_ref
  %clear = tvm_ffi_abi.route.clear %again : (!tvm_ffi_abi.route_map_ref) -> i32
  return %install, %clear : i32, i32
}
