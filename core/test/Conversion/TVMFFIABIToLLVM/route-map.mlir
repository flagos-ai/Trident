// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --convert-tvm-ffi-abi-to-llvm --verify-each > %t
// RUN: FileCheck %s < %t
// RUN: FileCheck %s --check-prefix=GLOBAL < %t
// RUN: FileCheck %s --check-prefix=CTOR < %t
// RUN: FileCheck %s --check-prefix=DTOR < %t
// RUN: FileCheck %s --check-prefix=GETTER < %t

// CHECK-DAG: llvm.func @trident_route_map_lookup(!llvm.ptr, i64) -> i32
// CHECK-DAG: llvm.func @trident_route_map_destroy(!llvm.ptr)
// CHECK-DAG: llvm.func @trident_route_map_create() -> !llvm.ptr
// CHECK-DAG: llvm.mlir.global internal @__trident_route_map_s_123_0_0(#llvm.zero)
// CHECK-LABEL: func.func @routes(
// CHECK: %[[SLOT0:.*]] = llvm.mlir.addressof @__trident_route_map_s_123_0_0 : !llvm.ptr
// CHECK: %[[MAP0:.*]] = llvm.load %[[SLOT0]] : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @trident_route_map_lookup(%[[MAP0]],
// CHECK: %[[SLOT1:.*]] = llvm.mlir.addressof @__trident_route_map_s_123_0_0 : !llvm.ptr
// CHECK: %[[MAP1:.*]] = llvm.load %[[SLOT1]] : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @trident_route_map_lookup(%[[MAP1]],
// CHECK-LABEL: llvm.func internal @__trident_route_map_ctor_s_123_0_0()
// CHECK: %[[CREATED:.*]] = llvm.call @trident_route_map_create() : () -> !llvm.ptr
// CHECK: llvm.store %[[CREATED]],
// CHECK-LABEL: llvm.func internal @__trident_route_map_dtor_s_123_0_0()
// CHECK: %[[SLOT:.*]] = llvm.mlir.addressof @__trident_route_map_s_123_0_0 : !llvm.ptr
// CHECK: %[[PTR:.*]] = llvm.load %[[SLOT]] : !llvm.ptr -> !llvm.ptr
// CHECK: %[[ZERO:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: llvm.store %[[ZERO]], %[[SLOT]] : !llvm.ptr, !llvm.ptr
// CHECK-NEXT: llvm.call @trident_route_map_destroy(%[[PTR]]) : (!llvm.ptr) -> ()
// CHECK: llvm.mlir.global_ctors ctors = [@__trident_route_map_ctor_s_123_0_0]
// CHECK: llvm.mlir.global_dtors dtors = [@__trident_route_map_dtor_s_123_0_0]
// CHECK-LABEL: llvm.func @__trident_get_routes_s_123_0_0() -> !llvm.ptr
// CHECK: %[[GET_SLOT:.*]] = llvm.mlir.addressof @__trident_route_map_s_123_0_0 : !llvm.ptr
// CHECK: %[[GET_PTR:.*]] = llvm.load %[[GET_SLOT]] : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.return %[[GET_PTR]] : !llvm.ptr

// GLOBAL-COUNT-1: llvm.mlir.global internal @__trident_route_map_s_123_0_0(
// GLOBAL-NOT: llvm.mlir.global internal @__trident_route_map_s_123_0_0(
// CTOR-COUNT-1: llvm.func internal @__trident_route_map_ctor_s_123_0_0()
// CTOR-NOT: llvm.func internal @__trident_route_map_ctor_s_123_0_0()
// DTOR-COUNT-1: llvm.func internal @__trident_route_map_dtor_s_123_0_0()
// DTOR-NOT: llvm.func internal @__trident_route_map_dtor_s_123_0_0()
// GETTER-COUNT-1: llvm.func @__trident_get_routes_s_123_0_0()
// GETTER-NOT: llvm.func @__trident_get_routes_s_123_0_0()
func.func @routes(%key: i64) -> (i32, i32) {
  %map0 = tvm_ffi_abi.route_map.get "s_123_0_0" : !tvm_ffi_abi.route_map_ref
  %id0 = tvm_ffi_abi.route_map.lookup %map0, %key : !tvm_ffi_abi.route_map_ref, i64 -> i32
  %map1 = tvm_ffi_abi.route_map.get "s_123_0_0" : !tvm_ffi_abi.route_map_ref
  %id1 = tvm_ffi_abi.route_map.lookup %map1, %key : !tvm_ffi_abi.route_map_ref, i64 -> i32
  return %id0, %id1 : i32, i32
}
