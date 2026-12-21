// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --convert-tvm-ffi-abi-to-llvm --verify-each | FileCheck %s --implicit-check-not=trident_route_try_call_v2 --implicit-check-not=gpu.launch_func

// CHECK-DAG: llvm.func @mgpuLaunchKernel(!llvm.ptr, i64, i64, i64, i64, i64, i64, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
// CHECK-DAG: llvm.func @mgpuLaunchClusterKernel(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
// CHECK-LABEL: func.func @route(
// CHECK: llvm.call @trident_route_install_v3
// CHECK: %[[VIEW:.*]] = llvm.alloca %{{.*}} x !llvm.struct<(ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)>
// CHECK: llvm.call @trident_route_lookup_v3({{.*}}, %[[VIEW]])
// CHECK: %[[ADDR:.*]] = llvm.getelementptr %[[VIEW]][0, 0]
// CHECK: %[[LEASE:.*]] = llvm.load %[[ADDR]]
// CHECK-COUNT-11: llvm.getelementptr %[[VIEW]]
// CHECK: llvm.getelementptr %[[VIEW]][0, 12]
// CHECK: llvm.call @trident_route_release_v3(%[[LEASE]])
func.func @route(%hash: i64, %w: i64, %record: !tvm_ffi_abi.any) -> i32 {
  %map = tvm_ffi_abi.function_route.get "site" : !tvm_ffi_abi.route_map_ref
  %install = tvm_ffi_abi.route.install_record %map, %hash, %record, %w : (!tvm_ffi_abi.route_map_ref, i64, !tvm_ffi_abi.any, i64) -> i32
  %status, %lease, %fn, %grid, %abi, %bx, %by, %bz, %cx, %cy, %cz, %shared, %kind, %device = tvm_ffi_abi.route.lookup %map, %hash, %w : (!tvm_ffi_abi.route_map_ref, i64, i64) -> (i32, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
  tvm_ffi_abi.route.release %lease : (!llvm.ptr) -> ()
  return %status : i32
}

// CHECK-LABEL: func.func @launch(
// CHECK-SAME: %[[FN:[a-zA-Z0-9_]+]]: !llvm.ptr
// CHECK-SAME: %[[EXPECTED:[a-zA-Z0-9_]+]]: i64, %{{[a-zA-Z0-9_]+}}: !llvm.ptr
// CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i64)
// CHECK-COUNT-3: llvm.icmp "sgt"
// CHECK: llvm.cond_br %{{.*}}, ^[[PACK:bb[0-9]+]], ^[[DONE:bb[0-9]+]]
// CHECK-NEXT: ^[[PACK]]:
// CHECK: %[[DEVICE_STATUS:.*]] = llvm.call @aoti_torch_get_current_device_index
// CHECK-NEXT: %[[READY:.*]] = llvm.icmp "eq" %[[DEVICE_STATUS]],
// CHECK-NEXT: llvm.cond_br %[[READY]], ^{{bb[0-9]+}}, ^[[DONE]]
// CHECK: %[[DEVICE:.*]] = llvm.load
// CHECK: %[[EXT:.*]] = llvm.sext %[[DEVICE]] : i32 to i64
// CHECK: %[[MATCH:.*]] = llvm.icmp "eq" %[[EXT]], %[[EXPECTED]]
// CHECK: llvm.cond_br %[[MATCH]], ^[[VALID:bb[0-9]+]], ^[[DONE]]
// CHECK-NEXT: ^[[VALID]]:
// CHECK-NEXT: llvm.call @mgpuSetDefaultDevice
// CHECK: %[[STREAM:.*]] = llvm.call @TVMFFIEnvGetStream
// CHECK: %[[COUNT:.*]] = llvm.mlir.constant(4 : i64)
// CHECK: %[[ARGS:.*]] = llvm.alloca %[[COUNT]] x !llvm.ptr
// CHECK: llvm.alloca %{{.*}} x !llvm.ptr
// CHECK: llvm.alloca %{{.*}} x i32
// CHECK-COUNT-2: llvm.store %[[ZERO]],
// CHECK: llvm.icmp "eq"
// CHECK: llvm.cond_br
// CHECK: llvm.call @mgpuLaunchKernel(%[[FN]], {{.*}}, %[[STREAM]], %[[ARGS]], %{{.*}}, %[[COUNT]])
// CHECK-NEXT: llvm.br ^[[DONE]]
// CHECK-COUNT-3: llvm.mul
// CHECK: llvm.call @mgpuLaunchClusterKernel(%[[FN]], {{.*}}, %[[STREAM]], %[[ARGS]], %{{.*}}, %[[COUNT]])
// CHECK-NEXT: llvm.br ^[[DONE]]
// CHECK-NEXT: ^[[DONE]]:
// CHECK-NEXT: llvm.intr.stackrestore
func.func @launch(%fn: !llvm.ptr, %g: i64, %b: i64, %c: i64, %s: i32, %k: i64, %device: i64, %ptr: !llvm.ptr, %n: i32) {
  tvm_ffi_abi.dynamic_native_kernel_launch %fn, %g, %g, %g, %b, %b, %b, %c, %c, %c, %s, %k, %device, %ptr, %n : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i64, i64, !llvm.ptr, i32) -> ()
  return
}

// CHECK-LABEL: func.func @indexed(
// CHECK: llvm.intr.stacksave
// CHECK: llvm.call @trident_route_slot_map_v3
// CHECK: llvm.cond_br
// CHECK: llvm.zext %{{.*}} : i32 to i64
// CHECK: %[[COUNT:.*]] = llvm.add
// CHECK: %[[ARGS:.*]] = llvm.alloca %[[COUNT]] x !llvm.ptr
// CHECK: llvm.icmp "ult"
// CHECK: llvm.zext %{{.*}} : i16 to i64
// CHECK: llvm.icmp "ult"
// CHECK: llvm.cond_br
// CHECK: llvm.load
// CHECK: llvm.store
// CHECK: llvm.call @mgpuLaunchKernel({{.*}}, %[[ARGS]], %{{.*}}, %[[COUNT]])
// CHECK: llvm.call @mgpuLaunchClusterKernel
// CHECK: llvm.intr.stackrestore
func.func @indexed(%lease: !llvm.ptr, %fn: !llvm.ptr, %g: i64, %b: i64, %c: i64, %s: i32, %k: i64, %device: i64, %ptr: !llvm.ptr, %n: i32) -> i32 {
  %status = tvm_ffi_abi.dynamic_indexed_native_kernel_launch %lease, %fn, %g, %g, %g, %b, %b, %b, %c, %c, %c, %s, %k, %device, %ptr, %n : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i64, i64, !llvm.ptr, i32) -> i32
  return %status : i32
}
