// RUN: trident-core-opt %s --lower-tvm-ffi-api-kernel-launch --verify-each | FileCheck %s --check-prefix=LEASE
// RUN: trident-core-opt %s --trident-lowering-pipeline --verify-each | FileCheck %s --implicit-check-not="!tvm_ffi_" --implicit-check-not="trident_route_try_call" --implicit-check-not="gpu.launch_func" --implicit-check-not="unrealized_conversion_cast"

// The hit selects a layout. Both the launch and its guard rejection feed the
// same cleanup, before yielding the Result to the surrounding dispatch.
// LEASE: tvm_ffi_abi.route.lookup
// LEASE: cf.cond_br
// LEASE: cf.cond_br
// LEASE: %[[LAYOUT:[a-zA-Z0-9_]+]] = scf.if
// LEASE: tvm_ffi_abi.dynamic_indexed_native_kernel_launch
// LEASE: } else {
// LEASE: tvm_ffi_monad.fail
// LEASE: } else {
// LEASE: %[[CHECKED:[a-zA-Z0-9_]+]] = scf.if
// LEASE: tvm_ffi_abi.dynamic_native_kernel_launch
// LEASE: tvm_ffi_monad.pure
// LEASE: } else {
// LEASE: tvm_ffi_monad.fail
// LEASE: scf.yield %[[CHECKED]]
// LEASE-NEXT: }
// LEASE-NEXT: tvm_ffi_abi.route.release
// LEASE-NEXT: scf.yield %[[LAYOUT]]
// LEASE-NOT: tvm_ffi_abi.route.release

// CHECK-LABEL: llvm.func @host(
// CHECK: llvm.mlir.constant(1099511628211 : i64)
// CHECK: llvm.xor
// CHECK: llvm.mul
// CHECK: llvm.call @trident_route_lookup_v3
// CHECK-NEXT: %[[ADDRESS:[0-9]+]] = llvm.getelementptr {{.*}}[0, 0]
// CHECK-NEXT: %[[ENTRY:[0-9]+]] = llvm.load %[[ADDRESS]]
// CHECK-NEXT: %[[FNADDR:[0-9]+]] = llvm.getelementptr {{.*}}[0, 1]
// CHECK-NEXT: %[[FUNCTION:[0-9]+]] = llvm.load %[[FNADDR]]
// CHECK: %[[DEVICEADDR:[0-9]+]] = llvm.getelementptr {{.*}}[0, 12]
// CHECK-NEXT: %[[EXPECTED:[0-9]+]] = llvm.load %[[DEVICEADDR]]
// CHECK-DAG: llvm.icmp "eq" %{{.*}}, %[[EXPECTED]]
// CHECK-DAG: llvm.call @trident_route_slot_map_v3(%[[ENTRY]]
// CHECK-DAG: llvm.call @TVMFFIEnvGetStream
// CHECK-DAG: llvm.call @mgpuLaunchKernel(%[[FUNCTION]],
// CHECK-DAG: llvm.call @mgpuLaunchClusterKernel(%[[FUNCTION]],
// CHECK-DAG: llvm.call @trident_route_release_v3(%[[ENTRY]]
// CHECK-NOT: llvm.call @trident_route_release_v3
// CHECK-DAG: llvm.func @__tvm_ffi_install_dynamic(
// CHECK-DAG: llvm.call @trident_route_install_v3
// CHECK-DAG: llvm.func @__tvm_ffi_clear_dynamic(
// CHECK-DAG: llvm.call @trident_route_clear

#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 9223372036854775807, strategy = "exact", jit_mode = "none">
#narrow = #tvm_ffi_api.variable_specialization<kind = i32>
!result = !tvm_ffi_monad.result<!tvm_ffi_abi.none>

module {
  func.func @host(%m: !tvm_ffi_abi.int) -> !result {
    %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.int)
      cases = [] function_route = #tvm_ffi_api.function_route<site = "dynamic", fields = [#field], residual_guards = []> -> !result regions {
    ^bb0(%learn: i1, %word: i64):
      %learn_arg = tvm_ffi_abi.to %learn : i1 -> !tvm_ffi_abi.bool
      %arg = tvm_ffi_abi.to %word : i64 -> !tvm_ffi_abi.int
      %none = tvm_ffi_api.global.call "test.fallback"(%learn_arg, %arg) : (!tvm_ffi_abi.bool, !tvm_ffi_abi.int) -> !tvm_ffi_abi.none
      %pure = tvm_ffi_monad.pure %none : (!tvm_ffi_abi.none) -> !result
      tvm_ffi_api.dispatch_yield %pure : !result
    }, {
    ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
      %one = arith.constant 1 : i64
      %neg = arith.constant -1 : i64
      %gx = arith.addi %grid, %one : i64
      %indexed = arith.cmpi eq, %abi, %neg : i64
      %launch = scf.if %indexed -> (!result) {
        %i = tvm_ffi_api.dynamic_indexed_kernel_launch %lease, %fn, %gx, %one, %one, %bx, %by, %bz, %cx, %cy, %cz, %shared, %kind, %device, %m
          {specializations = [#narrow]} : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, !tvm_ffi_abi.int) -> !result
        scf.yield %i : !result
      } else {
        %d = tvm_ffi_api.dynamic_kernel_launch %fn, %gx, %one, %one, %bx, %by, %bz, %cx, %cy, %cz, %shared, %kind, %device, %m
          {specializations = [#narrow]} : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, !tvm_ffi_abi.int) -> !result
        scf.yield %d : !result
      }
      tvm_ffi_api.dispatch_yield %launch : !result
    }
    return %r : !result
  }
}
