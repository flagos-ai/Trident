// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --split-input-file --lower-tvm-ffi-api-kernel-launch --verify-each | FileCheck %s --implicit-check-not='specialization<' --implicit-check-not='gpu.launch_func'

// CHECK-LABEL: func.func @standalone(
// CHECK: %[[CONST:.*]] = tvm_ffi_abi.constant.int 7
// CHECK: %[[EQ:.*]] = tvm_ffi_abi.eq {{.*}}, %[[CONST]]
// CHECK: %[[DIV:.*]] = arith.constant 16 : i64
// CHECK: %[[REM:.*]] = arith.remsi {{.*}}, %[[DIV]]
// CHECK: %[[ALIGNED:.*]] = arith.cmpi eq, %[[REM]],
// CHECK: %[[READY:.*]] = arith.andi %[[EQ]], %[[ALIGNED]]
// CHECK: %[[GUARDED:.*]] = scf.if %[[READY]]
// CHECK: tvm_ffi_abi.dynamic_native_kernel_launch
// CHECK: %[[STATUS:.*]] = scf.if
// CHECK: scf.yield %[[STATUS]]
// CHECK-NEXT: } else {
// CHECK-NEXT: tvm_ffi_monad.fail
// CHECK: return %[[GUARDED]]
#constant = #tvm_ffi_api.constant_specialization<value = 7 : i64>
#aligned = #tvm_ffi_api.variable_specialization<kind = i64, divisibility = 16>
!result = !tvm_ffi_monad.result<!tvm_ffi_abi.none>
func.func @standalone(%fn: !llvm.ptr, %x: !tvm_ffi_abi.int, %y: i64) -> !result {
  %one = arith.constant 1 : i64
  %r = tvm_ffi_api.dynamic_kernel_launch %fn, %one, %one, %one, %one, %one, %one, %one, %one, %one, %one, %one, %one, %x, %y
    {specializations = [#constant, #aligned]} : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, !tvm_ffi_abi.int, i64) -> !result
  return %r : !result
}
