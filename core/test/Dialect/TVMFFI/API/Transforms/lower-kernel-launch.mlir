// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --split-input-file --lower-tvm-ffi-api-kernel-launch --verify-each | FileCheck %s --implicit-check-not='specialization<' --implicit-check-not='gpu.launch_func' --implicit-check-not='tvm_ffi_api.kernel_launch'

// CHECK-LABEL: func.func @monadic_launch(
// CHECK-SAME: %[[TENSOR:[a-zA-Z0-9_]+]]: !tvm_ffi_abi.tensor, %[[SCALAR:[a-zA-Z0-9_]+]]: i64
// CHECK: %[[BRANCH:[a-zA-Z0-9_]+]] = scf.if %[[READY:[a-zA-Z0-9_]+]] -> (!tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
// CHECK: %[[OBJECT:[a-zA-Z0-9_]+]] = tvm_ffi_abi.get %[[TENSOR]]
// CHECK: %[[VIEW:[a-zA-Z0-9_]+]] = tvm_ffi_abi.as %[[OBJECT]]
// CHECK: %[[DATA:[a-zA-Z0-9_]+]] = dlpack.tensor.data %[[VIEW]]
// CHECK: tvm_ffi_abi.native_kernel_launch @kernel::@entry
// CHECK-SAME: args(%[[DATA]], %[[SCALAR]] : !llvm.ptr, i64)
// CHECK: %[[NONE:[a-zA-Z0-9_]+]] = tvm_ffi_abi.constant.none
// CHECK: %[[PURE:[a-zA-Z0-9_]+]] = tvm_ffi_monad.pure %[[NONE]]
// CHECK: scf.yield %[[PURE]]
// CHECK: } else {
// CHECK: %[[FAIL:[a-zA-Z0-9_]+]] = tvm_ffi_monad.fail
// CHECK: scf.yield %[[FAIL]]
// CHECK: return %[[BRANCH]]

module attributes {gpu.container_module} {
  gpu.binary @kernel [#gpu.object<#nvvm.target, "">]

  func.func @monadic_launch(%tensor: !tvm_ffi_abi.tensor, %scalar: i64, %constant: !tvm_ffi_abi.int) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
    %one = arith.constant 1 : i64
    %launch = tvm_ffi_api.kernel_launch @kernel::@entry
      blocks in (%one, %one, %one) : i64 threads in (%one, %one, %one)
      args (%tensor : !tvm_ffi_abi.tensor #tvm_ffi_api.variable_specialization<kind = !llvm.ptr>, %scalar : i64 #tvm_ffi_api.variable_specialization<kind = i64, divisibility = 16>, %constant : !tvm_ffi_abi.int #tvm_ffi_api.constant_specialization<value = 7 : i64>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    func.return %launch : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
}


// -----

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
