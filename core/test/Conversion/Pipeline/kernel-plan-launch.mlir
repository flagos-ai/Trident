// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
// RUN: trident-core-opt %s --lower-tvm-ffi-monad --verify-each | FileCheck %s --check-prefix=API
// RUN: trident-core-opt %s --lower-tvm-ffi-monad --convert-tvm-ffi-api-to-abi --verify-each | FileCheck %s --check-prefix=ABI
// RUN: trident-core-opt %s --trident-lowering-pipeline --verify-each | FileCheck %s --check-prefix=LLVM --implicit-check-not='!tvm_ffi_'

// API-LABEL: @dispatch(
// API: tvm_ffi_api.kernel_plan_launch 42 args(
// API: grids(
// API: tvm_ffi_api.tuple.construct
// ABI-LABEL: @dispatch(
// ABI: tvm_ffi_abi.kernel_plan_launch 42 args(
// ABI: grids(
// LLVM-LABEL: llvm.func @__tvm_ffi_dispatch(
// LLVM: llvm.alloca
// LLVM: llvm.store
// LLVM: llvm.extractvalue {{.*}}[2]
// LLVM: llvm.call @trident_c_kernel_plan_launch({{.*}}) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
// LLVM: llvm.icmp "eq"
// LLVM: llvm.return

tvm_ffi_api.func @dispatch(%tensor: !tvm_ffi_abi.tensor, %n: !tvm_ffi_abi.int) -> !tvm_ffi_abi.none {
  %one = tvm_ffi_abi.constant.int 1
  %launched = tvm_ffi_monad.kernel_plan_launch 42 args(%tensor, %n) grids(%n, %one, %one, %one, %one, %one) : (!tvm_ffi_abi.tensor, !tvm_ffi_abi.int, !tvm_ffi_abi.int, !tvm_ffi_abi.int, !tvm_ffi_abi.int, !tvm_ffi_abi.int, !tvm_ffi_abi.int, !tvm_ffi_abi.int) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  %ok, %value = tvm_ffi_monad.unpack %launched : (!tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> (i1, !tvm_ffi_api.any)
  %flag = tvm_ffi_abi.to %ok : i1 -> !tvm_ffi_abi.bool
  tvm_ffi_api.return %flag, %value : !tvm_ffi_abi.bool, !tvm_ffi_api.any
}
