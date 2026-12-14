// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
// RUN: trident-core-opt %s --convert-tvm-ffi-abi-to-llvm --verify-diagnostics

func.func @incomplete_grid(%n: !tvm_ffi_abi.int) {
  // expected-error@+2 {{expected triples of ABI integer grid dimensions}}
  // expected-error@+1 {{failed to legalize operation 'tvm_ffi_abi.kernel_plan_launch' that was explicitly marked illegal}}
  %ok, %none = tvm_ffi_abi.kernel_plan_launch 1 args() grids(%n) : (!tvm_ffi_abi.int) -> (!tvm_ffi_abi.bool, !tvm_ffi_abi.any)
  func.return
}
