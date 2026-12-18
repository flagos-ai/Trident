// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --verify-each | trident-core-opt --verify-each | FileCheck %s

#small = #tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 1, upper = 32>>
#large = #tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 33, upper = 4096>>
#jit1 = #tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.constant_specialization<value = 1 : i64>>
#jit2 = #tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.constant_specialization<value = 2 : i64>>

// CHECK-LABEL: func.func @two_cases
// CHECK: tvm_ffi_api.triton_dispatch
// CHECK: cases =
// CHECK: tvm_ffi_api.dispatch_yield
// CHECK: tvm_ffi_api.dispatch_yield
// CHECK: tvm_ffi_api.dispatch_yield
func.func @two_cases(%m: i64, %n: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m, %n) : (i64, i64) cases = [[[#small]], [[#large]]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// CHECK-LABEL: func.func @fallback_only
// CHECK: tvm_ffi_api.triton_dispatch() : () cases = []
func.func @fallback_only(%value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch () : () cases = [] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// CHECK-LABEL: func.func @paired_clauses
// CHECK: tvm_ffi_api.triton_dispatch
// CHECK: cases =
func.func @paired_clauses(%m: i64, %n: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m, %n) : (i64, i64) cases = [[[#small, #jit1], [#large, #jit2]]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// CHECK-LABEL: func.func @unconditional
// CHECK: cases = {{\[\[\[\]\]\]}}
func.func @unconditional(%value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  %r = tvm_ffi_api.triton_dispatch () : () cases = [[[]]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// Optional parameters parse in any order and print only non-default fields.
// CHECK-LABEL: func.func private @attribute_roundtrip()
// CHECK-SAME: defaults = #tvm_ffi_api.variable_specialization<kind = i64>
// CHECK-SAME: reordered = #tvm_ffi_api.variable_specialization<kind = i64, is_unsigned = true, exclude_one = true, not_divisible = 16, exclude_i32 = true>
// CHECK-SAME: tensor = #tvm_ffi_api.variable_specialization<kind = !llvm.ptr, divisibility = 16, dtype_code = 2, dtype_bits = 32, dtype_lanes = 1>
func.func private @attribute_roundtrip() attributes {
  defaults = #tvm_ffi_api.variable_specialization<kind = i64, exclude_i32 = false, not_divisible = 1, exclude_one = false, dtype_lanes = 0, dtype_bits = 0, dtype_code = -1, is_unsigned = false, divisibility = 1>,
  reordered = #tvm_ffi_api.variable_specialization<kind = i64, exclude_i32 = true, not_divisible = 16, exclude_one = true, is_unsigned = true, dtype_lanes = 0, divisibility = 1, dtype_code = -1, dtype_bits = 0>,
  tensor = #tvm_ffi_api.variable_specialization<kind = !llvm.ptr, dtype_lanes = 1, dtype_bits = 32, dtype_code = 2, divisibility = 16>
}

// CHECK-LABEL: func.func @route_only
// CHECK: cases = {{\[\[\], \[\]\]}}
// CHECK-SAME: case_ids = [7, 42]
// CHECK-SAME: route_map = <site = "routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []>
func.func @route_only(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[], []] case_ids = [7, 42] route_map = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// CHECK-LABEL: func.func @route_mixed
// CHECK: cases =
// CHECK-SAME: case_ids = [7, 42]
// CHECK-SAME: route_map = <site = "routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []>
func.func @route_mixed(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[], [[#small]]] case_ids = [7, 42] route_map = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}
