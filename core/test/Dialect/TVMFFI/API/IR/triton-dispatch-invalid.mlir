// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --split-input-file --verify-diagnostics

// -----

// expected-error@+1 {{exclude_i32 requires i64 kind}}
#invalid = #tvm_ffi_api.variable_specialization<kind = i32, exclude_i32 = true>
module {}

// -----

// expected-error@+1 {{contradictory divisibility and not_divisible}}
#invalid = #tvm_ffi_api.variable_specialization<kind = i64, divisibility = 16, not_divisible = 16>
module {}

// -----

// expected-error@+1 {{dtype}}
#invalid = #tvm_ffi_api.variable_specialization<kind = i64, dtype_code = 2, dtype_bits = 32, dtype_lanes = 1>
module {}

// -----

// expected-error@+1 {{divisibility and not_divisible must be at least 1}}
#invalid = #tvm_ffi_api.variable_specialization<kind = i64, divisibility = 0>
module {}

// -----

// expected-error@+1 {{divisibility and not_divisible must be at least 1}}
#invalid = #tvm_ffi_api.variable_specialization<kind = !llvm.ptr, not_divisible = 0>
module {}

// -----

// expected-error@+1 {{dtype fields must all be valid and require pointer kind}}
#invalid = #tvm_ffi_api.variable_specialization<kind = !llvm.ptr, dtype_bits = 32>
module {}

// -----

// expected-error@+1 {{duplicate parameter exclude_one}}
#invalid = #tvm_ffi_api.variable_specialization<kind = i64, exclude_one = true, exclude_one = false>
module {}

// -----

// expected-error@+1 {{unknown parameter mystery}}
#invalid = #tvm_ffi_api.variable_specialization<kind = i64, mystery = 3>
module {}

// -----
func.func @missing_route() {
  // expected-error@+1 {{requires attribute 'functionRoute'}}
  %r = "tvm_ffi_api.triton_dispatch"() ({}, {}) : () -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  return
}

// -----
func.func @missing_hit(%m: i64) {
  // expected-error@+1 {{expected 2 regions}}
  %r = "tvm_ffi_api.triton_dispatch"(%m) ({}) {functionRoute = #tvm_ffi_api.function_route<site = "missing_hit", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "exact", jit_mode = "none">]>} : (i64) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  return
}

// -----
func.func @invalid_dtype(%m: !llvm.ptr, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{but got '!llvm.ptr'}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (!llvm.ptr) function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "tensor_dtype_align16", jit_mode = "align16">]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @invalid_dtype(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{dtype route requires a tensor operand}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "tensor_dtype_align16", jit_mode = "align16">]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @invalid_result(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.int>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.int> {
  // expected-error@+1 {{must return Result<None>}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16">]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.int> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
}

// -----
func.func @invalid_yield(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.int>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{dispatch_yield value type must match the dispatch result}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16">]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @invalid_terminator(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{each region must terminate with dispatch_yield}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16">]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    func.return %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}
