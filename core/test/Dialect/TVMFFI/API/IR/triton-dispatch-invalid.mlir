// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --split-input-file --verify-diagnostics

// -----

#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none">
func.func @bad_index(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{operand guard index is out of bounds}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64)
    function_route = #tvm_ffi_api.function_route<site = "test", fields = [#field], residual_guards = [#tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.int_range_guard<lower = 1, upper = 1>>]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %word: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none">
func.func @wrong_result(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.int>) {
  // expected-error@+1 {{must return Result<None>}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64)
    function_route = #tvm_ffi_api.function_route<site = "test", fields = [#field], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.int> regions {
  ^bb0(%learn: i1, %word: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
  }
  return
}

// -----

// expected-error@+1 {{lower must not exceed upper}}
#invalid = #tvm_ffi_api.int_range_guard<lower = 9, upper = 1>
module {}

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

#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none">
func.func @range_float(%m: i64, %arg: f64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{int_range_guard requires an integer or TVM FFI int/bool operand}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, f64)
    function_route = #tvm_ffi_api.function_route<site = "test", fields = [#field], residual_guards = [#tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.int_range_guard<lower = 1, upper = 32>>]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %word: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none">
func.func @dtype_integer(%m: i64, %arg: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{dtype specialization requires a tensor operand}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, i64)
    function_route = #tvm_ffi_api.function_route<site = "test", fields = [#field], residual_guards = [#tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.variable_specialization<kind = !llvm.ptr, dtype_code = 2, dtype_bits = 32, dtype_lanes = 1>>]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %word: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none">
func.func @wrong_terminator(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{each region must terminate with dispatch_yield}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64)
    function_route = #tvm_ffi_api.function_route<site = "test", fields = [#field], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %word: i64):
    scf.yield
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none">
func.func @wrong_yield_type(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.int>) {
  // expected-error@+1 {{dispatch_yield value type must match the dispatch result}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64)
    function_route = #tvm_ffi_api.function_route<site = "test", fields = [#field], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %word: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

// expected-error@+1 {{operand index must be nonnegative}}
#invalid = #tvm_ffi_api.operand_guard<index = -1, guard = #tvm_ffi_api.int_range_guard<lower = 0, upper = 0>>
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
