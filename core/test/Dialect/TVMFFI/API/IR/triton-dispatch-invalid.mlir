// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --split-input-file --verify-diagnostics

// -----

func.func @no_regions() {
  // expected-error@+1 {{requires at least one region for the trailing fallback}}
  %r = "tvm_ffi_api.triton_dispatch"() {cases = []} : () -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  return
}

// -----

func.func @missing_fallback(%value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{region count must equal cases count plus one trailing fallback}}
  %r = tvm_ffi_api.triton_dispatch () : () cases = [[[]]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

func.func @empty_case(%value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{each case must be a non-empty array of clauses}}
  %r = tvm_ffi_api.triton_dispatch () : () cases = [[]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

func.func @bad_index(%value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{operand guard index is out of bounds}}
  %r = tvm_ffi_api.triton_dispatch () : () cases = [[[#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 1, upper = 1>>]]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

func.func @wrong_result(%value: !tvm_ffi_monad.result<!tvm_ffi_abi.int>) {
  // expected-error@+1 {{must return Result<None>}}
  %r = tvm_ffi_api.triton_dispatch () : () cases = [] -> !tvm_ffi_monad.result<!tvm_ffi_abi.int> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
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

func.func @range_float(%arg: f64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{int_range_guard requires an integer or TVM FFI int/bool operand}}
  %r = tvm_ffi_api.triton_dispatch (%arg) : (f64) cases = [[[#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 1, upper = 32>>]]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

func.func @dtype_integer(%arg: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{dtype specialization requires a tensor operand}}
  %r = tvm_ffi_api.triton_dispatch (%arg) : (i64) cases = [[[#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.variable_specialization<kind = !llvm.ptr, dtype_code = 2, dtype_bits = 32, dtype_lanes = 1>>]]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

func.func @wrong_terminator(%value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{each region must terminate with dispatch_yield}}
  %r = tvm_ffi_api.triton_dispatch () : () cases = [] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    scf.yield
  }
  return
}

// -----

func.func @wrong_yield_type(%value: !tvm_ffi_monad.result<!tvm_ffi_abi.int>) {
  // expected-error@+1 {{dispatch_yield value type must match the dispatch result}}
  %r = tvm_ffi_api.triton_dispatch () : () cases = [] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.int>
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
