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

// -----

func.func @duplicate_case_ids(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{case_ids must not contain duplicates}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[[]], [[]]] case_ids = [7, 7] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----

func.func @zero_case_id(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{positive}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[[]]] case_ids = [0] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----

func.func @negative_case_id(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{positive}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[[]]] case_ids = [-1] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----

func.func @mismatched_case_ids(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{case_ids}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[[]]] case_ids = [7, 42] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----

func.func @missing_case_ids(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{case_ids}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[]] route_map = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----

func.func @route_operand_index(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{route_map operand_index is out of bounds}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[]] case_ids = [7] route_map = #tvm_ffi_api.route_map<site = "routes", operand_index = 1, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----

// expected-error@+1 {{strategy}}
#invalid_strategy = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "bogus", jit_mode = "align16", residual_guards = []>
module {}

// -----

// expected-error@+1 {{jit}}
#invalid_jit_mode = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "bogus", residual_guards = []>
module {}

// -----

// expected-error@+1 {{site}}
#empty_site = #tvm_ffi_api.route_map<site = "", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []>
module {}

// -----

// expected-error@+1 {{operand}}
#negative_operand_index = #tvm_ffi_api.route_map<site = "routes", operand_index = -1, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []>
module {}

// -----

// expected-error@+1 {{min}}
#negative_min = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = -1, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []>
module {}

// -----

// expected-error@+1 {{min}}
#reversed_range = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 4097, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []>
module {}

// -----

// expected-error@+1 {{min}}
#log_zero = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "log", jit_mode = "align16", residual_guards = []>
module {}

// -----

// expected-error@+1 {{residual}}
#bad_residual = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = [42 : i64]>
module {}

// -----

func.func @residual_out_of_bounds(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{operand guard index is out of bounds}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[]] case_ids = [7] route_map = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none", residual_guards = [#tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.int_range_guard<lower = 0, upper = 32>>]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

func.func @residual_range_float(%m: i64, %f: f64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{int_range_guard requires an integer or TVM FFI int/bool operand}}
  %r = tvm_ffi_api.triton_dispatch (%m, %f) : (i64, f64) cases = [[]] case_ids = [7] route_map = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none", residual_guards = [#tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.int_range_guard<lower = 0, upper = 32>>]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

func.func @residual_dtype_integer(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{dtype specialization requires a tensor operand}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[]] case_ids = [7] route_map = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none", residual_guards = [#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.variable_specialization<kind = !llvm.ptr, dtype_code = 2, dtype_bits = 32, dtype_lanes = 1>>]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

func.func @route_operand_i128(%m: i128, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  // expected-error@+1 {{route_map operand integer width must not exceed 64 bits}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i128) cases = [[]] case_ids = [7] route_map = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return
}

// -----

// expected-error@+1 {{max_value must not exceed INT32_MAX}}
#large_domain = #tvm_ffi_api.route_map<site = "routes", operand_index = 0, min_value = 0, max_value = 2147483648, strategy = "exact", jit_mode = "none", residual_guards = []>
module {}
