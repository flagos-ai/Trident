// RUN: trident-core-opt %s --split-input-file --verify-diagnostics

// -----
// expected-error@+1 {{schema_indices must not contain duplicates}}
#bad = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [1, 1]>
module {}

// -----
// expected-error@+1 {{schema_indices must be nonnegative}}
#bad = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [-1]>
module {}

// -----
// expected-error@+1 {{site must be nonempty}}
#bad = #tvm_ffi_api.function_route<site = "", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [1]>
module {}

// -----
// expected-error@+1 {{strategy must be align32, log, exact, or jit_only}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "invalid", jit_mode = "align16", bit_offset = 0, bit_width = 63>
module {}

// -----
func.func @function_route(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route schema_index is out of bounds}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [2]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @function_route(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route schema operands must be TVM FFI C ABI types}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [0]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @function_route(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route operand_index is out of bounds}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 3, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [1]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @function_route(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route fallback must have exactly (i1, i64) block arguments}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [1]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @function_route(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{region count must equal cases count plus one trailing fallback}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [[]] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [1]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @function_route(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{route_map and function_route are mutually exclusive}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [] route_map = #tvm_ffi_api.route_map<site = "old", operand_index = 0, min_value = 0, max_value = 4096, strategy = "exact", jit_mode = "none", residual_guards = []> function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [1]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @bad_install_key(%map: !tvm_ffi_abi.route_map_ref, %key: i32, %fn: !tvm_ffi_api.function) {
  // expected-error@+1 {{operand #1 must be 64-bit signless integer}}
  %r = tvm_ffi_api.route.install %map, %key, %fn : (!tvm_ffi_abi.route_map_ref, i32, !tvm_ffi_api.function) -> i32
  return
}

// -----
// expected-error@+1 {{max_code exceeds bit_width capacity}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = -9223372036854775808, max_value = 0, strategy = "exact", jit_mode = "align16", bit_offset = 0, bit_width = 63>
module {}

// -----
// expected-error@+1 {{fields must be nonempty}}
#bad = #tvm_ffi_api.function_route<site = "multi", fields = [], residual_guards = [], schema_indices = []>
module {}

// -----
// expected-error@+1 {{each fields element must be a route_field}}
#bad = #tvm_ffi_api.function_route<site = "multi", fields = [42 : i64], residual_guards = [], schema_indices = []>
module {}

// -----
// expected-error@+1 {{fields must not contain duplicate operand_index}}
#bad = #tvm_ffi_api.function_route<site = "multi", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 1>, #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 1, bit_width = 1>], residual_guards = [], schema_indices = []>
module {}

// -----
// expected-error@+1 {{fields bit ranges must not overlap}}
#bad = #tvm_ffi_api.function_route<site = "multi", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 1>, #tvm_ffi_api.route_field<operand_index = 1, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 1>], residual_guards = [], schema_indices = []>
module {}

// -----
// expected-error@+1 {{max_code exceeds bit_width capacity}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 2, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 1>
module {}

// -----
// expected-error@+1 {{max_code exceeds bit_width capacity}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "align16", bit_offset = 0, bit_width = 1>
module {}

// -----
// expected-error@+1 {{max_code exceeds bit_width capacity}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "jit_only", jit_mode = "align16_one", bit_offset = 0, bit_width = 1>
module {}

// -----
// expected-error@+1 {{bit range must fit within 63 bits}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 63, bit_width = 1>
module {}

// -----
// expected-error@+1 {{bit range must fit within 63 bits}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 64>
module {}

// -----
// expected-error@+1 {{bit range must fit within 63 bits}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 9223372036854775807, bit_width = 1>
module {}

// -----
// expected-error@+1 {{operand_index must be nonnegative}}
#bad = #tvm_ffi_api.route_field<operand_index = -1, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 1>
module {}

// -----
// expected-error@+1 {{min_value must be no greater than max_value}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 2, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 1>
module {}

// -----
// expected-error@+1 {{log strategy requires min_value >= 1}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "log", jit_mode = "none", bit_offset = 0, bit_width = 1>
module {}

// -----
// expected-error@+1 {{align32 strategy requires min_value >= 0}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = -1, max_value = 1, strategy = "align32", jit_mode = "none", bit_offset = 0, bit_width = 1>
module {}

// -----
// expected-error@+1 {{jit_only requires jit_mode align16 or align16_one}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "jit_only", jit_mode = "none", bit_offset = 0, bit_width = 1>
module {}

// -----
// expected-error@+1 {{jit_mode must be none or align16}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "align16_one", bit_offset = 0, bit_width = 1>
module {}

// -----
// expected-error@+1 {{max_value must not exceed INT32_MAX}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 2147483648, strategy = "align32", jit_mode = "none", bit_offset = 0, bit_width = 63>
module {}

// -----
// expected-error@+1 {{max_code exceeds bit_width capacity}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = -9223372036854775808, max_value = 9223372036854775807, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 63>
module {}

// -----
func.func @invalid_second_field(%m: i64, %n: f64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route requires an integer or TVM FFI int/bool operand}}
  %r = tvm_ffi_api.triton_dispatch (%m, %n) : (i64, f64) cases = [] function_route = #tvm_ffi_api.function_route<site = "second", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 1>, #tvm_ffi_api.route_field<operand_index = 1, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 1, bit_width = 1>], residual_guards = [], schema_indices = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @invalid_second_field(%m: i64, %n: i128, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route operand integer width must not exceed 64 bits}}
  %r = tvm_ffi_api.triton_dispatch (%m, %n) : (i64, i128) cases = [] function_route = #tvm_ffi_api.function_route<site = "second", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 1>, #tvm_ffi_api.route_field<operand_index = 1, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 1, bit_width = 1>], residual_guards = [], schema_indices = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @invalid_second_field(%m: i64, %n: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route operand_index is out of bounds}}
  %r = tvm_ffi_api.triton_dispatch (%m, %n) : (i64, i64) cases = [] function_route = #tvm_ffi_api.function_route<site = "second", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 1>, #tvm_ffi_api.route_field<operand_index = 2, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none", bit_offset = 1, bit_width = 1>], residual_guards = [], schema_indices = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}
