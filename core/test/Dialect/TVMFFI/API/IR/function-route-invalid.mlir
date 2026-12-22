// RUN: trident-core-opt %s --split-input-file --verify-diagnostics

// -----
// expected-error@+1 {{site must be nonempty}}
#bad = #tvm_ffi_api.function_route<site = "", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16">], residual_guards = []>
module {}

// -----
// expected-error@+1 {{strategy must be align32, log, exact, jit_only, or ptr_align16}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "invalid", jit_mode = "align16">
module {}

// -----
func.func @function_route(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route operand_index is out of bounds}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 3, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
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
func.func @function_route(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route fallback requires i1 followed by one i64 per field}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @fallback_only(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route requires empty cases and exactly two regions (fallback and hit)}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @nonempty_cases(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route requires empty cases and exactly two regions (fallback and hit)}}
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [[]] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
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
func.func @bad_install_hash(%map: !tvm_ffi_abi.route_map_ref, %hash: i32, %word: i64, %record: !tvm_ffi_api.any) {
  // expected-error@+1 {{operand #1 must be 64-bit signless integer}}
  %r = tvm_ffi_api.route.install_record %map, %hash, %record, %word : (!tvm_ffi_abi.route_map_ref, i32, !tvm_ffi_api.any, i64) -> i32
  return
}

// -----
// expected-error@+1 {{exact field code must fit in signed i64}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = -9223372036854775808, max_value = -4611686018427387904, strategy = "exact", jit_mode = "align16">
module {}

// -----
// expected-error@+1 {{fields must be nonempty}}
#bad = #tvm_ffi_api.function_route<site = "multi", fields = [], residual_guards = []>
module {}

// -----
// expected-error@+1 {{each fields element must be a route_field}}
#bad = #tvm_ffi_api.function_route<site = "multi", fields = [42 : i64], residual_guards = []>
module {}

// -----
// expected-error@+1 {{fields must not contain duplicate operand_index}}
#bad = #tvm_ffi_api.function_route<site = "multi", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">, #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">], residual_guards = []>
module {}

// -----
// expected-error@+1 {{operand_index must be nonnegative}}
#bad = #tvm_ffi_api.route_field<operand_index = -1, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">
module {}

// -----
// expected-error@+1 {{min_value must be no greater than max_value}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 2, max_value = 1, strategy = "exact", jit_mode = "none">
module {}

// -----
// expected-error@+1 {{log strategy requires min_value >= 1}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "log", jit_mode = "none">
module {}

// -----
// expected-error@+1 {{align32 strategy requires min_value >= 0}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = -1, max_value = 1, strategy = "align32", jit_mode = "none">
module {}

// -----
// expected-error@+1 {{jit_only requires jit_mode align16 or align16_one}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "jit_only", jit_mode = "none">
module {}

// -----
// expected-error@+1 {{jit_mode must be none or align16}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "align16_one">
module {}

// -----
// expected-error@+1 {{max_value must not exceed INT32_MAX}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 2147483648, strategy = "align32", jit_mode = "none">
module {}

// -----
// expected-error@+1 {{exact field code must fit in signed i64}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = -9223372036854775808, max_value = 9223372036854775807, strategy = "exact", jit_mode = "none">
module {}

// -----
func.func @invalid_second_field(%m: i64, %n: f64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route requires an integer or TVM FFI int/bool operand}}
  %r = tvm_ffi_api.triton_dispatch (%m, %n) : (i64, f64) cases = [] function_route = #tvm_ffi_api.function_route<site = "second", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">, #tvm_ffi_api.route_field<operand_index = 1, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %w0: i64, %w1: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @invalid_second_field(%m: i64, %n: i128, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route operand integer width must not exceed 64 bits}}
  %r = tvm_ffi_api.triton_dispatch (%m, %n) : (i64, i128) cases = [] function_route = #tvm_ffi_api.function_route<site = "second", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">, #tvm_ffi_api.route_field<operand_index = 1, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %w0: i64, %w1: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @invalid_second_field(%m: i64, %n: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route operand_index is out of bounds}}
  %r = tvm_ffi_api.triton_dispatch (%m, %n) : (i64, i64) cases = [] function_route = #tvm_ffi_api.function_route<site = "second", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">, #tvm_ffi_api.route_field<operand_index = 2, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %w0: i64, %w1: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @invalid_second_field(%m: i64, %n: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{function_route fallback requires i1 followed by one i64 per field}}
  %r = tvm_ffi_api.triton_dispatch (%m, %n) : (i64, i64) cases = [] function_route = #tvm_ffi_api.function_route<site = "second", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">, #tvm_ffi_api.route_field<operand_index = 1, min_value = 0, max_value = 1, strategy = "exact", jit_mode = "none">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %w0: i64, %w1: i32):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
func.func @empty_lookup(%map: !tvm_ffi_abi.route_map_ref, %hash: i64) {
  // expected-error@+1 {{requires at least one route word}}
  %status, %lease, %fn, %grid, %abi, %bx, %by, %bz, %cx, %cy, %cz, %shared, %kind, %device = tvm_ffi_abi.route.lookup %map, %hash : (!tvm_ffi_abi.route_map_ref, i64) -> (i32, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
  return
}

// -----
func.func @empty_install(%map: !tvm_ffi_abi.route_map_ref, %hash: i64, %record: !tvm_ffi_api.any) {
  // expected-error@+1 {{requires at least one route word}}
  %status = tvm_ffi_api.route.install_record %map, %hash, %record : (!tvm_ffi_abi.route_map_ref, i64, !tvm_ffi_api.any) -> i32
  return
}

// -----
func.func @empty_install(%map: !tvm_ffi_abi.route_map_ref, %hash: i64, %record: !tvm_ffi_abi.any) {
  // expected-error@+1 {{requires at least one route word}}
  %status = tvm_ffi_abi.route.install_record %map, %hash, %record : (!tvm_ffi_abi.route_map_ref, i64, !tvm_ffi_abi.any) -> i32
  return
}

// -----
// expected-error@+1 {{ptr_align16 requires jit_mode align16}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "ptr_align16", jit_mode = "none">
module {}

// -----
// expected-error@+1 {{ptr_align16 requires zero bounds}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = -1, max_value = 0, strategy = "ptr_align16", jit_mode = "align16">
module {}

// -----
// expected-error@+1 {{ptr_align16 requires zero bounds}}
#bad = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "ptr_align16", jit_mode = "align16">
module {}

// -----
#ptr = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "ptr_align16", jit_mode = "align16">
func.func @invalid_pointer(%m: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  // expected-error@+1 {{ptr_align16 requires a tensor or LLVM pointer operand}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "invalid", fields = [#ptr], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %word: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
!result = !tvm_ffi_monad.result<!tvm_ffi_abi.none>
#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "exact", jit_mode = "none">
func.func @bad_hit(%m: i64, %value: !result) -> !result {
  // expected-error@+1 {{function_route hit requires !llvm.ptr, ten i64 values, a !llvm.ptr lease and an i64 device}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [] function_route = #tvm_ffi_api.function_route<site = "bad_hit", fields = [#field], residual_guards = []> -> !result regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !result
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64):
    tvm_ffi_api.dispatch_yield %value : !result
  }
  return %r : !result
}

// -----
!result = !tvm_ffi_monad.result<!tvm_ffi_abi.none>
#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "exact", jit_mode = "none">
func.func @bad_hit(%m: i64, %value: !result) -> !result {
  // expected-error@+1 {{function_route hit requires !llvm.ptr, ten i64 values, a !llvm.ptr lease and an i64 device}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [] function_route = #tvm_ffi_api.function_route<site = "bad_hit", fields = [#field], residual_guards = []> -> !result regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !result
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: i64, %device: i64):
    tvm_ffi_api.dispatch_yield %value : !result
  }
  return %r : !result
}

// -----
!result = !tvm_ffi_monad.result<!tvm_ffi_abi.none>
#field = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "exact", jit_mode = "none">
func.func @bad_hit(%m: i64, %value: !result) -> !result {
  // expected-error@+1 {{function_route hit requires !llvm.ptr, ten i64 values, a !llvm.ptr lease and an i64 device}}
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [] function_route = #tvm_ffi_api.function_route<site = "bad_hit", fields = [#field], residual_guards = []> -> !result regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !result
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i32, %lease: !llvm.ptr, %device: i64):
    tvm_ffi_api.dispatch_yield %value : !result
  }
  return %r : !result
}
