// RUN: trident-core-opt %s --verify-each | trident-core-opt --verify-each | FileCheck %s
// CHECK-LABEL: @function_route
// CHECK: function_route = <site = "functions"
// CHECK: ^bb0(%{{.*}}: i1, %{{.*}}: i64):
func.func @function_route(%m: i64, %arg: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m, %arg) : (i64, !tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = [1]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// The largest safely encodable exact ranges remain valid.
// CHECK-LABEL: @exact_boundaries
func.func private @exact_boundaries() attributes {
  plain = #tvm_ffi_api.function_route<site = "plain", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = -9223372036854775808, max_value = -1, strategy = "exact", jit_mode = "none", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = []>,
  aligned = #tvm_ffi_api.function_route<site = "aligned", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = -9223372036854775808, max_value = -4611686018427387905, strategy = "exact", jit_mode = "align16", bit_offset = 0, bit_width = 63>], residual_guards = [], schema_indices = []>
}

// CHECK-LABEL: @multi_boundaries
func.func private @multi_boundaries() attributes {
  packed = #tvm_ffi_api.function_route<site = "multi", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 33554240, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 21>, #tvm_ffi_api.route_field<operand_index = 1, min_value = 0, max_value = 33554240, strategy = "align32", jit_mode = "align16", bit_offset = 21, bit_width = 21>, #tvm_ffi_api.route_field<operand_index = 2, min_value = 0, max_value = 33554240, strategy = "align32", jit_mode = "align16", bit_offset = 42, bit_width = 21>], residual_guards = [], schema_indices = []>,
  one = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "align32", jit_mode = "none", bit_offset = 0, bit_width = 1>,
  log_one = #tvm_ffi_api.route_field<operand_index = 0, min_value = 1, max_value = 1, strategy = "log", jit_mode = "none", bit_offset = 0, bit_width = 1>,
  jit = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "jit_only", jit_mode = "align16", bit_offset = 0, bit_width = 1>
}
