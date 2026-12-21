// RUN: trident-core-opt %s --verify-each | trident-core-opt --verify-each | FileCheck %s
// CHECK-LABEL: @function_route
// CHECK: function_route = #tvm_ffi_api.function_route<site = "functions"
// CHECK: ^bb0(%{{.*}}: i1, %{{.*}}: i64):
// CHECK: ^bb0(%{{.*}}: !llvm.ptr, {{.*}}: !llvm.ptr, %{{.*}}: i64):
// CHECK: tvm_ffi_api.dispatch_yield
func.func @function_route(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) function_route = #tvm_ffi_api.function_route<site = "functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// The largest safely encodable exact ranges remain valid.
// CHECK-LABEL: @exact_boundaries
func.func private @exact_boundaries() attributes {
  plain = #tvm_ffi_api.function_route<site = "plain", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = -9223372036854775808, max_value = -1, strategy = "exact", jit_mode = "none">], residual_guards = []>,
  aligned = #tvm_ffi_api.function_route<site = "aligned", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = -9223372036854775808, max_value = -4611686018427387905, strategy = "exact", jit_mode = "align16">], residual_guards = []>
}

// CHECK-LABEL: @multi_boundaries
func.func private @multi_boundaries() attributes {
  full_ranges = #tvm_ffi_api.function_route<site = "multi", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 2147483647, strategy = "align32", jit_mode = "align16">, #tvm_ffi_api.route_field<operand_index = 1, min_value = 0, max_value = 2147483647, strategy = "align32", jit_mode = "align16">, #tvm_ffi_api.route_field<operand_index = 2, min_value = 0, max_value = 2147483647, strategy = "align32", jit_mode = "align16">], residual_guards = []>,
  one = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "align32", jit_mode = "none">,
  log_one = #tvm_ffi_api.route_field<operand_index = 0, min_value = 1, max_value = 1, strategy = "log", jit_mode = "none">,
  jit = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 1, strategy = "jit_only", jit_mode = "align16">
}
