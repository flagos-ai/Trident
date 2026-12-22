// RUN: trident-core-opt %s --trident-lowering-pipeline --verify-each | FileCheck %s --implicit-check-not="!tvm_ffi_" --implicit-check-not="tvm_ffi_api." --implicit-check-not="tvm_ffi_abi." --implicit-check-not="tvm_ffi_monad." --implicit-check-not="unrealized_conversion_cast" --implicit-check-not="gpu.launch_func" --implicit-check-not="__trident_get_routes" --implicit-check-not="__assert_fail" --implicit-check-not="trident_route_try_call" --implicit-check-not="trident_route_hash" --implicit-check-not="trident_route_install("

// CHECK-DAG: llvm.mlir.global internal @__trident_function_route_pipeline_functions
// CHECK-DAG: llvm.func @trident_route_lookup_v3
// CHECK-DAG: llvm.func @trident_route_install_v3
// CHECK-DAG: llvm.func @trident_route_clear
// CHECK-DAG: llvm.func @__tvm_ffi_install_pipeline_functions
// CHECK-DAG: llvm.func @__tvm_ffi_clear_pipeline_functions
// CHECK-DAG: llvm.func @host(
// CHECK-DAG: llvm.call @trident_route_lookup_v3
// CHECK-DAG: llvm.call @trident_route_release_v3
// CHECK-DAG: llvm.call @trident_route_install_v3
// CHECK-DAG: llvm.call @trident_route_clear
module {
  func.func @host(%m: !tvm_ffi_abi.int, %n: !tvm_ffi_abi.int) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
    %r = tvm_ffi_api.triton_dispatch (%m, %n) : (!tvm_ffi_abi.int, !tvm_ffi_abi.int)
      cases = [] function_route = #tvm_ffi_api.function_route<site = "pipeline_functions", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 2147483647, strategy = "align32", jit_mode = "align16">, #tvm_ffi_api.route_field<operand_index = 1, min_value = 0, max_value = 9223372036854775807, strategy = "exact", jit_mode = "none">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    ^bb0(%learn: i1, %w0: i64, %w1: i64):
      %learn_arg = tvm_ffi_abi.to %learn : i1 -> !tvm_ffi_abi.bool
      %arg0 = tvm_ffi_abi.to %w0 : i64 -> !tvm_ffi_abi.int
      %arg1 = tvm_ffi_abi.to %w1 : i64 -> !tvm_ffi_abi.int
      %none = tvm_ffi_api.global.call "test.function_route_fallback"(%learn_arg, %arg0, %arg1) : (!tvm_ffi_abi.bool, !tvm_ffi_abi.int, !tvm_ffi_abi.int) -> !tvm_ffi_abi.none
      %pure = tvm_ffi_monad.pure %none : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
      tvm_ffi_api.dispatch_yield %pure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    }, {
    ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
      %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
      tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    }
    return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
}
