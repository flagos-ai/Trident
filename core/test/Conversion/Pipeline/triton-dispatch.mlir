// RUN: trident-core-opt %s --trident-lowering-pipeline --verify-each | FileCheck %s --implicit-check-not="!tvm_ffi_" --implicit-check-not="dlpack." --implicit-check-not="unrealized_conversion_cast"

// CHECK: llvm.mlir.global internal @__trident_route_map_pipeline_routes(#llvm.zero)
// CHECK-LABEL: llvm.func @two_cases(
// CHECK: llvm.cond_br
// CHECK: gpu.launch_func
// CHECK: gpu.launch_func
// CHECK: llvm.return
module attributes {gpu.container_module} {
  gpu.binary @kernel [#gpu.object<#nvvm.target, "">]
  func.func @two_cases(%tensor: !tvm_ffi_api.tensor, %m: i64) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
    %r = tvm_ffi_api.triton_dispatch (%tensor, %m) : (!tvm_ffi_api.tensor, i64)
      cases = [[[#tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.int_range_guard<lower = 1, upper = 32>>, #tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.variable_specialization<kind = !llvm.ptr, divisibility = 16, dtype_code = 2, dtype_bits = 32, dtype_lanes = 1>>]], [[#tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.variable_specialization<kind = i64, exclude_one = true, not_divisible = 16, exclude_i32 = true>>]]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
      %tile = arith.constant 32 : i64
      %one = arith.constant 1 : i64
      %grid = arith.divui %m, %tile : i64
      %launch = tvm_ffi_api.kernel_launch @kernel::@entry
        blocks in (%grid, %one, %one) : i64 threads in (%tile, %one, %one)
        args (%tensor : !tvm_ffi_api.tensor #tvm_ffi_api.variable_specialization<kind = !llvm.ptr>, %m : i64 #tvm_ffi_api.variable_specialization<kind = i32>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
      tvm_ffi_api.dispatch_yield %launch : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    }, {
      %tile = arith.constant 128 : i64
      %one = arith.constant 1 : i64
      %grid = arith.divui %m, %tile : i64
      %launch = tvm_ffi_api.kernel_launch @kernel::@entry
        blocks in (%grid, %one, %one) : i64 threads in (%tile, %one, %one)
        args (%tensor : !tvm_ffi_api.tensor #tvm_ffi_api.variable_specialization<kind = !llvm.ptr>, %m : i64 #tvm_ffi_api.variable_specialization<kind = i64>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
      tvm_ffi_api.dispatch_yield %launch : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    }, {
      %ok = tvm_ffi_api.global.call "test.fallback"(%tensor) : (!tvm_ffi_api.tensor) -> !tvm_ffi_abi.bool
      %condition = tvm_ffi_abi.get %ok : !tvm_ffi_abi.bool -> i1
      %fallback = scf.if %condition -> (!tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
        %none = tvm_ffi_abi.constant.none
        %pure = tvm_ffi_monad.pure %none : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
        scf.yield %pure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
      } else {
        %fail = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
        scf.yield %fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
      }
      tvm_ffi_api.dispatch_yield %fallback : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    }
    return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }

// CHECK-LABEL: llvm.func @route_map(
// CHECK: llvm.call @trident_route_map_lookup
// CHECK: llvm.switch
// CHECK: 7:
// CHECK: 42:
// CHECK: llvm.return
func.func @route_map(%m: !tvm_ffi_abi.int) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.int) cases = [[], []] case_ids = [7, 42] route_map = #tvm_ffi_api.route_map<site = "pipeline_routes", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %none = tvm_ffi_api.global.call "test.route7"() : () -> !tvm_ffi_abi.none
    %pure = tvm_ffi_monad.pure %none : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %pure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %none = tvm_ffi_api.global.call "test.route42"() : () -> !tvm_ffi_abi.none
    %pure = tvm_ffi_monad.pure %none : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %pure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %none = tvm_ffi_api.global.call "test.route_fallback"() : () -> !tvm_ffi_abi.none
    %pure = tvm_ffi_monad.pure %none : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %pure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}
}
