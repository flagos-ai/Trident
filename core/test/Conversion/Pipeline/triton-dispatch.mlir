// RUN: trident-core-opt %s --trident-lowering-pipeline --verify-each | FileCheck %s --implicit-check-not="!tvm_ffi_" --implicit-check-not="dlpack." --implicit-check-not="unrealized_conversion_cast" --implicit-check-not="trident_route_try_call"

#exact = #tvm_ffi_api.route_field<operand_index = 1, min_value = -2147483648, max_value = 2147483647, strategy = "exact", jit_mode = "none">
#ptr = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "ptr_align16", jit_mode = "align16">
#dtype = #tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.variable_specialization<kind = !llvm.ptr, dtype_code = 2, dtype_bits = 32, dtype_lanes = 1>>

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

  // CHECK-LABEL: llvm.func @exact_pointer(
  // CHECK: llvm.cond_br
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.and
  // CHECK: llvm.icmp "eq"
  // CHECK: llvm.zext
  // CHECK: llvm.xor
  // CHECK: llvm.mul
  // CHECK: llvm.call @trident_route_lookup_v3
  func.func @exact_pointer(%tensor: !tvm_ffi_abi.tensor, %m: !tvm_ffi_abi.int) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
    %r = tvm_ffi_api.triton_dispatch (%tensor, %m) : (!tvm_ffi_abi.tensor, !tvm_ffi_abi.int)
      cases = [] function_route = #tvm_ffi_api.function_route<site = "mixed", fields = [#exact, #ptr], residual_guards = [#dtype]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    ^bb0(%learn: i1, %exact: i64, %alignment: i64):
      %fail = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
      tvm_ffi_api.dispatch_yield %fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    }, {
    ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
      %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
      tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    }
    return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
}
