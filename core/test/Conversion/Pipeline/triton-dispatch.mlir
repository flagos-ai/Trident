// RUN: trident-core-opt %s --trident-lowering-pipeline --verify-each | FileCheck %s --implicit-check-not="!tvm_ffi_" --implicit-check-not="dlpack." --implicit-check-not="unrealized_conversion_cast" --implicit-check-not="trident_route_try_call"

#exact = #tvm_ffi_api.route_field<operand_index = 1, min_value = -2147483648, max_value = 2147483647, strategy = "exact", jit_mode = "none">
#ptr = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "tensor_dtype_align16", jit_mode = "align16">

module attributes {gpu.container_module} {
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
      function_route = #tvm_ffi_api.function_route<site = "mixed", fields = [#exact, #ptr]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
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
