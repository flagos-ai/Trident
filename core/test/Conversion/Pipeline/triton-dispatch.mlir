// RUN: trident-core-opt %s --trident-lowering-pipeline --verify-each | FileCheck %s --implicit-check-not="!tvm_ffi_" --implicit-check-not="dlpack." --implicit-check-not="unrealized_conversion_cast" --implicit-check-not="trident_route_try_call"

#exact = #tvm_ffi_api.integer_classification<operand_index = 1, bucket = "exact", min_value = -2147483648, max_value = 2147483647>
#ptr = #tvm_ffi_api.tensor_classification<operand_index = 0, include_dtype = true, divisibility = 16>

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

  // A second site has its own map and shares the module loader.
  func.func @other(%tensor: !tvm_ffi_abi.tensor, %m: !tvm_ffi_abi.int) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
    %r = tvm_ffi_api.triton_dispatch (%tensor, %m) : (!tvm_ffi_abi.tensor, !tvm_ffi_abi.int)
      function_route = #tvm_ffi_api.function_route<site = "other", fields = [#exact, #ptr]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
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

// CHECK-LABEL: llvm.func @__tvm_ffi___trident_load_kernel(
// CHECK: llvm.mlir.addressof @mgpuModuleUnload
// CHECK: llvm.call @trident_kernel_args
// CHECK: llvm.call @mgpuSetDefaultDevice
// CHECK: %[[MOD:[0-9]+]] = llvm.call @mgpuModuleLoad
// CHECK: %[[FN:[0-9]+]] = llvm.call @mgpuModuleGetFunction(%[[MOD]],
// CHECK: llvm.call @trident_kernel_entry_create(%[[MOD]], %[[FN]],
// CHECK: llvm.call @trident_kernel_error
// CHECK: llvm.call @mgpuModuleUnload(%[[MOD]])
// CHECK-NEXT: {{.*}}llvm.call @trident_kernel_error
// CHECK: llvm.call @mgpuModuleUnload(%[[MOD]])
// CHECK-NOT: llvm.func @__tvm_ffi___trident_load_kernel(
