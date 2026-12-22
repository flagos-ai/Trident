// RUN: trident-core-opt %s --lower-tvm-ffi-api-kernel-launch --verify-diagnostics
module {
  tvm_ffi_api.func @install_collision(!tvm_ffi_abi.int, !tvm_ffi_api.any) -> !tvm_ffi_abi.none
  func.func @host(%m: !tvm_ffi_abi.int) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
    // expected-error @+2 {{function route cold entry symbol collision: install_collision}}
    // expected-error @+1 {{failed to legalize operation}}
    %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "collision", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 32, strategy = "exact", jit_mode = "none">], residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    ^bb0(%learn: i1, %key: i64):
      %none = tvm_ffi_abi.constant.none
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
