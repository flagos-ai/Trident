// RUN: trident-core-opt %s --lower-tvm-ffi-api-kernel-launch --canonicalize | FileCheck %s
// CHECK-LABEL: func.func @packed
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: cf.cond_br
// CHECK: llvm.intr.ctlz
// CHECK: arith.shli
// CHECK: arith.ori
// CHECK: arith.cmpi eq
// CHECK: arith.select
// CHECK: arith.select
// CHECK: arith.shli
// CHECK: arith.ori
// CHECK: tvm_ffi_api.route.try_call
func.func @packed(%m: !tvm_ffi_abi.int, %n: !tvm_ffi_abi.int, %stride: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m, %n, %stride) : (!tvm_ffi_abi.int, !tvm_ffi_abi.int, !tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "multi", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 33554240, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 21>, #tvm_ffi_api.route_field<operand_index = 1, min_value = 1, max_value = 2147483647, strategy = "log", jit_mode = "align16", bit_offset = 21, bit_width = 7>, #tvm_ffi_api.route_field<operand_index = 2, min_value = -2147483648, max_value = 2147483647, strategy = "jit_only", jit_mode = "align16_one", bit_offset = 28, bit_width = 2>], residual_guards = [], schema_indices = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// CHECK-LABEL: func.func @jit_alignment
// CHECK: arith.andi
// CHECK: arith.cmpi eq
// CHECK: arith.extui
// CHECK: tvm_ffi_api.route.try_call
func.func @jit_alignment(%m: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.int) cases = [] function_route = #tvm_ffi_api.function_route<site = "jit_alignment", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = -2147483648, max_value = 2147483647, strategy = "jit_only", jit_mode = "align16", bit_offset = 0, bit_width = 1>], residual_guards = [], schema_indices = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}
