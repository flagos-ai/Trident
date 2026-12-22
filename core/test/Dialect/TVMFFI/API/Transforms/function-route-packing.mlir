// RUN: trident-core-opt %s --lower-tvm-ffi-api-kernel-launch --canonicalize | FileCheck %s
// RUN: trident-core-opt %s --lower-tvm-ffi-api-kernel-launch | FileCheck %s --check-prefix=HASH --implicit-check-not="route_hash"

// HASH-LABEL: func.func @multi_word
// HASH: cf.cond_br {{.*}} : i1, i64, i64, i64)
// HASH-DAG: %[[SEED:.*]] = arith.constant -3750763034362895578 : i64
// HASH-DAG: %[[PRIME:.*]] = arith.constant 1099511628211 : i64
// HASH: %[[X0:.*]] = arith.xori %[[SEED]], %[[W0:[a-zA-Z0-9_]+]] : i64
// HASH: %[[H0:.*]] = arith.muli %[[X0]], %[[PRIME]]
// HASH: %[[X1:.*]] = arith.xori %[[H0]], %[[W1:[a-zA-Z0-9_]+]] : i64
// HASH: %[[H1:.*]] = arith.muli %[[X1]], %[[PRIME]]
// HASH: %[[X2:.*]] = arith.xori %[[H1]], %[[W2:[a-zA-Z0-9_]+]] : i64
// HASH: %[[H2:.*]] = arith.muli %[[X2]], %[[PRIME]]
// HASH: %[[SHIFT:.*]] = arith.constant 32 : i64
// HASH: %[[HIGH:.*]] = arith.shrui %[[H2]], %[[SHIFT]]
// HASH: %[[HASH:.*]] = arith.xori %[[H2]], %[[HIGH]]
// HASH: tvm_ffi_abi.route.lookup %{{.*}}, %[[HASH]], %[[W0]], %[[W1]], %[[W2]] :
// HASH: cf.cond_br {{.*}}, %[[W0]], %[[W1]], %[[W2]] : i1, i64, i64, i64)

// CHECK-LABEL: func.func @multi_word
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
// CHECK: arith.xori
// CHECK: arith.muli
// CHECK: arith.xori
// CHECK: arith.muli
// CHECK: arith.xori
// CHECK: arith.muli
// CHECK: arith.shrui
// CHECK: arith.xori
// CHECK: tvm_ffi_abi.route.lookup {{.*}} : (!tvm_ffi_abi.route_map_ref, i64, i64, i64, i64) -> (i32, !llvm.ptr, !llvm.ptr,
// CHECK: cf.cond_br
func.func @multi_word(%m: !tvm_ffi_abi.int, %n: !tvm_ffi_abi.int, %stride: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m, %n, %stride) : (!tvm_ffi_abi.int, !tvm_ffi_abi.int, !tvm_ffi_abi.int) function_route = #tvm_ffi_api.function_route<site = "multi", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 2147483647, strategy = "align32", jit_mode = "align16">, #tvm_ffi_api.route_field<operand_index = 1, min_value = 1, max_value = 2147483647, strategy = "log", jit_mode = "align16">, #tvm_ffi_api.route_field<operand_index = 2, min_value = -2147483648, max_value = 2147483647, strategy = "jit_only", jit_mode = "align16_one">]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %w0: i64, %w1: i64, %w2: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// CHECK-LABEL: func.func @jit_alignment
// CHECK: arith.andi
// CHECK: arith.cmpi eq
// CHECK: arith.extui
// CHECK: tvm_ffi_abi.route.lookup {{.*}} : (!tvm_ffi_abi.route_map_ref, i64, i64) -> (i32, !llvm.ptr, !llvm.ptr,
// CHECK: cf.cond_br
func.func @jit_alignment(%m: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.int) function_route = #tvm_ffi_api.function_route<site = "jit_alignment", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = -2147483648, max_value = 2147483647, strategy = "jit_only", jit_mode = "align16">]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %key: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// HASH-LABEL: func.func @exact_pointer
// HASH: %[[M:.*]] = arith.extsi {{.*}} : i32 to i64
// HASH: arith.cmpi sge, %[[M]]
// HASH: arith.cmpi sle, %[[M]]
// HASH-NOT: arith.cmpi
// HASH: cf.cond_br
// HASH: %[[MIN:.*]] = arith.constant -2147483648 : i64
// HASH: %[[ROW:.*]] = arith.subi %[[M]], %[[MIN]]
// HASH: %[[SHIFTED:.*]] = arith.shli %[[ROW]],
// HASH: %[[EXACT:.*]] = arith.ori %[[SHIFTED]],
// HASH: tvm_ffi_api.tensor.dtype
// HASH: arith.extui {{.*}} : i8 to i64
// HASH: arith.extui {{.*}} : i16 to i64
// HASH: %[[OBJ:.*]] = tvm_ffi_api.get
// HASH: %[[VIEW:.*]] = tvm_ffi_abi.as %[[OBJ]]
// HASH: %[[DATA:.*]] = dlpack.tensor.data %[[VIEW]]
// HASH: %[[ADDR:.*]] = llvm.ptrtoint %[[DATA]] : !llvm.ptr to i64
// HASH: %[[MASK:.*]] = arith.constant 15 : i64
// HASH: %[[LOW:.*]] = arith.andi %[[ADDR]], %[[MASK]]
// HASH: %[[ZERO:.*]] = arith.constant 0 : i64
// HASH: %[[ALIGNED:.*]] = arith.cmpi eq, %[[LOW]], %[[ZERO]]
// HASH: %[[BIT:.*]] = arith.extui %[[ALIGNED]] : i1 to i64
// HASH: %[[PTR:.*]] = arith.ori {{.*}}, %[[BIT]]
// HASH: %[[P:.*]] = arith.constant 1099511628211 : i64
// HASH: %[[X:.*]] = arith.xori %{{.*}}, %[[EXACT]]
// HASH: %[[H:.*]] = arith.muli %[[X]], %[[P]]
// HASH: %[[Y:.*]] = arith.xori %[[H]], %[[PTR]]
// HASH: %[[G:.*]] = arith.muli %[[Y]], %[[P]]
// HASH: %[[HI:.*]] = arith.shrui %[[G]],
// HASH: %[[FINAL:.*]] = arith.xori %[[G]], %[[HI]]
// HASH: tvm_ffi_abi.route.lookup %{{.*}}, %[[FINAL]], %[[EXACT]], %[[PTR]] :
// HASH: cf.cond_br {{.*}}, %[[EXACT]], %[[PTR]] : i1, i64, i64)
#exact = #tvm_ffi_api.route_field<operand_index = 1, min_value = -2147483648, max_value = 2147483647, strategy = "exact", jit_mode = "align16">
#combined = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "tensor_dtype_align16", jit_mode = "align16">
#ptr = #tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "ptr_align16", jit_mode = "align16">
func.func @exact_pointer(%tensor: !tvm_ffi_api.tensor, %m: i32, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%tensor, %m) : (!tvm_ffi_api.tensor, i32)
    function_route = #tvm_ffi_api.function_route<site = "mixed", fields = [#exact, #combined]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %exact: i64, %alignment: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// HASH-LABEL: func.func @abi_tensor(
// HASH-SAME: %[[RAW:[a-zA-Z0-9_]+]]: !tvm_ffi_abi.tensor
// HASH: tvm_ffi_abi.get %[[RAW]]
// HASH: dlpack.tensor.data
// HASH: llvm.ptrtoint
// HASH: arith.andi
// HASH: arith.cmpi eq
// HASH: %[[WORD:.*]] = arith.extui
// HASH: tvm_ffi_abi.route.lookup {{.*}}, %[[WORD]] :
func.func @abi_tensor(%ptr: !tvm_ffi_abi.tensor, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%ptr) : (!tvm_ffi_abi.tensor)
    function_route = #tvm_ffi_api.function_route<site = "abi_tensor", fields = [#ptr]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %alignment: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// HASH-LABEL: func.func @singleton(
// HASH-NOT: tvm_ffi_abi.get
// HASH: arith.constant 0 : i64
// HASH: tvm_ffi_abi.route.lookup
func.func @singleton(%ptr: !tvm_ffi_abi.tensor, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%ptr) : (!tvm_ffi_abi.tensor)
    function_route = #tvm_ffi_api.function_route<site = "singleton", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "singleton", jit_mode = "none">]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %alignment: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// HASH-LABEL: func.func @dtype(
// HASH: tvm_ffi_api.tensor.dtype
// HASH-NOT: llvm.ptrtoint
// HASH: tvm_ffi_abi.route.lookup
func.func @dtype(%ptr: !tvm_ffi_abi.tensor, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%ptr) : (!tvm_ffi_abi.tensor)
    function_route = #tvm_ffi_api.function_route<site = "dtype", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 0, strategy = "tensor_dtype", jit_mode = "none">]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %alignment: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// HASH-LABEL: func.func @one(
// HASH-NOT: arith.cmpi sge
// HASH: arith.cmpi eq
// HASH: arith.ori
// HASH: arith.addi
// HASH: tvm_ffi_abi.route.lookup
func.func @one(%ptr: !tvm_ffi_abi.int, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%ptr) : (!tvm_ffi_abi.int)
    function_route = #tvm_ffi_api.function_route<site = "one", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 9223372036854775807, strategy = "jit_only", jit_mode = "one_only", lower_proven = true, abi_class = true>]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
  ^bb0(%learn: i1, %alignment: i64):
    tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
  ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
    %failure = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failure : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// HASH-LABEL: tvm_ffi_api.func @install_multi(
// HASH-SAME: {{.*}}: !tvm_ffi_abi.int, {{.*}}: !tvm_ffi_abi.int, {{.*}}: !tvm_ffi_abi.int, {{.*}}: !tvm_ffi_api.any)
// HASH: %[[A:.*]] = tvm_ffi_abi.get
// HASH: %[[B:.*]] = tvm_ffi_abi.get
// HASH: %[[C:.*]] = tvm_ffi_abi.get
// HASH: arith.constant -3750763034362895578 : i64
// HASH-COUNT-3: arith.muli
// HASH: arith.shrui
// HASH: %[[INSTALL_HASH:.*]] = arith.xori
// HASH: tvm_ffi_api.route.install_record %{{.*}}, %[[INSTALL_HASH]], %{{.*}}, %[[A]], %[[B]], %[[C]] :
