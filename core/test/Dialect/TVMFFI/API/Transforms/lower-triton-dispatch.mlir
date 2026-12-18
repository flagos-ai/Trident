// RUN: trident-core-opt %s --split-input-file --lower-tvm-ffi-api-kernel-launch --verify-each | FileCheck %s --implicit-check-not="tvm_ffi_api.triton_dispatch" --implicit-check-not="tvm_ffi_api.dispatch_yield" --implicit-check-not="tvm_ffi_api.kernel_launch"

// CHECK-LABEL: func.func @two_cases(
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: dlpack.tensor.dtype
// CHECK: llvm.ptrtoint
// CHECK: arith.remui
// CHECK-NOT: arith.divui
// CHECK: scf.if
// CHECK: arith.divui
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: scf.if
// CHECK: arith.trunci
// CHECK: tvm_ffi_abi.native_kernel_launch
// CHECK: tvm_ffi_monad.fail
// CHECK: } else {
// CHECK: arith.cmpi slt
// CHECK: arith.cmpi sgt
// CHECK: arith.ori
// CHECK: arith.remsi
// CHECK-NOT: arith.divui
// CHECK: scf.if
// CHECK: arith.divui
// CHECK: tvm_ffi_abi.native_kernel_launch
// CHECK: } else {
// CHECK: tvm_ffi_api.global.call "test.fallback"
// CHECK: scf.if
// CHECK: tvm_ffi_monad.pure
// CHECK: tvm_ffi_monad.fail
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
}

// -----
// CHECK-LABEL: func.func @multi_clause(
// CHECK: arith.cmpi eq
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: arith.remsi
// CHECK: arith.cmpi eq
// CHECK: arith.cmpf oeq
// CHECK: tvm_ffi_abi.constant.none
// CHECK: tvm_ffi_abi.eq
// CHECK: arith.ori
// CHECK: arith.extui
// CHECK: arith.remsi
// CHECK: arith.cmpi sge
// CHECK: arith.ori
// CHECK: scf.if
func.func @multi_clause(%m: i64, %b: i1, %f: f64, %none: !tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m, %b, %f, %none) : (i64, i1, f64, !tvm_ffi_abi.none) cases = [[[#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 1, upper = 1>>, #tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.variable_specialization<kind = i32, is_unsigned = true, exclude_one = true, divisibility = 16>>], [#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = -64, upper = 64>>, #tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.constant_specialization<value = true>>, #tvm_ffi_api.operand_guard<index = 2, guard = #tvm_ffi_api.constant_specialization<value = 1.0 : f64>>, #tvm_ffi_api.operand_guard<index = 3, guard = #tvm_ffi_api.constant_specialization<value = unit>>], [#tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.variable_specialization<kind = i1, exclude_one = true, not_divisible = 16>>, #tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.variable_specialization<kind = i64, is_unsigned = true>>]]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %p = tvm_ffi_monad.pure %none : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %p : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}
// -----
// CHECK-LABEL: func.func @fallback_only(
// CHECK-NOT: scf.if
// CHECK: tvm_ffi_monad.fail
// CHECK: return
func.func @fallback_only() -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch () : () cases = [] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
// Divisors outside signed i64 must never become a negative signed remainder
// divisor: 2^63 matches zero or INT64_MIN, larger divisors match only zero.
// CHECK-LABEL: func.func @large_unsigned_divisors(
// CHECK-NOT: arith.remsi
// CHECK: arith.constant -9223372036854775808 : i64
// CHECK: arith.cmpi eq
// CHECK: arith.ori
// CHECK: scf.if
// CHECK: } else {
// CHECK-NOT: arith.remsi
// CHECK: arith.cmpi eq
// CHECK: arith.xori
// CHECK: scf.if
// CHECK-NOT: arith.remsi
// CHECK: return
func.func @large_unsigned_divisors(%m: i64) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64)
    cases = [
      [[#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.variable_specialization<kind = i64, divisibility = 9223372036854775808>>]],
      [[#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.variable_specialization<kind = i64, not_divisible = 18446744073709551615>>]]
    ] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %fail = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %fail = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %fail = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
// Each tuning guard is paired with its own JIT guard before the clause OR.
// CHECK-LABEL: func.func @paired_clauses(
// CHECK-SAME: %[[M:[a-zA-Z0-9_]+]]: i64, %[[J:[a-zA-Z0-9_]+]]: i64
// CHECK: %[[T1:[a-zA-Z0-9_]+]] = arith.cmpi eq, %[[M]],
// CHECK: %[[T1_ACC:[a-zA-Z0-9_]+]] = arith.andi %{{[a-zA-Z0-9_]+}}, %[[T1]] : i1
// CHECK: %[[J1:[a-zA-Z0-9_]+]] = arith.cmpi eq, %[[J]],
// CHECK: %[[CLAUSE1:[a-zA-Z0-9_]+]] = arith.andi %[[T1_ACC]], %[[J1]] : i1
// CHECK: %[[T2:[a-zA-Z0-9_]+]] = arith.cmpi eq, %[[M]],
// CHECK: %[[T2_ACC:[a-zA-Z0-9_]+]] = arith.andi %{{[a-zA-Z0-9_]+}}, %[[T2]] : i1
// CHECK: %[[J2:[a-zA-Z0-9_]+]] = arith.cmpi eq, %[[J]],
// CHECK: %[[CLAUSE2:[a-zA-Z0-9_]+]] = arith.andi %[[T2_ACC]], %[[J2]] : i1
// CHECK: %[[CASE:[a-zA-Z0-9_]+]] = arith.ori %[[CLAUSE1]], %[[CLAUSE2]] : i1
// CHECK: scf.if %[[CASE]]
func.func @paired_clauses(%m: i64, %j: i64) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m, %j) : (i64, i64)
    cases = [[
      [#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 16, upper = 16>>,
       #tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.constant_specialization<value = 1 : i64>>],
      [#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 4096, upper = 4096>>,
       #tvm_ffi_api.operand_guard<index = 1, guard = #tvm_ffi_api.constant_specialization<value = 2 : i64>>]
    ]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %fail = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %fail = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
// CHECK-LABEL: func.func @route_align32(
// CHECK: scf.execute_region
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: arith.shrui
// CHECK: arith.select
// CHECK: arith.shli
// CHECK: tvm_ffi_abi.route_map.get "route_align32_table"
// CHECK: %[[CID:[a-zA-Z0-9_]+]] = tvm_ffi_abi.route_map.lookup
// CHECK: scf.yield %[[CID]]
// CHECK: arith.cmpi eq, %[[LOOKUP:[a-zA-Z0-9_]+]]
// CHECK: scf.if
// CHECK: scf.yield %[[LOOKUP]]
// CHECK: cf.switch
// CHECK: default: ^[[ERROR:bb[0-9]+]]
// CHECK-DAG: 0:
// CHECK-DAG: 7:
// CHECK-DAG: 42:
// CHECK: scf.yield
// CHECK: ^[[ERROR]]:
// CHECK: tvm_ffi_monad.fail
// CHECK: scf.yield
func.func @route_align32(%m: i64) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[], [[#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 1, upper = 32>>]]] case_ids = [7, 42] route_map = #tvm_ffi_api.route_map<site = "route_align32_table", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = [#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 0, upper = 4096>>]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// Two dispatches borrow the same module-global route map.
// CHECK-LABEL: func.func @route_shared(
// CHECK: tvm_ffi_abi.route_map.get "route_align32_table"
// CHECK: tvm_ffi_abi.route_map.lookup
// CHECK: cf.switch
func.func @route_shared(%m: i64) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[], [[#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 1, upper = 32>>]]] case_ids = [7, 42] route_map = #tvm_ffi_api.route_map<site = "route_align32_table", operand_index = 0, min_value = 0, max_value = 4096, strategy = "align32", jit_mode = "align16", residual_guards = [#tvm_ffi_api.operand_guard<index = 0, guard = #tvm_ffi_api.int_range_guard<lower = 0, upper = 4096>>]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
// CHECK-LABEL: func.func @route_log(
// CHECK: scf.execute_region
// CHECK: tvm_ffi_abi.get
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: llvm.intr.ctlz
// CHECK: tvm_ffi_abi.route_map.get "route_log_table"
// CHECK: tvm_ffi_abi.route_map.lookup
// CHECK: cf.switch
// CHECK: default: ^[[ERROR:bb[0-9]+]]
// CHECK-DAG: 0:
// CHECK-DAG: 7:
// CHECK-DAG: 42:
// CHECK: scf.yield
func.func @route_log(%m: !tvm_ffi_abi.int) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.int) cases = [[], []] case_ids = [7, 42] route_map = #tvm_ffi_api.route_map<site = "route_log_table", operand_index = 0, min_value = 1, max_value = 4096, strategy = "log", jit_mode = "none", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
// CHECK-LABEL: func.func @route_exact(
// CHECK: scf.execute_region
// CHECK: arith.ext{{si|ui}}
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: tvm_ffi_abi.route_map.get "route_exact_table"
// CHECK: tvm_ffi_abi.route_map.lookup
// CHECK: cf.switch
// CHECK: default: ^[[ERROR:bb[0-9]+]]
// CHECK-DAG: 0:
// CHECK-DAG: 7:
// CHECK-DAG: 42:
// CHECK: scf.yield
func.func @route_exact(%m: i32) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (i32) cases = [[], []] case_ids = [7, 42] route_map = #tvm_ffi_api.route_map<site = "route_exact_table", operand_index = 0, min_value = 0, max_value = 4096, strategy = "exact", jit_mode = "none", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// -----
// CHECK-LABEL: func.func @route_bool(
// CHECK: scf.execute_region
// CHECK: tvm_ffi_abi.get
// CHECK: arith.ext{{si|ui}}
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sle
// CHECK: tvm_ffi_abi.route_map.get "route_bool_table"
// CHECK: tvm_ffi_abi.route_map.lookup
// CHECK: cf.switch
// CHECK: default: ^[[ERROR:bb[0-9]+]]
// CHECK-DAG: 0:
// CHECK-DAG: 7:
// CHECK-DAG: 42:
// CHECK: scf.yield
func.func @route_bool(%m: !tvm_ffi_abi.bool) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.bool) cases = [[], []] case_ids = [7, 42] route_map = #tvm_ffi_api.route_map<site = "route_bool_table", operand_index = 0, min_value = 0, max_value = 4096, strategy = "exact", jit_mode = "none", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }, {
    %failed = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_api.dispatch_yield %failed : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}
