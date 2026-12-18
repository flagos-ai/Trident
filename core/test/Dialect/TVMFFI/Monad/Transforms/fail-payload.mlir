// RUN: trident-core-opt %s --lower-tvm-ffi-monad --verify-each | FileCheck %s --implicit-check-not='tvm_ffi_monad.'

// CHECK-LABEL: @fail_payload
// CHECK: tvm_ffi_abi.constant.bool false
// CHECK: tvm_ffi_api.tuple.construct({{.*}}, %arg0)
func.func @fail_payload(%error: !tvm_ffi_api.any) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_monad.fail %error : !tvm_ffi_api.any : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// CHECK-LABEL: @first_failed
// CHECK: scf.if
// CHECK: } else {
// CHECK: %[[FIRST:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : !tvm_ffi_api.any
// CHECK: tvm_ffi_api.tuple.construct({{.*}}, %[[FIRST]])
func.func @first_failed(%a: !tvm_ffi_monad.result<!tvm_ffi_abi.none>, %b: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  %r = tvm_ffi_monad.bind %a, %b : (!tvm_ffi_monad.result<!tvm_ffi_abi.none>, !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
  ^bb0(%x: !tvm_ffi_abi.none, %y: !tvm_ffi_abi.none):
    %ok = tvm_ffi_monad.pure %x : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_monad.yield %ok : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}

// CHECK-LABEL: @multiple_failure_outputs
// CHECK: } else {
// CHECK: %[[PAYLOAD:.*]] = arith.select
// CHECK: tvm_ffi_api.tuple.construct({{.*}}, %[[PAYLOAD]])
// CHECK: tvm_ffi_api.tuple.construct({{.*}}, %[[PAYLOAD]])
func.func @multiple_failure_outputs(%a: !tvm_ffi_monad.result<!tvm_ffi_abi.none>, %b: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> (!tvm_ffi_monad.result<!tvm_ffi_abi.none>, !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  %r:2 = tvm_ffi_monad.bind %a, %b : (!tvm_ffi_monad.result<!tvm_ffi_abi.none>, !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> (!tvm_ffi_monad.result<!tvm_ffi_abi.none>, !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
  ^bb0(%x: !tvm_ffi_abi.none, %y: !tvm_ffi_abi.none):
    %ok = tvm_ffi_monad.pure %x : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>
    tvm_ffi_monad.yield %ok, %ok : !tvm_ffi_monad.result<!tvm_ffi_abi.none>, !tvm_ffi_monad.result<!tvm_ffi_abi.none>
  }
  return %r#0, %r#1 : !tvm_ffi_monad.result<!tvm_ffi_abi.none>, !tvm_ffi_monad.result<!tvm_ffi_abi.none>
}
