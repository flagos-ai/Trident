// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

// RUN: trident-core-opt %s --verify-diagnostics

func.func @empty_site() {
  // expected-error @+1 {{requires a non-empty site}}
  %map = tvm_ffi_abi.route_map.get "" : !tvm_ffi_abi.route_map_ref
  return
}
