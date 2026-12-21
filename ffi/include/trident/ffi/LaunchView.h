// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <tvm/ffi/c_api.h>

// Stable, borrowed launch metadata. Release owned_entry exactly once after use.
struct TridentLaunchView {
  void *owned_entry;
  void *function;
  int64_t grid_id, abi_id;
  int64_t block_x, block_y, block_z;
  int64_t cluster_x, cluster_y, cluster_z;
  int64_t shared_bytes, kind, device;
};
static_assert(sizeof(TridentLaunchView) == 104 &&
              alignof(TridentLaunchView) == 8);

extern "C" {
int32_t trident_route_install_v3(void *, int64_t, const int64_t *, int32_t,
                                 const TVMFFIAny *) noexcept;
int32_t trident_route_lookup_v3(void *, int64_t, const int64_t *, int32_t,
                                TridentLaunchView *) noexcept;
void trident_route_release_v3(void *) noexcept;
int32_t trident_route_slot_map_v3(void *, const uint16_t **,
                                  int32_t *) noexcept;
}
