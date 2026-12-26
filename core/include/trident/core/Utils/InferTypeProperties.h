// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

#ifndef TRIDENT_CORE_UTILS_INFERTYPEPROPERTIES_H
#define TRIDENT_CORE_UTILS_INFERTYPEPROPERTIES_H

#include <llvm/ADT/STLExtras.h>
#include <mlir/Interfaces/InferTypeOpInterface.h>

namespace trident {
// MLIR changed the properties parameter across supported LLVM revisions.
using InferTypeProperties = llvm::function_traits<
    decltype(&mlir::InferTypeOpInterface::inferReturnTypes)>::arg_t<4>;
} // namespace trident

#endif
