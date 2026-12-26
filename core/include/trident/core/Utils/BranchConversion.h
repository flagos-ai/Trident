// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

#ifndef TRIDENT_CORE_UTILS_BRANCHCONVERSION_H
#define TRIDENT_CORE_UTILS_BRANCHCONVERSION_H

#include <mlir/Transforms/DialectConversion.h>
#if __has_include(<mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h>)
#include <mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h>
namespace trident {
using mlir::cf::populateCFStructuralTypeConversionsAndLegality;
}
#else
#include <mlir/Dialect/ControlFlow/IR/ControlFlowOps.h>
#include <mlir/Dialect/Func/Transforms/FuncConversions.h>

namespace trident {
inline void populateCFStructuralTypeConversionsAndLegality(
    mlir::TypeConverter &converter, mlir::RewritePatternSet &patterns,
    mlir::ConversionTarget &target) {
  mlir::populateBranchOpInterfaceTypeConversionPattern(patterns, converter);
  target.addDynamicallyLegalOp<mlir::cf::BranchOp, mlir::cf::CondBranchOp,
                               mlir::cf::SwitchOp>(
      [&converter](mlir::Operation *op) -> bool {
        return mlir::isLegalForBranchOpInterfaceTypeConversionPattern(
            op, converter);
      });
}
} // namespace trident
#endif
#endif
