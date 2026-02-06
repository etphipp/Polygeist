//===- ObjectCopyElim.cpp - eliminating memref copies ------ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "PassDetails.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"
#include "polygeist/Passes/Passes.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <algorithm>
#include <deque>
#include <iostream>
#include <set>

#include "polygeist/Ops.h"
#include "polygeist/Passes/Utils.h"

#define DEBUG_TYPE "object_copy_elim"

using namespace mlir;
using namespace mlir::arith;
using namespace polygeist;

namespace {
struct ObjectCopyElim : public ObjectCopyElimBase<ObjectCopyElim> {
  void runOnOperation() override
  {
    MLIRContext* ctx = &getContext();
    IRRewriter rewriter(ctx);
    func::FuncOp func = getOperation();
  }
};

} // end anonymous namespace

std::unique_ptr<Pass> mlir::polygeist::createObjectCopyElimPass() {
  return std::make_unique<ObjectCopyElim>();
}

