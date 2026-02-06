//===- ObjectMemrefDecomposition.cpp - decomposing objects into members ------ -*-===//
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

#define DEBUG_TYPE "object_memref_decomposition"

using namespace mlir;
using namespace mlir::arith;
using namespace polygeist;

// Is the given memref-typed value (result of alloc/alloca) only used in local loads and stores?
static bool localLoadStoreOnly(Value v) {
  // List of pointer values which alias v (used like a stack, for depth-first traversal of all aliasing pointers)
  SmallVector<Value> aliasing;
  for(OpOperand& use : v.getUses()) {
    Operation *usingOp = use.getOwner();
    if(!isa<memref::DeallocOp, memref::LoadOp, memref::StoreOp, affine::AffineLoadOp, affine::AffineStoreOp, polygeist::Memref2PointerOp>(usingOp))
      return false;
    if(auto mr2ptr = dyn_cast<polygeist::Memref2PointerOp>(usingOp)) {
      aliasing.push_back(mr2ptr.getResult());
    }
  }
  // Now go through all aliasing pointers and make sure those uses are only load, store, and GEP
  while(aliasing.size()) {
    Value ptr = aliasing.back();
    aliasing.pop_back();
    for(OpOperand& use : ptr.getUses()) {
      Operation *usingOp = use.getOwner();
      if(!isa<LLVM::GEPOp, LLVM::LoadOp, LLVM::StoreOp>(usingOp))
        return false;
      if(auto gep = dyn_cast<llvm::GEPOp>(usingOp)) {
        // Check the uses of this pointer to element too
        aliasing.push_back(gep.getResult());
      }
    }
  }
  return true;
}

namespace {
struct ObjectMemrefDecomposition : public ObjectMemrefDecompositionBase<ObjectMemrefDecomposition> {
  void runOnOperation() override
  {
    MLIRContext* ctx = &getContext();
    IRRewriter rewriter(ctx);
    func::FuncOp func = getOperation();
    // Walk through function. Make a list of alloca and alloc ops where:
    // - data type is 1xllvm.struct<...>
    // - result is only used in load, store, and memref2pointer. Also allow memref.dealloc.
    //   - pointers are only used in getelementptr
    //   - pointers (to any element) are only used in llvm load/store.
    SmallVector<Operation*> candidates;
    func.walk([&](Operation* op) {
      if(isa<memref::AllocOp, memref::AllocaOp(op)) {
        // Only add candidate if memref's data type is 1xllvm.struct
        Value mr = op->getResult(0);
        MemRefType mrt = cast<MemRefType>(mr.getType());
        Type elemType = mrt.getElementType();
        if(mrt.getShape().size() != 1 || mrt.getShape()[0] != 1)
          continue;
        if (!isa<LLVM::LLVMStructType>(elemType))
          continue;
        if (!localLoadStoreOnly(mr))
          continue;
        // This allocation meets all the conditions
        candidates.push_back(op);
      }
    });
    while(candidates.size()) {
      Operation* alloc = candidates.back();
      candidates.pop_back();
      SmallVector<
    }
  }
};

} // end anonymous namespace

std::unique_ptr<Pass> mlir::polygeist::createObjectMemrefDecompositionPass() {
  return std::make_unique<ObjectMemrefDecomposition>();
}

