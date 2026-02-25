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

// Is the given memref-typed value, with struct element type,
// used only by loading and storing individual elements within the block where its allocation is?
static bool localMemberLoadStoreOnly(Value v) {
  // List of pointer values which alias v (used like a stack, for depth-first traversal of all aliasing pointers)
  SmallVector<Value> aliasing;
  for(OpOperand& use : v.getUses()) {
    Operation *usingOp = use.getOwner();
    if(!isa<memref::DeallocOp, polygeist::Memref2PointerOp>(usingOp))
      return false;
    if(auto mr2ptr = dyn_cast<polygeist::Memref2PointerOp>(usingOp)) {
      aliasing.push_back(mr2ptr.getResult());
    }
  }
  // aliasing contains pointers to the struct itself (and first element).
  // Make sure direct loads/stores access just that first element
  MemRefType mrt = cast<MemRefType>(v.getType());
  LLVM::LLVMStructType lst = cast<LLVM::LLVMStructType>(mrt.getElementType());
  if(!lst.getBody().size()) {
    // No elements means no loads/stores possible
    return true;
  }
  Type firstElem = lst.getBody()[0];
  for(Value ptr : aliasing) {
    for(OpOperand& use : ptr.getUses()) {
      Operation *usingOp = use.getOwner();
      Type accessType = nullptr;
      if(auto load = dyn_cast<LLVM::LoadOp>(usingOp)) {
        accessType = load.getRes().getType();
      }
      else if(auto store = dyn_cast<LLVM::StoreOp>(usingOp)) {
        accessType = store.getValue().getType();
      }
      if(accessType) {
        // Make sure that pointer was used to access the element, not the struct
        if(accessType != firstElem)
          return false;
      }
    }
  }
  // Now go through all aliasing pointers and make sure those uses are only load, store, and GEP.
  // This ensures that no pointer is ever passed to another function that could write to it.
  while(aliasing.size()) {
    Value ptr = aliasing.back();
    aliasing.pop_back();
    for(OpOperand& use : ptr.getUses()) {
      Operation *usingOp = use.getOwner();
      if(!isa<LLVM::GEPOp, LLVM::LoadOp, LLVM::StoreOp>(usingOp))
        return false;
      if(auto gep = dyn_cast<LLVM::GEPOp>(usingOp)) {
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
    // - result is only used in memref2pointer and memref.dealloc ops.
    //   - pointers are only used in getelementptr
    //   - pointers (to any member) are only used in llvm load/store of that individual member.
    // - This means: a) there are no major efficiency downsides to splitting up the members
    //                  (this rewrite will never explicitly read all the members and reassemble the struct)
    //               b) the mem2reg pass can likely eliminate many or all of the member accesses,
    //                  but for the ones where it can't, the code will still be efficient/correct.
    //               c) this pattern can be applied recursively to break up struct-typed members of any struct
    SmallVector<Operation*> candidates;
    func.walk([&](Operation* op) {
      if(isa<memref::AllocOp, memref::AllocaOp>(op)) {
        // Only add candidate if memref's data type is llvm.struct, and shape is [1]
        Value mr = op->getResult(0);
        MemRefType mrt = cast<MemRefType>(mr.getType());
        Type elemType = mrt.getElementType();
        if(mrt.getShape().size() == 1 && mrt.getShape()[0] == 1) {
          if (isa<LLVM::LLVMStructType>(elemType)) {
            if (localMemberLoadStoreOnly(mr)) {
              // This allocation meets all the conditions
              candidates.push_back(op);
            }
          }
        }
      }
    });
    while(candidates.size()) {
      Operation* alloc = candidates.back();
      candidates.pop_back();
      Value mr = alloc->getResult(0);
      MemRefType mrt = cast<MemRefType>(mr.getType());
      LLVM::LLVMStructType lst = cast<LLVM::LLVMStructType>(mrt.getElementType());
      ArrayRef<Type> members = lst.getBody();
      int numMembers = members.size();
      // Make a list of matching deallocs (for alloca, there will be none).
      // Also list pointers to start of struct/first member.
      SmallVector<memref::DeallocOp> deallocs;
      SmallVector<SmallVector<Value>> elemPointers(numMembers);
      bool isAlloca = isa<memref::AllocaOp>(alloc);
      for(OpOperand& use : mr.getUses()) {
        Operation *usingOp = use.getOwner();
        if(auto d = dyn_cast<memref::DeallocOp>(usingOp))
          deallocs.push_back(d);
        else if(auto m2p = dyn_cast<polygeist::Memref2PointerOp>(usingOp)) {
          elemPointers[0].push_back(m2p.getResult());
        }
      }
      // Write new allocs
      SmallVector<Value> newMemrefs;
      rewriter.setInsertionPoint(alloc);
      for(int i = 0; i < numMembers; i++) {
        auto memTp = MemRefType::get({1}, members[i]);
        if(isAlloca)
          newMemrefs.push_back(rewriter.create<memref::AllocaOp>(alloc->getLoc(), memTp).getResult());
        else
          newMemrefs.push_back(rewriter.create<memref::AllocOp>(alloc->getLoc(), memTp).getResult());
      }
      // Make pointers to each element (some won't get used)
      SmallVector<Value> newPointers;
      for(int i = 0; i < numMembers; i++) {
        newPointers.push_back(rewriter.create<polygeist::Memref2PointerOp>(
         alloc->getLoc(), LLVM::LLVMPointerType::get(ctx), newMemrefs[i]).getResult());
      }
      // Finish listing the pointers to each element
      // note: assuming here that GEP is never used to get the first element...
      for(Value ptr : elemPointers[0]) {
        for(OpOperand& use : ptr.getUses()) {
          if(auto gep = dyn_cast<LLVM::GEPOp>(use.getOwner())) {
            // for structs, we assume GEP only has constant indices (not dynamic)
            auto inds = gep.getRawConstantIndices();
            // access of a member k uses indices [0, k]
            //  (GEP treats pointer like array-of-struct, so the 0 is the index into this array)
            // TODO: in polygesit, will this ever index directly into members-of-members?
            if(inds.size() != 2) {
              llvm::errs() << "WARNING: llvm.getelementptr into struct has form we didn't expect; does not have exactly 2 constant indices\n";
              gep->dump();
              //skip it
              continue;
            }
            int m = inds[1];
            elemPointers[m].push_back(gep.getRes());
          }
        }
      }
      // Now that we know all the pointers that are used to each element, we can replace them with pointers to our own indices
      // Go through their usages and replace load/store accesses with memref load/store on our new memrefs.
      // Replace direct usage of the pointer (in e.g. GEP) with the new pointer.
      // Avoid deleting old ops while iterating through them.
      for(int i = 0; i < numMembers; i++) {
        // newPointers[i] has the new pointer to use
        for(Value oldPtr : elemPointers[i]) {
          for(OpOperand& use : oldPtr.getUses()) {
            auto usingOp = use.getOwner();
            if(auto load = dyn_cast<LLVM::LoadOp>(usingOp)) {
              rewriter.setInsertionPoint(load);
              Value zero = rewriter.create<arith::ConstantIndexOp>(load->getLoc(), 0);
              Value newLoadResult =
                rewriter.create<memref::LoadOp>(load->getLoc(), newMemrefs[i], ValueRange(zero)).getResult();
              rewriter.replaceOp(load, ValueRange(newLoadResult));
            }
            else if(auto store = dyn_cast<LLVM::StoreOp>(usingOp)) {
              rewriter.setInsertionPoint(store);
              Value val = store.getValue();
              Value zero = rewriter.create<arith::ConstantIndexOp>(store->getLoc(), 0);
              rewriter.create<memref::StoreOp>(store->getLoc(), val, newMemrefs[i], ValueRange(zero));
              // Delete the original store
              rewriter.eraseOp(store);
            }
          }
          // Replace any remaining usages of old pointer with new, and delete the op generating oldPtr
          rewriter.replaceOp(oldPtr.getDefiningOp(), ValueRange(newPointers[i]));
        }
      }
      // Rewrite deallocs.
      for(memref::DeallocOp dealloc : deallocs) {
        rewriter.setInsertionPoint(dealloc);
        for(auto newMR : newMemrefs) {
          rewriter.create<memref::DeallocOp>(dealloc->getLoc(), newMR);
        }
        rewriter.eraseOp(dealloc);
      }
      // Erase any unused pointer-to-member ops we created
      for(Value newPtr : newPointers) {
        if(newPtr.use_empty()) {
          rewriter.eraseOp(newPtr.getDefiningOp());
        }
      }
      // Finally, erase the original alloc op.
      rewriter.eraseOp(alloc);
    }
  }
};

} // end anonymous namespace

std::unique_ptr<Pass> mlir::polygeist::createObjectMemrefDecompositionPass() {
  return std::make_unique<ObjectMemrefDecomposition>();
}

