//===- kokkos-utils.h - Utilities for Kokkos C++ -> MLIR conversion ---------*- C++ -*-===//

#ifndef KOKKOS_UTILS_H
#define KOKKOS_UTILS_H

#include "AffineUtils.h"
#include "ValueCategory.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/TypeFromLLVM.h"
#include "mlir/Target/LLVMIR/TypeToLLVM.h"
#include "pragmaHandler.h"
#include "clang/AST/ASTConsumer.h"
#include "clang/AST/StmtVisitor.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/Support/CommandLine.h"

bool isViewLike(clang::QualType qt);
bool isViewLike(clang::Expr *expr);
bool isViewLike(const clang::Decl *decl);

// ETP:  Get the rank from a view type
int64_t getViewRank(clang::QualType qt);

// Get the (non-const) element type from a View type
const clang::Type* getViewElementType(clang::QualType qt);

const clang::Type* getMemberTypedef(const clang::Type* t, std::string name);

// Get a version of t without qualifiers, sugaring and references.
const clang::Type* removeReferenceAndQualifiers(const clang::Type* t);

// For a given type, return its C++ record (struct/class) name if it is a record type.
// Otherwise return "".
std::string getStructName(const clang::Type* t);

// is t a std::string (ref or value) or const char*?
bool isStringLike(const clang::Type* t);

// is t a RangePolicy or MDRangePolicy?
// TODO: support any level of nesting: [TeamThread, TeamVector, ThreadVector][Range, MDRange]
bool isSimplePolicyType(const clang::Type* t);

// Get number of dimensions from a RangePolicy or MDRangePolicy (any nesting level).
// For example, RangePolicy<> is rank 1 and MDRangePolicy<Rank<N>> is rank N.
int getPolicyRank(const clang::Type* t);

// For given call, get the callee as a FuncOp from the same module (or null if there is none)
mlir::func::FuncOp getCalledFunction(mlir::func::CallOp callOp);

void inlineParallelLambdaCall(mlir::func::CallOp call);

#endif

