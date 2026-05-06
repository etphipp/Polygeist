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
#include "mlir/Dialect/Complex/IR/Complex.h"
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
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"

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
// TODO: support MDRange at any level of nesting: TeamThread, TeamVector, ThreadVector
bool isSimplePolicyType(const clang::Type* t);

// is t a nested policy type (TeamThread, TeamVector, ThreadVector)?
bool isNestedPolicyType(const clang::Type* t);

// is t a TeamPolicy<...>?
bool isTeamPolicyType(const clang::Type* t);

// is t a TeamPolicy<...>::member_type?
bool isTeamMemberType(const clang::Type* t);

// is t a Kokkos execution space (for any backend)?
bool isExecutionSpace(const clang::Type* t);

// Get number of dimensions from a RangePolicy or MDRangePolicy (any nesting level).
// For example, RangePolicy<> is rank 1 and MDRangePolicy<Rank<N>> is rank N.
int getPolicyRank(const clang::Type* t);

// For given call, get the callee as a FuncOp from the same module (or null if there is none)
mlir::func::FuncOp getCalledFunction(mlir::func::CallOp callOp);

void inlineParallelLambdaCall(mlir::func::CallOp call);

template<typename T>
auto realPart(const T& val) {
  return val;
}

template<typename T>
auto imagPart(const T& val) {
  return T(0);
}

template<typename Real>
Real realPart(const std::complex<Real>& val) {
  return val.real();
}

template<typename Real>
Real imagPart(const std::complex<Real>& val) {
  return val.imag();
}

template<typename Scalar>
mlir::Value generateScalarConstant(mlir::OpBuilder& builder, mlir::Location loc, mlir::Type type, Scalar val) {
  using llvm::dyn_cast;
  // Mostly taken from code in the Linalg dialect
  return llvm::TypeSwitch<mlir::Type, mlir::Value>(type)
    .Case([&](mlir::IndexType t) {
      return builder.create<mlir::arith::ConstantIndexOp>(loc, val);
    })
    .Case([&](mlir::FloatType t) {
      return builder.create<mlir::arith::ConstantOp>(loc, mlir::FloatAttr::get(t, val));
    })
    .Case([&](mlir::IntegerType t) {
      return builder.create<mlir::arith::ConstantOp>(loc, mlir::IntegerAttr::get(t, val));
    })
    .Case([&](mlir::ComplexType t) {
      mlir::Value real, imag;
      if (auto et = dyn_cast<mlir::FloatType>(t.getElementType())) {
        real = builder.create<mlir::arith::ConstantOp>(loc, mlir::FloatAttr::get(et, realPart(val)));
        imag = builder.create<mlir::arith::ConstantOp>(loc, mlir::FloatAttr::get(et, imagPart(val)));
      }
      else {
        // Kokkos doesn't generally support complex integer types...
        return mlir::Value();
      }
      return mlir::Value(builder.create<mlir::complex::CreateOp>(loc, t, real, imag).getResult());
    })
  .Default([](auto) { return mlir::Value(); }); 
}

mlir::Value castToI64(mlir::Location loc, mlir::OpBuilder& builder, mlir::Value val);

bool isKokkosMathFunction(std::string fnName);

#endif

