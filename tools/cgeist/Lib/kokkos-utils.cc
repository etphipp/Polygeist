//===- kokkos-utils.cc - Utilities for Kokkos C++ -> MLIR conversion ---------*- C++ -*-===//

#include "kokkos-utils.h"

using namespace clang;
using namespace mlir;

bool isViewLike(clang::QualType qt) {
  if (auto RT = dyn_cast<clang::RecordType>(qt->getUnqualifiedDesugaredType())) {
    return isViewLike(RT->getDecl());
  }

  // ETP: don't do this as it treats my_vector& the same as my_vector and prevents polygeist from
  // wrapping the former inside another memref (which then causes other downstream problems).

  // if (auto ET = dyn_cast<clang::LValueReferenceType>(qt->getUnqualifiedDesugaredType())) {
  //   if (auto RT = dyn_cast<clang::RecordType>(ET->getPointeeType()->getUnqualifiedDesugaredType())) {
  //     return isViewLike(RT->getDecl());
  //   }
  // }
  return false;
}

bool isViewLike(clang::Expr *expr) {
  if (auto ce = dyn_cast<CXXConstructExpr>(expr)) {
    if (auto *cd = ce->getConstructor()) {
      return isViewLike(cd->getParent());
    }
  }
  if (auto ie = dyn_cast<ImplicitCastExpr>(expr)) {
    if (auto de = dyn_cast<DeclRefExpr>(ie->getSubExpr())) {
      return isViewLike(de->getDecl()->getType());
    }
  }
  if (auto de = dyn_cast<DeclRefExpr>(expr)) {
    return isViewLike(de->getDecl()->getType());
  }
  return false;
}

bool isViewLike(const clang::Decl *decl) {
  if (auto CXRD = dyn_cast<CXXRecordDecl>(decl)) {
    std::string name = CXRD->getQualifiedNameAsString();
    if (name == "Kokkos::View") {
      return true;
    }
  }
  return false;
}

// ETP:  Get the rank
// Note, this depends on the internal view implementation by extracting the
// rank variable.  A Better approach long-term would likely be to process the
// View template parameters, which doesn't require knowledge of the View
// implementation.  This will also be needed to extract static dimensions.
int64_t getViewRank(clang::QualType qt) {
  int64_t rank = -1;
  if (const RecordType *RT = dyn_cast<RecordType>(qt->getUnqualifiedDesugaredType())) {
    if (const CXXRecordDecl *CXRD = dyn_cast<CXXRecordDecl>(RT->getDecl())) {
      for (Decl *decl : CXRD->decls()) {
        if (VarDecl *varDecl = dyn_cast<clang::VarDecl>(decl)) {
          if (varDecl->getNameAsString() == "rank" ) {

            // rank as a integral_const<>::value
            if (const auto *RT2 = varDecl->getType()->getAs<RecordType>()) {
              if (const auto *CXRD2 = dyn_cast<CXXRecordDecl>(RT2->getDecl())) {
                for (Decl *decl2 : CXRD2->decls()) {
                  if (VarDecl *varDecl2 = dyn_cast<clang::VarDecl>(decl2)) {
                    if (varDecl2->getNameAsString() == "value" ) {
                      if (const Expr *init = varDecl2->getInit()) {
                        Expr::EvalResult val;
                        if (init->EvaluateAsInt(val, varDecl->getASTContext())) {
                          if (val.Val.isInt()) {
                            rank = val.Val.getInt().getExtValue();
                          }
                        }
                      }
                    }
                  }
                }
              }
            }

            // rank as a int (of any form)
            else if (varDecl->getType().getTypePtr()->isIntegralType(varDecl->getASTContext())) {
              if (const Expr *init = varDecl->getInit()) {
                Expr::EvalResult val;
                if (init->EvaluateAsInt(val, varDecl->getASTContext())) {
                  if (val.Val.isInt()) {
                    rank = val.Val.getInt().getExtValue();
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  return rank;
}

const clang::Type* getMemberTypedef(const clang::Type* t, std::string name)
{
  t = removeReferenceAndQualifiers(t);
  if (const RecordType *RT = dyn_cast<RecordType>(t)) {
    if (const CXXRecordDecl *CXRD = dyn_cast<CXXRecordDecl>(RT->getDecl())) {
      for (Decl *decl : CXRD->decls()) {
        if(auto named = dyn_cast<clang::NamedDecl>(decl)) {
          if(named->getIdentifier() == nullptr) continue;
          if(auto typeDecl = dyn_cast<clang::TypeDecl>(decl)) {
            if(typeDecl->getNameAsString() == name) {
              return typeDecl->getTypeForDecl();
            }
          }
        }
      }
    }
  }
  return nullptr;
}

const clang::Type* getViewElementType(clang::QualType qt) {
  const clang::Type* traitsType = getMemberTypedef(qt.getTypePtr(), "traits");
  if(!traitsType) {
    llvm::errs() << "Failed to find 'traits' member typedef of View\n";
    return nullptr;
  }
  const clang::Type* valueType = getMemberTypedef(traitsType, "non_const_value_type");
  if(!valueType) {
    llvm::errs() << "Failed to find 'non_const_value_type' member typedef of View::traits\n";
    return nullptr;
  }
  return valueType;
}

const clang::Type* removeReferenceAndQualifiers(const clang::Type* t) {
  if(auto ref = dyn_cast<ReferenceType>(t))
    return ref->getUnqualifiedDesugaredType();
  return t->getUnqualifiedDesugaredType();
}

// For a given type, return its C++ record (struct/class) name if it is a record type.
// (discarding reference/qualifiers)
// Otherwise return "".
std::string getStructName(const clang::Type* t) {
  t = removeReferenceAndQualifiers(t);
  if(CXXRecordDecl* recordDecl = t->getAsCXXRecordDecl()) {
    return recordDecl->getQualifiedNameAsString();
  }
  return "";
}

// is t a std::string or const char*?
bool isStringLike(const clang::Type* t) {
  t = removeReferenceAndQualifiers(t);
  if(auto ptr = dyn_cast<PointerType>(t)) {
    return ptr->getPointeeType()->isCharType();
  }
  return getStructName(t) == "std::string";
}

bool isSimplePolicyType(const clang::Type* t) {
  if(isNestedPolicyType(t))
    return true;
  auto tname = getStructName(t);
  if(tname == "Kokkos::RangePolicy")
    return true;
  if(tname == "Kokkos::MDRangePolicy")
    return true;
  //TODO: handle nested policies here
  return false;
}

bool isNestedPolicyType(const clang::Type* t) {
  auto tname = getStructName(t);
  if(tname == "Kokkos::Impl::TeamThreadRangeBoundariesStruct")
    return true;
  if(tname == "Kokkos::Impl::ThreadVectorRangeBoundariesStruct")
    return true;
  if(tname == "Kokkos::Impl::TeamVectorRangeBoundariesStruct")
    return true;
  return false;
}

bool isTeamPolicyType(const clang::Type* t) {
  return getStructName(t) == "Kokkos::TeamPolicy";
}

bool isTeamMemberType(const clang::Type* t) {
  return getStructName(t) == "Kokkos::Impl::HostThreadTeamMember";
}

bool isExecutionSpace(const clang::Type* t) {
  t = removeReferenceAndQualifiers(t);
  // strategy for this: get the member typedef "execution_space", and see if that type matches t
  const clang::Type* t_execution_space = getMemberTypedef(t, "execution_space");
  if(!t_execution_space)
    return false;
  // just check if the types refer to the same class (since all Kokkos exec spaces are like this)
  auto rd1 = t->getAsRecordDecl();
  auto rd2 = t_execution_space->getAsRecordDecl();
  bool result = rd1 && (rd1 == rd2);
  return result;
}

// Get number of dimensions from a RangePolicy or MDRangePolicy (any nesting level).
// For example, RangePolicy<> is rank 1 and MDRangePolicy<Rank<N>> is rank N.
int getPolicyRank(const clang::Type* t) {
  t = removeReferenceAndQualifiers(t);
  llvm::errs() << "Hello from getPolicyRank: passed a value of type: ";
  t->dump();
  llvm::errs() << '\n';
  llvm::errs() << "If it's a struct, its name is: " << getStructName(t) << '\n';
  auto tname = getStructName(t);
  if(tname == "Kokkos::RangePolicy")
    return 1;
  if(tname == "Kokkos::Impl::TeamThreadRangeBoundariesStruct")
    return 1;
  if(tname == "Kokkos::Impl::ThreadVectorRangeBoundariesStruct")
    return 1;
  if(tname == "Kokkos::Impl::TeamVectorRangeBoundariesStruct")
    return 1;
  assert(tname == "Kokkos::MDRangePolicy" && "getPolicyRank called with type that is not a Kokkos exec policy");
  // get rank value (constexpr field)
  if (const RecordType *RT = dyn_cast<RecordType>(t)) {
    if (const CXXRecordDecl *CXRD = dyn_cast<CXXRecordDecl>(RT->getDecl())) {
      for (Decl *decl : CXRD->decls()) {
        if (VarDecl *varDecl = dyn_cast<clang::VarDecl>(decl)) {
          if (varDecl->getNameAsString() == "rank" ) {
            // rank as a int (of any form)
            if (varDecl->getType().getTypePtr()->isIntegralType(varDecl->getASTContext())) {
              if (const Expr *init = varDecl->getInit()) {
                Expr::EvalResult val;
                if (init->EvaluateAsInt(val, varDecl->getASTContext())) {
                  if (val.Val.isInt()) {
                    return val.Val.getInt().getExtValue();
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  assert(false && "getPolicyRank: failed to find rank as constexpr field of policy");
  return 0;
}

mlir::func::FuncOp getCalledFunction(mlir::func::CallOp callOp) {
  SymbolRefAttr sym =
      llvm::dyn_cast_if_present<SymbolRefAttr>(callOp.getCallableForCallee());
  if (!sym)
    return nullptr;
  return dyn_cast_or_null<mlir::func::FuncOp>(
      SymbolTable::lookupNearestSymbolFrom(callOp, sym));
}

// Inline the given call to a lambda/functor operator() inside scf.parallel.
// This inlines function body ops into the call site, but also avoids capturing
// the lambda/functor object itself by pointer (instead using it by value).
void inlineParallelLambdaCall(mlir::func::CallOp call) {
  MLIRContext* ctx = call->getParentOfType<ModuleOp>()->getContext();
  mlir::IRRewriter rewriter(ctx);
  rewriter.setInsertionPoint(call);
  mlir::func::FuncOp callee = getCalledFunction(call);
  // Lambda callee parameters should be the pointer to lambda object itself,
  // and ivs (range of length matching policy dimension)
  mlir::Region& lambdaBody = callee.getBody();
  auto args = call.getArgOperands();
  int nargs = args.size();
  mlir::IRMapping inliningValueMap;
  for(int i = 0; i < nargs; i++) {
    // note: function arguments belong to the first Block in the body Region
    mlir::Value param_i = lambdaBody.front().getArgument(i);
    mlir::Value arg_i = args[i];
    inliningValueMap.map(param_i, arg_i);
  }
  // Then replace the first parameter (lambda 'this' pointer) with the known value
  // Inline all body region ops into this loop, except the return
  for (Operation& op : lambdaBody.getOps()) {
    if(!isa<func::ReturnOp>(&op))
      rewriter.clone(op, inliningValueMap);
  }
  // Finally, delete the original call
  rewriter.eraseOp(call);
}

mlir::Value castToI64(mlir::Location loc, mlir::OpBuilder& builder, mlir::Value val) {
  mlir::Type srcType = val.getType();
  if(srcType.isSignlessInteger(64)) {
    // already has the correct type
    return val;
  }
  mlir::Type dstType = builder.getI64Type();
  if(srcType.isIndex()) {
    // use IndexCastOp
    return builder.create<arith::IndexCastOp>(loc, dstType, val).getResult();
  }
  return builder.create<arith::ExtSIOp>(loc, dstType, val).getResult();
}

bool isKokkosMathFunction(std::string fnName) {
  SmallVector<std::string> prefixes = {"", "Kokkos::", "std::", "sycl::"};
#define HANDLE_CASE(str) \
  for(const std::string& prefix : prefixes) { \
    if(fnName == prefix + str) { \
      return true; \
    } \
  }
  HANDLE_CASE("abs");
  HANDLE_CASE("fabs");
  HANDLE_CASE("exp");
  HANDLE_CASE("exp2");
  HANDLE_CASE("expm1");
  HANDLE_CASE("log");
  HANDLE_CASE("log10");
  HANDLE_CASE("log2");
  HANDLE_CASE("log1p");
  HANDLE_CASE("sqrt");
  HANDLE_CASE("cbrt");
  HANDLE_CASE("sin");
  HANDLE_CASE("cos");
  HANDLE_CASE("tan");
  //HANDLE_CASE("asin");
  //HANDLE_CASE("acos");
  HANDLE_CASE("atan");
  HANDLE_CASE("erf");
  //HANDLE_CASE("erfc");
  HANDLE_CASE("ceil");
  HANDLE_CASE("floor");
  HANDLE_CASE("trunc");
  //HANDLE_CASE("isfinite");
  //HANDLE_CASE("isinf");
  //HANDLE_CASE("isnan");
  //HANDLE_CASE("isnormal");
  HANDLE_CASE("rsqrt");
  HANDLE_CASE("round");
  HANDLE_CASE("pow");
  HANDLE_CASE("atan2");
  HANDLE_CASE("nan");
  HANDLE_CASE("abs");
  HANDLE_CASE("fmod");
  HANDLE_CASE("fmin");
  HANDLE_CASE("fmax");
  HANDLE_CASE("fdim");
  HANDLE_CASE("hypot");
  HANDLE_CASE("fma");
  HANDLE_CASE("copysign");
#undef HANDLE_CASE
  return false;
}
