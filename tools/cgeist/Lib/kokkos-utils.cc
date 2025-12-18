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

const clang::Type* getViewElementType(clang::QualType qt) {
  llvm::errs() << "\n\n\n\n@#*$&@#(*$&  getViewElementType trying to find the non_const_value_type typedef.\n";
  if (const RecordType *RT = dyn_cast<RecordType>(qt->getUnqualifiedDesugaredType())) {
    if (const CXXRecordDecl *CXRD = dyn_cast<CXXRecordDecl>(RT->getDecl())) {
      for (Decl *decl : CXRD->decls()) {
        if(auto named = dyn_cast<clang::NamedDecl>(decl)) {
          if(named->getIdentifier() == nullptr) continue;
          if(auto typeDecl = dyn_cast<clang::TypeDecl>(decl)) {
            llvm::errs() << "Have a typeDecl named: " << typeDecl->getName() << "\n";
          }
          else if(auto usingDecl = dyn_cast<clang::UsingDecl>(decl)) {
            llvm::errs() << "Have a usingDecl named: " << usingDecl->getName() << "\n";
          }
          else {
            llvm::errs() << "Have some other NamedDecl: " << named->getName() << "\n";
          }
        }

        /*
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
        */
      }
    }
  }
  exit(0);
  return nullptr;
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
  if(getStructName(t) == "Kokkos::RangePolicy")
    return true;
  if(getStructName(t) == "Kokkos::MDRangePolicy")
    return true;
  //TODO: nested policies
  return false;
}

// Get number of dimensions from a RangePolicy or MDRangePolicy (any nesting level).
// For example, RangePolicy<> is rank 1 and MDRangePolicy<Rank<N>> is rank N.
int getPolicyRank(const clang::Type* t) {
  t = removeReferenceAndQualifiers(t);
  if(getStructName(t) == "Kokkos::RangePolicy")
    return 1;
  assert(getStructName(t) == "Kokkos::MDRangePolicy" && "getPolicyRank called with type that is not a Kokkos exec policy");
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

