//===--- CGCall.cpp - Encapsulate calling convention details --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TypeUtils.h"
#include "clang-mlir.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "utils.h"
#include "kokkos-utils.h"
#include "clang/Basic/Builtins.h"

#define DEBUG_TYPE "CGCall"

using namespace mlir;
using namespace std;
using namespace mlir::arith;
using namespace mlir::func;
using namespace mlirclang;

extern llvm::cl::opt<bool> CStyleMemRef;

/// Try to typecast the caller arg of type MemRef to fit the corresponding
/// callee arg type. We only deal with the cast where src and dst have the same
/// shape size and elem type, and just the first shape differs: src has -1 and
/// dst has a constant integer.
static mlir::Value castCallerMemRefArg(mlir::Value callerArg,
                                       mlir::Type calleeArgType,
                                       mlir::OpBuilder &b) {
  mlir::OpBuilder::InsertionGuard guard(b);
  mlir::Type callerArgType = callerArg.getType();

  if (MemRefType dstTy = dyn_cast_or_null<MemRefType>(calleeArgType)) {
    MemRefType srcTy = dyn_cast<MemRefType>(callerArgType);
    if (srcTy && dstTy.getElementType() == srcTy.getElementType() &&
        dstTy.getMemorySpace() == srcTy.getMemorySpace()) {
      auto srcShape = srcTy.getShape();
      auto dstShape = dstTy.getShape();

      if (srcShape.size() == dstShape.size() && !srcShape.empty() &&
          srcShape[0] == ShapedType::kDynamic &&
          std::equal(std::next(srcShape.begin()), srcShape.end(),
                     std::next(dstShape.begin()))) {
        b.setInsertionPointAfterValue(callerArg);

        return b.create<mlir::memref::CastOp>(callerArg.getLoc(), calleeArgType,
                                              callerArg);
      }
    }
  }

  // Return the original value when casting fails.
  return callerArg;
}

/// Typecast the caller args to match the callee's signature. Mismatches that
/// cannot be resolved by given rules won't raise exceptions, e.g., if the
/// expected type for an arg is memref<10xi8> while the provided is
/// memref<20xf32>, we will simply ignore the case in this function and wait for
/// the rest of the pipeline to detect it.
static void castCallerArgs(mlir::func::FuncOp callee,
                           llvm::SmallVectorImpl<mlir::Value> &args,
                           mlir::OpBuilder &b) {
  mlir::FunctionType funcTy = callee.getFunctionType();
  assert(args.size() == funcTy.getNumInputs() &&
         "The caller arguments should have the same size as the number of "
         "callee arguments as the interface.");

  for (unsigned i = 0; i < args.size(); ++i) {
    mlir::Type calleeArgType = funcTy.getInput(i);
    mlir::Type callerArgType = args[i].getType();

    if (calleeArgType == callerArgType)
      continue;

    if (calleeArgType.isa<MemRefType>())
      args[i] = castCallerMemRefArg(args[i], calleeArgType, b);
  }
}

ValueCategory MLIRScanner::CallHelper(
    mlir::func::FuncOp tocall, QualType objType,
    ArrayRef<std::pair<ValueCategory, clang::Expr *>> arguments,
    QualType retType, bool retReference, clang::Expr *expr) {
  SmallVector<mlir::Value, 4> args;
  auto fnType = tocall.getFunctionType();

  auto loc = getMLIRLocation(expr->getExprLoc());

  size_t i = 0;
  // map from declaration name to mlir::value
  std::map<std::string, mlir::Value> mapFuncOperands;

  for (auto pair : arguments) {

    ValueCategory arg = std::get<0>(pair);
    auto *a = std::get<1>(pair);
    if (!arg.val) {
      expr->dump();
      a->dump();
    }
    assert(arg.val && "expect not null");

    if (auto *ice = dyn_cast_or_null<ImplicitCastExpr>(a))
      if (auto *dre = dyn_cast<DeclRefExpr>(ice->getSubExpr()))
        mapFuncOperands.insert(
            make_pair(dre->getDecl()->getName().str(), arg.val));

    if (i >= fnType.getInputs().size() || (i != 0 && a == nullptr)) {
      expr->dump();
      tocall.dump();
      fnType.dump();
      for (auto a : arguments) {
        std::get<1>(a)->dump();
      }
      llvm_unreachable("too many arguments in calls");
    }
    bool isReference =
        (i == 0 && a == nullptr) || a->isLValue() || a->isXValue();

    bool isArray = false;
    QualType aType = (i == 0 && a == nullptr) ? objType : a->getType();

    auto expectedType = Glob.getMLIRType(aType, &isArray);
    if (auto PT = dyn_cast<LLVM::LLVMPointerType>(arg.val.getType())) {
      if (PT.getAddressSpace() == 5)
        arg.val = builder.create<LLVM::AddrSpaceCastOp>(
            loc, LLVM::LLVMPointerType::get(PT.getElementType(), 0), arg.val);
    }

    mlir::Value val = nullptr;
    if (!isReference) {
      if (isArray) {
        if (!arg.isReference) {
          expr->dump();
          a->dump();
          llvm::errs() << " v: " << arg.val << "\n";
        }
        assert(arg.isReference);

        auto mt = Glob.getMLIRType(
                          Glob.CGM.getContext().getLValueReferenceType(aType))
                      .cast<MemRefType>();
        auto shape = std::vector<int64_t>(mt.getShape());
        assert(shape.size() == 2);

        auto pshape = shape[0];
        if (pshape == ShapedType::kDynamic)
          shape[0] = 1;

        OpBuilder abuilder(builder.getContext());
        abuilder.setInsertionPointToStart(allocationScope);
        auto alloc = abuilder.create<mlir::memref::AllocaOp>(
            loc, mlir::MemRefType::get(shape, mt.getElementType(),
                                       MemRefLayoutAttrInterface(),
                                       mt.getMemorySpace()));
        ValueCategory(alloc, /*isRef*/ true)
            .store(loc, builder, arg, /*isArray*/ isArray);
        shape[0] = pshape;
        val = builder.create<mlir::memref::CastOp>(
            loc,
            mlir::MemRefType::get(shape, mt.getElementType(),
                                  MemRefLayoutAttrInterface(),
                                  mt.getMemorySpace()),
            alloc);
      } else {
        val = arg.getValue(loc, builder);
        if (val.getType().isa<LLVM::LLVMPointerType>() &&
            expectedType.isa<MemRefType>()) {
          val = builder.create<polygeist::Pointer2MemrefOp>(loc, expectedType,
                                                            val);
        }
        if (auto prevTy = dyn_cast<mlir::IntegerType>(val.getType())) {
          auto ipostTy = expectedType.cast<mlir::IntegerType>();
          if (prevTy != ipostTy)
            val = builder.create<arith::TruncIOp>(loc, ipostTy, val);
        }
      }
    } else {
      assert(arg.isReference);

      expectedType =
          Glob.getMLIRType(Glob.CGM.getContext().getLValueReferenceType(aType));

      val = arg.val;
      if (arg.val.getType().isa<LLVM::LLVMPointerType>() &&
          expectedType.isa<MemRefType>()) {
        val =
            builder.create<polygeist::Pointer2MemrefOp>(loc, expectedType, val);
      }
    }
    assert(val);
    args.push_back(val);
    i++;
  }

  // handle lowerto pragma.
  if (LTInfo.SymbolTable.count(tocall.getName())) {
    SmallVector<mlir::Value> inputOperands;
    SmallVector<mlir::Value> outputOperands;
    for (StringRef input : LTInfo.InputSymbol)
      if (mapFuncOperands.find(input.str()) != mapFuncOperands.end())
        inputOperands.push_back(mapFuncOperands[input.str()]);
    for (StringRef output : LTInfo.OutputSymbol)
      if (mapFuncOperands.find(output.str()) != mapFuncOperands.end())
        outputOperands.push_back(mapFuncOperands[output.str()]);

    if (inputOperands.size() == 0)
      inputOperands.append(args);
    auto replaced = mlirclang::replaceFuncByOperation(
        tocall, LTInfo.SymbolTable[tocall.getName()], builder, inputOperands,
        outputOperands);
    if (replaced->getNumResults() == 0)
      return ValueCategory();
    else
      return ValueCategory(replaced->getResult(0),
                           /*isReference=*/false);
  }

  bool isArrayReturn = false;
  if (!retReference)
    Glob.getMLIRType(retType, &isArrayReturn);

  mlir::Value alloc;
  if (isArrayReturn) {
    auto mt =
        Glob.getMLIRType(Glob.CGM.getContext().getLValueReferenceType(retType))
            .cast<MemRefType>();

    auto shape = std::vector<int64_t>(mt.getShape());
    assert(shape.size() == 2);

    auto pshape = shape[0];
    if (pshape == ShapedType::kDynamic)
      shape[0] = 1;

    OpBuilder abuilder(builder.getContext());
    abuilder.setInsertionPointToStart(allocationScope);
    alloc = abuilder.create<mlir::memref::AllocaOp>(
        loc, mlir::MemRefType::get(shape, mt.getElementType(),
                                   MemRefLayoutAttrInterface(),
                                   mt.getMemorySpace()));
    shape[0] = pshape;
    alloc = builder.create<mlir::memref::CastOp>(
        loc,
        mlir::MemRefType::get(shape, mt.getElementType(),
                              MemRefLayoutAttrInterface(), mt.getMemorySpace()),
        alloc);
    args.push_back(alloc);
  }

  if (auto *CU = dyn_cast<CUDAKernelCallExpr>(expr)) {
    auto l0 = Visit(CU->getConfig()->getArg(0));
    assert(l0.isReference);
    mlir::Value blocks[3];
    mlir::Value val = l0.val;
    if (auto MT = dyn_cast<MemRefType>(val.getType())) {
      if (MT.getElementType().isa<LLVM::LLVMStructType>() &&
          MT.getShape().size() == 1) {
        val = builder.create<polygeist::Memref2PointerOp>(
            loc,
            LLVM::LLVMPointerType::get(MT.getElementType(),
                                       MT.getMemorySpaceAsInt()),
            val);
      }
    }
    for (int i = 0; i < 3; i++) {
      if (auto MT = dyn_cast<MemRefType>(val.getType())) {
        mlir::Value idx[] = {getConstantIndex(0), getConstantIndex(i)};
        assert(MT.getShape().size() == 2);
        blocks[i] = builder.create<IndexCastOp>(
            loc, mlir::IndexType::get(builder.getContext()),
            builder.create<mlir::memref::LoadOp>(loc, val, idx));
      } else {
        mlir::Value idx[] = {builder.create<arith::ConstantIntOp>(loc, 0, 32),
                             builder.create<arith::ConstantIntOp>(loc, i, 32)};
        auto PT = val.getType().cast<LLVM::LLVMPointerType>();
        auto ET = PT.getElementType().cast<LLVM::LLVMStructType>().getBody()[i];
        blocks[i] = builder.create<IndexCastOp>(
            loc, mlir::IndexType::get(builder.getContext()),
            builder.create<LLVM::LoadOp>(
                loc,
                builder.create<LLVM::GEPOp>(
                    loc, LLVM::LLVMPointerType::get(ET, PT.getAddressSpace()),
                    val, idx)));
      }
    }

    auto t0 = Visit(CU->getConfig()->getArg(1));
    assert(t0.isReference);
    mlir::Value threads[3];
    val = t0.val;
    if (auto MT = dyn_cast<MemRefType>(val.getType())) {
      if (MT.getElementType().isa<LLVM::LLVMStructType>() &&
          MT.getShape().size() == 1) {
        val = builder.create<polygeist::Memref2PointerOp>(
            loc,
            LLVM::LLVMPointerType::get(MT.getElementType(),
                                       MT.getMemorySpaceAsInt()),
            val);
      }
    }
    for (int i = 0; i < 3; i++) {
      if (auto MT = dyn_cast<MemRefType>(val.getType())) {
        mlir::Value idx[] = {getConstantIndex(0), getConstantIndex(i)};
        assert(MT.getShape().size() == 2);
        threads[i] = builder.create<IndexCastOp>(
            loc, mlir::IndexType::get(builder.getContext()),
            builder.create<mlir::memref::LoadOp>(loc, val, idx));
      } else {
        mlir::Value idx[] = {builder.create<arith::ConstantIntOp>(loc, 0, 32),
                             builder.create<arith::ConstantIntOp>(loc, i, 32)};
        auto PT = val.getType().cast<LLVM::LLVMPointerType>();
        auto ET = PT.getElementType().cast<LLVM::LLVMStructType>().getBody()[i];
        threads[i] = builder.create<IndexCastOp>(
            loc, mlir::IndexType::get(builder.getContext()),
            builder.create<LLVM::LoadOp>(
                loc,
                builder.create<LLVM::GEPOp>(
                    loc, LLVM::LLVMPointerType::get(ET, PT.getAddressSpace()),
                    val, idx)));
      }
    }
    mlir::Value stream = nullptr;
    SmallVector<mlir::Value, 1> asyncDependencies;
    if (3 < CU->getConfig()->getNumArgs() &&
        !isa<CXXDefaultArgExpr>(CU->getConfig()->getArg(3))) {
      stream = Visit(CU->getConfig()->getArg(3)).getValue(loc, builder);
      stream = builder.create<polygeist::StreamToTokenOp>(
          loc, builder.getType<gpu::AsyncTokenType>(), stream);
      assert(stream);
      asyncDependencies.push_back(stream);
    }
    auto op = builder.create<mlir::gpu::LaunchOp>(
        loc, blocks[0], blocks[1], blocks[2], threads[0], threads[1],
        threads[2],
        /*dynamic shmem size*/ nullptr,
        /*token type*/ stream ? stream.getType() : nullptr,
        /*dependencies*/ asyncDependencies);
    auto oldpoint = builder.getInsertionPoint();
    auto *oldblock = builder.getInsertionBlock();
    builder.setInsertionPointToStart(&op.getRegion().front());
    builder.create<CallOp>(loc, tocall, args);
    builder.create<gpu::TerminatorOp>(loc);
    builder.setInsertionPoint(oldblock, oldpoint);
    return nullptr;
  }

  // Try to rescue some mismatched types.
  castCallerArgs(tocall, args, builder);

  auto op = builder.create<CallOp>(loc, tocall, args);

  if (isArrayReturn) {
    // TODO remedy return
    if (retReference)
      expr->dump();
    assert(!retReference);
    return ValueCategory(alloc, /*isReference*/ true);
  } else if (op->getNumResults()) {
    return ValueCategory(op->getResult(0),
                         /*isReference*/ retReference);
  } else
    return nullptr;
  llvm::errs() << "do not support indirecto call of " << tocall << "\n";
  llvm_unreachable("no indirect");
}

mlir::Value MLIRScanner::getLLVM(Expr *E, bool isRef) {
  auto loc = getMLIRLocation(E->getExprLoc());

  auto sub = Visit(E);
  if (!sub.val) {
    E->dump();
  }
  assert(sub.val);

  bool isReference = E->isLValue() || E->isXValue();
  if (isReference) {
    assert(sub.isReference);
    mlir::Value val = sub.val;
    if (auto mt = dyn_cast<MemRefType>(val.getType())) {
      val =
          builder.create<polygeist::Memref2PointerOp>(loc, getOpaquePtr(), val);
    } else if (auto pt = dyn_cast<LLVM::LLVMPointerType>(val.getType())) {
      if (!pt.isOpaque())
        val = builder.create<LLVM::BitcastOp>(loc, getOpaquePtr(), val);
    }
    return val;
  }

  bool isArray = false;
  Glob.getMLIRType(E->getType(), &isArray);

  if (isArray) {
    assert(sub.isReference);
    auto mt = Glob.getMLIRType(Glob.CGM.getContext().getLValueReferenceType(
                                   E->getType()))
                  .cast<MemRefType>();
    auto shape = std::vector<int64_t>(mt.getShape());
    assert(shape.size() == 2);

    auto PT = LLVM::LLVMPointerType::get(
        Glob.typeTranslator.translateType(anonymize(getLLVMType(E->getType()))),
        0);
    if (true) {
      sub = ValueCategory(
          builder.create<polygeist::Memref2PointerOp>(loc, PT, sub.val),
          sub.isReference);
    } else {
      OpBuilder abuilder(builder.getContext());
      abuilder.setInsertionPointToStart(allocationScope);
      auto one = abuilder.create<ConstantIntOp>(loc, 1, 64);
      auto alloc = abuilder.create<mlir::LLVM::AllocaOp>(loc, PT, one, 0);
      ValueCategory(alloc, /*isRef*/ true)
          .store(loc, builder, sub, /*isArray*/ isArray);
      sub = ValueCategory(alloc, /*isRef*/ true);
    }
  }
  mlir::Value val;
  clang::QualType ct;
  if (!isRef) {
    val = sub.getValue(loc, builder);
    ct = E->getType();
  } else {
    if (!sub.isReference) {
      OpBuilder abuilder(builder.getContext());
      abuilder.setInsertionPointToStart(allocationScope);
      auto one = abuilder.create<ConstantIntOp>(loc, 1, 64);
      auto alloc = abuilder.create<mlir::LLVM::AllocaOp>(
          loc, LLVM::LLVMPointerType::get(builder.getContext()), one, 0);
      ValueCategory(alloc, /*isRef*/ true)
          .store(loc, builder, sub, /*isArray*/ isArray);
      sub = ValueCategory(alloc, /*isRef*/ true);
    }
    assert(sub.isReference);
    val = sub.val;
    ct = Glob.CGM.getContext().getLValueReferenceType(E->getType());
  }
  if (auto mt = dyn_cast<MemRefType>(val.getType())) {
    val = builder.create<polygeist::Memref2PointerOp>(loc, getOpaquePtr(), val);
  } else if (auto pt = dyn_cast<LLVM::LLVMPointerType>(val.getType())) {
    if (!pt.isOpaque())
      val = builder.create<LLVM::BitcastOp>(loc, getOpaquePtr(), val);
  }
  return val;
}

std::pair<ValueCategory, bool>
MLIRScanner::EmitClangBuiltinCallExpr(clang::CallExpr *expr) {
  auto success = [&](auto v) { return make_pair(v, true); };
  auto failure = [&]() { return make_pair(ValueCategory(), false); };
  auto loc = getMLIRLocation(expr->getExprLoc());

  switch (expr->getBuiltinCallee()) {
  case clang::Builtin::BImove:
  case clang::Builtin::BImove_if_noexcept:
  case clang::Builtin::BIforward:
  case clang::Builtin::BIas_const: {
    auto V = Visit(expr->getArg(0));
    return make_pair(V, true);
  }
  case clang::Builtin::BIaddressof:
  case clang::Builtin::BI__addressof:
  case clang::Builtin::BI__builtin_addressof: {
    auto V = Visit(expr->getArg(0));
    assert(V.isReference);
    mlir::Value val = V.val;
    auto T = getMLIRType(expr->getType());
    if (T == val.getType())
      return make_pair(ValueCategory(val, /*isRef*/ false), true);
    if (T.isa<LLVM::LLVMPointerType>()) {
      if (val.getType().isa<MemRefType>())
        val = builder.create<polygeist::Memref2PointerOp>(loc, T, val);
      else if (T != val.getType())
        val = builder.create<LLVM::BitcastOp>(loc, T, val);
      return make_pair(ValueCategory(val, /*isRef*/ false), true);
    } else {
      assert(T.isa<MemRefType>());
      if (val.getType().isa<MemRefType>())
        val = builder.create<polygeist::Memref2PointerOp>(
            loc, LLVM::LLVMPointerType::get(builder.getI8Type()), val);
      if (val.getType().isa<LLVM::LLVMPointerType>())
        val = builder.create<polygeist::Pointer2MemrefOp>(loc, T, val);
      return make_pair(ValueCategory(val, /*isRef*/ false), true);
    }
    expr->dump();
    llvm::errs() << " val: " << val << " T: " << T << "\n";
    llvm_unreachable("unhandled builtin addressof");
  }
  case Builtin::BI__builtin_operator_new: {
    mlir::Value count = Visit(*expr->arg_begin()).getValue(loc, builder);
    count = builder.create<IndexCastOp>(
        loc, mlir::IndexType::get(builder.getContext()), count);
    auto ty = getMLIRType(expr->getType());
    mlir::Value alloc;
    if (auto mt = dyn_cast<mlir::MemRefType>(ty)) {
      auto shape = std::vector<int64_t>(mt.getShape());
      mlir::Value args[1] = {count};
      alloc = builder.create<mlir::memref::AllocOp>(loc, mt, args);
    } else {
      auto PT = ty.cast<LLVM::LLVMPointerType>();
      alloc = builder.create<mlir::LLVM::BitcastOp>(
          loc, ty, Glob.CallMalloc(builder, loc, count));
    }
    return make_pair(ValueCategory(alloc, /*isRef*/ false), true);
  }
  case Builtin::BI__builtin_operator_delete: {
    mlir::Value toDelete = Visit(*expr->arg_begin()).getValue(loc, builder);
    if (toDelete.getType().isa<mlir::MemRefType>()) {
      builder.create<mlir::memref::DeallocOp>(loc, toDelete);
    } else {
      mlir::Value args[1] = {
          builder.create<LLVM::BitcastOp>(loc, getOpaquePtr(), toDelete)};
      builder.create<mlir::LLVM::CallOp>(loc, Glob.GetOrCreateFreeFunction(),
                                         args);
    }
    return make_pair(nullptr, true);
  }
  case Builtin::BI__builtin_constant_p: {
    auto resultType = getMLIRType(expr->getType());
    llvm::errs() << "warning: assuming __builtin_constant_p to be false\n";
    return make_pair(
        ValueCategory(builder.create<arith::ConstantIntOp>(loc, 0, resultType),
                      /*isRef*/ false),
        true);
  }
  case Builtin::BI__builtin_unreachable: {
    llvm::errs() << "warning: ignoring __builtin_unreachable\n";
    return make_pair(nullptr, true);
  }
  case Builtin::BI__builtin_is_constant_evaluated: {
    auto resultType = getMLIRType(expr->getType());
    llvm::errs()
        << "warning: assuming __builtin_is_constant_evaluated to be false\n";
    return success(
        ValueCategory(builder.create<arith::ConstantIntOp>(loc, 0, resultType),
                      /*isRef*/ false));
  }
  case Builtin::BIsqrt:
  case Builtin::BIsqrtf:
  case Builtin::BIsqrtl:
  case Builtin::BI__builtin_sqrt:
  case Builtin::BI__builtin_sqrtf:
  case Builtin::BI__builtin_sqrtf16:
  case Builtin::BI__builtin_sqrtl:
  case Builtin::BI__builtin_sqrtf128:
  case Builtin::BI__builtin_elementwise_sqrt: {
    auto v = Visit(expr->getArg(0));
    assert(!v.isReference);
    Value res = builder.create<math::SqrtOp>(loc, v.val);
    auto postTy = getMLIRType(expr->getType());
    return success(ValueCategory(res, /*isRef*/ false));
  }
  case Builtin::BI__builtin_clzs:
  case Builtin::BI__builtin_clz:
  case Builtin::BI__builtin_clzl:
  case Builtin::BI__builtin_clzll: {
    auto v = Visit(expr->getArg(0));
    assert(!v.isReference);
    Value res = builder.create<math::CountLeadingZerosOp>(loc, v.val);
    auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
    return success(
        ValueCategory(castInteger(builder, loc, res, postTy), /*isRef*/ false));
  }
  case Builtin::BI__builtin_ctzs:
  case Builtin::BI__builtin_ctz:
  case Builtin::BI__builtin_ctzl:
  case Builtin::BI__builtin_ctzll: {
    auto v = Visit(expr->getArg(0));
    assert(!v.isReference);
    Value res = builder.create<math::CountTrailingZerosOp>(loc, v.val);
    auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
    return success(
        ValueCategory(castInteger(builder, loc, res, postTy), /*isRef*/ false));
  }
  default:
    break;
  }
  return make_pair(ValueCategory(), false);
}

ValueCategory MLIRScanner::VisitCallExpr(clang::CallExpr *expr) {
  auto loc = getMLIRLocation(expr->getExprLoc());
  /*
  if (auto ic = dyn_cast<ImplicitCastExpr>(expr->getCallee()))
    if (auto sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__shfl_up_sync") {
        std::vector<mlir::Value> args;
        for (auto a : expr->arguments()) {
          args.push_back(Visit(a).getValue(loc, builder));
        }
        builder.create<gpu::ShuffleOp>(loc, );
        llvm_unreachable("__shfl_up_sync unhandled");
        return nullptr;
      }
    }
  */

  // Check for math functions in the Kokkos namespace, since many of
  // these have the same name as std/builtin functions.
  if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee())) {
    if (auto *dre = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
      std::string declName = dre->getDecl()->getQualifiedNameAsString();
      if (isKokkosMathFunction(declName)) {
        // Recognized functions by name without namespace prefix
        return VisitKokkosMathFunction(dre->getDecl()->getNameAsString(), expr);
      }
    }
  }
  auto valEmitted = EmitGPUCallExpr(expr);
  if (valEmitted.second)
    return valEmitted.first;

  valEmitted = EmitBuiltinOps(expr);
  if (valEmitted.second)
    return valEmitted.first;

  valEmitted = EmitClangBuiltinCallExpr(expr);
  if (valEmitted.second)
    return valEmitted.first;

  if (auto *oc = dyn_cast<CXXOperatorCallExpr>(expr)) {
    if (oc->getOperator() == clang::OO_EqualEqual) {
      if (auto *lhs = dyn_cast<CXXTypeidExpr>(expr->getArg(0))) {
        if (auto *rhs = dyn_cast<CXXTypeidExpr>(expr->getArg(1))) {
          QualType LT = lhs->isTypeOperand()
                            ? lhs->getTypeOperand(Glob.CGM.getContext())
                            : lhs->getExprOperand()->getType();
          QualType RT = rhs->isTypeOperand()
                            ? rhs->getTypeOperand(Glob.CGM.getContext())
                            : rhs->getExprOperand()->getType();
          llvm::Constant *LC = Glob.CGM.GetAddrOfRTTIDescriptor(LT);
          llvm::Constant *RC = Glob.CGM.GetAddrOfRTTIDescriptor(RT);
          auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
          return ValueCategory(
              builder.create<arith::ConstantIntOp>(loc, LC == RC, postTy),
              false);
        }
      }
    }
  }
  if (auto *oc = dyn_cast<CXXMemberCallExpr>(expr)) {
    if (auto *lhs = dyn_cast<CXXTypeidExpr>(oc->getImplicitObjectArgument())) {
      if (auto *ic = dyn_cast<MemberExpr>(expr->getCallee()))
        if (auto *sr = dyn_cast<NamedDecl>(ic->getMemberDecl())) {
          if (sr->getIdentifier() && sr->getName() == "name") {
            QualType LT = lhs->isTypeOperand()
                              ? lhs->getTypeOperand(Glob.CGM.getContext())
                              : lhs->getExprOperand()->getType();
            llvm::Constant *LC = Glob.CGM.GetAddrOfRTTIDescriptor(LT);
            while (auto *CE = dyn_cast<llvm::ConstantExpr>(LC))
              LC = CE->getOperand(0);
            std::string val = cast<llvm::GlobalVariable>(LC)->getName().str();
            return CommonArrayToPointer(
                loc, ValueCategory(
                         Glob.GetOrCreateGlobalLLVMString(loc, builder, val),
                         /*isReference*/ true));
          }
        }
    }
  }

  if (auto *ps = dyn_cast<CXXPseudoDestructorExpr>(expr->getCallee())) {
    return Visit(ps);
  }

  // Check for functions in the Kokkos namespace
  if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee())) {
    if (auto *dre = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
      std::string declName = dre->getDecl()->getQualifiedNameAsString();
      if (auto fd = dyn_cast<FunctionDecl>(dre->getDecl())) {
        if (declName == "Kokkos::parallel_for") {
          VisitKokkosParallel(expr, false);
          return ValueCategory();
        }
        if (declName == "Kokkos::parallel_reduce") {
          VisitKokkosParallel(expr, true);
          return ValueCategory();
        }
      }
    }
  }

  if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee()))
    if (auto *sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "atomicAdd" ||
           sr->getDecl()->getName() == "atomicOr" ||
           sr->getDecl()->getName() == "atomicAnd")) {
        std::vector<ValueCategory> args;
        for (auto *a : expr->arguments()) {
          args.push_back(Visit(a));
        }
        auto a0 = args[0].getValue(loc, builder);
        auto a1 = args[1].getValue(loc, builder);
        AtomicRMWKind op;
        LLVM::AtomicBinOp lop;
        if (sr->getDecl()->getName() == "atomicAdd") {
          if (a1.getType().isa<mlir::IntegerType>()) {
            op = AtomicRMWKind::addi;
            lop = LLVM::AtomicBinOp::add;
          } else {
            op = AtomicRMWKind::addf;
            lop = LLVM::AtomicBinOp::fadd;
          }
        } else if (sr->getDecl()->getName() == "atomicOr") {
          op = AtomicRMWKind::ori;
          lop = LLVM::AtomicBinOp::_or;
        } else if (sr->getDecl()->getName() == "atomicAnd") {
          op = AtomicRMWKind::andi;
          lop = LLVM::AtomicBinOp::_and;
        } else
          assert(0);

        if (a0.getType().isa<MemRefType>())
          return ValueCategory(
              builder.create<memref::AtomicRMWOp>(
                  loc, a1.getType(), op, a1, a0,
                  std::vector<mlir::Value>({getConstantIndex(0)})),
              /*isReference*/ false);
        else
          return ValueCategory(
              builder.create<LLVM::AtomicRMWOp>(loc, lop, a0, a1,
                                                LLVM::AtomicOrdering::acq_rel),
              /*isReference*/ false);
      }
    }

  // ETP:  Test replacing the function call vec_elem(v,i) with MLIR equivalent of v[i]
  //       This is no longer used but is being kept for future reference on adding custom handling
  //       of certain functions.

  // if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee())) {
  //   if (auto *sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
  //     if (sr->getDecl()->getIdentifier() && sr->getDecl()->getName() == "vec_elem") {
  //       auto loc = getMLIRLocation(expr->getExprLoc());
  //       assert(expr->getNumArgs() == 2);
  //       auto arg0 = expr->getArg(0);  // v
  //       auto arg1 = expr->getArg(1);  // i

  //       auto moo = Visit(arg0);  // parse v
  //       auto rhs = Visit(arg1).getValue(loc, builder);  // parse i
  //       // Check the RHS has been successfully emitted
  //       assert(rhs);
  //       auto idx = castToIndex(getMLIRLocation(expr->getEndLoc()), rhs);
  //       bool isArray = false;
  //       if (!Glob.CGM.getContext().getAsArrayType(arg0->getType()))
  //         Glob.getMLIRType(arg0->getType(), &isArray);
  //       return CommonArrayLookup(loc, moo, idx, isArray);
  //     }
  //   }
  // }

  // ETP:  replace View::extent(n) with memref.dim
  if (auto *cc = dyn_cast<CXXMemberCallExpr>(expr)) {
    if (auto *me = dyn_cast<MemberExpr>(cc->getCallee())) {
      if (isViewLike(me->getBase()->getType())) {
        if (auto *sr = dyn_cast<NamedDecl>(me->getMemberDecl())) {
          if (sr->getIdentifier() && sr->getName() == "extent") {
            assert(cc->getNumArgs() == 1);
            mlir::Value dim = Visit(cc->getArg(0)).getValue(loc, builder);
            mlir::Value index = castToIndex(loc, dim);
            mlir::Value memrefOperand = Visit(cc->getImplicitObjectArgument()).getValue(loc, builder);
            mlir::Value dimOpResult = builder.create<mlir::memref::DimOp>(
              loc, memrefOperand, index);
            return ValueCategory(dimOpResult, false);
          }
        }
      }
    }
  }

  // ETP:  replace View::operator() with memref.subview
  if (auto *cc = dyn_cast<CXXOperatorCallExpr>(expr)) {
    auto *arg0 = cc->getArg(0);
    if (isViewLike(arg0->getType())) {
      auto op = cc->getOperator();
      if (op == OO_Call) {
        assert(expr->getNumArgs() >= 2);

        // Get LHS as memref
        auto moo = Visit(arg0);
        auto array = moo.getValue(loc,builder);
        mlir::MemRefType array_memref = array.getType().cast<MemRefType>();
        const int rank = array_memref.getRank();
        assert(unsigned(rank+1) == expr->getNumArgs());

        // Get indices (subscripts)
        SmallVector<OpFoldResult> offsets;
        for (int i=0; i<rank; ++i) {
          auto rhs = Visit(cc->getArg(i+1)).getValue(loc, builder);
          auto idx = castToIndex(getMLIRLocation(expr->getEndLoc()), rhs);
          offsets.push_back(idx);
        }

        // Create a 1x1x...x1 subview at offsets (i1,...,in)
        // Loads and stores to this subview will be optimized out in later passes
        SmallVector<OpFoldResult> sizes(rank, builder.getIndexAttr(1));
        SmallVector<OpFoldResult> strides(rank, builder.getIndexAttr(1));
        mlir::Value subview = builder.create<memref::SubViewOp>(
          loc,             // location
          array,           // source
          offsets,         // offsets
          sizes,           // sizes
          strides          // strides
        );
        return ValueCategory(subview, /*isReference*/ true);
      }
    }
  }

  // BMK: replace TeamPolicy::member_type::league_rank() call with llvm.extractvalue
  if (auto *cc = dyn_cast<CXXMemberCallExpr>(expr)) {
    if (auto *me = dyn_cast<MemberExpr>(cc->getCallee())) {
      if (isTeamMemberType(&*(me->getBase()->getType()))) {
        if (auto *sr = dyn_cast<NamedDecl>(me->getMemberDecl())) {
          if (sr->getIdentifier() && sr->getName() == "league_rank") {
            assert(cc->getNumArgs() == 0);
            mlir::Value member = Visit(cc->getImplicitObjectArgument()).getValue(loc, builder);
            mlir::Value leagueRank = builder.create<LLVM::ExtractValueOp>(loc, member, 1);
            return ValueCategory(leagueRank, false);
          }
        }
      }
    }
  }

  if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee()))
    if (auto *sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__powf" ||
           sr->getDecl()->getName() == "pow" ||
           sr->getDecl()->getName() == "__nv_pow" ||
           sr->getDecl()->getName() == "__nv_powf" ||
           sr->getDecl()->getName() == "__powi" ||
           sr->getDecl()->getName() == "powi" ||
           sr->getDecl()->getName() == "__nv_powi" ||
           sr->getDecl()->getName() == "__nv_powi" ||
           sr->getDecl()->getName() == "powf")) {
        auto mlirType = getMLIRType(expr->getType());
        std::vector<mlir::Value> args;
        for (auto *a : expr->arguments()) {
          args.push_back(Visit(a).getValue(loc, builder));
        }
        if (args[1].getType().isa<mlir::IntegerType>())
          return ValueCategory(
              builder.create<LLVM::PowIOp>(loc, mlirType, args[0], args[1]),
              /*isReference*/ false);
        else
          return ValueCategory(
              builder.create<math::PowFOp>(loc, mlirType, args[0], args[1]),
              /*isReference*/ false);
      }
    }
  if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee()))
    if (auto *sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__builtin_expect") {
        llvm::errs() << "warning: ignoring __builtin_expect\n";
        return Visit(expr->getArg(0));
      }
    }
  if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee()))
    if (auto *sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__nv_fabsf" ||
           sr->getDecl()->getName() == "__nv_fabs" ||
           sr->getDecl()->getName() == "__nv_abs" ||
           sr->getDecl()->getName() == "fabs" ||
           sr->getDecl()->getName() == "fabsf" ||
           sr->getDecl()->getName() == "__builtin_fabs" ||
           sr->getDecl()->getName() == "__builtin_fabsf")) {
        // isinf(x)    --> fabs(x) == infinity
        // isfinite(x) --> fabs(x) != infinity
        // x != NaN via the ordered compare in either case.
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value Fabs;
        if (V.getType().isa<mlir::FloatType>())
          Fabs = builder.create<math::AbsFOp>(loc, V);
        else {
          auto zero = builder.create<arith::ConstantIntOp>(
              loc, 0, V.getType().cast<mlir::IntegerType>().getWidth());
          Fabs = builder.create<SelectOp>(
              loc,
              builder.create<arith::CmpIOp>(loc, CmpIPredicate::sge, V, zero),
              V, builder.create<arith::SubIOp>(loc, zero, V));
        }
        return ValueCategory(Fabs, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__nv_mul24") {
        mlir::Value V0 = getLLVM(expr->getArg(0));
        mlir::Value V1 = getLLVM(expr->getArg(1));
        auto c8 = builder.create<arith::ConstantIntOp>(loc, 8, 32);
        V0 = builder.create<arith::ShLIOp>(loc, V0, c8);
        V0 = builder.create<arith::ShRUIOp>(loc, V0, c8);
        V1 = builder.create<arith::ShLIOp>(loc, V1, c8);
        V1 = builder.create<arith::ShRUIOp>(loc, V1, c8);
        return ValueCategory(builder.create<MulIOp>(loc, V0, V1), false);
      }
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__nv_umulhi") {
        mlir::Value V0 = getLLVM(expr->getArg(0));
        mlir::Value V1 = getLLVM(expr->getArg(1));
        auto I64 = builder.getIntegerType(64);
        auto I32 = builder.getIntegerType(32);
        V0 = builder.create<ExtUIOp>(loc, I64, V0);
        V1 = builder.create<ExtUIOp>(loc, I64, V1);
        mlir::Value R = builder.create<arith::MulIOp>(loc, V0, V1);
        auto c32 = builder.create<arith::ConstantIntOp>(loc, 32, 64);
        R = builder.create<arith::ShRUIOp>(loc, R, c32);
        R = builder.create<TruncIOp>(loc, I32, R);
        return ValueCategory(R, false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_frexp" ||
           sr->getDecl()->getName() == "__builtin_frexpf" ||
           sr->getDecl()->getName() == "__builtin_frexpl" ||
           sr->getDecl()->getName() == "__builtin_frexpf128")) {
        mlir::Value V0 = getLLVM(expr->getArg(0));
        mlir::Value V1 = getLLVM(expr->getArg(1));

        auto name = sr->getDecl()
                        ->getName()
                        .substr(std::string("__builtin_").length())
                        .str();

        if (Glob.functions.find(name) == Glob.functions.end()) {
          std::vector<mlir::Type> types{V0.getType(), V1.getType()};

          auto RT = getMLIRType(expr->getType());
          std::vector<mlir::Type> rettypes{RT};
          mlir::OpBuilder mbuilder(Glob.module->getContext());
          auto funcType = mbuilder.getFunctionType(types, rettypes);
          Glob.functions[name] = mlir::func::FuncOp(mlir::func::FuncOp::create(
              builder.getUnknownLoc(), name, funcType));
          SymbolTable::setSymbolVisibility(Glob.functions[name],
                                           SymbolTable::Visibility::Private);
          Glob.module->push_back(Glob.functions[name]);
        }

        mlir::Value vals[] = {V0, V1};
        return ValueCategory(
            builder.create<CallOp>(loc, Glob.functions[name], vals)
                .getResult(0),
            false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_strlen" ||
           sr->getDecl()->getName() == "strlen")) {
        mlir::Value V0 = getLLVM(expr->getArg(0));

        const auto *name = "strlen";

        if (Glob.functions.find(name) == Glob.functions.end()) {
          std::vector<mlir::Type> types{V0.getType()};

          auto RT = getMLIRType(expr->getType());
          std::vector<mlir::Type> rettypes{RT};
          mlir::OpBuilder mbuilder(Glob.module->getContext());
          auto funcType = mbuilder.getFunctionType(types, rettypes);
          Glob.functions[name] = mlir::func::FuncOp(mlir::func::FuncOp::create(
              builder.getUnknownLoc(), name, funcType));
          SymbolTable::setSymbolVisibility(Glob.functions[name],
                                           SymbolTable::Visibility::Private);
          Glob.module->push_back(Glob.functions[name]);
        }

        mlir::Value vals[] = {V0};
        return ValueCategory(
            builder.create<CallOp>(loc, Glob.functions[name], vals)
                .getResult(0),
            false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_isfinite" ||
           sr->getDecl()->getName() == "__builtin_isinf" ||
           sr->getDecl()->getName() == "__nv_isinff")) {
        // isinf(x)    --> fabs(x) == infinity
        // isfinite(x) --> fabs(x) != infinity
        // x != NaN via the ordered compare in either case.
        mlir::Value V = getLLVM(expr->getArg(0));
        auto Ty = V.getType().cast<mlir::FloatType>();
        mlir::Value Fabs = builder.create<math::AbsFOp>(loc, V);
        auto Infinity = builder.create<ConstantFloatOp>(
            loc, APFloat::getInf(Ty.getFloatSemantics()), Ty);
        auto Pred = (sr->getDecl()->getName() == "__builtin_isinf" ||
                     sr->getDecl()->getName() == "__nv_isinff")
                        ? CmpFPredicate::OEQ
                        : CmpFPredicate::ONE;
        mlir::Value FCmp = builder.create<CmpFOp>(loc, Pred, Fabs, Infinity);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, FCmp);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_isnan" ||
           sr->getDecl()->getName() == "__nv_isnanf")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value Eq = builder.create<CmpFOp>(loc, CmpFPredicate::UNO, V, V);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, Eq);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_isnormal")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        auto Ty = V.getType().cast<mlir::FloatType>();
        mlir::Value Eq = builder.create<CmpFOp>(loc, CmpFPredicate::OEQ, V, V);

        mlir::Value Abs = builder.create<math::AbsFOp>(loc, V);
        auto Infinity = builder.create<ConstantFloatOp>(
            loc, APFloat::getInf(Ty.getFloatSemantics()), Ty);
        mlir::Value IsLessThanInf =
            builder.create<CmpFOp>(loc, CmpFPredicate::ULT, Abs, Infinity);
        APFloat Smallest =
            APFloat::getSmallestNormalized(Ty.getFloatSemantics());
        auto SmallestV = builder.create<ConstantFloatOp>(loc, Smallest, Ty);
        mlir::Value IsNormal =
            builder.create<CmpFOp>(loc, CmpFPredicate::UGE, Abs, SmallestV);
        V = builder.create<AndIOp>(loc, Eq, IsLessThanInf);
        V = builder.create<AndIOp>(loc, V, IsNormal);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, V);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__builtin_signbit") {
        mlir::Value V = getLLVM(expr->getArg(0));
        auto Ty = V.getType().cast<mlir::FloatType>();
        auto ITy = builder.getIntegerType(Ty.getWidth());
        mlir::Value BC = builder.create<BitcastOp>(loc, ITy, V);
        auto ZeroV = builder.create<ConstantIntOp>(loc, 0, ITy);
        V = builder.create<CmpIOp>(loc, CmpIPredicate::slt, BC, ZeroV);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, V);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__builtin_isgreater") {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<CmpFOp>(loc, CmpFPredicate::OGT, V, V2);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, V);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__builtin_isgreaterequal") {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<CmpFOp>(loc, CmpFPredicate::OGE, V, V2);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, V);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__builtin_isless") {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<CmpFOp>(loc, CmpFPredicate::OLT, V, V2);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, V);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__builtin_islessequal") {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<CmpFOp>(loc, CmpFPredicate::OLE, V, V2);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, V);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__builtin_islessgreater") {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<CmpFOp>(loc, CmpFPredicate::ONE, V, V2);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, V);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          sr->getDecl()->getName() == "__builtin_isunordered") {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<CmpFOp>(loc, CmpFPredicate::UNO, V, V2);
        auto postTy = getMLIRType(expr->getType()).cast<mlir::IntegerType>();
        mlir::Value res = builder.create<ExtUIOp>(loc, postTy, V);
        return ValueCategory(res, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_pow" ||
           sr->getDecl()->getName() == "__builtin_powf" ||
           sr->getDecl()->getName() == "__builtin_powl")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<math::PowFOp>(loc, V, V2);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__nv_fmodf")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<mlir::LLVM::FRemOp>(loc, V.getType(), V, V2);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_atanh" ||
           sr->getDecl()->getName() == "__builtin_atanhf" ||
           sr->getDecl()->getName() == "__builtin_atanhl")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        V = builder.create<math::AtanOp>(loc, V);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__nv_scalbn" ||
           sr->getDecl()->getName() == "__nv_scalbnf" ||
           sr->getDecl()->getName() == "__nv_scalbnl")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        auto name = sr->getDecl()->getName().substr(5).str();
        std::vector<mlir::Type> types{V.getType(), V2.getType()};
        auto RT = getMLIRType(expr->getType());

        std::vector<mlir::Type> rettypes{RT};

        mlir::OpBuilder mbuilder(Glob.module->getContext());
        auto funcType = mbuilder.getFunctionType(types, rettypes);
        mlir::func::FuncOp function =
            mlir::func::FuncOp(mlir::func::FuncOp::create(
                builder.getUnknownLoc(), name, funcType));
        SymbolTable::setSymbolVisibility(function,
                                         SymbolTable::Visibility::Private);

        Glob.functions[name] = function;
        Glob.module->push_back(function);
        mlir::Value vals[] = {V, V2};
        V = builder.create<CallOp>(loc, function, vals).getResult(0);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__nv_dmul_rn")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<MulFOp>(loc, V, V2);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__nv_dadd_rn")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<AddFOp>(loc, V, V2);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__nv_dsub_rn")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<SubFOp>(loc, V, V2);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_log2" ||
           sr->getDecl()->getName() == "__builtin_log2f" ||
           sr->getDecl()->getName() == "__builtin_log2l" ||
           sr->getDecl()->getName() == "__nv_log2" ||
           sr->getDecl()->getName() == "__nv_log2f" ||
           sr->getDecl()->getName() == "__nv_log2l")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        V = builder.create<math::Log2Op>(loc, V);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_log10" ||
           sr->getDecl()->getName() == "__builtin_log10f" ||
           sr->getDecl()->getName() == "__builtin_log10l" ||
           sr->getDecl()->getName() == "__nv_log10" ||
           sr->getDecl()->getName() == "__nv_log10f" ||
           sr->getDecl()->getName() == "__nv_log10l")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        V = builder.create<math::Log10Op>(loc, V);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_log1p" ||
           sr->getDecl()->getName() == "__builtin_log1pf" ||
           sr->getDecl()->getName() == "__builtin_log1pl")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        V = builder.create<math::Log1pOp>(loc, V);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_exp2" ||
           sr->getDecl()->getName() == "__builtin_exp2f" ||
           sr->getDecl()->getName() == "__builtin_exp2l")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        V = builder.create<math::Exp2Op>(loc, V);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_expm1" ||
           sr->getDecl()->getName() == "__builtin_expm1f" ||
           sr->getDecl()->getName() == "__builtin_expm1l")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        V = builder.create<math::ExpM1Op>(loc, V);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_copysign" ||
           sr->getDecl()->getName() == "__builtin_copysignf" ||
           sr->getDecl()->getName() == "__builtin_copysignl")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<LLVM::CopySignOp>(loc, V, V2);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_copysign" ||
           sr->getDecl()->getName() == "__builtin_copysignf" ||
           sr->getDecl()->getName() == "__builtin_copysignl")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<LLVM::CopySignOp>(loc, V, V2);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_fmax" ||
           sr->getDecl()->getName() == "__builtin_fmaxf" ||
           sr->getDecl()->getName() == "__builtin_fmaxl")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<LLVM::MaxNumOp>(loc, V, V2);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_fmin" ||
           sr->getDecl()->getName() == "__builtin_fminf" ||
           sr->getDecl()->getName() == "__builtin_fminl")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        V = builder.create<LLVM::MinNumOp>(loc, V, V2);
        return ValueCategory(V, /*isRef*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "__builtin_fma" ||
           sr->getDecl()->getName() == "__builtin_fmaf" ||
           sr->getDecl()->getName() == "__builtin_fmal")) {
        mlir::Value V = getLLVM(expr->getArg(0));
        mlir::Value V2 = getLLVM(expr->getArg(1));
        mlir::Value V3 = getLLVM(expr->getArg(2));
        V = builder.create<LLVM::FMAOp>(loc, V, V2, V3);
        return ValueCategory(V, /*isRef*/ false);
      }
    }

  if (!CStyleMemRef) {
    if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee()))
      if (auto *sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
        if ((sr->getDecl()->getIdentifier() &&
             (sr->getDecl()->getName() == "fscanf" ||
              sr->getDecl()->getName() == "scanf" ||
              sr->getDecl()->getName() == "__isoc99_sscanf" ||
              sr->getDecl()->getName() == "sscanf")) ||
            (isa<CXXOperatorCallExpr>(expr) &&
             cast<CXXOperatorCallExpr>(expr)->getOperator() ==
                 OO_GreaterGreater)) {
          const auto *tocall = EmitCallee(expr->getCallee());
          auto strcmpF = Glob.GetOrCreateLLVMFunction(tocall);

          std::vector<mlir::Value> args;
          std::vector<std::pair<mlir::Value, mlir::Value>> ops;
          std::map<const void *, size_t> counts;
          for (auto *a : expr->arguments()) {
            auto v = getLLVM(a);
            if (auto toptr = v.getDefiningOp<polygeist::Memref2PointerOp>()) {
              auto T = toptr.getType().cast<LLVM::LLVMPointerType>();
              auto idx = counts[T.getAsOpaquePointer()]++;
              auto aop = allocateBuffer(idx, T);
              args.push_back(aop.getResult());
              ops.emplace_back(aop.getResult(), toptr.getSource());
            } else
              args.push_back(v);
          }
          auto called = builder.create<mlir::LLVM::CallOp>(loc, strcmpF, args);
          for (auto pair : ops) {
            auto lop = builder.create<mlir::LLVM::LoadOp>(loc, pair.first);
            builder.create<mlir::memref::StoreOp>(
                loc, lop, pair.second,
                std::vector<mlir::Value>({getConstantIndex(0)}));
          }
          return ValueCategory(called.getResult(), /*isReference*/ false);
        }
      }
  }

  if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee()))
    if (auto *sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "memmove" ||
           sr->getDecl()->getName() == "__builtin_memmove")) {
        std::vector<mlir::Value> args = {getLLVM(expr->getArg(0)),
                                         getLLVM(expr->getArg(1)),
                                         getLLVM(expr->getArg(2))};
        builder.create<LLVM::MemmoveOp>(loc, args[0], args[1], args[2],
                                        /*isVolatile*/ false);
        return ValueCategory(args[0], /*isReference*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "memset" ||
           sr->getDecl()->getName() == "__builtin_memset")) {
        std::vector<mlir::Value> args = {getLLVM(expr->getArg(0)),
                                         getLLVM(expr->getArg(1)),
                                         getLLVM(expr->getArg(2))};

        args[1] = builder.create<TruncIOp>(loc, builder.getI8Type(), args[1]);
        builder.create<LLVM::MemsetOp>(loc, args[0], args[1], args[2],
                                       /*isVolatile*/ false);
        return ValueCategory(args[0], /*isReference*/ false);
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "memcpy" ||
           sr->getDecl()->getName() == "__builtin_memcpy")) {
        std::vector<mlir::Value> args = {getLLVM(expr->getArg(0)),
                                         getLLVM(expr->getArg(1)),
                                         getLLVM(expr->getArg(2))};
        builder.create<LLVM::MemcpyOp>(loc, args[0], args[1], args[2], false);
        return ValueCategory(args[0], /*isReference*/ false);
      }
      // TODO this only sets a preference so it is not needed but if possible
      // implement it
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "cudaFuncSetCacheConfig")) {
        return ValueCategory();
      }
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "cudaMemcpy" ||
           sr->getDecl()->getName() == "cudaMemcpyAsync" ||
           sr->getDecl()->getName() == "cudaMemcpyToSymbol" ||
           sr->getDecl()->getName() == "memcpy" ||
           sr->getDecl()->getName() == "__builtin_memcpy")) {
        auto *dstSub = expr->getArg(0);
        while (auto *BC = dyn_cast<clang::CastExpr>(dstSub))
          dstSub = BC->getSubExpr();
        auto *srcSub = expr->getArg(1);
        while (auto *BC = dyn_cast<clang::CastExpr>(srcSub))
          srcSub = BC->getSubExpr();

#if 0
        auto dstst = dstSub->getType()->getUnqualifiedDesugaredType();
        if (isa<clang::PointerType>(dstst) || isa<clang::ArrayType>(dstst)) {

          auto elem = isa<clang::PointerType>(dstst)
                          ? cast<clang::PointerType>(dstst)
                                ->getPointeeType()
                                ->getUnqualifiedDesugaredType()

                          : cast<clang::ArrayType>(dstst)
                                ->getElementType()
                                ->getUnqualifiedDesugaredType();
          auto melem = elem;
          if (auto BC = dyn_cast<clang::ArrayType>(melem))
            melem = BC->getElementType()->getUnqualifiedDesugaredType();

          auto srcst = srcSub->getType()->getUnqualifiedDesugaredType();
          auto selem = isa<clang::PointerType>(srcst)
                           ? cast<clang::PointerType>(srcst)
                                 ->getPointeeType()
                                 ->getUnqualifiedDesugaredType()

                           : cast<clang::ArrayType>(srcst)
                                 ->getElementType()
                                 ->getUnqualifiedDesugaredType();

          auto mselem = selem;
          if (auto BC = dyn_cast<clang::ArrayType>(mselem))
            mselem = BC->getElementType()->getUnqualifiedDesugaredType();

          if (melem == mselem) {
            mlir::Value dst;
            ValueCategory vdst = Visit(dstSub);
            if (isa<clang::PointerType>(dstst)) {
              dst = vdst.getValue(loc, builder);
            } else {
              assert(vdst.isReference);
              dst = vdst.val;
            }
            // if (dst.getType().isa<MemRefType>())
            {
              mlir::Value src;
              ValueCategory vsrc = Visit(srcSub);
              if (isa<clang::PointerType>(srcst)) {
                src = vsrc.getValue(loc, builder);
              } else {
                assert(vsrc.isReference);
                src = vsrc.val;
              }

              bool dstArray = false;
              Glob.getMLIRType(QualType(elem, 0), &dstArray);
              bool srcArray = false;
              Glob.getMLIRType(QualType(selem, 0), &srcArray);
              auto elemSize = getTypeSize(QualType(elem, 0));
              if (srcArray && !dstArray)
                elemSize = getTypeSize(QualType(selem, 0));
              mlir::Value size = builder.create<IndexCastOp>(
                  loc, Visit(expr->getArg(2)).getValue(loc, builder),
                  mlir::IndexType::get(builder.getContext()));
              size = builder.create<DivUIOp>(
                  loc, size, builder.create<ConstantIndexOp>(loc, elemSize));

              if (sr->getDecl()->getName() == "cudaMemcpyToSymbol") {
                mlir::Value offset = Visit(expr->getArg(3)).getValue(loc, builder);
                offset = builder.create<IndexCastOp>(
                    loc, offset, mlir::IndexType::get(builder.getContext()));
                offset = builder.create<DivUIOp>(
                    loc, offset,
                    builder.create<ConstantIndexOp>(loc, elemSize));
                // assert(!dstArray);
                if (auto mt = dyn_cast<MemRefType>(dst.getType())) {
                  auto shape = std::vector<int64_t>(mt.getShape());
                  shape[0] = ShapedType::kDynamic;
                  auto mt0 = mlir::MemRefType::get(shape, mt.getElementType(),
                                                   MemRefLayoutAttrInterface(),
                                                   mt.getMemorySpace());
                  dst = builder.create<polygeist::SubIndexOp>(loc, mt0, dst,
                                                              offset);
                } else {
                  mlir::Value idxs[] = {offset};
                  dst = builder.create<LLVM::GEPOp>(loc, dst.getType(), dst,
                                                    idxs);
                }
              }

              auto affineOp = builder.create<scf::ForOp>(
                  loc, getConstantIndex(0), size, getConstantIndex(1));

              auto oldpoint = builder.getInsertionPoint();
              auto oldblock = builder.getInsertionBlock();

              std::vector<mlir::Value> dstargs = {affineOp.getInductionVar()};
              std::vector<mlir::Value> srcargs = {affineOp.getInductionVar()};

              builder.setInsertionPointToStart(&affineOp.getLoopBody().front());

              if (dstArray) {
                std::vector<mlir::Value> start = {getConstantIndex(0)};
                auto mt = Glob.getMLIRType(Glob.CGM.getContext().getPointerType(
                                               QualType(elem, 0)))
                              .cast<MemRefType>();
                auto shape = std::vector<int64_t>(mt.getShape());
                assert(shape.size() > 0 && shape.back() != ShapedType::kDynamic);
                auto affineOp = builder.create<scf::ForOp>(
                    loc, getConstantIndex(0), getConstantIndex(shape.back()),
                    getConstantIndex(1));
                dstargs.push_back(affineOp.getInductionVar());
                builder.setInsertionPointToStart(
                    &affineOp.getLoopBody().front());
                if (srcArray) {
                  auto smt =
                      Glob.getMLIRType(Glob.CGM.getContext().getPointerType(
                                           QualType(elem, 0)))
                          .cast<MemRefType>();
                  auto sshape = std::vector<int64_t>(smt.getShape());
                  assert(sshape.size() > 0 && sshape.back() != ShapedType::kDynamic);
                  assert(sshape.back() == shape.back());
                  srcargs.push_back(affineOp.getInductionVar());
                } else {
                  srcargs[0] = builder.create<AddIOp>(
                      loc,
                      builder.create<MulIOp>(loc, srcargs[0],
                                             getConstantIndex(shape.back())),
                      affineOp.getInductionVar());
                }
              } else {
                if (srcArray) {
                  auto smt =
                      Glob.getMLIRType(Glob.CGM.getContext().getPointerType(
                                           QualType(selem, 0)))
                          .cast<MemRefType>();
                  auto sshape = std::vector<int64_t>(smt.getShape());
                  assert(sshape.size() > 0 && sshape.back() != ShapedType::kDynamic);
                  auto affineOp = builder.create<scf::ForOp>(
                      loc, getConstantIndex(0), getConstantIndex(sshape.back()),
                      getConstantIndex(1));
                  srcargs.push_back(affineOp.getInductionVar());
                  builder.setInsertionPointToStart(
                      &affineOp.getLoopBody().front());
                  dstargs[0] = builder.create<AddIOp>(
                      loc,
                      builder.create<MulIOp>(loc, dstargs[0],
                                             getConstantIndex(sshape.back())),
                      affineOp.getInductionVar());
                }
              }

              mlir::Value loaded;
              if (src.getType().isa<MemRefType>())
                loaded = builder.create<memref::LoadOp>(loc, src, srcargs);
              else {
                auto opt = src.getType().cast<LLVM::LLVMPointerType>();
                auto elty = LLVM::LLVMPointerType::get(opt.getElementType(),
                                                       opt.getAddressSpace());
                for (auto &val : srcargs) {
                  val = builder.create<IndexCastOp>(val.getLoc(), val,
                                                    builder.getI32Type());
                }
                loaded = builder.create<LLVM::LoadOp>(
                    loc, builder.create<LLVM::GEPOp>(loc, elty, src, srcargs));
              }
              if (dst.getType().isa<MemRefType>()) {
                builder.create<memref::StoreOp>(loc, loaded, dst, dstargs);
              } else {
                auto opt = dst.getType().cast<LLVM::LLVMPointerType>();
                auto elty = LLVM::LLVMPointerType::get(opt.getElementType(),
                                                       opt.getAddressSpace());
                for (auto &val : dstargs) {
                  val = builder.create<IndexCastOp>(val.getLoc(), val,
                                                    builder.getI32Type());
                }
                builder.create<LLVM::StoreOp>(
                    loc, loaded,
                    builder.create<LLVM::GEPOp>(loc, elty, dst, dstargs));
              }

              // TODO: set the value of the iteration value to the final bound
              // at the end of the loop.
              builder.setInsertionPoint(oldblock, oldpoint);

              auto retTy = getMLIRType(expr->getType());
              if (sr->getDecl()->getName() == "__builtin_memcpy" ||
                  retTy.isa<LLVM::LLVMPointerType>()) {
                if (dst.getType().isa<MemRefType>())
                  dst = builder.create<polygeist::Memref2PointerOp>(loc, retTy,
                                                                    dst);
                else
                  dst = builder.create<LLVM::BitcastOp>(loc, retTy, dst);
                if (dst.getType() != retTy) {
                    expr->dump();
                    llvm::errs() << " retTy: " << retTy << " dst: " << dst << "\n";
                }
                assert(dst.getType() == retTy);
                return ValueCategory(dst, /*isReference*/ false);
              } else {
                if (!retTy.isa<mlir::IntegerType>()) {
                  expr->dump();
                  llvm::errs() << " retTy: " << retTy << "\n";
                }
                return ValueCategory(
                    builder.create<ConstantIntOp>(loc, 0, retTy),
                    /*isReference*/ false);
              }
            }
          }
          /*
          function.dump();
          expr->dump();
          dstSub->dump();
          elem->dump();
          srcSub->dump();
          mselem->dump();
          llvm_unreachable("unhandled cudaMemcpy");
          */
        }
#endif
      }
    }

#if 0
  if (auto ic = dyn_cast<ImplicitCastExpr>(expr->getCallee()))
    if (auto sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
      if (sr->getDecl()->getIdentifier() &&
          (sr->getDecl()->getName() == "cudaMemset")) {
        if (auto IL = dyn_cast<clang::IntegerLiteral>(expr->getArg(1)))
          if (IL->getValue() == 0) {
            auto dstSub = expr->getArg(0);
            while (auto BC = dyn_cast<clang::CastExpr>(dstSub))
              dstSub = BC->getSubExpr();

            auto dstst = dstSub->getType()->getUnqualifiedDesugaredType();
            auto elem = isa<clang::PointerType>(dstst)
                            ? cast<clang::PointerType>(dstst)->getPointeeType()
                            : cast<clang::ArrayType>(dstst)->getElementType();
            mlir::Value dst;
            ValueCategory vdst = Visit(dstSub);
            if (isa<clang::PointerType>(dstst)) {
              dst = vdst.getValue(loc, builder);
            } else {
              assert(vdst.isReference);
              dst = vdst.val;
            }
            if (dst.getType().isa<MemRefType>()) {

              bool dstArray = false;
              auto melem = Glob.getMLIRType(elem, &dstArray);
              mlir::Value toStore;
              if (melem.isa<mlir::IntegerType>())
                toStore = builder.create<ConstantIntOp>(loc, 0, melem);
              else {
                auto ft = melem.cast<FloatType>();
                toStore = builder.create<ConstantFloatOp>(
                    loc, APFloat(ft.getFloatSemantics(), "0"), ft);
              }

              auto elemSize = getTypeSize(elem);
              mlir::Value size = builder.create<IndexCastOp>(
                  loc, Visit(expr->getArg(2)).getValue(loc, builder),
                  mlir::IndexType::get(builder.getContext()));
              size = builder.create<DivUIOp>(
                  loc, size, builder.create<ConstantIndexOp>(loc, elemSize));

              auto affineOp = builder.create<scf::ForOp>(
                  loc, getConstantIndex(0), size, getConstantIndex(1));

              auto oldpoint = builder.getInsertionPoint();
              auto oldblock = builder.getInsertionBlock();

              std::vector<mlir::Value> args = {affineOp.getInductionVar()};

              builder.setInsertionPointToStart(&affineOp.getLoopBody().front());

              if (dstArray) {
                std::vector<mlir::Value> start = {getConstantIndex(0)};
                auto mt =
                    Glob.getMLIRType(Glob.CGM.getContext().getPointerType(elem))
                        .cast<MemRefType>();
                auto shape = std::vector<int64_t>(mt.getShape());
                auto affineOp = builder.create<scf::ForOp>(
                    loc, getConstantIndex(0), getConstantIndex(shape[1]),
                    getConstantIndex(1));
                args.push_back(affineOp.getInductionVar());
                builder.setInsertionPointToStart(
                    &affineOp.getLoopBody().front());
              }

              builder.create<memref::StoreOp>(loc, toStore, dst, args);

              // TODO: set the value of the iteration value to the final bound
              // at the end of the loop.
              builder.setInsertionPoint(oldblock, oldpoint);

              auto retTy = getMLIRType(expr->getType());
              return ValueCategory(builder.create<ConstantIntOp>(loc, 0, retTy),
                                   /*isReference*/ false);
            }
          }
      }
    }
#endif

  if (auto BI = expr->getBuiltinCallee()) {
    if (Glob.CGM.getContext().BuiltinInfo.isLibFunction(BI)) {
      llvm::errs() << "warning: we fall back to libc call for "
                   << Glob.CGM.getContext().BuiltinInfo.getName(BI) << "\n";

      std::vector<mlir::Value> args;
      for (size_t i = 0; i < expr->getNumArgs(); i++) {
        args.push_back(getLLVM(expr->getArg(i)));
      }

      auto name = expr->getCalleeDecl()
                      ->getAsFunction()
                      ->getName()
                      .substr(std::string("__builtin_").length())
                      .str();

      if (Glob.functions.find(name) == Glob.functions.end()) {
        auto types = llvm::to_vector(
            llvm::map_range(args, [&](auto a) { return a.getType(); }));

        auto RT = getMLIRType(expr->getType());
        std::vector<mlir::Type> rettypes{RT};
        mlir::OpBuilder mbuilder(Glob.module->getContext());
        auto funcType = mbuilder.getFunctionType(types, rettypes);
        Glob.functions[name] = mlir::func::FuncOp(mlir::func::FuncOp::create(
            builder.getUnknownLoc(), name, funcType));
        SymbolTable::setSymbolVisibility(Glob.functions[name],
                                         SymbolTable::Visibility::Private);
        Glob.module->push_back(Glob.functions[name]);
      }
      return ValueCategory(
          builder.create<CallOp>(loc, Glob.functions[name], args).getResult(0),
          false);
    } else if (!Glob.CGM.getContext().BuiltinInfo.isPredefinedLibFunction(BI))
      llvm::errs() << "warning: we failed to emit call to builtin function "
                   << Glob.CGM.getContext().BuiltinInfo.getName(BI) << "\n";
  }

  const auto *callee = EmitCallee(expr->getCallee());
  /*
  if(callee) {
    llvm::errs() << "  Have callee: ";
    callee->dump();
  }
  else
    llvm::errs() << "  Callee is not a FunctionDecl\n";
  */

  std::set<std::string> funcs = {
      "fread",
      "read",
      "strcmp",
      "fputs",
      "puts",
      "memcpy",
      "getenv",
      "strrchr",
      "mkdir",
      "printf",
      "fprintf",
      "sprintf",
      "fwrite",
      "__builtin_memcpy",
      "cudaMemcpy",
      "cudaMemcpyAsync",
      "cudaMalloc",
      "cudaMallocHost",
      "cudaFree",
      "cudaFreeHost",
      "open",
      "gettimeofday",
      "fopen",
      "time",
      "memset",
      "cudaMemset",
      "strcpy",
      "close",
      "fclose",
      "atoi",
      "malloc",
      "calloc",
      "free",
      "fgets",
      "__errno_location",
      "__assert_fail",
      "cudaEventElapsedTime",
      "cudaEventSynchronize",
      "cudaDeviceGetAttribute",
      "cudaFuncGetAttributes",
      "cudaGetDevice",
      "cudaGetDeviceCount",
      "cudaMemGetInfo",
      "clock_gettime",
      "cudaOccupancyMaxActiveBlocksPerMultiprocessor",
      "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
      "cudaEventRecord"};
  if (!CStyleMemRef) {
    if (auto *ic = dyn_cast<ImplicitCastExpr>(expr->getCallee()))
      if (auto *sr = dyn_cast<DeclRefExpr>(ic->getSubExpr())) {
        StringRef name;
        if (auto *CC = dyn_cast<CXXConstructorDecl>(sr->getDecl()))
          name = Glob.CGM.getMangledName(
              GlobalDecl(CC, CXXCtorType::Ctor_Complete));
        else if (auto *CC = dyn_cast<CXXDestructorDecl>(sr->getDecl()))
          name = Glob.CGM.getMangledName(
              GlobalDecl(CC, CXXDtorType::Dtor_Complete));
        else if (sr->getDecl()->hasAttr<CUDAGlobalAttr>())
          name = Glob.CGM.getMangledName(GlobalDecl(
              cast<FunctionDecl>(sr->getDecl()), KernelReferenceKind::Kernel));
        else
          name = Glob.CGM.getMangledName(sr->getDecl());
        if (funcs.count(name.str()) || name.startswith("mkl_") ||
            name.startswith("MKL_") || name.startswith("cublas") ||
            name.startswith("cblas_")) {

          std::vector<mlir::Value> args;
          for (auto *a : expr->arguments()) {
            args.push_back(getLLVM(a, /*isRef*/ false));
          }
          mlir::Value called;

          if (callee) {
            auto strcmpF = Glob.GetOrCreateLLVMFunction(callee);
            called = builder.create<mlir::LLVM::CallOp>(loc, strcmpF, args)
                         .getResult();
          } else {
            args.insert(args.begin(),
                        getLLVM(expr->getCallee(), /*isRef*/ false));
            SmallVector<mlir::Type> RTs = {Glob.typeTranslator.translateType(
                anonymize(getLLVMType(expr->getType())))};
            if (RTs[0].isa<LLVM::LLVMVoidType>())
              RTs.clear();
            called =
                builder.create<mlir::LLVM::CallOp>(loc, RTs, args).getResult();
          }
          return ValueCategory(called, /*isReference*/ expr->isLValue() ||
                                           expr->isXValue());
        }
      }
  }

  if (!callee || callee->isVariadic()) {
    bool isReference = expr->isLValue() || expr->isXValue();
    std::vector<mlir::Value> args;
    mlir::Value called;
    if (callee) {
      auto strcmpF = Glob.GetOrCreateLLVMFunction(callee);
      std::vector<clang::QualType> types;
      if (auto CC = dyn_cast<CXXMethodDecl>(callee)) {
        types.push_back(CC->getThisType());
      }
      for (auto parm : callee->parameters()) {
        types.push_back(parm->getOriginalType());
      }
      size_t i = 0;
      for (auto *a : expr->arguments()) {
        bool isRef = false;
        if (i < types.size())
          isRef = types[i]->isReferenceType();
        i++;
        args.push_back(getLLVM(a, isRef));
      }
      called =
          builder.create<mlir::LLVM::CallOp>(loc, strcmpF, args).getResult();
    } else {
      llvm::errs() << "Emitting non-variadic, indirect call (like a lambda or functor)\n";
      mlir::Value fn = Visit(expr->getCallee()).getValue(loc, builder);
      if (auto MT = dyn_cast<MemRefType>(fn.getType())) {
        fn = builder.create<polygeist::Memref2PointerOp>(
            loc, LLVM::LLVMPointerType::get(MT.getElementType(), 0), fn);
      }
      //llvm::errs() << "The callable, in MLIR:\n";
      //fn.dump();
      auto PTF = fn.getType()
                     .cast<LLVM::LLVMPointerType>()
                     .getElementType()
                     .cast<LLVM::LLVMFunctionType>();
      SmallVector<mlir::Type, 1> argtys;
      bool needsChange = false;
      for (auto FT : PTF.getParams()) {
        if (auto mt = dyn_cast<MemRefType>(FT)) {
          argtys.push_back(LLVM::LLVMPointerType::get(mt.getElementType(), 0));
          needsChange = true;
        } else
          argtys.push_back(FT);
      }
      auto rt = PTF.getReturnType();
      if (auto mt = dyn_cast<MemRefType>(rt)) {
        rt = LLVM::LLVMPointerType::get(mt.getElementType(), 0);
        needsChange = true;
      }
      if (needsChange)
        fn = builder.create<LLVM::BitcastOp>(
            loc,
            LLVM::LLVMPointerType::get(
                LLVM::LLVMFunctionType::get(rt, argtys, PTF.isVarArg()), 0),
            fn);

      args.push_back(fn);
      //auto CT = expr->getType();
      // if (isReference)
      //  CT = Glob.CGM.getContext().getLValueReferenceType(CT);
      SmallVector<mlir::Type> RTs = {rt};
      // getMLIRType(CT)};

      auto ft = args[0]
                    .getType()
                    .cast<LLVM::LLVMPointerType>()
                    .getElementType()
                    .cast<LLVM::LLVMFunctionType>();
      auto ETy = expr->getCallee()->getType()->getUnqualifiedDesugaredType();
      ETy = cast<clang::PointerType>(ETy)
                ->getPointeeType()
                ->getUnqualifiedDesugaredType();
      auto CFT = dyn_cast<clang::FunctionProtoType>(ETy);
      std::vector<clang::QualType> types;
      if (CFT) {
        for (auto t : CFT->getParamTypes())
          types.push_back(t);
      } else {
        assert(isa<clang::FunctionNoProtoType>(ETy));
      }

      auto ETy2 = ETy->getCanonicalTypeUnqualified();

      const clang::CodeGen::CGFunctionInfo *FI;
      if (const FunctionProtoType *FPT = dyn_cast<FunctionProtoType>(ETy2)) {
        FI = &Glob.CGM.getTypes().arrangeFreeFunctionType(
            CanQual<FunctionProtoType>::CreateUnsafe(QualType(FPT, 0)));
      } else {
        const FunctionNoProtoType *FNPT = cast<FunctionNoProtoType>(ETy2);
        FI = &Glob.CGM.getTypes().arrangeFreeFunctionType(
            CanQual<FunctionNoProtoType>::CreateUnsafe(QualType(FNPT, 0)));
      }

      int i = 0;
      for (auto *a : expr->arguments()) {
        bool isRef = false;
        bool isArray = false;
        if (unsigned(i) < types.size()) {
          isRef = types[i]->isReferenceType();
          // auto inf = FI->arguments()[i].info;
          // isRef |= inf.isIndirect();
          Glob.getMLIRType(types[i], &isArray);
          isRef |= isArray;
        }

        auto sub = Visit(a);
        mlir::Value v;
        if (isRef) {
          if (!sub.isReference) {
            OpBuilder abuilder(builder.getContext());
            abuilder.setInsertionPointToStart(allocationScope);
            auto one = abuilder.create<ConstantIntOp>(loc, 1, 64);
            auto alloc = abuilder.create<mlir::LLVM::AllocaOp>(
                loc, LLVM::LLVMPointerType::get(sub.val.getType()), one, 0);
            ValueCategory(alloc, /*isRef*/ true)
                .store(loc, builder, sub, /*isArray*/ false);
            sub = ValueCategory(alloc, /*isRef*/ true);
          }
          assert(sub.isReference);
          v = sub.val;
        } else {
          v = sub.getValue(loc, builder);
        }
        if (unsigned(i) < FI->arg_size()) {
          // TODO expand full calling conv
          /*
          auto inf = FI->arguments()[i].info;
          if (inf.isIgnore() || inf.isInAlloca()) {
            i++;
            continue;
          }
          if (inf.isExpand()) {
            i++;
            continue;
          }
          */
        }
        i++;
        if (auto mt = dyn_cast<MemRefType>(v.getType())) {
          v = builder.create<polygeist::Memref2PointerOp>(
              loc, LLVM::LLVMPointerType::get(mt.getElementType(), 0), v);
        }
        args.push_back(v);
      }
      if (RTs[0].isa<mlir::NoneType>() || RTs[0].isa<LLVM::LLVMVoidType>())
        RTs.clear();
      else
        assert(RTs[0] == ft.getReturnType());

      mlir::Block::iterator oldpoint;
      mlir::Block *oldblock = nullptr;

      if (auto *CU = dyn_cast<CUDAKernelCallExpr>(expr)) {
        auto l0 = Visit(CU->getConfig()->getArg(0));
        assert(l0.isReference);
        mlir::Value val = l0.val;
        mlir::Value blocks[3];
        if (auto MT = dyn_cast<MemRefType>(val.getType())) {
          if (MT.getElementType().isa<LLVM::LLVMStructType>() &&
              MT.getShape().size() == 1) {
            val = builder.create<polygeist::Memref2PointerOp>(
                loc,
                LLVM::LLVMPointerType::get(MT.getElementType(),
                                           MT.getMemorySpaceAsInt()),
                val);
          }
        }
        for (int i = 0; i < 3; i++) {
          if (auto MT = dyn_cast<MemRefType>(val.getType())) {
            mlir::Value idx[] = {getConstantIndex(0), getConstantIndex(i)};
            assert(MT.getShape().size() == 2);
            blocks[i] = builder.create<IndexCastOp>(
                loc, mlir::IndexType::get(builder.getContext()),
                builder.create<mlir::memref::LoadOp>(loc, val, idx));
          } else {
            mlir::Value idx[] = {
                builder.create<arith::ConstantIntOp>(loc, 0, 32),
                builder.create<arith::ConstantIntOp>(loc, i, 32)};
            auto PT = val.getType().cast<LLVM::LLVMPointerType>();
            auto ET =
                PT.getElementType().cast<LLVM::LLVMStructType>().getBody()[i];
            blocks[i] = builder.create<IndexCastOp>(
                loc, mlir::IndexType::get(builder.getContext()),
                builder.create<LLVM::LoadOp>(
                    loc,
                    builder.create<LLVM::GEPOp>(
                        loc,
                        LLVM::LLVMPointerType::get(ET, PT.getAddressSpace()),
                        val, idx)));
          }
        }

        auto t0 = Visit(CU->getConfig()->getArg(1));
        assert(t0.isReference);
        mlir::Value threads[3];
        val = t0.val;
        if (auto MT = dyn_cast<MemRefType>(val.getType())) {
          if (MT.getElementType().isa<LLVM::LLVMStructType>() &&
              MT.getShape().size() == 1) {
            val = builder.create<polygeist::Memref2PointerOp>(
                loc,
                LLVM::LLVMPointerType::get(MT.getElementType(),
                                           MT.getMemorySpaceAsInt()),
                val);
          }
        }
        for (int i = 0; i < 3; i++) {
          if (auto MT = dyn_cast<MemRefType>(val.getType())) {
            mlir::Value idx[] = {getConstantIndex(0), getConstantIndex(i)};
            assert(MT.getShape().size() == 2);
            threads[i] = builder.create<IndexCastOp>(
                loc, mlir::IndexType::get(builder.getContext()),
                builder.create<mlir::memref::LoadOp>(loc, val, idx));
          } else {
            mlir::Value idx[] = {
                builder.create<arith::ConstantIntOp>(loc, 0, 32),
                builder.create<arith::ConstantIntOp>(loc, i, 32)};
            auto PT = val.getType().cast<LLVM::LLVMPointerType>();
            auto ET =
                PT.getElementType().cast<LLVM::LLVMStructType>().getBody()[i];
            threads[i] = builder.create<IndexCastOp>(
                loc, mlir::IndexType::get(builder.getContext()),
                builder.create<LLVM::LoadOp>(
                    loc,
                    builder.create<LLVM::GEPOp>(
                        loc,
                        LLVM::LLVMPointerType::get(ET, PT.getAddressSpace()),
                        val, idx)));
          }
        }
        mlir::Value stream = nullptr;
        SmallVector<mlir::Value, 1> asyncDependencies;
        if (3 < CU->getConfig()->getNumArgs() &&
            !isa<CXXDefaultArgExpr>(CU->getConfig()->getArg(3))) {
          stream = Visit(CU->getConfig()->getArg(3)).getValue(loc, builder);
          stream = builder.create<polygeist::StreamToTokenOp>(
              loc, builder.getType<gpu::AsyncTokenType>(), stream);
          assert(stream);
          asyncDependencies.push_back(stream);
        }
        auto op = builder.create<mlir::gpu::LaunchOp>(
            loc, blocks[0], blocks[1], blocks[2], threads[0], threads[1],
            threads[2],
            /*dynamic shmem size*/ nullptr,
            /*token type*/ stream ? stream.getType() : nullptr,
            /*dependencies*/ asyncDependencies);
        oldpoint = builder.getInsertionPoint();
        oldblock = builder.getInsertionBlock();
        builder.setInsertionPointToStart(&op.getRegion().front());
      }

      called = builder.create<mlir::LLVM::CallOp>(loc, RTs, args).getResult();
      if (PTF.getReturnType() != ft.getReturnType()) {
        called = builder.create<polygeist::Pointer2MemrefOp>(
            loc, PTF.getReturnType(), called);
      }

      if (oldblock) {
        builder.create<gpu::TerminatorOp>(loc);
        builder.setInsertionPoint(oldblock, oldpoint);
        return ValueCategory();
      }
    }

    if (isReference) {
      if (!(called.getType().isa<LLVM::LLVMPointerType>() ||
            called.getType().isa<MemRefType>())) {
        expr->dump();
        expr->getType()->dump();
        llvm::errs() << " call: " << called << "\n";
      }
    }
    if (called)
      return ValueCategory(called, isReference);
    else
      return ValueCategory();
  }

  auto tocall = EmitDirectCallee(callee);
  llvm::errs() << "tocall: " << tocall.getSymName() << "\n";

  SmallVector<std::pair<ValueCategory, clang::Expr *>> args;
  QualType objType;

  if (auto *CC = dyn_cast<CXXMemberCallExpr>(expr)) {
    ValueCategory obj = Visit(CC->getImplicitObjectArgument());
    objType = CC->getObjectType();
    if (!obj.val) {
      function.dump();
      llvm::errs() << " objval: " << obj.val << "\n";
      expr->dump();
      CC->getImplicitObjectArgument()->dump();
    }
    if (cast<MemberExpr>(CC->getCallee()->IgnoreParens())->isArrow()) {
      obj = obj.dereference(loc, builder);
    }
    assert(obj.val);
    assert(obj.isReference);
    args.emplace_back(make_pair(obj, (clang::Expr *)nullptr));
  }
  for (auto *a : expr->arguments())
    args.push_back(make_pair(Visit(a), a));
  return CallHelper(tocall, objType, args, expr->getType(),
                    expr->isLValue() || expr->isXValue(), expr);
}

void MLIRScanner::VisitKokkosParallel(clang::CallExpr *expr, bool isReduce) {
  Expr* policyOrUpperBound = nullptr;
  if(isStringLike(expr->getArg(0)->getType().getTypePtr())) {
    // Have a label
    policyOrUpperBound = expr->getArg(1);
  }
  else {
    policyOrUpperBound = expr->getArg(0);
  }
  if(isTeamPolicyType(&*(policyOrUpperBound->getType())))
    VisitKokkosTeamParallel(expr, isReduce);
  else
    VisitKokkosRangeParallel(expr, isReduce);
}

void MLIRScanner::VisitKokkosRangeParallel(clang::CallExpr *expr, bool isReduce) {
  auto loc = getMLIRLocation(expr->getExprLoc());
  // parallel_for possible arguments:
  // ([label,] policy, functor/lambda)
  // ([label,] upper bound, functor/lambda)
  // The label is ignored when generating the MLIR.
  //
  // parallel_reduce possible arguments:
  // ([label,] policy, functor/lambda, reducers...)
  // ([label,] upper bound, functor/lambda, reducers...)
  Expr* policyOrUpperBound = nullptr;
  Expr* functorOrLambda = nullptr;
  // TODO: Support multiple reducers.
  // TODO: Support reducer types other than implict Kokkos::Sum.
  // TODO: Current version works when reducer is a reference to scalar, but Kokkos also allows
  // a view for this argument.
  Expr* reducer = nullptr;
  ValueCategory reducerMLIR;
  // parallel_for can have hidden default parameters for SFINAE, which we want to ignore here.
  if(isStringLike(expr->getArg(0)->getType().getTypePtr())) {
    // Have a label
    policyOrUpperBound = expr->getArg(1);
    functorOrLambda = expr->getArg(2);
    if(isReduce)
      reducer = expr->getArg(3);
  }
  else {
    policyOrUpperBound = expr->getArg(0);
    functorOrLambda = expr->getArg(1);
    if(isReduce)
      reducer = expr->getArg(2);
  }
  // Get the scalar type used for the reduction, if any
  mlir::Type reductionValueType;
  if(isReduce) {
    reducerMLIR = Visit(reducer);  //.getValue(loc, builder);
    reductionValueType = Glob.getMLIRType(clang::QualType(removeReferenceAndQualifiers(reducer->getType().getTypePtr()), 0));
  }
  // Figure out what kind of policy we have
  bool iteratingToInteger = policyOrUpperBound->getType()->isIntegerType();
  int policyRank = 1;
  if(!iteratingToInteger) {
    policyRank = getPolicyRank(&*(policyOrUpperBound->getType()));
  }
  SmallVector<mlir::Value> lowerBounds;
  SmallVector<mlir::Value> upperBounds;
  if(iteratingToInteger) {
    // 1D iteration space
    lowerBounds.push_back(getConstantIndex(0));
    // policyOrUpperBound is some integer typed expression; evaluate and cast to index (if needed)
    mlir::Value upperBoundInteger = Visit(policyOrUpperBound).getValue(loc, builder);
    upperBounds.push_back(castToIndex(loc, upperBoundInteger));
  }
  else {
    // Have a RangePolicy or MDRangePolicy
    mlir::Value policy = Visit(policyOrUpperBound).getValue(loc, builder);
    // Extract bounds for a D-dimensional policy, which is represented as llvm.array<2DxI64>
    for(int i = 0; i < policyRank; i++) {
      lowerBounds.push_back(castToIndex(
            loc, builder.create<LLVM::ExtractValueOp>(loc, policy, i).getResult()));
    }
    for(int i = 0; i < policyRank; i++) {
      upperBounds.push_back(castToIndex(
            loc, builder.create<LLVM::ExtractValueOp>(loc, policy, policyRank + i).getResult()));
    }
  }
  SmallVector<mlir::Value> step(policyRank, getConstantIndex(1));
  // Evaluate the lambda/functor expression outside of the parallel
  auto functorOrLambdaMLIR = Visit(functorOrLambda);
  CXXRecordDecl* lambdaDecl = functorOrLambda->getType()->getAsCXXRecordDecl();
  assert(lambdaDecl && "Expect type of functor/lambda object to be a CXXRecordDecl!");
  CXXMethodDecl* lambdaOperator = lambdaDecl->getLambdaCallOperator();
  if(!lambdaOperator) {
    // Look up the operator() method of lambdaDecl.
    for(CXXMethodDecl* m : lambdaDecl->methods()) {
      if(m->getOverloadedOperator() == clang::OO_Call) {
        lambdaOperator = m;
        break;
      }
    }
  }
  mlir::func::FuncOp lambdaCallee = EmitDirectCallee(lambdaOperator);
  // Build an scf.parallel
  mlir::scf::ParallelOp parallel;
  mlir::Value reductionIdentity;
  if(isReduce) {
    // TODO: use correct identities for other kinds of reduction here (e.g. 1 for Prod)
    reductionIdentity = generateScalarConstant(builder, loc, reductionValueType, 0);
    parallel = builder.create<scf::ParallelOp>(loc, lowerBounds, upperBounds, step, reductionIdentity);
  }
  else {
    parallel = builder.create<scf::ParallelOp>(loc, lowerBounds, upperBounds, step);
  }
  ValueRange ivs = parallel.getInductionVars();
  builder.setInsertionPointToStart(parallel.getBody());
  // If performing a reduction, allocate a temporary value to store the update term from this iteration.
  // Initialize it to the reduction identity.
  mlir::Value reducerTerm;
  if(isReduce) {
    auto termType = MemRefType::get({1}, reductionValueType);
    reducerTerm = builder.create<memref::AllocaOp>(loc, termType).getResult();
    builder.create<memref::StoreOp>(loc, reductionIdentity, reducerTerm, getConstantIndex(0));
  }
  SmallVector<mlir::Value> args;
  args.push_back(functorOrLambdaMLIR.val);
  size_t numIVs = ivs.size();
  //assert(numIVs == lambdaCallee.getArgumentTypes().size() - 1);
  for(size_t i = 0; i < numIVs; i++) {
    Value iv = ivs[i];
    // Get the type expected by lambda body for this argument.
    // Have to cast if it's not index.
    mlir::Type paramType = lambdaCallee.getArgumentTypes()[1 + i];
    args.push_back(castFromIndex(loc, paramType, iv));
  }
  if(isReduce)
    args.push_back(reducerTerm);
  mlir::func::CallOp newCall = builder.create<CallOp>(loc, lambdaCallee, args);
  // For reductions: after calling the body, pass the value held in reducerTerm to scf.reduce
  if(isReduce) {
    mlir::Value reducerTermValue = builder.create<memref::LoadOp>(loc, reducerTerm, getConstantIndex(0)).getResult();
    auto redOp = builder.create<scf::ReduceOp>(loc, reducerTermValue);
    Block *redBlock = &redOp.getRegion().getBlocks().front();
    builder.setInsertionPointToEnd(redBlock);
    mlir::Value lhs = redBlock->getArgument(0);
    mlir::Value rhs = redBlock->getArgument(1);
    // TODO: compute the other types of reductions here
    mlir::Value updated;
    // TODO: do these two cases support all the possible scalar types for sum-reduce we care about in Kokkos?
    if (isa<mlir::IntegerType>(lhs.getType()))
      updated = builder.create<arith::AddIOp>(loc, lhs, rhs).getResult();
    else
      updated = builder.create<arith::AddFOp>(loc, lhs, rhs).getResult();
    builder.create<scf::ReduceReturnOp>(loc, updated);
  }
  builder.setInsertionPointAfter(parallel);
  if(isReduce) {
    // Now that the body is fully constructed, store the scf.parallel's result into the reducer value.
    mlir::Value reductionResult = parallel.getResult(0);
    //builder.create<memref::StoreOp>(loc, reductionResult, reducerMLIR, getConstantIndex(0));
    reducerMLIR.store(loc, builder, reductionResult);
  }
  // Remember to inline the body call later
  Glob.lambdaCallsToInline.push_back(newCall);
}

// Parallel for/reduce with TeamPolicy
void MLIRScanner::VisitKokkosTeamParallel(clang::CallExpr *expr, bool isReduce) {
  // Outermost loop is a simple 1D scf.parallel from 0 to league size.
  auto loc = getMLIRLocation(expr->getExprLoc());
  // parallel_for possible arguments:
  // ([label,] policy, functor/lambda)
  // The label is ignored when generating the MLIR.
  //
  // parallel_reduce possible arguments:
  // ([label,] policy, functor/lambda, reducers...)
  Expr* policy = nullptr;
  Expr* functorOrLambda = nullptr;
  // TODO: Support multiple reducers.
  // TODO: Support reducer types other than implict Kokkos::Sum.
  //       Current version works when reducer is a reference to scalar.
  Expr* reducer = nullptr;
  ValueCategory reducerMLIR;
  // parallel_for can have hidden default parameters for SFINAE, which we want to ignore here.
  if(isStringLike(expr->getArg(0)->getType().getTypePtr())) {
    // Have a label
    policy = expr->getArg(1);
    functorOrLambda = expr->getArg(2);
    if(isReduce)
      reducer = expr->getArg(3);
  }
  else {
    policy = expr->getArg(0);
    functorOrLambda = expr->getArg(1);
    if(isReduce)
      reducer = expr->getArg(2);
  }
  // Get the scalar type used for the reduction, if any
  mlir::Type reductionValueType;
  if(isReduce) {
    reducerMLIR = Visit(reducer);  //.getValue(loc, builder);
    reductionValueType = Glob.getMLIRType(clang::QualType(removeReferenceAndQualifiers(reducer->getType().getTypePtr()), 0));
  }
  mlir::Value policyMLIR = Visit(policy).getValue(loc, builder);
  mlir::Value leagueSize = castToIndex(loc, builder.create<LLVM::ExtractValueOp>(loc, policyMLIR, 0).getResult());
  mlir::Value teamSize = castToIndex(loc, builder.create<LLVM::ExtractValueOp>(loc, policyMLIR, 1).getResult());
  mlir::Value vectorLength = castToIndex(loc, builder.create<LLVM::ExtractValueOp>(loc, policyMLIR, 2).getResult());
  mlir::Value step = getConstantIndex(1);
  // Evaluate the lambda/functor expression outside of the parallel
  auto functorOrLambdaMLIR = Visit(functorOrLambda);
  CXXRecordDecl* lambdaDecl = functorOrLambda->getType()->getAsCXXRecordDecl();
  assert(lambdaDecl && "Expect type of functor/lambda object to be a CXXRecordDecl!");
  CXXMethodDecl* lambdaOperator = lambdaDecl->getLambdaCallOperator();
  if(!lambdaOperator) {
    // Look up the operator() method of lambdaDecl.
    for(CXXMethodDecl* m : lambdaDecl->methods()) {
      if(m->getOverloadedOperator() == clang::OO_Call) {
        lambdaOperator = m;
        break;
      }
    }
  }
  llvm::errs() << "<><><> Hello from visit team parallel. De-sugared lambda arg types (clang):\n";
  for(auto param : lambdaOperator->parameters()) {
    removeReferenceAndQualifiers(&*(param->getType()))->dump();
    llvm::errs() << '\n';
  }
  mlir::func::FuncOp lambdaCallee = EmitDirectCallee(lambdaOperator);
  // Build the outermost scf.parallel
  mlir::scf::ParallelOp parallel;
  mlir::Value reductionIdentity;
  if(isReduce) {
    // TODO: use correct identities for other kinds of reduction here (e.g. 1 for Prod)
    reductionIdentity = generateScalarConstant(builder, loc, reductionValueType, 0);
    parallel = builder.create<scf::ParallelOp>(loc, getConstantIndex(0), leagueSize, getConstantIndex(1), reductionIdentity);
  }
  else {
    parallel = builder.create<scf::ParallelOp>(loc, getConstantIndex(0), leagueSize, getConstantIndex(1));
  }
  ValueRange ivs = parallel.getInductionVars();
  builder.setInsertionPointToStart(parallel.getBody());
  // If performing a reduction, allocate a temporary value to store the update term from this iteration.
  // Initialize it to the reduction identity.
  mlir::Value reducerTerm;
  if(isReduce) {
    auto termType = MemRefType::get({1}, reductionValueType);
    reducerTerm = builder.create<memref::AllocaOp>(loc, termType).getResult();
    builder.create<memref::StoreOp>(loc, reductionIdentity, reducerTerm, getConstantIndex(0));
  }
  SmallVector<mlir::Value> args;
  args.push_back(functorOrLambdaMLIR.val);
  llvm::errs() << "<><><> Hello from visit team parallel. Lambda arg types (MLIR):\n";
  for(auto& t : lambdaCallee.getArgumentTypes()) {
    t.dump();
    llvm::errs() << '\n';
  }
  mlir::Type teamMemType = lambdaCallee.getArgumentTypes()[1];
  size_t numIVs = ivs.size();
  assert(numIVs == size_t(1) && "Outermost scf.parallel for a TeamPolicy loop should have exactly one IV");
  // Recall that team member is represented as array<4 x i64>: league size, league rank, team size, team rank
  // The one induction variable in the outer scf.parallel is simply the league rank.
  // Build the team member from these 4 values.
  mlir::Value teamMem = builder.create<mlir::LLVM::UndefOp>(loc, teamMemType).getResult();
  teamMem = builder.create<mlir::LLVM::InsertValueOp>(loc, teamMem, castToI64(loc, builder, leagueSize), 0).getResult();
  teamMem = builder.create<mlir::LLVM::InsertValueOp>(loc, teamMem, castToI64(loc, builder, ivs[0]), 1).getResult();
  teamMem = builder.create<mlir::LLVM::InsertValueOp>(loc, teamMem, castToI64(loc, builder, teamSize), 2).getResult();
  // TODO: handle team rank properly in kernels where it is used.
  // This will require simulating a 3D parallel loop (leagueSize x teamSize x vectorLength)
  teamMem = builder.create<mlir::LLVM::InsertValueOp>(loc, teamMem, castToI64(loc, builder, getConstantIndex(0)), 3).getResult();
  args.push_back(teamMem);
  if(isReduce)
    args.push_back(reducerTerm);
  mlir::func::CallOp newCall = builder.create<CallOp>(loc, lambdaCallee, args);
  // For reductions: after calling the body, pass the value held in reducerTerm to scf.reduce
  if(isReduce) {
    mlir::Value reducerTermValue = builder.create<memref::LoadOp>(loc, reducerTerm, getConstantIndex(0)).getResult();
    auto redOp = builder.create<scf::ReduceOp>(loc, reducerTermValue);
    Block *redBlock = &redOp.getRegion().getBlocks().front();
    builder.setInsertionPointToEnd(redBlock);
    mlir::Value lhs = redBlock->getArgument(0);
    mlir::Value rhs = redBlock->getArgument(1);
    // TODO: compute the other types of reductions here
    mlir::Value updated;
    // TODO: do these two cases support all the possible scalar types for sum-reduce we care about in Kokkos?
    if (isa<mlir::IntegerType>(lhs.getType()))
      updated = builder.create<arith::AddIOp>(loc, lhs, rhs).getResult();
    else
      updated = builder.create<arith::AddFOp>(loc, lhs, rhs).getResult();
    builder.create<scf::ReduceReturnOp>(loc, updated);
  }
  builder.setInsertionPointAfter(parallel);
  if(isReduce) {
    // Now that the body is fully constructed, store the scf.parallel's result into the reducer value.
    mlir::Value reductionResult = parallel.getResult(0);
    //builder.create<memref::StoreOp>(loc, reductionResult, reducerMLIR, getConstantIndex(0));
    reducerMLIR.store(loc, builder, reductionResult);
  }
  // Remember to inline the body call later
  Glob.lambdaCallsToInline.push_back(newCall);
}

ValueCategory MLIRScanner::VisitKokkosMathFunction(const std::string& name, clang::CallExpr* expr) {
  mlir::Location loc = getMLIRLocation(expr->getExprLoc());
  // The Kokkos functions are generic, but usually all arg and return type match
  // (unless the function returns bool)
  auto args = expr->arguments();
  mlir::Type type;
  if(name != "nan" && expr->getNumArgs())
    type = Glob.getMLIRType(expr->getArg(0)->getType());
  else
    type = Glob.getMLIRType(expr->getType());
  // Evaluate the arguments, unless the function is nan (then we ignore the string argument).
  SmallVector<mlir::Value> argVals;
  if(name != "nan") {
    for(Expr* a : args) {
      argVals.push_back(Visit(a).getValue(loc, builder));
    }
  }
  // Handle special cases now
  if(name == "nan") {
    return ValueCategory(builder.create<arith::ConstantOp>(loc, type, mlir::FloatAttr::get(type, std::nan(""))).getResult(), false);
  }
  if(name == "abs" && type.isIntOrIndex()) {
    // abs in math dialect has separate ops for integers and floats
    return ValueCategory(builder.create<math::AbsIOp>(loc, argVals[0]).getResult(), false);
  }
  // fmod, fmin, fmax all live in arith dialect.
  if(name == "fmod") {
    return ValueCategory(builder.create<arith::RemFOp>(loc, argVals[0], argVals[1]).getResult(), false);
  }
  if(name == "fmin") {
    return ValueCategory(builder.create<arith::MinNumFOp>(loc, argVals[0], argVals[1]).getResult(), false);
  }
  if(name == "fmax") {
    return ValueCategory(builder.create<arith::MaxNumFOp>(loc, argVals[0], argVals[1]).getResult(), false);
  }
  // Implement fdim(x,y) as max(0, x-y)
  if(name == "fdim") {
    mlir::Value zero = builder.create<arith::ConstantOp>(loc, type, mlir::FloatAttr::get(type, 0.0)).getResult();
    mlir::Value diff = builder.create<arith::SubFOp>(loc, argVals[0], argVals[1]);
    return ValueCategory(builder.create<arith::MaximumFOp>(loc, diff, zero).getResult(), false);
  }
  if(name == "hypot") {
    mlir::Value term1 = builder.create<arith::MulFOp>(loc, argVals[0], argVals[0]).getResult();
    mlir::Value term2 = builder.create<arith::MulFOp>(loc, argVals[1], argVals[1]).getResult();
    mlir::Value sum = builder.create<arith::AddFOp>(loc, term1, term2).getResult();
    if(expr->getNumArgs() == 3u) {
      mlir::Value term3 = builder.create<arith::MulFOp>(loc, argVals[2], argVals[2]).getResult();
      sum = builder.create<arith::AddFOp>(loc, sum, term3).getResult();
    }
    return ValueCategory(builder.create<math::SqrtOp>(loc, sum).getResult(), false);
  }
  if(name == "fma") {
    return ValueCategory(builder.create<math::FmaOp>(loc, argVals[0], argVals[1], argVals[2]).getResult(), false);
  }
  if(name == "pow") {
    return ValueCategory(builder.create<math::PowFOp>(loc, argVals[0], argVals[1]).getResult(), false);
  }
  if(name == "atan2") {
    return ValueCategory(builder.create<math::Atan2Op>(loc, argVals[0], argVals[1]).getResult(), false);
  }
  if(name == "copysign") {
    return ValueCategory(builder.create<math::CopySignOp>(loc, argVals[0], argVals[1]).getResult(), false);
  }

#define HANDLE_UNARY(fnName, opName) \
  if(name == fnName) \
    return ValueCategory(builder.create<mlir::math::opName>(loc, argVals[0]).getResult(), false);

  HANDLE_UNARY("abs", AbsFOp);
  HANDLE_UNARY("fabs", AbsFOp);
  HANDLE_UNARY("exp", ExpOp);
  HANDLE_UNARY("exp2", Exp2Op);
  HANDLE_UNARY("expm1", ExpM1Op);
  HANDLE_UNARY("log", LogOp);
  HANDLE_UNARY("log10", Log10Op);
  HANDLE_UNARY("log2", Log2Op);
  HANDLE_UNARY("log1p", Log1pOp);
  HANDLE_UNARY("sqrt", SqrtOp);
  HANDLE_UNARY("cbrt", CbrtOp);
  HANDLE_UNARY("sin", SinOp);
  HANDLE_UNARY("cos", CosOp);
  HANDLE_UNARY("tan", TanOp);
  // For commented out ops, polygeist's MLIR version doesn't have them in the math dialect yet
  // HANDLE_UNARY("asin", AsinOp);
  // HANDLE_UNARY("acos", AcosOp);
  HANDLE_UNARY("atan", AtanOp);
  HANDLE_UNARY("erf", ErfOp);
  //HANDLE_UNARY("erfc", ErfcOp);
  HANDLE_UNARY("ceil", CeilOp);
  HANDLE_UNARY("floor", FloorOp);
  HANDLE_UNARY("trunc", TruncOp);
  //HANDLE_UNARY("isfinite", IsFiniteOp);
  //HANDLE_UNARY("isinf", IsInfOp);
  //HANDLE_UNARY("isnan", IsNaNOp);
  //HANDLE_UNARY("isnormal", IsNormalOp);
  HANDLE_UNARY("rsqrt", RsqrtOp);
  HANDLE_UNARY("round", RoundOp);

#undef HANDLE_UNARY

  llvm::errs() << "ERROR: unrecognized Kokkos math function: " << name << '\n';
  llvm::errs() << "from call:\n";
  expr->dump();
  return ValueCategory();
}
