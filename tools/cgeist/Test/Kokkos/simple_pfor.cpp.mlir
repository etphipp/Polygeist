module {
  func.func @pfor(%arg0: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %alloca = memref.alloca() : memref<1x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>
    %cast = memref.cast %alloca : memref<1x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>> to memref<?x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>
    %alloca_0 = memref.alloca() : memref<1x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>
    %dim = memref.dim %arg0, %c0 : memref<?xf64>
    %0 = "polygeist.memref2pointer"(%alloca_0) : (memref<1x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>) -> !llvm.ptr
    llvm.store %arg0, %0 : memref<?xf64>, !llvm.ptr
    %1 = affine.load %alloca_0[0] : memref<1x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>
    affine.store %1, %alloca[0] : memref<1x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>
    scf.parallel (%arg1) = (%c0) to (%dim) step (%c1) {
      %2 = arith.index_cast %arg1 : index to i32
      func.call @_ZZ4pforENK3$_0clEi(%cast, %2) : (memref<?x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>, i32) -> ()
      scf.yield
    }
    return
  }
  func.func private @_ZZ4pforENK3$_0clEi(%arg0: memref<?x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>, %arg1: i32) attributes {llvm.linkage = #llvm.linkage<internal>} {
    %0 = "polygeist.memref2pointer"(%arg0) : (memref<?x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>) -> !llvm.ptr
    %1 = llvm.load %0 : !llvm.ptr -> memref<?xf64>
    %2 = arith.index_cast %arg1 : i32 to index
    %3 = arith.sitofp %arg1 : i32 to f64
    affine.store %3, %1[symbol(%2)] : memref<?xf64>
    return
  }
}
