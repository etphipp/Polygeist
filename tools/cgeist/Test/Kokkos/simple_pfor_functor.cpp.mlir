module {
  func.func @pfor(%arg0: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %alloca = memref.alloca() : memref<1x!llvm.struct<"opaque@polygeist@mlir@struct.Functor", (memref<?xf64>)>>
    %alloca_0 = memref.alloca() : memref<!llvm.struct<"opaque@polygeist@mlir@struct.Functor", (memref<?xf64>)>>
    %dim = memref.dim %arg0, %c0 : memref<?xf64>
    %0 = affine.load %alloca_0[] : memref<!llvm.struct<"opaque@polygeist@mlir@struct.Functor", (memref<?xf64>)>>
    affine.store %0, %alloca[0] : memref<1x!llvm.struct<"opaque@polygeist@mlir@struct.Functor", (memref<?xf64>)>>
    %1 = "polygeist.memref2pointer"(%alloca) : (memref<1x!llvm.struct<"opaque@polygeist@mlir@struct.Functor", (memref<?xf64>)>>) -> !llvm.ptr
    %2 = arith.cmpi sgt, %dim, %c0 : index
    scf.if %2 {
      %3 = llvm.load %1 : !llvm.ptr -> memref<?xf64>
      scf.parallel (%arg1) = (%c0) to (%dim) step (%c1) {
        %4 = arith.index_cast %arg1 : index to i32
        %5 = arith.sitofp %4 : i32 to f64
        memref.store %5, %3[%arg1] : memref<?xf64>
        scf.yield
      }
    }
    return
  }
  func.func @_ZN7FunctorC1EN6Kokkos4ViewIPdJEEE(%arg0: memref<?x!llvm.struct<"opaque@polygeist@mlir@struct.Functor", (memref<?xf64>)>>, %arg1: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<linkonce_odr>} {
    return
  }
  func.func @_ZNK7FunctorclEi(%arg0: memref<?x!llvm.struct<"opaque@polygeist@mlir@struct.Functor", (memref<?xf64>)>>, %arg1: i32) attributes {llvm.linkage = #llvm.linkage<linkonce_odr>} {
    %0 = "polygeist.memref2pointer"(%arg0) : (memref<?x!llvm.struct<"opaque@polygeist@mlir@struct.Functor", (memref<?xf64>)>>) -> !llvm.ptr
    %1 = llvm.load %0 : !llvm.ptr -> memref<?xf64>
    %2 = arith.index_cast %arg1 : i32 to index
    %3 = arith.sitofp %arg1 : i32 to f64
    affine.store %3, %1[symbol(%2)] : memref<?xf64>
    return
  }
}
