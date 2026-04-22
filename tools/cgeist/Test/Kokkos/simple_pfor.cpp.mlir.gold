module {
  func.func @pfor(%arg0: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %dim = memref.dim %arg0, %c0 : memref<?xf32>
    %0 = arith.cmpi sgt, %dim, %c0 : index
    scf.if %0 {
      scf.parallel (%arg1) = (%c0) to (%dim) step (%c1) {
        %1 = arith.index_cast %arg1 : index to i32
        %2 = arith.sitofp %1 : i32 to f32
        memref.store %2, %arg0[%arg1] : memref<?xf32>
        scf.yield
      }
    }
    return
  }
}
