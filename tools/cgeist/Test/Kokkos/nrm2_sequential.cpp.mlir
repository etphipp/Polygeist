module {
  func.func @nrm2(%arg0: memref<?x?xf64>) -> f64 attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %dim = memref.dim %arg0, %c0 : memref<?x?xf64>
    %dim_0 = memref.dim %arg0, %c1 : memref<?x?xf64>
    %0 = scf.for %arg1 = %c0 to %dim step %c1 iter_args(%arg2 = %cst) -> (f64) {
      %1 = scf.for %arg3 = %c0 to %dim_0 step %c1 iter_args(%arg4 = %arg2) -> (f64) {
        %2 = memref.load %arg0[%arg1, %arg3] : memref<?x?xf64>
        %3 = arith.mulf %2, %2 : f64
        %4 = arith.addf %arg4, %3 : f64
        scf.yield %4 : f64
      }
      scf.yield %1 : f64
    }
    return %0 : f64
  }
}
