module {
  func.func @lambda_thing(%arg0: f32, %arg1: f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>} {
    %c10 = arith.constant 10 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f32
    %alloca = memref.alloca() : memref<1x2xf32>
    %cast = memref.cast %alloca : memref<1x2xf32> to memref<?x2xf32>
    affine.store %arg0, %alloca[0, 0] : memref<1x2xf32>
    affine.store %arg1, %alloca[0, 1] : memref<1x2xf32>
    %0 = scf.for %arg2 = %c0 to %c10 step %c1 iter_args(%arg3 = %cst) -> (f32) {
      %1 = arith.index_cast %arg2 : index to i32
      %2 = arith.sitofp %1 : i32 to f32
      %3 = func.call @_ZZ12lambda_thingENK3$_0clEf(%cast, %2) : (memref<?x2xf32>, f32) -> f32
      %4 = arith.addf %arg3, %3 : f32
      scf.yield %4 : f32
    }
    return %0 : f32
  }
  func.func private @_ZZ12lambda_thingENK3$_0clEf(%arg0: memref<?x2xf32>, %arg1: f32) -> f32 attributes {llvm.linkage = #llvm.linkage<internal>} {
    %0 = affine.load %arg0[0, 0] : memref<?x2xf32>
    %1 = affine.load %arg0[0, 1] : memref<?x2xf32>
    %2 = arith.mulf %1, %arg1 : f32
    %3 = arith.addf %0, %2 : f32
    return %3 : f32
  }
}
