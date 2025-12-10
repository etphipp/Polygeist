module {
  func.func @lambda_thing(%arg0: f32, %arg1: f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.mulf %arg1, %arg0 : f32
    %1 = arith.addf %arg0, %0 : f32
    return %1 : f32
  }
}
