module {
  func.func @pfor(%arg0: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %alloca = memref.alloca() : memref<1x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>
    %0 = "polygeist.memref2pointer"(%alloca) : (memref<1x!llvm.struct<"opaque@polygeist@mlir@class.anon", (memref<?xf64>)>>) -> !llvm.ptr
    llvm.store %arg0, %0 : memref<?xf64>, !llvm.ptr
    return
  }
}
