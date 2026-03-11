#include <cstdio>
#include "Kokkos_Core.hpp"

using vector = Kokkos::View<float*>;

extern "C" float preduce(const vector v)
{
  int m = v.extent(0);
  float sum;
  Kokkos::parallel_reduce(m,
    KOKKOS_LAMBDA(int i, float& lsum)
    {
      lsum += v(i);
    }, sum);
  return sum;
}

int main(int argc, char* argv[])
{
  // Initialize/finalize only needed for direct Enzyme differentation+compilation
  // There are LLVM MLIR/IR version mismatch issues when trying to include them in
  // the Polygeist+Enzyme workflow
  Kokkos::initialize(argc, argv);
  {
    int m = 10;
    vector v("v", m);
    float sum = preduce(v);
    printf("Sum: %f\n", sum);
  }
  Kokkos::finalize();
  return 0;
}

