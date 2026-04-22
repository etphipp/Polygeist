#include <cstdio>
#include "Kokkos_Core.hpp"

using vector = Kokkos::View<float*>;

extern "C" int preduce(int n)
{
  int sum;
  Kokkos::parallel_reduce(n,
    KOKKOS_LAMBDA(int i, int& lsum)
    {
      lsum += i;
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
    int sum = preduce(m);
    printf("Sum: %d\n", sum);
  }
  Kokkos::finalize();
  return 0;
}

