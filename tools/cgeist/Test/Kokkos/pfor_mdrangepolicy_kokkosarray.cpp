#include <cstdio>
#include "Kokkos_Core.hpp"

using matrix = Kokkos::View<double**>;

extern "C" void pfor(const matrix A)
{
  int m = A.extent(0);
  int n = A.extent(1);
  Kokkos::Array<int, 2> begin{0, 0};
  Kokkos::Array<int, 2> end  {m, n};
  Kokkos::MDRangePolicy<Kokkos::Rank<2>> policy(begin, end);
  Kokkos::parallel_for(policy,
    KOKKOS_LAMBDA(int i, int j)
    {
      if((i + j) % 2)
        A(i, j) = -A(i, j);
    });
}

int main(int argc, char* argv[])
{
  // Initialize/finalize only needed for direct Enzyme differentation+compilation
  // There are LLVM MLIR/IR version mismatch issues when trying to include them in
  // the Polygeist+Enzyme workflow
  Kokkos::initialize(argc, argv);
  {
    int m = 10;
    int n = 17;
    matrix A("A", m, n);
    pfor(A);
  }
  Kokkos::finalize();
  return 0;
}

