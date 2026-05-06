#include <cstdio>
#include "Kokkos_Core.hpp"

using matrix = Kokkos::View<double**>;
using vector = Kokkos::View<double*>;

// y := Ax
extern "C" void gemv(const matrix A, const vector x, const vector y)
{
  int m = A.extent(0);
  int n = A.extent(1);
  using Pol = Kokkos::TeamPolicy<>;
  using Mem = typename Pol::member_type;
  Kokkos::parallel_for(Pol(m, Kokkos::AUTO()),
    KOKKOS_LAMBDA(Mem t)
    {
      int64_t i = t.league_rank();
      double sum;
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, n),
        [=](int64_t j, double& lsum) {
          lsum += A(i, j) * x(j);
        }, sum);
      y(i) = sum;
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
    int n = 20;
    matrix A("A", m, n);
    vector x("x", n);
    vector y("y", m);
    gemv(A, x, y);
  }
  Kokkos::finalize();
  return 0;
}

