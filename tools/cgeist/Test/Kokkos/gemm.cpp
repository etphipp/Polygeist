#include <cstdio>
#include "Kokkos_Core.hpp"

using matrix = Kokkos::View<double**>;

// C := AB
extern "C" void gemm(const matrix A, const matrix B, const matrix C)
{
  int m = A.extent(0);
  int n = A.extent(1);
  int k = C.extent(1);
  using Pol = Kokkos::TeamPolicy<>;
  using Mem = typename Pol::member_type;
  Kokkos::parallel_for(Pol(m, Kokkos::AUTO()),
    KOKKOS_LAMBDA(Mem t)
    {
      int64_t i = t.league_rank();
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, k),
      [=](int64_t j)
      {
        double sum;
        Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(t, n),
        [=](int64_t k, double& lsum)
        {
          lsum += A(i, k) * B(k, j);
        }, sum);
        C(i, j) = sum;
      });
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
    int k = 30;
    matrix A("A", m, n);
    matrix B("B", n, k);
    matrix C("C", m, k);
    gemm(A, B, C);
  }
  Kokkos::finalize();
  return 0;
}

