#include <cstdio>
#include "Kokkos_Core.hpp"

using vector = Kokkos::View<float*>;

extern "C" void pfor(const vector v, const vector scaling, float shift)
{
  int m = v.extent(0);
  Kokkos::parallel_for(m,
    KOKKOS_LAMBDA(int i)
    {
      v(i) = float(i) * scaling(i) + shift;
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
    vector v("v", m);
    vector v2("v2", m);
    pfor(v, v2, -1.0f);
  }
  Kokkos::finalize();
  return 0;
}

