#include <cstdio>
#include "Kokkos_Core.hpp"

using vector = Kokkos::View<double*>;

struct Functor
{
  Functor(vector v_) : v(v_) {}

  KOKKOS_INLINE_FUNCTION void operator()(int i) const {
    v(i) = i;
  }

  vector v;
};

extern "C" void pfor(const vector v)
{
  int m = v.extent(0);
  Functor f(v);
  Kokkos::parallel_for(m, f);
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
    pfor(v);
  }
  Kokkos::finalize();
  return 0;
}

