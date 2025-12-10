#include <cstdio>
#include "Kokkos_Core.hpp"

using vector = Kokkos::View<double**>;

// nrm2 (function to differentiate)
extern "C" double nrm2(const vector v)
{
  double sum = 0.0;
  int m = v.extent(0);
  int n = v.extent(1);
  for(int i=0; i<m; ++i)
    for(int j=0; j<n; ++j)
      sum += v(i,j) * v(i,j);
  return sum;
}

void printVector(const vector& v)
{
  int m = v.extent(0);
  int n = v.extent(1);
  for(int i = 0; i<m; ++i)
    for (int j=0; j<n; ++j)
      std::printf("%f ", v(i,j));
  std::printf("\n");
}

int main(int argc, char* argv[])
{
  // Initialize/finalize only needed for direct Enzyme differentation+compilation
  // There are LLVM MLIR/IR version mismatch issues when trying to include them in
  // the Polygeist+Enzyme workflow
  Kokkos::initialize(argc, argv);
  {
    int m = 2;
    int n = 3;
    vector v("v",m,n);
    v(0,0) = 2;
    v(0,1) = 3;
    v(0,2) = 4;
    v(1,0) = 5;
    v(1,1) = 6;
    v(1,2) = 7;
    std::printf("Vector v: ");
    printVector(v);
    double r = nrm2(v);
    std::printf("nrm2(v) = %f\n", r);
  }
  Kokkos::finalize();
  return 0;
}

