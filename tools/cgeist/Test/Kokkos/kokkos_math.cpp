#include <cstdio>
#include "Kokkos_Core.hpp"

using vector = Kokkos::View<double*, Kokkos::HostSpace>;

extern "C" void testMathFunctions(vector v, double x, double y, double z)
{
  v(0) = Kokkos::abs(x);
  v(1) = Kokkos::fabs(x);
  v(2) = Kokkos::fmod(x, y);
  // TODO: no single op exists for remainder
  // v(3) = Kokkos::remainder(x, y);
  v(4) = Kokkos::fma(x, y, z);
  v(5) = Kokkos::fmax(x, y);
  v(6) = Kokkos::fmin(x, y);
  v(7) = Kokkos::fdim(x, y);
  v(8) = Kokkos::nan("");
  v(9) = Kokkos::exp(x);
  v(10) = Kokkos::exp2(x);
  v(11) = Kokkos::expm1(x);
  v(12) = Kokkos::log(x);
  v(13) = Kokkos::log10(x);
  v(14) = Kokkos::log2(x);
  v(15) = Kokkos::log1p(x);
  v(16) = Kokkos::pow(x, y);
  v(17) = Kokkos::sqrt(x);
  v(18) = Kokkos::cbrt(x);
  v(19) = Kokkos::hypot(x, y);
  v(20) = Kokkos::hypot(x, y, z);
  v(21) = Kokkos::sin(x);
  v(22) = Kokkos::cos(x);
  v(23) = Kokkos::tan(x);
  // Note: polygeist's MLIR version doesn't have these functions yet, but newer MLIR does.
  //v(24) = Kokkos::asin(x);
  //v(25) = Kokkos::acos(x);
  //v(29) = Kokkos::erfc(x);
  //v(35) = Kokkos::isfinite(x);
  v(26) = Kokkos::atan(x);
  v(27) = Kokkos::atan2(x, y);
  v(28) = Kokkos::erf(x);
  // note: mlir math dialect doesn't have gamma or log(gamma) (aka lgamma),
  // so we don't support those yet
  v(30) = Kokkos::ceil(x);
  v(31) = Kokkos::floor(x);
  v(32) = Kokkos::trunc(x);
  // not supporting lround, llround yet since it's not clear how we know what 
  v(33) = Kokkos::round(x);
  // math dialect also lacks FP manipulations like frexp, ldexp, modf, and nextafter
  v(34) = Kokkos::copysign(x, y);
  //v(36) = Kokkos::isinf(x);
  //v(37) = Kokkos::isnan(x);
  // TODO: can MLIR support Kokkos::signbit (needs to handle signed inf, nan, zero)
  v(38) = Kokkos::rsqrt(x);
#if KOKKOS_VERSION >= 50000
  //v(39) = Kokkos::isnormal(x);
#endif
}

int main(int argc, char* argv[])
{
  // Initialize/finalize only needed for direct Enzyme differentation+compilation
  // There are LLVM MLIR/IR version mismatch issues when trying to include them in
  // the Polygeist+Enzyme workflow
  Kokkos::initialize(argc, argv);
  {
    vector v("v", 40);
    testMathFunctions(v, 0.495, 0.87, 0.231);
  }
  Kokkos::finalize();
  return 0;
}

