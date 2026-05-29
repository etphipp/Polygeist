./runCGeistAndTest.sh nrm2_sequential.cpp nrm2 &
./runCGeistAndTest.sh simple_lambda.cpp lambda_thing &
./runCGeistAndTest.sh simple_pfor.cpp pfor &
./runCGeistAndTest.sh simple_pfor_functor.cpp pfor &
./runCGeistAndTest.sh simple_pfor_multiple_captures.cpp pfor &
./runCGeistAndTest.sh pfor_mdrangepolicy_initlist.cpp pfor &
./runCGeistAndTest.sh pfor_mdrangepolicy_carray.cpp pfor &
#./runCGeistAndTest.sh pfor_mdrangepolicy_kokkosarray.cpp pfor &
./runCGeistAndTest.sh simple_preduce.cpp preduce &
./runCGeistAndTest.sh simple_preduce2.cpp preduce &

./runCGeistAndTest.sh gemv.cpp gemv &
./runCGeistAndTest.sh gemm.cpp gemm &

./runCGeistAndTest.sh kokkos_math.cpp testMathFunctions &

wait
