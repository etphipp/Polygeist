./runCGeist.sh $1 $2 &> /dev/null
diff $1.mlir $1.mlir.gold &> /dev/null
if [ $? -eq 0 ]; then
  echo "  PASSED: test $1 passed."
else
  echo "* FAILED: test $1, check diff."
fi
