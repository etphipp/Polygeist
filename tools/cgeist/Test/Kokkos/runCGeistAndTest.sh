./runCGeist.sh $1 $2 &> /dev/null
diff $1.mlir $1.mlir.gold &> /dev/null
if [ $? -eq 0 ]; then
  echo "  PASSED: $1"
else
  echo "* FAILED: $1, re-run and check diff"
fi
