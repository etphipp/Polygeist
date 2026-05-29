if [ "$#" -ne 2 ]; then
  echo "Usage: ./runCGeist.sh <cpp input> <function name>"
  exit 1
fi

if [ -z "$KOKKOS_ROOT" ]; then
  echo "\$KOKKOS_ROOT should be set and point to a valid Kokkos installation."
  exit 1
fi
# Piping stderr to null so that we don't see a message that cgeist wasn't found in PATH.
cgeist_bin=`which cgeist 2>/dev/null`
if [ -z "$cgeist_bin" ]; then
  cgeist_bin="$CGEIST"
fi
if [ -z "$cgeist_bin" ]; then
  echo "cgeist was not in PATH and \$CGEIST was not set."
  echo "One of these must be provided (if both are, cgeist from PATH is used)."
  exit 1
fi

DEBUG_FLAGS=
#DEBUG_FLAGS="--pm-enable-printing --show-ast"

# Make sure old output file isn't kept, in case cgeist errors out
rm -f $1.mlir
cgeist_cmd="$cgeist_bin $1 $DEBUG_FLAGS --eliminate-polygeist-pointer --skip-licm --function=$2 --sysroot=/usr -I /usr/lib/gcc/x86_64-redhat-linux/11/include -I $KOKKOS_ROOT/include -S -o $1.mlir"

echo "Full command: ${cgeist_cmd}"
$cgeist_cmd
