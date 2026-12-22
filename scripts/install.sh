#!/usr/bin/env bash
set -euo pipefail
src_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../src" && pwd)
if [[ $# != 2 ]]; then echo "usage: install.sh BUILD_DIR PREFIX" >&2; exit 2; fi
build=$1; prefix=$2
install -d "$prefix/bin" "$prefix/lib" "$prefix/include/aifordmrg"
install -m 755 "$build/dmrg" "$prefix/bin/dmrg"
install -m 644 "$build/libaifordmrg.a" "$prefix/lib/libaifordmrg.a"
install -m 644 "$src_dir/aifordmrg.hpp" "$src_dir/solver.hpp" "$src_dir/model.hpp" "$src_dir/complex.hpp" "$src_dir/examples.hpp" "$prefix/include/aifordmrg/"
