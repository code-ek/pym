#!/bin/sh
# Builds and runs the Mac/CPU tests (no GPU needed). Run from anywhere.
set -e
D="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p /tmp/pym_host_build
for t in test_decode test_ref_selfcheck; do
  c++ -std=c++17 -O1 -Wall -Wextra -Wno-unused-function -o /tmp/pym_host_build/$t "$D/tests/host/$t.cpp"
  /tmp/pym_host_build/$t "$D/golden"
done
