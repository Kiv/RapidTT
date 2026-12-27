#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build
"${CXX:-g++}" -std=c++20 -O3 -fPIC -march=native -ffp-contract=off -shared tools/qb2/unpack.cpp -o build/qb2-unpack.so
