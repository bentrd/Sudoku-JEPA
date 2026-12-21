#!/bin/sh
# Tested with Emscripten 7.0.0. Requires WebAssembly SIMD.
set -eu
cd "$(dirname "$0")"
mkdir -p ../docs
emcc solver.c -std=c11 -O3 -Wall -Wextra -Werror -msimd128 -ffp-contract=off \
  --no-entry -sSTANDALONE_WASM -sFILESYSTEM=0 -sINITIAL_MEMORY=33554432 \
  -sEXPORTED_FUNCTIONS=_weights,_grid,_answer,_margins,_movement,_start,_step \
  -o ../docs/solver.wasm
chmod 644 ../docs/solver.wasm
