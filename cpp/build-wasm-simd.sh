#!/usr/bin/env bash
# Build the scorer for WebAssembly, with the one-page demo.
#
#   ./build-wasm-simd.sh
#   cd build-wasm-simd/install/bin/wasm && python3 -m http.server 6008
#
# Needs emcc on the PATH (Emscripten SDK; 4.0.23 is the version sherpa-onnx's
# WebAssembly builds are tested with):
#
#   git clone https://github.com/emscripten-core/emsdk.git
#   cd emsdk && ./emsdk install 4.0.23 && ./emsdk activate 4.0.23 && source ./emsdk_env.sh

set -ex

if [ x"$EMSCRIPTEN" == x"" ]; then
  if ! command -v emcc &> /dev/null; then
    echo "Please install the Emscripten SDK first (see the top of this script)"
    exit 1
  fi
  EMSCRIPTEN=$(dirname $(realpath $(which emcc)))
fi
export EMSCRIPTEN=$EMSCRIPTEN

dir=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$dir/build-wasm-simd"
cd "$dir/build-wasm-simd"

cmake \
  -DCMAKE_INSTALL_PREFIX=./install \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$EMSCRIPTEN/cmake/Modules/Platform/Emscripten.cmake \
  -DBUILD_SHARED_LIBS=OFF \
  -DPRONUNCIADA_ENABLE_WASM=ON \
  -DPRONUNCIADA_ENABLE_BINARY=OFF \
  -DPRONUNCIADA_ENABLE_C_API=ON \
  ..
make -j2
make install

ls -lh install/bin/wasm
