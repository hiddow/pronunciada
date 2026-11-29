cmake_minimum_required(VERSION 3.13 FATAL_ERROR)

project(pronunciada-cpp VERSION 0.1.0 LANGUAGES C CXX)

# The C++ core of Pronunciada (docs/CPP_PORT.md). It follows sherpa-onnx's
# layout and dependencies so that it can move there: ONNX Runtime and
# kaldi-native-fbank only, C++17.

option(PRONUNCIADA_ENABLE_BINARY "Build the command-line tool" ON)
option(PRONUNCIADA_ENABLE_C_API "Build the C API" ON)
option(PRONUNCIADA_ENABLE_TESTS "Build the tests" OFF)
option(PRONUNCIADA_ENABLE_WASM "Build for WebAssembly (Emscripten)" OFF)
option(PRONUNCIADA_USE_ACCELERATE "Apple systems: the adapter's matrix product through Accelerate" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(kaldi-native-fbank)
include(onnxruntime)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_subdirectory(pronunciada)

if(PRONUNCIADA_ENABLE_WASM)
  add_subdirectory(wasm)
endif()
