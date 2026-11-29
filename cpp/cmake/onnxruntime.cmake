# ONNX Runtime as the imported target `onnxruntime`.
#
#   -DONNXRUNTIME_DIR=<folder with include/ and lib/>   use an unpacked release
#
# Without it, the build downloads the prebuilt library sherpa-onnx pins for
# the platform (csukuangfj/onnxruntime-libs, version 1.28.2). The 52 MB model
# needs ONNX Runtime 1.23 or newer.
include_guard(GLOBAL)

set(PRONUNCIADA_ORT_VERSION 1.28.2)

if(PRONUNCIADA_ENABLE_WASM)
  set(_ort_name onnxruntime-wasm-static_lib-simd-${PRONUNCIADA_ORT_VERSION})
  set(_ort_hash 88688849b67fed9ca0e9fb2bf92ce19a5def9e8c2c8c2df34eb235d25893232a)
elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  set(_ort_name onnxruntime-osx-arm64-${PRONUNCIADA_ORT_VERSION})
  set(_ort_hash d9e5c0c79929e201f5b8eb095e6809a91ce78be9866a1bca0dfab7e20b40ae40)
endif()

if(NOT ONNXRUNTIME_DIR)
  if(NOT _ort_name)
    message(FATAL_ERROR
      "No pinned ONNX Runtime download for this platform. Unpack a release "
      "(1.23 or newer) and pass -DONNXRUNTIME_DIR=<folder with include/ and lib/>.")
  endif()
  include(FetchContent)
  set(_ort_url "https://github.com/csukuangfj/onnxruntime-libs/releases/download/v${PRONUNCIADA_ORT_VERSION}/${_ort_name}.zip")
  foreach(f IN ITEMS $ENV{HOME}/Downloads/${_ort_name}.zip ${CMAKE_SOURCE_DIR}/${_ort_name}.zip ${CMAKE_BINARY_DIR}/${_ort_name}.zip)
    if(EXISTS ${f})
      set(_ort_url "${f}")
      break()
    endif()
  endforeach()
  FetchContent_Declare(onnxruntime URL ${_ort_url} URL_HASH SHA256=${_ort_hash})
  FetchContent_GetProperties(onnxruntime)
  if(NOT onnxruntime_POPULATED)
    message(STATUS "Downloading onnxruntime from ${_ort_url}")
    FetchContent_Populate(onnxruntime)
  endif()
  set(ONNXRUNTIME_DIR ${onnxruntime_SOURCE_DIR})
endif()

message(STATUS "ONNX Runtime: ${ONNXRUNTIME_DIR}")

if(PRONUNCIADA_ENABLE_WASM)
  file(GLOB _ort_libs "${ONNXRUNTIME_DIR}/lib/lib*.a")
  add_library(onnxruntime INTERFACE)
  target_link_libraries(onnxruntime INTERFACE ${_ort_libs})
  target_include_directories(onnxruntime INTERFACE ${ONNXRUNTIME_DIR}/include)
else()
  find_library(_ort_lib onnxruntime PATHS ${ONNXRUNTIME_DIR}/lib NO_DEFAULT_PATH REQUIRED)
  add_library(onnxruntime SHARED IMPORTED GLOBAL)
  set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION ${_ort_lib}
    INTERFACE_INCLUDE_DIRECTORIES ${ONNXRUNTIME_DIR}/include
  )
  get_filename_component(_ort_lib_dir ${_ort_lib} DIRECTORY)
  set(CMAKE_BUILD_RPATH ${_ort_lib_dir})
  set(CMAKE_INSTALL_RPATH ${_ort_lib_dir})
endif()
