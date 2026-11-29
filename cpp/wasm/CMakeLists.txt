# WebAssembly build of the scorer with a one-page demo.
#
# Use ../build-wasm-simd.sh. Needs the Emscripten SDK (4.0.23 is the version
# sherpa-onnx's WebAssembly builds are tested with) and, in assets/, the files
# listed in assets/README.md.

if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "PRONUNCIADA_ENABLE_WASM needs the Emscripten toolchain file; use ../build-wasm-simd.sh")
endif()

file(GLOB bundle_files "${CMAKE_CURRENT_SOURCE_DIR}/assets/pronunciada-*.bin")
if(bundle_files STREQUAL "" OR NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/model.onnx")
  message(FATAL_ERROR "Please read ${CMAKE_CURRENT_SOURCE_DIR}/assets/README.md before you continue")
endif()

set(exported_functions
  PronunciadaWasmCreate
  PronunciadaWasmDestroy
  PronunciadaWasmLanguage
  PronunciadaWasmScore
)
set(mangled_exported_functions)
foreach(x IN LISTS exported_functions)
  list(APPEND mangled_exported_functions "_${x}")
endforeach()
list(JOIN mangled_exported_functions "," all_exported_functions)

# Memory the page reserves at start; it grows when more is needed. One
# language needs about 300 MB while a recording is scored.
set(PRONUNCIADA_WASM_INITIAL_MEMORY "512MB" CACHE STRING "Initial WebAssembly memory")

add_executable(pronunciada-wasm-main pronunciada-wasm-main.cc)
target_link_libraries(pronunciada-wasm-main pronunciada-c-api)
# linker settings as separate arguments, so that a path with a space works
target_link_options(pronunciada-wasm-main PRIVATE
  -sFORCE_FILESYSTEM=1
  -sINITIAL_MEMORY=${PRONUNCIADA_WASM_INITIAL_MEMORY}
  -sALLOW_MEMORY_GROWTH=1
  -sSTACK_SIZE=10485760
  "-sEXPORTED_FUNCTIONS=[_malloc,_free,${all_exported_functions}]"
  "-sEXPORTED_RUNTIME_METHODS=['ccall','stringToUTF8','lengthBytesUTF8','UTF8ToString','HEAPF32','FS']"
  --preload-file "${CMAKE_CURRENT_SOURCE_DIR}/assets@."
)

install(
  FILES
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.js"
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.wasm"
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.data"
    "index.html"
    "app.js"
    "pronunciada.js"
    "selftest.html"
    "selftest.js"
  DESTINATION
    bin/wasm
)
