# WebAssembly build of the scorer with a one-page demo.
#
# Use ../build-wasm-simd.sh. Needs the Emscripten SDK (4.0.23 is the version
# sherpa-onnx's WebAssembly builds are tested with) and, in assets/, the files
# listed in assets/README.md.

if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "PRONUNCIADA_ENABLE_WASM needs the Emscripten toolchain file; use ../build-wasm-simd.sh")
endif()

# The page fetches the model and the language files itself (they are cached
# by the browser and loaded per language), so nothing is packed into the
# module.

set(exported_functions
  PronunciadaWasmCreate
  PronunciadaWasmCreateFromBuffers
  PronunciadaWasmDestroy
  PronunciadaWasmLanguage
  PronunciadaWasmScore
  PronunciadaWasmCreateExternal
  PronunciadaWasmDestroyExternal
  PronunciadaWasmExternalLanguage
  PronunciadaWasmExternalError
  PronunciadaWasmPrepare
  PronunciadaWasmRunFeatures
  PronunciadaWasmRunFrames
  PronunciadaWasmOutputNames
  PronunciadaWasmSetOutput
  PronunciadaWasmFinish
)
set(mangled_exported_functions)
foreach(x IN LISTS exported_functions)
  list(APPEND mangled_exported_functions "_${x}")
endforeach()
list(JOIN mangled_exported_functions "," all_exported_functions)

# Memory the page reserves at start; it grows when more is needed (one
# language needs about 300 MB while a recording is scored).
set(PRONUNCIADA_WASM_INITIAL_MEMORY "128MB" CACHE STRING "Initial WebAssembly memory")

add_executable(pronunciada-wasm-main pronunciada-wasm-main.cc)
target_link_libraries(pronunciada-wasm-main pronunciada-c-api)
# linker settings as separate arguments, so that a path with a space works
target_link_options(pronunciada-wasm-main PRIVATE
  -sFORCE_FILESYSTEM=1
  -sINITIAL_MEMORY=${PRONUNCIADA_WASM_INITIAL_MEMORY}
  -sALLOW_MEMORY_GROWTH=1
  -sMAXIMUM_MEMORY=2GB
  -sSTACK_SIZE=10485760
  "-sEXPORTED_FUNCTIONS=[_malloc,_free,${all_exported_functions}]"
  "-sEXPORTED_RUNTIME_METHODS=['ccall','stringToUTF8','lengthBytesUTF8','UTF8ToString','HEAPF32','HEAPU8','FS']"
)

install(
  FILES
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.js"
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.wasm"
    "index.html"
    "app.js"
    "pronunciada.js"
    "selftest.html"
    "selftest.js"
    "_headers"
  DESTINATION
    bin/wasm
)
