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

set(MY_FLAGS " -s FORCE_FILESYSTEM=1 -s INITIAL_MEMORY=512MB -s ALLOW_MEMORY_GROWTH=1")
string(APPEND MY_FLAGS " -sSTACK_SIZE=10485760 ")  # 10 MB
string(APPEND MY_FLAGS " -sEXPORTED_FUNCTIONS=[_malloc,_free,${all_exported_functions}] ")
string(APPEND MY_FLAGS "--preload-file ${CMAKE_CURRENT_SOURCE_DIR}/assets@. ")
string(APPEND MY_FLAGS " -sEXPORTED_RUNTIME_METHODS=['ccall','stringToUTF8','lengthBytesUTF8','UTF8ToString','HEAPF32','FS'] ")

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${MY_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${MY_FLAGS}")
set(CMAKE_EXECUTABLE_LINKER_FLAGS "${CMAKE_EXECUTABLE_LINKER_FLAGS} ${MY_FLAGS}")

add_executable(pronunciada-wasm-main pronunciada-wasm-main.cc)
target_link_libraries(pronunciada-wasm-main pronunciada-c-api)

install(
  FILES
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.js"
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.wasm"
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.data"
    "index.html"
    "app.js"
    "pronunciada.js"
  DESTINATION
    bin/wasm
)
