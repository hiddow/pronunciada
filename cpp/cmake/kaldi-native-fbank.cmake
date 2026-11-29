# kaldi-native-fbank, the same version sherpa-onnx pins.
include_guard(GLOBAL)

function(download_kaldi_native_fbank)
  include(FetchContent)

  set(kaldi_native_fbank_URL  "https://github.com/csukuangfj/kaldi-native-fbank/archive/refs/tags/v1.23.3.tar.gz")
  set(kaldi_native_fbank_HASH "SHA256=1f14b426da8701b6e14acf6c72e7517f42710d7239dc2868e6610b8fc46ae4b0")

  set(KALDI_NATIVE_FBANK_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(KALDI_NATIVE_FBANK_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
  set(KALDI_NATIVE_FBANK_ENABLE_CHECK OFF CACHE BOOL "" FORCE)

  # Without Internet access, put the archive in one of these places.
  set(possible_file_locations
    $ENV{HOME}/Downloads/kaldi-native-fbank-1.23.3.tar.gz
    ${CMAKE_SOURCE_DIR}/kaldi-native-fbank-1.23.3.tar.gz
    ${CMAKE_BINARY_DIR}/kaldi-native-fbank-1.23.3.tar.gz
  )
  foreach(f IN LISTS possible_file_locations)
    if(EXISTS ${f})
      set(kaldi_native_fbank_URL "${f}")
      file(TO_CMAKE_PATH "${kaldi_native_fbank_URL}" kaldi_native_fbank_URL)
      break()
    endif()
  endforeach()

  FetchContent_Declare(kaldi_native_fbank
    URL       ${kaldi_native_fbank_URL}
    URL_HASH  ${kaldi_native_fbank_HASH}
  )
  FetchContent_GetProperties(kaldi_native_fbank)
  if(NOT kaldi_native_fbank_POPULATED)
    message(STATUS "Downloading kaldi-native-fbank from ${kaldi_native_fbank_URL}")
    FetchContent_Populate(kaldi_native_fbank)
  endif()

  set(_build_shared_libs_bak ${BUILD_SHARED_LIBS})
  set(BUILD_SHARED_LIBS OFF)
  set(_cmake_warn_deprecated_bak "${CMAKE_WARN_DEPRECATED}")
  set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
  add_subdirectory(${kaldi_native_fbank_SOURCE_DIR} ${kaldi_native_fbank_BINARY_DIR} EXCLUDE_FROM_ALL)
  set(CMAKE_WARN_DEPRECATED "${_cmake_warn_deprecated_bak}" CACHE BOOL "" FORCE)
  set(BUILD_SHARED_LIBS ${_build_shared_libs_bak})

  target_include_directories(kaldi-native-fbank-core
    INTERFACE ${kaldi_native_fbank_SOURCE_DIR}/
  )
endfunction()

download_kaldi_native_fbank()
