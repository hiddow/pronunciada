set(sources
  pronunciation-acoustic-model.cc
  pronunciation-adapter.cc
  pronunciation-aligner.cc
  pronunciation-bundle.cc
  pronunciation-calibrator.cc
  pronunciation-delivery.cc
  pronunciation-features.cc
  pronunciation-heads.cc
  pronunciation-lang-identity.cc
  pronunciation-lattice.cc
  pronunciation-length.cc
  pronunciation-pitch.cc
  pronunciation-prosody.cc
  pronunciation-scorer-impl.cc
  pronunciation-scorer.cc
  pronunciation-sentence-head.cc
  pronunciation-target.cc
  wave-reader.cc
)

add_library(pronunciada-core STATIC ${sources})

# The scoring arithmetic is checked against the Python reference to the last
# bits: no fused multiply-add unless the code asks for one.
if(NOT MSVC)
  target_compile_options(pronunciada-core PRIVATE -ffp-contract=off -Wall -Wextra)
endif()

target_link_libraries(pronunciada-core PUBLIC kaldi-native-fbank-core onnxruntime)

# On Apple systems the adapter's matrix product goes through Accelerate, the
# library NumPy uses there, so that the results equal the Python package's.
if(APPLE AND PRONUNCIADA_USE_ACCELERATE)
  target_compile_definitions(pronunciada-core PRIVATE PRONUNCIADA_USE_ACCELERATE=1 ACCELERATE_NEW_LAPACK)
  target_link_libraries(pronunciada-core PUBLIC "-framework Accelerate")
endif()

if(PRONUNCIADA_ENABLE_BINARY AND NOT PRONUNCIADA_ENABLE_WASM)
  add_executable(pronunciada-score pronunciada-score.cc)
  target_link_libraries(pronunciada-score pronunciada-core)
  install(TARGETS pronunciada-score DESTINATION bin)
endif()
