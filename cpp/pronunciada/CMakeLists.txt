add_subdirectory(csrc)

if(PRONUNCIADA_ENABLE_C_API)
  add_subdirectory(c-api)
endif()
