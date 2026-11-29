add_library(pronunciada-c-api c-api.cc)
target_link_libraries(pronunciada-c-api PUBLIC pronunciada-core)
install(TARGETS pronunciada-c-api DESTINATION lib)
install(FILES c-api.h DESTINATION include/pronunciada/c-api)
