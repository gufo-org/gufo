# Shared logit comparison support: the reference/candidate tolerance reporter
# used by the bench drivers and the model oracle tests.
#
# It is built in production and CPU builds alike because the bench drivers call
# CompareLogits.
add_library(gufo_compare STATIC logit_comparator.cpp)

target_include_directories(gufo_compare PUBLIC ${CMAKE_SOURCE_DIR})
# The sources need no core symbol today; the edge keeps the compile environment
# (standard, defines, OpenMP) these translation units had inside gufo_core.
target_link_libraries(gufo_compare PUBLIC gufo_core)
