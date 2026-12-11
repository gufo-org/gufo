add_executable(low_rank_test low_rank_test.cpp)
target_link_libraries(low_rank_test PRIVATE gufo_core)
add_test(NAME low_rank_test COMMAND low_rank_test)
set_tests_properties(low_rank_test PROPERTIES LABELS "hip;gpu;rdna35")
