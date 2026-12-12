# Conflict case for the two embedding extensions. Needs both built, so it
# skips when either is excluded (GUFO_EXTENSIONS).
if (NOT TARGET gufo_embedding_gemma2 OR NOT TARGET gufo_qwen3_embedding)
  return()
endif()

add_executable(embedding_selection_test selection_test.cpp)
target_include_directories(embedding_selection_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(embedding_selection_test PRIVATE
  gufo_embedding_gemma2
  gufo_qwen3_embedding
  gufo_ext_runtime)
add_test(NAME embedding.selection COMMAND embedding_selection_test)
set_tests_properties(embedding.selection PROPERTIES LABELS "cpu;models;embedding-selection")
