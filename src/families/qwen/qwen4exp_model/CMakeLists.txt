# Host model layer of the qwen4exp architecture, shared by Qwen3.8-Flash-Next
# and Qwen4-35B-A3B: Config and kernel Geometry, RoPE scaling, GGUF weight
# binding, the PLE n-gram table and ModelTraits. CPU only.
add_library(gufo_qwen_qwen4exp_model STATIC
  config.cpp
  model_traits.cpp
  script_extension.cpp
  ngram.cpp
  rope_scaling.cpp
  weights.cpp)
target_include_directories(gufo_qwen_qwen4exp_model PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_model PUBLIC
  gufo_core
  gufo_qwen_draft_vocab
  gufo_qwen_text
  Threads::Threads)

# Single-token float32 CPU reference of the graph, for tests and probes only.
add_library(gufo_qwen_qwen4exp_reference STATIC EXCLUDE_FROM_ALL
  cpu_ops.cpp
  reference.cpp)
target_link_libraries(gufo_qwen_qwen4exp_reference PUBLIC
  gufo_qwen_qwen4exp_model)
set_source_files_properties(cpu_ops.cpp reference.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")
