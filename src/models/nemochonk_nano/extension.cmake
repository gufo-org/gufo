# NemoChonk Nano 95B-A7B model extension (Unsloth UD-Q4_K_XL GGUF + MTP).
# Self-contained: links only the extension contract (gufo_ext_*), never another
# model or src/families.

# Host side: configuration, weight table, probe, text front-end, registration.
gufo_extension_target(
  NAME gufo_nemochonk_nano
  SOURCES
    nemochonk_config.cpp
    nemochonk_lora_adapter.cpp
    nemochonk_lora_sites.cpp
    nemochonk_weights.cpp
    nemochonk_probe.cpp
    nemochonk_extension.cpp
    text/nemochonk_chat_template.cpp
    text/nemochonk_copy_views.cpp
    text/nemochonk_gguf_meta.cpp
    text/nemochonk_gufo_adapter.cpp
    text/nemochonk_json.cpp
    text/nemochonk_pretokenizer.cpp
    text/nemochonk_tokenizer.cpp
    text/nemochonk_tool_dialect.cpp
    text/nemochonk_unicode.cpp
    text/nemochonk_unicode_tables.cpp
    vision/nemochonk_vision_image.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    Threads::Threads
)
if(TARGET gufo_nemochonk_nano)
  target_include_directories(gufo_nemochonk_nano PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>")
  # cv2.resize and NumPy round each product and sum: no fused multiply-adds,
  # or the preprocessed pixels lose their last bit (-march=native has FMA).
  if(NOT MSVC)
    set_source_files_properties(
      "${CMAKE_CURRENT_LIST_DIR}/vision/nemochonk_vision_image.cpp"
      TARGET_DIRECTORY gufo_nemochonk_nano
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
endif()

gufo_extension_target(
  NAME nemochonk_nano_probe_test
  SOURCES tests/nemochonk_probe_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano
)
if(TARGET nemochonk_nano_probe_test)
  add_test(NAME nemochonk_nano.probe COMMAND nemochonk_nano_probe_test)
  set_tests_properties(nemochonk_nano.probe PROPERTIES
    LABELS "cpu;nemochonk-nano")
endif()

# Every load-time buffer is counted by the announced memory need.
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME nemochonk_nano.uncounted_allocations
    COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py
      ${CMAKE_CURRENT_LIST_DIR}/tests/uncounted_allocations.json)
  set_tests_properties(nemochonk_nano.uncounted_allocations PROPERTIES
    LABELS "cpu;repository;nemochonk-nano" TIMEOUT 30)
endif()

# Chat template goldens, Gufo request mapping and the tool-call dialect; with
# --model MODEL.gguf also the prompt tokens.
gufo_extension_target(
  NAME nemochonk_nano_text_test
  SOURCES tests/text/nemochonk_text_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano
)
if(TARGET nemochonk_nano_text_test)
  target_compile_definitions(nemochonk_nano_text_test PRIVATE
    NEMOCHONK_TEXT_GOLDENS_DIR="${GUFO_EXTENSION_BUILD_ROOT}/tests/text/goldens")
  add_test(NAME nemochonk_nano.text COMMAND nemochonk_nano_text_test)
  set_tests_properties(nemochonk_nano.text PROPERTIES
    LABELS "cpu;nemochonk-nano")
endif()

# Prompt views for context copies (line numbers, rewritten texts); with
# --model MODEL.gguf also the copies a rewritten reply finds.
gufo_extension_target(
  NAME nemochonk_nano_copy_views_test
  SOURCES tests/text/nemochonk_copy_views_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano
)
if(TARGET nemochonk_nano_copy_views_test)
  add_test(NAME nemochonk_nano.copy_views COMMAND nemochonk_nano_copy_views_test)
  set_tests_properties(nemochonk_nano.copy_views PROPERTIES
    LABELS "cpu;nemochonk-nano")
endif()

# Tokenizer tool: ids of a text file, for comparison with llama.cpp's
# llama-tokenize on the real GGUF.
gufo_extension_target(
  NAME nemochonk_nano_tokenize
  SOURCES tests/nemochonk_tokenize_tool.cpp
  LINK_LIBRARIES gufo_nemochonk_nano
)

# Device side: engine, kernels, cache adapter, runner, provider.
gufo_extension_target(
  NAME gufo_nemochonk_nano_hip
  SOURCES
    nemochonk_cache_adapter.cpp
    nemochonk_coupled.cpp
    nemochonk_engine.cpp
    nemochonk_lora.cpp
    nemochonk_provider.cpp
    nemochonk_runner.cpp
    nemochonk_speculative.cpp
    nemochonk_state_layout.cpp
  LINK_LIBRARIES
    gufo_nemochonk_nano
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    hip::host
    Threads::Threads
)
if(TARGET gufo_nemochonk_nano_hip)
  # No -ffast-math: the kernels' fixed summation orders are what make a row's
  # result independent of the rows sharing its launch.
  gufo_extension_hip_sources(gufo_nemochonk_nano_hip
    SOURCES
      hip/nemochonk_coupled.hip
      hip/nemochonk_draft_head.hip
      hip/nemochonk_head_screen.hip
      hip/nemochonk_kernels.hip
      hip/nemochonk_mega_batch.hip
      hip/nemochonk_gdp_prefill.hip
      hip/nemochonk_gdp_settle.hip
      hip/nemochonk_mega_gdp.hip
      hip/nemochonk_mega_misc.hip
      hip/nemochonk_mega_spec.hip
      hip/nemochonk_prefetch.hip
      hip/nemochonk_prefill.hip
      hip/nemochonk_sparse_gemv.hip
      nemochonk_lora_kernel.hip
      vision/nemochonk_vision_encoder.hip
      vision/nemochonk_vision_kernels.hip
  )
  target_compile_options(gufo_nemochonk_nano_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;-Wno-unused-command-line-argument>)
endif()

# GPU tool: teacher-forced logits dump (llama.cpp's side is
# tests/oracle/nemochonk_llama_dump.cpp, built against libllama by hand).
gufo_extension_target(
  NAME nemochonk_nano_oracle
  SOURCES tests/oracle/nemochonk_oracle.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)

# GPU tool: MTP speculative decoding == greedy decoding, chunk-invariant
# drafts, acceptance and speed.
gufo_extension_target(
  NAME nemochonk_nano_spec_check
  SOURCES tests/oracle/nemochonk_spec_check.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip gufo_nemochonk_nano gufo_ext_runtime
                 gufo_ext_core hip::host
)

# GPU tool: DecodeBatch of several sessions == one Decode per session, bit
# for bit, and the decode rates of both.
gufo_extension_target(
  NAME nemochonk_nano_batch_check
  SOURCES tests/oracle/nemochonk_batch_check.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip gufo_ext_runtime hip::host
)

# GPU tool: every way a session can leave a Verify (kept prefixes, tree
# branches, batches, prompt passes after it) == one-token decoding, logits and
# recurrent state bit for bit.
gufo_extension_target(
  NAME nemochonk_nano_rollback_check
  SOURCES tests/oracle/nemochonk_rollback_check.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)

# GPU test of the cache adapter: chunk invariance, capture/restore (with the
# MTP rows and h_last), layered prefill and the mutation guard, bit for bit.
# Needs the model, so not a ctest:
#   nemochonk_nano_cache_test --model GGUF --mtp MTP_GGUF --ids ids.bin
gufo_extension_target(
  NAME nemochonk_nano_cache_test
  SOURCES tests/cache/nemochonk_cache_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)

# GPU test of a whole prompt restored into a session that held another one:
# the reply, its drafts included, is that of the session that ran the prompt.
# Needs the model, so not a ctest:
#   nemochonk_nano_restore_test --model GGUF --mtp MTP_GGUF
gufo_extension_target(
  NAME nemochonk_nano_restore_test
  SOURCES tests/cache/nemochonk_restore_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip gufo_ext_runtime hip::host
)

# GPU tool: the vision path (decode, preprocessing, encoder) against the CPU
# reference tests/oracle/nemochonk_vision_reference.py (official checkpoint,
# mistral-common), and the encoder's speed. Needs the mmproj, so not a ctest.
gufo_extension_target(
  NAME nemochonk_nano_vision_check
  SOURCES tests/oracle/nemochonk_vision_check.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)

# GPU tool: decode GEMV bandwidth per weight shape.
gufo_extension_target(
  NAME nemochonk_nano_gemv_bench
  SOURCES tests/bench/nemochonk_gemv_bench.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)

# GPU test: the Q6_K dense/head/prefill/screen kernels against CPU and GemvQ6
# references. Random block_q6_K weights, no model.
gufo_extension_target(
  NAME nemochonk_nano_q6k_kernels_test
  SOURCES tests/nemochonk_q6k_kernels_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)
if(TARGET nemochonk_nano_q6k_kernels_test)
  add_test(NAME nemochonk_nano.q6k_kernels
           COMMAND nemochonk_nano_q6k_kernels_test)
  set_tests_properties(nemochonk_nano.q6k_kernels PROPERTIES
    LABELS "gpu;hip;rdna35;nemochonk-nano;nemochonk-nano-gpu")
endif()

# GPU test: the streamed experts' kernels (GGUF layout through the expert
# store's tables) against the resident repacked ones, bit for bit. Random
# weights, no model.
gufo_extension_target(
  NAME nemochonk_nano_stream_kernels_test
  SOURCES tests/nemochonk_stream_kernels_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)
if(TARGET nemochonk_nano_stream_kernels_test)
  add_test(NAME nemochonk_nano.stream_kernels
           COMMAND nemochonk_nano_stream_kernels_test)
  set_tests_properties(nemochonk_nano.stream_kernels PROPERTIES
    LABELS "gpu;hip;rdna35;nemochonk-nano;nemochonk-nano-gpu")
  foreach(queues 1 2)
    add_test(NAME nemochonk_nano.stream_queues_${queues}
             COMMAND nemochonk_nano_stream_kernels_test --queues ${queues})
    set_tests_properties(nemochonk_nano.stream_queues_${queues} PROPERTIES
      ENVIRONMENT "GPU_MAX_HW_QUEUES=${queues}"
      LABELS "gpu;hip;rdna35;nemochonk-nano;nemochonk-nano-gpu")
  endforeach()
endif()

# GPU test: the prompt passes' GDP recurrence against the plain one, bit for
# bit. Random inputs, no model.
gufo_extension_target(
  NAME nemochonk_nano_recurrence_test
  SOURCES tests/nemochonk_recurrence_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)
if(TARGET nemochonk_nano_recurrence_test)
  add_test(NAME nemochonk_nano.recurrence
           COMMAND nemochonk_nano_recurrence_test)
  set_tests_properties(nemochonk_nano.recurrence PROPERTIES
    LABELS "gpu;hip;rdna35;nemochonk-nano;nemochonk-nano-gpu")
endif()

# GPU test: a launch whose inner waits give up reports it and leaves the next
# launch right. Random inputs, no model.
gufo_extension_target(
  NAME nemochonk_nano_waits_test
  SOURCES tests/nemochonk_waits_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)
if(TARGET nemochonk_nano_waits_test)
  add_test(NAME nemochonk_nano.waits COMMAND nemochonk_nano_waits_test)
  set_tests_properties(nemochonk_nano.waits PROPERTIES
    LABELS "gpu;hip;rdna35;nemochonk-nano;nemochonk-nano-gpu")
endif()

# Host test of coupled (Gumbel-max) sampling: token frequencies against
# softmax over the min-p set, independence across positions and seeds, the
# uniforms, and the draft pick. No GPU or model.
gufo_extension_target(
  NAME nemochonk_nano_coupled_test
  SOURCES tests/nemochonk_coupled_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip gufo_ext_runtime hip::host
)
if(TARGET nemochonk_nano_coupled_test)
  add_test(NAME nemochonk_nano.coupled COMMAND nemochonk_nano_coupled_test)
  set_tests_properties(nemochonk_nano.coupled PROPERTIES
    LABELS "hip;nemochonk-nano")
endif()

# GPU test: the prompt-pass GEMMs' batched activations against the plain ones,
# bit for bit over every F32 input. No model.
gufo_extension_target(
  NAME nemochonk_nano_activations_test
  SOURCES tests/nemochonk_activations_test.hip
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)
if(TARGET nemochonk_nano_activations_test)
  gufo_extension_hip_sources(nemochonk_nano_activations_test
    SOURCES tests/nemochonk_activations_test.hip)
  add_test(NAME nemochonk_nano.activations
           COMMAND nemochonk_nano_activations_test)
  set_tests_properties(nemochonk_nano.activations PROPERTIES
    LABELS "gpu;hip;rdna35;nemochonk-nano;nemochonk-nano-gpu")
endif()

# GPU test: the vision encoder's kernels against FP64 loops. Random weights, no
# model.
gufo_extension_target(
  NAME nemochonk_nano_vision_kernels_test
  SOURCES tests/nemochonk_vision_kernels_test.hip
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)
if(TARGET nemochonk_nano_vision_kernels_test)
  gufo_extension_hip_sources(nemochonk_nano_vision_kernels_test
    SOURCES tests/nemochonk_vision_kernels_test.hip)
  add_test(NAME nemochonk_nano.vision_kernels
           COMMAND nemochonk_nano_vision_kernels_test)
  set_tests_properties(nemochonk_nano.vision_kernels PROPERTIES
    LABELS "gpu;hip;rdna35;nemochonk-nano;nemochonk-nano-gpu")
endif()

# GPU test: the indexer's filtered top-k selections against the dense one,
# with many keys tied at the pivot. Synthetic keys, no model.
gufo_extension_target(
  NAME nemochonk_nano_indexer_test
  SOURCES tests/nemochonk_indexer_test.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)
if(TARGET nemochonk_nano_indexer_test)
  add_test(NAME nemochonk_nano.indexer COMMAND nemochonk_nano_indexer_test)
  set_tests_properties(nemochonk_nano.indexer PROPERTIES
    LABELS "gpu;hip;rdna35;nemochonk-nano;nemochonk-nano-gpu")
endif()

# GPU tool: prefill WMMA GEMMs: row invariance, accuracy against the decode
# kernels, and speed per weight shape.
gufo_extension_target(
  NAME nemochonk_nano_prefill_bench
  SOURCES tests/bench/nemochonk_prefill_bench.cpp
  LINK_LIBRARIES gufo_nemochonk_nano_hip hip::host
)
