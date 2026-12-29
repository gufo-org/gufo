# MiniMax H3's tests. They link host libraries, so the root CMakeLists adds
# this directory when the extension is selected. The oracle dumps under
# fixtures/ come from tools/h3/gufo-h3-{vision,vae-encoder}-oracle.py.
set(h3_manifest
  "${PROJECT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
set(h3_fixtures "${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

gufo_add_test(minimax_h3_runtime_test
  SOURCES runtime_test.cpp
  LIBS gufo_core ${gufo_minimax_h3_test_libraries}
  LABELS cpu models minimax-h3 safetensors residency failure-injection)

gufo_add_test(minimax_h3_tokenizer_test
  SOURCES tokenizer_test.cpp
  LIBS gufo_core ${gufo_minimax_h3_test_libraries}
  LABELS cpu models minimax-h3 tokenizer quality)
add_test(NAME minimax_h3_tokenizer_corpus_test
  COMMAND minimax_h3_tokenizer_test --external-model
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_tokenizer_corpus_test PROPERTIES
  LABELS "cpu;models;minimax-h3;tokenizer;quality;external-model"
  SKIP_RETURN_CODE 77)

gufo_add_test(minimax_h3_sampling_test
  SOURCES sampling_test.cpp
  LIBS gufo_core ${gufo_minimax_h3_test_libraries}
  LABELS cpu models minimax-h3 layout schedule rng quality)

gufo_add_test(minimax_h3_lora_test
  SOURCES h3_lora_test.cpp
  LIBS gufo_core ${gufo_minimax_h3_test_libraries}
  LABELS cpu models minimax-h3 lora safetensors)

gufo_add_test(minimax_h3_presentation_test
  SOURCES presentation_test.cpp
  LIBS gufo_core ${gufo_minimax_h3_test_libraries}
  LABELS cpu models minimax-h3 presentation tokenizer external-model
  SKIP_RETURN_CODE 77)

gufo_add_test(minimax_h3_generation_test
  SOURCES generation_test.cpp
  LIBS gufo_core ${gufo_minimax_h3_test_libraries}
  LABELS cpu models minimax-h3 generation cli quality cancellation)

# The production runner and probe on a fake HIP. A HIP build's library needs the
# real one.
if(NOT ENGINE_ENABLE_HIP)
  gufo_add_test(minimax_h3_device_loss_test
    SOURCES device_loss_test.cpp
      ${PROJECT_SOURCE_DIR}/src/models/minimax_h3/provider.cpp
      ${PROJECT_SOURCE_DIR}/src/ext/device_probe.cpp
    LIBS gufo_minimax_h3
    LABELS cpu models minimax-h3 failure-injection)
  target_compile_definitions(minimax_h3_device_loss_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_include_directories(minimax_h3_device_loss_test BEFORE PRIVATE
    ${PROJECT_SOURCE_DIR}/tests/runtime/cache/fake_hip
    ${PROJECT_BINARY_DIR}/extensions/gufo)
endif()

add_executable(minimax_h3_video_vae_test video_vae_test.cpp)
target_link_libraries(minimax_h3_video_vae_test PRIVATE gufo_core ${gufo_minimax_h3_test_libraries})
add_test(NAME minimax_h3_video_vae_plan COMMAND minimax_h3_video_vae_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_video_vae_plan PROPERTIES
  LABELS "cpu;models;minimax-h3;video;vae;tiling;chunking")

gufo_add_test(minimax_h3_media_test
  SOURCES media_test.cpp
  LIBS gufo_core ${gufo_minimax_h3_test_libraries}
  LABELS cpu models minimax-h3 video audio ffmpeg mux quality
  SKIP_RETURN_CODE 77)

gufo_add_test(minimax_h3_references_test
  SOURCES h3_references_test.cpp
  LIBS gufo_core ${gufo_minimax_h3_test_libraries}
  LABELS cpu models minimax-h3 video audio ffmpeg quality
  SKIP_RETURN_CODE 77)

if(NOT ENGINE_ENABLE_HIP OR NOT TARGET gufo_minimax_h3_hip)
  return()
endif()

# The GPU tests. The *_real and oracle modes need the model and skip without it.
add_executable(minimax_h3_runtime_hip_test runtime_hip_test.cpp)
target_link_libraries(minimax_h3_runtime_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_runtime_hip_test
  COMMAND minimax_h3_runtime_hip_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_runtime_hip_test PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;external-model;slow"
  SKIP_RETURN_CODE 77)

add_executable(minimax_h3_prompt_encoder_hip_test prompt_encoder_hip_test.hip)
target_compile_definitions(minimax_h3_prompt_encoder_hip_test PRIVATE
  GUFO_H3_SOURCE_MANIFEST="${h3_manifest}")
target_link_libraries(minimax_h3_prompt_encoder_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_prompt_encoder_analytic
  COMMAND minimax_h3_prompt_encoder_hip_test --analytic
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_prompt_encoder_analytic PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;prompt-encoder;analytic")
add_test(NAME minimax_h3_prompt_encoder_real
  COMMAND minimax_h3_prompt_encoder_hip_test --real
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_prompt_encoder_real PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;prompt-encoder;external-model;slow"
  SKIP_RETURN_CODE 77)

add_executable(minimax_h3_sampling_hip_test sampling_hip_test.hip)
target_link_libraries(minimax_h3_sampling_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_sampling_hip_test
  COMMAND minimax_h3_sampling_hip_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_sampling_hip_test PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;sampling;euler;analytic")

add_executable(minimax_h3_lora_hip_test h3_lora_hip_test.hip)
target_link_libraries(minimax_h3_lora_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_lora_hip_test
  COMMAND minimax_h3_lora_hip_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_lora_hip_test PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;lora;analytic")

add_executable(minimax_h3_dit_hip_test dit_hip_test.hip)
target_compile_definitions(minimax_h3_dit_hip_test PRIVATE
  GUFO_H3_SOURCE_MANIFEST="${h3_manifest}")
target_link_libraries(minimax_h3_dit_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_dit_analytic
  COMMAND minimax_h3_dit_hip_test --analytic
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_dit_analytic PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;dit;analytic")
add_test(NAME minimax_h3_dit_block0_real
  COMMAND minimax_h3_dit_hip_test --real
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_dit_block0_real PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;dit;external-model;slow"
  SKIP_RETURN_CODE 77)
# 142,560 rows, longer than any video without references.
add_test(NAME minimax_h3_dit_block0_long
  COMMAND minimax_h3_dit_hip_test --real 270
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_dit_block0_long PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;dit;external-model;very-slow"
  SKIP_RETURN_CODE 77)

add_executable(minimax_h3_denoiser_hip_test denoiser_hip_test.hip)
target_compile_definitions(minimax_h3_denoiser_hip_test PRIVATE
  GUFO_H3_SOURCE_MANIFEST="${h3_manifest}")
target_link_libraries(minimax_h3_denoiser_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_denoiser_smoke
  COMMAND minimax_h3_denoiser_hip_test --smoke
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_denoiser_smoke PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;dit;denoiser;external-model;slow"
  SKIP_RETURN_CODE 77)
add_test(NAME minimax_h3_denoiser_oracle
  COMMAND minimax_h3_denoiser_hip_test --oracle-forward
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_denoiser_oracle PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;dit;denoiser;quality;external-model;slow"
  SKIP_RETURN_CODE 77)
add_test(NAME minimax_h3_denoiser_production_shape_oracle
  COMMAND minimax_h3_denoiser_hip_test --oracle-512-forward
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_denoiser_production_shape_oracle PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;dit;denoiser;quality;external-model;slow"
  SKIP_RETURN_CODE 77)
add_test(NAME minimax_h3_denoiser_reuse_smoke
  COMMAND minimax_h3_denoiser_hip_test --reuse-smoke
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_denoiser_reuse_smoke PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;dit;denoiser;reuse;quality;external-model;slow"
  SKIP_RETURN_CODE 77)

add_executable(minimax_h3_video_vae_hip_test video_vae_hip_test.hip)
target_compile_definitions(minimax_h3_video_vae_hip_test PRIVATE
  GUFO_H3_SOURCE_MANIFEST="${h3_manifest}"
  GUFO_H3_VIDEO_VAE_FIXTURE="${h3_fixtures}/video-vae-oracle-v1.json")
target_link_libraries(minimax_h3_video_vae_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_video_vae_real
  COMMAND minimax_h3_video_vae_hip_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_video_vae_real PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;video;vae;quality;external-model;very-slow"
  SKIP_RETURN_CODE 77)

add_executable(minimax_h3_video_vae_encoder_hip_test video_vae_encoder_hip_test.hip)
target_compile_definitions(minimax_h3_video_vae_encoder_hip_test PRIVATE
  GUFO_H3_SOURCE_MANIFEST="${h3_manifest}"
  GUFO_H3_VAE_ENCODER_FIXTURE="${h3_fixtures}/video-vae-encoder-oracle-v1.json")
target_link_libraries(minimax_h3_video_vae_encoder_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_video_vae_encoder_real
  COMMAND minimax_h3_video_vae_encoder_hip_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_video_vae_encoder_real PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;video;vae;encoder;quality;external-model;slow"
  SKIP_RETURN_CODE 77)

add_executable(minimax_h3_vision_tower_hip_test vision_tower_hip_test.hip)
target_compile_definitions(minimax_h3_vision_tower_hip_test PRIVATE
  GUFO_H3_SOURCE_MANIFEST="${h3_manifest}"
  GUFO_H3_VISION_FIXTURE="${h3_fixtures}/vision-tower-oracle-v1.json")
target_link_libraries(minimax_h3_vision_tower_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_vision_tower_real
  COMMAND minimax_h3_vision_tower_hip_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_vision_tower_real PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;vision;tower;quality;external-model;slow"
  SKIP_RETURN_CODE 77)

# The tensors come from tools/h3/h3_reference_golden.py.
add_executable(minimax_h3_references_hip_test h3_references_hip_test.cpp)
target_compile_definitions(minimax_h3_references_hip_test PRIVATE
  GUFO_H3_SOURCE_MANIFEST="${h3_manifest}")
target_link_libraries(minimax_h3_references_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_references_real
  COMMAND minimax_h3_references_hip_test
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_references_real PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;references;quality;external-model;slow"
  SKIP_RETURN_CODE 77)

add_executable(minimax_h3_audio_vae_hip_test audio_vae_hip_test.hip)
target_compile_definitions(minimax_h3_audio_vae_hip_test PRIVATE
  GUFO_H3_SOURCE_MANIFEST="${h3_manifest}"
  GUFO_H3_AUDIO_VAE_FIXTURE="${h3_fixtures}/audio-vae-oracle-v1.json")
target_link_libraries(minimax_h3_audio_vae_hip_test PRIVATE
  gufo_core gufo_minimax_h3 gufo_minimax_h3_hip hip::host)
add_test(NAME minimax_h3_audio_vae_primitives
  COMMAND minimax_h3_audio_vae_hip_test --primitives
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_audio_vae_primitives PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;audio;vae;analytic")
add_test(NAME minimax_h3_audio_vae_real
  COMMAND minimax_h3_audio_vae_hip_test --real
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
set_tests_properties(minimax_h3_audio_vae_real PROPERTIES
  LABELS "gpu;hip;rdna35;minimax-h3;audio;vae;quality;external-model;very-slow"
  SKIP_RETURN_CODE 77)
