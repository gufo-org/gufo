# MiniMax H3 FL2VA model extension.

gufo_extension_target(
  NAME gufo_minimax_h3
  SOURCES
    audio_vae.cpp
    conditioning.cpp
    denoiser.cpp
    dit.cpp
    generation.cpp
    h3_lora.cpp
    h3_references.cpp
    image_processor.cpp
    json.cpp
    media.cpp
    prompt_encoder.cpp
    reference_conditioning.cpp
    runtime.cpp
    sampling.cpp
    tokenizer.cpp
    video_vae.cpp
    video_vae_encoder.cpp
    audio_vae_encoder.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)

if(TARGET gufo_minimax_h3)
  target_include_directories(gufo_minimax_h3 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_minimax_h3_hip
  SOURCES
    runtime_hip.cpp
    provider.cpp
    weight_loader.cpp
  LINK_LIBRARIES
    gufo_minimax_h3
    hip::host
    roc::hipblaslt
    roc::rocblas
)

if(TARGET gufo_minimax_h3_hip)
  set_property(SOURCE dit.hip APPEND PROPERTY COMPILE_OPTIONS -O2)
  gufo_extension_hip_sources(gufo_minimax_h3_hip
    SOURCES
      audio_vae.hip
      denoiser.hip
      dit.hip
      dense.hip
      h3_lora_fold.hip
      prompt_encoder.hip
      sampling.hip
      video_vae.hip
      video_vae_conv.hip
      video_vae_dense.hip
      video_vae_encoder.hip
      audio_vae_encoder.hip
      vision_tower.hip
      attention.hip
  )
  target_compile_definitions(gufo_minimax_h3_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_minimax_h3_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  target_include_directories(gufo_minimax_h3_hip SYSTEM PRIVATE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
endif()

# Install model-owned assets only when this extension is selected.
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
  DESTINATION share/gufo/models/minimax_h3)
