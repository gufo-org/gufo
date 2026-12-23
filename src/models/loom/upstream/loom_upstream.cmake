# The upstream half of the Loom runtime: every hrx-system library the embedding
# shim (../embed) links. HRX's CMake includes this file once its targets exist
# (-DIREE_CMAKE_TRY_FILE=<this file>).
#
# loom_upstream is a stub that only makes HRX build those libraries and work
# out how to compile and link against them; export_upstream.py reads both
# commands from the build and writes a prefix the shim builds against. Nothing
# here depends on the shim, so editing the shim does not rebuild HRX.
if(NOT (LOOM_ARCH_VM AND LOOM_ARTIFACT_VM_BINARY AND LOOM_ROUTE_AMDGPU_HAL))
  message(FATAL_ERROR "loom_text_embed needs Loom's VM and AMD GPU HAL routes")
endif()
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/loom_upstream_stub.c"
  CONTENT "int loom_upstream_stub(void) { return 0; }\n" @ONLY)
add_library(loom_upstream SHARED "${CMAKE_BINARY_DIR}/loom_upstream_stub.c")
target_link_libraries(loom_upstream PRIVATE
  iree::base
  iree::base::internal::path
  iree::tokenizer
  iree::tokenizer::vocab
  iree::tooling::device_util
  loom::runtime::device
  loom::runtime::host
  loom::serve::server::configuration
  loom::serve::server::device_configuration
  loom::serve::service::text::chat
  loom::serve::service::text::model
  loom::serve::service::text::schedule
  loom::serve::service::text::input
  loom::serve::service::text::media_projector
  loom::service::finite::component
  loom::binding::c::target::configured
  loom::binding::c::target::amdgpu::iree_hal
  # loom_text_embed_query_gpu asks the driver for the default GPU.
  amdf::amdf_static
)
