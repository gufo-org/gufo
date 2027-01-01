// Prepares a multimodal request's checked input and copies its tokens into the
// caller's buffer, apart from loom_text_embed.c so that
// tests/media_input_test.cpp can run it against stand-ins for Loom. The
// includer declares Loom's types and functions first.

#ifndef GUFO_LOOM_MEDIA_INPUT_H
#define GUFO_LOOM_MEDIA_INPUT_H

static iree_status_t loom_text_embed_prepare_media_input(
    loom_serve_text_chat_t* chat, iree_host_size_t model_capacity,
    int32_t* tokens, size_t capacity, iree_allocator_t allocator,
    loom_serve_text_input_t* out_input, bool* out_has_input,
    iree_host_size_t* out_count) {
  loom_serve_text_input_prefix_t prefix = {0};
  iree_status_t status = loom_serve_text_input_prepare(
      chat, prefix, false, model_capacity, out_input, allocator);
  if (!iree_status_is_ok(status))
    return status;
  *out_count = out_input->count;
  if (tokens) {
    if (out_input->count > capacity) {
      loom_serve_text_input_deinitialize(out_input, allocator);
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "prompt exceeds the token buffer");
    }
    if (out_input->count > 0) {
      memcpy(tokens, out_input->tokens, out_input->count * sizeof(int32_t));
    }
  }
  *out_has_input = true;
  return status;
}

#endif  // GUFO_LOOM_MEDIA_INPUT_H
