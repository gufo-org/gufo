// Tests for embed/loom_media_input.h: preparing a multimodal request must
// check the caller's token buffer capacity rather than the model's context
// capacity, and must release the prepared input when the buffer is too small.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

using iree_host_size_t = std::size_t;
enum iree_status_t {
  kOk,
  IREE_STATUS_OUT_OF_RANGE,
  kPrepareFailed,
};
iree_status_t iree_make_status(iree_status_t code, const char*) {
  return code;
}
bool iree_status_is_ok(iree_status_t status) {
  return status == kOk;
}

struct iree_allocator_t {
  int unused;
};
struct loom_serve_text_chat_t {
  std::vector<std::int32_t> tokens;
  iree_status_t status = kOk;
};
struct loom_serve_text_input_prefix_t {
  int unused;
};
struct loom_serve_text_input_t {
  const std::int32_t* tokens = nullptr;
  iree_host_size_t count = 0;
};

iree_host_size_t last_prepare_capacity = 0;
int deinit_count = 0;

iree_status_t loom_serve_text_input_prepare(loom_serve_text_chat_t* chat,
                                            loom_serve_text_input_prefix_t,
                                            bool, iree_host_size_t max_tokens,
                                            loom_serve_text_input_t* out_input,
                                            iree_allocator_t) {
  last_prepare_capacity = max_tokens;
  if (!iree_status_is_ok(chat->status))
    return chat->status;
  if (chat->tokens.size() > max_tokens)
    return IREE_STATUS_OUT_OF_RANGE;
  out_input->tokens = chat->tokens.data();
  out_input->count = chat->tokens.size();
  return kOk;
}

void loom_serve_text_input_deinitialize(loom_serve_text_input_t* input,
                                        iree_allocator_t) {
  ++deinit_count;
  input->tokens = nullptr;
  input->count = 0;
}

#include "../embed/loom_media_input.h"

int failures = 0;
#define CHECK(cond, what)                                       \
  do {                                                          \
    if (!(cond)) {                                              \
      std::cerr << "FAIL " << __LINE__ << ": " << what << "\n"; \
      ++failures;                                               \
    }                                                           \
  } while (0)

void RejectsSmallCallerBuffer() {
  loom_serve_text_chat_t chat;
  chat.tokens = {10, 11, 12, 13, 14, 15, 16, 17};
  loom_serve_text_input_t input{};
  bool has_input = false;
  iree_host_size_t count = 0;
  deinit_count = 0;
  last_prepare_capacity = 0;

  // Guard values past the 4-element caller buffer detect any out-of-bounds
  // copy when model_capacity exceeds the caller's capacity.
  constexpr std::int32_t kSentinel = -9999;
  std::vector<std::int32_t> buffer(12, kSentinel);
  const auto status = loom_text_embed_prepare_media_input(
      &chat, 1024, buffer.data(), 4, {0}, &input, &has_input, &count);

  CHECK(status == IREE_STATUS_OUT_OF_RANGE,
        "small buffer: expected OUT_OF_RANGE, got " << status);
  CHECK(last_prepare_capacity == 1024,
        "small buffer: prepare should receive model_capacity");
  CHECK(count == chat.tokens.size(),
        "small buffer: out_count should report required token count");
  CHECK(!has_input, "small buffer: has_input must remain false on error");
  CHECK(deinit_count == 1,
        "small buffer: prepared input must be released on error");
  for (std::size_t i = 0; i < buffer.size(); ++i) {
    CHECK(buffer[i] == kSentinel,
          "small buffer: element " << i << " was overwritten");
  }
}

void CopiesWhenBufferFits() {
  loom_serve_text_chat_t chat;
  chat.tokens = {20, 21, 22, 23, 24, 25, 26, 27};
  for (const std::size_t capacity : {std::size_t{8}, std::size_t{12}}) {
    loom_serve_text_input_t input{};
    bool has_input = false;
    iree_host_size_t count = 0;
    deinit_count = 0;

    constexpr std::int32_t kSentinel = -7777;
    std::vector<std::int32_t> buffer(16, kSentinel);
    const auto status = loom_text_embed_prepare_media_input(
        &chat, 1024, buffer.data(), capacity, {0}, &input, &has_input, &count);

    CHECK(status == kOk, "fits(" << capacity << "): expected ok");
    CHECK(count == chat.tokens.size(), "fits: out_count mismatch");
    CHECK(has_input, "fits: has_input should be true");
    CHECK(deinit_count == 0, "fits: input must stay owned");
    for (std::size_t i = 0; i < chat.tokens.size(); ++i) {
      CHECK(buffer[i] == chat.tokens[i], "fits: token " << i << " mismatch");
    }
    for (std::size_t i = chat.tokens.size(); i < buffer.size(); ++i) {
      CHECK(buffer[i] == kSentinel,
            "fits: guard element " << i << " overwritten");
    }
  }
}

void CountsWithoutTokenBuffer() {
  loom_serve_text_chat_t chat;
  chat.tokens = {30, 31, 32, 33, 34};
  loom_serve_text_input_t input{};
  bool has_input = false;
  iree_host_size_t count = 0;
  deinit_count = 0;

  const auto status = loom_text_embed_prepare_media_input(
      &chat, 1024, nullptr, 0, {0}, &input, &has_input, &count);

  CHECK(status == kOk, "count-only: expected ok");
  CHECK(count == chat.tokens.size(), "count-only: out_count mismatch");
  CHECK(has_input, "count-only: has_input should be true");
  CHECK(deinit_count == 0, "count-only: input must stay owned");
}

void PropagatesPrepareError() {
  loom_serve_text_chat_t chat;
  chat.tokens = {40, 41};
  chat.status = kPrepareFailed;
  loom_serve_text_input_t input{};
  bool has_input = false;
  iree_host_size_t count = 99;
  deinit_count = 0;

  std::vector<std::int32_t> buffer(4, -1);
  const auto status = loom_text_embed_prepare_media_input(
      &chat, 1024, buffer.data(), buffer.size(), {0}, &input, &has_input,
      &count);

  CHECK(status == kPrepareFailed, "prepare error: status not propagated");
  CHECK(!has_input, "prepare error: has_input should stay false");
  CHECK(deinit_count == 0, "prepare error: nothing to deinitialize");
  CHECK(buffer[0] == -1, "prepare error: buffer must not be touched");
}

}  // namespace

int main() {
  RejectsSmallCallerBuffer();
  CopiesWhenBufferFits();
  CountsWithoutTokenBuffer();
  PropagatesPrepareError();
  if (failures == 0)
    std::cout << "loom media input: ok\n";
  return failures == 0 ? 0 : 1;
}
