// See fake_embed.hpp. Implements the loom_text_embed.h functions the runner
// uses.
#include "fake_embed.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string_view>

#include "loom_text_embed.h"

namespace fake {
State& state() {
  static State instance;
  return instance;
}
void reset() {
  state() = State{};
}
int Argmax(const float* row) {
  int best = 0;
  for (int i = 1; i < kVocabulary; ++i)
    if (row[i] > row[best])
      best = i;
  return best;
}
}  // namespace fake

struct loom_text_embed_t {
  std::uint32_t draft_depth{0};
  struct Row {
    std::uint64_t extent{0};
    std::uint64_t position{0};
    int pending{0};
    bool has_pending{false};
    bool flag{false};
    bool valid{false};
    std::vector<float> logits;
    bool eos{false};
    // Its checkpoint image: bytes that follow from the tokens it consumed.
    std::vector<std::uint8_t> image;
  };
  std::vector<Row> rows;
  bool logits{false};
  char error[256]{};
};
struct loom_text_embed_request_t {
  loom_text_embed_t* embed{nullptr};
  std::string body;
  bool logits{false};
  // The output reader's response so far and the bytes it released.
  std::string response;
  std::size_t released{0};
};
struct loom_text_embed_decoder_t {};
// A checkpoint created to load an image into.
struct loom_text_embed_checkpoint_t {
  std::vector<std::uint8_t> image;
  loom_text_embed_checkpoint_info_t info{};
};

namespace {
void Select(loom_text_embed_t* e, std::uint32_t r, int last) {
  auto& row = e->rows[r];
  std::vector<float> out(fake::kWidth, -3e38F);
  fake::state().script(last, static_cast<int>(row.position), out.data());
  for (int i = fake::kVocabulary; i < fake::kWidth; ++i)
    out[i] = -3e38F;
  row.pending = fake::Argmax(out.data());
  row.eos = row.pending == fake::kEos;
  row.has_pending = true;
  if (row.flag) {
    row.logits = out;
    row.valid = true;
  } else {
    row.valid = false;
  }
}
std::size_t ImagePages(std::uint64_t position) {
  const auto block = fake::state().image_block;
  return block ? (position + block - 1) / block : 0;
}
std::size_t ImageBytes(std::uint64_t position) {
  return fake::state().image_fixed +
         ImagePages(position) * fake::state().image_page;
}
// Copies between an image and the caller's buffer, or refuses bytes past it.
bool CopyImage(std::vector<std::uint8_t>& image, std::uint64_t offset,
               std::uint8_t* bytes, std::size_t size, bool write) {
  if (offset > image.size() || size > image.size() - offset)
    return false;
  auto& largest = fake::state().largest_image_copy;
  largest = std::max(largest, size);
  if (write)
    std::memcpy(image.data() + offset, bytes, size);
  else
    std::memcpy(bytes, image.data() + offset, size);
  return true;
}
int Fail(loom_text_embed_t* e, const char* text) {
  std::snprintf(e->error, sizeof(e->error), "%s", text);
  return 2;
}
std::string Render(const std::string& body) {
  const auto& st = fake::state();
  if (body.find("Q7shared9") != std::string::npos)
    return "BODY:" + body;  // every message shapes the rendering
  if (body.find("Q7reasoning9") != std::string::npos)
    return "<|a|>Q7reasoning9" + st.reasoning_close + "Q7answer9";
  if (body.find("Q7copy9") != std::string::npos)
    return "<doc>" + st.copy_text + "</doc>";
  if (body.find("qprobe") != std::string::npos)
    return "<tools>qprobe</tools>" + st.tool_call_text;
  return "PROMPT:" + body.substr(0, 8);
}
}  // namespace

extern "C" {
int loom_text_embed_open_ex(const loom_text_embed_options_ex_t* o,
                            loom_text_embed_t** out, char* error,
                            size_t error_size) {
  const std::uint32_t rows = o->base.rows ? o->base.rows : 4;
  const std::uint32_t spans = std::max(rows, o->span_capacity);
  fake::state().opened_spans = spans;
  ++fake::state().opens;
  if (o->undrafted && !fake::state().undrafted_error.empty()) {
    std::snprintf(error, error_size, "%s",
                  fake::state().undrafted_error.c_str());
    return 2;
  }
  if (spans < fake::state().reject_spans_below) {
    std::snprintf(error, error_size,
                  "compilation.c:70: INVALID_ARGUMENT; head.loom:1:1: "
                  "TARGET/034: target rejected 'cfg.cond_br'");
    return 2;
  }
  auto* e = new loom_text_embed_t;
  e->rows.resize(rows);
  e->logits = o->logits != 0 && fake::state().declares_logits;
  e->draft_depth = o->undrafted ? 0 : fake::state().draft_depth;
  fake::state().opened_undrafted = o->undrafted != 0;
  *out = e;
  return 0;
}
int loom_text_embed_open(const loom_text_embed_options_t* o,
                         loom_text_embed_t** out, char* err, size_t n) {
  loom_text_embed_options_ex_t ex{sizeof(ex), *o, 0};
  return loom_text_embed_open_ex(&ex, out, err, n);
}
void loom_text_embed_close(loom_text_embed_t* e) {
  delete e;
}
const char* loom_text_embed_error(const loom_text_embed_t* e) {
  return e->error;
}
void loom_text_embed_info(const loom_text_embed_t* e,
                          loom_text_embed_info_t* i) {
  std::memset(i, 0, sizeof(*i));
  std::snprintf(i->model_id, sizeof(i->model_id), "fake");
  i->context_capacity = 4096;
  i->prefill_capacity = 64;
  i->rows = static_cast<std::uint32_t>(e->rows.size());
  i->max_epoch_spans = i->rows;
  i->draft_depth = e->draft_depth;
}
void loom_text_embed_logits_info(const loom_text_embed_t* e,
                                 loom_text_embed_logits_info_t* i) {
  std::memset(i, 0, sizeof(*i));
  i->supported = fake::state().declares_logits;
  i->enabled = e->logits;
  i->width = e->logits ? fake::kWidth : 0;
  i->max_rows = static_cast<std::uint32_t>(e->rows.size());
}
int loom_text_embed_chat_prepare(loom_text_embed_t* e, const char* body,
                                 size_t n, int32_t* tokens, size_t capacity,
                                 size_t* out_count,
                                 loom_text_embed_request_t** out_request) {
  {
    // Renders run beside each other.
    static std::mutex rendering;
    std::lock_guard lock(rendering);
    fake::state().chat_body.assign(body, n);
  }
  const std::string text = Render(std::string(body, n));
  if (tokens) {
    for (size_t i = 0; i < text.size() && i < capacity; ++i)
      tokens[i] = static_cast<unsigned char>(text[i]);
  }
  *out_count = tokens ? text.size() : 0;
  if (out_request) {
    auto* r = new loom_text_embed_request_t;
    r->embed = e;
    r->body.assign(body, n);
    r->logits = r->body.find("\"logits\":true") != std::string::npos ||
                r->body.find("\"logits\": true") != std::string::npos;
    *out_request = r;
  }
  return 0;
}
void loom_text_embed_request_free(loom_text_embed_request_t* r) {
  delete r;
}
size_t loom_text_embed_request_media(const loom_text_embed_request_t*,
                                     uint32_t* offsets, uint32_t* counts,
                                     size_t capacity) {
  const auto& media = fake::state().media;
  for (size_t i = 0; i < media.size() && i < capacity; ++i) {
    offsets[i] = media[i].first;
    counts[i] = media[i].second;
  }
  return media.size();
}
int loom_text_embed_project_from(loom_text_embed_request_t*, size_t consumed) {
  fake::state().projected_from.push_back(consumed);
  return 0;
}
int loom_text_embed_row_prefill_request(loom_text_embed_t* e, uint32_t row,
                                        loom_text_embed_request_t* r,
                                        size_t offset, size_t count,
                                        int select) {
  fake::state().request_selects.push_back(select != 0);
  const std::string text = Render(r->body);
  if (offset + count > text.size())
    return 2;
  if (const auto block = fake::state().request_block; block && offset) {
    const std::size_t end = (offset + count) / block * block;
    if (end > offset)
      count = end - offset;
  }
  std::vector<int32_t> tokens;
  for (const char c : text.substr(offset, count))
    tokens.push_back(static_cast<unsigned char>(c));
  return loom_text_embed_row_prefill(e, row, tokens.data(), tokens.size());
}
// Text passes through. With withhold_calls, as a package's reader: tool
// syntax from the call marker on is withheld, and so is a tail that may still
// become the marker.
int loom_text_embed_output_feed(loom_text_embed_request_t* r, const char* text,
                                size_t n, int final, char* out, size_t capacity,
                                size_t* out_size) {
  const std::string_view kMarker = fake::state().call_marker;
  if (!fake::state().withhold_calls) {
    *out_size = std::min(n, capacity);
    std::copy_n(text, *out_size, out);
    return 0;
  }
  r->response.append(text, n);
  const std::string_view response = r->response;
  std::size_t settled = std::min(response.find(kMarker), response.size());
  if (settled == response.size() && !final) {
    for (std::size_t k = std::min(kMarker.size() - 1, response.size()); k > 0;
         --k) {
      if (response.ends_with(kMarker.substr(0, k))) {
        settled -= k;
        break;
      }
    }
  }
  settled = std::max(settled, r->released);
  *out_size = std::min(settled - r->released, capacity);
  std::memcpy(out, response.data() + r->released, *out_size);
  r->released += *out_size;
  return 0;
}
int loom_text_embed_output_close(loom_text_embed_request_t*, char*, size_t,
                                 size_t* out_size) {
  *out_size = 0;
  return 0;
}
// The scripted parse: tools_json as the calls, or tools_error as the
// package's parser rejecting the withheld text. Size queries as the library's.
int loom_text_embed_output_tools(loom_text_embed_request_t* r, int, char* json,
                                 size_t capacity, size_t* out_size) {
  const auto& st = fake::state();
  *out_size = 0;
  if (!st.tools_error.empty())
    return Fail(r->embed, st.tools_error.c_str());
  *out_size = st.tools_json.size();
  if (st.tools_json.size() <= capacity)
    std::memcpy(json, st.tools_json.data(), st.tools_json.size());
  return 0;
}
int loom_text_embed_output_withheld(loom_text_embed_request_t* r, char* out,
                                    size_t capacity, size_t* out_size) {
  const std::string_view withheld =
      std::string_view(r->response).substr(r->released);
  *out_size = withheld.size();
  if (out && withheld.size() <= capacity)
    std::memcpy(out, withheld.data(), withheld.size());
  return 0;
}
int loom_text_embed_tokenize(loom_text_embed_t*, const char* text, size_t n,
                             int, int32_t* tokens, size_t capacity,
                             size_t* out) {
  *out = n;
  if (tokens)
    for (size_t i = 0; i < n && i < capacity; ++i)
      tokens[i] = static_cast<unsigned char>(text[i]);
  return 0;
}
int loom_text_embed_detokenize(loom_text_embed_t*, const int32_t* tokens,
                               size_t count, char* text, size_t capacity,
                               size_t* out_size) {
  std::string s;
  for (size_t i = 0; i < count; ++i)
    if (tokens[i] >= 0 && tokens[i] < fake::kBytes)
      s += static_cast<char>(tokens[i]);
  *out_size = s.size();
  if (text) {
    if (s.size() > capacity)
      return 2;
    std::memcpy(text, s.data(), s.size());
  }
  return 0;
}
int32_t loom_text_embed_vocabulary_size(loom_text_embed_t*) {
  return fake::kVocabulary;
}
int loom_text_embed_decoder_open(loom_text_embed_t*,
                                 loom_text_embed_decoder_t** d) {
  *d = new loom_text_embed_decoder_t;
  return 0;
}
int loom_text_embed_decoder_feed(loom_text_embed_decoder_t*,
                                 const int32_t* tokens, size_t count,
                                 char* text, size_t capacity,
                                 size_t* out_size) {
  size_t n = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto& controls = fake::state().controls;
    if (const auto it = controls.find(tokens[i]); it != controls.end())
      n += it->second.copy(text + n, capacity - n);
    else if (tokens[i] >= 0 && tokens[i] < fake::kBytes && n < capacity)
      text[n++] = static_cast<char>(tokens[i]);
  }
  *out_size = n;
  return 0;
}
int loom_text_embed_decoder_reset(loom_text_embed_decoder_t*) {
  return 0;
}
void loom_text_embed_decoder_free(loom_text_embed_decoder_t* d) {
  delete d;
}

int loom_text_embed_row_begin(loom_text_embed_t* e, uint32_t row,
                              const loom_text_embed_request_t* request,
                              uint64_t extent, int fresh) {
  auto& r = e->rows[row];
  r.extent = extent;
  if (fresh) {
    r.position = 0;
    r.has_pending = false;
    r.valid = false;
  }
  if (request) {
    if (request->logits && !e->logits)
      return Fail(e, "no logits");
    r.flag = request->logits;
  }
  return 0;
}
int loom_text_embed_row_extend(loom_text_embed_t* e, uint32_t row,
                               uint64_t extent) {
  e->rows[row].extent = extent;
  return 0;
}
uint64_t loom_text_embed_row_extent(loom_text_embed_t* e, uint32_t row) {
  return e->rows[row].extent;
}
int loom_text_embed_row_bind(loom_text_embed_t* e, uint32_t row,
                             const loom_text_embed_request_t* request) {
  auto& r = e->rows[row];
  if (request->logits && !e->logits)
    return Fail(e, "no logits");
  if (r.flag != request->logits)
    r.valid = false;
  r.flag = request->logits;
  fake::state().bound_body = request->body;
  return 0;
}
void loom_text_embed_row_end(loom_text_embed_t* e, uint32_t row) {
  e->rows[row].extent = 0;
  e->rows[row].flag = false;
  e->rows[row].valid = false;
}
int loom_text_embed_row_reset(loom_text_embed_t* e, uint32_t row) {
  e->rows[row] = loom_text_embed_t::Row{};
  return 0;
}
int loom_text_embed_row_prefill(loom_text_embed_t* e, uint32_t row,
                                const int32_t* tokens, size_t count) {
  auto& r = e->rows[row];
  r.position += count;
  if (fake::state().image_block) {
    r.image.resize(ImageBytes(r.position));
    for (std::size_t i = 0; i < r.image.size(); ++i)
      r.image[i] = static_cast<std::uint8_t>(tokens[i % count] * 7 + i * 31);
  }
  Select(e, row, tokens[count - 1]);
  fake::Epoch epoch;
  epoch.rows = {row};
  epoch.tokens = {tokens[count - 1]};
  epoch.exported = {r.valid};
  epoch.prefill = true;
  fake::state().epochs.push_back(epoch);
  return 0;
}
int loom_text_embed_row_decode(loom_text_embed_t* e, uint32_t row) {
  if (!fake::state().decode_error.empty())
    return Fail(e, fake::state().decode_error.c_str());
  if (fake::state().on_decode)
    fake::state().on_decode();
  const int token = e->rows[row].pending;
  const std::uint32_t rows[1] = {row};
  const int32_t tokens[1] = {token};
  e->rows[row].position += 1;
  Select(e, row, token);
  fake::Epoch epoch;
  epoch.rows = {rows[0]};
  epoch.tokens = {tokens[0]};
  epoch.exported = {e->rows[row].valid};
  fake::state().epochs.push_back(epoch);
  return 0;
}
int32_t loom_text_embed_row_token(loom_text_embed_t* e, uint32_t row) {
  return e->rows[row].pending;
}
int loom_text_embed_row_is_eos(loom_text_embed_t* e, uint32_t row) {
  return e->rows[row].eos;
}
uint64_t loom_text_embed_row_position(loom_text_embed_t* e, uint32_t row) {
  return e->rows[row].position;
}
int loom_text_embed_decode_batch(loom_text_embed_t* e, const uint32_t* rows,
                                 size_t count) {
  if (count == 1)
    return loom_text_embed_row_decode(e, rows[0]);
  fake::Epoch epoch;
  for (size_t i = 0; i < count; ++i) {
    auto& r = e->rows[rows[i]];
    const int token = r.pending;
    r.position += 1;
    Select(e, rows[i], token);
    epoch.rows.push_back(rows[i]);
    epoch.tokens.push_back(token);
    epoch.exported.push_back(r.valid);
  }
  fake::state().epochs.push_back(epoch);
  return 0;
}
int loom_text_embed_decode_batch_tokens(loom_text_embed_t* e,
                                        const uint32_t* rows, size_t count,
                                        const int32_t* tokens) {
  if (!fake::state().decode_error.empty())
    return Fail(e, fake::state().decode_error.c_str());
  fake::Epoch epoch;
  epoch.host_tokens = true;
  for (size_t i = 0; i < count; ++i) {
    auto& r = e->rows[rows[i]];
    r.position += 1;
    Select(e, rows[i], tokens[i]);
    epoch.rows.push_back(rows[i]);
    epoch.tokens.push_back(tokens[i]);
    epoch.exported.push_back(r.valid);
  }
  fake::state().epochs.push_back(epoch);
  return 0;
}
// A drafter that never gets a draft accepted: each row consumes its pending
// token and emits only the next selection, as one recorded epoch.
int loom_text_embed_verify_batch(loom_text_embed_t* e, const uint32_t* rows,
                                 size_t count, const uint32_t* limits,
                                 int32_t* tokens, uint32_t* counts,
                                 uint32_t* consumed) {
  return loom_text_embed_verify_batch_drafts(e, rows, count, limits, nullptr,
                                             nullptr, tokens, counts, consumed);
}
uint32_t loom_text_embed_row_proposals(const loom_text_embed_t*, uint32_t) {
  return fake::state().proposals;
}
// The fake drafter proposes nothing the model keeps, or `own_accepts` tokens
// it keeps; copied proposals are verified greedily against the scripted model,
// as on device.
int loom_text_embed_verify_batch_drafts(
    loom_text_embed_t* e, const uint32_t* rows, size_t count,
    const uint32_t* limits, const int32_t* drafts, const uint32_t* draft_counts,
    int32_t* tokens, uint32_t* counts, uint32_t* consumed) {
  if (fake::state().draft_depth == 0)
    return Fail(e, "no drafting");
  fake::Epoch epoch;
  for (size_t i = 0; i < count; ++i) {
    auto& r = e->rows[rows[i]];
    const uint32_t proposed =
        draft_counts && limits[i]
            ? std::min(
                  {draft_counts[i], fake::state().draft_depth, limits[i] - 1})
            : 0;
    const uint32_t own =
        proposed == 0 && limits[i]
            ? std::min({fake::state().own_accepts, fake::state().draft_depth,
                        limits[i] - 1})
            : 0;
    uint32_t n = 0;
    for (;;) {
      const int token = r.pending;
      r.position += 1;
      Select(e, rows[i], token);
      epoch.rows.push_back(rows[i]);
      epoch.tokens.push_back(token);
      epoch.exported.push_back(r.valid);
      tokens[16 * i + n] = r.pending;
      ++n;
      if (n <= own)
        continue;
      if (n > proposed || r.pending != drafts[16 * i + n - 1])
        break;
    }
    counts[i] = n;
    consumed[i] = n;
  }
  fake::state().epochs.push_back(epoch);
  return 0;
}
int loom_text_embed_row_logits(loom_text_embed_t* e, uint32_t row, float* out,
                               size_t capacity, size_t* out_count) {
  *out_count = 0;
  auto& r = e->rows[row];
  if (!r.flag || !r.valid)
    return Fail(e, "row has no logits");
  if (capacity < fake::kWidth)
    return Fail(e, "capacity");
  std::memcpy(out, r.logits.data(), sizeof(float) * fake::kWidth);
  *out_count = fake::kWidth;
  return 0;
}
int loom_text_embed_request_logits(const loom_text_embed_request_t* r) {
  return r->logits;
}
int loom_text_embed_row_is_logit(loom_text_embed_t* e, uint32_t row) {
  return e->rows[row].flag;
}
int loom_text_embed_is_stop_token(const loom_text_embed_t*, int32_t token) {
  return token == fake::kEos;
}
void loom_text_embed_memory(const loom_text_embed_t*,
                            loom_text_embed_memory_t* memory) {
  *memory = {};
}
int loom_text_embed_query_gpu(loom_text_embed_gpu_t* gpu, char*, size_t) {
  *gpu = {};
  std::snprintf(gpu->target, sizeof(gpu->target), "gfx1151");
  return 0;
}
int loom_text_embed_row_pin(loom_text_embed_t*, uint32_t,
                            loom_text_embed_checkpoint_t** checkpoint) {
  if (!fake::state().pinnable)
    return 1;
  *checkpoint = reinterpret_cast<loom_text_embed_checkpoint_t*>(
      std::uintptr_t{0x10} + fake::state().pins++);
  return 0;
}
int loom_text_embed_row_restore(loom_text_embed_t* e, uint32_t row,
                                const loom_text_embed_checkpoint_t* c,
                                int* restored) {
  if (!fake::state().images.contains(c))
    return 1;
  auto& r = e->rows[row];
  if (r.extent != 0)
    return Fail(e, "FAILED_PRECONDITION; the row is reserved");
  r = {};
  r.position = c->info.position;
  r.pending = c->info.token;
  r.has_pending = c->info.has_prediction != 0;
  r.image = c->image;
  *restored = 1;
  return 0;
}
void loom_text_embed_checkpoint_release(loom_text_embed_t*,
                                        loom_text_embed_checkpoint_t* c) {
  fake::state().released.push_back(c);
  if (fake::state().images.erase(c) != 0)
    delete c;
}
void loom_text_embed_image_layout(loom_text_embed_t*,
                                  loom_text_embed_image_layout_t* l) {
  const auto& s = fake::state();
  *l = {.block_size = s.image_block,
        .fixed_bytes = s.image_fixed,
        .page_bytes = s.image_page,
        .supported = s.image_block != 0};
}
void loom_text_embed_row_image_info(loom_text_embed_t* e, uint32_t row,
                                    loom_text_embed_checkpoint_info_t* info) {
  const auto& r = e->rows[row];
  *info = {.position = static_cast<std::uint32_t>(r.position),
           .source_position = static_cast<std::uint32_t>(r.position),
           .token = r.pending,
           .has_prediction = r.has_pending};
}
int loom_text_embed_row_image_read(loom_text_embed_t* e, uint32_t row,
                                   uint64_t offset, uint8_t* bytes,
                                   size_t size) {
  return CopyImage(e->rows[row].image, offset, bytes, size, false)
             ? 0
             : Fail(e, "OUT_OF_RANGE; image bytes");
}
int loom_text_embed_checkpoint_create(loom_text_embed_t* e, uint32_t position,
                                      loom_text_embed_checkpoint_t** out) {
  std::size_t pages = ImagePages(position);
  for (const auto& row : e->rows)
    pages += ImagePages(row.position);
  if (pages > fake::state().pool_pages)
    return 1;
  *out = new loom_text_embed_checkpoint_t{
      .image = std::vector<std::uint8_t>(ImageBytes(position), 0xEE)};
  fake::state().images.insert(*out);
  return 0;
}
int loom_text_embed_checkpoint_write(loom_text_embed_t* e,
                                     loom_text_embed_checkpoint_t* c,
                                     uint64_t offset, const uint8_t* bytes,
                                     size_t size) {
  return CopyImage(c->image, offset, const_cast<std::uint8_t*>(bytes), size,
                   true)
             ? 0
             : Fail(e, "OUT_OF_RANGE; image bytes");
}
int loom_text_embed_checkpoint_finish(
    loom_text_embed_t* e, loom_text_embed_checkpoint_t* c,
    const loom_text_embed_checkpoint_info_t* info) {
  if (ImageBytes(info->position) > c->image.size())
    return Fail(e, "INVALID_ARGUMENT; position");
  c->image.resize(ImageBytes(info->position));
  c->info = *info;
  return 0;
}
}  // extern "C"
