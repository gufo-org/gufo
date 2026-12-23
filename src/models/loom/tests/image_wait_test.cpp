// Tests for embed/loom_image_wait.h: the wait for a request's images must not
// rewrite the request while Loom's codec worker reads it. Loom is replaced by
// the stand-ins below, whose "worker" is a count of turns: no threads, no
// timing, no GPU.
#include <cstddef>
#include <initializer_list>
#include <iostream>
#include <utility>

namespace {

using iree_host_size_t = std::size_t;
enum iree_status_t {
  kOk,
  kDecodeFailed,
  kDeviceFailed,
  IREE_STATUS_FAILED_PRECONDITION,
  kNoProgress
};
iree_status_t iree_make_status(iree_status_t code, const char*) {
  return code;
}
bool iree_status_is_ok(iree_status_t status) {
  return status == kOk;
}
void iree_status_ignore(iree_status_t) {}
using iree_time_t = long long;
iree_time_t now = 0;  // nanoseconds, moved by the pauses alone
iree_time_t iree_time_now() {
  return now;
}
constexpr int LOOM_RUNTIME_SERVICE_FLAG_STOPPING = 1;

struct loom_serve_text_input_t {
  iree_host_size_t images = 0;
};
struct loom_service_finite_component_t {};

struct loom_serve_text_media_request_t {
  iree_host_size_t published = 0;
  bool bound = false;
  iree_status_t status = kOk;
};

struct loom_serve_text_media_projector_t {
  iree_host_size_t window = 2;  // images decoded together
  iree_host_size_t selected = 0;
  int worker_turns = 0;  // turns until the worker returns the request
  bool fail = false;
  bool device_fails = false;
  int turns = 0;
  int windows = 0;
};

// What the wait did, counted per case.
int binds_while_borrowed = 0;
int offers_unbound = 0;
int binds = 0;
const loom_serve_text_media_projector_t* active = nullptr;

iree_status_t loom_serve_text_media_request_take_status(
    loom_serve_text_media_request_t* request) {
  return std::exchange(request->status, kOk);
}

bool loom_serve_text_media_projector_borrows(
    const loom_serve_text_media_projector_t* projector,
    const loom_serve_text_media_request_t*) {
  return projector->worker_turns > 0;
}

bool loom_serve_text_media_projector_is_pending(
    const loom_serve_text_media_projector_t* projector) {
  return projector->worker_turns > 0;
}

bool loom_serve_text_media_request_bind(
    loom_serve_text_media_request_t* request,
    const loom_serve_text_input_t* input, iree_host_size_t consumed) {
  ++binds;
  if (active->worker_turns > 0)
    ++binds_while_borrowed;
  request->bound = true;
  return request->published >= input->images - consumed;
}

bool loom_serve_text_media_projector_offer(
    loom_serve_text_media_projector_t* projector,
    loom_serve_text_media_request_t* request, int) {
  if (projector->worker_turns > 0)
    return false;
  if (!request->bound)
    ++offers_unbound;
  projector->selected = projector->window;
  return false;  // more images may follow, as when a window is full
}

bool loom_serve_text_media_projector_start(
    loom_serve_text_media_projector_t* projector) {
  if (projector->worker_turns > 0 || !projector->selected)
    return false;
  projector->worker_turns = 3;
  ++projector->windows;
  return true;
}

loom_serve_text_media_request_t* current = nullptr;

iree_status_t loom_serve_text_media_projector_advance(
    loom_serve_text_media_projector_t* projector, int, bool* progress) {
  if (++projector->turns > 100)
    return kNoProgress;
  if (projector->worker_turns == 0 || --projector->worker_turns > 0)
    return kOk;
  if (projector->device_fails) {
    // Final, as in Loom: from now on it neither reports nor does anything.
    projector->window = 0;
    return kDeviceFailed;
  }
  *progress = true;
  if (projector->fail) {
    current->status = kDecodeFailed;
  } else {
    current->published += projector->selected;
  }
  projector->selected = 0;
  return kOk;
}

bool loom_service_finite_component_advance(loom_service_finite_component_t*,
                                           bool) {
  return false;
}
void loom_text_embed_pause(unsigned microseconds) {
  now += microseconds * 1000ll;
}

#include "../embed/loom_image_wait.h"

int failures = 0;
#define CHECK(cond, what)                                       \
  do {                                                          \
    if (!(cond)) {                                              \
      std::cerr << "FAIL " << __LINE__ << ": " << what << "\n"; \
      ++failures;                                               \
    }                                                           \
  } while (0)

void Wait(const char* name, iree_host_size_t images, iree_host_size_t consumed,
          bool fail, iree_status_t expected, int windows) {
  loom_serve_text_media_projector_t projector;
  projector.fail = fail;
  loom_serve_text_media_request_t request;
  bool failed = false;
  loom_service_finite_component_t component;
  const loom_serve_text_input_t input{images};
  active = &projector;
  current = &request;
  binds = binds_while_borrowed = offers_unbound = 0;
  const auto status = loom_text_embed_wait_for_images(
      &projector, &failed, &request, &input, consumed, &component);
  active = nullptr;
  current = nullptr;
  CHECK(status == expected, name << ": status " << status);
  CHECK(!failed, name << ": later images would be refused");
  CHECK(projector.windows == windows,
        name << ": " << projector.windows << " windows");
  CHECK(binds > 0 && offers_unbound == 0, name << ": offered before bound");
  CHECK(binds_while_borrowed == 0, name << ": request rewritten "
                                        << binds_while_borrowed
                                        << " times while the worker reads it");
}

void WaitAfterDeviceFailure() {
  loom_serve_text_media_projector_t projector;
  projector.device_fails = true;
  bool failed = false;
  loom_service_finite_component_t component;
  const loom_serve_text_input_t input{1};
  active = &projector;
  for (const auto expected : {kDeviceFailed, IREE_STATUS_FAILED_PRECONDITION,
                              IREE_STATUS_FAILED_PRECONDITION}) {
    loom_serve_text_media_request_t request;
    const auto status = loom_text_embed_wait_for_images(
        &projector, &failed, &request, &input, 0, &component);
    CHECK(status == expected, "after a device failure: status " << status);
  }
  active = nullptr;
}

void StopWithWorkLeft(const char* name, bool device_fails) {
  loom_serve_text_media_projector_t projector;
  projector.device_fails = device_fails;
  projector.worker_turns = 3;
  loom_serve_text_media_request_t request;
  loom_service_finite_component_t component;
  current = &request;
  const bool stopped = loom_text_embed_stop_images(&projector, &component);
  current = nullptr;
  CHECK(stopped, name << ": reported as still working");
  CHECK(projector.worker_turns == 0, name << ": freed with work left");
  CHECK(projector.turns == 3, name << ": " << projector.turns << " turns");
}

void StopWithStuckWork() {
  loom_serve_text_media_projector_t projector;
  projector.worker_turns = 1000;  // more than the stand-in's turns
  loom_service_finite_component_t component;
  const iree_time_t start = now;
  CHECK(!loom_text_embed_stop_images(&projector, &component),
        "stuck work: reported as ended");
  CHECK(now - start == 10'000'000'000,
        "stuck work: gave up after " << (now - start) << " ns");
}

}  // namespace

int main() {
  Wait("one image", 1, 0, false, kOk, 1);
  Wait("more images than one window", 5, 0, false, kOk, 3);
  Wait("a retained first image", 3, 1, false, kOk, 1);
  Wait("every image retained", 2, 2, false, kOk, 0);
  Wait("an image that cannot be decoded", 1, 0, true, kDecodeFailed, 1);
  WaitAfterDeviceFailure();
  StopWithWorkLeft("stopped during an image", false);
  StopWithWorkLeft("stopped during an image that fails", true);
  StopWithStuckWork();
  if (failures == 0)
    std::cout << "loom image wait: ok\n";
  return failures == 0 ? 0 : 1;
}
