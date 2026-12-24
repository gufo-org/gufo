// The wait for one request's images, apart from loom_text_embed.c so that
// tests/image_wait_test.cpp can run it against stand-ins for Loom. The includer
// declares Loom's functions and loom_text_embed_pause first.

#ifndef GUFO_LOOM_IMAGE_WAIT_H
#define GUFO_LOOM_IMAGE_WAIT_H

// Advances the projector and records in `failed` when it gives up. That is
// final in Loom: the failed device work stays with the image component, and
// every later advance reports success without progress.
static iree_status_t loom_text_embed_advance_images(
    loom_serve_text_media_projector_t* projector, bool* failed,
    bool* progress) {
  iree_status_t status =
      loom_serve_text_media_projector_advance(projector, 0, progress);
  if (!iree_status_is_ok(status))
    *failed = true;
  return status;
}

// Offers, seals and advances the projection window until every image of the
// request that ends after `consumed` has published its features.
static iree_status_t loom_text_embed_wait_for_images(
    loom_serve_text_media_projector_t* projector, bool* failed,
    loom_serve_text_media_request_t* media,
    const loom_serve_text_input_t* input, iree_host_size_t consumed,
    loom_service_finite_component_t* image) {
  if (*failed) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "image input is unavailable until Gufo restarts: "
                            "an earlier image failed on the device");
  }
  bool offered = false;
  for (;;) {
    iree_status_t status = loom_serve_text_media_request_take_status(media);
    if (!iree_status_is_ok(status))
      return status;
    // Binding rewrites the span fields that Loom's codec worker reads for its
    // memory forecast, so leave them alone until the worker is done.
    if (!loom_serve_text_media_projector_borrows(projector, media) &&
        loom_serve_text_media_request_bind(media, input, consumed)) {
      return status;
    }
    if (!offered) {
      offered = loom_serve_text_media_projector_offer(projector, media, 0);
      loom_serve_text_media_projector_start(projector);
    }
    bool progress = false;
    status = loom_text_embed_advance_images(projector, failed, &progress);
    loom_service_finite_component_advance(image, false);
    if (!iree_status_is_ok(status))
      return status;
    if (!progress)
      loom_text_embed_pause(100);
  }
}

// Lets started device work end before the projector is freed. Loom publishes
// features when it submits them, so the last request can be gone while the
// device's completion still points here. False when the work has not ended
// after ten seconds: the projector must then stay allocated. The limit is a
// time because a pause can return at once on Windows.
static bool loom_text_embed_stop_images(
    loom_serve_text_media_projector_t* projector,
    loom_service_finite_component_t* image) {
  const iree_time_t deadline = iree_time_now() + 10 * 1000000000ll;
  while (loom_serve_text_media_projector_is_pending(projector)) {
    if (iree_time_now() >= deadline)
      return false;
    bool progress = false;
    iree_status_ignore(loom_serve_text_media_projector_advance(
        projector, LOOM_RUNTIME_SERVICE_FLAG_STOPPING, &progress));
    loom_service_finite_component_advance(image, false);
    if (!progress)
      loom_text_embed_pause(100);
  }
  return true;
}

#endif  // GUFO_LOOM_IMAGE_WAIT_H
