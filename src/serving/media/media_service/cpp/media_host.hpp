#ifndef GUFO_SERVING_MEDIA_MEDIA_HOST_HPP_
#define GUFO_SERVING_MEDIA_MEDIA_HOST_HPP_

#include <gufo/media_service.h>

#include "src/platform/os/watched_process.hpp"

namespace gufo::server {

/// What the jobs of every media model need: the lock of their directory, the
/// log, and FFmpeg. The calls that open a model are not set.
[[nodiscard]] GufoMediaHost MediaJobsHost();

/// GufoMediaHost::run_program with limits, which tests shorten.
int RunMediaProgram(const GufoMediaProgram* program, std::int32_t* status,
                    GufoServeWriteFn write, void* write_ctx,
                    GufoServeWriteFn set_error, void* error_ctx,
                    const platform::ProcessLimits& limits) noexcept;

}  // namespace gufo::server

#endif  // GUFO_SERVING_MEDIA_MEDIA_HOST_HPP_
