#pragma once

#include "gufo/cli.h"

namespace gufo::cli {
// Lists the generated registry without loading models or probing HIP; the
// Rust dispatcher writes the report (src/cli/src/diagnose/extensions.rs).
void ListExtensions(void* context, GufoCliExtensionListingFn result) noexcept;
}  // namespace gufo::cli
