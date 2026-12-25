#pragma once

namespace gufo::ext {

/// Calls `observer` after each AnnounceNeed(), on the thread that loads the
/// model, which must not wait for anything. Null removes it.
void SetNeedObserver(void (*observer)() noexcept) noexcept;

}  // namespace gufo::ext
