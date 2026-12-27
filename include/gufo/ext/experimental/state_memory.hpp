#pragma once

// Demand-mapped state memory: fixed-address regions backed by pooled 2 MiB
// pages as rows are written, the pages a checkpoint shares with the session
// that wrote them, pass scratch whose wide rows take memory only while a wide
// pass needs them, the free-memory reading every capacity decision uses, the
// memory of a session's declared state (gufo/ext/state.hpp), and what is
// process-wide and so shared by any code mapping device pages by hand: the
// address reservations, the translation flush and the count of memory caches
// can give back.
#include "src/runtime/hip/address_space.hpp"
#include "src/runtime/hip/remap_barrier_device.hpp"
#include "src/runtime/hip/scratch_arena.hpp"
#include "src/runtime/hip/session_state.hpp"
#include "src/runtime/hip/state_memory.hpp"
#include "src/runtime/hip/state_region.hpp"
#include "src/runtime/hip/state_shared_page.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/releasable.hpp"
#include "src/runtime/mem/remap_barrier.hpp"
#include "src/runtime/mem/shared_rows.hpp"
