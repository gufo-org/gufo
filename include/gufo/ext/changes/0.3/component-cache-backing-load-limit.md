# Component cache load-time backing limit

Component cache resources (`src/runtime/cache/component_resources.hpp`):
- `ComponentCacheResources::backing_load_limit` is an optional callback that
  names the reserve that stopped the backing from growing while the cache
  loaded (`"host_reserve"`, `"host_free_floor"`, `"own_share"`,
  `"device_heap_reserve"`), or returns null. Unlike `backing_limit`, it keeps
  its value after serving starts. The cache names it in its
  `event=backing_deferred` warning when the backing committed less than its
  prepared reserve at load.
- `backing_limit` may also return `"host_free_floor"`.

Resources that leave `backing_load_limit` empty keep compiling and behave as
before; the warning then falls back to `backing_limit`. They must be rebuilt
against the new header.
