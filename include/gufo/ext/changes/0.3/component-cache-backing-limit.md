# Component cache backing limit

Additive: `cache::ComponentCacheResources` (`src/runtime/cache/component_resources.hpp`)
gains the optional `backing_limit` hook, which returns the reserve that stops
the provider's payload backing from growing now (`"host_reserve"`,
`"own_share"`, `"device_heap_reserve"`) or null. Serving reads it, together
with `committed_backing_bytes`, when a capture is refused below the RAM budget.
Providers that leave it empty keep their behaviour; no rebuild changes are
required.
