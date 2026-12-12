# Component cache backing capacity

Additive: `cache::ComponentCacheResources` (`src/runtime/cache/component_resources.hpp`)
gains the optional `surrendered_backing_bytes` and `backing_capacity_bytes`
hooks. The first returns the part of the committed payload backing given back
to the host under memory pressure and not committed again yet; the second the
payload capacity the backing can grow to. Serving logs both, beside
`committed_backing_bytes` and `backing_limit`, when a capture is refused below
the RAM budget. Providers that leave them empty log zero and keep their
behaviour; no rebuild changes are required.
