# Extension api_version upper bound

Extension metadata (`schemas/extension.schema.json`, `cmake/GufoExtension.cmake`)
and registry releases (`src/ext/extension_manager`):
- `api_version` accepts an optional exclusive upper bound after the floor,
  `">= MAJOR.MINOR.REVISION, < MAJOR.MINOR.REVISION"`. The bound must be in the
  floor's `MAJOR.MINOR` series and above the floor.
- A host whose revision is at or above the bound refuses the manifest at
  configure time and skips the registry release.

Existing floor-only manifests are unchanged. Older hosts reject a bounded
`api_version` as malformed and skip the registry release.
