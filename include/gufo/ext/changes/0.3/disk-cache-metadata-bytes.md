# Disk checkpoint metadata index size option

Add `TextRunnerDiskCacheOptions::metadata_capacity_bytes`
(`src/ext/text.hpp`): RAM the disk checkpoint metadata index may hold; 0
keeps the allowance derived from the RAM-cache budget
(`cache::DiskMetadataAllowance`). Served through
`InferenceBackend::load` (`disk_cache_metadata_bytes`, appended parameter)
from the new `gufo serve llm --cache-disk-metadata-bytes` option. The field
is appended last, so the earlier fields keep their layout; extensions
rebuild to pick up the added revision.
