# Cached random-read file handles

Additive: `platform::ReopenCachedRandomReadFile` (`src/platform/os/mapped_file.hpp`)
reopens a retained file for concurrent random reads through the OS cache.
`ReopenRandomReadFile` is unchanged. No existing declaration changes.

Migration: none.
