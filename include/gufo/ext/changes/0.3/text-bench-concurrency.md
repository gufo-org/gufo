# Text bench concurrency capability

Text (`src/ext/text.hpp`): `TextProvider::bench_concurrency` declares that the
provider's `bench_driver` measures simultaneous requests, values above 1 in
`TextBenchOptions::concurrency`.

`gufo bench` now refuses `--concurrency` above 1, before loading weights, when
the run would use a driver whose provider does not declare it, or the shared
runner benchmark (providers without a driver, model directories and LoRA
runs). Before, these ran single-request and ignored the option.

Migration: a provider whose bench driver measures concurrent requests sets
`bench_concurrency = true`; it is appended after the existing members, so
positional and designated initialization keep compiling after rebuilding. A
driver that does not set it always receives `concurrency` `{1}` or a list of
ones.
