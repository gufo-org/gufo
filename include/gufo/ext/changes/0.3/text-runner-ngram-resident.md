# Text runner n-gram residency option

`ext::TextRunnerOptions` (`include/gufo/ext/text.hpp`) gains `ngram_resident`:
when set, a provider loads the model's n-gram table (the PLE table of
Flash-Next) fully into host memory at load time instead of reading its rows
from disk on demand. Additive and defaulting to `false`, so existing runners
keep their behavior; providers without an n-gram table ignore it. Providers
rebuild against the updated header; no binary compatibility is promised.