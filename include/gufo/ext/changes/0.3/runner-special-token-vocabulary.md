# Runners publish their special-token vocabulary

`TextModelRunner` (`src/ext/text.hpp`) gained `SpecialTokenVocabulary()`, a
virtual that returns the runner's special-token table as `{text, id}` pairs.
The default is empty; a runner that owns a tokenizer publishes that table so
the server can gate control-token structure on emitted token ids instead of on
spelled text. Out-of-tree runners that do not override it are unchanged and
keep the permissive spelling behaviour.
