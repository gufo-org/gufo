#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/nemochonk_nano/text/nemochonk_tool_dialect.hpp"

void nemochonk_nano_register(gufo::ext::Registry&) {
  // The model's tool-call dialect as the runner streams it (grammar and
  // parser); the runner selects it by id.
  gufo::ext::RegisterToolDialect(nemochonk::text::dialect::MakeToolDialect());
}
