#include <stdexcept>

#include "src/runtime/constraint/json_constraint.hpp"

namespace gufo::sampling {

const JsonConstraint::ToolSyntax& JsonConstraint::Syntax(ToolFormat format) {
  // Native envelope approach: llama.cpp common/parsers/qwen3-coder.cpp at
  // 6a2743f028f78bfb88a7189607b49bde30df3769.
  static const ToolSyntax qwen{
      .open = "<tool_call>",
      .name_prefix = "\n<function=",
      .name_suffix = ">\n",
      .close = "</function>\n</tool_call>",
      .tagged =
          TaggedArguments{
              .parameter_open = "<parameter=",
              .raw_value_open = ">\n",
              .typed_value_open = ">\n",
              .value_close = "\n</parameter>\n",
          },
      .reasoning_header = true,
  };
  if (format == ToolFormat::kQwen)
    return qwen;
  throw std::invalid_argument("the JSON tool format has no native syntax");
}

}  // namespace gufo::sampling
