// Gufo's chat request (gufo/ext/text.hpp) as the chat template's input.
#pragma once

#include <gufo/ext/text.hpp>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/text/nemochonk_chat_template.hpp"

namespace nemochonk::text::gufo_adapter {

/// Gufo's reasoning controls as the template's reasoning_effort, which knows
/// low, high and max: minimal and low are low, medium and high are high,
/// xhigh and max are max; no effort is the template default, high. The
/// template cannot turn thinking off, so reasoning disabled renders low, the
/// least thinking the model was trained for, and the model may still think.
[[nodiscard]] std::string EffortName(const gufo::ReasoningOptions& reasoning);

/// The request's messages. Throws std::invalid_argument for image input.
[[nodiscard]] std::vector<Message> ToMessages(
    const gufo::ext::ChatRequest& request);
/// The declared tools as OpenAI tool objects; none with tool_choice none.
[[nodiscard]] std::vector<json::Value> ToTools(
    const gufo::ext::ChatRequest& request);
[[nodiscard]] RenderOptions ToRenderOptions(
    const gufo::ext::ChatRequest& request);

/// Renders the request. Throws std::invalid_argument with the template's
/// message where it raises.
[[nodiscard]] Rendered Render(const gufo::ext::ChatRequest& request);

}  // namespace nemochonk::text::gufo_adapter
