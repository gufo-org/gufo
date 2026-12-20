#include "src/models/nemochonk_nano/text/nemochonk_chat_template.hpp"

#include <string_view>
#include <utility>

namespace nemochonk::text {

namespace {

constexpr std::string_view kMedia = "<__media_";

bool EndsWith(std::string_view s, std::string_view t) {
  return s.size() >= t.size() && s.substr(s.size() - t.size()) == t;
}
bool StartsWith(std::string_view s, std::string_view t) {
  return s.substr(0, t.size()) == t;
}
/// Python str.rstrip(' ').
std::string_view RstripSpaces(std::string_view s) {
  while (!s.empty() && s.back() == ' ')
    s.remove_suffix(1);
  return s;
}

/// Python's str.split(sep): the pieces between occurrences.
std::vector<std::string_view> Split(std::string_view s, std::string_view sep) {
  std::vector<std::string_view> out;
  std::size_t at = 0;
  for (;;) {
    const auto n = s.find(sep, at);
    if (n == std::string_view::npos) {
      out.push_back(s.substr(at));
      return out;
    }
    out.push_back(s.substr(at, n - at));
    at = n + sep.size();
  }
}

struct Failure {
  std::string message;
};

/// The macro's namespace argument: `text` (the run holds text before this
/// content), `img_first` and the separator the macro computes.
struct ContentState {
  bool text{false};
  bool img_first{false};
  std::string sep;
};

class Renderer {
public:
  Renderer(const std::vector<Message>& messages,
           const std::vector<json::Value>& tools, const RenderOptions& options,
           Rendered* out)
      : messages_(messages), tools_(tools), options_(options), out_(out) {}

  void Run() {
    Control(control::kBos);
    bool leading_system = true;
    for (std::size_t idx = 0; idx < messages_.size(); ++idx) {
      const Message& message = messages_[idx];
      const std::string& role = message.role;
      const bool first = idx == 0 || messages_[idx - 1].role != role;
      const bool last =
          idx + 1 == messages_.size() || messages_[idx + 1].role != role;
      if (first || role == "system")
        ns_.text = false;
      if (first && (role == "user" || role == "assistant"))
        ScanRun(idx);
      if (role != "system" && leading_system) {
        leading_system = false;
        if (!tools_rendered_)
          out_->shared_prefix_items = idx == 0 ? 0 : out_->items.size();
      }
      if (role == "system") {
        Control(control::kSystem);
        Content(message, ns_, false);
        Control(control::kSystemEnd);
      } else if (role == "user") {
        if (first_user_) {
          first_user_ = false;
          Settings();
        }
        if (first) {
          Control(control::kInst);
          if (ns_.img_first) {
            if (img_index_ >= 0)
              Image(img_index_);
            else
              Text(img_);
          }
        }
        Content(message, ns_, false);
        if (last)
          Control(control::kInstEnd);
      } else if (role == "assistant") {
        if (!message.reasoning.empty()) {
          Control(control::kThink);
          Text(message.reasoning);
          Control(control::kThinkEnd);
          ns_.text = false;
        }
        Content(message, ns_, static_cast<long>(idx) == strip_idx_);
        if (first)
          calls_.clear();
        for (const auto& c : message.tool_calls)
          calls_.push_back(&c);
        if (last) {
          for (const ToolCall* call : calls_) {
            Control(control::kCalls);
            Text(call->name);
            Control(control::kArgs);
            // mistral-common: string arguments are parsed and re-dumped
            // (json.dumps of the value, a non-JSON string as a JSON string);
            // empty ones are {}.
            const json::Value& args = call->arguments;
            json::Value parsed;
            if (!args.Truthy())
              Text("{}");
            else if (!args.IsString())
              Text(json::Dump(args));
            else if (json::Parse(args.str(), &parsed))
              Text(json::Dump(parsed));
            else
              Text(json::Dump(args));
          }
          if (!message.prefix)
            Control(control::kEos);
        }
      } else if (role == "tool") {
        results_.push_back(&message);
        if (last) {
          std::vector<std::string_view> ids;
          for (const ToolCall* c : calls_)
            ids.push_back(c->id);
          for (const auto id : ids) {
            if (id.empty())
              continue;
            for (const Message* r : results_)
              if (r->tool_call_id == id)
                Result(*r);
          }
          for (const Message* r : results_) {
            bool listed = false;
            for (const auto id : ids)
              listed = listed || id == r->tool_call_id;
            if (r->tool_call_id.empty() || !listed)
              Result(*r);
          }
          results_.clear();
          calls_.clear();
        }
      } else {
        throw Failure{"Unsupported role: " + role};
      }
    }
    if (leading_system && !tools_rendered_)
      out_->shared_prefix_items = messages_.empty() ? 0 : out_->items.size();
  }

private:
  void Control(std::string_view spelling) {
    out_->items.push_back({true, std::string(spelling)});
  }
  void Text(std::string_view text) {
    if (text.empty())
      return;
    if (!out_->items.empty() && !out_->items.back().control &&
        out_->items.back().image < 0)
      out_->items.back().text.append(text);
    else
      out_->items.push_back({false, std::string(text)});
  }
  void Image(int index) {
    out_->items.push_back({false, std::string(control::kImg), index});
  }

  /// The run of consecutive messages with the role of messages_[idx]: whether
  /// it holds a thought, its text and media counts, and its last text message.
  void ScanRun(std::size_t idx) {
    const std::string& role = messages_[idx].role;
    bool think = false;
    int n_img = 0, n_text = 0;
    bool last_img = false;
    std::string img;
    int img_index = -1;
    long strip_idx = -1;
    for (std::size_t mi = idx;
         mi < messages_.size() && messages_[mi].role == role; ++mi) {
      const Message& m = messages_[mi];
      if (!m.reasoning.empty())
        think = true;
      if (m.content_kind == Message::Content::kString) {
        std::vector<std::string_view> pieces;
        if (m.role == "user")
          pieces = Split(m.content, kMedia);
        else
          pieces = {m.content};
        if (!pieces[0].empty() ||
            (pieces.size() > 1 && !EndsWith(m.content, "__>"))) {
          ++n_text;
          strip_idx = static_cast<long>(mi);
        }
        if (pieces.size() > 1) {
          n_img += static_cast<int>(pieces.size()) - 1;
          img = m.content.substr(m.content.size() - pieces.back().size() -
                                 kMedia.size());
          img_index = -1;
          last_img = EndsWith(m.content, "__>");
        } else if (!m.content.empty()) {
          last_img = false;
        }
      } else if (m.content_kind == Message::Content::kParts) {
        for (const auto& part : m.parts) {
          switch (part.kind) {
            case ContentPart::Kind::kText:
              if (!part.text.empty()) {
                ++n_text;
                last_img = false;
                strip_idx = static_cast<long>(mi);
              }
              break;
            case ContentPart::Kind::kImage:
              ++n_img;
              last_img = true;
              img = "[IMG]";
              img_index = part.image;
              break;
            case ContentPart::Kind::kThinking:
              think = true;
              break;
            case ContentPart::Kind::kOther:
              break;
          }
        }
      }
    }
    ns_.img_first = role == "user" && n_img == 1 && last_img && n_text > 0;
    if (role == "user")
      out_->last_image_moved = ns_.img_first;
    img_ = img;
    img_index_ = img_index;
    strip_idx_ = role == "assistant" && !think ? strip_idx : -1;
  }

  /// The template's content() macro.
  void Content(const Message& message, ContentState& state, bool strip) {
    state.sep = state.text ? "\n\n" : "";
    const std::string& role = message.role;
    if (message.content_kind == Message::Content::kString &&
        !message.content.empty()) {
      std::string_view c = message.content;
      if ((role == "user" || role == "tool") &&
          c.find(kMedia) != std::string_view::npos) {
        if (state.img_first && EndsWith(c, "__>"))
          c = c.substr(0, c.find(kMedia));
        if (StartsWith(c, kMedia))
          state.sep.clear();
        if (!c.empty()) {
          Text(state.sep);
          Text(c);
          state.text = !EndsWith(c, "__>");
        }
      } else {
        Text(state.sep);
        Text(strip ? RstripSpaces(c) : c);
        state.text = true;
      }
      return;
    }
    if (message.content_kind != Message::Content::kParts ||
        message.parts.empty())
      return;
    long last_idx = -1;
    if (strip) {
      long n = 0;
      for (const auto& part : message.parts)
        if (part.kind == ContentPart::Kind::kText && !part.text.empty())
          last_idx = n++;
    }
    long texts = 0;
    for (const auto& part : message.parts) {
      switch (part.kind) {
        case ContentPart::Kind::kText:
          if (!part.text.empty()) {
            Text(state.sep);
            Text(texts == last_idx ? RstripSpaces(part.text)
                                   : std::string_view(part.text));
            ++texts;
            state.sep.clear();
            state.text = true;
          }
          break;
        case ContentPart::Kind::kImage:
          if (role != "user" && role != "tool")
            throw Failure{"Unsupported content for " + role};
          // The run's single trailing image was written after [INST].
          if (!state.img_first) {
            if (part.image >= 0)
              Image(part.image);
            else
              Text(control::kImg);
            state.sep.clear();
            state.text = false;
          }
          break;
        case ContentPart::Kind::kThinking:
          if (role != "assistant")
            throw Failure{"Unsupported content for " + role};
          Control(control::kThink);
          Text(part.text);
          state.sep.clear();
          state.text = false;
          if (part.closed)
            Control(control::kThinkEnd);
          break;
        case ContentPart::Kind::kOther:
          throw Failure{"Unsupported content for " + role};
      }
    }
  }

  void Result(const Message& result) {
    ContentState fresh;
    Control(control::kResults);
    Content(result, fresh, false);
    Control(control::kResultsEnd);
  }

  /// [AVAILABLE_TOOLS] and [MODEL_SETTINGS] of the first user message.
  void Settings() {
    if (!tools_.empty()) {
      std::string list = "[";
      for (std::size_t i = 0; i < tools_.size(); ++i) {
        const json::Value* fn =
            tools_[i].IsObject() ? tools_[i].Find("function") : nullptr;
        const json::Value* name = fn ? fn->Find("name") : nullptr;
        if (fn == nullptr || name == nullptr)
          throw Failure{"tool " + std::to_string(i) + " has no function name"};
        const json::Value* description = fn->Find("description");
        const json::Value* parameters = fn->Find("parameters");
        json::Value spec = json::Value::Object();
        spec.Set("name", *name);
        spec.Set("description", description && description->Truthy()
                                    ? *description
                                    : json::Value::String(""));
        spec.Set("parameters", parameters && parameters->Truthy()
                                   ? *parameters
                                   : json::Value::Object());
        json::Value tool = json::Value::Object();
        tool.Set("type", json::Value::String("function"));
        tool.Set("function", std::move(spec));
        if (i != 0)
          list += ", ";
        list += json::Dump(tool);
      }
      list += "]";
      Control(control::kTools);
      Text(list);
      Control(control::kToolsEnd);
      tools_rendered_ = true;
      out_->shared_prefix_items = out_->items.size();
    }
    std::string effort = options_.reasoning_effort.value_or("");
    if (effort.empty())
      effort = "high";
    if (effort != "low" && effort != "high" && effort != "max")
      throw Failure{"reasoning_effort must be low, high or max"};
    std::optional<json::Value> schema;
    if (options_.response_format && options_.response_format->IsObject()) {
      const json::Value& rf = *options_.response_format;
      const json::Value* type = rf.Find("type");
      const auto is = [&](std::string_view t) {
        return type != nullptr && type->IsString() && type->str() == t;
      };
      if (is("json_schema")) {
        const json::Value* js = rf.Find("json_schema");
        const json::Value* s =
            js && js->Truthy() && js->IsObject() ? js->Find("schema") : nullptr;
        if (s == nullptr)
          throw Failure{"response_format json_schema has no schema"};
        if (!s->IsNull())
          schema = *s;
      } else if (is("json_object")) {
        json::Value object = json::Value::Object();
        object.Set("type", json::Value::String("object"));
        json::Value array = json::Value::Object();
        array.Set("type", json::Value::String("array"));
        json::Value any = json::Value::Array();
        any.Push(std::move(object));
        any.Push(std::move(array));
        json::Value s = json::Value::Object();
        s.Set("anyOf", std::move(any));
        schema = std::move(s);
      }
    }
    json::Value settings = json::Value::Object();
    if (schema)
      settings.Set("json_schema", std::move(*schema));
    settings.Set("reasoning_effort", json::Value::String(effort));
    Control(control::kSettings);
    Text(json::Dump(settings));
    Control(control::kSettingsEnd);
  }

  const std::vector<Message>& messages_;
  const std::vector<json::Value>& tools_;
  const RenderOptions& options_;
  Rendered* out_;
  ContentState ns_;
  bool first_user_{true};
  bool tools_rendered_{false};
  long strip_idx_{-1};
  std::string img_;
  int img_index_{-1};
  std::vector<const ToolCall*> calls_;
  std::vector<const Message*> results_;
};

}  // namespace

std::string Rendered::Text() const {
  std::string s;
  for (const auto& it : items)
    s += it.text;
  return s;
}

bool RenderChat(const std::vector<Message>& messages,
                const std::vector<json::Value>& tools,
                const RenderOptions& options, Rendered* out,
                std::string* error) {
  *out = {};
  try {
    Renderer(messages, tools, options, out).Run();
    return true;
  } catch (const Failure& f) {
    if (error != nullptr)
      *error = f.message;
    *out = {};
    return false;
  }
}

bool Tokenize(const Tokenizer& tokenizer, const Rendered& rendered,
              std::span<const ImageTokens> grids, PromptTokens* out,
              std::string* error) {
  const auto fail = [&](std::string why) {
    if (error != nullptr)
      *error = std::move(why);
    return false;
  };
  std::optional<TokenId> img, img_break, img_end;
  out->ids.clear();
  out->images.clear();
  std::vector<bool> seen(grids.size(), false);
  out->shared_prefix_tokens = 0;
  out->stable_prefix_tokens = 0;
  std::size_t last_inst = 0;
  std::size_t last_image_end = 0;
  for (std::size_t i = 0; i < rendered.items.size(); ++i) {
    if (i == rendered.shared_prefix_items)
      out->shared_prefix_tokens = out->ids.size();
    const auto& it = rendered.items[i];
    if (it.control && it.text == "[INST]")
      last_inst = out->ids.size();
    if (it.image >= 0) {
      const auto k = static_cast<std::size_t>(it.image);
      if (k >= grids.size() || seen[k])
        return fail("image " + std::to_string(it.image) +
                    " has no token grid or appears twice");
      seen[k] = true;
      const ImageTokens g = grids[k];
      if (g.cols <= 0 || g.rows <= 0)
        return fail("empty image token grid");
      if (!img) {
        img = tokenizer.FindSpecial(control::kImg);
        img_break = tokenizer.FindSpecial(control::kImgBreak);
        img_end = tokenizer.FindSpecial(control::kImgEnd);
        if (!img || !img_break || !img_end)
          return fail("vocabulary has no [IMG], [IMG_BREAK] or [IMG_END]");
      }
      // ImageEncoder: ([IMG] * cols + [IMG_BREAK]) * rows, the last token
      // [IMG_END].
      out->images.push_back({it.image, out->ids.size(), g});
      for (int r = 0; r < g.rows; ++r) {
        out->ids.insert(out->ids.end(), static_cast<std::size_t>(g.cols), *img);
        out->ids.push_back(r + 1 == g.rows ? *img_end : *img_break);
      }
      last_image_end = out->ids.size();
      continue;
    }
    if (it.control) {
      const auto id = tokenizer.FindSpecial(it.text);
      if (!id) {
        if (error != nullptr)
          *error = "vocabulary has no control token " + it.text;
        return false;
      }
      out->ids.push_back(*id);
    } else {
      tokenizer.EncodeOrdinary(it.text, &out->ids);
    }
  }
  if (rendered.shared_prefix_items == rendered.items.size())
    out->shared_prefix_tokens = out->ids.size();
  // Through the last turn's last image (one the template did not move), else
  // before its [INST].
  const std::size_t stable =
      last_image_end > last_inst && !rendered.last_image_moved ? last_image_end
                                                               : last_inst;
  if (!rendered.items.empty() && rendered.items.back().control &&
      rendered.items.back().text == "[/INST]" &&
      out->ids.size() - stable <= kShortUserTurnTokens)
    out->stable_prefix_tokens = stable;
  return true;
}

}  // namespace nemochonk::text
