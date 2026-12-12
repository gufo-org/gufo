// Compares the embeddings handler, whose body the Rust decoder
// (src/protocol/embedding_request) reads, with a frozen copy of the C++ handler
// it replaced (tests/serving/api/embeddings_api_reference.cpp). Each body runs
// on both, each with its own service and recording runner under the same
// settings; the responses (status, reason, body, headers, log details) and
// the inputs and options each runner received must match. Bodies come from
// a seeded grid of members, fixed edge bodies, tree mutations and byte
// edits. The crate's Rust tests cover its C ABI and allocation failures.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/embeddings_api.hpp"
#include "tests/serving/api/embeddings_api_reference.hpp"

namespace {

using gufo::json::Value;
using gufo::server::EmbeddingBatch;
using gufo::server::EmbeddingInput;
using gufo::server::EmbeddingRequestOptions;
using gufo::server::EmbeddingService;
using gufo::server::EmbeddingServiceOptions;
using gufo::server::EmbeddingStatus;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;

constexpr std::size_t kWidth = 768;

int cases = 0;
int accepted = 0;
int failures = 0;
// Half the generated bodies use valid spellings only.
bool valid_only = false;

std::string Printable(std::string_view text, std::size_t limit = 600) {
  std::string out;
  for (const unsigned char c : text.substr(0, limit)) {
    if (c < 0x20 || c >= 0x7F) {
      char escape[8];
      std::snprintf(escape, sizeof(escape), "\\x%02x", c);
      out += escape;
    } else {
      out += static_cast<char>(c);
    }
  }
  if (text.size() > limit)
    out += "...";
  return out;
}

void Put(std::ostringstream& out, std::string_view name,
         std::string_view value) {
  out << name << '=' << value.size() << ':' << value << ';';
}

// A service whose runner records what it receives and returns one fixed
// vector per input; components differ so truncated prefixes renormalize.
struct Side {
  std::string received;
  std::unique_ptr<EmbeddingService> service;

  explicit Side(bool prompts) {
    EmbeddingServiceOptions options{
        .model_root = {},
        .provider_options = {},
        .validate_model = false,
        .model_id = "m",
        .model_aliases = {"alias"},
        .prompts = {},
        .default_prompt_name = {},
        .runner =
            [this](const std::vector<EmbeddingInput>& inputs,
                   const EmbeddingRequestOptions& request,
                   EmbeddingBatch* batch, std::string*) {
              Record(inputs, request);
              for (std::size_t i = 0; i < inputs.size(); ++i) {
                std::vector<float> vector(kWidth);
                for (std::size_t j = 0; j < kWidth; ++j)
                  vector[j] = static_cast<float>(1 + (i + j) % 7) / 64.0F;
                batch->embeddings.push_back(std::move(vector));
                batch->token_counts.push_back(i + 3);
              }
              return EmbeddingStatus::kOk;
            },
    };
    if (prompts) {
      options.prompts = {{"query", "task: search result | query: "},
                         {"document", "title: none | text: "}};
      options.default_prompt_name = "document";
    }
    service = std::make_unique<EmbeddingService>(std::move(options));
  }

  void Record(const std::vector<EmbeddingInput>& inputs,
              const EmbeddingRequestOptions& request) {
    std::ostringstream out;
    out.precision(17);
    out << "truncate=" << request.truncate
        << ";image_soft_tokens=" << request.image_soft_tokens
        << ";fps=" << request.video.fps
        << ";max_frames=" << request.video.max_frames
        << ";timestamps=" << request.video.timestamps
        << ";truncate_overflow=" << request.video.truncate_overflow
        << ";video_soft_tokens=" << request.video.max_soft_tokens << ";\n";
    for (const auto& input : inputs) {
      out << "input:";
      for (const auto& part : input.content)
        Put(out, std::to_string(static_cast<int>(part.type)), part.value);
      out << '\n';
    }
    received = out.str();
  }
};

std::string Describe(const HttpResponse& response) {
  std::ostringstream out;
  out << response.status << ' ' << response.reason << '\n';
  for (const auto& [name, value] : response.headers)
    out << name << ": " << value << '\n';
  Put(out, "body", response.body);
  Put(out, "log", response.log_details);
  return out.str();
}

std::string Run(Side& side, bool rust, const HttpRequest& request) {
  side.received.clear();
  std::string result;
  try {
    result = Describe(
        rust ? gufo::server::HandleEmbeddingsApiRequest(request, *side.service)
             : gufo::server::embeddings_api_reference::
                   HandleEmbeddingsApiRequest(request, *side.service));
  } catch (const std::exception& error) {
    result = std::string("exception: ") + error.what();
  }
  return result + side.received;
}

struct Setting {
  std::unique_ptr<Side> reference;
  std::unique_ptr<Side> rust;
};

std::vector<Setting>& Settings() {
  static std::vector<Setting> settings = [] {
    std::vector<Setting> out;
    for (const bool prompts : {false, true})
      out.push_back(
          {std::make_unique<Side>(prompts), std::make_unique<Side>(prompts)});
    return out;
  }();
  return settings;
}

const char* const kRoutes[] = {"/v1/embeddings", "/embeddings", "/embedding"};

void Compare(const std::string& body, std::size_t index) {
  Setting& setting = Settings()[index % Settings().size()];
  const HttpRequest request{
      .method = "POST",
      .path = kRoutes[(index / Settings().size()) % std::size(kRoutes)],
      .query = {},
      .body = body,
      .headers = {{"Content-Type", "application/json"}},
      .is_cancelled = {},
  };
  ++cases;
  const std::string expected = Run(*setting.reference, false, request);
  const std::string actual = Run(*setting.rust, true, request);
  if (expected.starts_with("200 "))
    ++accepted;
  if (expected != actual) {
    if (++failures <= 10)
      std::printf(
          "DIFFERENCE %s prompts=%zu\nbody: %s\nreference: %s\nrust: %s\n",
          request.path.c_str(), index % Settings().size(),
          Printable(body).c_str(), Printable(expected, 2000).c_str(),
          Printable(actual, 2000).c_str());
  }
}

// ---------------------------------------------------------------------------
// The grid: one choice per dimension, valid spellings first.

struct Dimension {
  std::vector<std::string> valid;
  std::vector<std::string> invalid;
};

std::string Pick(std::mt19937_64& random, const Dimension& dimension) {
  const bool any =
      !valid_only && !dimension.invalid.empty() && random() % 3 == 0;
  const auto& choices = any ? dimension.invalid : dimension.valid;
  return choices[random() % choices.size()];
}

// Present half the time.
std::string Maybe(std::mt19937_64& random, const Dimension& dimension) {
  return random() % 2 == 0 ? std::string() : Pick(random, dimension);
}

std::string Join(const std::vector<std::string>& members) {
  std::string out = "{";
  for (const auto& member : members) {
    if (member.empty())
      continue;
    if (out.size() > 1)
      out += ',';
    out += member;
  }
  return out + '}';
}

// Base64 heads: a PNG, a WAV, an ID3 tag, an MPEG sync word, FLAC, Ogg, and
// text that is not base64.
const Dimension kFiles = {
    {R"("iVBORw0KGgoAAAANSUhEUgAA")", R"("UklGRiQAAABXQVZFZm10IBAA")",
     R"("SUQzBAAAAAAAI1RTU0UAAAAP")", R"("//uQxAAAAAAAAAAAAAAAAAAA")",
     R"("ZkxhQwAAACISAAAAAAAAAAAA")", R"("T2dnUwACAAAAAAAAAAA+HgAA")"},
    {R"("")", "1", "null", R"("<__media__>")", R"("UklGRiQA!AABXQVZF")",
     R"("UklGRiQ")"},
};

const Dimension kParts = {
    {R"({"type":"text","text":"hello"})", R"({"type":"text","text":""})",
     R"({"type":"text","text":"a <__media__> b"})",
     R"({"type":"image_url","image_url":{"url":"data:image/png;base64,iVBO"}})",
     R"({"type":"input_video","input_video":{"data":"AAAAIGZ0eXA"}})",
     R"({"type":"input_video","input_video":{"url":"https://v/x.mp4"}})",
     R"({"type":"input_audio","input_audio":{"data":"UklGR","format":"wav"}})",
     R"({"type":"input_audio","input_audio":{"url":"u","data":"d"}})"},
    {R"({"type":"text"})", R"({"type":"text","text":1})",
     R"({"type":"text","text":"x","extra":1})", R"({"text":"x"})",
     R"({"type":"image_url","image_url":"u"})",
     R"({"type":"image_url","image_url":{"url":""}})",
     R"({"type":"image_url","image_url":{"url":"u","detail":"low"}})",
     R"({"type":"input_video","input_video":{"data":""}})",
     R"({"type":"input_video","input_video":{"format":"mp4"}})",
     R"({"type":"input_video","input_video":{}})",
     R"({"type":"input_audio","input_audio":{"data":1}})",
     R"({"type":"input_audio","input_audio":{"format":"wav"}})",
     R"({"type":"image","image":"u"})", R"({"type":7})", "\"text\"", "[]"},
};

std::string Typed(std::mt19937_64& random) {
  std::string parts;
  const std::size_t count = random() % 4;
  for (std::size_t i = 0; i < count; ++i)
    parts += (i ? "," : "") + Pick(random, kParts);
  if (!valid_only && random() % 8 == 0)
    return Join({R"("content":[)" + parts + "]", R"("extra":1)"});
  return Join({R"("content":[)" + parts + "]"});
}

std::string Prompt(std::mt19937_64& random) {
  static const char* const kSegments[] = {"", "a ", "<__media__>", "x\\n",
                                          "<__media__><__media__>"};
  std::string prompt;
  std::size_t markers = 0;
  for (std::size_t i = random() % 4; i > 0; --i) {
    const std::string segment = kSegments[random() % std::size(kSegments)];
    prompt += segment;
    for (std::size_t at = segment.find("<__media__>"); at != std::string::npos;
         at = segment.find("<__media__>", at + 1))
      ++markers;
  }
  if (!valid_only && random() % 6 == 0)
    markers += random() % 3;
  std::string files;
  for (std::size_t i = 0; i < markers; ++i)
    files += (i ? "," : "") + Pick(random, kFiles);
  const std::string string = R"("prompt_string":")" + prompt + '"';
  if (markers == 0 && random() % 2 == 0)
    return Join({string});
  if (!valid_only && random() % 8 == 0)
    return Join({string, R"("multimodal_data":null)"});
  return Join({string, R"("multimodal_data":[)" + files + "]"});
}

std::string Item(std::mt19937_64& random) {
  switch (random() % 6) {
    case 0:
    case 1: {
      static const char* const kTexts[] = {R"("hello")", R"("the quick fox")",
                                           R"("é <__media__>")"};
      return kTexts[random() % std::size(kTexts)];
    }
    case 2:
      return Typed(random);
    case 3:
      return Prompt(random);
    case 4:
      if (!valid_only) {
        static const char* const kOthers[] = {R"("")", "[1,2,3]", "7",
                                              "null",  "true",    "[[1]]"};
        return kOthers[random() % std::size(kOthers)];
      }
      return R"("valid")";
    default:
      return Typed(random);
  }
}

std::string Input(std::mt19937_64& random) {
  switch (random() % 5) {
    case 0:
      return Item(random);
    case 1:
      return random() % 2 == 0 ? Typed(random) : Prompt(random);
    default: {
      std::string items;
      const std::size_t count = valid_only ? 1 + random() % 4 : random() % 5;
      for (std::size_t i = 0; i < count; ++i)
        items += (i ? "," : "") + Item(random);
      return '[' + items + ']';
    }
  }
}

const Dimension kModels = {
    {R"("model":"m")", R"("model":"alias")", R"("model":null)",
     R"("model":"")"},
    {R"("model":"other")", R"("model":1)", R"("model":["m"])"},
};
const Dimension kFormats = {
    {R"("encoding_format":"float")", R"("encoding_format":"base64")",
     R"("encoding_format":null)"},
    {R"("encoding_format":"Float")", R"("encoding_format":1)",
     R"("encoding_format":"")"},
};
const Dimension kNormalize = {
    {R"("embd_normalize":2)", R"("embd_normalize":2.0)",
     R"("embd_normalize":null)"},
    {R"("embd_normalize":1)", R"("embd_normalize":-1)",
     R"("embd_normalize":"2")", R"("embd_normalize":true)"},
};
const Dimension kDimensions = {
    {R"("dimensions":128)", R"("dimensions":256)", R"("dimensions":512)",
     R"("dimensions":768)", R"("dimensions":768.0)", R"("dimensions":1.28e2)",
     R"("dimensions":null)"},
    {R"("dimensions":127)", R"("dimensions":768.5)", R"("dimensions":"128")",
     R"("dimensions":-0)", R"("dimensions":18446744073709551616)",
     R"("dimensions":1024)", R"("dimensions":0)"},
};
const Dimension kUsers = {
    {R"("user":"u")", R"("user":"")", R"("user":null)"},
    {R"("user":1)", R"("user":{})"},
};
const Dimension kPromptNames = {
    {R"("prompt_name":"query")", R"("prompt_name":"document")",
     R"("prompt_name":"")", R"("prompt_name":null)"},
    {R"("prompt_name":"nope")", R"("prompt_name":1)",
     R"("prompt_name":"Query")"},
};
const Dimension kVideoMembers = {
    {R"("fps":1)", R"("fps":120)", R"("fps":0.5)", R"("max_frames":1)",
     R"("max_frames":32)", R"("max_frames":8.0)", R"("add_timestamps":true)",
     R"("add_timestamps":false)", R"("overflow_strategy":"uniform")",
     R"("overflow_strategy":"truncate")", R"("max_soft_tokens":70)",
     R"("max_soft_tokens":1120)", R"("max_soft_tokens":280.0)"},
    {R"("fps":0)", R"("fps":120.0001)", R"("fps":"1")", R"("fps":-1)",
     R"("max_frames":0)", R"("max_frames":33)", R"("max_frames":1.5)",
     R"("max_frames":"8")", R"("add_timestamps":1)",
     R"("overflow_strategy":"drop")", R"("max_soft_tokens":1121)",
     R"("max_soft_tokens":71)", R"("max_soft_tokens":"70")", R"("seconds":3)"},
};
const Dimension kTruncate = {
    {R"("truncate":true)", R"("truncate":false)", R"("truncate":null)"},
    {R"("truncate":"true")", R"("truncate":1)"},
};
const Dimension kKwargs = {
    {R"("mm_processor_kwargs":{"max_soft_tokens":70})",
     R"("mm_processor_kwargs":{"max_soft_tokens":560})",
     R"("mm_processor_kwargs":{"max_soft_tokens":1120.0})",
     R"("mm_processor_kwargs":{})", R"("mm_processor_kwargs":null)"},
    {R"("mm_processor_kwargs":{"max_soft_tokens":1121})",
     R"("mm_processor_kwargs":{"max_soft_tokens":"70"})",
     R"("mm_processor_kwargs":{"max_soft_tokens":true})",
     R"("mm_processor_kwargs":{"other":1})", R"("mm_processor_kwargs":[])",
     R"("mm_processor_kwargs":{"max_soft_tokens":70,"x":1})"},
};

std::string Video(std::mt19937_64& random) {
  if (!valid_only && random() % 8 == 0)
    return R"("video_options":[])";
  std::vector<std::string> members;
  for (std::size_t i = random() % 4; i > 0; --i)
    members.push_back(Pick(random, kVideoMembers));
  // A key may repeat, which the parser rejects.
  return R"("video_options":)" + Join(members);
}

std::string Body(std::mt19937_64& random) {
  std::string input;
  switch (random() % 6) {
    case 0:
      input = R"("content":)" + Input(random);
      break;
    case 1:
      input = R"("input":null,"content":)" + Input(random);
      break;
    case 2:
      input = R"("input":)" + Input(random) + R"(,"content":"ignored")";
      break;
    case 3:
      input = valid_only ? R"("input":"x")" : "";
      break;
    default:
      input = R"("input":)" + Input(random);
  }
  return Join({Maybe(random, kModels), input, Maybe(random, kFormats),
               Maybe(random, kNormalize), Maybe(random, kDimensions),
               Maybe(random, kUsers), Maybe(random, kPromptNames),
               random() % 3 == 0 ? Video(random) : std::string(),
               Maybe(random, kTruncate), Maybe(random, kKwargs)});
}

// ---------------------------------------------------------------------------
// Mutations of a body: a value at a random path changes type, an object
// loses, renames or repeats a member, a number changes spelling, or a string
// or key gains a NUL or non-ASCII byte.

const char* const kNumbers[] = {"1.0",        "1e2", "-0",  "9007199254740993",
                                "4294967296", "-1",  "0.5", "2147483648"};
const char* const kValues[] = {"null",  "true", "false", "1",
                               "\"s\"", "[]",   "{}",    "\"\""};

std::size_t Count(const Value& value) {
  std::size_t count = 1;
  for (const auto& item : value.items())
    count += Count(item);
  for (const auto& [key, member] : value.members())
    count += Count(member);
  return count;
}

std::string Spice(std::mt19937_64& random, std::string text) {
  // A NUL, é, a zero-width space, a space or a framing character.
  static const char* const kInserts[] = {"", "\xC3\xA9", "\xE2\x80\x8B", " ",
                                         "<"};
  const std::size_t choice = random() % 5;
  const std::string insert =
      choice == 0 ? std::string(1, '\0') : std::string(kInserts[choice]);
  const std::size_t at = text.empty() ? 0 : random() % (text.size() + 1);
  text.insert(at, insert);
  return text;
}

Value Mutate(std::mt19937_64& random, const Value& value, std::size_t& target) {
  if (target-- == 0) {
    switch (random() % 4) {
      case 0:
        return gufo::json::parse(kValues[random() % std::size(kValues)]);
      case 1:
        if (value.is_object() && !value.empty()) {
          Value out = Value::object();
          const std::size_t pick = random() % value.size();
          // Drop, rename or repeat the member at `pick`.
          const std::size_t edit = random() % 3;
          std::size_t index = 0;
          for (const auto& [key, member] : value.members()) {
            const bool picked = index++ == pick;
            if (picked && edit == 0)
              continue;
            out.append_member(picked && edit == 1 ? Spice(random, key) : key,
                              member);
            if (picked && edit == 2)
              out.append_member(key, member);
          }
          return out;
        }
        break;
      case 2:
        if (value.is_number() || value.is_bool() || value.is_null())
          return gufo::json::parse(kNumbers[random() % std::size(kNumbers)]);
        break;
      default:
        if (value.is_string())
          return Value(Spice(random, value.str()));
        break;
    }
    return gufo::json::parse(kValues[random() % std::size(kValues)]);
  }
  if (value.is_array()) {
    Value out = Value::array();
    for (const auto& item : value.items())
      out.push_back(Mutate(random, item, target));
    return out;
  }
  if (value.is_object()) {
    Value out = Value::object();
    for (const auto& [key, member] : value.members())
      out.append_member(key, Mutate(random, member, target));
    return out;
  }
  return value;
}

std::string EditBytes(std::mt19937_64& random, std::string text) {
  static const char kBytes[] = {'"',  '{',    '}',    ',', '\\', ':',
                                '\0', '\xC3', '\xFF', '1', ']',  'n'};
  const std::size_t at = random() % (text.size() + 1);
  switch (random() % 3) {
    case 0:
      text.resize(at);
      break;
    case 1:
      if (at < text.size())
        text.erase(at, 1);
      break;
    default:
      text.insert(at, 1, kBytes[random() % sizeof(kBytes)]);
  }
  return text;
}

std::string MutateText(std::mt19937_64& random, const std::string& text) {
  Value value;
  try {
    value = gufo::json::parse(text);
  } catch (const std::exception&) {
    return EditBytes(random, text);  // A body that repeats a member.
  }
  std::size_t target = random() % Count(value);
  return Mutate(random, value, target).dump(Value::Numbers::kAsParsed);
}

// ---------------------------------------------------------------------------
// Fixed edge bodies.

std::string Repeat(std::string_view item, std::size_t count) {
  std::string out = "[";
  for (std::size_t i = 0; i < count; ++i) {
    if (i)
      out += ',';
    out += item;
  }
  return out + ']';
}

std::vector<std::string> EdgeBodies() {
  std::vector<std::string> bodies;
  const auto input = [&](const std::string& value, std::string extra = "") {
    bodies.push_back(R"({"input":)" + value + extra + '}');
  };
  input(Repeat(R"("x")", 2048));
  input(Repeat(R"("x")", 2049));
  const std::string png = R"("iVBORw0KGgoAAAANSUhEUgAA")";
  const std::string wav = R"("UklGRiQAAABXQVZFZm10IBAA")";
  const std::string image = R"({"type":"image_url","image_url":{"url":"u"}})";
  const std::string audio =
      R"({"type":"input_audio","input_audio":{"data":"a"}})";
  const std::string video =
      R"({"type":"input_video","input_video":{"url":"v"}})";
  for (const std::size_t count : {32, 33}) {
    for (const auto& part : {image, audio, video})
      input(Repeat(R"({"content":)" + Repeat(part, count) + '}', 1));
    // Across both item forms: half typed, half llama.cpp prompts.
    for (const auto& file : {png, wav}) {
      const std::size_t half = count / 2;
      std::string prompt = R"({"prompt_string":")";
      for (std::size_t i = 0; i < count - half; ++i)
        prompt += "<__media__>";
      prompt += R"(","multimodal_data":)" + Repeat(file, count - half) + '}';
      const std::string typed =
          R"({"content":)" + Repeat(file == png ? image : audio, half) + '}';
      bodies.push_back(R"({"content":[)" + typed + ',' + prompt + "]}");
    }
  }
  for (const std::size_t markers : {0, 1, 33}) {
    std::string prompt = R"({"content":{"prompt_string":"a)";
    for (std::size_t i = 0; i < markers; ++i)
      prompt += "<__media__>b";
    bodies.push_back(prompt + R"(","multimodal_data":)" +
                     Repeat(png, markers == 33 ? 33 : markers) + "}}");
  }
  for (const char* value : {"127", "128", "768.0", "768.5",
                            "18446744073709551616", "18446744073709551615"})
    input(R"("x")", std::string(R"(,"dimensions":)") + value);
  for (const char* value : {"0", "120", "120.0", "120.0001", "1e-300"})
    input(R"("x")", std::string(R"(,"video_options":{"fps":)") + value + '}');
  for (const char* value : {"0", "1", "32", "33", "1.5", "32.0"})
    input(R"("x")",
          std::string(R"(,"video_options":{"max_frames":)") + value + '}');
  for (const char* value : {"70", "140", "280", "560", "1120", "1121"}) {
    input(R"("x")",
          std::string(R"(,"video_options":{"max_soft_tokens":)") + value + '}');
    input(R"("x")",
          std::string(R"(,"mm_processor_kwargs":{"max_soft_tokens":)") + value +
              '}');
  }
  for (const char* name :
       {"", R"(,"prompt_name":"query")", R"(,"prompt_name":"unknown")",
        R"(,"prompt_name":"")"}) {
    input(R"(["x",{"content":[{"type":"image_url","image_url":{"url":"u"}}]}])",
          name);
    input(
        R"({"content":[{"type":"text","text":""},{"type":"text","text":"y"}]})",
        name);
  }
  // Video options in order: the first bad one is the rejection.
  input(R"("x")", R"(,"video_options":{"fps":2,"max_frames":0,"bogus":1})");
  input(R"("x")", R"(,"video_options":{"bogus":1,"fps":0})");
  // The check order: each later check is reached only when the earlier pass.
  input(R"([])", R"(,"dimensions":1,"model":"nope")");
  input(R"("x")", R"(,"dimensions":1,"prompt_name":"unknown","truncate":1)");
  input(R"("x")", R"(,"prompt_name":"unknown","video_options":[])");
  input(R"("x")", R"(,"truncate":1,"mm_processor_kwargs":[])");
  for (const char* text : {"", "{", "[]", "1", "\"x\"", "null", "{}", " {} ",
                           "{\"input\":\"x\"} x", "\xEF\xBB\xBF{}"})
    bodies.emplace_back(text);
  return bodies;
}

}  // namespace

int main() {
  std::mt19937_64 random(1506);
  constexpr int kBodies = 1500;
  constexpr int kMutations = 3;
  std::size_t index = 0;
  // Each edge body once; routes and settings rotate.
  for (const std::string& body : EdgeBodies())
    Compare(body, index++);
  for (int body = 0; body < kBodies; ++body) {
    valid_only = body % 2 == 1;
    const std::string text = Body(random);
    Compare(text, index++);
    for (int mutation = 0; mutation < kMutations; ++mutation)
      Compare(MutateText(random, text), index++);
    Compare(EditBytes(random, text), index++);
  }
  std::printf("%d cases, %d accepted, %d differences\n", cases, accepted,
              failures);
  return failures == 0 ? 0 : 1;
}
