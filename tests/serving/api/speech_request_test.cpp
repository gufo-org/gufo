// Compares the speech handler, whose body the Rust decoder
// (src/protocol/speech_request) reads, with a frozen copy of the C++ handler it
// replaced (tests/serving/api/audio_tts_api_reference.cpp). Each body runs on
// both, through POST /v1/audio/speech and ValidateAudioTtsRequest, each with
// its own service and recording runner under the same settings; the responses
// (status, reason, headers, body, logs, streamed bytes) and the synthesis
// request each runner received must match. Bodies come from a seeded grid of
// members, valid ones built for a setting, fixed edge bodies, tree mutations
// and byte edits. The crate's Rust
// tests cover its C ABI and allocation failures.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/tts.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/audio_tts_api.hpp"
#include "src/serving/audio/audio_stream.hpp"
#include "tests/serving/api/audio_tts_api_reference.hpp"

namespace {

namespace ext = gufo::ext;
using gufo::json::Value;
using gufo::server::AudioBuffer;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using gufo::server::TtsService;
using gufo::server::TtsServiceOptions;
using gufo::server::TtsVoicePreset;
using Mode = ext::TtsConditioningMode;

// Cases and accepted cases per setting.
int cases[6] = {};
int accepted[6] = {};
int failures = 0;
// Valid grid bodies use the members their setting accepts.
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

std::string Bits(float value) {
  return std::to_string(std::bit_cast<std::uint32_t>(value));
}

// A service whose runner records the whole synthesis request and returns
// eight fixed samples, streaming them when asked.
struct Side {
  std::string received;
  std::unique_ptr<TtsService> service;

  explicit Side(TtsServiceOptions options) {
    options.runner = [this](const ext::SynthesisRequest& request,
                            const ext::CancellationCheck&,
                            ext::SynthesisResult* result, std::string*) {
      Record(request);
      result->sample_rate = 24000;
      result->code_groups = 16;
      result->codes.assign(32, 7);
      result->samples = {0.0F, 0.1F, -0.1F, 0.2F, -0.2F, 0.3F, -0.3F, 0.4F};
      if (request.on_audio)
        (void)request.on_audio(result->samples);
      return true;
    };
    service = std::make_unique<TtsService>(std::move(options));
  }

  void Record(const ext::SynthesisRequest& request) {
    std::ostringstream out;
    Put(out, "text", request.text);
    Put(out, "speaker", request.speaker);
    Put(out, "language", request.language);
    Put(out, "instruct", request.instruct);
    out << "reference=" << request.reference_audio.sample_rate << '/'
        << request.reference_audio.channels << ':';
    for (const float sample : request.reference_audio.samples)
      out << Bits(sample) << ',';
    out << ';';
    Put(out, "reference_text", request.reference_text);
    const auto& s = request.sampling;
    out << "embedding_only=" << request.speaker_embedding_only
        << ";max_new_tokens=" << request.max_new_tokens
        << ";sample=" << s.sample << ";seed=" << s.seed << ";top_k=" << s.top_k
        << ";temperature=" << Bits(s.temperature) << ";top_p=" << Bits(s.top_p)
        << ";predictor_sample=" << s.predictor_sample
        << ";predictor_top_k=" << s.predictor_top_k
        << ";predictor_temperature=" << Bits(s.predictor_temperature)
        << ";predictor_top_p=" << Bits(s.predictor_top_p)
        << ";repetition_penalty=" << Bits(s.repetition_penalty) << ";\n";
    received += out.str();
  }
};

// Wall time differs between runs.
std::string Normalize(const std::string& log) {
  static const std::regex kWallTime("synthesis_ms=[0-9]+");
  return std::regex_replace(log, kWallTime, "synthesis_ms=N");
}

std::string Describe(HttpResponse response) {
  std::ostringstream out;
  out << response.status << ' ' << response.reason << '\n';
  for (const auto& [name, value] : response.headers)
    out << name << ": " << value << '\n';
  Put(out, "body", response.body);
  Put(out, "log", Normalize(response.log_details));
  if (response.streaming_body) {
    std::string written;
    response.streaming_body([&](std::string_view bytes) {
      written += bytes;
      return true;
    });
    Put(out, "stream", written);
  }
  if (response.stream_log) {
    Put(out, "stream_log", Normalize(response.stream_log->details));
    Put(out, "stream_error", response.stream_log->error_code);
    out << "error_event=" << response.stream_log->error_event_sent << ';';
  }
  return out.str();
}

std::string Run(Side& side, bool rust, const HttpRequest& request) {
  namespace reference = gufo::server::audio_tts_api_reference;
  side.received.clear();
  std::string result;
  try {
    result = Describe(
        rust ? gufo::server::HandleAudioTtsApiRequest(request, *side.service)
             : reference::HandleAudioTtsApiRequest(request, *side.service));
    result +=
        "\nvalidate:" +
        Describe(
            rust ? gufo::server::ValidateAudioTtsRequest(request, *side.service)
                 : reference::ValidateAudioTtsRequest(request, *side.service));
  } catch (const std::exception& error) {
    result += std::string("exception: ") + error.what();
  }
  return result + side.received;
}

// ---------------------------------------------------------------------------
// Settings.

std::string Wav(std::uint16_t channels) {
  std::string out = "RIFF";
  const auto u32 = [&](std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8)
      out.push_back(static_cast<char>((value >> shift) & 0xFFU));
  };
  const auto u16 = [&](std::uint16_t value) {
    out.push_back(static_cast<char>(value & 0xFFU));
    out.push_back(static_cast<char>(value >> 8U));
  };
  const std::uint32_t data = 8;
  u32(36 + data);
  out += "WAVEfmt ";
  u32(16);
  u16(1);
  u16(channels);
  u32(16000);
  u32(16000U * channels * 2U);
  u16(static_cast<std::uint16_t>(channels * 2U));
  u16(16);
  out += "data";
  u32(data);
  for (const std::uint16_t sample : {0x0000, 0x4000, 0xC000, 0x7FFF})
    u16(sample);
  return out;
}

struct Setting {
  const char* name;
  std::unique_ptr<Side> reference;
  std::unique_ptr<Side> rust;
};

TtsServiceOptions Options(ext::TtsConditioningCapabilities conditioning,
                          std::vector<std::string> voices,
                          std::map<std::string, TtsVoicePreset> presets) {
  return {
      .model_root = {},
      .projector_path = {},
      .provider_options = {},
      .native_context_tokens = 4096,
      .validate_model = false,
      .sample_rate = 24000,
      .variant = ext::TtsVariant::kCustomVoice,
      .conditioning = std::move(conditioning),
      .model_id = "qwen3-tts-test",
      .model_aliases = {"alias"},
      .voices = std::move(voices),
      .voice_presets = std::move(presets),
      .runner = {},
      .concurrent = false,
  };
}

std::vector<Setting> MakeSettings() {
  AudioBuffer audio{
      .sample_rate = 16000, .channels = 1, .samples = {0.25F, -0.25F, 0.5F}};
  const std::map<std::string, TtsVoicePreset> presets = {
      {"it",
       {.reference_audio = audio,
        .reference_text = "ciao",
        .speaker_embedding_only = false,
        .language = "italian"}},
      {"emb",
       {.reference_audio = audio,
        .reference_text = {},
        .speaker_embedding_only = true,
        .language = {}}}};
  const ext::TtsConditioningCapabilities hybrid{
      .unconditioned = true,
      .require_voice = false,
      .default_voice = "missing",
      .reference_audio = Mode::kOptional,
      .reference_presets = false,
      .instructions = Mode::kUnsupported,
  };
  const auto defaults = [](ext::TtsVariant variant) {
    return ext::DefaultTtsConditioningCapabilities(variant);
  };
  const std::vector<std::pair<const char*, TtsServiceOptions>> options = {
      {"custom", Options(defaults(ext::TtsVariant::kCustomVoice),
                         {"vivian", "ryan"}, {})},
      {"design", Options(defaults(ext::TtsVariant::kVoiceDesign), {}, {})},
      {"base", Options(defaults(ext::TtsVariant::kBase), {}, presets)},
      {"hybrid", Options(hybrid, {"zeta", "alpha"}, {})},
      {"no-voices", Options(defaults(ext::TtsVariant::kCustomVoice), {}, {})},
      {"unsupported-preset",
       Options(hybrid, {"alpha", "it"}, {{"it", presets.at("it")}})},
  };
  std::vector<Setting> out;
  for (const auto& [name, setting] : options)
    out.push_back({name, std::make_unique<Side>(setting),
                   std::make_unique<Side>(setting)});
  return out;
}

std::vector<Setting>& Settings() {
  static std::vector<Setting> settings = MakeSettings();
  return settings;
}
// The grid runs under the first four settings; edge bodies under all.
constexpr std::size_t kGridSettings = 4;

void Compare(const std::string& body, std::size_t setting_index) {
  Setting& setting = Settings()[setting_index];
  const HttpRequest request{
      .method = "POST",
      .path = "/v1/audio/speech",
      .query = {},
      .body = body,
      .headers = {{"Content-Type", "application/json"}},
      .is_cancelled = {},
  };
  ++cases[setting_index];
  const std::string expected = Run(*setting.reference, false, request);
  const std::string actual = Run(*setting.rust, true, request);
  if (expected.starts_with("200 "))
    ++accepted[setting_index];
  if (expected != actual) {
    if (++failures <= 10)
      std::printf("DIFFERENCE %s\nbody: %s\nreference: %s\nrust: %s\n",
                  setting.name, Printable(body).c_str(),
                  Printable(expected, 2000).c_str(),
                  Printable(actual, 2000).c_str());
  }
}

// ---------------------------------------------------------------------------
// The grid: one choice per member, valid spellings first.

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

std::string Quote(const std::string& text) {
  return '"' + text + '"';
}

std::string Member(std::mt19937_64& random, const char* name,
                   const Dimension& dimension) {
  return random() % 2 == 0 ? std::string()
                           : Quote(name) + ':' + Pick(random, dimension);
}

const std::string kLong = std::string(16384, 'a');

std::vector<std::string> Strings(std::initializer_list<std::string> texts) {
  std::vector<std::string> out;
  for (const auto& text : texts)
    out.push_back(Quote(text));
  return out;
}

const Dimension kModels = {Strings({"qwen3-tts", "qwen3-tts-test", "alias"}),
                           {R"("other")", "1", "null"}};
const Dimension kInputs = {
    Strings({"hello", kLong, kLong.substr(2) + "\xC3\xA9"}),
    {R"("")", Quote(kLong + "a"), Quote(kLong.substr(1) + "\xC3\xA9"),
     Quote(kLong.substr(1) + "\\u00e9"), "1", "null"}};
const Dimension kVoices = {Strings({"vivian", "ryan", "voice-design", "emb",
                                    "it", "voice-clone", "alpha", "zeta"}),
                           {"null", R"("unknown")", "1"}};
const Dimension kTexts = {Strings({"", "speak softly"}), {"null", "1"}};
const Dimension kReferenceAudio = {
    {Quote(gufo::server::EncodeAudioBase64(Wav(1)))},
    {Quote(gufo::server::EncodeAudioBase64(Wav(2))), R"("!!!")",
     Quote(gufo::server::EncodeAudioBase64("hello world!")), "null"}};
const Dimension kReferenceText = {Strings({"", "the text"}), {"null", "1"}};
const Dimension kCloneModes = {Strings({"icl", "speaker_embedding_only"}),
                               {R"("other")", "null"}};
const Dimension kStreamFormats = {Strings({"audio", "sse"}),
                                  {R"("other")", "null"}};
const Dimension kResponseFormats = {Strings({"wav", "pcm"}),
                                    {R"("mp3")", "null", "1"}};
const Dimension kSpeeds = {{"1", "1.0", "1e0"},
                           {"-0", "0.5", R"("1")", "null"}};
const Dimension kMaxNewTokens = {{"1", "8192"},
                                 {"0", "8193", "1.5", "-0", "null"}};
const Dimension kSeeds = {{"0", "4294967295"}, {"4294967296", "-1"}};
const Dimension kBools = {{"true", "false"}, {"0", "null"}};
const Dimension kTopK = {{"0", "50", "4294967295"}, {"4294967296"}};
const Dimension kTemperatures = {{"0.9", "3.4028235e38"},
                                 {"0", "1e-46", "3.5e38", "1e39"}};
const Dimension kTopP = {{"1", "1.00000001", "0.5"}, {"1.0000001"}};

// The voices each grid setting accepts; "" omits the member.
const std::vector<std::string> kSettingVoices[kGridSettings] = {
    {"vivian", "ryan"},
    {"", "voice-design"},
    {"", "voice-clone", "it", "emb"},
    {"", "zeta", "alpha"}};

// The voice, instructions, reference and format members: any spelling, or
// ones `setting` accepts.
void Conditioning(std::mt19937_64& random, std::size_t setting,
                  std::vector<std::string>& members) {
  const auto add = [&](const char* name, const Dimension& dimension) {
    members.push_back(Member(random, name, dimension));
  };
  if (!valid_only) {
    add("voice", kVoices);
    add("language", kTexts);
    add("instructions", kTexts);
    if (random() % 3 == 0)
      add("reference_audio", kReferenceAudio);
    if (random() % 3 == 0)
      add("reference_text", kReferenceText);
    if (random() % 4 == 0)
      add("voice_clone_mode", kCloneModes);
    add("stream_format", kStreamFormats);
    add("response_format", kResponseFormats);
    return;
  }
  const auto& voices = kSettingVoices[setting];
  const std::string& voice = voices[random() % voices.size()];
  if (!voice.empty())
    members.push_back(R"("voice":)" + Quote(voice));
  add("language", kTexts);
  // VoiceDesign requires instructions; the hybrid refuses non-empty ones.
  if (setting == 1)
    members.push_back(R"("instructions":"speak softly")");
  else
    add("instructions", setting == 3 ? Dimension{{R"("")"}, {}} : kTexts);
  // Base clones unless the voice is a preset; the hybrid may clone.
  const bool preset = voice == "it" || voice == "emb";
  if ((setting == 2 && !preset) || (setting == 3 && random() % 2 == 0)) {
    members.push_back(R"("reference_audio":)" + kReferenceAudio.valid[0]);
    if (random() % 2 == 0) {
      members.emplace_back(R"("voice_clone_mode":"speaker_embedding_only")");
      add("reference_text", kReferenceText);
    } else {
      add("voice_clone_mode", {{R"("icl")"}, {}});
      members.emplace_back(R"("reference_text":"the text")");
    }
  }
  // SSE requires PCM.
  members.push_back(Member(random, "stream_format", kStreamFormats));
  add("response_format", members.back().ends_with(R"("sse")")
                             ? Dimension{{R"("pcm")"}, {}}
                             : kResponseFormats);
}

std::string Body(std::mt19937_64& random, std::size_t setting) {
  std::vector<std::string> members = {
      valid_only ? R"("model":)" + Pick(random, kModels)
                 : Member(random, "model", kModels),
      valid_only || random() % 4 != 0 ? R"("input":)" + Pick(random, kInputs)
                                      : std::string()};
  Conditioning(random, setting, members);
  for (const auto& [name, dimension] :
       std::initializer_list<std::pair<const char*, const Dimension&>>{
           {"speed", kSpeeds},
           {"max_new_tokens", kMaxNewTokens},
           {"seed", kSeeds},
           {"greedy", kBools},
           {"subtalker_dosample", kBools},
           {"top_k", kTopK},
           {"subtalker_top_k", kTopK},
           {"temperature", kTemperatures},
           {"subtalker_temperature", kTemperatures},
           {"repetition_penalty", kTemperatures},
           {"top_p", kTopP},
           {"subtalker_top_p", kTopP}})
    members.push_back(Member(random, name, dimension));
  return Join(members);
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

std::vector<std::string> EdgeBodies() {
  std::vector<std::string> bodies;
  const auto body = [&](const std::string& members) {
    bodies.push_back(R"({"model":"qwen3-tts","input":"hi")" + members + '}');
  };
  // The 16 KiB limit counts unescaped UTF-8 bytes.
  for (const std::string& input :
       {kLong, kLong + "a", kLong.substr(1) + "\xC3\xA9",
        kLong.substr(2) + "\xC3\xA9", kLong.substr(1) + "\\u00e9",
        kLong.substr(2) + "\\u00e9", kLong.substr(1) + "\\n"})
    bodies.push_back(R"({"model":"qwen3-tts","input":")" + input + "\"}");
  // The order of the top-level checks.
  bodies.push_back(R"({"model":"other","input":")" + kLong + "a\"}");
  bodies.push_back(R"({"model":"qwen3-tts","voice":"unknown","input":")" +
                   kLong + "a\"}");
  bodies.push_back(R"({"model":"other","input":""})");
  bodies.push_back(R"({"model":1,"input":"","voice":"unknown"})");
  bodies.push_back(R"({"model":"qwen3-tts","input":"","voice":1})");
  bodies.push_back(R"({"input":"hi"})");
  bodies.push_back(R"({"model":"qwen3-tts"})");
  // Every conditioning error, and the order between them.
  const std::string wav = Quote(gufo::server::EncodeAudioBase64(Wav(1)));
  for (
      const std::string& members : {
          std::string(),
          std::string(R"(,"voice":"unknown")"),
          std::string(R"(,"voice":"unknown","language":1)"),
          std::string(R"(,"language":1)"),
          std::string(R"(,"language":null)"),
          std::string(R"(,"instructions":1,"language":1)"),
          std::string(R"(,"instructions":"")"),
          std::string(R"(,"instructions":"calm")"),
          std::string(R"(,"instructions":null)"),
          std::string(R"(,"reference_audio":null)"),
          std::string(R"(,"reference_text":"t")"),
          std::string(R"(,"voice_clone_mode":"icl")"),
          std::string(R"(,"voice_clone_mode":"other","reference_text":1)"),
          std::string(R"(,"reference_audio":1,"voice_clone_mode":"x")"),
          R"(,"reference_audio":)" + wav,
          R"(,"reference_audio":)" + wav + R"(,"reference_text":"")",
          R"(,"reference_audio":)" + wav + R"(,"reference_text":1)",
          R"(,"reference_audio":)" + wav +
              R"(,"reference_text":1,"voice_clone_mode":"speaker_embedding_only")",
          R"(,"reference_audio":)" + wav +
              R"(,"voice_clone_mode":"speaker_embedding_only")",
          R"(,"reference_audio":)" + wav + R"(,"reference_text":"t")",
          std::string(R"(,"reference_audio":"!!!","reference_text":"t")"),
          std::string(
              R"(,"reference_audio":"!!!","reference_text":"t","speed":2)"),
      }) {
    body(members);
    for (const char* voice : {"vivian", "voice-design", "voice-clone", "alpha",
                              "zeta", "emb", "it"})
      body(std::string(R"(,"voice":")") + voice + '"' + members);
  }
  // A preset with each reference field, null included, and its language.
  for (const char* voice : {"it", "emb"}) {
    for (const std::string& members :
         {std::string(R"(,"reference_audio":null)"),
          std::string(R"(,"reference_text":null)"),
          std::string(R"(,"voice_clone_mode":null)"),
          R"(,"reference_audio":)" + wav,
          std::string(R"(,"reference_text":"t")"),
          std::string(R"(,"voice_clone_mode":"icl")"),
          std::string(R"(,"language":"german")"),
          std::string(R"(,"language":"")"),
          std::string(R"(,"stream_format":"sse")")})
      body(std::string(R"(,"voice":")") + voice + '"' + members);
  }
  for (const char* text :
       {"", "[]", "null", "\"x\"", "{}", " {} ", R"({"voice":"a","voice":"b"})",
        "{\"model\":\"qwen3-tts\",\"input\":\"\xFF\"}"})
    bodies.emplace_back(text);
  return bodies;
}

}  // namespace

int main() {
  std::mt19937_64 random(1506);
  constexpr int kBodies = 800;
  for (const std::string& body : EdgeBodies())
    for (std::size_t setting = 0; setting < Settings().size(); ++setting)
      Compare(body, setting);
  // Each round builds three valid bodies for one setting and one body of any
  // spellings. The valid bodies and their edits run under that setting, and
  // so does the other body, which in every other cycle of rounds also runs
  // under the other grid settings.
  for (int body = 0; body < kBodies; ++body) {
    const std::size_t setting = body % kGridSettings;
    valid_only = true;
    const std::string first = Body(random, setting);
    const std::string second = Body(random, setting);
    const std::string third = Body(random, setting);
    valid_only = false;
    const std::string any = Body(random, setting);
    for (const std::string& text :
         {first, second, third, MutateText(random, first),
          MutateText(random, second), EditBytes(random, third), any})
      Compare(text, setting);
    for (std::size_t other = 0; other < kGridSettings; ++other)
      if (other != setting && body % 8 < 4)
        Compare(any, other);
  }
  int total = 0;
  for (std::size_t setting = 0; setting < Settings().size(); ++setting) {
    std::printf("%s: %d cases, %d accepted\n", Settings()[setting].name,
                cases[setting], accepted[setting]);
    total += cases[setting];
  }
  std::printf("%d cases, %d differences\n", total, failures);
  return failures == 0 ? 0 : 1;
}
