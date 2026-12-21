// Checks DecodeVideoRequest, whose body the Rust decoder
// (src/protocol/video_request) reads, with expected results, against one real
// VideoJobService configured with aliases but never ready, so no job is
// created. Each fixed edge case, as JSON and as a multipart form, has its
// expected outcome: the request it builds, field by field, or the status with
// the error's code and message. Bodies from seeded pools of valid members and
// seeded mutations must give the fixed count of each outcome per encoding, as
// the frozen copy of the C++ handler the decoder replaced gave before it was
// retired. The crate's Rust tests cover its rules, its C ABI and allocation
// failures.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/ext/video.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/image/image.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/api/video_api.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"
#include "tests/serving/api/pinned_outcomes.hpp"

void minimax_h3_register(gufo::ext::Registry&);

namespace {

namespace server = gufo::server;
using gufo::test::Printable;
using server::HttpRequest;
using server::HttpResponse;
using server::VideoJobRequest;

enum Cell { kJson, kForm };
constexpr const char* kCellNames[] = {"json", "multipart"};
constexpr const char* kBoundary = "gufoV";

int differences = 0;

std::uint64_t Fnv(const std::vector<std::uint8_t>& bytes) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const auto byte : bytes)
    hash = (hash ^ byte) * 1099511628211ULL;
  return hash;
}

std::string Describe(const VideoJobRequest& request) {
  const auto& p = request.parameters;
  std::string frames;
  for (const int frame : p.selected_frames)
    frames += std::to_string(frame) + ',';
  const auto bytes = [](const std::vector<std::uint8_t>& keyframe) {
    return std::to_string(keyframe.size()) + '/' +
           std::to_string(Fnv(keyframe));
  };
  return "model=" + request.model + " prompt=" + request.prompt +
         " size=" + request.size + " seconds=" + request.seconds +
         " format=" + request.output_format +
         " seed=" + std::to_string(request.seed) + " preset=" + p.preset +
         " internal=" + std::to_string(p.internal_width) + 'x' +
         std::to_string(p.internal_height) +
         " output=" + std::to_string(p.output_width) + 'x' +
         std::to_string(p.output_height) +
         " frames=" + std::to_string(p.frames) +
         " evaluations=" + std::to_string(p.evaluations) +
         " blocks=" + std::to_string(p.active_blocks) +
         " reuse=" + std::to_string(p.reuse_interval) +
         " flags=" + std::to_string(p.row_parallel_attention) +
         std::to_string(p.decode_audio) + std::to_string(p.mux) +
         " selected=" + frames + " first=" + bytes(request.first_frame_bytes) +
         " last=" + bytes(request.last_frame_bytes);
}

struct Harness {
  const server::VideoJobService& service;
  gufo::test::PinnedOutcomes& pinned;
  // Edge cases pin their outcomes; the grid counts classes.
  bool edge = false;

  void Check(Cell cell, const HttpRequest& request, const std::string& label) {
    std::string outcome;
    try {
      const auto decoded = server::DecodeVideoRequest(request, service);
      const auto* job = std::get_if<VideoJobRequest>(&decoded);
      outcome =
          job ? "200 accepted " + Describe(*job)
              : gufo::test::StatusOutcome(std::get<HttpResponse>(decoded));
    } catch (const std::exception& error) {
      outcome = std::string("escaped: ") + error.what();
    }
    const std::string where = std::string(kCellNames[cell]) + ": ";
    if (edge)
      pinned.Edge(request.body, where + label + ": " + outcome);
    else
      pinned.Generated(where, outcome);
  }
};

HttpRequest Post(std::string body, std::string content_type) {
  HttpRequest request;
  request.method = "POST";
  request.path = "/v1/videos";
  request.body = std::move(body);
  if (!content_type.empty())
    request.headers = {{"Content-Type", std::move(content_type)}};
  return request;
}

// Images, encoded once.
std::string Png(std::uint32_t width, std::uint32_t height, bool noise) {
  std::vector<std::uint8_t> rgba(static_cast<std::size_t>(width) * height * 4);
  std::mt19937 random{width};
  for (std::size_t i = 0; i < rgba.size(); ++i)
    rgba[i] =
        i % 4 == 3 ? 255 : static_cast<std::uint8_t>(noise ? random() : i * 37);
  const auto png = gufo::core::EncodePngRgba(width, height, rgba);
  return {png.begin(), png.end()};
}

std::string DataUrl(std::string_view bytes) {
  return "data:image/png;base64," + gufo::core::EncodeBase64(bytes);
}

struct Fixtures {
  std::vector<std::string> valid;  // 16x16, 33x20
  std::string truncated, blob;
  std::vector<std::string> urls;  // JSON texts of `valid` as data URLs
};
Fixtures images;

/// A member: a JSON text, or with `file` the raw bytes of a file part.
struct Member {
  std::string name, value;
  bool file{false};
};
using Members = std::vector<Member>;

std::string Json(const Members& members) {
  std::string out = "{";
  for (const auto& member : members)
    out += (out.size() > 1 ? ",\"" : "\"") + member.name + "\":" + member.value;
  return out + '}';
}

std::string Unquote(const std::string& value) {
  return value.size() >= 2 && value.front() == '"' && value.back() == '"'
             ? value.substr(1, value.size() - 2)
             : value;
}

std::string Part(const std::string& name, std::string_view content, bool file) {
  return std::string("--") + kBoundary +
         "\r\nContent-Disposition: form-data; name=\"" + name + '"' +
         (file ? "; filename=\"f.png\"" : "") + "\r\n\r\n" +
         std::string(content) + "\r\n";
}

/// Text fields hold the JSON string's text, or the JSON text itself.
std::string Form(const Members& members) {
  std::string out;
  for (const auto& member : members)
    out += Part(member.name, member.file ? member.value : Unquote(member.value),
                member.file);
  return out + "--" + kBoundary + "--\r\n";
}

std::string FormType() {
  return std::string("multipart/form-data; boundary=") + kBoundary;
}

struct Generator {
  std::mt19937 random{1506};

  template<class T>
  const T& Pick(const std::vector<T>& values) {
    return values[random() % values.size()];
  }
  bool Chance(int percent) {
    return static_cast<int>(random() % 100) < percent;
  }

  /// A valid body: top-level members and the `gufo` object's members.
  std::pair<Members, Members> Valid(Cell cell) {
    // JSON text and its 24-fps frame count.
    static const std::vector<std::string> durations{
        "\"1\"", "1", "1.0", "1e0", "\"5\"", "5.5", "10", "14.375"};
    static const std::vector<std::string> models{"minimax-h3",
                                                 "minimax-h3-exact",
                                                 "minimax-h3-fast",
                                                 "minimax-h3-dev",
                                                 "minimax-h3-aggressive",
                                                 "minimax-h3-fullres",
                                                 "sora-2",
                                                 "video"};
    static const std::vector<std::string> prompts{
        "\"a red fox\"", "\"a goalkeeper saves a shot\"", "\"caf\\u00e9\""};
    Members top, gufo;
    const auto& model = Pick(models);
    top.push_back({"model", '"' + model + '"'});
    // Form text is bytes; the prompt must reach the request unchanged.
    static const std::vector<std::string> form_prompts{"\"a red fox\"",
                                                       "\xff\xfe caf\xe9"};
    top.push_back({"prompt", Pick(cell == kForm ? form_prompts : prompts)});
    const auto& seconds = Pick(durations);
    top.push_back({"seconds", seconds});
    const int frames = gufo::ext::FindVideoProvider("minimax-h3")
                           ->resolve_duration_frames(Unquote(seconds), nullptr)
                           .value_or(1);
    const bool root =
        model == "minimax-h3" || model == "sora-2" || model == "video";
    const bool dev = model == "minimax-h3-dev" || (root && Chance(25));
    if (dev) {
      top.push_back({"size", "\"256x256\""});
      gufo.push_back({"output_format", "\"ppm\""});
      if (root)
        gufo.push_back({"preset", "\"dev\""});
      if (Chance(50))
        gufo.push_back({"selected_frame", std::to_string(random() % frames)});
    } else if (model == "minimax-h3-fullres" || (root && Chance(30))) {
      if (!root || Chance(70))
        top.push_back({"size", "\"1344x768\""});
    } else if (Chance(60)) {
      top.push_back({"size", "\"512x512\""});
    }
    if (Chance(20))
      gufo.push_back({"output_format", "\"mp4\""});
    if (Chance(40))
      gufo.push_back(
          {"seed", Pick<std::string>({"0", "42", "9007199254740991", "7"})});
    if (Chance(40))
      gufo.push_back({"frames", std::to_string(frames)});
    if (Chance(30)) {
      for (const char* field : {"first_frame", "last_frame"}) {
        if (!Chance(60))
          continue;
        const auto index = random() % images.valid.size();
        if (cell == kForm && Chance(60))
          top.push_back({field, images.valid[index], true});
        else
          top.push_back({field, images.urls[index]});
      }
    }
    if (Chance(20))
      top.push_back({"user", "\"u1\""});
    gufo::test::Shuffle(top, random);
    gufo::test::Shuffle(gufo, random);
    return {top, gufo};
  }

  void Mutate(Members& top, Members& gufo, bool& truncate) {
    static const std::vector<std::string> swaps{"1",  "\"x\"", "true", "[]",
                                                "{}", "-1.5",  "\"\"", "null"};
    static const std::vector<std::string> edges{"-1",
                                                "-0",
                                                "1.5",
                                                "9007199254740991",
                                                "9007199254740992",
                                                "2147483647",
                                                "2147483648",
                                                "0"};
    Members& either = gufo.empty() || Chance(50) ? top : gufo;
    switch (random() % 10) {
      case 0:
        if (!either.empty())
          either.erase(either.begin() + random() % either.size());
        break;
      case 1:
        if (!either.empty())
          either[random() % either.size()].value = "null";
        break;
      case 2:
        if (!either.empty()) {
          auto& member = either[random() % either.size()];
          member = {member.name, Pick(swaps), false};
        }
        break;
      case 3: {
        const std::string key =
            Pick<std::string>({"seed", "frames", "selected_frame", "seconds"});
        auto& target = key == "seconds" ? top : gufo;
        std::erase_if(target, [&](const Member& m) { return m.name == key; });
        target.push_back({key, Pick(edges)});
        break;
      }
      case 4:
        gufo.push_back({"steps", "4"});
        break;
      case 5:
        std::erase_if(gufo, [](const Member& m) { return m.name == "preset"; });
        gufo.push_back(
            {"preset", Pick<std::string>({"\"fast\"", "\"exact\"", "\"dev\"",
                                          "\"fullres\"", "\"exact-1344x768\"",
                                          "\"nope\""})});
        break;
      case 6:
        std::erase_if(
            gufo, [](const Member& m) { return m.name == "output_format"; });
        gufo.push_back({"output_format", "\"gif\""});
        break;
      case 7:
        truncate = true;
        break;
      default:
        // Another valid body's member (twice as likely), so mutated bodies are
        // often accepted.
        const auto fresh = Valid(kJson).first;
        const Member& member = fresh[random() % fresh.size()];
        std::erase_if(top,
                      [&](const Member& m) { return m.name == member.name; });
        top.push_back(member);
        break;
    }
  }
};

/// The body for `cell`, with `gufo` as a member unless it is empty.
std::string Encode(Cell cell, Members top, const Members& gufo) {
  if (!gufo.empty())
    top.push_back({"gufo", Json(gufo)});
  return cell == kJson ? Json(top) : Form(top);
}

void Grid(Harness& harness, Generator& generator, Cell cell) {
  for (int body = 0; body < 150; ++body) {
    const auto [top, gufo] = generator.Valid(cell);
    for (int variant = 0; variant < 8; ++variant) {
      auto mutated_top = top;
      auto mutated_gufo = gufo;
      bool truncate = false;
      if (variant > 0)
        generator.Mutate(mutated_top, mutated_gufo, truncate);
      std::string text = Encode(cell, mutated_top, mutated_gufo);
      if (truncate)
        text.resize(generator.random() % (text.size() + 1));
      harness.Check(
          cell,
          Post(std::move(text),
               cell == kJson ? "application/json" : FormType()),
          "grid " + std::to_string(body) + '.' + std::to_string(variant));
    }
  }
}

const Members kBase{
    {"model", "\"minimax-h3\""}, {"prompt", "\"x\""}, {"seconds", "5"}};

Members With(Members members, const Members& more) {
  for (const auto& member : more) {
    std::erase_if(members,
                  [&](const Member& m) { return m.name == member.name; });
    members.push_back(member);
  }
  return members;
}

void JsonEdges(Harness& harness) {
  harness.edge = true;
  const auto json = [&](const std::string& body, const std::string& label,
                        const std::string& type = "application/json") {
    harness.Check(kJson, Post(body, type), label);
  };
  for (const char* body :
       {"[]", "\"x\"", "5", "{", "", "null", "{}", "{\"model\":1}",
        "{\"model\":\"a\",\"model\":\"b\"}"})
    json(body, std::string("json ") + body);
  for (const auto& more : std::vector<Members>{
           {{"input_reference", "null"}},
           {{"references", "[]"}},
           {{"references", "1"}, {"model", "1"}},
           {{"first_frame", "\"data:image/png;base64,!!!\""}},
           {{"first_frame", "\"data:text/plain;base64," +
                                gufo::core::EncodeBase64(images.valid[0]) +
                                '"'}},
           {{"last_frame", "\"http://x\""}},
           {{"first_frame", "7"}},
           {{"last_frame", "null"}},
           {{"first_frame", '"' + DataUrl(images.truncated) + '"'},
            {"last_frame", "\"http://x\""}},
           {{"last_frame", '"' + DataUrl(images.blob) + '"'}},
           {{"seconds", "1e21"}},
           {{"seconds", "-0"}},
           {{"seconds", "5.50"}},
           {{"seconds", "true"}},
           {{"seconds", "\"\""}},
           {{"model", "\"\""}},
           {{"model", "\"sora-2-pro\""}},
           {{"model", "\"minimax-h3-turbo\""}},
           {{"model", "\"MiniMax-H3\""}},
           {{"size", "null"}},
           {{"prompt", "\"\""}},
           {{"gufo", "[]"}},
           {{"gufo", "{\"seed\":-0}"}},
           {{"gufo", "{\"seed\":1e300}"}},
           {{"gufo", "{\"frames\":121.0}"}},
           {{"gufo", "{\"preset\":null}"}}})
    json(Json(With(kBase, more)), "json " + Json(more));
  // The media type check: C isspace trims, ASCII case folds.
  const std::string body = Json(kBase);
  for (const std::string type :
       {"application/json", " Application/JSON ; charset=utf-8",
        "application/json\v", "\vapplication/json", "application/json\v;x",
        "\fapplication/json\r\n", "\tAPPLICATION/json",
        "\xa0"
        "application/json",
        "application/jsonx", "text/plain", "multipart/mixed", " ", ";",
        "application/json;x", "APPLICATION/JSO"})
    json(body, "type " + Printable(type), type);
  json(body, "no type", "");
}

void FormEdges(Harness& harness) {
  const auto form = [&](const std::string& body, const std::string& label,
                        const std::string& type = FormType()) {
    harness.Check(kForm, Post(body, type), label);
  };
  const Members base{
      {"model", "minimax-h3"}, {"prompt", "x"}, {"seconds", "5"}};
  const auto edge = [&](const Members& more, const std::string& label) {
    form(Form(With(base, more)), label);
  };
  // Form text is bytes and must reach the request byte for byte.
  edge({{"prompt", "\xff\xfe"}}, "prompt ff fe");
  edge({{"prompt", "caf\xe9"}}, "prompt latin-1");
  edge({{"size", "\xff"}}, "size ff");
  edge({{"seconds", "\xff"}}, "seconds ff");
  edge({{"model", "\xff"}}, "model ff");
  {
    Members repeat = base;
    repeat.push_back({"\xff", "a"});
    repeat.push_back({"\xff", "b"});
    form(Form(repeat), "name ff repeated");
  }
  edge({{"gufo", "\xff"}}, "gufo ff");
  edge({{"gufo", "{\"seed\":3}"}}, "gufo object");
  edge({{"gufo", "[1]"}}, "gufo array");
  edge({{"gufo", "{"}}, "gufo invalid");
  edge({{"gufo", "{\"seed\":3}", true}}, "gufo file");
  edge({{"model", "minimax-h3", true}}, "model file");
  edge({{"prompt", "x", true}}, "prompt file");
  edge({{"seconds", "5", true}}, "seconds file");
  edge({{"input_reference", "x"}}, "input_reference");
  edge({{"first_frame", images.valid[1], true}}, "first upload");
  edge({{"last_frame", "", true}}, "empty upload");
  edge({{"first_frame", images.truncated, true}}, "truncated upload");
  edge({{"last_frame", images.blob, true}}, "blob upload");
  edge({{"first_frame", DataUrl(images.valid[0])}}, "text data URL");
  edge({{"first_frame", "http://x"}}, "text http");
  edge({{"other", "x", true}}, "other file");
  // Field limits: 16 fields pass, 17 do not; a repeat before or after a bad
  // `gufo` field.
  Members many = base;
  for (int i = 0; many.size() < 16; ++i)
    many.push_back({"f" + std::to_string(i), "x"});
  form(Form(many), "16 fields");
  many.push_back({"f99", "x"});
  form(Form(many), "17 fields");
  form(Form(With(base, {{"x", "1"}, {"gufo", "{"}})), "bad gufo");
  {
    Members repeat = base;
    repeat.push_back({"prompt", "y"});
    repeat.push_back({"gufo", "{"});
    form(Form(repeat), "repeat before bad gufo");
    Members late = base;
    late.insert(late.begin(), Member{"gufo", "{"});
    late.push_back({"prompt", "y"});
    form(Form(late), "repeat after bad gufo");
  }
  // Malformed forms.
  const std::string body = Form(base);
  form(body, "no boundary", "multipart/form-data");
  form(body, "bad boundary", "multipart/form-data; boundary=");
  form(body, "other boundary", "multipart/form-data; boundary=zz");
  form(body.substr(0, body.size() - 12), "no closing boundary");
  form(std::string("--") + kBoundary + "\r\nContent-Type: x\r\n\r\nx\r\n--" +
           kBoundary + "--\r\n",
       "no name");
  form(std::string("--") + kBoundary + "\r\nbad header\r\n\r\nx\r\n--" +
           kBoundary + "--\r\n",
       "bad headers");
  // An upload one byte over the encoded image limit, built in place.
  std::string large = Form(base);
  large.resize(large.size() - std::string_view(kBoundary).size() - 6);
  large += std::string("--") + kBoundary +
           "\r\nContent-Disposition: form-data; name=\"first_frame\"; "
           "filename=\"f.png\"\r\n\r\n";
  large.append(gufo::core::kMaxEncodedImageBytes + 1, 'x');
  large += std::string("\r\n--") + kBoundary + "--\r\n";
  form(large, "upload 20 MiB + 1");
}

/// Wall time of `repeats` calls of `call`, in milliseconds per call.
template<class F>
double Time(int repeats, F&& call) {
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeats; ++i)
    call();
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
             .count() /
         repeats;
}

/// The two timing bodies, rejected at their last keyframe; per call.
void Timing(const server::VideoJobService& service, int repeats) {
  const std::string first = Png(1024, 1024, true);
  const Members fields{{"model", "minimax-h3"},
                       {"size", "512x512"},
                       {"seconds", "5"},
                       {"prompt", "a fox"},
                       {"first_frame", first, true},
                       {"last_frame", images.blob, true}};
  Members json{{"model", "\"minimax-h3\""},
               {"size", "\"512x512\""},
               {"seconds", "\"5\""},
               {"prompt", "\"a fox\""},
               {"first_frame", '"' + DataUrl(first) + '"'},
               {"last_frame", '"' + DataUrl(images.blob) + '"'}};
  const HttpRequest requests[] = {Post(Json(json), "application/json"),
                                  Post(Form(fields), FormType())};
  for (int cell = 0; cell < 2; ++cell) {
    const auto& request = requests[cell];
    const double now = Time(
        repeats, [&] { (void)server::DecodeVideoRequest(request, service); });
    const auto decoded = server::DecodeVideoRequest(request, service);
    const auto* rejected = std::get_if<HttpResponse>(&decoded);
    if (!rejected || rejected->body.find("'last_frame' is not a decodable") ==
                         std::string::npos) {
      std::printf("timing body %s was not rejected at last_frame\n",
                  kCellNames[cell]);
      ++differences;
    }
    std::printf("timing %s (%zu bytes, %d calls): %.3f ms\n", kCellNames[cell],
                request.body.size(), repeats, now);
  }
}

#include "tests/serving/api/video_request_expected.inc"

}  // namespace

int main(int argc, char** argv) {
  server::Logger::SetLevel(server::LogLevel::kError);
  gufo::ext::Registry registry;
  minimax_h3_register(registry);
  images.valid = {Png(16, 16, false), Png(33, 20, false)};
  images.truncated = images.valid[0].substr(0, images.valid[0].size() / 2);
  images.blob = "1234567";
  for (const auto& png : images.valid)
    images.urls.push_back('"' + DataUrl(png) + '"');
  // Never ready: no storage, inventory or provider runner is touched.
  server::VideoJobServiceOptions options;
  options.model_aliases = {"sora-2", "video"};
  options.validate_model_inventory = false;
  options.runner = [](const auto&, const auto&, auto, void*, auto*,
                      std::string*) { return false; };
  server::VideoJobService service(std::move(options));
  gufo::test::PinnedOutcomes pinned(argc, argv, kEdgeOutcomes, kClasses,
                                    kGeneratedDigest);
  Harness harness{service, pinned};
  Generator generator;
  Grid(harness, generator, kJson);
  Grid(harness, generator, kForm);
  JsonEdges(harness);
  FormEdges(harness);
  // `--timing N` times the two timing bodies N times.
  if (argc == 3 && std::string_view(argv[1]) == "--timing")
    Timing(service, std::stoi(argv[2]));
  return pinned.Finish() == 0 && differences == 0 ? 0 : 1;
}
