// What a finished request reports: usage, timings, /metrics and the trace.

#include <filesystem>
#include <fstream>
#include <map>
#include <set>

#include "src/platform/os/os_info.hpp"
#include "src/runtime/logging/trace.hpp"
#include "tests/serving/text/inference_backend_test_support.hpp"

namespace {

using gufo::json::Value;

const std::vector<std::string> kThoughtThenText{"<think>",  "a",  "b",
                                                "</think>", "ok", "."};

/// The members of a buffered reply, or what a stream's last events carry.
struct Report {
  Value usage;
  Value timings;
};

Report ReadReport(const TextRoute& route, const Reply& reply, bool stream) {
  Report report;
  const auto take = [&](const Value& from) {
    if (const auto* usage = from.find("usage"); usage && usage->size() != 0)
      report.usage = *usage;
    if (const auto* timings = from.find("timings"))
      report.timings = *timings;
  };
  if (!stream) {
    take(reply.json());
    return report;
  }
  for (const auto& event : reply.events()) {
    if (route.path == "/v1/responses") {
      if (event.member_str("type") == "response.completed")
        take(*event.find("response"));
    } else {
      take(event);
    }
  }
  return report;
}

std::set<std::string> Names(const Value& object) {
  std::set<std::string> names;
  for (const auto& [name, value] : object.members())
    names.insert(name);
  return names;
}

double Number(const Value& object, std::string_view name) {
  const auto* value = object.find(std::string(name));
  REQUIRE_MESSAGE(value != nullptr, std::string(name));
  return value->as_double();
}

void CheckNumbers(const Value& object,
                  const std::map<std::string, double>& expected) {
  for (const auto& [name, value] : expected) {
    CAPTURE(name);
    CHECK(Number(object, name) == value);
  }
}

/// The `/metrics` samples `during` changed, by how much.
std::map<std::string, double> MetricChanges(
    Serve& serve, const std::function<void()>& during) {
  const auto read = [&] {
    std::map<std::string, double> samples;
    std::istringstream lines(serve.Get("/metrics").body);
    for (std::string line; std::getline(lines, line);)
      if (!line.empty() && line.front() != '#')
        samples[line.substr(0, line.rfind(' '))] =
            std::stod(line.substr(line.rfind(' ') + 1));
    return samples;
  };
  const auto before = read();
  during();
  std::map<std::string, double> changes;
  for (const auto& [name, value] : read()) {
    const auto old = before.find(name);
    changes[name] = value - (old == before.end() ? 0 : old->second);
  }
  return changes;
}

TEST_CASE("EveryRouteReportsTheTokenCounts") {
  Serve serve;
  serve.control->snapshots = true;
  serve.control->output_pieces = kThoughtThenText;
  serve.runner->initial = Phase::kAuto;
  serve.Start();
  TextRunnerToken label = 10;
  for (const auto& route : kTextRoutes) {
    for (const bool stream : {false, true}) {
      const auto prompt = std::to_string(label++) + " 1 2 3 4 5 6 8";
      const bool openai = route.path == "/v1/chat/completions" ||
                          route.path == "/v1/completions";
      const auto body = TextBody(
          route, prompt, 10, stream,
          stream && openai ? R"(,"stream_options":{"include_usage":true})"
                           : "");
      // The second request finds the whole prompt in the cache.
      for (const double cached : {0.0, 8.0}) {
        CAPTURE(route.path);
        CAPTURE(stream);
        CAPTURE(cached);
        const auto reply = serve.Post(route.path, body);
        REQUIRE(reply.status == 200);
        const auto report = ReadReport(route, reply, stream);
        const auto& usage = report.usage;
        if (route.path == "/v1/messages") {
          CheckNumbers(usage, {{"input_tokens", 8 - cached},
                               {"cache_read_input_tokens", cached},
                               {"output_tokens", 6}});
          continue;
        }
        if (route.path == "/v1/responses") {
          CheckNumbers(usage, {{"input_tokens", 8},
                               {"output_tokens", 6},
                               {"total_tokens", 14}});
          CHECK(Number(*usage.find("input_tokens_details"), "cached_tokens") ==
                cached);
          CHECK(Number(*usage.find("output_tokens_details"),
                       "reasoning_tokens") == 2);
        } else {
          CheckNumbers(usage, {{"prompt_tokens", 8},
                               {"completion_tokens", 6},
                               {"total_tokens", 14},
                               {"cached_tokens", cached}});
          CHECK(Number(*usage.find("prompt_tokens_details"), "cached_tokens") ==
                cached);
        }
        if (route.path == "/v1/chat/completions")
          CHECK(Number(*usage.find("completion_tokens_details"),
                       "reasoning_tokens") == 2);
        CheckNumbers(report.timings, {{"prompt_n", 8 - cached},
                                      {"predicted_n", 6},
                                      {"cache_n", cached}});
      }
    }
  }
}

TEST_CASE("ChatUsageDescribesThePromptWork") {
  Serve serve;
  serve.control->snapshots = true;
  serve.control->prefill_capacity = 3;
  serve.control->output_pieces = kThoughtThenText;
  serve.Start();
  const auto& chat = kTextRoutes[0];
  const auto ask = [&] {
    return ReadReport(
        chat, serve.Post(chat.path, TextBody(chat, "7 1 2 3 4 5 6 8", 10)),
        false);
  };
  const auto cold = ask();
  const auto& gufo = *cold.usage.find("gufo");
  const std::set<std::string> always{"component_cache",
                                     "cache_hit",
                                     "cache_restore_bytes",
                                     "cache_snapshot_bytes",
                                     "cache_disk_queued_bytes",
                                     "cache_shared_bytes",
                                     "cache_restore_ms",
                                     "cache_snapshot_ms",
                                     "cache_disk_enqueue_ms",
                                     "cache_disk_hit",
                                     "draft_rounds",
                                     "prefill_tokens",
                                     "prefill_chunks",
                                     "active_decode_prefill_chunks",
                                     "max_prefill_chunk_tokens",
                                     "max_prefill_layer_groups",
                                     "prefill_yield_rounds",
                                     "queue_depth_at_submit",
                                     "client_queue_depth_at_submit",
                                     "resident_requests_at_admission",
                                     "requested_logical_concurrency",
                                     "physical_execution_width",
                                     "queue_ms",
                                     "shared_prefix_wait_ms",
                                     "prefill_ms",
                                     "decode_ms",
                                     "ttft_ms",
                                     "mean_inter_token_ms",
                                     "max_inter_token_ms",
                                     "execution_plan"};
  auto missed = always;
  missed.insert({"cache_miss_reason", "cache_common_prefix_tokens",
                 "cache_checkpoint_tokens"});
  CHECK(Names(gufo) == missed);
  CHECK(!gufo.find("cache_hit")->as_bool());
  CHECK(gufo.member_str("cache_miss_reason") == "no_checkpoint");
  CHECK(gufo.member_str("execution_plan") == "serial-c1");
  // 3, 3 and 2 tokens.
  CheckNumbers(gufo, {{"prefill_tokens", 8},
                      {"prefill_chunks", 3},
                      {"max_prefill_chunk_tokens", 3},
                      {"active_decode_prefill_chunks", 0},
                      {"max_prefill_layer_groups", 1},
                      {"prefill_yield_rounds", 0},
                      {"cache_restore_bytes", 0},
                      {"cache_common_prefix_tokens", 0},
                      {"cache_checkpoint_tokens", 0},
                      {"queue_depth_at_submit", 1},
                      {"client_queue_depth_at_submit", 1},
                      {"resident_requests_at_admission", 1},
                      {"requested_logical_concurrency", 1},
                      {"physical_execution_width", 1}});
  CHECK(Number(gufo, "cache_snapshot_bytes") > 0);
  CHECK(Number(gufo, "prefill_ms") > 0);
  CHECK(Number(gufo, "decode_ms") > 0);
  CHECK(Number(gufo, "queue_ms") > 0);
  CHECK(Number(gufo, "ttft_ms") >= Number(gufo, "queue_ms"));
  CHECK(Number(gufo, "max_inter_token_ms") >=
        Number(gufo, "mean_inter_token_ms"));
  CHECK(Number(cold.timings, "prompt_ms") == Number(gufo, "prefill_ms"));
  CHECK(Number(cold.timings, "predicted_ms") == Number(gufo, "decode_ms"));
  CHECK(Number(cold.timings, "prompt_per_second") ==
        doctest::Approx(8000 / Number(gufo, "prefill_ms")));
  CHECK(Number(cold.timings, "predicted_per_second") ==
        doctest::Approx(6000 / Number(gufo, "decode_ms")));

  const auto warm = ask();
  const auto& reused = *warm.usage.find("gufo");
  CHECK(Names(reused) == always);
  CHECK(reused.find("cache_hit")->as_bool());
  CHECK(!reused.find("cache_disk_hit")->as_bool());
  CheckNumbers(reused, {{"prefill_tokens", 0},
                        {"prefill_chunks", 0},
                        {"max_prefill_chunk_tokens", 0},
                        {"prefill_ms", 0}});
  CHECK(Number(reused, "cache_restore_bytes") > 0);
  CHECK(Number(reused, "cache_restore_ms") > 0);
  CHECK(reused.find("component_cache")->member_str("reuse") == "ram");
}

TEST_CASE("DraftsReachUsageTimingsAndMetrics") {
  Serve serve;
  serve.control->multi_token_decode = true;
  serve.control->output_pieces = kThoughtThenText;
  serve.Start();
  const auto& chat = kTextRoutes[0];
  Report report;
  const auto changes = MetricChanges(serve, [&] {
    report = ReadReport(
        chat, serve.Post(chat.path, TextBody(chat, "7 1 2", 10)), false);
  });
  // Rounds of three tokens, three tokens and the stop; the scripted runner
  // reports four drafts with three accepted, and two copies with one accepted,
  // for each.
  CheckNumbers(report.usage,
               {{"draft_tokens", 12}, {"draft_tokens_accepted", 9}});
  CheckNumbers(*report.usage.find("gufo"), {{"draft_rounds", 3}});
  CheckNumbers(report.timings, {{"draft_rounds", 3},
                                {"draft_n", 12},
                                {"draft_n_accepted", 9},
                                {"lookup_n", 6},
                                {"lookup_n_accepted", 3}});
  const std::map<std::string, double> expected{
      {"llamacpp:spec_decode_num_drafts_total", 3},
      {"llamacpp:spec_decode_num_draft_tokens_total", 12},
      {"llamacpp:spec_decode_num_accepted_tokens_total", 9},
      {"gufo_spec_lookup_tokens_total", 6},
      {"gufo_spec_lookup_accepted_tokens_total", 3},
      {R"(gufo_slot_draft_tokens_total{slot="0"})", 12},
      {R"(gufo_slot_draft_accepted_tokens_total{slot="0"})", 9}};
  for (const auto& [name, value] : expected) {
    CAPTURE(name);
    CHECK(changes.at(name) == value);
  }
}

TEST_CASE("WaitingRequestsReportTheirQueue") {
  Serve serve;
  serve.control->block_advance_label = 1;
  serve.Start();
  const auto& chat = kTextRoutes[0];
  auto held = std::async(std::launch::async, [&] {
    return serve.Post(chat.path, TextBody(chat, "1", 2));
  });
  serve.control->WaitForAdvance(1);
  std::vector<std::future<Reply>> waiting;
  // The third request is its client's first, and the queue's second.
  for (const auto& [prompt, client] :
       {std::pair{"2", "10.0.0.2"}, std::pair{"3", "10.0.0.3"}}) {
    waiting.push_back(std::async(std::launch::async, [&, prompt, client] {
      return serve.Post(chat.path, TextBody(chat, prompt, 1),
                        "X-Forwarded-For: " + std::string(client) + "\r\n");
    }));
    const auto queued = static_cast<std::int64_t>(waiting.size());
    CHECK(Eventually(
        [&] { return gufo::server::testing::RequestsDeferred() == queued; }));
  }
  serve.control->ReleaseAdvance();
  CHECK(held.get().status == 200);
  double depth = 1;
  for (auto& reply : waiting) {
    const auto report = ReadReport(chat, reply.get(), false);
    CheckNumbers(*report.usage.find("gufo"),
                 {{"queue_depth_at_submit", depth++},
                  {"client_queue_depth_at_submit", 1},
                  {"resident_requests_at_admission", 1}});
  }
}

TEST_CASE("PromptsBesideADecoderSaySo") {
  Serve serve;
  serve.control->block_advance_label = 1;
  serve.control->prefill_capacity = 3;
  serve.Start({.sessions = 2});
  const auto& chat = kTextRoutes[0];
  auto decoder = std::async(std::launch::async, [&] {
    return serve.Post(chat.path, TextBody(chat, "1", 100));
  });
  serve.control->WaitForAdvance(1);
  auto beside = std::async(std::launch::async, [&] {
    return serve.Post(chat.path, TextBody(chat, "2 1 2 3 4 5 6 8", 1));
  });
  CHECK(Eventually(
      [] { return gufo::server::testing::RequestsDeferred() == 1; }));
  serve.control->ReleaseAdvance();
  const auto report = ReadReport(chat, beside.get(), false);
  CheckNumbers(*report.usage.find("gufo"),
               {{"prefill_chunks", 3},
                {"active_decode_prefill_chunks", 3},
                {"resident_requests_at_admission", 2},
                {"requested_logical_concurrency", 2}});
  CHECK(decoder.get().status == 200);
}

TEST_CASE("MetricsCountWholeRequests") {
  Serve serve;
  serve.control->snapshots = true;
  serve.control->output_pieces = kThoughtThenText;
  serve.Start();
  const auto& completion = kTextRoutes[1];
  const auto run = [&](std::size_t max_tokens, std::string_view extra = {}) {
    const auto body =
        TextBody(completion, "7 1 2 3 4 5 6 8", max_tokens, false, extra);
    CHECK(serve.Post(completion.path, body).status == 200);
  };
  const auto changes = MetricChanges(serve, [&] {
    run(10);
    run(2);
    run(10, R"(,"cache_prompt":false)");
  });
  // Two whole replies of six tokens and one cut at two; the second prompt
  // comes from the cache, the third does not ask it.
  const std::map<std::string, double> expected{
      {"gufo_prompt_tokens_total", 24},
      {"llamacpp:prompt_tokens_total", 16},
      {"llamacpp:prompt_tokens_cached_total", 8},
      {"gufo_prefix_cache_queries_total", 16},
      {"gufo_prefix_cache_hits_total", 8},
      {"llamacpp:tokens_predicted_total", 14},
      {R"(gufo_request_success_total{finished_reason="stop"})", 2},
      {R"(gufo_request_success_total{finished_reason="length"})", 1},
      {"gufo_request_queue_seconds_count", 3},
      {"gufo_time_to_first_token_seconds_count", 3},
      {"gufo_e2e_request_latency_seconds_count", 3},
      {"gufo_time_per_output_token_seconds_count", 3},
      {"gufo_inter_token_latency_seconds_count", 11},
      {"gufo_request_prefill_time_seconds_count", 3},
      {"gufo_request_decode_time_seconds_count", 3},
      {"gufo_request_prompt_tokens_sum", 24},
      {"gufo_request_generation_tokens_sum", 14},
      {"gufo_request_params_n_sum", 3},
      {"gufo_request_params_max_tokens_sum", 22},
      {R"(gufo_slot_prompt_tokens_total{slot="0"})", 16},
      {R"(gufo_slot_generated_tokens_total{slot="0"})", 14},
      {"llamacpp:requests_processing", 0},
      {"llamacpp:requests_deferred", 0}};
  for (const auto& [name, value] : expected) {
    CAPTURE(name);
    CHECK(changes.at(name) == value);
  }
  for (const auto* name : {"llamacpp:prompt_seconds_total",
                           "llamacpp:tokens_predicted_seconds_total",
                           R"(gufo_slot_prefill_seconds_total{slot="0"})",
                           R"(gufo_slot_decode_seconds_total{slot="0"})"}) {
    CAPTURE(name);
    CHECK(changes.at(name) > 0);
  }
}

TEST_CASE("TraceFollowsARequestByItsId") {
  namespace fs = std::filesystem;
  using gufo::server::Trace;
  Serve serve;
  serve.control->snapshots = true;
  serve.control->output_pieces = kThoughtThenText;
  serve.control->throw_advance_label = 9;
  serve.runner->initial = Phase::kAuto;
  const auto path = fs::temp_directory_path() /
                    ("gufo-backend-trace-" +
                     std::to_string(gufo::platform::ProcessId()) + ".jsonl");
  fs::remove(path);
  REQUIRE(!Trace::Open(path.string()).has_value());
  serve.Start();
  const auto& chat = kTextRoutes[0];
  const auto sampled = TextBody(
      chat, "7 8", 7, false,
      R"(,"temperature":0.7,"top_k":4,"top_p":0.5,"min_p":0.1,"seed":9,"frequency_penalty":0.25,"presence_penalty":0.75,"repeat_penalty":1.5,"repeat_last_n":32,"stop":["k."])");
  const auto stopped = serve.Post(chat.path, sampled);
  const auto whole = serve.Post(chat.path, TextBody(chat, "7 8", 10, true));
  const auto failed = serve.Post(chat.path, TextBody(chat, "9", 5));
  serve.http.reset();
  Trace::Close();
  CHECK(stopped.status == 200);
  CHECK(whole.status == 200);
  CHECK(failed.status == 500);

  // By request and event.
  std::map<std::string, std::map<std::string, Value>> records;
  {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
      auto record = gufo::json::parse(line);
      const auto request = record.member_str("request");
      records[request][record.member_str("event")] = std::move(record);
    }
  }
  fs::remove(path);
  REQUIRE(records.size() == 3);
  for (const auto* reply : {&stopped, &whole, &failed})
    REQUIRE(records.at(reply->header("X-Request-Id")).size() == 3);

  const auto& first = records.at(stopped.header("X-Request-Id"));
  CHECK(first.at("request").member_str("body") == sampled);
  CHECK(first.at("response").member_str("body") == stopped.body);
  const auto& generation = first.at("generation");
  CHECK(generation.member_str("prompt") == "7,8");
  CHECK(generation.member_str("initial_output_state") == "auto");
  CHECK(generation.find("reasoning")->member_str("open") == "<think>");
  CHECK(generation.find("reasoning")->member_str("close") == "</think>");
  CHECK(generation.member_str("finish") == "stop_sequence");
  CHECK(generation.member_str("stop_sequence") == "k.");
  CHECK(generation.member_str("output") == "<think>ab</think>o");
  CHECK(generation.member_str("cache") == "miss");
  CHECK(generation.member_str("cache_miss_reason") == "no_checkpoint");
  CHECK(generation.find("error") == nullptr);
  CHECK(generation.find("stop_token") == nullptr);
  CheckNumbers(generation, {{"max_tokens", 7},
                            {"prompt_tokens", 2},
                            {"cached_tokens", 0},
                            {"generated_tokens", 6}});
  CheckNumbers(*generation.find("sampling"), {{"temperature", 0.7},
                                              {"top_k", 4},
                                              {"top_p", 0.5},
                                              {"min_p", 0.1},
                                              {"seed", 9},
                                              {"frequency_penalty", 0.25},
                                              {"presence_penalty", 0.75},
                                              {"repeat_penalty", 1.5},
                                              {"repeat_last_n", 32}});

  const auto& second =
      records.at(whole.header("X-Request-Id")).at("generation");
  CHECK(second.member_str("cache") == "memory");
  CHECK(second.member_str("finish") == "stop");
  CHECK(second.member_str("output") == "<think>ab</think>ok.");
  CheckNumbers(
      second,
      {{"cached_tokens", 2}, {"generated_tokens", 6}, {"stop_token", 77}});
  // The ends of the pieces the stream carried.
  std::vector<double> ends;
  for (const auto& end : second.find("pieces")->items())
    ends.push_back(end.as_double());
  CHECK(ends == std::vector<double>{7, 8, 9, 17, 19, 20});

  const auto& third =
      records.at(failed.header("X-Request-Id")).at("generation");
  CHECK(third.member_str("prompt") == "9");
  CHECK(third.member_str("error") == "injected scheduler runner failure");
}

}  // namespace
