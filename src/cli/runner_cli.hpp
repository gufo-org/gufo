#ifndef GUFO_CLI_RUNNER_CLI_HPP_
#define GUFO_CLI_RUNNER_CLI_HPP_

#include <chrono>
#include <functional>
#include <iosfwd>
#include <string>

#include "gufo/ext/text.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace gufo::cli {

// `prompt`, `chat` and `bench` for a text provider that has a runner
// (`create`) but no drivers of its own, such as a model directory a
// provider's `probe` claims: they run the server's backend in-process.
/// Completes `options` for `provider`'s runner as `gufo serve` would: the
/// selected provider options and the command line's speculative backend and
/// draft model, with the provider's draft settings. False, with `error` set,
/// rejects the load.
[[nodiscard]] bool PrepareRunnerOptions(const ext::TextPromptOptions& command,
                                        const ext::TextProvider& provider,
                                        ext::TextRunnerOptions* options,
                                        std::string* error);
[[nodiscard]] bool PrepareRunnerOptions(const ext::TextBenchOptions& command,
                                        const ext::TextProvider& provider,
                                        ext::TextRunnerOptions* options,
                                        std::string* error);

using ChatResultCallback =
    std::function<void(const server::TextGenerationBackend::Result&)>;

/// A runner-only `gufo prompt` request on `backend`, streaming into `out`.
/// Chat-template prompts retain their image bytes before the user text;
/// raw prompts reject images because complete() accepts text only.
server::TextGenerationBackend::Result RunPromptSession(
    server::TextGenerationBackend& backend,
    const ext::TextPromptOptions& options, std::ostream& out);

/// The `gufo chat` conversation on `backend`: reads user turns from `in` until
/// its end, /exit or /quit, streams each answer to `out` and keeps the answers
/// (reasoning apart) in the history; `on_result` receives each answer.
int RunChatSession(server::TextGenerationBackend& backend,
                   const ext::TextPromptOptions& options, std::istream& in,
                   std::ostream& out, const ChatResultCallback& on_result = {});

/// Run the requested prefill and decode workloads on a loaded backend.
void RunBenchSession(server::TextGenerationBackend& backend,
                     const ext::TextBenchOptions& options, std::ostream& out);

[[nodiscard]] int RunRunnerPrompt(const ext::TextPromptOptions& options,
                                  std::chrono::steady_clock::time_point start);
[[nodiscard]] int RunRunnerChat(const ext::TextPromptOptions& options,
                                std::chrono::steady_clock::time_point start);
[[nodiscard]] int RunRunnerBench(const ext::TextBenchOptions& options,
                                 std::chrono::steady_clock::time_point start);

}  // namespace gufo::cli

#endif
