"""Exercise the installed CLI parser without loading model weights."""

import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "functional"))
import own_runtime  # noqa: E402,F401


def main():
    binary = sys.argv[1]
    env = {key: value for key, value in os.environ.items()
           if key not in {"HOST", "PORT"}}

    def check(args, status, message):
        result = subprocess.run([binary, *args], env=env, text=True,
                                capture_output=True, timeout=10)
        output = result.stdout + result.stderr
        assert result.returncode == status and message in output, (
            args, result.returncode, output)
        return output

    def run(args):
        return subprocess.run([binary, *args], env=env, text=True,
                              capture_output=True, timeout=10)

    for modality in ("llm", "tts", "asr", "video", "image", "embedding"):
        check(["serve", "--port", "0", modality, "--help"], 0,
              "--max-connections")
        check(["serve", modality, "--port=0", "--help"], 0,
              "--max-connections")
        check(["serve", modality, "--help"], 0, "--log-level")
        check(["serve", modality, "--help"], 0, "--no-download")
        if modality in ("tts", "asr", "image", "embedding"):
            help_text = check(["serve", modality, "--help"], 0,
                              "--model")
            assert "--sessions" not in help_text
            check(["serve", modality, "--sessions", "2"], 2, "unexpected argument")
            check(["serve", "--sessions", "2", modality], 2, "unexpected argument")
        else:
            check(["serve", modality, "--sessions", "0"], 2,
                  "server limits must be positive")
        check(["serve", modality, "unexpected"], 2, "unexpected argument")
        check(["serve", modality, "--port", "65536"], 2, "--port must")
        check(["serve", modality, "--host", "bad.address"], 2, "--host must")
    # Repeated --served-model-name is accepted by every naming modality, with
    # duplicates refused at parse time (#957).
    for modality in ("llm", "tts", "asr", "image", "embedding", "decision",
                     "rerank", "audio-generation", "frame-postprocess",
                     "object-generation", "video"):
        check(["serve", modality, "--help"], 0, "repeatable")
        check(["serve", modality, "--served-model-name", "dup",
               "--served-model-name", "dup", "--model", "missing.gguf"], 2,
              "duplicate --served-model-name")
    check(["serve", "image"], 2, "--model <DIR> is required")
    # The experimental media modalities select a provider by probing; with no
    # provider claiming the directory the launch is a usage error (#1066).
    check(["serve", "frame-postprocess"], 2, "--model <DIR> is required")
    check(["serve", "frame-postprocess", "--model", "/missing", "--ttl", "0"],
          2, "--ttl must be between 1 and")
    for modality, capability in (("audio-generation", "audio_generation"),
                                 ("frame-postprocess", "frame_postprocess"),
                                 ("object-generation", "object_generation")):
        check(["serve", modality, "--model", "/missing"], 2,
              f"no {capability} provider claims /missing")
    # Image provider options come from manifests of built, available providers
    # (#974). Undeclared spellings stay usage errors before any model loads,
    # and a host option keeps a value that looks like a provider option.
    check(["serve", "image", "--help"], 0, "Image model directory")
    check(["serve", "image", "--model", "/missing", "--not-declared", "x"], 2,
          "unexpected argument '--not-declared' found")
    check(["serve", "image", "--served-model-name=--not-declared"], 2,
          "--model <DIR> is required")
    check(["serve", "embedding"], 2, "--model <DIR> is required")
    text = check(["serve", "image", "--help"], 0, "--lora <NAME=PATH>")
    assert "--lora-default <NAME:SCALE>" in text
    check(["serve", "image", "--model", "x", "--lora", "bad"], 2,
          "'--lora <NAME=PATH>': must be NAME=VALUE")
    for spec in ("x", "x:", ":1", "x:1y"):
        check(["serve", "image", "--model", "x", "--lora-default", spec], 2,
              "'--lora-default <NAME:SCALE>': must be NAME:SCALE")
    for spec in ("x", "x:", ":1,0.5", "x:1,", "x:shift:", "x:1;0.5"):
        check(["serve", "image", "--model", "x", "--lora-sigmas", spec], 2,
              "must be NAME:[shift:]S,S,...")
    assert "--steps-default <N>" in text
    for steps in ("1", "101", "x"):
        check(["serve", "image", "--model", "x", "--steps-default", steps], 2,
              "for '--steps-default <N>'")
    # Adapter names and defaults are usage errors, checked before any file
    # is opened.
    check(["serve", "image", "--model", "/missing", "--lora", "a b=/x"], 2,
          "must be 1-64 of [A-Za-z0-9._-]")
    check(["serve", "image", "--model", "/missing", "--lora", "a=/x",
           "--lora-default", "b:1"], 2, "--lora-default names unknown adapter")
    check(["serve", "image", "--model", "/missing", "--lora", "a=/x",
           "--lora-sigmas", "b:1,0.5"], 2, "--lora-sigmas names unknown adapter")
    check(["serve", "tts", "--lora", "a=b"], 2, "unexpected argument")
    text = check(["serve", "embedding", "--help"], 0, "--served-model-name")
    assert "--context" not in text and "--sessions" not in text
    assert "--default-prompt-name" in text
    check(["serve", "embedding", "--context", "8"], 2, "unexpected argument")
    check(["serve", "help", "embedding"], 0, "EmbeddingGemma 2")
    check(["serve", "embedding", "--model", "/missing"], 1,
          "Error enabling EmbeddingGemma 2 service")
    check(["serve", "--help"], 0, "/v1/embeddings")
    for modality in ("tts", "asr"):
        check(["serve", modality], 2, "--model <DIR> is required")
        check(["serve", modality, "--model", "/missing", "--context", "0"],
              2, "--context must be at least")
        text = check(["serve", modality, "--help"], 0, "--context")
        assert ("--voice " in text) == (modality == "tts")
        assert "--served-model-name" in text
    check(["serve", "asr", "--voice", "x=y"], 2, "unexpected argument")
    text = check(["transcribe", "--help"], 0, "--prompt")
    assert "--context" in text


    # Values must stay attached to their options, including before a modality
    # was selected. All these deliberately fail at the named file lookup.
    for args in (["--model", "audio"], ["llm", "--model", "audio"],
                 ["--served-model-name=-v", "--model", "audio"],
                 ["--port", "0", "llm", "--served-model-name=-v", "--model", "audio"],
                 ["llm", "--served-model-name=--verbose", "--model", "audio"]):
        check(["serve", *args], 1, "Error loading model 'audio'")
    # A separate value that looks like an option is one, and an option that
    # takes one value is given once.
    check(["serve", "llm", "--served-model-name", "-v", "--model", "audio"], 2,
          "a value is required for '--served-model-name")
    check(["serve", "llm", "--model", "a", "--model", "b"], 2,
          "cannot be used multiple times")
    # Repeated names parse and only fail at the missing model (#957).
    for modality in ("tts", "asr"):
        check(["serve", modality, "--served-model-name", "a",
               "--served-model-name", "b", "--model", "audio"], 1, "Error")
    check(["serve", "help", "unknown"], 2, "unknown serve command")
    help_text = check(["serve", "llm", "--help"], 0, "model native context")
    assert "-1 = until EOS or context full" in help_text
    assert "Model ID, or path to a GGUF model file (required)" in help_text
    assert "8589934592" in help_text
    assert "0 = auto, at most the disk budget and 1/8 available RAM" in help_text
    assert "--log-progress" in help_text
    assert "--cache-events" in help_text
    assert "--enable-yarn" in help_text
    assert "--cache-ram-bytes <N|off>" in help_text
    for value in ("off", "0", "536870912"):
        check(["serve", "llm", "--cache-ram-bytes", value,
               "--model", "missing.gguf"], 1,
              "Error loading model 'missing.gguf'")
    for value in ("OFF", "-1", "16G"):
        check(["serve", "llm", f"--cache-ram-bytes={value}"], 2,
              "'--cache-ram-bytes <N|off>': must be off or a byte count")
    assert ("each session stays native until it holds more than 262144 tokens"
            in help_text)
    # The flag is a plain switch: it must not swallow the next argument.
    check(["serve", "llm", "--enable-yarn", "--model", "missing.gguf"], 1,
          "Error loading model 'missing.gguf'")
    # One process can answer under several names; the first is primary.
    name_help = next(line for line in help_text.splitlines()
                     if "--served-model-name" in line)
    assert "repeatable" in name_help, name_help
    check(["serve", "llm", "--served-model-name", "a", "--served-model-name",
           "b", "--model", "missing.gguf"], 1,
          "Error loading model 'missing.gguf'")
    check(["serve", "llm", "--served-model-name", "a", "--served-model-name",
           "a", "--model", "missing.gguf"], 2,
          "duplicate --served-model-name")

    # Verbosity must change the output, not merely parse. The config line is
    # emitted at the debug tier before the model file is opened, so these all
    # fail at the named file and differ only in what they logged.
    check(["serve", "--help"], 0, "--log-level")
    load = ["serve", "llm", "--model", "missing.gguf"]
    assert "event=options" not in run(load).stderr
    for spelling in (["-v"], ["--verbose"], ["--log-level", "debug"]):
        result = run(load + spelling)
        assert "[DEBUG] [server] event=options" in result.stderr, spelling
        assert "log_level=debug" in result.stderr, spelling
    for level in ("info", "warn", "error"):
        assert "event=options" not in run(
            load + ["--log-level", level]).stderr, level
    # The queue-budget diagnostic is the first startup line, and it now runs
    # after `--log-level` arms the threshold, so an absolute level drops it
    # with the rest of the boot sequence. It is INFO tier; match the trailing
    # " kind=" so the separate WARN `queue_budget_exceeded` line is not
    # mistaken for it.
    assert "event=queue_budget kind=llm" in run(load).stderr
    for level in ("info", "debug"):
        assert "event=queue_budget kind=llm" in run(
            load + ["--log-level", level]).stderr, level
    for level in ("warn", "error"):
        assert "event=queue_budget kind=" not in run(
            load + ["--log-level", level]).stderr, level
    # -v is shorthand for --log-level=debug, so combining the two is a
    # conflict to report in either order, not a precedence to resolve silently.
    for both in (["--log-level", "info", "-v"], ["-v", "--log-level", "warn"],
                 ["--verbose", "--log-level=debug"]):
        check(load + both, 2, "cannot combine with --log-level")
    # The removed --api-key option no longer parses (#957).
    check(["serve", "--api-key", "k", "llm", "--model", "audio"], 2,
          "unexpected argument")
    # Structured output is prepared automatically, without a separate option.
    assert "--prepare-structured-output" not in help_text
    check(["serve", "llm", "--model", "missing.gguf",
           "--prepare-structured-output"], 2, "unexpected argument")
    for bad in ("trace", "Debug", "", "info,debug"):
        check(["serve", "llm", "--log-level", bad, "--model", "missing.gguf"],
              2, "'--log-level <LEVEL>'")
        # Before the modality too, the value is what is refused.
        check(["serve", "--log-level", bad, "llm", "--model", "missing.gguf"],
              2, "'--log-level <LEVEL>'")
    # --log-progress asks for INFO-tier lines. A quieter threshold would accept
    # the flag and discard every line it produces, so that pairing fails.
    for quiet in ("warn", "error"):
        check(["serve", "llm", "--model", "missing.gguf", "--log-progress",
               "--log-level", quiet], 2, "--log-progress needs --log-level=info")
    # The default tier and the debug shorthand both carry progress lines.
    check(["serve", "llm", "--model", "missing.gguf", "--log-progress"], 1,
          "Error loading model")
    check(["serve", "llm", "--model", "missing.gguf", "--log-progress",
           "--log-level=debug"], 1, "Error loading model")
    check(["serve", "llm", "--model", "missing.gguf", "--log-progress",
           "--log-level=info"], 1, "Error loading model")
    check(["serve", "llm", "--model", "missing.gguf", "--log-progress", "-v"],
          1, "Error loading model")
    # --trace records client content, so it belongs to the text server only,
    # fails before the model opens when the file cannot be written, and the
    # startup log says the file is armed.
    assert "--trace" in help_text
    check(["serve", "tts", "--trace", "trace.jsonl"], 2, "unexpected argument")
    check(load + ["--trace", "/nonexistent-gufo-dir/trace.jsonl"], 2,
          "cannot open --trace file")
    with tempfile.TemporaryDirectory() as directory:
        trace = os.path.join(directory, "trace.jsonl")
        result = run(load + ["--trace", trace])
        assert result.returncode == 1, result.stderr
        assert "[WARN] [trace] event=trace_enabled" in result.stderr
        if os.name != "nt":
            assert stat.S_IMODE(os.stat(trace).st_mode) == 0o600
    # Every help variant groups verbosity the same way: a "Logging:" section,
    # with no hand-written "Server Options:" list to drift from the parser.
    for args in (["serve", "--help"], ["serve", "llm", "--help"],
                 ["serve", "video", "--help"], ["serve", "tts", "--help"]):
        text = check(args, 0, "Logging:")
        assert "Server Options:" not in text, args
        assert "--log-level" in text and "-v, --verbose" in text, args
    check(["serve", "llm", "--log-level=debug", "--model", "missing.gguf"], 1,
          "Error loading model")
    check(["bench", "--help"], 0, "Model ID, or path to a GGUF model file (required)")
    for args in (["serve"], ["serve", "llm"], ["bench"]):
        check(args, 2, "--model <PATH> is required")
    for args in (["serve", "llm", "--model", ""], ["bench", "--model", ""]):
        check(args, 2, "a value is required for '--model <PATH>'")
    check(["bench", "--model", "missing.gguf"], 1,
          "Error loading GGUF model 'missing.gguf'")
    for limit in ("-1", "1", "16384"):
        check(["serve", "llm", "--model", "missing.gguf",
               "--context", "0", "--max-tokens", limit],
              1, "Error loading model")
    for limit in ("0", "-2", "4294967296"):
        check(["serve", "llm", "--max-tokens", limit], 2,
              "sampling and scheduling limits are invalid")
    # The per-client cap defaults to --max-pending, so lowering the global
    # queue alone is valid. An explicit per-client value is still bounded by it.
    # 0 turns the queue off: work only runs on a free session (#1206).
    assert ("Maximum queued requests per client IP (default: --max-pending)"
            in help_text)
    for args in (["--max-pending", "2"], ["--max-pending", "1"],
                 ["--max-pending", "0"], ["--max-pending-per-client", "0"],
                 ["--max-pending", "0", "--max-pending-per-client", "0"],
                 ["--max-pending", "2", "--max-pending-per-client", "2"],
                 ["--max-pending-per-client", "16"]):
        check(["serve", "llm", "--model", "missing.gguf", *args], 1,
              "Error loading model")
    for args in (["--max-pending", "2", "--max-pending-per-client", "3"],
                 ["--max-pending-per-client", "17"],
                 ["--max-pending", "0", "--max-pending-per-client", "1"]):
        check(["serve", "llm", *args], 2,
              "sampling and scheduling limits are invalid")
    for value in ("0", "60000"):
        check(["serve", "llm", "--model", "missing.gguf",
               "--stall-timeout-ms", value], 1, "Error loading model")
    for value in ("1", "59999"):
        check(["serve", "llm", "--stall-timeout-ms", value], 2,
              "sampling and scheduling limits are invalid")
    for flag, value in (("--temperature", "2.01"), ("--presence-penalty", "2.01"),
                        ("--frequency-penalty", "-2.01")):
        check(["serve", "llm", flag, value], 2,
              "sampling and scheduling limits are invalid")
    for staging in (None, "0", "8589934592"):
        args = ["serve", "llm", "--model", "missing.gguf",
                "--cache-disk", "/unused-cache"]
        if staging is not None:
            args += ["--cache-disk-staging-bytes", staging]
        check(args, 1, "Error loading model")
    check(["serve", "llm", "--cache-disk", "/unused-cache",
           "--cache-disk-bytes", "0"], 2,
          "sampling and scheduling limits are invalid")

    for command in ("prompt", "chat", "bench"):
        check([command, "--help"], 0, "--draft-policy")
        check([command, "--draft-tokens", "0"], 2 if command == "bench" else 0,
              "--draft-tokens is deprecated")
    check(["chat", "unexpected"], 2, "unexpected argument")
    check(["chat", "--prompt", "unused"], 2, "unexpected argument")
    print("Serving and text CLI checks passed.")


if __name__ == "__main__":
    main()
