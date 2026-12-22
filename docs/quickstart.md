# Quickstart

Go from a fresh machine to a first answer over the OpenAI API in four steps,
with Qwen4 35B-A3B, a model that needs about 40 GiB of free memory.

## 1. Install Gufo

[Prepare the host](install/host.md), then install Gufo with one of the
[install methods](install/README.md). The commands below assume `gufo` is on
your `PATH`; in the [container](install/container.md), run them inside
`gufo-runtime`.

## 2. Check the setup

```sh
gufo diagnose
```

It checks the drivers, device permissions and memory settings, and says what
to fix. Continue when it reports no errors; see
[troubleshooting](troubleshooting.md#check-the-setup) otherwise.

## 3. Serve a model

```sh
gufo serve llm --model qwen4-35b-a3b-q4 --served-model-name qwen
```

The first start downloads the model, its image projector and its DFlash2
drafter, about 37 GB, into `~/.local/share/gufo/models` and checks every file.
An interrupted download resumes at the next start, and later starts use no
network. On a machine with less than 64 GiB of memory, pick a model that fits
from [models](models/README.md#memory) instead.

**DFlash2** runs a small drafter that guesses several tokens ahead while the
model checks every guess, so the answers are the same, only faster.

## 4. Ask it something

Wait until `/ready` answers 200, then send a request:

```sh
curl -s http://127.0.0.1:8080/ready
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen", "messages": [{"role": "user", "content": "Hello"}]}'
```

Any OpenAI client works with `base_url` set to `http://127.0.0.1:8080/v1`. To
chat in the terminal instead, stop the server and run
`gufo chat --model qwen4-35b-a3b-q4`.

> **Warning:** Gufo has no authentication. Keep it on localhost, or read
> [exposure](server/README.md#exposure) before you open the port to other machines.

## Next steps

- [Models](models/README.md): pick the model and class that suit your machine.
- [Server](server/README.md): tools, structured output, reasoning and the other APIs.
- [Cache](cache.md): make long conversations and coding agents fast.
- [LoRA and steering](lora.md): adapt a model at run time.
