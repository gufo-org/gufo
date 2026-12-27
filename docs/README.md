# Gufo documentation

Gufo is an open-source inference engine for AMD Ryzen AI machines (Strix
Halo, Gorgon Halo, Strix Point and Gorgon Point) that serves language and
vision, embedding, reranking, speech recognition, speech synthesis, image,
video and music models over OpenAI-compatible APIs. These pages explain how to
install it, run models, and extend it with your own.

## Get started

1. [Quickstart](quickstart.md): from a fresh machine to a first answer in
   four steps.
2. [Install](install/README.md): prepare the host, then use the container,
   the Debian or Arch Linux package, Nix, a build from source or Windows.
3. [Models](models/README.md): the classes, the memory each model needs, the
   files to download and the speed to expect.
4. [Command line](cli/README.md): the `gufo` commands and their main options.
5. [Server](server/README.md): the HTTP API, clients, llama-swap and exposure.

## Run it well

- [Cache](cache.md): how Gufo reuses work across requests, and how to size it.
- [Speculative decoding](speculative.md): let a drafter guess tokens so text
  models answer faster, and check how many guesses they keep.
- [LoRA and steering](lora.md): adapt a text or image model at run time and
  pick adapters per request.
- [Run as a service](service.md): keep a server running across reboots and
  GPU failures with systemd, in a container or from a package.
- [Several servers](several-servers.md): run more than one `gufo serve` on a
  machine, see what each one holds and get a warning when a model doesn't fit.
- [Two machines](two-machines/README.md): serve one model from two machines joined
  by USB4.
- [Troubleshooting](troubleshooting.md): diagnostics, logs and common failures.
- [Benchmarks](benchmarks.md): how the published speeds are measured.
- [Versions](versions.md): what a release promises, where it's published and how to follow releases.

## Extend it

- [Extensions](extensions.md): add community models to your Gufo.
- [Writing an extension](writing-extensions.md): port a model of your own.
- [Extension API](extension-api.md): versions and the contracts a provider
  implements.

## About

- [Reference projects](reference-projects.md): the open-source engines Gufo
  builds on.

## Contribute

Developer documentation, design records and per-model evidence live in
[`internal/`](internal/development.md), in the repository only. Start with
[development](internal/development.md) and [testing](internal/testing.md).
