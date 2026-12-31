# DeepSeek V4.1 Flash

DeepSeek V4.1 Flash is a large mixture-of-experts model with text and image
input. Gufo runs the 1214 release from
[Unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF),
streaming its routed experts from the SSD, optionally sped up with Lucebox's
DSpark drafter
([Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF),
MIT). `UD-Q2_K_XL` is more accurate than `UD-IQ2_XXS` and decodes slower;
`UD-Q4_K_XL` is the most accurate and needs about 192 GiB of memory.

- **Strix Halo (128 GiB):** run `UD-IQ2_XXS` (`deepseek41`), streamed, with
  DSpark ([command](#run)).
- **Gorgon Halo (192 GiB) or [two machines](../two-machines/README.md):**
  run `UD-Q2_K_XL` (`deepseek41-q2`, [command](#run)); one of each also runs `UD-Q4_K_XL`.

## Files

| Model ID | Build | Download | Engram on SSD | Other weights |
| --- | --- | ---: | --- | ---: |
| `deepseek41` | 1214 `UD-IQ2_XXS` | 300.5 GB, 6 shards | `Q5_K`, 135.2 GB | 165.3 GB |
| `deepseek41-q2` | 1214 `UD-Q2_K_XL` | 334.8 GB, 7 shards | `Q5_K`, 135.2 GB | 199.6 GB |
| `deepseek41-q4` | 1214 `UD-Q4_K_XL` | 506.9 GB, 9 shards | `Q8_0`, 208.9 GB | 297.9 GB |
| `deepseek41-1017` | 1017 `UD-IQ2_XXS` | 300.5 GB, 6 shards | `Q5_K`, 135.2 GB | 165.3 GB |
| All | DSpark drafter | 4.9 GB | | |
| All | Image projector | 1.0 GB | | |

Sizes match [Unsloth's requirements](https://unsloth.ai/docs/models/deepseek-v4.1-flash#deepseek-v4.1-flash-1214-requirements-1).
**Engram** is an n-gram memory the model reads from the SSD, 24 rows per token,
so it takes no model memory. It is the last shard, or shard 8 in `UD-Q4_K_XL`;
to use Unsloth's 189 GiB `MXFP8` table with `UD-IQ2_XXS`, link it there ([ROCm notes](../internal/models/deepseek-v4.1-flash/ROCM.md#engram)).

```sh
gufo model install deepseek41-q2  # any model ID; adds DSpark and the image projector
```

The backbone is larger than a 128 GiB system's memory, so Gufo keeps its dense weights
resident and reads routed experts from the SSD into a cache that fills the free memory. Put
the files on a fast NVMe drive. `--expert-cache-bytes N` caps the cache.
[`--stream-experts=false`](nemochonk-nano.md#systems-with-64-gb-of-memory) never streams.

Downloads can leave a file scattered on the drive. Rewriting each file once speeds
up expert reads (as of December 2026, 3.40 to 3.67 GiB/s on Strix Halo). Stop Gufo
first, or it keeps the old files on disk, and let nothing else write to the drive.
The Hugging Face cache keeps its own copy of any file the install reused from it.

```sh
DIR=${GUFO_MODELS_DIR:-~/.local/share/gufo/models}
DD=$(command -v gnudd || echo dd)  # Ubuntu 26.04's own dd fails on direct I/O
find "$DIR/deepseek41/" -name '*.gguf' | while read -r f; do
  "$DD" if="$f" of="$f.tmp" bs=16M iflag=direct oflag=direct conv=fsync &&
    find "$DIR/" -samefile "$f" ! -path "$f" -exec ln -f "$f.tmp" {} \; &&
    mv "$f.tmp" "$f"
done
gufo model verify deepseek41
```

## Run

Pass the model ID, or the path of the first shard. Strix Halo streams `UD-IQ2_XXS`
through a 92 GiB expert cache:

```sh
gufo serve llm --model deepseek41 --stream-experts --sessions 1 \
  --expert-cache-bytes 98784247808
```

Gorgon Halo (192 GiB) streams `UD-Q2_K_XL`, or `UD-Q4_K_XL` (268.9 GiB of
routed experts, 17.9 MiB each):

```sh
M=deepseek41-q2  # or deepseek41-q4
gufo serve llm --model $M --stream-experts --sessions 1
```

`gufo serve` [downloads](README.md#model-files) a model that isn't installed; install
these beforehand to rewrite the files before the first start. The model ID also loads the
DSpark drafter and the image projector. Add `--cache-disk ./cache` to keep prompt-cache
checkpoints across restarts, and [`--lora FILE`](../lora.md) for GGUF text adapters, such
as [AtomicChat's uncensored LoRA](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/tree/main/lora) at scale 1, the default ([install it](../lora.md#install-an-adapter-from-hugging-face) by its link). With **DSpark** the drafter proposes tokens and the model keeps only the ones it agrees with;
**AR** (`--speculative off`) produces one token per step. Both modes repeat a seeded
request's text beside other requests, except at [some prompt lengths](https://github.com/gufo-org/gufo/issues/2723).

## Thinking

Thinking is on with `high` effort, as in the
[DeepSeek API](https://api-docs.deepseek.com/guides/thinking_mode). `--think off`
turns it off and `--reasoning-effort low` shortens it; the
[reasoning controls](../server/text.md#reasoning) set both per request.

## Limits

- Linux is tested. On Windows, a Strix Halo with 96 GiB of BIOS Variable
  Graphics Memory keeps the expert cache there (77 GiB), not in Windows' RAM.
- A streaming server's first requests are slower while the expert cache warms up.

As of December 4, 2026, `UD-IQ2_XXS` matches an independent port of the official
model within 0.01 nats per token, with the same top token at 93 to 95% of
positions, and DSpark's greedy output equals AR's. Prompts run the decoder layers
only over their last 140 tokens, as DeepSeek's own inference engine does; on three
8K to 24K-token prompts this changes next-token loss by at most 0.0077 nats
([quality report](../internal/models/deepseek-v4.1-flash/QUALITY.md)).

## Performance

As of December 17, 2026, the 1214 release, one user, greedy, 2,048-token
prompts and 128 generated tokens. Strix Halo streams through a 92 GiB cache;
Gorgon Halo holds `UD-IQ2_XXS` in memory. **Warming** is a new server's first
pass; **warm** is after its expert cache has filled.

| Workload | `UD-IQ2_XXS`, Strix Halo, warming | Warm | `UD-IQ2_XXS`, Gorgon Halo | `UD-Q2_K_XL`, Gorgon Halo, warming | Warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill (tokens/s) | 561.48 | 1,137.32 | 1,404.77 | 1,316.10 | 1,309.53 |
| Prefill after 32,768 tokens | 994.87 | 1,167.73 | 1,302.35 | 1,263.57 | 1,273.88 |
| Decode, AR | 15.75 | 20.67 | 20.84 | 19.84 | 20.22 |
| Decode, AR, after 32,768 tokens | 19.20 | 20.43 | 20.33 | 19.57 | 19.68 |
| Decode, DSpark | 15.1 | 18.11 | 30.26 | 26.1 | 29.20 |

DSpark ran over HTTP on varied prompts, which miss the 92 GiB cache more than
the benchmark prompt. Warm, at temperature 1, it decodes 20.07, 31.85 and 30.06.
