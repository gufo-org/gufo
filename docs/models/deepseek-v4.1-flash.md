# DeepSeek V4.1 Flash

DeepSeek V4.1 Flash is a large mixture-of-experts model with text and image
input. Gufo runs the 1214 release from
[Unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF),
streaming its routed experts from the SSD, optionally sped up with Lucebox's
DSpark drafter
([Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF),
MIT). `UD-Q2_K_XL` is more accurate than `UD-IQ2_XXS` and decodes slower;
`UD-Q4_K_XL` is the most accurate and needs about 192 GiB of memory to run
well.

- **Strix Halo (128 GiB):** run `UD-IQ2_XXS` (`deepseek41`), streamed, with
  DSpark ([command](#run)).
- **Gorgon Halo (192 GiB) or [two Strix Halo machines](../two-machines.md):**
  run `UD-Q2_K_XL` (`deepseek41-q2`, [command](#run)).

## Files

| Model ID | Build | Files | Size |
| --- | --- | --- | --- |
| `deepseek41` | 1214 `UD-IQ2_XXS` | `UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-0000{1..6}-of-00006.gguf` | 279.8 GiB |
| `deepseek41-q2` | 1214 `UD-Q2_K_XL` | `UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-0000{1..7}-of-00007.gguf` | 311.8 GiB |
| `deepseek41-q4` | 1214 `UD-Q4_K_XL` | `UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-0000{1..9}-of-00009.gguf` | 471.9 GiB |
| `deepseek41-1017` | 1017 `UD-IQ2_XXS` | The earlier 1017 release | |
| All | DSpark drafter | `DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf` | 4.6 GiB |
| All | Image projector | `mmproj-BF16.gguf` | 0.9 GiB |

```sh
gufo model install deepseek41-q2  # any model ID from the table
```

It installs the weights, DSpark drafter and image projector, and prints paths.

The backbone is larger than a 128 GiB system's memory, so Gufo keeps its dense
weights resident and reads routed experts from the SSD into a cache that fills
the free memory. Put the files on a fast NVMe drive. `--expert-cache-bytes N`
caps the cache to leave memory for other work.

Downloads can leave a file scattered on the drive. Rewriting each file once
with a sequential copy makes expert reads faster (as of December 2026, 3.40 to
3.67 GiB/s on Strix Halo). Do it while nothing else writes to the drive:

```sh
DIR=~/.local/share/gufo/models/deepseek41
find "$DIR" -name '*.gguf' | while read -r f; do
  t=$(readlink -f "$f")
  dd if="$t" of="$t.tmp" bs=16M iflag=direct oflag=direct conv=fsync &&
    mv "$t.tmp" "$t"
done
gufo model verify deepseek41
```

The shard holding a single tensor is an Engram table (`Q8_0`, 195 GiB, in
`UD-Q4_K_XL`; `Q5_K`, 126 GiB, in the others), an n-gram memory read from the
SSD a few rows per token, so it takes no model memory
([ROCm notes](../internal/models/deepseek-v4.1-flash/ROCM.md#engram)).

## Run

Pass the model ID, or the path of the first shard. Strix Halo streams `UD-IQ2_XXS`
through a 92 GiB expert cache:

```sh
DIR=~/.local/share/gufo/models/deepseek41
DSPARK="$DIR/DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf"
gufo serve llm --model deepseek41 --stream-experts --sessions 1 \
  --expert-cache-bytes 98784247808 --speculative dspark --dspark-model "$DSPARK"
```

Gorgon Halo (192 GiB) streams `UD-Q2_K_XL`, or `UD-Q4_K_XL` (268.9 GiB of
routed experts, 17.9 MiB each):

```sh
M=deepseek41-q2  # or deepseek41-q4
gufo serve llm --model $M --stream-experts --sessions 1 --speculative dspark \
  --dspark-model ~/.local/share/gufo/models/$M/DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf
```

Add `--mmproj` with the installed `mmproj-BF16.gguf` for images, `--cache-disk ./cache`
to keep prompt-cache checkpoints across restarts, and
[`--lora`](../cli.md#text-models) for GGUF text adapters.

With **DSpark** the drafter proposes tokens and the model keeps only the ones
it agrees with; **AR**, the default, produces one token per step.

## Thinking

Thinking is on with `high` effort, as in the
[DeepSeek API](https://api-docs.deepseek.com/guides/thinking_mode). `--think off`
turns it off and `--reasoning-effort low` shortens it; the
[reasoning controls](../server.md#reasoning-controls) set both per request.

## Limits

- Linux is tested; Windows builds but hasn't been run with this model.
- A streaming server's first requests are slower while the expert cache warms up.
- Prompts run the decoder layers only over their last 140 tokens, as DeepSeek's
  own inference engine does; the
  [quality report](../internal/models/deepseek-v4.1-flash/QUALITY.md) measures the difference.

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

[Full benchmarks](../internal/models/deepseek-v4.1-flash/BENCHMARKS.md): depth, users, loading.
