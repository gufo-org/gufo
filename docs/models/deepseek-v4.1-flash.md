# DeepSeek V4.1 Flash

DeepSeek V4.1 Flash is a large mixture-of-experts model with text and image
input. Gufo runs the 1214 release from
[Unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF),
streaming its routed experts from the SSD, optionally sped up with Lucebox's
DSpark drafter
([Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF),
MIT). `UD-Q2_K_XL` is more accurate than `UD-IQ2_XXS` and decodes slower.

## Files

| File | Size | Needed for |
| --- | --- | --- |
| `UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-0000{1..6}-of-00006.gguf` | 279.8 GiB | Text, `deepseek41` |
| `UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-0000{1..7}-of-00007.gguf` | 311.8 GiB | Text, `deepseek41-q2` |
| `DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf` | 4.6 GiB | DSpark |
| `mmproj-BF16.gguf` | 0.9 GiB | Images |

```sh
gufo model install deepseek41  # or deepseek41-q2; deepseek41-1017 is 1017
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

### Engram tables

The one shard holding a single tensor is an Engram table, an n-gram memory the
model reads a few rows of for every token. Gufo reads those rows from the SSD,
so the table takes no model memory. `UD-Q4_K_XL` ships a `Q8_0` table
(195 GiB) as shard 8, and `UD-IQ2_XXS` and `UD-Q2_K_XL` a `Q5_K` one (126 GiB)
as their last shard. Unsloth's `engram/` folder also has the checkpoint's
`MXFP8` table (189 GiB); to use it with `UD-IQ2_XXS`, link it in place of the
last shard:

```sh
ln -sf ../engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file \
  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf
```

A table records its shard position, which must match the build's: Gufo
refuses a split model whose shards disagree. Copy the table and run
`tools/models/deepseek41flash/engram_split.py` to rewrite the position.

## Run

Pass the model ID, or the path of the first shard; Gufo finds the others.
Strix Halo (128 GiB) streams `UD-IQ2_XXS`:

```sh
DIR=~/.local/share/gufo/models/deepseek41
DSPARK="$DIR/DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf"
gufo serve llm --model deepseek41 --stream-experts --sessions 1 \
  --expert-cache-bytes 98784247808 --speculative dspark --dspark-model "$DSPARK"
```

Gorgon Halo (192 GiB) holds `UD-IQ2_XXS` in memory, and streams `UD-Q4_K_XL`:

```sh
gufo serve llm --model deepseek41 --sessions 1 \
  --speculative dspark --dspark-model "$DSPARK"
gufo serve llm --stream-experts --sessions 1 \
  --model "$DIR/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf" \
  --speculative dspark --dspark-model "$DSPARK"
```

Add `--mmproj "$DIR/mmproj-BF16.gguf"` for images and `--cache-disk ./cache` to
keep prompt-cache checkpoints across restarts. `gufo chat` takes the model options.

## Decoding modes

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | The model produces one token per step. |
| DSpark | `--speculative dspark --dspark-model PATH` | The drafter proposes tokens; the target checks them and keeps only the ones it agrees with. |

## Thinking

Thinking is on by default with `high` effort, as in the
[DeepSeek API](https://api-docs.deepseek.com/guides/thinking_mode). Use
`--think off` to turn it off, or `--reasoning-effort low` for shorter
reasoning. The [reasoning controls](../server.md#reasoning-controls) set both
per request.

## Limits

- Linux is tested; Windows builds but hasn't been run with this model.
- With 128 GiB of memory the experts are always streamed, so a new server's
  first requests are slower while the expert cache warms up.
- Prompts run the decoder layers only over their last 140 tokens, as
  DeepSeek's own inference engine does; the
  [quality report](../internal/models/deepseek-v4.1-flash/QUALITY.md) measures
  the difference.

## Performance

As of December 4, 2026, on Strix Halo with 128 GiB, 1017 `UD-IQ2_XXS`, streamed:

| Workload | Speed |
| --- | --- |
| Prefill, AR | 1,071.83 tokens/s |
| Decode, one user, AR | 18.48 tokens/s |
| Decode, one user, DSpark | 26.04 tokens/s |
| Decode, 8 concurrent users, AR | 81.77 tokens/s in total |

The [full benchmarks](../internal/models/deepseek-v4.1-flash/BENCHMARKS.md)
cover context depth, repetitive text and loading.
