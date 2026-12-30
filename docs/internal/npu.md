# NPU runtime

How Gufo runs models on the Strix Halo XDNA NPU through XRT, for contributors
changing `src/platform/npu`, `src/families/qwen/npu` or a model's `npu/` runtime.

## Pieces

| Piece | Source | Role |
| --- | --- | --- |
| Runtime | `src/platform/npu/npu.hpp` | Devices, programs (one xclbin = one hardware context), buffers, instruction streams, dispatch libraries, `FindDesign` |
| `Q8Gemm` | `src/platform/npu/q8_gemm.*`, `kernels/q8gemm` | Q8_0 weights, int16 rows: few-row products, one job per matrix, arena up to 4 GiB |
| `BfpGemm` | `src/platform/npu/bfp_gemm.*`, `kernels/bfpgemm` | bfp16 rows x bfp16ebs8 weights: many-row products (prefill, encoders, embeddings); `bfpgemm_s` serves runs of short products in 128-row bands |
| `Qwen3Decoder` | `src/families/qwen/npu/qwen3_decoder.*`, `kernels/qwen3dec` | Decode passes of the Qwen3 dense block (28 x 2048), up to 16 rows of up to 8 sequences in one dispatch: Qwen3-ASR's decoder and the Qwen3-TTS talker |
| `Qwen3Prefill` | `src/families/qwen/npu/qwen3_prefill.*`, `kernels/qwen3pre` | Whole prefills of one or several prompts in one dispatch, up to M rows per program (`qwen3pre_<M>`, M = 128 to 1024); hands the K/V cache to `Qwen3Decoder` |
| `Qwen3CpuDraft` | `src/families/qwen/npu/qwen3_cpu_draft.*` | Drafts on the CPU beside the decoder's passes, from 3-bit weights and the decoder's own K/V cache |
| `AudioEncoderLayers` | `src/models/qwen3_asr/npu/audio_encoder.*`, `kernels/qwen3aud` | The 24 layers and projections of Qwen3-ASR's audio encoder in one dispatch |
| `EncoderLayers` | `src/models/embedding_gemma2/npu/encoder_layers.*`, `kernels/gemma2enc` | The 24 layers of EmbeddingGemma 2 in one dispatch, for one text of up to 8,192 tokens or several side by side |
| CPU products | `src/families/qwen/npu/cpu_{team,product,avx512}.*` | A team of spinning threads and BF16 products for models' CPU parts |
| Host operators | `src/platform/npu/host_ops.*` | CPU norms, rotary embeddings, attention, activations, bf16 conversion on a persistent thread pool |

Designs are IRON (mlir-aie) programs compiled at build time when
`GUFO_IRON_PYTHON` names an IRON Python (`cmake/GufoNpuDesigns.cmake`, list in
`cmake/GufoNpuDesignList.cmake`; each reruns when a file in its
`kernels/<name>` changes; the kernel directories are `src/platform/npu/kernels` for
the generic designs, `src/families/qwen/npu/kernels` for `qwen3dec` and
`qwen3pre`, `src/models/qwen3_asr/npu/kernels` for `qwen3aud` and
`src/models/embedding_gemma2/npu/kernels` for `gemma2enc`). They
install to `share/gufo/npu/<name>` (Windows: `npu\<name>` beside `gufo.exe`);
`FindDesign` also honors `GUFO_NPU_DESIGNS`.
The Nix package builds them as a derivation of their own
(`.devops/nix/npu-designs.nix`, from `cmake/npu-designs`) and installs it with
`GUFO_NPU_PREBUILT_DESIGNS`, so Cachix serves them until a design changes;
Windows CI keeps the IRON venv and IRON's design cache (`GUFO_NPU_CACHE_HOME`)
between runs (BUILD-WINDOWS.md).

## Memory

NPU memory is allocated through `Program::Allocate` alone; `Program::Import` lends
the NPU memory that the caller has already. `Device::Counting()` is
a device whose programs load without an xclbin and whose buffers have a size and
no memory; it adds the sizes up. An engine opens its programs on it, announces the
sum (`MemoryNeed::npu_bytes`) and then opens them on the NPU with the same code, so
there is no second list of buffers. An `Open` allocates everything and writes
nothing before `if (device.counting()) return`; the weights are packed afterwards,
by `SetLayer`, `SetHead` and `Upload`. A new buffer belongs before that line.

## Decode passes

A pass of `qwen3dec` streams every weight from memory once, and that takes
nearly all of its time: 28 ms for one to eight rows and little more for 16. So
speed comes from fewer bytes and from more rows per pass, not from faster
arithmetic.

- Weights have 8 bits and a scale per 32 columns, activations are int16 with a
  power-of-two scale per 32 columns, and the K/V cache is bf16. The output head
  finds each core's best rows with 3 bits; the exact weights then score those.
- A row's results do not depend on the rows beside it, bit for bit, so requests
  share passes and drafts are checked without changing any output.
- Qwen3-ASR drafts its tokens on the CPU, which has its own path to memory: it
  runs the same layers with 3-bit weights while the NPU checks the drafts
  before. One pass checks up to 16 tokens.
- Transfers reach 2 GiB of a buffer. So the layers, their 3-bit copy and the head
  have a buffer each. A larger cache, such as that of five
  speeches of over 2.5 minutes at once, takes two buffers, and the sequences of
  each take a pass of their own (`Qwen3Decoder::together`).
- Qwen3-TTS has one row per request and frame. Its code predictor runs on the
  CPU before the pass and the codec beside it.

## Prefill and encoder programs

`qwen3pre` and `qwen3aud` run every product, norm, rotation and attention on
the cores, in one dispatch. With the K/V cache handed over, a prompt takes
45 ms in the program of 128 rows, 51 ms in that of 256 and 76 ms in that of 512,
so `Qwen3Prefill::Run` takes the smallest program that fits and puts several
prompts side by side in it (`Together`). Up to 24 rows are a decode pass or two
instead. Each prompt starts at
a multiple of 32 rows; the cores read from the norm constants where, and mask
the attention there.

`gemma2enc` does the same for EmbeddingGemma 2, whose texts start at a multiple of
64 rows. Its 15 programs, for 256 to 8,192 rows, share one xclbin and differ
in their instructions, so changing between them costs nothing. A phase's
transfers are described while the phase before runs, and start when its last
results are written. The memory tiles send only what a phase uses of each
output, because the array writes to memory at about 40 GB/s, slower than the
cores compute.

Up to 1,024 rows `gemma2enc` also has its layers in two dispatches, the first
three and the rest, so that an idle NPU begins while the host still writes the
inputs of the later layers. The second is queued once they are written; it costs
0.02 to 0.07 ms. Each dispatch starts with a plan of its own, which tells the cores how many
phases to run: a first one whose second never comes leaves no core waiting.

`gemma2enc` also computes the rows of a tile past the last text, and discards
them. Their inputs must still be finite: a masked key has a weight of 2^-126, not
0, and infinity times that spreads to the texts. The host therefore writes
rotations for those rows too, and the scratch has a buffer of its own.

All of these programs keep their repeated layers in an IRON `range_` loop until
lowering emits the instruction stream. `Plan.layer_phases` advances weights, norm constants
and K/V pieces; activations reuse their scratch regions. Keep this loop staged:
expanding it in Python makes MLIR verification expensive.
`npu_prefill_plan_test` checks every phase against the host layout at every row
count without requiring IRON or an NPU.

The lowered streams still hold every layer, so they are stored as
`<design>_<M>.bin.gz` (gzip -9, reproducible) beside the SHA-256 of IRON's
uncompressed output (`.bin.sha256`). `Open` inflates them with the Rust gzip
decoder (`src/formats/gzip`), which checks the CRC32 and length; a missing,
truncated or corrupt stream is an error naming the file. The seven prefill and
six audio encoder streams take 2.5 MB together, and the 25 of `gemma2enc`
16 MB, 246 MB inflated.
`npu_prefill_stream_test` checks each inflated stream against its recorded
hash; `npu_instruction_file_test` checks the loader's errors. Keeping the
loop in the stream itself (a dispatch library, as `qwen3dec` does) does not
compile with mlir-aie 1.4.5.

On November 14, 2026, a cold Nix build of the three prefill variants of that
day took 18.4 s with this loop, against 42.8 s and 93.9 s for the 256-row and
512-row programs alone without it, with the same instruction streams and host
layouts ([evidence](artifacts/npu-prefill-build.json)).

## Decoder build time

The decoder keeps its repeated layer schedule in `range_` with an internal
`DispatchTime[np.int32]` layer count. The C++ host supplies the model's fixed
depth, and `require` rejects other values. A constant-bound `range_` reduces
initial MLIR but is unrolled again before C++ emission. The checked dispatch
bound preserves the loop in the host builder; it adds no user setting.

On November 14, 2026, a cold build of the 28-layer program with GCC 16.2 took
292.658 s for the expanded schedule and 9.767 s for the retained loop, with
separate empty IRON caches. Generated C++ shrank from 7.19 MB to 0.84 MB;
the host compilation phase fell from 277.916 s to 5.355 s.

Clang 24 compiled the same compact builder in 4.322 s with about 217 MiB
peak RSS. On the expanded source it took 165.119 s but needed about 22 GiB,
so selecting Clang alone does not solve the build problem. Nix uses the
existing pinned ROCm Clang for host dispatch libraries; Peano and kernel
optimization settings stay fixed.

All 32 core ELFs and their probe copies match byte for byte. The decoded
DMA, RTP and lock traces match for both models, including context/head
boundaries; the raw instruction streams differ in BD-pool register writes.
The numerical NPU test passes for the decoder and predictor. Matched
20-token controls were 29.99/29.98 ms per decoder token and 2.46/2.41 ms per
predictor token (baseline/candidate), without a material regression. The
host checks IRON's optional `dispatch_abi` before calling a library, so
stale scalar signatures fail cleanly. Full measurements, commands, limits
and retained logs are in [decoder build evidence](artifacts/npu-decoder-build.json).

## BfpGemm

The cores are mlir-aie's asymmetric-tile-buffering GEMM (`bfpgemm.cc`): each
of the 32 cores owns a 128 x 128 bf16 output tile; A arrives as bf16 and is
converted to bfp16 on the core; W is pre-encoded. Shapes are dispatch-time
values written to runtime parameters, so one xclbin serves every matrix.

- A job is one 512-row band by up to 64 groups of 1024 outputs, one group by up
  to 64 bands, or a batch: one band from each of several calls whose matrices
  lie at a constant arena stride (`b_rep`, the weight stream's repeat stride).
- Jobs of one `Run` concatenate into one dispatch. Instruction streams are
  generated once per job shape and patched for the A, W and C offsets, which
  `dispatch_generate` writes linearly; the first use checks that.
- Up to six threads may stage at once (lanes of A/C buffers), so one thread's
  packing, unpacking and CPU operators overlap the other's NPU time. The first
  lane has 128 MiB from the start; the others take what their products need when
  they first run, and grow.
- `Scratch` regions hold per-request operands (attention keys and values).
- `UseArena` puts the weights in the caller's memory. Direct file reads can
  fill it (they fail on XRT's own buffers), so packed weights load from disk
  without re-encoding, and an idle model can give the memory back
  (`FreeArena`). Save `ArenaManifest` with the bytes: `UseArena` refuses them
  when this build packs differently, and `Adopt` when the model's matrices
  changed. The packing has no version number; its digest comes from packing a
  small matrix. Flush what was read: encrypted disks write through the CPU's
  cache.

Measured on Strix Halo (November 2026): about 1% relative error per product;
12-14 TFLOPS on 512 x 2048 x 4096-sized products; about 90 us per dispatch.
The program is limited by data movement, not arithmetic: a variant without
the matrix multiply runs at the same speed. A 512 x 1024 output tile costs
about 43 us at K = 512 and 92 us at K = 2048; A reaches each core row on one
shim stream at about 4.4 GB/s.

## Host work between products

Between NPU products the host packs rows, unpacks tiles and runs row ops,
so its fixed costs per dispatch matter as much as its arithmetic. Measured
on Windows (November 2026), where they are larger than on Linux:

- Keep per-request buffers across layers and requests. Windows maps and
  unmaps each large allocation, so a fresh one faults in every page again
  (attention scores alone reach hundreds of MB for long inputs).
- `host::ParallelFor` wakes only as many workers as it has chunks, and calls
  `fn` directly when it runs inline (nested, or one chunk): calls per row or
  per tile cost no `std::function` and no wake-up.
- Encode scratch operands from their bf16 rows (`Spec::weights16`), not
  through an f32 copy; the parts of one sequence share its full-attention
  keys and values instead of encoding them each.
- The NPU wait itself is about 145 us per dispatch there; polling the run
  or reusing `xrt::run` objects does not shorten it.
- Only `host_ops.cpp` is built with AVX2 and FMA: keep row loops there, which
  also keeps results identical across callers.

## CPU operators

The CPU parts of Qwen3-ASR and Qwen3-TTS (audio front end, drafts, code
predictor, codec, reference encoders) and of EmbeddingGemma 2 (short texts, the
inputs and outputs of its layers, the attention between image patches) use
AVX-512 with BF16 and VNNI. They are
compiled on x86-64 Linux and chosen at run time. Elsewhere, Windows included,
AVX2 or portable versions of the front end, the predictor and the codec take
over, drafts are made on the NPU, and the reference encoders and EmbeddingGemma 2
use `BfpGemm`.

- `CpuTeam` threads spin between the steps of one request, because a step is
  shorter than a wake-up, and sleep when it ends.
- The CPU and the NPU share memory bandwidth. A pass takes about 28 ms alone
  and up to 32 ms beside the codec of several requests.

## Sleep

Linux suspends the NPU after five idle seconds, and the next run waits 110 ms
for it. `Program::Start` therefore keeps it awake for 30 s after a run, with a
driver query every 4 s, and `Device::Wake` starts waking it as soon as a request
arrives, before its CPU work. Awake with programs loaded, the machine takes
15.3 W instead of 12.2 W (December 25, 2026), so it does sleep after that.

## Bounded waits, QoS and shared devices

`xrt_backend.cpp` guards against three XRT/amdxdna failure modes:

- **Bounded run waits:** `run_wait` and `run_close` wait in bounded slices
  (up to 1 s per call, minimum 1 ms because `xrt::run::wait(0ms)` blocks
  indefinitely) against a monotonic deadline, retrying `EINTR` and backing off
  briefly on immediate pending wakeups. The default deadline is 10,000 ms
  (matching the XDNA2 TDR window) and can be overridden in milliseconds with
  `GUFO_NPU_WAIT_TIMEOUT_MS` (clamped to 1–600,000 ms, read once per process).
  If a run still does not quiesce before close, `run_close` leaks the stuck
  `Run` handle rather than calling `~xrt::run()` on an active command.
- **Normal-priority QoS on Linux:** `program_load` creates `xrt::hw_context`
  with `priority = 0x200` (`AMDXDNA_QOS_NORMAL_PRIORITY`) so Gufo shares the
  XDNA2 array with co-resident workloads, falling back without QoS (with a
  one-time stderr warning) only when XRT rejects QoS as unsupported.
- **Process-wide `xrt::device` sharing on Linux:** opened devices are shared
  per index for the process lifetime on Linux to avoid `-EBUSY` on close/reopen
  and XRT static-destruction races; Windows releases handles on close so
  `ProbeDevices` does not pin enumerated devices.

## Shim limits that shape the designs

- A buffer descriptor wraps at most 1023 in its inner dimensions and repeats
  at most 64 times; only the outermost (iteration) dimension may have stride 0,
  and a stride is at most 2^20 words.
- Offsets are int32 words: buffers stay under 2 GiB.
- Switching hardware contexts (xclbins) costs about 2-3 ms each way, so keep a
  phase of work inside one program. Where a switch is due, `Program::Enter`
  starts it beside CPU work.

## Testing

- `npu_host_ops_test` (CPU, hosted CI): vector paths against scalar formulas,
  attention against a naive loop, thread-pool rounds.
- `npu_device_test`, `npu_bfp_device_test` (label `npu`, skip without an NPU):
  products against double references; `npu_bfp_device_test <dir> bench n k
  rows` times one shape. `GUFO_NPU_PROFILE=1` prints per-dispatch pack, NPU
  and unpack times.
- `npu_qwen3dec_device_test <dir>`, `npu_qwen3pre_device_test <dir>` (label
  `npu`): passes and shared prefills of random weights against an f64
  reference, and the same bits for a row whatever is beside it.
- `qwen3_asr_npu_audio_encoder_hip_test`, `qwen3_tts_npu_speech_decoder_hip_test`
  and `qwen3_tts_npu_encoders_hip_test`: a checkpoint's outputs against the
  GPU's. `embedding_gemma2_npu_encoder_hip_test` does so for texts of every
  program, long before short ones too, and checks that a vector is the same alone
  and beside others. `embedding_gemma2_npu_encoder_layers_device_test <dir>`
  needs no checkpoint: random weights give the same bits in one dispatch and in
  two, also after a first one that was given up.
- `GUFO_NPU_PROFILE=1` also prints what each part of a transcription and of a
  speech frame takes.
- Timings are only meaningful while no other process uses the NPU: designs
  time-share the whole array.
