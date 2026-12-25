# Qwen3-TTS experiments

| Experiment | Decision / evidence |
| --- | --- |
| Stable single-frame decoder GEMMs on ROCm 10.1 | Retained: avoid the one-row GEMV shortcut's different sum tree. Exact incremental/reference suffixes return across frame 300, with unchanged waveform limits. [Migration checks](ROCM.md). |
| Model-private GEMV and shared input columns | Retained; fixed FP32 reduction, independent FP64 controls and model gates. |
| Aligned device weight copies | Retained; better resident throughput than mapped execution. |
| QKV/gate-up, norm/RoPE/cache and codec-embedding fusion | Retained; same group order and boundary checks, fewer dispatches. |
| Partial top-k and vocabulary repetition flags | Retained; preserves candidates, distribution and RNG sequence. |
| Windowed-sinc input resampling | Retained with identity/passband/stopband controls. |
| Speaker residual buffer isolation | Retained; independent embedding cosine 0.999997. |
| Mapped prompt embeddings | Rejected: no credible end-to-end gain; route removed. |
| HIP graph replay | Removed: a decode step and a predictor frame are one dispatch each, so nothing is left to replay. |
| GPU masked top-k | Screened: only 0.7% gain in bounded greedy request; no production replacement. |
| Precomputed SnakeBeta exponents | Rejected: about 1% slower. |
| Decoder GEMM layouts / hipBLASLt | Rejected: neutral/slower or failed exactness; F32 library ceiling remains. |
| Stateful waveform streaming | Retained: causal convolution histories and attention KV; exact buffered waveform through the 300-frame boundary, without re-decoding growing prefixes. |
| Sampling controls | Retained: temperature before nucleus filtering and all boundary ties for top-k; independent predictor controls. |
| Upstream BF16 operation boundaries | Retained: correct codec/text addition, RMSNorm, RoPE and eager attention casts; independent exact operator checks and fixed-history predictor traces. |
| Library GEMM for predictor parity | Rejected: fixed-history ROCm argmax agreement was 40/45 versus 41/45 with the native GEMV; it did not resolve the remaining rounding differences. |
| Four-wave short GEMV | Rejected: exact output but no complete-request speed improvement. |
| 128-thread short attention | Retained: about 3% faster kernel at 2–32 keys, with exact output; 64 threads were slower. |
| Remove redundant KV clearing and FP32 attention scratch | Retained: visible rows are overwritten before use; exact cancellation/shorter-prompt replay, 32 MiB less scratch at context 4096. |
| Growing streamed chunks | Retained: 1, 1, 2, 3, 4, 6, 9 and 14 frames, then 16, instead of four first. Buffered and streamed waveforms are equal and playback never waits. |
| Reusable Base waveform-reference state | Retained: exact convolution/KV snapshot, one bounded prefix per runtime; skips reference decoding on repeated voice-clone requests. |
| Lossless 12-bit decode copies | Retained: a weight is its sign, a 4-bit exponent relative to its row and its mantissa; the few below that range are escapes. Three quarters of the bytes per token. Every copy is decoded and compared at load. |
| Row regrouping / LDS activation staging | Rejected: exact output but slower projection controls. |
| Non-temporal weight loads | Retained in the kernels that load weights ahead of their use; in the earlier kernels they cost 2% of a request. |
| Generic talker hipBLASLt prefill | Rejected: failed the five-main-code oracle gate. |
| Finish normalization within one wave | Retained: fewer barriers with the same sum tree; independent operator and exact waveform replay checks. |
| Parallel mmap population before upload | Retained: cold startup includes weight reads; no additional persistent weight copy. |
| Upload only talker and waveform-decoder components | Retained: unused encoder weights excluded; all variants load and preserve exact synthesis/decoder replay. |
| Compact reference snapshots | Retained: only live convolution/attention rows, exact replacement/cancellation and 300-frame boundary replay. |
| Speaker softmax scratch synchronization | Corrected: independent FP64 check and fresh-process voice-cloning replay; cached references previously hid nondeterminism. |
| Continuous batched talker and code predictor (`B = 1..8`) | Retained: frame-level GPU batch worker shares one BF16 weight read per step across up to 8 slots with unchanged `B = 1` reduction order and byte-exact WAV/PCM output (`2.44x–2.64x` at `C = 4`, `3.13x–3.43x` at `C = 8`, zero `C = 1` regression). Extra slots allocate compactly from prompt length, copy-grow on demand during decode, and free on worker idle (`+0 MiB` steady-state GTT). |
| Code predictor on four CPU threads (`--npu`) | Retained; logit error against FP32 falls from 1.4% on the NPU to 0.6%, 38 to 10 ms per frame. |
| Talker weights in 8 bits with a scale per 32 columns, activations in 16 (`--npu`) | Retained; the state is 1.7% off that of the BF16 weights and 99.5% of 200 best codes agree, with 8-bit activations before 4.5% and 96.5%. A pass takes 28 ms for up to 8 requests instead of 31 ms for one. |
| Talker weights in 7 bits (`--npu`) | Rejected; 10% faster, but the state is 3.0% off and 97.5% of the best codes agree. |
| Codec and reference encoders on the CPU (`--npu`) | Retained with AVX-512 BF16; the codec runs beside the talker's pass and keeps ten frames of its convolutions' past, so a chunk costs its own frames only. |
| Codec chunks of several frames (`--npu`) | Rejected; they did not pay off. |
| Prompt cost by the NPU program (`--npu`) | Retained; estimated by their rows, short prompts looked four times as slow and waited for frames that they had time for. |
| Fused gate/up GEMV with SwiGLU (`B = 1..4`) | Retained: same per-row reduction as the grouped GEMV, so codes and waveforms are identical to the separate kernels; eliminates a launch and FP32 gate/up round trip for `B <= 4` while keeping grouped GEMV for `B > 4`. |
| Wave-shuffle softmax maximum in talker attention (single and batched) | Retained: `fmaxf` is order-independent, so output is bit-exact; attention kernels 2–3% faster. |
| Register cache for post-residual RMSNorm rows | Rejected: the runtime-indexed array spilled to 48 B of scratch and made the kernel about 5% slower. |
| Incremental causal convolution over new rows only | Retained: im2col starts at the history offset across `Decode*Slot` incremental paths and kernel-1 convolutions skip im2col; exact streamed waveform. |
| Prompt GEMMs over tiled weights | Retained: the BF16 weights are rearranged in place into tiles of 16×16 that the waves read front to back. The products are summed in the order of the hipBLAS kernels they replace (three partial sums up to 64 tokens, one above), so the bits are the same. |
| One launch for query, key and value | Retained: one end where workgroups run out instead of three. |
| Decode program: all talker layers in one dispatch | Retained: the workgroups stay for the whole step, take items from one counter and load the weights of an item before they wait for the stage before it, so the memory does not go idle between stages. Bit-exact for 1–8 sequences. |
| Predictor frame in one dispatch | Retained: 15 codes through five layers with sampling on the GPU, bit-exact. |
| Prompt program for up to 24 rows | Retained: the decode program with the prompt order of sums. From about 28 rows the products take over and separate GEMMs are faster. |
| More than 120 workgroups in a program (80 for prompts) | Rejected: slower. |
| Attention that serves both query heads of a key head and several tokens with one read | Retained: every sum keeps its order, bit for bit. Used by the prefill, the batched decode and Qwen3-ASR. |
| Prefill all admitted requests in one pass | Retained: a prompt keeps the sum order of its own length, so its codes do not depend on its peers. |
| Prompts only when every listener has audio for them | Retained: the passes and chunks are timed, and prompts that would let a stream run dry wait a few frames. Prompts beyond the short ones run in parts of 256 tokens. The last of 8 simultaneous requests starts 60 ms later for it. |
| Fixed small prompt parts between frames | Rejected: streams still waited up to 217 ms, and the last of 8 requests started after 0.7 s, as every pass costs 32 tokens more than its own. |
| K/V slots at the size of their request | Retained: the first slot starts at 1,024 tokens and the others at 128, and they grow with the speech. |
| Speech-decoder weights loaded through its workspace | Retained: only the kernels' own order stays in memory. |
| Free the BF16 layers and prefill from the 12-bit copies | Rejected: the prompt GEMMs are 10–40% slower. |
| Voice-clone references | Retained: the quantizer is one kernel, and the waveform decoder reads only the end of the reference that its state depends on. Same waveforms. |
| Speculative predictor codes | Rejected: the best coupling with a cheap draft matched the sampled code in 64% of the frames for the first code group and 14% for the last. |
| `v_dot2_f32_bf16` in decode kernels | Rejected: it rounds differently from the fused multiply-adds of the reference. |
| Prompt prefill in the GEMV order | Rejected: other bits than the order the model was validated with. |

Next: broaden long-request replay coverage and qualify long reference clips
before wider optimization. See [quality](QUALITY.md); on the GPU no
lower-precision production change is justified by these measurements.
