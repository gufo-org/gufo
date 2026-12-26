# Qwen3-ASR experiments

| Experiment | Decision / evidence |
| --- | --- |
| Fused LDS-staged decode GEMV | Retained; fixed reductions, official IDs unchanged, near measured DRAM ceiling. |
| QKV/gate-up dispatch grouping | Retained; shares inputs/weights without changing each row's dot product. |
| Audio output stays on GPU | Retained; host receives only finite-status scalar; exact transcript. |
| Overlapped audio/text loading | Retained; independent model-owned resources. |
| Model-specific hipBLASLt selection | Rank 6 retained for strongest prefill-boundary agreement, even though ranks 7/8 were slightly faster. Requalify after library changes. |
| Mapped decoder weights | Rejected: lower loading latency but 58% slower resident requests. |
| Official 104-token audio window | Rejected: encoder quality failure and nonfinite long fixture; parity gap remains open. |
| Fused SwiGLU / non-temporal weight loads | First rejected as slower. Now retained: gate, up and activation are one kernel from 192 prompt tokens, and the decode program streams its weights. |
| Handwritten BF16 prefill WMMA | First rejected as slower than hipBLASLt. Now retained over weights in 16×16 tiles that the waves read front to back; from 128–256 tokens the waves of a group share the inputs. Column pairs are summed from the same start as in the hipBLASLt kernel, so logits are bit-equal. |
| Matrix-core attention port | Not implemented: small fraction of measured request; quantify benefit first. |
| Strict two-pass argmax | Retained; exact ties only, nonfinite rows fail, 49/49 official IDs. Removes the biased 0.25-logit window and a reduction pass. |
| Explicit eager text-attention boundaries | Retained; independent BF16 formulas and matched upstream backend checks. Oracle metadata now records the actual nested implementations. |
| Production route cleanup | Retained; removes six environment switches, unused library attention and scratch; BLAS execution errors now fail the request. |
| Finish normalization within one wave | Retained; fewer barriers with the same sum tree and unchanged logits/tokens. No separate request-throughput gain claimed. |
| Native BF16 convolutions | Retained; LDS im2col and lossless weight packing replace MIOpen. Preserve the teacher's rotated K accumulation and BF16 rounding; exact raw outputs, unchanged encoder errors, 8.2% faster encoder. |
| Continuous batched decode and live transcription | Retained; zero-spill `B=1..8` batched decode GEMV and attention, KV slots grown on demand and freed on idle, self-batched pieces of one recording (1.65x-2.5x on 100-200 s), 1.68x-2.98x concurrent HTTP at C=2..8, and native live transcription. Transcripts equal main's. |
| Packed multi-slot prefill | Rejected; one prefill over several prompts changes the GEMM shapes, so a piece's text depended on its batch peers (a long recording's third piece flipped one token). It was 5.6% and 10% faster at C=4 and C=8. |
| Self-speculation with a 3-bit copy of the decoder | Retained; one dispatch drafts tokens and one exact pass of up to eight rows checks them, so the text stays that of greedy decoding. 93–100% of the drafts were accepted on the control clips. |
| Guess the transcript header in the prefill | Retained; the language header and the first text token are drafted within the prompt pass and kept only where the model chooses them, so the first text does not wait for steps of its own. |
| End a draft pass at a stop token | Retained; the pass ends when all of its rows have stopped. |
| 2- or 2.67-bit drafts, drafts that skip layers | Rejected; the additional wrong drafts cost more than the bandwidth saves. |
| Decode program: all decoder layers in one dispatch | Retained; the workgroups stay for the whole step and load weights before they wait for the stage before. Bit-exact for 1–8 rows. Replaces the captured HIP graph. |
| Lossless 12-bit decode copies | Retained; three quarters of the bytes per step, compared with the BF16 weights at load. |
| Token tables as one 12-bit matrix | Retained; the head and the embedding are the same matrix, which is compared at load. Both read the packed copy and the BF16 ones are not kept: 1.2 GiB less with equal bits and speed. |
| Free the BF16 layers and prefill from the 12-bit copies | Rejected; it would save another 2.7 GiB, but the prompt GEMMs are 10–40% slower. |
| Decode from the BF16 layers instead of 12-bit copies | Rejected; a step reads a third more bytes. |
| Token choice on the GPU for all rows | Retained; tokens come back instead of logits. Exact ties take the lowest ID and nonfinite rows fail, as in the argmax of one row. |
| Attention that serves both query heads of a key head and several tokens with one read | Retained; bit for bit the kernels for one token, shared with Qwen3-TTS. |
| Draft pass on a second stream | Rejected; both passes need the whole memory bandwidth. |
| Prompt pass in one dispatch | Rejected; Qwen3-TTS uses one up to 24 rows, but at 64 rows and more the separate GEMMs are faster. |
| Stop a draft launch whose workgroups wait too long | Retained; beside another GPU process the device can hold back workgroups until others end, so no wait may last. The launch ends after whole stages and the next one continues, with the same bits and no loss of speed. |
| End a draft pass at a doubtful token | Retained; it ends once the leads over the runners-up put the chance that all tokens are right below 86%. Seven drafts at any rate made reversed speech up to 19% slower than no drafts, as one of seven held; with this it takes 38–48% less time than without drafts, and clean speech as long as before. |
| One request before the further pieces of another | Retained; a recording admits its pieces eight decode steps apart while another request decodes. A short clip behind a 310 s recording takes 0.2–0.3 s instead of up to 1 s, the recording as long as before. |
| Decode weights in 8 bits with a scale per 32 columns, activations in 16 (`--npu`) | Retained; the state is 3.8% off that of the BF16 weights, with 8-bit activations before 6.9%. 500 LibriSpeech utterances have 164 word errors, the GPU 163. |
| Decode weights in 7 bits (`--npu`) | Rejected; 7% faster on a 10 s clip and 162 word errors, but the state is 6.5% off. |
| Drafts from 3-bit weights on the CPU (`--npu`) | Retained; the NPU checks up to 16 tokens in the time of one while the CPU drafts the next, from its own path to memory. |
| Audio encoder in one dispatch, its convolutions on the CPU (`--npu`) | Retained; 77 ms of `BfpGemm` products become one program and 7 ms of CPU. |
| Drafts with fewer layers, or a head of 1 bit or reduced width (`--npu`) | Rejected; they did not pay off. |

Next: cold-weight GEMM plan selection, launch overhead and long-form quality.
No precision reduction is qualified on the GPU by these experiments; the 3-bit
copies only propose tokens.
