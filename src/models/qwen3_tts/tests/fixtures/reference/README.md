# Qwen3-TTS reference values

What the official Qwen3-TTS code computes for fixed inputs. Three GPU tests
compare Gufo with these files. Do not replace them to make a change pass.

| Folder | Test | Content |
| --- | --- | --- |
| `speech_decoder` | `qwen3_tts_speech_decoder_hip_test` | Every decoder stage for the five frames written in the test. Large stages are sampled: 8,192 values each, spread by `pack_speech_decoder.py` |
| `base` | `qwen3_tts_base_encoders_hip_test`, `qwen3_tts_variant_talker_hip_test` | Recording, its codes, its speaker embedding and the values its codes are chosen from; prompt rows, greedy codes and their logits for a clone |
| `voice_design` | `qwen3_tts_voice_design_talker_hip_test` | Prompt rows, greedy codes and their logits for a described voice |

Files that end in `_bf16` hold the bits of bfloat16 values as `uint16`. The
prompt rows are sampled like the large decoder stages.

Gufo does not choose the same code everywhere. Where the two best candidates
are close, rounding decides, and every later code follows from that choice. The
official model in float32 differs from itself in bfloat16 about as often. The
talker test therefore gives Gufo the official codes at every step and compares
the logits.

The encoder test decodes Gufo's codes and the official codes of the recording
and allows a mean absolute error of 25% of the audio's mean level. An absolute
limit of 0.02, made for a recording with about a third of this level, was too
close here:

| Case | Error, relative | Absolute |
| --- | ---: | ---: |
| Gufo | 18.6% | 0.0194 |
| Gufo's values before the quantizer moved by one bfloat16 step, 24 random cases | 16-20% | 0.016-0.021, four above 0.02 |
| Official model in float32 | 36% | 0.038 |
| Planted encoder faults | 29% and 48% | 0.030 and 0.050 |

For this recording 25% is 0.026, so the limit is looser than 0.02. Some faults
in the quantizer stay below it: a wrong last codebook gives 24%. The other
checks of the encoder test cover them:

- **Values before the quantizer:** relative L2 below 1% from the official ones.
- **Quantizer:** every code must be the one that a second, plain quantizer
  chooses from the same values. It is part of the test, reads the codebooks from
  the model file itself and shares no code with the runtime. Another code is
  accepted only if its distance is equal within the rounding of a float sum.
- **Codes after the official codes:** with the official codes given at every
  step, at least 85% of each group's codes are equal.
- **Codes in a free run:** more than 55% equal in all, 95% in the first group
  and 90% in the second.
- **Rebuilt audio:** cosine above 0.93, besides the error limit.
- **Speaker embedding:** cosine above 0.9999.

## Origin

- Code: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) at
  `022e286b98fbec7e1e916cb940cdf532cd9f488e`, Apache-2.0.
- Models, Apache-2.0: `Qwen/Qwen3-TTS-12Hz-1.7B-Base` at
  `fd4b254389122332181a7c3db7f27e918eec64e3`, `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`
  at `5ecdb67327fd37bb2e042aab12ff7391903235d3`.
- Packages: torch 2.14.1, numpy 2.5.3, transformers 4.57.3, tokenizers 0.22.1.
  Everything ran on the CPU: the decoder in float32, the rest in bfloat16.
- Recording: `base/reference.wav` is the
  [English speech fixture](../../../../../../tests/functional/fixtures/audio/README.md),
  a real person's voice, converted to 24 kHz because the official speaker
  encoder takes nothing else. The repository maintainer authorized publishing
  the recording and also the codes and the speaker embedding made from it.

## Make them again

Run in `src/models/qwen3_tts/tests`, with `$OFFICIAL` the checkout above,
`$DEPS` a folder with the packages, `$BASE` and `$DESIGN` the model folders,
`$AUDIO` the folder of the English speech fixture and `$TMP` a scratch folder:

```sh
python3 - "$AUDIO/clear-english-voice.wav" fixtures/reference/base/reference.wav <<'EOF'
import sys, numpy as np, soundfile as sf
from scipy.signal import resample_poly
samples, rate = sf.read(sys.argv[1])
assert rate == 16000
samples = np.clip(resample_poly(samples, 3, 2), -1, 1 - 2**-15)
sf.write(sys.argv[2], samples, 24000, subtype="PCM_16")
EOF
from="--reference-root $OFFICIAL --dependency-root $DEPS"
# $TMP/codes.npy: the codes in speech_decoder_hip_test.cpp as int32 [5, 16]
python3 reference/probe_speech_decoder.py $from --model $BASE --codes $TMP/codes.npy --out $TMP/decoder
python3 reference/pack_speech_decoder.py --probe $TMP/decoder --out fixtures/reference/speech_decoder
python3 reference/probe_variant_talker.py $from --model $BASE --variant base \
  --audio fixtures/reference/base/reference.wav --transcript $AUDIO/clear-english-voice.txt \
  --out fixtures/reference/base
python3 reference/probe_variant_talker.py $from --model $DESIGN --variant voice_design \
  --out fixtures/reference/voice_design
```

The recording, the prompt rows and codes of the described voice come out the
same everywhere. The other files depend on how the CPU rounds and can differ
slightly on another kind of CPU, so their checksums need not repeat there.

## SHA-256

```text
16b55a27e19ed5f7ef1983e77bf0a89af7326d56aa8fe75791fa8389fa680203  base/greedy_codes.npy
c0522471d4fa986a7a705fb9e5f16e168a4d1aca3e72344bceedcb23bc005069  base/greedy_group_logits_bf16.npy
7e5fd637759d483e7ea68cb8ef5f7d2125ba3cbd38c30d6f6648f7d1875099d9  base/greedy_main_logits_bf16.npy
1be3b49e00ec05b0051c55a7383cfc63e23843b340a1d1f288085909bedef28b  base/greedy_prompt_bf16.npy
3832c8b368a8de1d942b7295e84ba3d473e1b88c9c89f1cc9b84f528905a0973  base/reference.wav
edd74806dd422541910949989f5323c1d4c3316706dacfc91bd9e80e93aebf9a  base/reference_codes.npy
70035f91cd10ccd67a1e1c807385dce13bffc74cc99c341b9056e98c4ce01273  base/reference_speaker_embedding.npy
3e9fe136a887f7cd4177630f0db220553baac7818527c3d487757a604b21615b  base/speech_acoustic_projection_bf16.npy
c1d8fed4ba40dfdf5fee827107b6f2285cedd837dcc4e37d2c0b830d95d70fb2  base/speech_semantic_projection_bf16.npy
9d4ddeb7254869951d95c54a8f6410a405919a86202ecf18611f251babd9694e  speech_decoder/decoder_0.npy
343c80b59d78c2dfda8877c4c5253dd8ad2ab682539773c44e5d617c36d1b58d  speech_decoder/decoder_1.npy
af5cbfd8c337952d6d31eafc3c67b5fbc8587fbd4dd48f98ce27f5030213deee  speech_decoder/decoder_2.npy
2afc265452d5465d2ae42538b7ce77f50504cad9786a18dd58344d23fe7b778f  speech_decoder/decoder_3.npy
d6f63e3b3bef2ee858280b31ed76b1880d299f40b210fedfb00244fe44682b23  speech_decoder/decoder_4.npy
72cceafff9ca5101e95c7fc3b32302b3e1993735e9aeef0415f5edcb3d7a58d2  speech_decoder/decoder_5.npy
e574181677276df478c1f2f1fd8d8f48a34d71fb7ff7cf1a8c94780e759a89ab  speech_decoder/pre_conv.npy
bd960fc5ab8f2d743e505803df258a31e3debeb11d444b0f6b7c55f54d71aac3  speech_decoder/quantizer.npy
a67e4985312122976907c43b09f627ec9cc5578e91a0b6de66ae6abfe33dbaa1  speech_decoder/transformer.npy
908cffbea0eedf1bff9985a437e0559efca7aa51722a297663a5a2d9736ff0a4  speech_decoder/upsample_0_0.npy
b2d32b01d5799ceaa6c88efed3545f6bd5c446e56cfa38641346dc9bd6e6c770  speech_decoder/upsample_0_1.npy
3b4535ab7a69c1f6e1e0ce0ec2483047f660750c037ca5de964dc0cdda1ec9a1  speech_decoder/upsample_1_0.npy
4a2100ff6c9e473b397a340eb0f9a0a9f463508e1370edf894297796572db327  speech_decoder/upsample_1_1.npy
5b7e0a3aa3bfcaa5ff1021a1490e427fcfcc380d8180feb463c26ae84bfcaa49  speech_decoder/waveform.npy
78989dd484d560026e7e42631d95f07e7ba9b39c7141e0579843b2241c915aa8  voice_design/greedy_codes.npy
5fc59f3f63808ce963e9c565130309d1b8db871ef6f4616955ec969b27236120  voice_design/greedy_group_logits_bf16.npy
7969e2beff06f3b3a144182473bfd3ac6bbae547f51849a0cc618bfd3bd863cf  voice_design/greedy_main_logits_bf16.npy
1a400e7d87f0e002492d33ec0e67d1a16309300fe128b45068afdec1b0d97d40  voice_design/greedy_prompt_bf16.npy
```
