# Qwen3-TTS reference values

What the official Qwen3-TTS code computes for fixed inputs. Three GPU tests
compare Gufo with these files. Do not replace them to make a change pass.

| Folder | Test | Content |
| --- | --- | --- |
| `speech_decoder` | `qwen3_tts_speech_decoder_hip_test` | Every decoder stage for the five frames written in the test. Large stages are sampled: 8,192 values each, spread by `pack_speech_decoder.py` |
| `base` | `qwen3_tts_base_encoders_hip_test`, `qwen3_tts_variant_talker_hip_test` | Recording, its codes and speaker embedding; prompt rows and greedy codes of a clone |
| `voice_design` | `qwen3_tts_voice_design_talker_hip_test` | Prompt rows and greedy codes of a described voice |

`greedy_prompt_bf16.npy` holds the bits of bfloat16 values as `uint16`.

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

## SHA-256

```text
16b55a27e19ed5f7ef1983e77bf0a89af7326d56aa8fe75791fa8389fa680203  base/greedy_codes.npy
9ada0d21953bae2caf22106bbe3bacd0cae9402a00715655375fdafbd600dd48  base/greedy_prompt_bf16.npy
3832c8b368a8de1d942b7295e84ba3d473e1b88c9c89f1cc9b84f528905a0973  base/reference.wav
edd74806dd422541910949989f5323c1d4c3316706dacfc91bd9e80e93aebf9a  base/reference_codes.npy
70035f91cd10ccd67a1e1c807385dce13bffc74cc99c341b9056e98c4ce01273  base/reference_speaker_embedding.npy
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
3730aad466c6c439ca89bfed2f73b1f96f54fd987f299c3034db032ffa75a0c5  voice_design/greedy_prompt_bf16.npy
```
