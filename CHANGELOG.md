# Changelog

Notable user-facing changes are recorded here. Gufo follows
[Semantic Versioning](https://semver.org/) under the compatibility policy in
[the release guide](docs/internal/releasing.md).

## [0.46.0](https://github.com/gufo-org/gufo/compare/v0.45.0...v0.46.0) (2026-12-31)


### ⚠ BREAKING CHANGES

* **cli:** read every command line with clap's standard parsing ([#2596](https://github.com/gufo-org/gufo/issues/2596))

### Features

* **cache:** log the checkpoint id of each disk restore ([#2699](https://github.com/gufo-org/gufo/issues/2699)) ([@sdwilsh](https://github.com/sdwilsh)) ([aeeda00](https://github.com/gufo-org/gufo/commit/aeeda005f5388fb04c9aae38c9d736ef80480f67))
* **clef-2:** add Cloudflare's Clef-2 decision model ([#2633](https://github.com/gufo-org/gufo/issues/2633)) ([@fedeizzo](https://github.com/fedeizzo)) ([22e94b5](https://github.com/gufo-org/gufo/commit/22e94b541ede6d49af089b5f6485cde4186565bf))
* **cli:** install shell completions for bash, zsh and fish ([#2607](https://github.com/gufo-org/gufo/issues/2607)) ([@fedeizzo](https://github.com/fedeizzo)) ([3eeeacf](https://github.com/gufo-org/gufo/commit/3eeeacf6a1f974599e2a107c0fa2f1bc203a47d3))
* **cli:** list the running servers in gufo diagnose ([#2546](https://github.com/gufo-org/gufo/issues/2546)) ([@fedeizzo](https://github.com/fedeizzo)) ([341ba57](https://github.com/gufo-org/gufo/commit/341ba5725ce9e9fd398ad3a95606f3ce602ccdac))
* **deepseek41flash:** stream experts on either machine of a pair ([#2612](https://github.com/gufo-org/gufo/issues/2612)) ([@francescobozzo](https://github.com/francescobozzo)) ([cc8a9bf](https://github.com/gufo-org/gufo/commit/cc8a9bf5b535a0092a792d7c1238849bcbdcc888))
* **ext:** let extensions bring their own expert cache ([#2627](https://github.com/gufo-org/gufo/issues/2627)) ([@franzmoca](https://github.com/franzmoca)) ([a5564fd](https://github.com/gufo-org/gufo/commit/a5564fd75fccfa02f7bc6d324cc7d43ae4be77bb))
* **image:** run few-step LoRAs on their own noise schedule ([#2600](https://github.com/gufo-org/gufo/issues/2600)) ([@francescobozzo](https://github.com/francescobozzo)) ([0bde335](https://github.com/gufo-org/gufo/commit/0bde335c2e32dc042ea80c49d6812628fbe9a11b))
* **minimax-h3:** apply LoRAs with --lora and add Turbo presets ([#2645](https://github.com/gufo-org/gufo/issues/2645)) ([@francescobozzo](https://github.com/francescobozzo)) ([4fbf3a3](https://github.com/gufo-org/gufo/commit/4fbf3a3b44e3e2c418d177e2cda94659741a8998))
* **minimax-h3:** follow reference images, videos and sounds, and make 4 to 15 second videos ([#2680](https://github.com/gufo-org/gufo/issues/2680)) ([@francescobozzo](https://github.com/francescobozzo)) ([38081ca](https://github.com/gufo-org/gufo/commit/38081ca3a052410be254d338bd4ec236d9df131f))
* **nemochonk:** support per-request LoRA adapters for NemoChonk Nano ([#2639](https://github.com/gufo-org/gufo/issues/2639)) (@EstatorMator) ([8c39386](https://github.com/gufo-org/gufo/commit/8c393860b59ae125e99afc696ad63db32099e1de))
* **qwen3-tts:** speak live text for voices cloned with a transcript ([#2538](https://github.com/gufo-org/gufo/issues/2538)) ([@fedeizzo](https://github.com/fedeizzo)) ([4e09e6c](https://github.com/gufo-org/gufo/commit/4e09e6cb8415f7e9dbd0787d8ad9c4037f462c9b))
* **qwen4-35b-a3b:** move to the Unsloth Dynamic 3.5 weights and run UD-Q8_K_XL as stored ([#2662](https://github.com/gufo-org/gufo/issues/2662)) ([@francescobozzo](https://github.com/francescobozzo)) ([ccb7761](https://github.com/gufo-org/gufo/commit/ccb7761f705bfb9bf66d0f33db4674ada9d03603))
* **qwen4exp:** accept the Qwen4-35B-A3B geometry in TP=2 SplitFits ([#2671](https://github.com/gufo-org/gufo/issues/2671)) ([@bobsummerwill](https://github.com/bobsummerwill)) ([3e131a7](https://github.com/gufo-org/gufo/commit/3e131a7dbca9d39681f2faf028a3f441f90ef652))
* **qwen4exp:** support 16-way batched decode with MTP and LoRA ([#2437](https://github.com/gufo-org/gufo/issues/2437)) (@NikolayGusev-astra) ([dc0abb1](https://github.com/gufo-org/gufo/commit/dc0abb142ee1e3510ad69cda400b83dbd6e54ff2))
* **serve:** export Prometheus metrics from the TTS server ([#2623](https://github.com/gufo-org/gufo/issues/2623)) ([@sdwilsh](https://github.com/sdwilsh)) ([e12a7bc](https://github.com/gufo-org/gufo/commit/e12a7bc73e344330ebefe9df04661f73d86493d9))
* **server:** accept reasoning.context on the Responses API ([#2515](https://github.com/gufo-org/gufo/issues/2515)) ([@chielteuben](https://github.com/chielteuben)) ([2f4286f](https://github.com/gufo-org/gufo/commit/2f4286f40383d2b3a2cdbb7611f87df9f6b05f29))
* **serve:** warn about memory for models on the NPU and while another server loads ([#2616](https://github.com/gufo-org/gufo/issues/2616)) ([@fedeizzo](https://github.com/fedeizzo)) ([555b36c](https://github.com/gufo-org/gufo/commit/555b36c6718016757dfbc15c7a05c520e6d5c82c))
* **serve:** warn when host memory cannot be pinned ([#2592](https://github.com/gufo-org/gufo/issues/2592)) ([@fedeizzo](https://github.com/fedeizzo)) ([db5e50b](https://github.com/gufo-org/gufo/commit/db5e50b874eba069625ae8ab5e598a3f019e9069))
* **serving:** announce a model's memory need and warn before it does not fit ([#2560](https://github.com/gufo-org/gufo/issues/2560)) ([@fedeizzo](https://github.com/fedeizzo)) ([cb2674b](https://github.com/gufo-org/gufo/commit/cb2674bb1f97d36104388cda9d2dc96724650e48))
* **serving:** every large text model announces the memory it needs ([#2597](https://github.com/gufo-org/gufo/issues/2597)) ([@fedeizzo](https://github.com/fedeizzo)) ([21a4fc7](https://github.com/gufo-org/gufo/commit/21a4fc7d03047be12afff2790f0b27730b5151d1))
* **serving:** every model announces the memory it needs ([#2613](https://github.com/gufo-org/gufo/issues/2613)) ([@fedeizzo](https://github.com/fedeizzo)) ([2a6ef50](https://github.com/gufo-org/gufo/commit/2a6ef50d693b9382d8f39bf054af7143789123fc))
* **serving:** let gufo serve processes on one machine find each other ([#2545](https://github.com/gufo-org/gufo/issues/2545)) ([@fedeizzo](https://github.com/fedeizzo)) ([5eb52a2](https://github.com/gufo-org/gufo/commit/5eb52a2875848ff3edca9502f469a5d7ef5555ed))
* **serving:** warn before a load whose host memory exceeds the memory limit of its cgroup ([#2630](https://github.com/gufo-org/gufo/issues/2630)) ([@sdwilsh](https://github.com/sdwilsh)) ([8c3af3a](https://github.com/gufo-org/gufo/commit/8c3af3aa1bc7c0e458fea6c0b0cc796534d676b2))
* **tp2:** support text LoRA adapters on a DeepSeek V4.1 Flash pair ([#2714](https://github.com/gufo-org/gufo/issues/2714)) ([@fedeizzo](https://github.com/fedeizzo)) ([21854c1](https://github.com/gufo-org/gufo/commit/21854c1304aa14191a5a365c7a1ce8d3d8f4a599))


### Bug Fixes

* **asr:** copy log-mel frames through pinned host memory ([#2554](https://github.com/gufo-org/gufo/issues/2554)) ([@fedeizzo](https://github.com/fedeizzo)) ([b69ed7e](https://github.com/gufo-org/gufo/commit/b69ed7ec661604c1f813e79c78694ef02f7a9810))
* **asr:** keep the draft decoder from hanging beside another GPU process ([#2558](https://github.com/gufo-org/gufo/issues/2558)) ([@fedeizzo](https://github.com/fedeizzo)) ([db9b741](https://github.com/gufo-org/gufo/commit/db9b741ccb37098e477e6093410e9ef6f51df41e))
* **audio:** play MP4 audio that is shorter than its edit list ([#2653](https://github.com/gufo-org/gufo/issues/2653)) ([@francescobozzo](https://github.com/francescobozzo)) ([86d565c](https://github.com/gufo-org/gufo/commit/86d565c9844f546073dd32e92a49fc8f9d162eca))
* **bench:** size the measured turn without the template's fixed tokens above depth 0 ([#2684](https://github.com/gufo-org/gufo/issues/2684)) ([@francescobozzo](https://github.com/francescobozzo)) ([3919865](https://github.com/gufo-org/gufo/commit/3919865271f462301170e1ea3b00929baf5dae03))
* **cache:** keep a queued prompt checkpoint when RAM pressure demotes a deeper one ([#2649](https://github.com/gufo-org/gufo/issues/2649)) ([@fedeizzo](https://github.com/fedeizzo)) ([79e01bb](https://github.com/gufo-org/gufo/commit/79e01bbc4e5764d100b4b73f82be6e880e7bcbe9))
* **cache:** keep the process out of the device addresses of registered memory ([#2690](https://github.com/gufo-org/gufo/issues/2690)) ([@francescobozzo](https://github.com/francescobozzo)) ([a8bd289](https://github.com/gufo-org/gufo/commit/a8bd289604c2d9a41f6d98de08dba4fc89d0a9be))
* **cache:** keep the RAM cache within the memory Windows can commit ([#2615](https://github.com/gufo-org/gufo/issues/2615)) ([@francescobozzo](https://github.com/francescobozzo)) ([f40167f](https://github.com/gufo-org/gufo/commit/f40167f8604fa9b406bf14d73f06c5df4bd4a010))
* **cache:** log when the RAM cache takes host pages ([#2552](https://github.com/gufo-org/gufo/issues/2552)) ([@fedeizzo](https://github.com/fedeizzo)) ([d932671](https://github.com/gufo-org/gufo/commit/d932671b9e4c2ee46ddd6eefcd952d6cd023ff92))
* **cache:** prevent two rare crashes when the prompt cache gives up state ([#2542](https://github.com/gufo-org/gufo/issues/2542)) ([@fedeizzo](https://github.com/fedeizzo)) ([10a56a5](https://github.com/gufo-org/gufo/commit/10a56a53b2ffeac7045db1b4513fec2ea4c06386))
* **cache:** refuse a disk restore whose last checksum fails late ([#2541](https://github.com/gufo-org/gufo/issues/2541)) ([@fedeizzo](https://github.com/fedeizzo)) ([a1d6dce](https://github.com/gufo-org/gufo/commit/a1d6dcec2ef80f85f985df7dc88af73acfd00d1d))
* **ci:** compare kernels whose parameters changed in check-kernel-resources ([#2648](https://github.com/gufo-org/gufo/issues/2648)) ([@fedeizzo](https://github.com/fedeizzo)) ([dcc6ac0](https://github.com/gufo-org/gufo/commit/dcc6ac07ec5efdc4f70038b5e19f52f9f5d1ab7c))
* **constraint:** bound the work of compiling JSON schemas ([#2522](https://github.com/gufo-org/gufo/issues/2522)) ([@fedeizzo](https://github.com/fedeizzo)) ([02a649a](https://github.com/gufo-org/gufo/commit/02a649aa41dd67e87c67402908238226bd2e4f2c))
* **deepseek41flash:** answer short prompts on Q4 pairs instead of stopping both machines ([#2730](https://github.com/gufo-org/gufo/issues/2730)) ([@francescobozzo](https://github.com/francescobozzo)) ([2661355](https://github.com/gufo-org/gufo/commit/26613550fc7d5d038ee765a608962a76bc58aced))
* **deepseek41flash:** keep seeded replies the same in a batch ([#2660](https://github.com/gufo-org/gufo/issues/2660)) ([@spragnode](https://github.com/spragnode)) ([4b5abd8](https://github.com/gufo-org/gufo/commit/4b5abd83c5c590b7e28732dfa6e98ce1488fec25))
* **deepseek41flash:** leave narrowed F32 routers out of the resident weight count ([#2626](https://github.com/gufo-org/gufo/issues/2626)) ([@sdwilsh](https://github.com/sdwilsh)) ([95249d4](https://github.com/gufo-org/gufo/commit/95249d4a3efe9d53f570442c0686f08016e37ebc))
* **deepseek41flash:** mix all rows of a draft batch in one launch ([#2562](https://github.com/gufo-org/gufo/issues/2562)) ([@fedeizzo](https://github.com/fedeizzo)) ([13df3f7](https://github.com/gufo-org/gufo/commit/13df3f72c2d3f3a951619c6dec421d59e4475783))
* **deepseek41flash:** restart a stopped GPU queue in more waits of a pair ([#2716](https://github.com/gufo-org/gufo/issues/2716)) ([@fedeizzo](https://github.com/fedeizzo)) ([e419a8c](https://github.com/gufo-org/gufo/commit/e419a8c590a552685cb0cdd08985d60c589aff39))
* **deepseek41flash:** see the first product of a chained matvec from every workgroup ([#2706](https://github.com/gufo-org/gufo/issues/2706)) ([@fedeizzo](https://github.com/fedeizzo)) ([c7cffab](https://github.com/gufo-org/gufo/commit/c7cffab59336c6f645e33cecf9527af0a644deae))
* **deepseek41flash:** wait for the residual mix before a decode step uses it ([#2697](https://github.com/gufo-org/gufo/issues/2697)) ([@fedeizzo](https://github.com/fedeizzo)) ([7906f0e](https://github.com/gufo-org/gufo/commit/7906f0ec8a96d7a0879ee4d3cabe7be442d71764))
* **diagnose:** report when the system refuses to map /dev/kfd ([#2642](https://github.com/gufo-org/gufo/issues/2642)) ([@francescobozzo](https://github.com/francescobozzo)) ([c105553](https://github.com/gufo-org/gufo/commit/c105553aba4769b1a3473d76f419f7698f29faa5))
* **diagnostics:** correct gufo diagnose reports and move them to Rust ([#2573](https://github.com/gufo-org/gufo/issues/2573)) ([@fedeizzo](https://github.com/fedeizzo)) ([1bd3d63](https://github.com/gufo-org/gufo/commit/1bd3d63f7bba1e1fe9893996141aae6ac1be9bfb))
* **expert-stream:** keep the expert cache within the host RAM Windows lets the GPU use ([#2619](https://github.com/gufo-org/gufo/issues/2619)) ([@francescobozzo](https://github.com/francescobozzo)) ([4da5cd8](https://github.com/gufo-org/gufo/commit/4da5cd873eee8af0baa9ff267770fa9ea1119518))
* **ext:** retry build-tree cleanup to ride out transient Windows locks ([#2705](https://github.com/gufo-org/gufo/issues/2705)) ([@yelliver](https://github.com/yelliver)) ([a925c95](https://github.com/gufo-org/gufo/commit/a925c950db0fb3cacd952f21e4c5ad52efa8349c))
* five small fixes for a lost GPU, error statuses, kernels, logs and CI ([#2602](https://github.com/gufo-org/gufo/issues/2602)) ([@fedeizzo](https://github.com/fedeizzo)) ([b7a46da](https://github.com/gufo-org/gufo/commit/b7a46dac66da3961f97bcf7b5c6a956dec7fff84))
* **gguf:** strip trailing singleton tensor dims (support for qwen4exp fine tunes) ([#2663](https://github.com/gufo-org/gufo/issues/2663)) ([@stratus-ss](https://github.com/stratus-ss)) ([f3bb16e](https://github.com/gufo-org/gufo/commit/f3bb16e0c583dcf729f6096ef806c002e640f87e))
* give equal results for equal input in voice cloning and H3 prompts ([#2550](https://github.com/gufo-org/gufo/issues/2550)) ([@fedeizzo](https://github.com/fedeizzo)) ([0d4e785](https://github.com/gufo-org/gufo/commit/0d4e785599a7eeba1305669ff60ce40ad49c0bcc))
* **loom:** keep whole checkpoint images out of host memory with --cache-disk ([#2685](https://github.com/gufo-org/gufo/issues/2685)) ([@francescobozzo](https://github.com/francescobozzo)) ([5a49e9a](https://github.com/gufo-org/gufo/commit/5a49e9a373076c1095a334bfe15675aae2098495))
* **memory:** keep experts in memory with --stream-experts=false and in reserved GPU memory ([#2531](https://github.com/gufo-org/gufo/issues/2531)) ([@fedeizzo](https://github.com/fedeizzo)) ([f445166](https://github.com/gufo-org/gufo/commit/f445166f50178a9c36e720698a2c9a7220edca28))
* **minimax-h3:** stop a cancelled video job within seconds instead of a whole step ([#2601](https://github.com/gufo-org/gufo/issues/2601)) ([@francescobozzo](https://github.com/francescobozzo)) ([1abc9bf](https://github.com/gufo-org/gufo/commit/1abc9bf4a63a2d77bbb57a6de5de0ca311fc0cf9))
* **nemochonk:** log whether decoding can prefetch weights ([#2537](https://github.com/gufo-org/gufo/issues/2537)) ([@fedeizzo](https://github.com/fedeizzo)) ([7e53bc0](https://github.com/gufo-org/gufo/commit/7e53bc0f9c20841416831165fcc713fd7f70012b))
* **nemochonk:** separate side stream and probe concurrency before spin-waits ([#2512](https://github.com/gufo-org/gufo/issues/2512)) ([@thomas9120](https://github.com/thomas9120)) ([865708d](https://github.com/gufo-org/gufo/commit/865708d5289e0408d5a74c3414ac7fddd2632d80))
* **nemochonk:** stop 9 or more long sessions from crashing the server ([#2579](https://github.com/gufo-org/gufo/issues/2579)) ([@francescobozzo](https://github.com/francescobozzo)) ([2e12381](https://github.com/gufo-org/gufo/commit/2e12381fdd5c1396c07c90288589a4f74a111b4c))
* **nix:** allow loom-fun models in gufo-model-sync ([#2658](https://github.com/gufo-org/gufo/issues/2658)) ([@jumper149](https://github.com/jumper149)) ([97e3f4f](https://github.com/gufo-org/gufo/commit/97e3f4fb792314836ade98c3f19eb2cd62d029a8))
* **nix:** build FFmpeg with newer nixpkgs that replaced GnuTLS with OpenSSL ([#2641](https://github.com/gufo-org/gufo/issues/2641)) ([@francescobozzo](https://github.com/francescobozzo)) ([16e2a1d](https://github.com/gufo-org/gufo/commit/16e2a1dfd337f979d689ecc33fee295dbc9470ec))
* **nix:** only reset Strix Halo routers in the USB4 link kick ([#2587](https://github.com/gufo-org/gufo/issues/2587)) ([@francescobozzo](https://github.com/francescobozzo)) ([ab0b71c](https://github.com/gufo-org/gufo/commit/ab0b71cf6ba6874b23fe57a9fb262952ace0c4ea))
* **qwen3-tts:** let late voices catch up when single frames cannot keep pace ([#2608](https://github.com/gufo-org/gufo/issues/2608)) ([@fedeizzo](https://github.com/fedeizzo)) ([f770d55](https://github.com/gufo-org/gufo/commit/f770d554ade5db7de1a8b8381178f6bef340ed13))
* **qwen3-tts:** limit how long live speech waits for text in total ([#2529](https://github.com/gufo-org/gufo/issues/2529)) ([@fedeizzo](https://github.com/fedeizzo)) ([a1ee947](https://github.com/gufo-org/gufo/commit/a1ee947ba0052f993101c71ab494cd76e2326db9))
* **qwen4exp:** accept the Q5_0 PLE table so AtomicChat quants load ([#2576](https://github.com/gufo-org/gufo/issues/2576)) ([@yelliver](https://github.com/yelliver)) ([e831511](https://github.com/gufo-org/gufo/commit/e8315111b4108f5ca85f39a4b0435a8ca7128923))
* **qwen4exp:** count replicated MTP experts in TP weight plans ([#2520](https://github.com/gufo-org/gufo/issues/2520)) ([@hxhbluestar](https://github.com/hxhbluestar)) ([fa6eb5b](https://github.com/gufo-org/gufo/commit/fa6eb5b249f4868f435aeaab35794ff993b30473))
* **qwen4exp:** match uploaded formats in the scalar MTP audit ([#2673](https://github.com/gufo-org/gufo/issues/2673)) ([@nickkaltner](https://github.com/nickkaltner)) ([292da1b](https://github.com/gufo-org/gufo/commit/292da1b38907d54f98095cf0124571f094859618))
* **qwen4exp:** plan and test the planar Q6_K head only on GPUs that have it ([#2603](https://github.com/gufo-org/gufo/issues/2603)) ([@elhigu](https://github.com/elhigu)) ([696492c](https://github.com/gufo-org/gufo/commit/696492c499efeea4ade820cc276552f2706f634d))
* **qwen4exp:** preserve fused indexer reduction order across rocm sdks (part 2) ([#2644](https://github.com/gufo-org/gufo/issues/2644)) ([@nickkaltner](https://github.com/nickkaltner)) ([7d5fb23](https://github.com/gufo-org/gufo/commit/7d5fb235976fcac87c87138232aaed6180e5ed13))
* **qwen4exp:** preserve residual reduction order across ROCm SDKs ([#2632](https://github.com/gufo-org/gufo/issues/2632)) ([@nickkaltner](https://github.com/nickkaltner)) ([761e355](https://github.com/gufo-org/gufo/commit/761e355807f70606b0c7d498ce937e42b93384a9))
* **qwen:** keep the speech programs from hanging beside another GPU process ([#2618](https://github.com/gufo-org/gufo/issues/2618)) ([@fedeizzo](https://github.com/fedeizzo)) ([5b15dda](https://github.com/gufo-org/gufo/commit/5b15ddac04a71c1b7683f246801096a229e55f60))
* **runtime:** keep session buffers from evicting the GPU queues when freed ([#2725](https://github.com/gufo-org/gufo/issues/2725)) ([@francescobozzo](https://github.com/francescobozzo)) ([7e72f6f](https://github.com/gufo-org/gufo/commit/7e72f6f45e37d9cfde66fad6b5e3bde8b6045594))
* **serve:** count a starting video job as running ([#2535](https://github.com/gufo-org/gufo/issues/2535)) ([@fedeizzo](https://github.com/fedeizzo)) ([4962611](https://github.com/gufo-org/gufo/commit/4962611d4108a0609cdd67bee391a5adec0bd586))
* **serve:** count a video job as running until it is saved, and fix eight flaky or racy tests ([#2549](https://github.com/gufo-org/gufo/issues/2549)) ([@fedeizzo](https://github.com/fedeizzo)) ([5aaa2fc](https://github.com/gufo-org/gufo/commit/5aaa2fc04a97ab7b487c7dc6afea21f6ccdc7934))
* **serve:** keep idle connections open longer than clients reuse them ([#2728](https://github.com/gufo-org/gufo/issues/2728)) ([@francescobozzo](https://github.com/francescobozzo)) ([cafc0be](https://github.com/gufo-org/gufo/commit/cafc0be82707986df90afe19fa279499eeef5c2f))
* **server:** exit with the right status and log a client that left as 499 ([#2555](https://github.com/gufo-org/gufo/issues/2555)) ([@fedeizzo](https://github.com/fedeizzo)) ([d03115b](https://github.com/gufo-org/gufo/commit/d03115b15465161d5b87a74c8da80d00bddda2ef))
* **server:** record streamed pieces in the trace in order and fix flaky tests ([#2547](https://github.com/gufo-org/gufo/issues/2547)) ([@fedeizzo](https://github.com/fedeizzo)) ([c49fc82](https://github.com/gufo-org/gufo/commit/c49fc82b6fd6d047b30109682bf27a0141ad0065))
* **server:** send finished answers before the server stops, and fix flaky tests ([#2563](https://github.com/gufo-org/gufo/issues/2563)) ([@fedeizzo](https://github.com/fedeizzo)) ([ae8f007](https://github.com/gufo-org/gufo/commit/ae8f007dea5e28e6b6db1a1e7113406f8248f2a1))
* **serve:** shut down in order with status 75 on a lost GPU on Windows ([#2499](https://github.com/gufo-org/gufo/issues/2499)) ([@francescobozzo](https://github.com/francescobozzo)) ([b2429aa](https://github.com/gufo-org/gufo/commit/b2429aa6f0fb0d390fbeb098b76a1ffa331f4c01))
* **serving:** announce NPU memory for media and list the inputs a decision model accepts ([#2650](https://github.com/gufo-org/gufo/issues/2650)) ([@fedeizzo](https://github.com/fedeizzo)) ([079d1f8](https://github.com/gufo-org/gufo/commit/079d1f81dcbd39b7b9b939cdad1befe56eb1151c))
* **serving:** fail a video job whose worker panics and keep the queue running ([#2352](https://github.com/gufo-org/gufo/issues/2352)) ([@mduka](https://github.com/mduka)) ([e474a8d](https://github.com/gufo-org/gufo/commit/e474a8de7a0234e94e7c3fe5cb0c1bf86abef3d5))
* **serving:** keep an aligned replay within the shared state budget ([#2523](https://github.com/gufo-org/gufo/issues/2523)) ([@fedeizzo](https://github.com/fedeizzo)) ([c8fe085](https://github.com/gufo-org/gufo/commit/c8fe0858e60a2ae5194e2ba7855acabcc70977b2))
* **serving:** keep the server list in the data folder, and document several servers and container mounts ([#2589](https://github.com/gufo-org/gufo/issues/2589)) ([@fedeizzo](https://github.com/fedeizzo)) ([08ce20d](https://github.com/gufo-org/gufo/commit/08ce20d1ce79ed29bb45cbde7f4ba28909ebb207))
* **serving:** keep the streamed-expert cache out of the announced memory need ([#2625](https://github.com/gufo-org/gufo/issues/2625)) ([@sdwilsh](https://github.com/sdwilsh)) ([80fa318](https://github.com/gufo-org/gufo/commit/80fa31892f3cb0e94a93af9e29291b6935376ff7))
* **tp:** restart a GPU queue that stops with work pending in a pair ([#2687](https://github.com/gufo-org/gufo/issues/2687)) ([@fedeizzo](https://github.com/fedeizzo)) ([e784837](https://github.com/gufo-org/gufo/commit/e7848371bb353d907ca75a13adef1995e1a96f1d))
* **tp:** restart a stopped GPU queue in every wait of a pair ([#2691](https://github.com/gufo-org/gufo/issues/2691)) ([@fedeizzo](https://github.com/fedeizzo)) ([8467620](https://github.com/gufo-org/gufo/commit/846762027ba068be1769c979c70377faf7e5a754))
* try again when a signal interrupts opening the NPU ([#2606](https://github.com/gufo-org/gufo/issues/2606)) ([@fedeizzo](https://github.com/fedeizzo)) ([a6a876b](https://github.com/gufo-org/gufo/commit/a6a876ba0baa4d8e75a41417d668523918b8d976))
* **vision:** stop large images from resetting Windows GPUs and encode images 2-3x faster ([#2588](https://github.com/gufo-org/gufo/issues/2588)) ([@francescobozzo](https://github.com/francescobozzo)) ([b2825c1](https://github.com/gufo-org/gufo/commit/b2825c1c0bfa3d2424f0560aa952eeb1f6abb229))
* **windows:** start the HIP runtime without dedicated-only small-buffer chunks ([#2536](https://github.com/gufo-org/gufo/issues/2536)) (@M3ph15t) ([54ad842](https://github.com/gufo-org/gufo/commit/54ad842bd226d7701ca8d52fefbaaae75b1c43ed))


### Performance

* **cache:** rank and pin disk checkpoints without comparing all of them ([#2508](https://github.com/gufo-org/gufo/issues/2508)) ([@fedeizzo](https://github.com/fedeizzo)) ([31052b4](https://github.com/gufo-org/gufo/commit/31052b4a88865fc2a7c63928049d5eb6960890e8))
* **deepseek41flash:** copy round a loop in the current answer ([#2713](https://github.com/gufo-org/gufo/issues/2713)) ([@fedeizzo](https://github.com/fedeizzo)) ([2666efb](https://github.com/gufo-org/gufo/commit/2666efbbc3096c9df8d20ddb6f71431dd1fffd90))
* **deepseek41flash:** faster prefill and long-context decoding on a pair ([#2657](https://github.com/gufo-org/gufo/issues/2657)) ([@fedeizzo](https://github.com/fedeizzo)) ([12c9795](https://github.com/gufo-org/gufo/commit/12c979598d9ad8826e63de330c231c629b14dbc5))
* **deepseek41flash:** prefetch decode misses, with reads in flight sized by the drives' rate ([#2452](https://github.com/gufo-org/gufo/issues/2452)) ([@franzmoca](https://github.com/franzmoca)) ([1faa4f6](https://github.com/gufo-org/gufo/commit/1faa4f6c6819a9919ef5bf05f2b7fa9d85e6d7ec))
* **deepseek41flash:** speed up expert routing for several tokens and check kernel scratch in the package build ([#2543](https://github.com/gufo-org/gufo/issues/2543)) ([@fedeizzo](https://github.com/fedeizzo)) ([1beba5d](https://github.com/gufo-org/gufo/commit/1beba5d47cd72d924bbe6ba2b26812b329103ee5))
* **embedding-gemma2:** run all layers in one NPU dispatch and short texts on the CPU ([#2581](https://github.com/gufo-org/gufo/issues/2581)) ([@francescobozzo](https://github.com/francescobozzo)) ([86d53aa](https://github.com/gufo-org/gufo/commit/86d53aa493446b64989108813679dc48576e0076))
* **embedding-gemma2:** speed up the GPU and the NPU path ([#2620](https://github.com/gufo-org/gufo/issues/2620)) ([@fedeizzo](https://github.com/fedeizzo)) ([c230d29](https://github.com/gufo-org/gufo/commit/c230d29ef5c0d73e2fc1e6ca9035e312eb7e7192))
* **minimax-h3:** speed up denoising with exact kernel changes ([#2502](https://github.com/gufo-org/gufo/issues/2502)) ([@francescobozzo](https://github.com/francescobozzo)) ([87d7969](https://github.com/gufo-org/gufo/commit/87d79697e667b7783520784f3e32f9442ea1b1e5))
* **nemochonk:** draft copies from line-numbered and JSON views of the prompt ([#2664](https://github.com/gufo-org/gufo/issues/2664)) ([@neuvoai-org](https://github.com/neuvoai-org)) ([a85d75b](https://github.com/gufo-org/gufo/commit/a85d75bc34a789f894503493b0f59585882da2fc))
* **nemochonk:** encode images 1.5-2.5x faster with shorter pauses for other users ([#2598](https://github.com/gufo-org/gufo/issues/2598)) ([@francescobozzo](https://github.com/francescobozzo)) ([92d24d9](https://github.com/gufo-org/gufo/commit/92d24d97ac79eda1ca7d604a6b8126c02583e414))
* **nemochonk:** faster decoding and longer copies from the context ([#2652](https://github.com/gufo-org/gufo/issues/2652)) ([@francescobozzo](https://github.com/francescobozzo)) ([07845ea](https://github.com/gufo-org/gufo/commit/07845ea9b080a8cc385db3e0661faa05cd445d28))
* **nemochonk:** faster decoding for 8 to 16 users ([#2580](https://github.com/gufo-org/gufo/issues/2580)) ([@francescobozzo](https://github.com/francescobozzo)) ([980c94b](https://github.com/gufo-org/gufo/commit/980c94b9263648607d4eed23e60e96ec5ec59ef9))
* **nemochonk:** faster decoding, and top-p and top-k without the whole vocabulary head ([#2704](https://github.com/gufo-org/gufo/issues/2704)) ([@francescobozzo](https://github.com/francescobozzo)) ([a8c1d60](https://github.com/gufo-org/gufo/commit/a8c1d609d851319c1dbd41399612dcf8fe084685))
* **nemochonk:** speed up prompts, decoding with several users and the indexer's key selection ([#2583](https://github.com/gufo-org/gufo/issues/2583)) ([@fedeizzo](https://github.com/fedeizzo)) ([9ca3e7a](https://github.com/gufo-org/gufo/commit/9ca3e7a5403768c93f565dab4f6db3a22e380aeb))
* **nemochonk:** speed up streamed experts and fix startup on 64 GB systems ([#2594](https://github.com/gufo-org/gufo/issues/2594)) ([@francescobozzo](https://github.com/francescobozzo)) ([275de08](https://github.com/gufo-org/gufo/commit/275de08dd37dde9e21962a3b6a8d22422c2cd390))
* **npu:** speed up Qwen3-ASR and Qwen3-TTS on the NPU ([#2532](https://github.com/gufo-org/gufo/issues/2532)) ([@francescobozzo](https://github.com/francescobozzo)) ([1540a17](https://github.com/gufo-org/gufo/commit/1540a1752705d7fd0f86475acc2e05483ccad70d))
* **qwen-image:** speed up images by 4-6% and first requests by up to 16% ([#2700](https://github.com/gufo-org/gufo/issues/2700)) ([@francescobozzo](https://github.com/francescobozzo)) ([b426a27](https://github.com/gufo-org/gufo/commit/b426a27517a3255364f381bbe4fa23837d921161))
* **qwen3-reranker:** speed up GEMMs, attention and short batches ([#2621](https://github.com/gufo-org/gufo/issues/2621)) ([@fedeizzo](https://github.com/fedeizzo)) ([d2f7d5f](https://github.com/gufo-org/gufo/commit/d2f7d5f4df1e2775ff5b4915bd55f8f201cd4cf5))
* **qwen3.8-flash-next:** faster long prompts and several users ([#2586](https://github.com/gufo-org/gufo/issues/2586)) ([@fedeizzo](https://github.com/fedeizzo)) ([131f790](https://github.com/gufo-org/gufo/commit/131f790f356a67c697406b1cc835f076772041f1))
* **qwen4exp:** run routed experts in one launch and read every decode step ahead ([#2701](https://github.com/gufo-org/gufo/issues/2701)) ([@francescobozzo](https://github.com/francescobozzo)) ([76e5018](https://github.com/gufo-org/gufo/commit/76e50187af6cf2ccd44843525bd8bb4664a46b56))
* **qwen4exp:** speed up Flash-Next decode and sampled DFlash2 prose ([#2688](https://github.com/gufo-org/gufo/issues/2688)) ([@francescobozzo](https://github.com/francescobozzo)) ([7b67db0](https://github.com/gufo-org/gufo/commit/7b67db0b61e9eb412ac2c566124f15ffdd3ff5c1))
* **qwen4exp:** speed up prompts and MTP decoding ([#2585](https://github.com/gufo-org/gufo/issues/2585)) ([@fedeizzo](https://github.com/fedeizzo)) ([6a61fb5](https://github.com/gufo-org/gufo/commit/6a61fb5b82e56de8d13c33de4278d36f1e4bee63))
* **qwen4:** speed up decoding with and without drafters ([#2656](https://github.com/gufo-org/gufo/issues/2656)) ([@francescobozzo](https://github.com/francescobozzo)) ([c887aed](https://github.com/gufo-org/gufo/commit/c887aed93682f3b84e4b3d00aef66142ed498e41))
* **qwen:** compile the grouped BF16 prefill GEMM without SLP vectorization ([#2631](https://github.com/gufo-org/gufo/issues/2631)) ([@sdwilsh](https://github.com/sdwilsh)) ([4a3a5e5](https://github.com/gufo-org/gufo/commit/4a3a5e50b7bc311c5d55c9273d1d727ecfeaca90))
* **qwen:** read decode weights ahead more precisely ([#2556](https://github.com/gufo-org/gufo/issues/2556)) ([@francescobozzo](https://github.com/francescobozzo)) ([91065e3](https://github.com/gufo-org/gufo/commit/91065e32d8d25586fa21de62a3a3323359e7fbaf))
* **qwen:** recover DFlash2 throughput on ROCm 10.2 ([#2634](https://github.com/gufo-org/gufo/issues/2634)) ([@nickkaltner](https://github.com/nickkaltner)) ([dff5fdb](https://github.com/gufo-org/gufo/commit/dff5fdbe4e4f8f42efe9504692347e48d05ed5a6))
* **qwen:** use fewer transfer streams for Qwen 27B ([#2617](https://github.com/gufo-org/gufo/issues/2617)) ([@fedeizzo](https://github.com/fedeizzo)) ([9f62613](https://github.com/gufo-org/gufo/commit/9f6261379c770427c89c20dbbfa8837af3118571))
* **rocm:** use 2-op carry-free SWAR bias subtraction for Q6_K and Q3_K ([#2668](https://github.com/gufo-org/gufo/issues/2668)) ([@sixvolts](https://github.com/sixvolts)) ([0b11fe1](https://github.com/gufo-org/gufo/commit/0b11fe103b8d0f7a6656cac849fda4e64d96a4ae))
* **speculative:** copy files shown with line numbers on Inkling 2 and Qwen3.8-27B ([#2686](https://github.com/gufo-org/gufo/issues/2686)) ([@francescobozzo](https://github.com/francescobozzo)) ([1738cc7](https://github.com/gufo-org/gufo/commit/1738cc78d719f122eea941963bf711d19098e246))
* **speculative:** keep "\r\n" in prompt views of files that have it ([#2696](https://github.com/gufo-org/gufo/issues/2696)) ([@neuvoai-org](https://github.com/neuvoai-org)) ([74f2e05](https://github.com/gufo-org/gufo/commit/74f2e05003ff4454b8f1c1fb32660a0621b56fff))
* **steering:** share decode passes between stock and steered requests ([#2665](https://github.com/gufo-org/gufo/issues/2665)) (@KuharaLuke) ([2189639](https://github.com/gufo-org/gufo/commit/218963939d5e4f48e1166099e0ae30cd07b80ed8))


### Documentation

* **agents:** add decode and measurement lessons to the optimize-kernel skill ([#2659](https://github.com/gufo-org/gufo/issues/2659)) ([@francescobozzo](https://github.com/francescobozzo)) ([d3456fe](https://github.com/gufo-org/gufo/commit/d3456fe8dccdf52671477b8427a35c7e1b3b7870))
* **agents:** add vision encoder kernel lessons to the optimize-kernel skill ([#2599](https://github.com/gufo-org/gufo/issues/2599)) ([@francescobozzo](https://github.com/francescobozzo)) ([acb16e9](https://github.com/gufo-org/gufo/commit/acb16e9236746ece2c2e5c10ca504386d029ec19))
* **benchmarks:** carry the Loom package results over to v0.46.0 ([#2733](https://github.com/gufo-org/gufo/issues/2733)) ([@fedeizzo](https://github.com/fedeizzo)) ([0b3a923](https://github.com/gufo-org/gufo/commit/0b3a923b5e9807cceca1990119e2e1ae5e6abee2))
* **benchmarks:** confirm the Loom package results for v0.46.0 ([#2727](https://github.com/gufo-org/gufo/issues/2727)) ([@francescobozzo](https://github.com/francescobozzo)) ([f69044d](https://github.com/gufo-org/gufo/commit/f69044d166bdab111f867c3bb31019a07565126c))
* **benchmarks:** re-measure DeepSeek V4.1 Flash ([#2732](https://github.com/gufo-org/gufo/issues/2732)) ([@fedeizzo](https://github.com/fedeizzo)) ([acf0a2a](https://github.com/gufo-org/gufo/commit/acf0a2aeefc8ecc24ac93c0783ed4b462c9eb615))
* **benchmarks:** re-measure Inkling 2 Mini ([#2712](https://github.com/gufo-org/gufo/issues/2712)) ([@francescobozzo](https://github.com/francescobozzo)) ([5efa445](https://github.com/gufo-org/gufo/commit/5efa445e773f935f4cbb52bfa741c239a1cbbab4))
* **benchmarks:** re-measure MiniMax H3 ([#2726](https://github.com/gufo-org/gufo/issues/2726)) ([@francescobozzo](https://github.com/francescobozzo)) ([8e3a322](https://github.com/gufo-org/gufo/commit/8e3a32203cb44cfadb5ca1a6b24ee7d0fec6542e))
* **benchmarks:** re-measure NemoChonk Nano ([#2717](https://github.com/gufo-org/gufo/issues/2717)) ([@fedeizzo](https://github.com/fedeizzo)) ([4f07ce2](https://github.com/gufo-org/gufo/commit/4f07ce23aa4882f7469f184762d24a9389343c47))
* **benchmarks:** re-measure Qwen3-ASR and Qwen3-TTS on the GPU ([#2709](https://github.com/gufo-org/gufo/issues/2709)) ([@francescobozzo](https://github.com/francescobozzo)) ([a3bd007](https://github.com/gufo-org/gufo/commit/a3bd0070ce6c9f85bf8b4dcd3e4a7e836aac8510))
* **benchmarks:** re-measure Qwen3.8 27B ([#2720](https://github.com/gufo-org/gufo/issues/2720)) ([@fedeizzo](https://github.com/fedeizzo)) ([7fc4ed7](https://github.com/gufo-org/gufo/commit/7fc4ed788e7c036e7f1d6913e081adefc3afa7ac))
* **benchmarks:** re-measure Qwen3.8 Flash-Next ([#2718](https://github.com/gufo-org/gufo/issues/2718)) ([@francescobozzo](https://github.com/francescobozzo)) ([de9cab9](https://github.com/gufo-org/gufo/commit/de9cab90a81435d589d038a03ba09a940d7faa15))
* **benchmarks:** re-measure Qwen4 35B-A3B ([#2722](https://github.com/gufo-org/gufo/issues/2722)) ([@francescobozzo](https://github.com/francescobozzo)) ([f5b6dfb](https://github.com/gufo-org/gufo/commit/f5b6dfb1cba15d994fbc797db39b3e3142b35dcb))
* **benchmarks:** re-measure YuE2 ([#2711](https://github.com/gufo-org/gufo/issues/2711)) ([@francescobozzo](https://github.com/francescobozzo)) ([f51c51a](https://github.com/gufo-org/gufo/commit/f51c51a451570ae9a15bc43e16c3ecf6f0119ee6))
* **deepseek41flash:** name the limit of repeatable seeded replies ([#2724](https://github.com/gufo-org/gufo/issues/2724)) ([@fedeizzo](https://github.com/fedeizzo)) ([bd5c3eb](https://github.com/gufo-org/gufo/commit/bd5c3eb37847bacdecd3a7175e40d40c11e58f74))
* explain jumps in a server's resident memory ([#2551](https://github.com/gufo-org/gufo/issues/2551)) ([@fedeizzo](https://github.com/fedeizzo)) ([aacf7f2](https://github.com/gufo-org/gufo/commit/aacf7f26324151ffc99a486be19c37935c16b017))
* **models:** show Clef-2 in the model overview figure ([#2651](https://github.com/gufo-org/gufo/issues/2651)) ([@fedeizzo](https://github.com/fedeizzo)) ([b874b04](https://github.com/gufo-org/gufo/commit/b874b04327ad6e8320a1d3175767a790b60c2150))
* **nemochonk:** remove the speed section from the model page ([#2503](https://github.com/gufo-org/gufo/issues/2503)) ([@francescobozzo](https://github.com/francescobozzo)) ([93a02f9](https://github.com/gufo-org/gufo/commit/93a02f96548991bd4e68a865e8b3e3f104f36563))


### Code Refactoring

* **cli:** read every command line with clap's standard parsing ([#2596](https://github.com/gufo-org/gufo/issues/2596)) ([@fedeizzo](https://github.com/fedeizzo)) ([265cb14](https://github.com/gufo-org/gufo/commit/265cb148cea39ad325808cfd21136ff5d8b72e5e))
* **diagnostics:** read the machine inventory in Rust ([#2557](https://github.com/gufo-org/gufo/issues/2557)) ([@fedeizzo](https://github.com/fedeizzo)) ([2f2c79a](https://github.com/gufo-org/gufo/commit/2f2c79a8c6e020c532224d7d58804118e8c6dcf7))
* **media:** let the serve command own the media service ([#2506](https://github.com/gufo-org/gufo/issues/2506)) ([@fedeizzo](https://github.com/fedeizzo)) ([66d2a45](https://github.com/gufo-org/gufo/commit/66d2a45a4c294f76bc530e51822c552ab239481e))
* move the text request path, commands and audio serving to Rust ([#2590](https://github.com/gufo-org/gufo/issues/2590)) ([@fedeizzo](https://github.com/fedeizzo)) ([edb1817](https://github.com/gufo-org/gufo/commit/edb18178ddf1a89412d32e2b1b2404d9ca67cce2))
* **serving:** let the serve command own its embedding, rerank and decision services ([#2504](https://github.com/gufo-org/gufo/issues/2504)) ([@fedeizzo](https://github.com/fedeizzo)) ([64a833b](https://github.com/gufo-org/gufo/commit/64a833bd98269dcf062e11fa4a49a817004696e4))
* **serving:** own the image and video services in the serve command ([#2513](https://github.com/gufo-org/gufo/issues/2513)) ([@fedeizzo](https://github.com/fedeizzo)) ([2c1eee7](https://github.com/gufo-org/gufo/commit/2c1eee746339253b2ab3e7e07b54777d20c754a8))
* **serving:** remove Rust and C++ glue that only a test or nobody used ([#2511](https://github.com/gufo-org/gufo/issues/2511)) ([@fedeizzo](https://github.com/fedeizzo)) ([3856680](https://github.com/gufo-org/gufo/commit/38566803d7eed2c0462dadf928e23f1cd6c56596))
* **serving:** run the text scheduler in Rust ([#2517](https://github.com/gufo-org/gufo/issues/2517)) ([@fedeizzo](https://github.com/fedeizzo)) ([cf76acd](https://github.com/gufo-org/gufo/commit/cf76acd99b50155e637293346abf0c677d68b792))
* **serving:** schedule text and keep the served model record in Rust ([#2561](https://github.com/gufo-org/gufo/issues/2561)) ([@fedeizzo](https://github.com/fedeizzo)) ([8f724e3](https://github.com/gufo-org/gufo/commit/8f724e34bb57f170daa0015be6e82c20ebe87ba2))
* **serving:** start and end the server in Rust ([#2518](https://github.com/gufo-org/gufo/issues/2518)) ([@fedeizzo](https://github.com/fedeizzo)) ([314b50a](https://github.com/gufo-org/gufo/commit/314b50adba06433157baa5dd769c0215eda066a1))

## [0.45.0](https://github.com/gufo-org/gufo/compare/v0.44.0...v0.45.0) (2026-12-24)


### ⚠ BREAKING CHANGES

* **loom:** refuse unenforceable reasoning budgets, pass preserve_thinking on and send no empty system prompt ([#2428](https://github.com/gufo-org/gufo/issues/2428))
* **loom:** refuse requests a package cannot honor ([#2376](https://github.com/gufo-org/gufo/issues/2376))
* **qwen3-tts:** add native dual-track live text-to-audio streaming ([#1798](https://github.com/gufo-org/gufo/issues/1798))

### Features

* **bench:** benchmark decision models with model-bench ([#2378](https://github.com/gufo-org/gufo/issues/2378)) ([7f7aa04](https://github.com/gufo-org/gufo/commit/7f7aa04ddd7efaf6c18a62b090c2445a508c40e6))
* **bench:** benchmark files for Loom packages, with Gufo results for Qwen4 35B-A3B Q4 and NemoChonk Nano ([#2341](https://github.com/gufo-org/gufo/issues/2341)) ([0c2b935](https://github.com/gufo-org/gufo/commit/0c2b9356f51c1a3fa84124d604e5b51604bdd6fa))
* **bench:** show text models with the drafter they serve ([#2476](https://github.com/gufo-org/gufo/issues/2476)) ([f290774](https://github.com/gufo-org/gufo/commit/f2907745380e1c07bfef2f478494440268b05bd5))
* **cli:** select MTP when --mtp-model is given without --speculative (matching --dflash-model) ([#2307](https://github.com/gufo-org/gufo/issues/2307)) ([031a058](https://github.com/gufo-org/gufo/commit/031a0580caf48e8bd197ac40c4ab694632f4b15a))
* **loom:** record the token that ended a response in the request trace ([#2387](https://github.com/gufo-org/gufo/issues/2387)) ([4a7fc22](https://github.com/gufo-org/gufo/commit/4a7fc222f6381e99f65e5890eff543efda32dae5))
* **nemochonk:** stream routed experts from SSD ([#2267](https://github.com/gufo-org/gufo/issues/2267)) ([637869e](https://github.com/gufo-org/gufo/commit/637869ea88eda5327b4ee3cf02a9adfaaad72bb3))
* **qwen3-tts:** add native dual-track live text-to-audio streaming ([#1798](https://github.com/gufo-org/gufo/issues/1798)) ([f4e2d0a](https://github.com/gufo-org/gufo/commit/f4e2d0aef6f3341ef4756791b3b17d8d7d1f466f))
* **serve:** download and run a model from its ID with one command ([#2356](https://github.com/gufo-org/gufo/issues/2356)) ([64998f8](https://github.com/gufo-org/gufo/commit/64998f87e49b667de341023ea2b4d421481f4c87))
* **serve:** report queued and running jobs in /ready and /health ([#2299](https://github.com/gufo-org/gufo/issues/2299)) ([557b48c](https://github.com/gufo-org/gufo/commit/557b48c44076ede59c72a866c68c618c1099ea0f))
* **serving:** add experimental cache listing and checkpoint event stream ([#2281](https://github.com/gufo-org/gufo/issues/2281)) ([30c4419](https://github.com/gufo-org/gufo/commit/30c44199e1536d0ce1d4b07ecf9af40b66b4e36d))
* **speculative:** pin the start of the context in the DFlash2 drafter ring ([#2343](https://github.com/gufo-org/gufo/issues/2343)) ([d463d78](https://github.com/gufo-org/gufo/commit/d463d782fb1ad2e227d642b9fbe8472611a80a39))


### Bug Fixes

* **bench:** measure every depth and print a readable table for models on the shared runner ([#2459](https://github.com/gufo-org/gufo/issues/2459)) ([70474ea](https://github.com/gufo-org/gufo/commit/70474eafc818ebff0a9393132ff7c40dd88cdbe5))
* **bench:** serve LFM3-VL text tables with their projector and map the LFM3 drafters ([#2339](https://github.com/gufo-org/gufo/issues/2339)) ([ae1cae7](https://github.com/gufo-org/gufo/commit/ae1cae70b14c1ca371672586a46d194c8a4a609c))
* **cache:** evict only checkpoints that return memory to sessions ([#2353](https://github.com/gufo-org/gufo/issues/2353)) ([6874701](https://github.com/gufo-org/gufo/commit/6874701b0164b17a293aaf90cec661c0e74c9da9))
* **cache:** keep the deepest grid checkpoint under a small RAM budget ([#2479](https://github.com/gufo-org/gufo/issues/2479)) ([3855184](https://github.com/gufo-org/gufo/commit/3855184c5a00e7d7324b81bcc824cc0597cf948e))
* **cache:** keep the prompt checkpoint when a decode pass is cancelled ([#2432](https://github.com/gufo-org/gufo/issues/2432)) ([0d51e97](https://github.com/gufo-org/gufo/commit/0d51e9723d59382daa24023817e37257b0349df1))
* **cache:** report deferred RAM cache backing and free-floor limits ([#2279](https://github.com/gufo-org/gufo/issues/2279)) ([ecc675e](https://github.com/gufo-org/gufo/commit/ecc675ef5d70d988fddacd4a241a01c521d4ec4c))
* **cache:** report RAM evictions lost while a disk demotion is pending ([#2357](https://github.com/gufo-org/gufo/issues/2357)) ([e355a35](https://github.com/gufo-org/gufo/commit/e355a35d818f0ecc02b05f00f7c9e3ded39c80c0))
* **ci:** run the cache workflow checks where the workflow files exist ([#2389](https://github.com/gufo-org/gufo/issues/2389)) ([a27835d](https://github.com/gufo-org/gufo/commit/a27835d9811f5185ee3fda17b7a3d500520295dc))
* **cli:** keep text outside the Windows code page in consoles, arguments and paths ([#2497](https://github.com/gufo-org/gufo/issues/2497)) ([7490bb1](https://github.com/gufo-org/gufo/commit/7490bb1e253ec0ed4246f7cacdc7187448f3ade2))
* **cli:** list the current routes in the serve help ([#2482](https://github.com/gufo-org/gufo/issues/2482)) ([eb4db0e](https://github.com/gufo-org/gufo/commit/eb4db0eee25c6606d10bea2981ddfb4f06415fd7))
* **deepseek41flash:** keep the prompt cache when a re-tokenized reply precedes an image ([#2276](https://github.com/gufo-org/gufo/issues/2276)) ([45bd513](https://github.com/gufo-org/gufo/commit/45bd5134bd0bd9734341405e19bd22a1eccbe949))
* **diagnostics:** merge HIP's numbers only from the card the inventory describes ([#2365](https://github.com/gufo-org/gufo/issues/2365)) ([9eee47b](https://github.com/gufo-org/gufo/commit/9eee47ba8516f41a3a7bc7f7efe23ea30fb46868))
* **expert-stream:** rescan an exhausted victim list without the batch's hits ([#2296](https://github.com/gufo-org/gufo/issues/2296)) ([3931b2c](https://github.com/gufo-org/gufo/commit/3931b2c7e29a8ac1503e60c710e9ad710402c633))
* **ext:** accept multi-option generator expressions in external extension checks ([#2325](https://github.com/gufo-org/gufo/issues/2325)) ([cb27be9](https://github.com/gufo-org/gufo/commit/cb27be90ce7f18380792a1fdd8bedf56650c044c))
* **extensions:** name the differing build identity entries and document the Debian extension SDK ([#2266](https://github.com/gufo-org/gufo/issues/2266)) ([bbb547b](https://github.com/gufo-org/gufo/commit/bbb547b639095ae6a9ea8368950bafd4ad7efba6))
* **loom:** fix a data race, an endless wait and an early free in image requests ([#2435](https://github.com/gufo-org/gufo/issues/2435)) ([fe56194](https://github.com/gufo-org/gufo/commit/fe561949939137badf8e5e609da62c1f81f71c17))
* **loom:** give the model lock to waiting threads in order ([#2361](https://github.com/gufo-org/gufo/issues/2361)) ([1f1f7b5](https://github.com/gufo-org/gufo/commit/1f1f7b5c0addee03ce289e392efb6792af5ce073))
* **loom:** keep every prompt token in image chats and encode each image once ([#2396](https://github.com/gufo-org/gufo/issues/2396)) ([fb91b06](https://github.com/gufo-org/gufo/commit/fb91b06890a10a6f4ef0f1878f9210be0f036e56))
* **loom:** leave the drafter out with --speculative off and report the real drafts and device ([#2373](https://github.com/gufo-org/gufo/issues/2373)) ([315cbdd](https://github.com/gufo-org/gufo/commit/315cbdd7413b19f3e8c13af0ca0822584c81d1c4))
* **loom:** prepare requests beside a running epoch ([#2374](https://github.com/gufo-org/gufo/issues/2374)) ([d4b1d39](https://github.com/gufo-org/gufo/commit/d4b1d390762b03c901a816555ad6dd0bbbf61c6a))
* **loom:** refuse requests a package cannot honor ([#2376](https://github.com/gufo-org/gufo/issues/2376)) ([b46adbf](https://github.com/gufo-org/gufo/commit/b46adbf6f68d080ca0d8ab88c041e1e1ba75d829))
* **loom:** refuse unenforceable reasoning budgets, pass preserve_thinking on and send no empty system prompt ([#2428](https://github.com/gufo-org/gufo/issues/2428)) ([1a8fdb1](https://github.com/gufo-org/gufo/commit/1a8fdb172ee6b19d609c90cb11ce0b7bc9f80db7))
* **loom:** use the package's sampling defaults and send top_k 0 ([#2362](https://github.com/gufo-org/gufo/issues/2362)) ([ae2856c](https://github.com/gufo-org/gufo/commit/ae2856c352bcddd938e027f8f087111ccd5c6753))
* **nemochonk:** allocate the Windows wide prefill scratch on first use ([#2271](https://github.com/gufo-org/gufo/issues/2271)) ([e87582a](https://github.com/gufo-org/gufo/commit/e87582a392c8207933442406f5154bf99967eb5b))
* **nemochonk:** build prefill_bench again and run its decode MoE reference in 8-row passes ([#2259](https://github.com/gufo-org/gufo/issues/2259)) ([b65e95d](https://github.com/gufo-org/gufo/commit/b65e95db13bafca15221083d69388624f6535956))
* **nemochonk:** keep host copies out of pages the kernel can move ([#2336](https://github.com/gufo-org/gufo/issues/2336)) ([4ae7b32](https://github.com/gufo-org/gufo/commit/4ae7b3205ca30378a1f86ae8365da53cc4c54a90))
* **nemochonk:** resolve large score ties in the long-context key selection ([#2331](https://github.com/gufo-org/gufo/issues/2331)) ([56c0309](https://github.com/gufo-org/gufo/commit/56c030988aa6c470e803e78d71e1fc2dc9abb198))
* **packaging:** drop the stale libvulkan.so.1 unused declaration ([#2294](https://github.com/gufo-org/gufo/issues/2294)) ([891b0e1](https://github.com/gufo-org/gufo/commit/891b0e1a202078278d2737f0941317f650f55149))
* **packaging:** ship only the libraries Gufo loads in the Windows ZIP and Linux archive ([#2283](https://github.com/gufo-org/gufo/issues/2283)) ([ee762d4](https://github.com/gufo-org/gufo/commit/ee762d4c7aaaa89157291a33aa212988d94020b6))
* **qwen27b:** run every prefill pass on the FP16 matrix kernels ([#2328](https://github.com/gufo-org/gufo/issues/2328)) ([0b00621](https://github.com/gufo-org/gufo/commit/0b006215e2316abefa0963dbb0e74ae0c76a4c35))
* **qwen4exp:** fail a wide verification pass that was cancelled ([#2383](https://github.com/gufo-org/gufo/issues/2383)) ([13b4e6c](https://github.com/gufo-org/gufo/commit/13b4e6c4e20053d46e453595dbf2733c617d68e1))
* **qwen4exp:** stop TP=2 ranks from aborting on their first decode step ([#2405](https://github.com/gufo-org/gufo/issues/2405)) ([503b5f3](https://github.com/gufo-org/gufo/commit/503b5f3c8f55620f019e30585bdfd44bba964d89))
* **serve:** accept case-insensitive byte range units for video downloads ([#2342](https://github.com/gufo-org/gufo/issues/2342)) ([0ba7788](https://github.com/gufo-org/gufo/commit/0ba7788c9e4901a351c2d6bd8b551deee38512c0))
* **serve:** answer image requests with 503 device_lost when the GPU is lost ([#2440](https://github.com/gufo-org/gufo/issues/2440)) ([4a1ba97](https://github.com/gufo-org/gufo/commit/4a1ba97521c1d00056593532570f9e74a971ea33))
* **serve:** cancel all requests at a server stop and end late cancellation checks ([#2436](https://github.com/gufo-org/gufo/issues/2436)) ([33a931d](https://github.com/gufo-org/gufo/commit/33a931d25a64f0e780d52e4d52f745abe343ad63))
* **serve:** count cancellation polls as progress for the stall timeout ([#2280](https://github.com/gufo-org/gufo/issues/2280)) ([b0d218f](https://github.com/gufo-org/gufo/commit/b0d218f06290d3153ecb7489ce8482381d84e1a7))
* **serve:** deliver the last RDMA frame before a TP=2 rank closes ([#2414](https://github.com/gufo-org/gufo/issues/2414)) ([ac83126](https://github.com/gufo-org/gufo/commit/ac83126e9a799736d73d7d5d3223d7443ea85fa1))
* **serve:** end an FFmpeg that hangs ([#2408](https://github.com/gufo-org/gufo/issues/2408)) ([7ff9f7a](https://github.com/gufo-org/gufo/commit/7ff9f7ab82527f51f9156871ababb527ba796cfd))
* **serve:** keep cache event parents correct and bound event subscribers ([#2354](https://github.com/gufo-org/gufo/issues/2354)) ([a358b9c](https://github.com/gufo-org/gufo/commit/a358b9cb4f2d3d5abfeab413092921e71fb2693e))
* **serve:** keep other requests running when publishing one fails ([#2397](https://github.com/gufo-org/gufo/issues/2397)) ([6cf1564](https://github.com/gufo-org/gufo/commit/6cf15645c110131ac680127e411b17b36aa90299))
* **serve:** keep the served model names alive while a server starts ([#2403](https://github.com/gufo-org/gufo/issues/2403)) ([230addf](https://github.com/gufo-org/gufo/commit/230addf6e96679bf521ced1ca93c70a0bebb0c92))
* **serve:** keep tool calls whose values do not fit their type and stream Mistral and GLM calls from Loom ([#2456](https://github.com/gufo-org/gufo/issues/2456)) ([f075ff3](https://github.com/gufo-org/gufo/commit/f075ff32085af32d279e7eda9580296dab8e0f80))
* **serve:** let runners keep the callbacks of media and video jobs ([#2450](https://github.com/gufo-org/gufo/issues/2450)) ([30ec4f8](https://github.com/gufo-org/gufo/commit/30ec4f8bfd0deff714a690f64b2750f5d91aa84c))
* **serve:** read a session's prompt size and limit under its lock ([#2412](https://github.com/gufo-org/gufo/issues/2412)) ([92b99a1](https://github.com/gufo-org/gufo/commit/92b99a1bbac915fa81d86cdd00826d4d32280f31))
* **serve:** skip waiting decision requests whose client has left ([#2433](https://github.com/gufo-org/gufo/issues/2433)) ([8d58545](https://github.com/gufo-org/gufo/commit/8d58545ee45fcb6f78da426936ce6cf5082cf61e))
* **tp:** read the constraint verdict before sending a decode ([#2448](https://github.com/gufo-org/gufo/issues/2448)) ([cbde159](https://github.com/gufo-org/gufo/commit/cbde1591404782bcf98f33c63df16efdf4143001))
* **windows:** build the release ZIP without assertions and debug checks ([#2400](https://github.com/gufo-org/gufo/issues/2400)) ([b8da587](https://github.com/gufo-org/gufo/commit/b8da587de4c9cd01f5b74bc0ca227c909feca894))


### Performance

* **deepseek41flash:** run wide prefill on a cold first prompt ([#2297](https://github.com/gufo-org/gufo/issues/2297)) ([cfd131e](https://github.com/gufo-org/gufo/commit/cfd131e600edf4ddddec5a1cb45b6c8d9a69a056))
* **deepseek41flash:** speed up prefill and decode, read streamed experts once per prompt ([#2162](https://github.com/gufo-org/gufo/issues/2162)) ([c8e9575](https://github.com/gufo-org/gufo/commit/c8e9575c59f9ddd7c7225a2c84e25c54d401ad51))
* **loom:** run shorter prefill epochs while other sessions decode ([#2385](https://github.com/gufo-org/gufo/issues/2385)) ([8d0df2a](https://github.com/gufo-org/gufo/commit/8d0df2ae482dc33da09275b79a9ce08017b2bcbc))
* **minimax-h3:** speed up video generation ([#2430](https://github.com/gufo-org/gufo/issues/2430)) ([c134554](https://github.com/gufo-org/gufo/commit/c1345546eb495d5415a106f85cff43e5325f1361))
* **nemochonk:** faster decode and speculative verification ([#2263](https://github.com/gufo-org/gufo/issues/2263)) ([29f0ddc](https://github.com/gufo-org/gufo/commit/29f0ddc4c3fdf9b54026cce8922c1e58f208f7bf))
* **nemochonk:** faster decoding for one and many users ([#2455](https://github.com/gufo-org/gufo/issues/2455)) ([67b4cd1](https://github.com/gufo-org/gufo/commit/67b4cd12281722d1c21f3d938f72f423e835bdc1))
* **nemochonk:** faster prefill kernels and 4,096-row shared passes ([#2350](https://github.com/gufo-org/gufo/issues/2350)) ([ab60d8b](https://github.com/gufo-org/gufo/commit/ab60d8b113429e7cb98e2fc9967f1003df67ddfb))
* **nemochonk:** release wide prefill scratch before decode ([#2295](https://github.com/gufo-org/gufo/issues/2295)) ([d2833e6](https://github.com/gufo-org/gufo/commit/d2833e620526fe92a2d521f004a60516ee703ba1))
* **qwen-image:** speed up generation by up to 37% and edits by up to 48% ([#2393](https://github.com/gufo-org/gufo/issues/2393)) ([7715eb3](https://github.com/gufo-org/gufo/commit/7715eb3bc9a5abe8527a01708e1b005513096a54))
* **qwen4exp:** avoid Q8_0 copy of Q6_K head without MTP ([#2275](https://github.com/gufo-org/gufo/issues/2275)) ([0c046e3](https://github.com/gufo-org/gufo/commit/0c046e351274306893666fca356975f1755c9e27))
* **qwen4exp:** let DFlash2 read the trunk's BF16 embedding and Q6_K head, with no Q8_0 head copy ([#2274](https://github.com/gufo-org/gufo/issues/2274)) ([fba3378](https://github.com/gufo-org/gufo/commit/fba3378ebdade9885143a72be4213ddc6814384c))
* **qwen4exp:** screen the verify head exactly on an in-place planar Q8_0 head ([#2277](https://github.com/gufo-org/gufo/issues/2277)) ([ee3b22d](https://github.com/gufo-org/gufo/commit/ee3b22d614e02673074cea0b480e54f1cc229844))
* **qwen4exp:** speed up Flash-Next and Qwen4 decoding with a screened head and calibrated drafts ([#2366](https://github.com/gufo-org/gufo/issues/2366)) ([0a0b3ce](https://github.com/gufo-org/gufo/commit/0a0b3ced48689f7a6891eef183ecd1d3fce02b28))
* **qwen4exp:** speed up Qwen4 MTP verification and decoding on Strix Halo ([#2290](https://github.com/gufo-org/gufo/issues/2290)) ([730cfb4](https://github.com/gufo-org/gufo/commit/730cfb410e52e59a28be6ab4f81157eea055cc60))
* **qwen:** share Qwen4 target passes across LoRA scales ([#2370](https://github.com/gufo-org/gufo/issues/2370)) ([722812f](https://github.com/gufo-org/gufo/commit/722812fb931ed886d1a636b850e171bc348746c9))
* **qwen:** speed up Flash-Next and Qwen4 prefill with bit-exact kernels ([#2426](https://github.com/gufo-org/gufo/issues/2426)) ([3b20d0a](https://github.com/gufo-org/gufo/commit/3b20d0aaca0a2483689cc8adee2bad34ef3dcfe5))
* **qwen:** store qwen3pre instruction streams gzip-compressed ([#2288](https://github.com/gufo-org/gufo/issues/2288)) ([03adcd7](https://github.com/gufo-org/gufo/commit/03adcd72b6ac4a359d5640fdceeb0385ebec3dfb))
* **serve:** batch ready Qwen4 requests across LoRA scales ([#2371](https://github.com/gufo-org/gufo/issues/2371)) ([f1e6253](https://github.com/gufo-org/gufo/commit/f1e625360b1c9a7e6b20b0da7167cfdfa71679bb))
* **speech:** speed up Qwen3-TTS and Qwen3-ASR ([#2469](https://github.com/gufo-org/gufo/issues/2469)) ([bf393ad](https://github.com/gufo-org/gufo/commit/bf393adc613dd6e7f9907668d9fdc225f19438c6))


### Documentation

* **agents:** add debug-flake and audit-ci-and-size skills ([#2349](https://github.com/gufo-org/gufo/issues/2349)) ([02cd2af](https://github.com/gufo-org/gufo/commit/02cd2af920a660e79075b2dae7b1aa45efd7e433))
* **agents:** add optimize-npu and add-model skills ([#2348](https://github.com/gufo-org/gufo/issues/2348)) ([1d3f6c7](https://github.com/gufo-org/gufo/commit/1d3f6c7db6374e84aaab47bec113f5a3ae8bf864))
* **agents:** add prefill kernel lessons to the optimize-kernel skill ([#2429](https://github.com/gufo-org/gufo/issues/2429)) ([3816dc2](https://github.com/gufo-org/gufo/commit/3816dc2a614f2c9e2ce4ddff317a29c883bd766d))
* **agents:** add roofline skill and expand optimize-kernel RDNA 3.5 playbook ([#2347](https://github.com/gufo-org/gufo/issues/2347)) ([86d729a](https://github.com/gufo-org/gufo/commit/86d729a55b4c294c4510f43364b1dd86688f39d6))
* **agents:** add the release-preflight skill ([#2463](https://github.com/gufo-org/gufo/issues/2463)) ([21b7457](https://github.com/gufo-org/gufo/commit/21b745716e3dc88e6a85451ccf64b476fe727778))
* **agents:** speed up review-pr and add a per-review cost report ([#2346](https://github.com/gufo-org/gufo/issues/2346)) ([89e4054](https://github.com/gufo-org/gufo/commit/89e405475f8ebad832acdda88672fa98e7e22cbd))
* **benchmarks:** measure YuE2 ([#2487](https://github.com/gufo-org/gufo/issues/2487)) ([f257ec0](https://github.com/gufo-org/gufo/commit/f257ec02e53bf413d8232fdb52e0280b955a3947))
* **benchmarks:** re-measure DeepSeek V4.1 Flash headline points ([#2494](https://github.com/gufo-org/gufo/issues/2494)) ([435b4d3](https://github.com/gufo-org/gufo/commit/435b4d3f7498a063c823b00a75d1c0f350177ca6))
* **benchmarks:** re-measure Inkling 2 Mini ([#2475](https://github.com/gufo-org/gufo/issues/2475)) ([5899ace](https://github.com/gufo-org/gufo/commit/5899ace1e5c17a99d9176379a43bf75df6130a2e))
* **benchmarks:** re-measure Qwen3.8 27B ([#2471](https://github.com/gufo-org/gufo/issues/2471)) ([e83d2a9](https://github.com/gufo-org/gufo/commit/e83d2a9688b065baf60b8b3967c452d3efaa245f))
* **benchmarks:** re-measure Qwen4 35B-A3B ([#2477](https://github.com/gufo-org/gufo/issues/2477)) ([be73fd0](https://github.com/gufo-org/gufo/commit/be73fd0ccba31dccee75056417a3cdd249d83279))
* **benchmarks:** re-measure the NemoChonk Nano Loom package ([#2493](https://github.com/gufo-org/gufo/issues/2493)) ([503d765](https://github.com/gufo-org/gufo/commit/503d765ea6c5ae23cad6aeaf72efdf67d8b8d65a))
* **benchmarks:** re-measure the Qwen4 35B-A3B Loom package ([#2486](https://github.com/gufo-org/gufo/issues/2486)) ([2628260](https://github.com/gufo-org/gufo/commit/262826054b3a769e53cf9214dae22c0accf20363))
* **benchmarks:** show Qwen-Image-2.1 on Strix Halo ([#2472](https://github.com/gufo-org/gufo/issues/2472)) ([f02e9c8](https://github.com/gufo-org/gufo/commit/f02e9c89d9f15fdce6eb95c9fe8445cd112b5ced))
* **benchmarks:** show Qwen3.8 Flash-Next on Strix Halo ([#2473](https://github.com/gufo-org/gufo/issues/2473)) ([3d0c071](https://github.com/gufo-org/gufo/commit/3d0c07173c723dc4c9569a3a85ab6d17cf4a62fc))
* **deepseek41flash:** state which seeded requests differ on a pair ([#2485](https://github.com/gufo-org/gufo/issues/2485)) ([a4ac6bd](https://github.com/gufo-org/gufo/commit/a4ac6bd817a5b799587e4217a22272b3c4bbf9f4))
* **deepseek41:** relink model files after the sequential rewrite ([#2312](https://github.com/gufo-org/gufo/issues/2312)) ([40100d6](https://github.com/gufo-org/gufo/commit/40100d6842b533359395a46af2e49e0431eab890))
* **flash-next:** refresh Q4 benchmarks with DFlash2 and MTP ([#2467](https://github.com/gufo-org/gufo/issues/2467)) ([b6f963c](https://github.com/gufo-org/gufo/commit/b6f963cf06f2471e47ee3556064f6c4348e44061))
* **install:** build from source with fewer extensions ([#2282](https://github.com/gufo-org/gufo/issues/2282)) ([b22fc18](https://github.com/gufo-org/gufo/commit/b22fc18c71fc4a321ca6ebf84abdba28e0c3af1d))
* match the options, routes and behavior of the current code ([#2481](https://github.com/gufo-org/gufo/issues/2481)) ([313e06f](https://github.com/gufo-org/gufo/commit/313e06f6270d375b8b739cb5646df795c61b6f9c))
* **minimax-h3:** add Linux benchmarks ([#2474](https://github.com/gufo-org/gufo/issues/2474)) ([7643e32](https://github.com/gufo-org/gufo/commit/7643e3215b6b8591bc855050d34d33a3140cc2a4))
* **nemochonk:** refresh Strix Halo benchmarks and add llama.cpp AR results ([#2465](https://github.com/gufo-org/gufo/issues/2465)) ([9ae6b89](https://github.com/gufo-org/gufo/commit/9ae6b89296a39bb448af7bd21d567d714c07ee63))
* **qwen-image:** refresh base and Turbo benchmarks ([#2461](https://github.com/gufo-org/gufo/issues/2461)) ([33cb475](https://github.com/gufo-org/gufo/commit/33cb475f4d6f3c1ed72d9a9b9ae664f178efbdd4))


### Code Refactoring

* **audio:** move the audio and voice WebSocket sessions to Rust ([#2417](https://github.com/gufo-org/gufo/issues/2417)) ([5d004ac](https://github.com/gufo-org/gufo/commit/5d004ac7899363edf23189bfac7c6bf101f9e969))
* **cli:** migrate remaining commands to Rust ([#2344](https://github.com/gufo-org/gufo/issues/2344)) ([131bc86](https://github.com/gufo-org/gufo/commit/131bc8661ccd354501b6108d88219832ca7b773f))
* **cli:** run gufo's main and commands from Rust ([#2457](https://github.com/gufo-org/gufo/issues/2457)) ([1f90fcb](https://github.com/gufo-org/gufo/commit/1f90fcbcc0e91ea01d3835b079e1d84df541b3a7))
* **expert_stream:** move store's read pool to read_pool.hpp ([#2278](https://github.com/gufo-org/gufo/issues/2278)) ([e4b560b](https://github.com/gufo-org/gufo/commit/e4b560b08933acae8ea40670765b43069a57bebd))
* **http:** answer Chat Completions, Completions, Responses and Messages in Rust ([#2460](https://github.com/gufo-org/gufo/issues/2460)) ([b2417df](https://github.com/gufo-org/gufo/commit/b2417df50e1d1c87af815c4dd5352eba6d6be342))
* **http:** answer the audio routes and the text routes that never stream in Rust ([#2454](https://github.com/gufo-org/gufo/issues/2454)) ([24cebd0](https://github.com/gufo-org/gufo/commit/24cebd0a4a7feea06cca49cff37ab4ec3ae338dd))
* **http:** answer the image, sdapi and media routes in Rust ([#2441](https://github.com/gufo-org/gufo/issues/2441)) ([22cc75f](https://github.com/gufo-org/gufo/commit/22cc75f6dfd08b5b4ec779b4eef1dbf21283dc68))
* **http:** move the last HTTP routes, the WebSockets and video to Rust ([#2470](https://github.com/gufo-org/gufo/issues/2470)) ([3cbd768](https://github.com/gufo-org/gufo/commit/3cbd768e6f6c82d0501ed60469caede2561e702d))
* **http:** route requests in Rust and port the status, embedding, rerank and decision routes ([#2419](https://github.com/gufo-org/gufo/issues/2419)) ([7b6320b](https://github.com/gufo-org/gufo/commit/7b6320b2fcdce73c656e9318993a6ba939cb38c0))
* **serve:** run launch, request options and TP=2 control of gufo serve llm in Rust ([#2409](https://github.com/gufo-org/gufo/issues/2409)) ([c7ff232](https://github.com/gufo-org/gufo/commit/c7ff232c50c25585a95c14ec724543a867c5d745))
* **serve:** run the decision service in Rust ([#2384](https://github.com/gufo-org/gufo/issues/2384)) ([0db49b8](https://github.com/gufo-org/gufo/commit/0db49b8ead4e2b3f6d4943529fce03464bdb379e))
* **serve:** run the embedding and rerank services in Rust ([#2381](https://github.com/gufo-org/gufo/issues/2381)) ([0788ebb](https://github.com/gufo-org/gufo/commit/0788ebbad1ff57c43b8f089be81850332218fb2f))
* **serve:** run the image service and the image and video launches in Rust ([#2388](https://github.com/gufo-org/gufo/issues/2388)) ([4ff4198](https://github.com/gufo-org/gufo/commit/4ff41986fd9b6b28a37dd9dd32ea19954421b1da))
* **serve:** run the media service in Rust ([#2391](https://github.com/gufo-org/gufo/issues/2391)) ([7a97a77](https://github.com/gufo-org/gufo/commit/7a97a77d161ba66d6dde55cbf4cd70355ff18b51))
* **serve:** run the transcription and speech services in Rust ([#2406](https://github.com/gufo-org/gufo/issues/2406)) ([f03b85c](https://github.com/gufo-org/gufo/commit/f03b85cdf72748b1ee382b71353059ae110722e8))
* **speculative:** share Inkling 2 Mini's DFlash2 drafter as an experimental core drafter ([#2337](https://github.com/gufo-org/gufo/issues/2337)) ([6957b66](https://github.com/gufo-org/gufo/commit/6957b66bb9609e53cbb0baa147c0b95f0b744b2d))

## [0.44.0](https://github.com/gufo-org/gufo/compare/v0.43.0...v0.44.0) (2026-12-20)


### ⚠ BREAKING CHANGES

* **tp:** send TP control frames over RDMA by default ([#2214](https://github.com/gufo-org/gufo/issues/2214))
* **bench:** make benchmarks comparable within each category (gufo-benchmarks/2) ([#2158](https://github.com/gufo-org/gufo/issues/2158))

### Features

* **asr:** support timestamp selection and speaker-attributed transcription responses ([#2124](https://github.com/gufo-org/gufo/issues/2124)) ([f9380a2](https://github.com/gufo-org/gufo/commit/f9380a2ff3d07069861285c44fc4c6bbbcc14b38))
* **bench:** make benchmarks comparable within each category (gufo-benchmarks/2) ([#2158](https://github.com/gufo-org/gufo/issues/2158)) ([0fd1108](https://github.com/gufo-org/gufo/commit/0fd1108322a8fd6af674df6620760a394abf7dec))
* **bench:** measure companion models with model-bench and publish samples ([#2201](https://github.com/gufo-org/gufo/issues/2201)) ([5ada6d9](https://github.com/gufo-org/gufo/commit/5ada6d94ec4abe3564115d7010fa2c665a3e2471))
* **bench:** measure every table of a model on one host with one command ([#2164](https://github.com/gufo-org/gufo/issues/2164)) ([eef8f48](https://github.com/gufo-org/gufo/commit/eef8f485ce70567d151054c1b8d25f9eafed10cc))
* **bench:** record extension releases and self-captions in companion model-bench runs ([#2204](https://github.com/gufo-org/gufo/issues/2204)) ([c2d4eef](https://github.com/gufo-org/gufo/commit/c2d4eefbd6b388346fd697feba2698cbaa9c3793))
* **bench:** run extension models and other weight sets with bench-model, sort numeric table rows ([#2175](https://github.com/gufo-org/gufo/issues/2175)) ([8cfa860](https://github.com/gufo-org/gufo/commit/8cfa8604d756e9534deb9d75520ab0e606d0fd34))
* **bench:** unify benchmark results across model categories ([#2149](https://github.com/gufo-org/gufo/issues/2149)) ([04e41f8](https://github.com/gufo-org/gufo/commit/04e41f8a19711afbdd72d73dd238cd007fe07e8c))
* **bench:** warm up every depth and concurrency level before timing ([#2161](https://github.com/gufo-org/gufo/issues/2161)) ([9de35a5](https://github.com/gufo-org/gufo/commit/9de35a5d28de7afaf759dd55bfad247cfe97efb3))
* **deepseek41flash:** accept image input on a TP=2 pair ([#2218](https://github.com/gufo-org/gufo/issues/2218)) ([7167698](https://github.com/gufo-org/gufo/commit/71676985b9586a0cda561419871a5c17c7b87943))
* **expert_stream:** ClassLRU cycle shift and near-miss recency from routes ranked past top_k (DeepSeek ranks 7..12) ([#2230](https://github.com/gufo-org/gufo/issues/2230)) ([f62f7ed](https://github.com/gufo-org/gufo/commit/f62f7edc2f4b83c4d96ccc53fb1179b1da8fc7a4))
* **ext:** expose Qwen4-35B-A3B traits and HIP operators in an experimental header ([#2122](https://github.com/gufo-org/gufo/issues/2122)) ([8ab3bbb](https://github.com/gufo-org/gufo/commit/8ab3bbb903f932a109a71670997ead76c43b132a))
* **lora:** log each text adapter at registration, as the image service does ([#2182](https://github.com/gufo-org/gufo/issues/2182)) ([73b3d46](https://github.com/gufo-org/gufo/commit/73b3d4690697ca548009be157b86fa135399320a))
* **metrics:** report submitted rows per ordinary decode call ([#2129](https://github.com/gufo-org/gufo/issues/2129)) ([1f4e049](https://github.com/gufo-org/gufo/commit/1f4e0498de8ebefd371ecdc8daf69e67d474db8b))
* **nemochonk:** add native NemoChonk-Nano-95B-A7B extension ([#2176](https://github.com/gufo-org/gufo/issues/2176)) ([288e8b3](https://github.com/gufo-org/gufo/commit/288e8b3e99f8fb731e13c15f934f29c69ca309e4))
* **nemochonk:** read images with the Pixtral vision encoder ([#2242](https://github.com/gufo-org/gufo/issues/2242)) ([7adee3d](https://github.com/gufo-org/gufo/commit/7adee3d1d13f70c3eedc25b1f87383e3519aab9e))
* **nix:** add a NixOS module for the USB4 RDMA link ([#2142](https://github.com/gufo-org/gufo/issues/2142)) ([36e0ae5](https://github.com/gufo-org/gufo/commit/36e0ae5cf9ec886e467cc5f22190e338e34c108a))
* **qwen4exp:** apply text adapters at the output head ([#2213](https://github.com/gufo-org/gufo/issues/2213)) ([8ba2948](https://github.com/gufo-org/gufo/commit/8ba2948ba0a86f087ca32362c5b832dc8286c289))
* **server:** let clients choose a media job's ID ([#2134](https://github.com/gufo-org/gufo/issues/2134)) ([5e7903a](https://github.com/gufo-org/gufo/commit/5e7903a417e8b2f6c875daccf461b6581f769058))
* **server:** report live draft acceptance per slot in /slots ([#2203](https://github.com/gufo-org/gufo/issues/2203)) ([97717a4](https://github.com/gufo-org/gufo/commit/97717a4817799356676efb88e67ac66e47851a75))
* **tp:** default the control transport to RDMA whenever pairing finds a device pair ([#2232](https://github.com/gufo-org/gufo/issues/2232)) ([70e2cb7](https://github.com/gufo-org/gufo/commit/70e2cb7042b0b7bf264f9a05a104fcdcad134248))
* **tp:** pair USB4 RDMA devices by cable and fail clearly when the link stops ([#2210](https://github.com/gufo-org/gufo/issues/2210)) ([583dbd9](https://github.com/gufo-org/gufo/commit/583dbd9b4cfbff061fc2ef3640de044a3b3d29b8))
* **tp:** send TP control frames over RDMA by default ([#2214](https://github.com/gufo-org/gufo/issues/2214)) ([934c7d7](https://github.com/gufo-org/gufo/commit/934c7d786a8ddb1335f1f0017648d48bb50dffa9))
* **tp:** size rank 0's automatic prompt cache within rank 1's ceiling ([#2212](https://github.com/gufo-org/gufo/issues/2212)) ([5392624](https://github.com/gufo-org/gufo/commit/5392624916633183fd6c0af5411284e000836403))


### Bug Fixes

* **asr:** identify the requested provider in errors and correct the upload limit ([#2123](https://github.com/gufo-org/gufo/issues/2123)) ([d3e8912](https://github.com/gufo-org/gufo/commit/d3e8912801c7c21a99820755416a1b22fe3ee3a7))
* **asr:** return 400 for provider-rejected transcription requests ([#2147](https://github.com/gufo-org/gufo/issues/2147)) ([0c66c41](https://github.com/gufo-org/gufo/commit/0c66c415ca5ab916934fa5f5eaa027bfe18f8220))
* **bench:** end the LLM depth grid at 1,000,000 tokens ([#2166](https://github.com/gufo-org/gufo/issues/2166)) ([f39fc25](https://github.com/gufo-org/gufo/commit/f39fc259d063d32dd882741ed5826e8db9c09f57))
* **build:** ship NemoChonk Nano in extensions.lock and enable it on Windows ([#2245](https://github.com/gufo-org/gufo/issues/2245)) ([5a4b4d8](https://github.com/gufo-org/gufo/commit/5a4b4d8670a5c3e82401b9e9985a41491ab79a55))
* **cache:** stop bounding host-memory caches by free GTT on a small GPU heap ([#2165](https://github.com/gufo-org/gufo/issues/2165)) ([14f0789](https://github.com/gufo-org/gufo/commit/14f0789ab5adfd37913e4f3c99576a15a379729b))
* **ci:** give the tests check the README the infrastructure generator fills ([#2200](https://github.com/gufo-org/gufo/issues/2200)) ([65d2a76](https://github.com/gufo-org/gufo/commit/65d2a7688e2476cd8280167a229696872fe07ae6))
* **ci:** let the portable Linux launcher run through symbolic links ([#2216](https://github.com/gufo-org/gufo/issues/2216)) ([fc094bf](https://github.com/gufo-org/gufo/commit/fc094bf559d42afe682a6594eaeb34338c9d6539))
* **ci:** load the benchmarks library beside the infrastructure generator ([#2199](https://github.com/gufo-org/gufo/issues/2199)) ([1d8b640](https://github.com/gufo-org/gufo/commit/1d8b64065f9d68a0c8a440fd1bbbcdf34db884bf))
* **ci:** start the portable archive gufo-server alias as serve ([#2222](https://github.com/gufo-org/gufo/issues/2222)) ([5c312fd](https://github.com/gufo-org/gufo/commit/5c312fd8f27557a1a8d1f380992b8ef9516dbb3b))
* **cli:** find eval and video default data beside the executable, also under an ELF loader ([#2215](https://github.com/gufo-org/gufo/issues/2215)) ([6a56542](https://github.com/gufo-org/gufo/commit/6a56542bc9d73c9df98d82e30075240077728f76))
* **cli:** forward reasoning settings to Muse Glimmer and other shared runners ([#2190](https://github.com/gufo-org/gufo/issues/2190)) ([81b098c](https://github.com/gufo-org/gufo/commit/81b098c077adc97acc8545a26933ccf4691b2b30))
* **cli:** honor explicit speculative off for Muse Glimmer and other shared runners ([#2191](https://github.com/gufo-org/gufo/issues/2191)) ([e9410e0](https://github.com/gufo-org/gufo/commit/e9410e0c75839786e7c9e194cc5f345b473b94ec))
* **cli:** refuse bench --concurrency above 1 for models that ignore it ([#2224](https://github.com/gufo-org/gufo/issues/2224)) ([a90a650](https://github.com/gufo-org/gufo/commit/a90a6502ff726c7ecf6ea6714eff0cf2d80eb74c))
* **cmake:** scope CMP0218 to snapshots of extension variables ([#2125](https://github.com/gufo-org/gufo/issues/2125)) ([e6b52e2](https://github.com/gufo-org/gufo/commit/e6b52e26aac12da58ad34e04e515fe1829f100eb))
* **deepseek41flash:** pre-tokenize like tokenizer.json, and run Devlab on the 1214 weights ([#2228](https://github.com/gufo-org/gufo/issues/2228)) ([a999e63](https://github.com/gufo-org/gufo/commit/a999e639b4c570d5e89399a1908f23ca6a54f1ed))
* **diagnose:** name Gorgon Halo and Gorgon Point from the CPU model or GPU name, not the GPU target alone ([#2226](https://github.com/gufo-org/gufo/issues/2226)) ([e1527d1](https://github.com/gufo-org/gufo/commit/e1527d1e48bffad0d29a6f2bed82496e1c7b7e06))
* **expert-stream:** keep the expert cache in the GPU's dedicated memory on Windows ([#2187](https://github.com/gufo-org/gufo/issues/2187)) ([c6d1a65](https://github.com/gufo-org/gufo/commit/c6d1a650bab5d3271134e3dec549a3b6e17c0774))
* **ext:** accept tool dialects whose JSON arguments end the call ([#2141](https://github.com/gufo-org/gufo/issues/2141)) ([cea9eab](https://github.com/gufo-org/gufo/commit/cea9eab706a3dd91188ad43cfa803ae804f945f7))
* **ext:** probe the device with a copy, not a memset ([#2131](https://github.com/gufo-org/gufo/issues/2131)) ([f3ed148](https://github.com/gufo-org/gufo/commit/f3ed1488037064e961a484f3bed72d3aa7d779d5))
* **loom:** keep withheld tool syntax that does not parse, and calls of any size ([#2208](https://github.com/gufo-org/gufo/issues/2208)) ([b1273f5](https://github.com/gufo-org/gufo/commit/b1273f51be0f07ef7f732950096e5c21382a4d28))
* **qwen4exp:** preserve reduction order across ROCm SDKs ([#2237](https://github.com/gufo-org/gufo/issues/2237)) ([65aebb5](https://github.com/gufo-org/gufo/commit/65aebb596e7cc28e0f8b80a9cc0a63c52b7b2264))
* **qwen:** accept Qwen's 2026-11-07 official Qwen3.8 chat template so GGUFs converted from the official repos load ([#2183](https://github.com/gufo-org/gufo/issues/2183)) ([96fe7e3](https://github.com/gufo-org/gufo/commit/96fe7e386ca04adb0ccfa3f14b4923002385e428))
* **qwen:** end reasoning at a runner's compact tool call header ([#2184](https://github.com/gufo-org/gufo/issues/2184)) ([9574a38](https://github.com/gufo-org/gufo/commit/9574a38dd866eafcde83cabf7cf5bb3ff2db21cc))
* **serve:** let the schema type untyped tagged dialect values as llama.cpp's MiniMax-M3 parser does ([#2185](https://github.com/gufo-org/gufo/issues/2185)) ([cf78175](https://github.com/gufo-org/gufo/commit/cf7817596813de7c2e56d99425ed2d23a176a3ed))
* **serving:** write a shared prompt target to disk as a learned branch point ([#2238](https://github.com/gufo-org/gufo/issues/2238)) ([08bb9b1](https://github.com/gufo-org/gufo/commit/08bb9b1143b289dd797fe846565aad5194bbe5fc))
* **tp2:** accept batch-capable engines (DFlash2/DSpark) in the TP control handshake ([#2154](https://github.com/gufo-org/gufo/issues/2154)) ([abac3f6](https://github.com/gufo-org/gufo/commit/abac3f605d10312d66243877a878d84a7f4a97d9))


### Performance

* **bench:** accept warm-ups as they come and build Gufo once per revision ([#2171](https://github.com/gufo-org/gufo/issues/2171)) ([f87cc9d](https://github.com/gufo-org/gufo/commit/f87cc9d221487bfa3d10c136e46f82ad083e2450))
* **bench:** measure multi-user AR levels on one server ([#2169](https://github.com/gufo-org/gufo/issues/2169)) ([5423ef9](https://github.com/gufo-org/gufo/commit/5423ef932d1c675dc4baa200545d8556428cd976))
* **bench:** reduce long prompt tokenization for Muse Glimmer and other shared runners ([#2195](https://github.com/gufo-org/gufo/issues/2195)) ([50b217a](https://github.com/gufo-org/gufo/commit/50b217aad04d09668fc715ea2924caaa426885cd))
* **bench:** reuse one server and one cached prefix across single-user depths and workloads ([#2167](https://github.com/gufo-org/gufo/issues/2167)) ([bc4bd24](https://github.com/gufo-org/gufo/commit/bc4bd241c301a651b084cc2d67e467c6ba4847b0))
* **bench:** size prefixes with /tokenize, measure drafter AR controls and order tables in bench-model ([#2168](https://github.com/gufo-org/gufo/issues/2168)) ([06c8267](https://github.com/gufo-org/gufo/commit/06c8267a1fbb01bec94b5c5fb1a3e6e798615cdc))
* **deepseek41flash:** chain decode launches for the attention output and shared expert, bit-identical ([#2137](https://github.com/gufo-org/gufo/issues/2137)) ([c8c2f01](https://github.com/gufo-org/gufo/commit/c8c2f019ec623f620eb878747bc0044701374ede))
* **deepseek41flash:** permute LDS activation chunks instead of padding rows ([#2138](https://github.com/gufo-org/gufo/issues/2138)) ([481dc4a](https://github.com/gufo-org/gufo/commit/481dc4ab911f164f8d677ba730011ed95a2228a8))
* **deepseek41flash:** split the shared expert evenly between TP ranks ([#2139](https://github.com/gufo-org/gufo/issues/2139)) ([c543aa5](https://github.com/gufo-org/gufo/commit/c543aa5245a3a2a04f725e34dc98f5685c793cc0))
* **nemochonk:** 2x2 WMMA with prefetched keys and 16 splits in IndexerScoreMmaFilterKernel ([#2246](https://github.com/gufo-org/gufo/issues/2246)) ([e90ba17](https://github.com/gufo-org/gufo/commit/e90ba178bf640f1a37ea0bbf38120289fcaa2fd1))
* **nemochonk:** add 0-VRAM dynamic 4-row speculative verification tree ([#2248](https://github.com/gufo-org/gufo/issues/2248)) ([65ab5df](https://github.com/gufo-org/gufo/commit/65ab5df7641abee7b740a0c0695ce36d6a46a216))
* **nemochonk:** add exact sampled-threshold filtered long-context prefill indexer and TopK ([#2240](https://github.com/gufo-org/gufo/issues/2240)) ([54f1722](https://github.com/gufo-org/gufo/commit/54f17225571fa99a210d8d96d8ac35254edd42e4))
* **nemochonk:** add zero-sync filtered decode indexer for 64k-1M context ([#2244](https://github.com/gufo-org/gufo/issues/2244)) ([164df39](https://github.com/gufo-org/gufo/commit/164df39a662c891edbd80b152147a883e1969bd3))
* **nemochonk:** optimize long-context indexer, decode TopK, and prefill attention ([#2234](https://github.com/gufo-org/gufo/issues/2234)) ([c36468e](https://github.com/gufo-org/gufo/commit/c36468e50bd4d6a394d759b1330a6efe743b2318))
* **nemochonk:** optimize long-context MTP verify indexer/TopK and contiguous IndexerScoreMma tiles ([#2235](https://github.com/gufo-org/gufo/issues/2235)) ([55faa09](https://github.com/gufo-org/gufo/commit/55faa095c4a6cd528fe0b09d097e5113e86bf588))
* **nemochonk:** pack 2-bit ffn_up_exps scales, LDS-stage GemvDense, and prefetch filtered indexer ([#2243](https://github.com/gufo-org/gufo/issues/2243)) ([2225385](https://github.com/gufo-org/gufo/commit/2225385853eadaaf33fadc4b9d3ed2e788028ce0))
* **nemochonk:** stage x in LDS and hoist weight unpack in multi-token ScreenKernel and GemvQ8Kernel ([#2236](https://github.com/gufo-org/gufo/issues/2236)) ([10307d9](https://github.com/gufo-org/gufo/commit/10307d9984da91fefc41a2ca74c550dfaceea78d))
* **qwen4exp:** copy numbered prompt lines without their numbers and verify full-vocabulary sampled rows in linear time ([#2140](https://github.com/gufo-org/gufo/issues/2140)) ([6cbe6cd](https://github.com/gufo-org/gufo/commit/6cbe6cda92f08b2e35480ae1c6ad668449bc6553))
* **qwen4exp:** keep dense WMMA activation staging in registers ([#2227](https://github.com/gufo-org/gufo/issues/2227)) ([e409c3f](https://github.com/gufo-org/gufo/commit/e409c3f98611a47d7564d33bb1e70a24c41fdb1e))
* **qwen4exp:** keep identical batched greedy DFlash2 requests in lockstep ([#2229](https://github.com/gufo-org/gufo/issues/2229)) ([a4999f7](https://github.com/gufo-org/gufo/commit/a4999f7bd05a6e6b5f11d123d3e1941d2c115d06))
* **qwen4exp:** pool indexer blocks every pass to shrink cached checkpoints ([#2151](https://github.com/gufo-org/gufo/issues/2151)) ([346fa10](https://github.com/gufo-org/gufo/commit/346fa10ece067289a66e2b17c697ef23a4fc2adc))
* **qwen4exp:** select deep prompt rows without the score matrix ([#2250](https://github.com/gufo-org/gufo/issues/2250)) ([c9d91a3](https://github.com/gufo-org/gufo/commit/c9d91a3370e215e697fea520c4d524da8a73928e))


### Documentation

* add quickstart, CLI, server, speculative, service and upgrade pages with figures ([#2211](https://github.com/gufo-org/gufo/issues/2211)) ([e38e49e](https://github.com/gufo-org/gufo/commit/e38e49e5c845e4b352dd9312bbd960185fcb56c9))
* **bench:** migrate the Strix Point table and document benchmark host rules ([#2152](https://github.com/gufo-org/gufo/issues/2152)) ([3d8c00c](https://github.com/gufo-org/gufo/commit/3d8c00cc0516759e852f24f6e348c86103879b64))
* **deepseek-v4.1:** add TP2 pair benchmarks to 1M with UD-Q2_K_XL ([#2193](https://github.com/gufo-org/gufo/issues/2193)) ([ad4b485](https://github.com/gufo-org/gufo/commit/ad4b485e542c6da31b68afa6160def7b4c51c31e))
* **deepseek-v4.1:** re-measure benchmarks on Strix Halo and Gorgon Halo ([#2189](https://github.com/gufo-org/gufo/issues/2189)) ([b992018](https://github.com/gufo-org/gufo/commit/b992018ba7686f31448c81757486a42f0d1f7976))
* **deepseek41flash:** explain the TP2 slowdowns after long prompts and decode requests ([#2219](https://github.com/gufo-org/gufo/issues/2219)) ([70668c1](https://github.com/gufo-org/gufo/commit/70668c167fef648d81cb4e6cc24d198317c53a3f))
* **deepseek41flash:** record the rejected TP2 Engram read split ([#2233](https://github.com/gufo-org/gufo/issues/2233)) ([fe1d106](https://github.com/gufo-org/gufo/commit/fe1d10632fdddfbf259c02066dbc06d144b2674b))
* **flash-next:** re-measure benchmarks on Strix Halo and Gorgon Halo ([#2174](https://github.com/gufo-org/gufo/issues/2174)) ([6636485](https://github.com/gufo-org/gufo/commit/66364852c450f8b4a0bcfc0865063fad5dfa8750))
* **inkling:** re-measure benchmarks on Strix Halo and Gorgon Halo ([#2186](https://github.com/gufo-org/gufo/issues/2186)) ([b7b64f3](https://github.com/gufo-org/gufo/commit/b7b64f3ea08d540726395ec6d6e5951d21cf3463))
* **inkling:** re-measure Strix Halo and add Gorgon Halo benchmarks ([#2156](https://github.com/gufo-org/gufo/issues/2156)) ([07a8984](https://github.com/gufo-org/gufo/commit/07a8984f7a3aba759cd43575a5b9411311d073ff))
* **install:** list the relocatable Linux release archive ([#2207](https://github.com/gufo-org/gufo/issues/2207)) ([bfdb1c6](https://github.com/gufo-org/gufo/commit/bfdb1c6e2620f9fe582b9f38c054962ae613e25f))
* **nemochonk:** add Gorgon Halo HTTP benchmarks ([#2252](https://github.com/gufo-org/gufo/issues/2252)) ([5078404](https://github.com/gufo-org/gufo/commit/50784044ee42774cd74ecb2787d95120132f74f5))
* present models by machine, class and memory ([#2197](https://github.com/gufo-org/gufo/issues/2197)) ([c7f01ee](https://github.com/gufo-org/gufo/commit/c7f01ee06f8688aa28f96613800f1b0bc1dbfba4))
* **qwen27:** re-measure Q4 benchmarks on Strix Halo and Gorgon Halo ([#2173](https://github.com/gufo-org/gufo/issues/2173)) ([d864196](https://github.com/gufo-org/gufo/commit/d864196e60ce7bc08a16c37fb68b69a3fd641565))
* **qwen27:** re-measure Strix Halo and add Gorgon Halo benchmarks ([#2155](https://github.com/gufo-org/gufo/issues/2155)) ([50f23c7](https://github.com/gufo-org/gufo/commit/50f23c7eaa07f32f7e875a3999651db9791a6579))
* **qwen4:** re-measure benchmarks on Strix Halo and Gorgon Halo ([#2172](https://github.com/gufo-org/gufo/issues/2172)) ([59699ad](https://github.com/gufo-org/gufo/commit/59699ad02f733decbef02badcf1620835b6186cb))
* **qwen4:** refresh UD-Q8_K_XL long-context AR benchmarks ([#2253](https://github.com/gufo-org/gufo/issues/2253)) ([0bd137a](https://github.com/gufo-org/gufo/commit/0bd137a38504e80b604c97a0a152fbf25cfc3e6a))
* **readme:** install the quickstart model with gufo model install ([#2239](https://github.com/gufo-org/gufo/issues/2239)) ([565e6ca](https://github.com/gufo-org/gufo/commit/565e6ca7d3aae1e7bd1b83124d34bd19f5b75fbf))
* use the gufo-org/donnerkeule driver fork for USB4 pairs ([#2133](https://github.com/gufo-org/gufo/issues/2133)) ([4b866ba](https://github.com/gufo-org/gufo/commit/4b866ba6c57a04895e23dd10a449fb7618edc2fb))


### Code Refactoring

* **bench:** keep raw benchmark evidence out of the repository ([#2157](https://github.com/gufo-org/gufo/issues/2157)) ([a591c3f](https://github.com/gufo-org/gufo/commit/a591c3fe640833fa2c373d264c159bfdb602449a))
* **expert_stream:** share the model-neutral store setup from DeepSeek's wrapper ([#2225](https://github.com/gufo-org/gufo/issues/2225)) ([39fcb35](https://github.com/gufo-org/gufo/commit/39fcb35516339ac5e27a52df6176d1be03db41e1))

## [0.43.0](https://github.com/gufo-org/gufo/compare/v0.42.0...v0.43.0) (2026-12-17)


### Features

* **asr:** pass transcription uploads at the provider's input sample rate ([#1870](https://github.com/gufo-org/gufo/issues/1870)) ([fb9134f](https://github.com/gufo-org/gufo/commit/fb9134f2eb6f2bad2136a85e7538d2e76b33f5d0))
* **asr:** return timed speaker-attributed transcription results ([#1869](https://github.com/gufo-org/gufo/issues/1869)) ([0a9c8c0](https://github.com/gufo-org/gufo/commit/0a9c8c03f4c362f1c921da0cdd57cdb79276c09e))
* **bench:** measure TP=2 pairs and document their link setup and benchmarks ([#2060](https://github.com/gufo-org/gufo/issues/2060)) ([a58f982](https://github.com/gufo-org/gufo/commit/a58f982701c46db3b0ff5358629122c6a11ae2c8))
* **cache:** limit how long the disk cache keeps a checkpoint ([#2061](https://github.com/gufo-org/gufo/issues/2061)) ([07cae7f](https://github.com/gufo-org/gufo/commit/07cae7f87a7634bd5f6118a347578808850632b2))
* **deepseek41flash:** run the 1214 release, with Unsloth's UD-Q2_K_XL quant and its chat template ([#2053](https://github.com/gufo-org/gufo/issues/2053)) ([8623ffd](https://github.com/gufo-org/gufo/commit/8623ffde81499dfbca7548fcdf94df8fb732c845))
* **deepseek41flash:** run UD-Q4_K_XL with streamed MXFP4 routed experts ([#2047](https://github.com/gufo-org/gufo/issues/2047)) ([618025e](https://github.com/gufo-org/gufo/commit/618025ef971007b950222462d7335496f950617e))
* **deepseek41flash:** run V4.1 Flash on a USB4 TP=2 pair with resident experts ([#2099](https://github.com/gufo-org/gufo/issues/2099)) ([9c9c6a5](https://github.com/gufo-org/gufo/commit/9c9c6a5c03b5bf38e29d13d9a0de7b69d9895bbc))
* **deepseek41flash:** support request-scoped text LoRA adapters ([#2092](https://github.com/gufo-org/gufo/issues/2092)) ([4401dfa](https://github.com/gufo-org/gufo/commit/4401dfac5dfa47d9831536dfdc6b3d716da50dec))
* **deepseek41flash:** verify sampled DSpark drafts exactly on a TP=2 pair ([#2118](https://github.com/gufo-org/gufo/issues/2118)) ([a5502dd](https://github.com/gufo-org/gufo/commit/a5502dd5bb0b111c127bac927edb462854f8790b))
* **ext:** select decoder layers for text hidden-state encoding ([#2001](https://github.com/gufo-org/gufo/issues/2001)) ([ab57b91](https://github.com/gufo-org/gufo/commit/ab57b91245006861d4af392da2bee7805f2c69ab))
* **ext:** share identical vendored CMake projects between extensions ([#2063](https://github.com/gufo-org/gufo/issues/2063)) ([e09d5b0](https://github.com/gufo-org/gufo/commit/e09d5b0a11014f67ce86964011b2c443aed5b5f9))
* **loom:** render prompts for /apply-template and count tokens with one render ([#2076](https://github.com/gufo-org/gufo/issues/2076)) ([f4abba3](https://github.com/gufo-org/gufo/commit/f4abba3a3385836b73034b1e3cc9fe906ed859aa))
* **loom:** stream Gemma 4 tool calls through a registered dialect ([#2107](https://github.com/gufo-org/gufo/issues/2107)) ([4d6a3e2](https://github.com/gufo-org/gufo/commit/4d6a3e21f336864b268ec308c84a974f2060f7bb))
* **loom:** stream Inkling 2 tool calls through a registered dialect ([#2112](https://github.com/gufo-org/gufo/issues/2112)) ([6f4b6b4](https://github.com/gufo-org/gufo/commit/6f4b6b40501b1c9d1492a1a0900aeea460ee4fa4))
* **loom:** stream Qwen XML and Hermes tool calls through Gufo's parsers ([#2075](https://github.com/gufo-org/gufo/issues/2075)) ([58bb289](https://github.com/gufo-org/gufo/commit/58bb289d374a555d134589f76e1254e8a84dae11))
* **lora:** accept text adapters up to rank 512 ([#1968](https://github.com/gufo-org/gufo/issues/1968)) ([a7b857e](https://github.com/gufo-org/gufo/commit/a7b857e9483e9af86f885267e998d80f7d00c178))
* **lora:** add run-time steering vectors for text models ([#1978](https://github.com/gufo-org/gufo/issues/1978)) ([e298d3f](https://github.com/gufo-org/gufo/commit/e298d3fde71ccdd16f67901edf003a3e349cd0d0)), closes [#1923](https://github.com/gufo-org/gufo/issues/1923)
* **lora:** let a dense update write a column slice of wider rows ([#2038](https://github.com/gufo-org/gufo/issues/2038)) ([3456820](https://github.com/gufo-org/gufo/commit/345682016b648e4aeca46196275c548d9bbccf6f))
* **music:** add YuE2 music generation and gufo serve music ([#1233](https://github.com/gufo-org/gufo/issues/1233)) ([61fed63](https://github.com/gufo-org/gufo/commit/61fed63477cd307b4b3433bcb1863be05cc4b34d))
* **platform:** extend the RDMA leaf with DMA-BUF regions, immediates, shared completion queues and device events ([#1988](https://github.com/gufo-org/gufo/issues/1988)) ([e4bd0e6](https://github.com/gufo-org/gufo/commit/e4bd0e670100a01617cfe983cd30d2fec0e43b25))
* **qwen-image:** inpaint with a mask on edits and img2img ([#2081](https://github.com/gufo-org/gufo/issues/2081)) ([83bf51f](https://github.com/gufo-org/gufo/commit/83bf51f420b97fcac8309189549a5d73c2bf508b))
* **qwen27b:** apply text adapters at FFN gate and up ([#2037](https://github.com/gufo-org/gufo/issues/2037)) ([ac6fa0d](https://github.com/gufo-org/gufo/commit/ac6fa0d2e3ba51eae6f02270031503119af4a57b))
* **qwen27b:** apply text adapters at the mixer input projections ([#2036](https://github.com/gufo-org/gufo/issues/2036)) ([c48ee94](https://github.com/gufo-org/gufo/commit/c48ee94c027253c6ac47951e7882f2464142048f))
* **qwen4exp:** add the TP=2 RDMA communicator and exchange bench ([#1989](https://github.com/gufo-org/gufo/issues/1989)) ([2f95487](https://github.com/gufo-org/gufo/commit/2f954873d2d42bf4e3c910318f9802830df5285a))
* **qwen4exp:** apply text adapters at attention and GDN input projections ([#2039](https://github.com/gufo-org/gufo/issues/2039)) ([f4e9ad3](https://github.com/gufo-org/gufo/commit/f4e9ad3f83c84dede77e3698b3e3767f77e7d333))
* **qwen4exp:** apply text adapters at shared-expert gate and up ([#2040](https://github.com/gufo-org/gufo/issues/2040)) ([6cd7227](https://github.com/gufo-org/gufo/commit/6cd7227d53de4c05908734f4ad19fcaa4a3ecb49))
* **qwen4exp:** keep the n-gram table resident when the model is on slow storage ([#1901](https://github.com/gufo-org/gufo/issues/1901)) ([de9691c](https://github.com/gufo-org/gufo/commit/de9691c7dbc83901898de7230c13c80804067142))
* **qwen4exp:** let extension stages opt in to text LoRA ([#2058](https://github.com/gufo-org/gufo/issues/2058)) ([77bf660](https://github.com/gufo-org/gufo/commit/77bf660011721594b17cac9d581df59003e86a21))
* **qwen4exp:** run Qwen3.8-Flash-Next with TP=2 across two hosts ([#1996](https://github.com/gufo-org/gufo/issues/1996)) ([7c52d4f](https://github.com/gufo-org/gufo/commit/7c52d4ff8b3f1904a68d3131c42d19017d8df0bf))
* **qwen:** report DFlash2 metadata and defaults on load ([#2110](https://github.com/gufo-org/gufo/issues/2110)) ([7e921d6](https://github.com/gufo-org/gufo/commit/7e921d6465466319487d5a31968f8df955830880))
* **serve:** default to 128 MiB request bodies and size the image budget from them ([#2021](https://github.com/gufo-org/gufo/issues/2021)) ([5da9e1e](https://github.com/gufo-org/gufo/commit/5da9e1ea6237f9da560fa3dbfa0c350d39bb78ff))
* **server:** export per-slot throughput counters on /metrics ([#1969](https://github.com/gufo-org/gufo/issues/1969)) ([9b464b9](https://github.com/gufo-org/gufo/commit/9b464b91a2bed385bfae2b47cb2179c4567d10aa))
* **serve:** serve Qwen3.8-Flash-Next with TP=2 across two hosts ([#2046](https://github.com/gufo-org/gufo/issues/2046)) ([708d8b2](https://github.com/gufo-org/gufo/commit/708d8b2a0f19b2c36a09fe86de09e97bbbae67a8))
* **serving:** add the TP=2 control channel, bulk connection and rank-1 peer store ([#1841](https://github.com/gufo-org/gufo/issues/1841)) ([2741b11](https://github.com/gufo-org/gufo/commit/2741b11488868ea34cfbb4e3f2025538db6964d3))
* **serving:** add the TP=2 executor that mirrors rank 0's model calls on rank 1 ([#1842](https://github.com/gufo-org/gufo/issues/1842)) ([d54cff6](https://github.com/gufo-org/gufo/commit/d54cff61e40e2637bf97bb19cf767d41480c4cc5))


### Bug Fixes

* **cache:** budget GTT session state where it is charged under a memory cgroup ([#2066](https://github.com/gufo-org/gufo/issues/2066)) ([160ac3e](https://github.com/gufo-org/gufo/commit/160ac3e340a1216788ef7dbb9caf65e681b5900c))
* **cache:** isolate per-segment allocation and owner identity in CommittedBackingPool ([#2000](https://github.com/gufo-org/gufo/issues/2000)) ([c54ed1f](https://github.com/gufo-org/gufo/commit/c54ed1fc829a5706fc28aaee2e4bd00ef044aac0))
* **cache:** keep a conversation's first prompt checkpoint queued behind a learned or generated write ([#2025](https://github.com/gufo-org/gufo/issues/2025)) ([0fd0620](https://github.com/gufo-org/gufo/commit/0fd0620a57e54c4325e95afd606509059659cf73))
* **cache:** log min_step persistence refusals at debug level ([#2120](https://github.com/gufo-org/gufo/issues/2120)) ([ba1c7eb](https://github.com/gufo-org/gufo/commit/ba1c7eb0f4fe35687431fcacc65cc7cbf7bb4c7e))
* **cache:** recover streamed disk writes and refuse persistence under metadata pressure ([#1973](https://github.com/gufo-org/gufo/issues/1973)) ([a069475](https://github.com/gufo-org/gufo/commit/a069475915fd383b767df56c2ab2e11251bf11c5))
* **cache:** show surrendered backing and payload capacity when a capture is refused ([#1995](https://github.com/gufo-org/gufo/issues/1995)) ([a454f98](https://github.com/gufo-org/gufo/commit/a454f989c676c684eafe9b1ed25be162af2fd9f1))
* **deepseek41flash:** count page cache in KHO scratch as unavailable and make room before image encoding ([#2102](https://github.com/gufo-org/gufo/issues/2102)) ([1eb872c](https://github.com/gufo-org/gufo/commit/1eb872c714d51069406c35546b54482576d2cc37))
* **deepseek41flash:** keep the template warning for Unsloth 1017 GGUFs ([#2072](https://github.com/gufo-org/gufo/issues/2072)) ([b713e4e](https://github.com/gufo-org/gufo/commit/b713e4e413186234368c944a3620db7a154e013f))
* **deepseek41flash:** log under the ds41 tag instead of ds4 ([#1993](https://github.com/gufo-org/gufo/issues/1993)) ([edae4b0](https://github.com/gufo-org/gufo/commit/edae4b011b6e83c8c452679ab3e620a0f9e68a08))
* **deepseek41flash:** pin DeepSeek's own V4.1 chat templates ([#2104](https://github.com/gufo-org/gufo/issues/2104)) ([4b889d7](https://github.com/gufo-org/gufo/commit/4b889d778e9d10779e59837a004b0ef31de8b872))
* **deepseek41flash:** read a spelled image placeholder in request text as text ([#2103](https://github.com/gufo-org/gufo/issues/2103)) ([7f3bc14](https://github.com/gufo-org/gufo/commit/7f3bc14795a95a97d132420561398bcc1e31977c))
* **deepseek41flash:** read the system token as one control token ([#2073](https://github.com/gufo-org/gufo/issues/2073)) ([4168dce](https://github.com/gufo-org/gufo/commit/4168dce74e81c460a7509d33ef109cdef5548514))
* **diagnose:** flag a BIOS GPU memory reserve before GTT advice ([#2115](https://github.com/gufo-org/gufo/issues/2115)) ([e7b6c36](https://github.com/gufo-org/gufo/commit/e7b6c36e4227e13cd8a37883b9be7eee1d4d118e))
* **embedding-gemma2:** give each NPU encoder part its own host pool ([#1983](https://github.com/gufo-org/gufo/issues/1983)) ([b7f918d](https://github.com/gufo-org/gufo/commit/b7f918d579b089309e323f8d558c626f8846d6b4))
* **ext:** run replacement modules' own code, keep -march=native in module builds, and add keyed tag closers ([#2016](https://github.com/gufo-org/gufo/issues/2016)) ([acaf4db](https://github.com/gufo-org/gufo/commit/acaf4dbf87b62927a014ec9fef1d61ac3ec1e6f6))
* **loom:** end responses at the package's extra stop tokens ([#2106](https://github.com/gufo-org/gufo/issues/2106)) ([098f47a](https://github.com/gufo-org/gufo/commit/098f47ae8b5aa5893f64cc705c9480d1e510877d))
* **loom:** log once when a package cannot enforce a request's grammar or controls ([#2077](https://github.com/gufo-org/gufo/issues/2077)) ([c5cd814](https://github.com/gufo-org/gufo/commit/c5cd8141fec462547f1f68b09884d0dbe6d51302))
* **loom:** release the least recently used checkpoint under pool pressure ([#2113](https://github.com/gufo-org/gufo/issues/2113)) ([b1ec2c6](https://github.com/gufo-org/gufo/commit/b1ec2c6338510910d779633877a688c26b0b55fc))
* **loom:** render no tools for tool_choice none ([#2111](https://github.com/gufo-org/gufo/issues/2111)) ([93e4672](https://github.com/gufo-org/gufo/commit/93e4672ba73a4119b6b16c3d41937835b891cbee))
* **loom:** reopen with a wider span count when Loom cannot compile a package's kernels ([#2086](https://github.com/gufo-org/gufo/issues/2086)) ([1a0efea](https://github.com/gufo-org/gufo/commit/1a0efea6be580c47bc48b11d938e98cf21fdff52))
* **loom:** report a failed Loom model as a lost device ([#2074](https://github.com/gufo-org/gufo/issues/2074)) ([ebfd614](https://github.com/gufo-org/gufo/commit/ebfd6148e663bfc04b4b5cb40e3dbdbcf941fecb))
* **mem:** share one full context in FitSessions when held falls short ([#2114](https://github.com/gufo-org/gufo/issues/2114)) ([ae60442](https://github.com/gufo-org/gufo/commit/ae60442e1de181e59bc5a3a6a8cb436aaa2e8a0f))
* **model:** check free space before preallocating download part files ([#2100](https://github.com/gufo-org/gufo/issues/2100)) ([bf93915](https://github.com/gufo-org/gufo/commit/bf93915e7084e61e47ee38dbc52af0441f2c69b6))
* **model:** restore installed files when recording an install fails ([#1975](https://github.com/gufo-org/gufo/issues/1975)) ([4e65a59](https://github.com/gufo-org/gufo/commit/4e65a596212dcc9e19c7918fc7c02923432e6202))
* **qwen4exp:** check custom base metadata only for text LoRA ([#2067](https://github.com/gufo-org/gufo/issues/2067)) ([9031864](https://github.com/gufo-org/gufo/commit/903186465144336a0290b578b54bbeb169825d53))
* **qwen4exp:** deliver deferred logit rows before a lane's bulk download ([#2029](https://github.com/gufo-org/gufo/issues/2029)) ([a96cd26](https://github.com/gufo-org/gufo/commit/a96cd260ea7796694599e9e683aab6c9ce6800b8))
* **qwen4exp:** guide unsupported MTP draft formats to --mtp-model ([#2034](https://github.com/gufo-org/gufo/issues/2034)) ([7f51470](https://github.com/gufo-org/gufo/commit/7f514708b383e4f48f2abda178110273bd40a71f))
* **qwen:** map the qwen2 and qwen3 GGUF pre-tokenizer labels ([#1970](https://github.com/gufo-org/gufo/issues/1970)) ([12dbb0d](https://github.com/gufo-org/gufo/commit/12dbb0d9cb04006198aecdd65f3109adf64d854d))
* **qwen:** read compact tool values like vLLM, SGLang and llama.cpp ([#2023](https://github.com/gufo-org/gufo/issues/2023)) ([c713841](https://github.com/gufo-org/gufo/commit/c713841b7436ed83e2ddbedea28f3d953e64f7f4))
* **qwen:** skip KV allocation for recurrent-only stacks ([#2051](https://github.com/gufo-org/gufo/issues/2051)) ([9cdbf66](https://github.com/gufo-org/gufo/commit/9cdbf66e80e12ae22f9481dd2ddd1f1465f5d610))
* **serve:** add missing &lt;exception&gt; include to the speculative verifier ([#2045](https://github.com/gufo-org/gufo/issues/2045)) ([e03442d](https://github.com/gufo-org/gufo/commit/e03442d9e39efff14cc719fdbae7ed96875e9d11))
* **serve:** count paused decoders and keep Qwen tool call order ([#1974](https://github.com/gufo-org/gufo/issues/1974)) ([fe779b1](https://github.com/gufo-org/gufo/commit/fe779b1455fd03ba2edf7876f69602a1ede9356f))
* **serve:** give a TP=2 peer an hour to load its model ([#2054](https://github.com/gufo-org/gufo/issues/2054)) ([4cff752](https://github.com/gufo-org/gufo/commit/4cff752c455be78b371e032b3d569120560e142b))
* **test:** build the MiniMax H3 HIP tests against the platform SHA-256 ([#2052](https://github.com/gufo-org/gufo/issues/2052)) ([85d2bb9](https://github.com/gufo-org/gufo/commit/85d2bb9b4f39986f496f433c74f3d55b8870bebe))


### Performance

* **cache:** keep Loom grid captures on pass ends and halves ([#2089](https://github.com/gufo-org/gufo/issues/2089)) ([949c5e1](https://github.com/gufo-org/gufo/commit/949c5e10ce822ace1de7076b6a5f910fb03011b7))
* **deepseek41flash:** add Q2_S64 FP16 WMMA draft head, fix split_gemv register spills, and tighten routed_f16 tile bounds ([#1992](https://github.com/gufo-org/gufo/issues/1992)) ([86dad50](https://github.com/gufo-org/gufo/commit/86dad502e2676e78ae9724956eb0c20c674fc167))
* **deepseek41flash:** faster router, prefill attention and indexer kernels, bit-identical ([#2126](https://github.com/gufo-org/gufo/issues/2126)) ([aade168](https://github.com/gufo-org/gufo/commit/aade1684823c4e9f20feff3ce425c6b261565164))
* **deepseek41flash:** faster TP=2 prefill and decode over USB4 ([#2121](https://github.com/gufo-org/gufo/issues/2121)) ([1669d55](https://github.com/gufo-org/gufo/commit/1669d55ce5bafff8d06dbdddb46647b247c36bf8))
* **deepseek41flash:** optimize IQ2 expert GEMV, routed/Q4_K WMMA, router batching, and resident wide prefill ([#1985](https://github.com/gufo-org/gufo/issues/1985)) ([c6a7cb3](https://github.com/gufo-org/gufo/commit/c6a7cb38c895963cbfa3e4c371678a2591998b5c))
* **deepseek41flash:** optimize prefill, decode, deep context, and concurrent DSpark ([#1984](https://github.com/gufo-org/gufo/issues/1984)) ([a1c1c36](https://github.com/gufo-org/gufo/commit/a1c1c36c1bfa0721a5a8be2e1d343237500df408))
* **deepseek41flash:** optimize Q6_K/IQ2 WMMA, FP16 attention Q, masked indexer, and single-token router ([#1990](https://github.com/gufo-org/gufo/issues/1990)) ([3a21d3c](https://github.com/gufo-org/gufo/commit/3a21d3c3d14bad64860834fca31e5bd2a192bcd1))
* **deepseek41flash:** raise joint verify batch to 48 with WMMA, batch DSpark drafter/inject, and optimize expert/split GEMV ([#1991](https://github.com/gufo-org/gufo/issues/1991)) ([a9ef308](https://github.com/gufo-org/gufo/commit/a9ef308783dcbbf17d8267233032690331607ebd))
* **deepseek41flash:** speed up Q2_K_XL and IQ2_XXS decode, prefill and sampled AR ([#2116](https://github.com/gufo-org/gufo/issues/2116)) ([e8559d3](https://github.com/gufo-org/gufo/commit/e8559d3fb0112215d6d535e1281427ff5a816f05))
* **deepseek41flash:** split streamed expert reads, faster IQ prefill and DSpark head ([#2033](https://github.com/gufo-org/gufo/issues/2033)) ([56b540a](https://github.com/gufo-org/gufo/commit/56b540a43433421285718507730e5e37e466ae3d))
* **expert_stream:** keep size classes in decode evictions, let long prompts rebalance them ([#2017](https://github.com/gufo-org/gufo/issues/2017)) ([dc52df9](https://github.com/gufo-org/gufo/commit/dc52df966bc5e5ab202a410cafc2de10aafdcb2d))
* **expert_stream:** map cache chunks in one allocation, seed in one read phase and batch release copies ([#1961](https://github.com/gufo-org/gufo/issues/1961)) ([f8c18ac](https://github.com/gufo-org/gufo/commit/f8c18ac5e056569332b990902f4fd1e7e0ec6833))
* **json:** reduce grammar compilation costs and protect reused schemas ([#1976](https://github.com/gufo-org/gufo/issues/1976)) ([06e83ed](https://github.com/gufo-org/gufo/commit/06e83ed3d100088f79121066af1d8f5e0061fab5))
* **loom:** copy only where it speeds the package up ([#2087](https://github.com/gufo-org/gufo/issues/2087)) ([5b58d31](https://github.com/gufo-org/gufo/commit/5b58d311ac1c3271141e2989ea91e15b53aae679))
* **loom:** keep a prompt-cache checkpoint where new conversations diverge ([#2080](https://github.com/gufo-org/gufo/issues/2080)) ([787bffe](https://github.com/gufo-org/gufo/commit/787bffe03f234257331992f927d5dabfb52e9133))
* **loom:** run host-sampled and device rows in one epoch when none drafts ([#2084](https://github.com/gufo-org/gufo/issues/2084)) ([2d67a5d](https://github.com/gufo-org/gufo/commit/2d67a5d163d9df109a50174fb059d8668220d508))
* **loom:** verify copied context in place of the package drafter's proposals ([#2079](https://github.com/gufo-org/gufo/issues/2079)) ([4d81909](https://github.com/gufo-org/gufo/commit/4d81909aaf78ab089ec48eeb698abd4d7dd04495))
* **lora:** fuse steering vectors into the captured decode and prefill graphs ([#2070](https://github.com/gufo-org/gufo/issues/2070)) ([ad5b570](https://github.com/gufo-org/gufo/commit/ad5b57065ac0c43632667019003a5886254d047d))
* **lora:** split dense decode updates above rank 4 ([#1960](https://github.com/gufo-org/gufo/issues/1960)) ([7145f6e](https://github.com/gufo-org/gufo/commit/7145f6e5e56e36a746037b62bd127141d8cbd50b))
* **lora:** store text adapter factors as F16 where they fit ([#1958](https://github.com/gufo-org/gufo/issues/1958)) ([55d5a8b](https://github.com/gufo-org/gufo/commit/55d5a8bf323e39efe2db5b2266b4dedba6fd149a))
* **lora:** tile dense prefill updates above rank 4 with F16 WMMA ([#1962](https://github.com/gufo-org/gufo/issues/1962)) ([42d06ac](https://github.com/gufo-org/gufo/commit/42d06ac1814093510b6caa9b127411d59f21c25f))
* **lora:** tile indexed expert updates above rank 4 ([#1964](https://github.com/gufo-org/gufo/issues/1964)) ([3a9f47d](https://github.com/gufo-org/gufo/commit/3a9f47d6213bb5854e12f2cae17285cb4066267c))
* **qwen3-tts:** cache talker KV prefixes and multi-voice reference state ([#1781](https://github.com/gufo-org/gufo/issues/1781)) ([adb90a3](https://github.com/gufo-org/gufo/commit/adb90a3618869d27ec94d10908324d899527f7b2))
* **qwen4exp:** batch decode rows across sessions and run the one-input Q6_K head at the DRAM roof ([#2018](https://github.com/gufo-org/gufo/issues/2018)) ([0436ae7](https://github.com/gufo-org/gufo/commit/0436ae755a45b74a8ed4d38f9b590033aef7b96e))
* **qwen4exp:** faster Q8 prompt processing and multi-session decoding ([#2035](https://github.com/gufo-org/gufo/issues/2035)) ([3d10bd1](https://github.com/gufo-org/gufo/commit/3d10bd1384bc04f4741e34a955eaa50b6917b4ef))
* **qwen4exp:** read BF16 projections from a lossless 12.25-bit copy ([#2002](https://github.com/gufo-org/gufo/issues/2002)) ([f69d26c](https://github.com/gufo-org/gufo/commit/f69d26c8b225ae677a2ebd2163e859d03caf95ae))
* **qwen4exp:** speed up deep-context MTP and DFlash2 decoding ([#2088](https://github.com/gufo-org/gufo/issues/2088)) ([0a419a2](https://github.com/gufo-org/gufo/commit/0a419a2fa3d7b679bc02d625019f4a4f33e06235))
* **serve:** checkpoint at the end of a long system message ([#1672](https://github.com/gufo-org/gufo/issues/1672)) ([3a0eeef](https://github.com/gufo-org/gufo/commit/3a0eeefd29dbbbb5984948313666aa21c9aac351))
* **tp2:** agree on the copy verification width when the ranks pair ([#2093](https://github.com/gufo-org/gufo/issues/2093)) ([aaa1700](https://github.com/gufo-org/gufo/commit/aaa1700d28f3970c24264e46f1635f77c1cffa2e))
* **tp2:** overlap the two halves of a prompt pass ([#2094](https://github.com/gufo-org/gufo/issues/2094)) ([3a52bcd](https://github.com/gufo-org/gufo/commit/3a52bcd7c7f4d7d79cde130400307aff4cf0a11b))
* **tp2:** run one host's prefill kernels on a rank's half of a mixer ([#2095](https://github.com/gufo-org/gufo/issues/2095)) ([194f6cc](https://github.com/gufo-org/gufo/commit/194f6cc95d0cfbf61c7afe6e71286bfbe7fd2fb1))


### Documentation

* **deepseek41flash:** keep result numbers in the docs and drop the raw result files ([#2127](https://github.com/gufo-org/gufo/issues/2127)) ([3803461](https://github.com/gufo-org/gufo/commit/3803461f11310375ad34a6a8453b2420ca49b920))
* **deepseek41flash:** recommend a build per machine and update its speeds ([#2119](https://github.com/gufo-org/gufo/issues/2119)) ([58a83f0](https://github.com/gufo-org/gufo/commit/58a83f0ee6d465ee14bbbec7b351a8937bc15077))
* **embedding-gemma2:** say that --npu serves images, audio, and video ([#2083](https://github.com/gufo-org/gufo/issues/2083)) ([24f3404](https://github.com/gufo-org/gufo/commit/24f34044bd165312c20a77924f5d21b90fdd363c))
* **loom:** describe parameter lookup and the resource claim as the code does ([#2078](https://github.com/gufo-org/gufo/issues/2078)) ([6c62ebe](https://github.com/gufo-org/gufo/commit/6c62ebee0d0fcdc0917d6dc19044d1caa2e32312))

## [0.42.0](https://github.com/gufo-org/gufo/compare/v0.41.0...v0.42.0) (2026-12-12)


### Features

* **ext:** accept an exclusive upper bound in api_version ([#1831](https://github.com/gufo-org/gufo/issues/1831)) ([2e7c12d](https://github.com/gufo-org/gufo/commit/2e7c12dbdc7cf567ef7ebd10ffe32ddb242445fe))
* **ext:** add experimental audio, frame and 3D media capabilities and routes ([#1832](https://github.com/gufo-org/gufo/issues/1832)) ([df5cd93](https://github.com/gufo-org/gufo/commit/df5cd935079b9fff7283d89553347b9c4e4919bd))
* **ext:** expose Flash-Next traits and operator table as an experimental header ([#1910](https://github.com/gufo-org/gufo/issues/1910)) ([09ab80f](https://github.com/gufo-org/gufo/commit/09ab80f1541fd299f364a01e914059c68a23cdb7))
* **ext:** expose the Qwen attention ops header on the extension surface ([#1918](https://github.com/gufo-org/gufo/issues/1918)) ([2f9d784](https://github.com/gufo-org/gufo/commit/2f9d78424ab6025a62cffc8b2272fbd27631c8d2))
* **gguf:** read bounded text LoRA snapshots against declared sites ([#1535](https://github.com/gufo-org/gufo/issues/1535)) ([0711be0](https://github.com/gufo-org/gufo/commit/0711be0418c0d9b922a72c7b15b0ca762cd6491e))
* **hipblaslt:** report the plan cache state at start-up ([#1920](https://github.com/gufo-org/gufo/issues/1920)) ([e66f450](https://github.com/gufo-org/gufo/commit/e66f4508b71d4b2776f094bf7e1afad3f1785ef2))
* **hip:** support gfx1150 (Strix Point) alongside gfx1151 ([#682](https://github.com/gufo-org/gufo/issues/682)) ([f92de17](https://github.com/gufo-org/gufo/commit/f92de17fb5b915d35888e874f0c329ba8c0bb11d))
* **hip:** type checked HIP failures as DeviceError across the extension boundary ([#1864](https://github.com/gufo-org/gufo/issues/1864)) ([f177d7f](https://github.com/gufo-org/gufo/commit/f177d7f40a61ed4a01b09abf179cbaf250aa337d))
* **inkling2:** apply per-request adapters to the looped text target ([#1537](https://github.com/gufo-org/gufo/issues/1537)) ([1749873](https://github.com/gufo-org/gufo/commit/17498738b7f6c3daf8d97f8abca5cd07e3cd8247))
* **npu:** let caller memory hold BfpGemm weights ([#1801](https://github.com/gufo-org/gufo/issues/1801)) ([7dc7d31](https://github.com/gufo-org/gufo/commit/7dc7d314c91853601ac8e8d6eeca005232d5c82e))
* **qwen38-flash-next:** apply request LoRA during target, MTP and DFlash2 verification ([#1538](https://github.com/gufo-org/gufo/issues/1538)) ([d4b294e](https://github.com/gufo-org/gufo/commit/d4b294e39323675c39c7e5f5c9ffa9487dfbd165))
* **qwen4-35b-a3b:** apply request LoRA to the trunk residual writers and routed expert down ([#1681](https://github.com/gufo-org/gufo/issues/1681)) ([74c4e33](https://github.com/gufo-org/gufo/commit/74c4e33597380da41836244f47f6168e61b9e60c))
* **qwen4exp:** add the TP=2 expert partition plan and RDMA GID selection ([#1850](https://github.com/gufo-org/gufo/issues/1850)) ([24a0bd1](https://github.com/gufo-org/gufo/commit/24a0bd1f947c20e5208ce72f500d50668cfafe99))
* **qwen4exp:** read split n-gram rows through an OpenEncoded row reader ([#1802](https://github.com/gufo-org/gufo/issues/1802)) ([7e26ff1](https://github.com/gufo-org/gufo/commit/7e26ff1c320c2529bd444d4654f09df2c0f46c3f))
* **runtime:** stream weight uploads to two devices and pack column splits on the reader ([#1851](https://github.com/gufo-org/gufo/issues/1851)) ([613442e](https://github.com/gufo-org/gufo/commit/613442e0d3b17a09b91d91a61a1ce40c01048ce5))
* **serve:** add --steps-default to serve image ([#1860](https://github.com/gufo-org/gufo/issues/1860)) ([d0268ee](https://github.com/gufo-org/gufo/commit/d0268eecc564a8088a5823a08fa65193fb10f931))
* **serve:** add cache_capture option for read-only prefix cache reuse ([#1773](https://github.com/gufo-org/gufo/issues/1773)) ([2c656ab](https://github.com/gufo-org/gufo/commit/2c656aba4ea64b0d46d14f9e23b60b97433b21c6))
* **text:** serve per-request GGUF adapters on Qwen3.8 27B ([#1536](https://github.com/gufo-org/gufo/issues/1536)) ([e1d8362](https://github.com/gufo-org/gufo/commit/e1d83620dbee66f5edf57d6000e8318dda4461fa))


### Bug Fixes

* **bench:** derive cache hits when the reported flag is null ([#1878](https://github.com/gufo-org/gufo/issues/1878)) ([12e70d1](https://github.com/gufo-org/gufo/commit/12e70d14d37ce79db4a7e36f2430a7431e6c5e6c))
* **bench:** handle null token counts in mixed workloads ([#1887](https://github.com/gufo-org/gufo/issues/1887)) ([7d3e1e8](https://github.com/gufo-org/gufo/commit/7d3e1e85d47b61a45f6bc27b6d07dee607948127))
* **bench:** reject distinct waves larger than the selected corpus ([#1892](https://github.com/gufo-org/gufo/issues/1892)) ([8b7bdac](https://github.com/gufo-org/gufo/commit/8b7bdacadfc8b2b2e4f8f0f4df04c5f14ad74afe))
* **build:** include C library headers for std:: calls ([#1926](https://github.com/gufo-org/gufo/issues/1926)) ([63acbe2](https://github.com/gufo-org/gufo/commit/63acbe29589c5cdb6090d20ab2ba0c28509b8e1f))
* **build:** let hipcc as the C++ compiler find libuuid, hipBLAS and OpenMP ([#1943](https://github.com/gufo-org/gufo/issues/1943)) ([ffbf9d9](https://github.com/gufo-org/gufo/commit/ffbf9d9cca2cee4b0d2c73d8a4b20eb925557677))
* **cache:** keep a resumed conversation's continuation ahead of retry copies and new short checkpoints under pressure ([#1938](https://github.com/gufo-org/gufo/issues/1938)) ([42ab92b](https://github.com/gufo-org/gufo/commit/42ab92b28db5e6674e79325d05002d4008f8be94))
* **cache:** key the text cache identity on the GPU architecture ([#1854](https://github.com/gufo-org/gufo/issues/1854)) ([90660a7](https://github.com/gufo-org/gufo/commit/90660a7665aef235ee630439f450695dab7c04cd))
* **cache:** name the backing limit when a capture is refused below the budget ([#1903](https://github.com/gufo-org/gufo/issues/1903)) ([3dfc94a](https://github.com/gufo-org/gufo/commit/3dfc94af547e513042f8b43c8ca91add93f6082c))
* **ci:** retry GitHub gateway errors while waiting for Devlab artifacts ([#1900](https://github.com/gufo-org/gufo/issues/1900)) ([e86c335](https://github.com/gufo-org/gufo/commit/e86c335de47da652cf27cca6167c149df5fb1d1a))
* **cli:** draft from a GGUF's built-in MTP block when --mtp-model is omitted ([#1853](https://github.com/gufo-org/gufo/issues/1853)) ([822d61d](https://github.com/gufo-org/gufo/commit/822d61daaf22c51bbaa84736a99f3ddc9b80c15e))
* **cli:** print the serve banner after parsing options ([#1891](https://github.com/gufo-org/gufo/issues/1891)) ([4644a46](https://github.com/gufo-org/gufo/commit/4644a46c4a47b3709d4ffddb17b620a4780f1520))
* **cli:** use transcription audio limits for live input ([#1890](https://github.com/gufo-org/gufo/issues/1890)) ([6dbd431](https://github.com/gufo-org/gufo/commit/6dbd4313ec2165ffe8d5f315173c49750a371fbe))
* **ext:** exclude closed prompt blocks from the reasoning budget ([#1876](https://github.com/gufo-org/gufo/issues/1876)) ([960018b](https://github.com/gufo-org/gufo/commit/960018b88aff3a623cda9320df2151bfd6969aeb))
* **ext:** reject install destinations inside the source directory ([#1888](https://github.com/gufo-org/gufo/issues/1888)) ([4b33242](https://github.com/gufo-org/gufo/commit/4b332422ab1db69a676e4f75c02272e301f24cd6))
* **hipblaslt:** serialize matmul enqueue per instance to stop concurrent dispatch aborts ([#1899](https://github.com/gufo-org/gufo/issues/1899)) ([4d83997](https://github.com/gufo-org/gufo/commit/4d83997a667b3e527eb481fa146de97ec96d4137))
* **hip:** guard hipBLASLt plan state across threads and refuse unsafe dispatches ([#1865](https://github.com/gufo-org/gufo/issues/1865)) ([6b73681](https://github.com/gufo-org/gufo/commit/6b7368116c9c51783312a83faaa42fbc177e5807))
* **hip:** report the slot, call and HIP error when weight upload staging fails ([#1844](https://github.com/gufo-org/gufo/issues/1844)) ([324bd70](https://github.com/gufo-org/gufo/commit/324bd708088e3cd371aa7570e64a2fad8f0108dc))
* **http:** answer /health when every connection lane is busy ([#1791](https://github.com/gufo-org/gufo/issues/1791)) ([d2ae6f4](https://github.com/gufo-org/gufo/commit/d2ae6f47fe18e0a41b8af6cf9a50ae1bf5e5ef08))
* **inkling2:** prepare the next loop message after generic expert routing ([#1534](https://github.com/gufo-org/gufo/issues/1534)) ([7c576ce](https://github.com/gufo-org/gufo/commit/7c576ce3345637d1d67e1e595d8e46bcf0ce90d8))
* **loom:** decode without the package's drafter under --speculative off ([#1907](https://github.com/gufo-org/gufo/issues/1907)) ([8506257](https://github.com/gufo-org/gufo/commit/8506257ac2ef0e5a409fe9d2e0d3e8d968619ed3))
* **loom:** report each decode epoch's width in the execution plan ([#1904](https://github.com/gufo-org/gufo/issues/1904)) ([ec93bba](https://github.com/gufo-org/gufo/commit/ec93bbad7563756e512cc3f018c0cf39265eabdc))
* **loom:** serve a card's first preset when it has no chat preset ([#1906](https://github.com/gufo-org/gufo/issues/1906)) ([502d0ed](https://github.com/gufo-org/gufo/commit/502d0ed1e4d49057063a446c364c40cb95c62ed2))
* **mem:** honor the full host reserve range in page budgeting ([#1894](https://github.com/gufo-org/gufo/issues/1894)) ([e4a0c44](https://github.com/gufo-org/gufo/commit/e4a0c4417c66198ac61156374bf4c33229020d43))
* **mem:** stop state page reclaim while the evicted page cache is read back ([#1363](https://github.com/gufo-org/gufo/issues/1363)) ([e771d31](https://github.com/gufo-org/gufo/commit/e771d31e9f2bb1dad0a49866b9a92f01cad6a115))
* **model:** reuse Hugging Face cache blobs that are symlinks ([#1908](https://github.com/gufo-org/gufo/issues/1908)) ([ae4e23d](https://github.com/gufo-org/gufo/commit/ae4e23d5e5dadce83ddfeb2620576b9dc556211c))
* **models:** preserve exact model lockfile byte counts ([#1880](https://github.com/gufo-org/gufo/issues/1880)) ([ef97b64](https://github.com/gufo-org/gufo/commit/ef97b645487fbc5cdf8bf9702c2252c3063ac13e))
* **models:** stage hub cache reuse before replacing partial downloads ([#1883](https://github.com/gufo-org/gufo/issues/1883)) ([4dd24dd](https://github.com/gufo-org/gufo/commit/4dd24ddfbf9ad6f24bc7b5de52b1b896fab5a717))
* **qwen3-tts:** fall back to the NPU code predictor and find the last-level cache by level ([#1830](https://github.com/gufo-org/gufo/issues/1830)) ([a582fc3](https://github.com/gufo-org/gufo/commit/a582fc3352c5e2b78649dad003cc75d3aa53623b))
* **qwen3-tts:** keep streamed and buffered NPU audio identical ([#1799](https://github.com/gufo-org/gufo/issues/1799)) ([0988a93](https://github.com/gufo-org/gufo/commit/0988a9302f14f44a9fbc11904f423c89a3e3e265))
* **qwen4exp:** keep short prefill passes on the BF16 residual and paired expert routes ([#1863](https://github.com/gufo-org/gufo/issues/1863)) ([ab94720](https://github.com/gufo-org/gufo/commit/ab94720032c86fa24c7ea206e76af4e39d12b813))
* **qwen4exp:** let DFlash2 draft over a format-state head and a BF16 token embedding ([#1911](https://github.com/gufo-org/gufo/issues/1911)) ([cfb66a5](https://github.com/gufo-org/gufo/commit/cfb66a5b9ad44b9b192b0ab1433833c8ab104e21))
* **qwen4exp:** observe w=0 DFlash2 cycles in long-run rate estimator ([#1836](https://github.com/gufo-org/gufo/issues/1836)) ([3029c6a](https://github.com/gufo-org/gufo/commit/3029c6a5d7d6bcbcc84486d7407de58ebb6d5a05))
* **qwen4exp:** support Q6_K routed gate/up experts and re-encode Q6_K PLE projections ([#1822](https://github.com/gufo-org/gufo/issues/1822)) ([3224d00](https://github.com/gufo-org/gufo/commit/3224d0066c544ec1e9c0605f15f6998fc9e6d2e6))
* **qwen:** accept inert Sequence-wrapped byte level pipelines ([#1777](https://github.com/gufo-org/gufo/issues/1777)) ([e070b88](https://github.com/gufo-org/gufo/commit/e070b88404f50b8882fdec93f314f320fa7e2e0d))
* **qwen:** count exact KV rows in snapshot payload and page-rounded KV in the FP16 accounting test ([#1941](https://github.com/gufo-org/gufo/issues/1941)) ([dd528b0](https://github.com/gufo-org/gufo/commit/dd528b021fda1c1db3f4f8b5514b0a9f7bd7dd8b))
* **qwen:** include hip_runtime.h in rope.hpp under __HIPCC__ ([#1823](https://github.com/gufo-org/gufo/issues/1823)) ([f7080a6](https://github.com/gufo-org/gufo/commit/f7080a6e9c71d484529c3bc7482c5db57619dc50))
* **qwen:** mark historical tool and argument names as message content ([#1881](https://github.com/gufo-org/gufo/issues/1881)) ([d5275b6](https://github.com/gufo-org/gufo/commit/d5275b677100a147f75e73bc8160c23542a8e813))
* **qwen:** reject a null FP32 attention context ([#1916](https://github.com/gufo-org/gufo/issues/1916)) ([809a769](https://github.com/gufo-org/gufo/commit/809a7696032b313559e7b9f0df94a0afe9b12871))
* **qwen:** undef the attention host-device macro after its use ([#1948](https://github.com/gufo-org/gufo/issues/1948)) ([aae29a6](https://github.com/gufo-org/gufo/commit/aae29a6897c3007a80af6c13c7eafae9407de4f9))
* **schema:** preserve long raw string delimiter matches ([#1882](https://github.com/gufo-org/gufo/issues/1882)) ([975615e](https://github.com/gufo-org/gufo/commit/975615e462299ba2e53d02a22fe9bd10b42ec520))
* **serve:** export the fitted queue cap over an empty setting ([#1893](https://github.com/gufo-org/gufo/issues/1893)) ([16f1001](https://github.com/gufo-org/gufo/commit/16f10016e66f9bd7d4453cae9b231257f09a3bcb))
* **server:** allow the headers a CORS preflight requests ([#1837](https://github.com/gufo-org/gufo/issues/1837)) ([6a261ef](https://github.com/gufo-org/gufo/commit/6a261efba1805ad34c4973d9af2ef4dea0e248f9))
* **serve:** saturate unrepresentable request deadlines ([#1889](https://github.com/gufo-org/gufo/issues/1889)) ([00ccff1](https://github.com/gufo-org/gufo/commit/00ccff1baf5b341b86d1e26bd3ad2a75cd7f53cb))
* **serve:** stream a run of client envelopes as the final content keeps it ([#1838](https://github.com/gufo-org/gufo/issues/1838)) ([41ef866](https://github.com/gufo-org/gufo/commit/41ef866224737e9a789c1e3652371aff2fbe5ff9))
* **serve:** write keyframe provenance into a video job's parameters.json ([#1944](https://github.com/gufo-org/gufo/issues/1944)) ([922edcb](https://github.com/gufo-org/gufo/commit/922edcbe626b64845190b3627370b0c13a9c2f2b))
* **test:** explicit size casts in the routed WMMA ops test ([#1845](https://github.com/gufo-org/gufo/issues/1845)) ([f9605eb](https://github.com/gufo-org/gufo/commit/f9605eb32b44bc86483b48246e831def6e319d4a))
* **windows:** name NPU dispatch libraries .dll and give them version info ([#1811](https://github.com/gufo-org/gufo/issues/1811)) ([092fe31](https://github.com/gufo-org/gufo/commit/092fe317a0b393202c16afd39fa6b45899e91f3a))


### Performance

* **cache:** charge each disk catalog bucket once for its reference array ([#1929](https://github.com/gufo-org/gufo/issues/1929)) ([1ba2a43](https://github.com/gufo-org/gufo/commit/1ba2a4392d0373b72df5396087ffe16d58f47069))
* **cache:** keep disk catalog references in a sorted vector per bucket ([#1840](https://github.com/gufo-org/gufo/issues/1840)) ([12ae619](https://github.com/gufo-org/gufo/commit/12ae619f2e8124186de50e4b41a38f9dbad2eb07))
* **cache:** list the disk cache once at startup and sweep only its orphans ([#1934](https://github.com/gufo-org/gufo/issues/1934)) ([196e745](https://github.com/gufo-org/gufo/commit/196e7457969c0e47bba7493029383f24c1011623))
* **cache:** reuse catalog entry positions when flushing use history ([#1886](https://github.com/gufo-org/gufo/issues/1886)) ([0d7d0a2](https://github.com/gufo-org/gufo/commit/0d7d0a26f8006f3774df4ac4b076797420b46c41))
* **constraint:** repair and extend speculative drafts with grammar forced prefixes ([#1780](https://github.com/gufo-org/gufo/issues/1780)) ([4962aa7](https://github.com/gufo-org/gufo/commit/4962aa709186a82ccdd8aa76ab332813215a5a7c))
* **npu:** allocate BfpGemm staging buffers on first use ([#1800](https://github.com/gufo-org/gufo/issues/1800)) ([4b577b5](https://github.com/gufo-org/gufo/commit/4b577b51016258cea160cd774199c3b66b142bd8))
* **npu:** share BfpGemm's output cache sync between workers ([#1793](https://github.com/gufo-org/gufo/issues/1793)) ([87b8240](https://github.com/gufo-org/gufo/commit/87b8240de50532bf33a0a5b7a69ab1055b111bce))
* **qwen3-asr:** add continuous batching and live transcription ([#1812](https://github.com/gufo-org/gufo/issues/1812)) ([2e9c599](https://github.com/gufo-org/gufo/commit/2e9c59913856717a479e038c127762e39e6256e4))
* **qwen3-tts:** add continuous batched talker and code predictor inference ([#1808](https://github.com/gufo-org/gufo/issues/1808)) ([87f19ad](https://github.com/gufo-org/gufo/commit/87f19ad18041429b8683650342e15fc5228e2924))
* **qwen3-tts:** cut the NPU speech decoder's CPU time ([#1806](https://github.com/gufo-org/gufo/issues/1806)) ([9b0ad45](https://github.com/gufo-org/gufo/commit/9b0ad4568c91e92a0c21ac8cdfd641044fdc4b11))
* **qwen3-tts:** fuse SwiGLU GEMV, shuffle-reduce attention max, and incremental causal conv ([#1794](https://github.com/gufo-org/gufo/issues/1794)) ([4c7f0bb](https://github.com/gufo-org/gufo/commit/4c7f0bba9d359489b56b66f2bc63aea6ed1a7e88))
* **qwen3-tts:** precompute predictor projections and capture HIP decode graphs ([#1783](https://github.com/gufo-org/gufo/issues/1783)) ([23061fc](https://github.com/gufo-org/gufo/commit/23061fc63ddb83f413d59e61ce6d4effe3ce762d))
* **qwen3-tts:** run the NPU code predictor on four CPU threads ([#1807](https://github.com/gufo-org/gufo/issues/1807)) ([3c0eaf8](https://github.com/gufo-org/gufo/commit/3c0eaf80ba17e221bbc3d6da15187db7518c1807))
* **qwen4exp:** add cooperative 4 KB LDS fast path for wide F16 SmallGemm ([#1937](https://github.com/gufo-org/gufo/issues/1937)) ([bfcd8e8](https://github.com/gufo-org/gufo/commit/bfcd8e8cb1e627d13559f6f27b2fc868cd7fd358))
* **qwen4exp:** overlap GDN with Z, batch DFlash2 context GEMV and map wide prefill scratch per width ([#1928](https://github.com/gufo-org/gufo/issues/1928)) ([4ec24c6](https://github.com/gufo-org/gufo/commit/4ec24c6796cb61dfcfe557e50931180da904d1cc))
* **qwen4exp:** speed up Qwen4-35B-A3B prefill and decode without changing outputs ([#1829](https://github.com/gufo-org/gufo/issues/1829)) ([f17da81](https://github.com/gufo-org/gufo/commit/f17da810ca5ac36762f279f539a29af2f2335775))
* **qwen4exp:** stop graph instantiation from slowing later eager launches ([#1935](https://github.com/gufo-org/gufo/issues/1935)) ([7172d59](https://github.com/gufo-org/gufo/commit/7172d5971a0c8d9135d9ded8bb68c50f2720e34f))
* **qwen4exp:** verify grammar-forced tokens in one pass without a drafter ([#1855](https://github.com/gufo-org/gufo/issues/1855)) ([743e0ff](https://github.com/gufo-org/gufo/commit/743e0ffb76c8e21946c83c53fb53a320c405980e))
* **qwen4:** extend a request's MTP draft table by the scripts it writes ([#1872](https://github.com/gufo-org/gufo/issues/1872)) ([50cfab7](https://github.com/gufo-org/gufo/commit/50cfab70cd5d18af79e9a960c49fb5db1910d19a))
* **qwen:** decode and verification attention on the matrix cores ([#1912](https://github.com/gufo-org/gufo/issues/1912)) ([8091a54](https://github.com/gufo-org/gufo/commit/8091a548d3c8c0193d75436e08845cfcf36fb8cf))
* **qwen:** defer quote tracking between tool calls ([#1885](https://github.com/gufo-org/gufo/issues/1885)) ([5d8332c](https://github.com/gufo-org/gufo/commit/5d8332cea28fb3bd0f857d143dd080dd8e214056))
* **qwen:** measure the DFlash2 sampled priors at the default sampling ([#1833](https://github.com/gufo-org/gufo/issues/1833)) ([36c7dcc](https://github.com/gufo-org/gufo/commit/36c7dcc231fb20af568bfa9be69df669dd222be0))
* **sched:** prefill the shortest remaining prompt first, with aging ([#1861](https://github.com/gufo-org/gufo/issues/1861)) ([b20096f](https://github.com/gufo-org/gufo/commit/b20096f4020940c18e29003ef512b703e2d672b5))
* **speculative:** index closed reasoning blocks for sampled prompt lookup ([#1814](https://github.com/gufo-org/gufo/issues/1814)) ([f21082a](https://github.com/gufo-org/gufo/commit/f21082a92fdfc20c1ea9b59c050ae43e9cfbe8a0))
* **stream:** reuse the content hold across a continued fence ([#1884](https://github.com/gufo-org/gufo/issues/1884)) ([2b3f033](https://github.com/gufo-org/gufo/commit/2b3f03325405f6350e06b5cbe316cae914d0e388))


### Documentation

* **agents:** add a PR review skill with per-category checklists ([#1803](https://github.com/gufo-org/gufo/issues/1803)) ([5687f71](https://github.com/gufo-org/gufo/commit/5687f71f1bc98194b1db86556b9549eff5055fde))
* **agents:** add a scope gate and fork-PR handling to the review skill ([#1805](https://github.com/gufo-org/gufo/issues/1805)) ([80c3804](https://github.com/gufo-org/gufo/commit/80c3804d2346a872504efffb530ec4f7150ddf16))
* **agents:** add request-grouping review lessons from [#1776](https://github.com/gufo-org/gufo/issues/1776) ([#1815](https://github.com/gufo-org/gufo/issues/1815)) ([3f66165](https://github.com/gufo-org/gufo/commit/3f6616542ccede1a2c14a2a08168e899c9f03467))
* **agents:** apply review-pr skill fixes from three test reviews ([#1809](https://github.com/gufo-org/gufo/issues/1809)) ([c0234f6](https://github.com/gufo-org/gufo/commit/c0234f6608c2563b0b942be493d35bc8eaa8583a))
* document installing Gufo from the AUR ([#1868](https://github.com/gufo-org/gufo/issues/1868)) ([acd073a](https://github.com/gufo-org/gufo/commit/acd073ad7ee4d86ecca5af68b025405a2bfd3387))
* **gguf:** describe tensor-based quantization labels ([#1879](https://github.com/gufo-org/gufo/issues/1879)) ([6366697](https://github.com/gufo-org/gufo/commit/6366697dcb31e2dc662ca9dd2bb07052f35b7768))


### Code Refactoring

* **qwen:** derive the WMMA attention scale from head_dim ([#1921](https://github.com/gufo-org/gufo/issues/1921)) ([841b491](https://github.com/gufo-org/gufo/commit/841b491c6ece5dfb367be945a24309d5d987888c))
* **qwen:** table-drive the accelerated attention shape policy ([#1946](https://github.com/gufo-org/gufo/issues/1946)) ([d3765fa](https://github.com/gufo-org/gufo/commit/d3765fac6be4265c5795cac9fbc0044e0670dcaa))
* **qwen:** take the batched attention scale from AttentionScale ([#1949](https://github.com/gufo-org/gufo/issues/1949)) ([7b3eb3b](https://github.com/gufo-org/gufo/commit/7b3eb3bc60d346344826d91621da81a7a8a3a01f))

## [0.41.0](https://github.com/gufo-org/gufo/compare/v0.40.0...v0.41.0) (2026-12-08)


### ⚠ BREAKING CHANGES

* **models:** remove DeepSeek V4 Flash ([#1715](https://github.com/gufo-org/gufo/issues/1715))

### Features

* **cache:** add --cache-ram-reserve-bytes to leave a fixed RAM reserve ([#1736](https://github.com/gufo-org/gufo/issues/1736)) ([5ad594b](https://github.com/gufo-org/gufo/commit/5ad594ba0202f0c822ede2deb8cf32b773c67c94))
* **cache:** add DiskStore removal observer and raise manifest limits ([#1560](https://github.com/gufo-org/gufo/issues/1560)) ([8e9b297](https://github.com/gufo-org/gufo/commit/8e9b297cdc0b1815758919454f6216e9532fe10e))
* **deepseek41flash:** add DeepSeek V4.1 Flash ([#1640](https://github.com/gufo-org/gufo/issues/1640)) ([81e7031](https://github.com/gufo-org/gufo/commit/81e70319c74f6860e095d3d80687e845d6308b56))
* **model:** add gufo model clean and opt-in cleanup in model sync ([#1788](https://github.com/gufo-org/gufo/issues/1788)) ([57e2812](https://github.com/gufo-org/gufo/commit/57e28120ebf918746dc7edc30de6f0bfe7081d25))
* **prof:** report per-stage union and exclusive GPU time ([#1760](https://github.com/gufo-org/gufo/issues/1760)) ([3500cdb](https://github.com/gufo-org/gufo/commit/3500cdb5f124b93d94d3e8f6ea93afe4d136bcc1))
* **qwen38-flash-next:** add Stages lifecycle and output reduction hooks ([#1561](https://github.com/gufo-org/gufo/issues/1561)) ([b06368a](https://github.com/gufo-org/gufo/commit/b06368afcc2b937d5d5a88474b3c4b98d80b062b))
* **qwen4-35b-a3b:** add the UD-Q8_K_XL model with F16 projection routes ([#1679](https://github.com/gufo-org/gufo/issues/1679)) ([9594b1c](https://github.com/gufo-org/gufo/commit/9594b1cc818782fd72ece29d36990a4bae60f6e2))
* **qwen4-35b-a3b:** install the DFlash2 GGUF from gufo-org and Qwen's updated MTP weights ([#1755](https://github.com/gufo-org/gufo/issues/1755)) ([112e3e8](https://github.com/gufo-org/gufo/commit/112e3e87e620f0131d31c6538cbf8b550e067e46))
* **qwen4-35b-a3b:** run RadixArk's DFlash2 drafter ([#1660](https://github.com/gufo-org/gufo/issues/1660)) ([720a2b2](https://github.com/gufo-org/gufo/commit/720a2b2d9e6900a2efd6111618d308ee7380dac3))
* **serve:** export runner queue wait for ASR and embedding requests ([#1729](https://github.com/gufo-org/gufo/issues/1729)) ([06cdee5](https://github.com/gufo-org/gufo/commit/06cdee563ed8b44b191b342e190dbe773e4a762d))
* **server:** answer requests with a missing or empty model under the primary name ([#1727](https://github.com/gufo-org/gufo/issues/1727)) ([c9edbdc](https://github.com/gufo-org/gufo/commit/c9edbdc21fbf68b3a42bd4b9b93af95d3fbf4df5))
* **serve:** take the client address from X-Forwarded-For behind a local proxy ([#1735](https://github.com/gufo-org/gufo/issues/1735)) ([32d880d](https://github.com/gufo-org/gufo/commit/32d880da2ca75d34a124ccfb5bc4193b140b9069))
* **tools:** add a serving benchmark for decoding beside cold prefills ([#1633](https://github.com/gufo-org/gufo/issues/1633)) ([a394924](https://github.com/gufo-org/gufo/commit/a394924f7d14414190d908f00752589c8e228219))


### Bug Fixes

* **audio:** preserve recorded audio when clear fails ([#1752](https://github.com/gufo-org/gufo/issues/1752)) ([c74c9b0](https://github.com/gufo-org/gufo/commit/c74c9b0821b188cd90cf970ab21d44dfcb1b5a58))
* **bench:** accept null optional cache usage fields ([#1740](https://github.com/gufo-org/gufo/issues/1740)) ([282bcda](https://github.com/gufo-org/gufo/commit/282bcda3a2fa79ff701885c70a233a55c2521a21))
* **bench:** reject nonpositive prompt suite limits ([#1665](https://github.com/gufo-org/gufo/issues/1665)) ([5fcf095](https://github.com/gufo-org/gufo/commit/5fcf09593a5b8cc9e74f8f238c0ce4b2446e919e))
* **bench:** run one-sided workloads for runner providers ([#1684](https://github.com/gufo-org/gufo/issues/1684)) ([8e0a4e7](https://github.com/gufo-org/gufo/commit/8e0a4e7334205f7c8664f4b6f5ab21582ce1f800))
* **bench:** surface truncated overhead responses ([#1744](https://github.com/gufo-org/gufo/issues/1744)) ([5441554](https://github.com/gufo-org/gufo/commit/5441554f7f1cf6e6a48adfb12dbd7cd5366f7aa4))
* **bench:** wait for final HTTP responses ([#1667](https://github.com/gufo-org/gufo/issues/1667)) ([18395de](https://github.com/gufo-org/gufo/commit/18395dee75ba6a6e53115a0ff9f275ab0c3991eb))
* **build:** configure tests for any extension selection ([#1629](https://github.com/gufo-org/gufo/issues/1629)) ([81985d0](https://github.com/gufo-org/gufo/commit/81985d0a28674780b9d88094a7ebdef2296a61af))
* **cache:** keep the live frontier across image turns after a re-tokenized answer ([#1610](https://github.com/gufo-org/gufo/issues/1610)) ([b7e104b](https://github.com/gufo-org/gufo/commit/b7e104b70f20a640b4c3c53336448a3b305ecf76))
* **cache:** match image identity at the reused length of a live frontier ([#1726](https://github.com/gufo-org/gufo/issues/1726)) ([9dd5a06](https://github.com/gufo-org/gufo/commit/9dd5a0685c93c1d87d3e1e2c739424d5553d69b9))
* **cache:** preserve reserve faults across capacity declines ([#1662](https://github.com/gufo-org/gufo/issues/1662)) ([791a164](https://github.com/gufo-org/gufo/commit/791a16473a38998bd51394b8343f78be9a36ebc0))
* **ci:** rank general speedups above narrow ones in release summaries ([#1768](https://github.com/gufo-org/gufo/issues/1768)) ([a2af85c](https://github.com/gufo-org/gufo/commit/a2af85cff93ec3c8452553d737f402e0f1ef4fec))
* **ci:** run manual release summaries from the default branch ([#1766](https://github.com/gufo-org/gufo/issues/1766)) ([c0826ff](https://github.com/gufo-org/gufo/commit/c0826ffcdc07e110cf618d0f0df0731af3b58d4a))
* **cli:** add --context to prompt and chat ([#1690](https://github.com/gufo-org/gufo/issues/1690)) ([621511f](https://github.com/gufo-org/gufo/commit/621511f7e6d90f484add05e00c16e368f00948ff))
* **cli:** explain the embedded Qwen4 MTP model path ([#1637](https://github.com/gufo-org/gufo/issues/1637)) ([be4e65d](https://github.com/gufo-org/gufo/commit/be4e65ddb87df4bdbdca661359494df29b6d260e))
* **cli:** recognize UTF-8 locale codeset spellings ([#1753](https://github.com/gufo-org/gufo/issues/1753)) ([6baadd4](https://github.com/gufo-org/gufo/commit/6baadd4d3e23ac9a924b6e7bf01052c766fc853f))
* **cli:** reject out-of-range PORT values ([#1738](https://github.com/gufo-org/gufo/issues/1738)) ([f6a9a58](https://github.com/gufo-org/gufo/commit/f6a9a58a0c5638bef8b1d5ca5f3548d6b28347a1))
* **cli:** retain image inputs for runner prompt and chat ([#1639](https://github.com/gufo-org/gufo/issues/1639)) ([816c2f8](https://github.com/gufo-org/gufo/commit/816c2f8a698f787b4bbdb8d928add81c500f1dc9))
* **cli:** use parsed output modes for banner suppression ([#1748](https://github.com/gufo-org/gufo/issues/1748)) ([f1151d7](https://github.com/gufo-org/gufo/commit/f1151d7a2cffe221a3313c6a8fbad8ec38572f2d))
* **diagnostics:** report the build's revision and compiler ([#1630](https://github.com/gufo-org/gufo/issues/1630)) ([6e9e3d7](https://github.com/gufo-org/gufo/commit/6e9e3d7cc8142569b3e79553f2d120e2362d4e1d))
* **ds41:** correct the GGUF Q8_1 block size ([#1747](https://github.com/gufo-org/gufo/issues/1747)) ([5bf9661](https://github.com/gufo-org/gufo/commit/5bf9661ee7e1b61071d56b4e7593747e284ac4c8))
* **extensions:** honor CMake build parallelism settings ([#1653](https://github.com/gufo-org/gufo/issues/1653)) ([06e16da](https://github.com/gufo-org/gufo/commit/06e16dae4e5cd7927105663b5b2284a7d3382af1))
* **ext:** validate the name of cached registry manifests ([#1741](https://github.com/gufo-org/gufo/issues/1741)) ([48afc4d](https://github.com/gufo-org/gufo/commit/48afc4d201d4abf0ec15b78e24199a393664057b))
* **ext:** warn when an installed registry release is no longer listed ([#1636](https://github.com/gufo-org/gufo/issues/1636)) ([ac281af](https://github.com/gufo-org/gufo/commit/ac281af02cac326537317d260558b4f4e734974e))
* **inkling2:** take the batched path for Q8_0 sink and convolution projections ([#1618](https://github.com/gufo-org/gufo/issues/1618)) ([f51d1c4](https://github.com/gufo-org/gufo/commit/f51d1c488d97d271a2ebe01c5d5614394822a64a))
* **json:** account for every exponent digit when rescaling ([#1683](https://github.com/gufo-org/gufo/issues/1683)) ([8b57817](https://github.com/gufo-org/gufo/commit/8b57817a2363cc789f8296a431904f8d0e4e2480))
* **loom:** rebuild the Loom runtime from an empty tree after an hrx-system bump ([#1675](https://github.com/gufo-org/gufo/issues/1675)) ([180c6ac](https://github.com/gufo-org/gufo/commit/180c6ac768c67864f01a1291fca42ae7ca866276))
* **mem:** preserve page headroom in state declarations ([#1661](https://github.com/gufo-org/gufo/issues/1661)) ([b3f3817](https://github.com/gufo-org/gufo/commit/b3f3817221e9d666ae57b41a9bb0c65d124dd812))
* **mem:** size shared state claims in pages ([#1668](https://github.com/gufo-org/gufo/issues/1668)) ([c4724bf](https://github.com/gufo-org/gufo/commit/c4724bfc40c97997331723f97366e17adf609d8f))
* **qwen4exp:** compute rope sine and cosine without a lane-divergent branch ([#1763](https://github.com/gufo-org/gufo/issues/1763)) ([e6b6296](https://github.com/gufo-org/gufo/commit/e6b6296516c6d92800c0e398ca5a57a111b120f2))
* **qwen4exp:** keep expert counts fresh so routing-map blanking cannot overflow ([#1770](https://github.com/gufo-org/gufo/issues/1770)) ([dd3f410](https://github.com/gufo-org/gufo/commit/dd3f4101c828b34693b80c497e98e1237b02d0f7))
* **qwen4exp:** reuse trunk GgufReader when MTP block lives in model_path ([#1717](https://github.com/gufo-org/gufo/issues/1717)) ([22c0fe9](https://github.com/gufo-org/gufo/commit/22c0fe92b3d247dddacfbcbaf6583c9a5ac879c0))
* **qwen:** preserve Qwen4 tool image order ([#1742](https://github.com/gufo-org/gufo/issues/1742)) ([593e880](https://github.com/gufo-org/gufo/commit/593e88047ded3ec2aae4f19bfcb2d86b9f9d9055))
* **qwen:** recognize ggml-org Qwen4-35B-A3B chat template hash ([#1648](https://github.com/gufo-org/gufo/issues/1648)) ([bf79d71](https://github.com/gufo-org/gufo/commit/bf79d7141767a2722f0e429d487e0784806f9d23))
* **qwen:** release mapped GGUF pages after qwen4exp and vision uploads ([#1657](https://github.com/gufo-org/gufo/issues/1657)) ([8300705](https://github.com/gufo-org/gufo/commit/83007059684edbd5c48b848d97078433041998ce))
* **sampling:** enforce the size limit on the response schema ([#1663](https://github.com/gufo-org/gufo/issues/1663)) ([616aaff](https://github.com/gufo-org/gufo/commit/616aafff9f1a7f34e5614e7b950dbad840685812))
* **serve:** avoid overflow in pending request limits ([#1682](https://github.com/gufo-org/gufo/issues/1682)) ([ea6831f](https://github.com/gufo-org/gufo/commit/ea6831f070b5b09cfe1201d83ccff4a6a24d8be2))
* **serve:** credit continued live frontier in shared state reservation ([#1716](https://github.com/gufo-org/gufo/issues/1716)) ([4025d25](https://github.com/gufo-org/gufo/commit/4025d25af3821da14a7ee30f8cb08bb80fbb1a25))
* **serve:** hold call markup in a span that only a piece's last bytes close ([#1584](https://github.com/gufo-org/gufo/issues/1584)) ([d2e86f7](https://github.com/gufo-org/gufo/commit/d2e86f7316c709103db43662f1c303df38c48c44))
* **serve:** parse a tool call glued to a closing code fence ([#1687](https://github.com/gufo-org/gufo/issues/1687)) ([6ab20e2](https://github.com/gufo-org/gufo/commit/6ab20e24c4b7fa034d88fc258f786e8a0cc4df61))
* **serve:** retain HTTP cancellation state for scheduled work ([#1666](https://github.com/gufo-org/gufo/issues/1666)) ([e625972](https://github.com/gufo-org/gufo/commit/e62597223788c762fc1baa467d24f3934d0268f5))
* **serve:** stream later reasoning after tool calls ([#1664](https://github.com/gufo-org/gufo/issues/1664)) ([2cee50f](https://github.com/gufo-org/gufo/commit/2cee50f08579b1db397734c3108956ed75ebc22b))
* **tools:** read the shared qwen4exp engine's output in speculative-corpus ([#1733](https://github.com/gufo-org/gufo/issues/1733)) ([093d914](https://github.com/gufo-org/gufo/commit/093d914f73afa1b5d7d92862ad17c99d68527188))


### Performance

* **cache:** encode streamed manifests after checksums resolve ([#1746](https://github.com/gufo-org/gufo/issues/1746)) ([5a50f0c](https://github.com/gufo-org/gufo/commit/5a50f0c8ce9f417a43b280b01c084feaaab4aa5d))
* **gguf:** move descriptors when merging split models ([#1743](https://github.com/gufo-org/gufo/issues/1743)) ([40b3614](https://github.com/gufo-org/gufo/commit/40b36143f2f4aa9cecb1b008c916c3c73bd294d6))
* **json:** reuse bounded buffers for duplicate-key checks ([#1749](https://github.com/gufo-org/gufo/issues/1749)) ([133791f](https://github.com/gufo-org/gufo/commit/133791f3200ef757898d538ed8111100e1b1eb5c))
* **json:** reuse validated string regex tables during schema compila… ([#1751](https://github.com/gufo-org/gufo/issues/1751)) ([2d4fe2e](https://github.com/gufo-org/gufo/commit/2d4fe2ea6de5bb7a284b6903988e433fa795915c))
* **json:** skip exact regex searches for fixed-length suffixes ([#1739](https://github.com/gufo-org/gufo/issues/1739)) ([cc7ef78](https://github.com/gufo-org/gufo/commit/cc7ef782f0cc1f86c4058659db9fc66061fa2750))
* **json:** speed up bounded regex length checks and compilation ([#1685](https://github.com/gufo-org/gufo/issues/1685)) ([5daf52f](https://github.com/gufo-org/gufo/commit/5daf52f526dd56010519cca5e4d68c00e68d46a6))
* **qwen3-tts:** use progressive streaming chunk ramp for lower TTFA and zero playout underrun ([#1782](https://github.com/gufo-org/gufo/issues/1782)) ([dd84137](https://github.com/gufo-org/gufo/commit/dd8413768872c51ef44ea0a58412c0219bd96b2f))
* **qwen38-flash-next:** read n-gram rows through the OS cache ([#1671](https://github.com/gufo-org/gufo/issues/1671)) ([d247f37](https://github.com/gufo-org/gufo/commit/d247f3738cac633bca62482a075415c1d44a982a))
* **qwen38-flash-next:** splice the prompt list's next entry into copied answer lines ([#1655](https://github.com/gufo-org/gufo/issues/1655)) ([db771ac](https://github.com/gufo-org/gufo/commit/db771acea2aa906fd10f768d802781cb272732ea))
* **qwen4-35b-a3b:** keep the wide prefill residual as BF16 and trim DFlash2 prompt injection ([#1754](https://github.com/gufo-org/gufo/issues/1754)) ([f82d3ca](https://github.com/gufo-org/gufo/commit/f82d3ca5b2e66a453d20d65c65838bf16c7fd40e))
* **qwen4-35b-a3b:** re-encode BF16 HC mixers as Q8_0 ([#1631](https://github.com/gufo-org/gufo/issues/1631)) ([e9e1da3](https://github.com/gufo-org/gufo/commit/e9e1da35c300315e75de2ecfaffbc46350f7bfb2))
* **qwen4exp:** capture Dflash2::Propose() in a HIP graph ([#1787](https://github.com/gufo-org/gufo/issues/1787)) ([6263634](https://github.com/gufo-org/gufo/commit/626363487f5ea01633233bda319973f225e85d40))
* **qwen4exp:** optimize prefill HcCombine register/LDS usage and routed F16 MoE prefetch ([#1688](https://github.com/gufo-org/gufo/issues/1688)) ([a731a5f](https://github.com/gufo-org/gufo/commit/a731a5fab4ef99bfe76acec38eced2871d31b787))
* **qwen4exp:** route BF16 PLE projections through chunk-invariant DenseBf16Gemm ([#1674](https://github.com/gufo-org/gufo/issues/1674)) ([e1356c2](https://github.com/gufo-org/gufo/commit/e1356c279114838d729db3fc939a028927d0334c))
* **qwen4exp:** share one DFlash2 drafter pass between sampled sessions ([#1775](https://github.com/gufo-org/gufo/issues/1775)) ([8702d35](https://github.com/gufo-org/gufo/commit/8702d350c32b05cb94008d5da64a7ec35c6bcf51))
* **qwen4exp:** size GEMM raster groups by weight bytes ([#1759](https://github.com/gufo-org/gufo/issues/1759)) ([9895235](https://github.com/gufo-org/gufo/commit/98952352240f07653f4602d98a3f0feaddb3130d))
* **qwen4exp:** size the fused mixer's register sets to its geometry ([#1705](https://github.com/gufo-org/gufo/issues/1705)) ([9ab4568](https://github.com/gufo-org/gufo/commit/9ab4568c5f8e1c8ce8698551c45b0f302e8a5d2c))
* **qwen4exp:** speed up Qwen4 35B-A3B decode with native Q6_K experts and fewer launches ([#1712](https://github.com/gufo-org/gufo/issues/1712)) ([7e35ffe](https://github.com/gufo-org/gufo/commit/7e35ffe541cd455e0d3f3b898d31077152cb23c0))
* **qwen4:** project mixed MTP head batches by the head each row chose ([#1694](https://github.com/gufo-org/gufo/issues/1694)) ([9673b73](https://github.com/gufo-org/gufo/commit/9673b7365bc95c13aa33d38cd4cd811479215dfa))
* **qwen4:** read two Q6_K head rows per wave past one input ([#1696](https://github.com/gufo-org/gufo/issues/1696)) ([a8d67cd](https://github.com/gufo-org/gufo/commit/a8d67cd1e19bcbc3cdafd4e5904d6561d57c533d))
* **qwen4:** route Q5_K expert batches over eight rows through split kernels ([#1697](https://github.com/gufo-org/gufo/issues/1697)) ([4779113](https://github.com/gufo-org/gufo/commit/4779113bc23d5dc54a313108d9c51bbed8722a6d))
* **qwen4:** skip verifying a weak final proposal when decoding alone ([#1695](https://github.com/gufo-org/gufo/issues/1695)) ([ffccb9e](https://github.com/gufo-org/gufo/commit/ffccb9e3972d46f0422f64ea0998e876931ff7a2))
* **qwen:** limit legacy tool opener scans to argument values ([#1750](https://github.com/gufo-org/gufo/issues/1750)) ([266acad](https://github.com/gufo-org/gufo/commit/266acad477c1e482dd344917d9c3805ae24c115a))
* **sampling:** skip greedy blocks whose penalized tokens cannot win ([#1723](https://github.com/gufo-org/gufo/issues/1723)) ([176825c](https://github.com/gufo-org/gufo/commit/176825c4a6109d6fb1813817c9de45259b12e4ff))
* **serve:** reuse the reasoning tool marker scan ([#1745](https://github.com/gufo-org/gufo/issues/1745)) ([5736ac7](https://github.com/gufo-org/gufo/commit/5736ac7e03ee8bc9d9a29e71c114b99c98067247))


### Documentation

* explain how to follow releases ([#1767](https://github.com/gufo-org/gufo/issues/1767)) ([70641d5](https://github.com/gufo-org/gufo/commit/70641d566e370758efeee6eac3479fe707f73054))
* **qwen4_35b_a3b:** record rejected MTP cost, quantization and verification variants ([#1677](https://github.com/gufo-org/gufo/issues/1677)) ([7c402fa](https://github.com/gufo-org/gufo/commit/7c402fa2587de98c65990eb8f9a0daba91b3c20d))
* **qwen4:** record the prefill and long-context outcomes of WP-3, WP-6a and WP-9 ([#1710](https://github.com/gufo-org/gufo/issues/1710)) ([db6947b](https://github.com/gufo-org/gufo/commit/db6947b86233267c467b2eb7eaf78aa5131bfe3e))
* **qwen4:** record the WP-10 micro-optimisation outcomes ([#1707](https://github.com/gufo-org/gufo/issues/1707)) ([9c31384](https://github.com/gufo-org/gufo/commit/9c31384edf00d2ec455259a203f9c9c23255189a))
* **readme:** add blog, Hugging Face and X badges ([#1792](https://github.com/gufo-org/gufo/issues/1792)) ([e514e91](https://github.com/gufo-org/gufo/commit/e514e91272d4fdf0811b7b52ece994f14856e02d))


### Code Refactoring

* **models:** remove DeepSeek V4 Flash ([#1715](https://github.com/gufo-org/gufo/issues/1715)) ([3d08abd](https://github.com/gufo-org/gufo/commit/3d08abd656f3cc753e190202a789bc48c8361197))
* **qwen4exp:** parameterize local mixer head counts via MixerHeads ([#1559](https://github.com/gufo-org/gufo/issues/1559)) ([003987f](https://github.com/gufo-org/gufo/commit/003987f0f270c92dfd37451c794e1e5d4186ee06))
* **qwen4exp:** remove the raster group exception for full row groups ([#1771](https://github.com/gufo-org/gufo/issues/1771)) ([f1b4739](https://github.com/gufo-org/gufo/commit/f1b4739433367206af2cacbd1f4a3b39f5a203ad))
* **qwen4exp:** run Flash-Next and Qwen4-35B-A3B on one shared engine ([#1628](https://github.com/gufo-org/gufo/issues/1628)) ([1f7792b](https://github.com/gufo-org/gufo/commit/1f7792ba9ac43a9a9ebb74417c8794869fb01fb7))
* **serving:** run video jobs in Rust ([#1598](https://github.com/gufo-org/gufo/issues/1598)) ([978df84](https://github.com/gufo-org/gufo/commit/978df84400563dd782186fa79057785a535a86b8))

## [0.40.0](https://github.com/gufo-org/gufo/compare/v0.39.0...v0.40.0) (2026-12-04)


### ⚠ BREAKING CHANGES

* **cli:** parse every gufo command line in Rust with clap ([#1590](https://github.com/gufo-org/gufo/issues/1590))
* **cli:** run gufo extension and model in Rust ([#1582](https://github.com/gufo-org/gufo/issues/1582))
* **cli:** dispatch gufo in Rust and port gufo eval ([#1580](https://github.com/gufo-org/gufo/issues/1580))
* **inkling2:** remove the DSpark drafter; DFlash2 is the only drafter ([#1573](https://github.com/gufo-org/gufo/issues/1573))

### Features

* **loom:** run Loom SDK 0.3.0 (hrx-system v0.3.0) ([#1588](https://github.com/gufo-org/gufo/issues/1588)) ([78c3a46](https://github.com/gufo-org/gufo/commit/78c3a465c0035ab14388a1a28056fcc5842148c5))
* **qwen38-flash-next:** add incoai's DFlash2 drafter (--speculative dflash2) ([#1550](https://github.com/gufo-org/gufo/issues/1550)) ([dbda78d](https://github.com/gufo-org/gufo/commit/dbda78d762df5fddb298aed7e8109fd2e35d5a04))
* **qwen4-35b-a3b:** add the Qwen4 35B-A3B model ([#1614](https://github.com/gufo-org/gufo/issues/1614)) ([f71fa46](https://github.com/gufo-org/gufo/commit/f71fa469a18c21af1dec4c1bb96ad63853ee9c4d))


### Bug Fixes

* **cache:** keep a resumed conversation's newest disk checkpoint over its restore point ([#1605](https://github.com/gufo-org/gufo/issues/1605)) ([a23fa63](https://github.com/gufo-org/gufo/commit/a23fa6357d44cdeb99dbb614217fc79e06810fee))
* **ext:** pin extension template to a compatible Gufo release ([#1616](https://github.com/gufo-org/gufo/issues/1616)) ([d9839fe](https://github.com/gufo-org/gufo/commit/d9839fe8e16c0467c23f594a7c2a9a6286078010))
* **mem:** let threads share the state page pool without racing or stalling ([#1562](https://github.com/gufo-org/gufo/issues/1562)) ([e4b3dd8](https://github.com/gufo-org/gufo/commit/e4b3dd8fdc034a6c4b48a59005c4f8228f046130))
* **mem:** run the remap barrier wherever a range may reuse given-back addresses ([#1544](https://github.com/gufo-org/gufo/issues/1544)) ([7afd660](https://github.com/gufo-org/gufo/commit/7afd66091e34905af6461c86ec0123078c08e7c5))
* **qwen38-flash-next:** clean up executor state after a failed forward ([#1596](https://github.com/gufo-org/gufo/issues/1596)) ([524dc48](https://github.com/gufo-org/gufo/commit/524dc482afa168846036785c7fb01cb4d44b8325))
* **qwen38-flash-next:** keep cache captures off the execution stream while a peer records a decode graph ([#1607](https://github.com/gufo-org/gufo/issues/1607)) ([11fcfbf](https://github.com/gufo-org/gufo/commit/11fcfbf2a54b186ac6687798f0165a6828c05d1f))
* **qwen:** honor ignore_merges in the qwen4 pre-tokenizer ([#1624](https://github.com/gufo-org/gufo/issues/1624)) ([7a7c4fb](https://github.com/gufo-org/gufo/commit/7a7c4fbd29b73e669eca4fcc8be5ce4667cc3d8c))


### Performance

* **cache:** cut eviction rescans and sweep re-stats ([#1576](https://github.com/gufo-org/gufo/issues/1576)) ([e610a77](https://github.com/gufo-org/gufo/commit/e610a778142a749d2a0c3421622525457223a3bd))
* **cache:** index claims and refcounts in the DiskStore ([#1593](https://github.com/gufo-org/gufo/issues/1593)) ([dccecaa](https://github.com/gufo-org/gufo/commit/dccecaa7edee75f552e0cc7791e8ecc6b4f93fbf))
* **inkling2:** speed up prefill with 256-token tiles, fused loop controllers and F16 intermediate rows ([#1589](https://github.com/gufo-org/gufo/issues/1589)) ([223dd01](https://github.com/gufo-org/gufo/commit/223dd0199c9f51b6a0f9c87ac54b2888954d43a8))
* **qwen38-flash-next:** continue a greedy copy past the history along the repetition it matched ([#1601](https://github.com/gufo-org/gufo/issues/1601)) ([15f8dcf](https://github.com/gufo-org/gufo/commit/15f8dcf56175581d7eb87abf074a6722b1947aad))


### Code Refactoring

* **cli:** dispatch gufo in Rust and port gufo eval ([#1580](https://github.com/gufo-org/gufo/issues/1580)) ([6c1be21](https://github.com/gufo-org/gufo/commit/6c1be212c6ac7d298eb699268652fb86444cc603))
* **cli:** parse every gufo command line in Rust with clap ([#1590](https://github.com/gufo-org/gufo/issues/1590)) ([f81a286](https://github.com/gufo-org/gufo/commit/f81a286ae80d70e1ea15d9e8e03046e206b7d916))
* **cli:** run gufo decide, transcribe, speak and video in Rust ([#1585](https://github.com/gufo-org/gufo/issues/1585)) ([e172a00](https://github.com/gufo-org/gufo/commit/e172a00f08e41547da9bcdaecf5134c56cbd0eaa))
* **cli:** run gufo extension and model in Rust ([#1582](https://github.com/gufo-org/gufo/issues/1582)) ([352f84c](https://github.com/gufo-org/gufo/commit/352f84c87a721a95c621bf2957004b4442ec141e))
* **inkling2:** remove the DSpark drafter; DFlash2 is the only drafter ([#1573](https://github.com/gufo-org/gufo/issues/1573)) ([f7bd605](https://github.com/gufo-org/gufo/commit/f7bd605efd7fd0e0193cdae33abf387dac5956f2))
* **sampling:** move the CPU sampler numeric core to Rust ([#1592](https://github.com/gufo-org/gufo/issues/1592)) ([2ea1987](https://github.com/gufo-org/gufo/commit/2ea1987c5e2eb4289ebab7f53bb681a0ac3204c9))
* **serving:** move gufo serve wiring into src/serving ([#1583](https://github.com/gufo-org/gufo/issues/1583)) ([4e48fd9](https://github.com/gufo-org/gufo/commit/4e48fd900922559372d9c2c49909087d155fa1a8))
* **serving:** split gufo serve launch by modality ([#1587](https://github.com/gufo-org/gufo/issues/1587)) ([9b41ed0](https://github.com/gufo-org/gufo/commit/9b41ed0c2cdd6f8a7a72fc83e04914f274eff143))

## [0.39.0](https://github.com/gufo-org/gufo/compare/v0.38.1...v0.39.0) (2026-12-02)


### ⚠ BREAKING CHANGES

* replace libcurl with the Rust HTTP client ([#1546](https://github.com/gufo-org/gufo/issues/1546))
* **eval:** send eval requests with hyper and rustls ([#1542](https://github.com/gufo-org/gufo/issues/1542))
* **cli:** run gufo model in Rust ([#1522](https://github.com/gufo-org/gufo/issues/1522))
* **cli:** run gufo extension in Rust ([#1516](https://github.com/gufo-org/gufo/issues/1516))

### Features

* **inkling2:** add incoai's DFlash2 drafter (--speculative dflash2) ([#1527](https://github.com/gufo-org/gufo/issues/1527)) ([073270c](https://github.com/gufo-org/gufo/commit/073270cbaad46efdaccf079b3580e30d7510b048))
* **qwen3_reranker:** add Qwen3-Reranker-0.6B ([#1548](https://github.com/gufo-org/gufo/issues/1548)) ([3154fdf](https://github.com/gufo-org/gufo/commit/3154fdf60a2bc50378c4ef759d0fdb1766695e28))
* **serve:** accept a response_format whose root is an anyOf of objects and infer the type of typeless const and enum ([#1439](https://github.com/gufo-org/gufo/issues/1439)) ([db0e5e1](https://github.com/gufo-org/gufo/commit/db0e5e1359abea25f9d3a3369a894a52f90a40f6))
* **serve:** expose text generation metrics for GPUStack dashboards ([#1521](https://github.com/gufo-org/gufo/issues/1521)) ([f86f716](https://github.com/gufo-org/gufo/commit/f86f7161e0d484da30a1b1c95cda0289515883b3))


### Bug Fixes

* **bench:** check the interface artifact for the port by value ([#1543](https://github.com/gufo-org/gufo/issues/1543)) ([38029d0](https://github.com/gufo-org/gufo/commit/38029d0a3ae37bc2beda6481e7276a8828891c86))
* **cache:** wait for orphan cleanup, inherit pending chunks, and batch disk writes ([#1549](https://github.com/gufo-org/gufo/issues/1549)) ([86e432f](https://github.com/gufo-org/gufo/commit/86e432fafec2980d0c4b79c5de53fcaf21f1daf1))
* **ci:** report source layout size violations in path order ([#1567](https://github.com/gufo-org/gufo/issues/1567)) ([d9eeae9](https://github.com/gufo-org/gufo/commit/d9eeae9e772f4c8efc61bbcab9366ccad0fe1ff4))
* **inkling2:** end the reply after the one call of an auto request without parallel calls ([#1532](https://github.com/gufo-org/gufo/issues/1532)) ([5fe1807](https://github.com/gufo-org/gufo/commit/5fe1807348dedffc7926e3348b0a36f46d325c1d))
* **mem:** leave no unusable state page behind a failed map, copy or unmap ([#1531](https://github.com/gufo-org/gufo/issues/1531)) ([4c2716d](https://github.com/gufo-org/gufo/commit/4c2716da4c3073dbb118098cada335a5ee0e6f81))
* **serve:** isolate batched decode completion failures ([#1465](https://github.com/gufo-org/gufo/issues/1465)) ([bc0cbbc](https://github.com/gufo-org/gufo/commit/bc0cbbc80f772b72b5d8b43551a3b6d6ba8ff0fe))
* **serve:** restore decode priority after a deferred capture ([#1486](https://github.com/gufo-org/gufo/issues/1486)) ([bfd38b9](https://github.com/gufo-org/gufo/commit/bfd38b9f836690e84aa926fa384aeb964a5187bb))


### Performance

* **cache:** index orphan reclaim instead of scanning manifests per file ([#1472](https://github.com/gufo-org/gufo/issues/1472)) ([b876bfa](https://github.com/gufo-org/gufo/commit/b876bfa6c45e67251198fce81b7d224680b469b7))
* **cache:** make disk maintenance scale with the operation, not the cache ([#1551](https://github.com/gufo-org/gufo/issues/1551)) ([bc775cf](https://github.com/gufo-org/gufo/commit/bc775cf40ed095ef3aade40cd20d488246887bd7))
* **core:** preserve the Base64 decode loop while skipping string fill ([#1501](https://github.com/gufo-org/gufo/issues/1501)) ([c17b9e7](https://github.com/gufo-org/gufo/commit/c17b9e771ad6082587938b1c8ec2262d89a01ac3))
* **sched:** skip clearing context fit scratch arrays ([#1496](https://github.com/gufo-org/gufo/issues/1496)) ([db13f9a](https://github.com/gufo-org/gufo/commit/db13f9a7e9fc1122ad820a49ec7404c63091cb12))


### Documentation

* **install:** compute the GTT size from MemTotal ([#1563](https://github.com/gufo-org/gufo/issues/1563)) ([2582a8d](https://github.com/gufo-org/gufo/commit/2582a8de26a99b62b8d95b906dc5e0e8c560fc07))
* link CLAUDE.md to nested AGENTS.md files ([#1553](https://github.com/gufo-org/gufo/issues/1553)) ([e3899f4](https://github.com/gufo-org/gufo/commit/e3899f49246955c6af5aec08999bda28156ee666))


### Code Refactoring

* **cli:** run gufo extension in Rust ([#1516](https://github.com/gufo-org/gufo/issues/1516)) ([65eca58](https://github.com/gufo-org/gufo/commit/65eca58ef261552a0e370e796e406ba25d479074))
* **cli:** run gufo model in Rust ([#1522](https://github.com/gufo-org/gufo/issues/1522)) ([3aa921f](https://github.com/gufo-org/gufo/commit/3aa921fd347369a22c2191af0d528bbf2a8c207d))
* **core:** hash SHA-256 with Rust sha2 ([#1524](https://github.com/gufo-org/gufo/issues/1524)) ([9620cae](https://github.com/gufo-org/gufo/commit/9620caed1aea3d69826a9aed71a0e51e439f84a6))
* **core:** move Rust crate C++ facades into each crate's cpp directory ([#1568](https://github.com/gufo-org/gufo/issues/1568)) ([f816a9b](https://github.com/gufo-org/gufo/commit/f816a9bfb13f959ef7a533f5d0dcf1b67ca36f21))
* cut Rust/C++ FFI boilerplate and check C headers against Rust mirrors ([#1541](https://github.com/gufo-org/gufo/issues/1541)) ([54e35d6](https://github.com/gufo-org/gufo/commit/54e35d6081ab94084d6c07b7822293c1ad13eb88))
* **diagnostics:** rename src/core/diagnostics headers from .h to .hpp ([#1565](https://github.com/gufo-org/gufo/issues/1565)) ([a33a0d0](https://github.com/gufo-org/gufo/commit/a33a0d001ec4f8a0cc50290953369fe4dee4c562))
* **eval:** send eval requests with hyper and rustls ([#1542](https://github.com/gufo-org/gufo/issues/1542)) ([9ed257a](https://github.com/gufo-org/gufo/commit/9ed257a782660e2ad131f39db3baa82731f52891))
* mirror tests to the src tree and add a PR review guide ([#1575](https://github.com/gufo-org/gufo/issues/1575)) ([37a2d12](https://github.com/gufo-org/gufo/commit/37a2d122dc6291b4a94f36ee65e9352ce69493ea))
* **npu:** move the Qwen3 NPU decoder and prefill to src/families/qwen/npu ([#1570](https://github.com/gufo-org/gufo/issues/1570)) ([25e9227](https://github.com/gufo-org/gufo/commit/25e922700a0132446d79cfe733aaafe147999724))
* **platform:** move gufo-ffi and the Rust callback header to src/platform/ffi ([#1569](https://github.com/gufo-org/gufo/issues/1569)) ([1fefd8f](https://github.com/gufo-org/gufo/commit/1fefd8ff65c9b5cccda7d1cc3b1727c020a13aaf))
* replace libcurl with the Rust HTTP client ([#1546](https://github.com/gufo-org/gufo/issues/1546)) ([fdfe6e7](https://github.com/gufo-org/gufo/commit/fdfe6e79b90766bb1b20ed35a552eb563e202201))
* **serve:** decode embedding requests in Rust ([#1514](https://github.com/gufo-org/gufo/issues/1514)) ([3bcfb51](https://github.com/gufo-org/gufo/commit/3bcfb51380fcb0449607ba525870ebfbb576d252))
* **serve:** decode image requests in Rust ([#1525](https://github.com/gufo-org/gufo/issues/1525)) ([094ff47](https://github.com/gufo-org/gufo/commit/094ff4748d4d72f9bbf1ec7e54b791ab077fcc83))
* **serve:** decode speech requests in Rust ([#1523](https://github.com/gufo-org/gufo/issues/1523)) ([d0bca2a](https://github.com/gufo-org/gufo/commit/d0bca2aa98b11ca782b178f085dded5846f7f89b))
* **serve:** decode video requests in Rust ([#1526](https://github.com/gufo-org/gufo/issues/1526)) ([2c18d5c](https://github.com/gufo-org/gufo/commit/2c18d5cd43c5e9ae7fa32717ec636dec98cf37d3))
* **serve:** include core logging headers directly ([#1554](https://github.com/gufo-org/gufo/issues/1554)) ([88cd8b1](https://github.com/gufo-org/gufo/commit/88cd8b1c1a2efa0ccfd07e197b83dd3f5cd15f53))
* **serve:** move serving code from src/cli/serve to src/serving ([#1558](https://github.com/gufo-org/gufo/issues/1558)) ([b2eb178](https://github.com/gufo-org/gufo/commit/b2eb17895f589955074ec35b39804f43cf371241))
* **serve:** rename src/serving/api/http_server to api_routes ([#1566](https://github.com/gufo-org/gufo/issues/1566)) ([d3fa51c](https://github.com/gufo-org/gufo/commit/d3fa51cf55d83b3c386d0247e4d256bf8b514682))
* **serve:** run the ASR transcription protocol in Rust ([#1519](https://github.com/gufo-org/gufo/issues/1519)) ([0e5ea95](https://github.com/gufo-org/gufo/commit/0e5ea9569cae6ea96524c5c8a70d75bd9fc3f6f0))
* **serve:** run the TTS speech stream protocol in Rust ([#1517](https://github.com/gufo-org/gufo/issues/1517)) ([638bdca](https://github.com/gufo-org/gufo/commit/638bdcaffa9294380155fa138742621855a003fa))
* split src/core into protocol, formats, runtime and platform layers ([#1574](https://github.com/gufo-org/gufo/issues/1574)) ([fa9ae3f](https://github.com/gufo-org/gufo/commit/fa9ae3f70a4fbbd5fa053a012827ab2d21a40e82))

## [0.38.1](https://github.com/gufo-org/gufo/compare/v0.38.0...v0.38.1) (2026-11-30)


### Bug Fixes

* **inkling2:** end a forced single tool call cleanly ([#1528](https://github.com/gufo-org/gufo/issues/1528)) ([#1529](https://github.com/gufo-org/gufo/issues/1529)) ([66d264f](https://github.com/gufo-org/gufo/commit/66d264fa98252b6e97f25927701c3ce3ff5b79d9))


### Code Refactoring

* **cli:** give the extension store and registry facades their final shape ([#1513](https://github.com/gufo-org/gufo/issues/1513)) ([f16137a](https://github.com/gufo-org/gufo/commit/f16137a90037f838aa6f0cea7faa2ce4e54769a9))
* **serve:** compute the WebSocket accept key without OpenSSL ([#1512](https://github.com/gufo-org/gufo/issues/1512)) ([d4f1a43](https://github.com/gufo-org/gufo/commit/d4f1a430acae25901583a6cc130439e0e9736535))

## [0.38.0](https://github.com/gufo-org/gufo/compare/v0.37.0...v0.38.0) (2026-11-29)


### ⚠ BREAKING CHANGES

* **core:** parse safetensors headers in Rust ([#1393](https://github.com/gufo-org/gufo/issues/1393))
* remove dead code, unused DeepSeek V4 kernels and the GUFO_HOST/GUFO_PORT aliases ([#1406](https://github.com/gufo-org/gufo/issues/1406))

### Features

* **qwen:** accept the Qwen3 pre-tokenizer split ([#1442](https://github.com/gufo-org/gufo/issues/1442)) ([a6a3d1b](https://github.com/gufo-org/gufo/commit/a6a3d1be329ce60f9de14f7ee50bf2cd5d91446e))
* **serve:** accept Open WebUI call context items and response options in realtime conversations ([#1426](https://github.com/gufo-org/gufo/issues/1426)) ([e9be34d](https://github.com/gufo-org/gufo/commit/e9be34df50ac517dc3715ff60ab441c31fd1dc81))
* **serve:** add the rerank capability and gufo serve rerank ([#1443](https://github.com/gufo-org/gufo/issues/1443)) ([a07856b](https://github.com/gufo-org/gufo/commit/a07856bb4ea94910822fedbd794872d3ebe2e983))
* **serve:** export Prometheus metrics from the ASR server ([#1456](https://github.com/gufo-org/gufo/issues/1456)) ([d21abea](https://github.com/gufo-org/gufo/commit/d21abea28db29ab04ffe34f92a2065247e31f3ee))
* **serve:** export Prometheus metrics from the embedding server ([#1416](https://github.com/gufo-org/gufo/issues/1416)) ([c2c07bd](https://github.com/gufo-org/gufo/commit/c2c07bd266bf86cf4428cee1f9052c9453cca9d7))
* **serve:** export request queue and first-token latency histograms ([#1430](https://github.com/gufo-org/gufo/issues/1430)) ([785e877](https://github.com/gufo-org/gufo/commit/785e877838a44e17fc2e8dd479696af9337fc1e1))
* **serve:** transcribe conversation turns and accept Open WebUI realtime sessions ([#1422](https://github.com/gufo-org/gufo/issues/1422)) ([132429f](https://github.com/gufo-org/gufo/commit/132429fb14e0d377f3b0462102c8b9974ba5dae3))


### Bug Fixes

* (npu) Adding missing &lt;exception&gt; imports ([#1460](https://github.com/gufo-org/gufo/issues/1460)) ([b253344](https://github.com/gufo-org/gufo/commit/b2533447ab203edf4332dc05c962120b96ab386c))
* **bench:** abort interface rounds after worker launch failure ([#1488](https://github.com/gufo-org/gufo/issues/1488)) ([f46a6ae](https://github.com/gufo-org/gufo/commit/f46a6ae3be4f1a10a897b9843a9b279c63fd636e))
* **bench:** account for cached tokens in partial prompt timings ([#1485](https://github.com/gufo-org/gufo/issues/1485)) ([80cee6f](https://github.com/gufo-org/gufo/commit/80cee6f96c4b36bdeffe945429f6f4fadadc5aa2))
* **bench:** omit inter-token estimates for conflicting counts ([#1494](https://github.com/gufo-org/gufo/issues/1494)) ([1837631](https://github.com/gufo-org/gufo/commit/18376314694e4c3347e9f68b9804f5150b868310))
* **bench:** render empty category draft rates ([#1464](https://github.com/gufo-org/gufo/issues/1464)) ([4941bc2](https://github.com/gufo-org/gufo/commit/4941bc236467a2bf11174bb03ea65bd7267f5c9d))
* **cache:** clear resident source flags after demotion ([#1449](https://github.com/gufo-org/gufo/issues/1449)) ([5892228](https://github.com/gufo-org/gufo/commit/589222868fd70738c4d6b8d0b0e431b4028e2458))
* **cache:** count each shared disk availability plan once ([#1490](https://github.com/gufo-org/gufo/issues/1490)) ([19c0910](https://github.com/gufo-org/gufo/commit/19c0910faee1df58af73946d71d04c2c421158ec))
* **cache:** evict disk checkpoints when their metadata fills its allowance ([#1471](https://github.com/gufo-org/gufo/issues/1471)) ([71440da](https://github.com/gufo-org/gufo/commit/71440da35ea08e55035b7b85a68e9af915cde304))
* **cache:** evict to admit disk captures of an over-budget conversation ([#1479](https://github.com/gufo-org/gufo/issues/1479)) ([ecf20f9](https://github.com/gufo-org/gufo/commit/ecf20f98790baae9f74c8eff547c14ec23f8be56))
* **cache:** keep checkpoints out of state-page sheds while a restore reads them ([#1444](https://github.com/gufo-org/gufo/issues/1444)) ([86bb63a](https://github.com/gufo-org/gufo/commit/86bb63aa88dd4a99f151e8e36b8f6ff9d8cf944c))
* **cache:** keep disk checkpoint tokens only in tries ([#1476](https://github.com/gufo-org/gufo/issues/1476)) ([ec5a63b](https://github.com/gufo-org/gufo/commit/ec5a63b1a3bdfff8efad6c90d56a3ca55e82d8fe))
* **cache:** let the next turn wait for a deeper pending disk write ([#1480](https://github.com/gufo-org/gufo/issues/1480)) ([00fd89c](https://github.com/gufo-org/gufo/commit/00fd89c51e8882d4f2a086b1f32ff7bc021bd75a))
* **cache:** report why each capture is refused ([#1478](https://github.com/gufo-org/gufo/issues/1478)) ([9f3f71a](https://github.com/gufo-org/gufo/commit/9f3f71a319ff419986335e76430ac7188eb25235))
* **cache:** stop branch switches from waiting on another conversation's write backlog ([#1482](https://github.com/gufo-org/gufo/issues/1482)) ([7d57a6d](https://github.com/gufo-org/gufo/commit/7d57a6d6460c842895f0315776f3d968226f3a16))
* **ext:** keep cgroup memory sampling under its root ([#1489](https://github.com/gufo-org/gufo/issues/1489)) ([dc6f3fc](https://github.com/gufo-org/gufo/commit/dc6f3fcb262deb201b05075228419862a756d4f2))
* **ext:** reject conflicting option types within a provider ([#1447](https://github.com/gufo-org/gufo/issues/1447)) ([fa8f414](https://github.com/gufo-org/gufo/commit/fa8f4140aa12b5c2f19754cb9185f326be4b7c94))
* **inkling2:** keep a call a call when the model heads it with another verb ([#1451](https://github.com/gufo-org/gufo/issues/1451)) ([b41b259](https://github.com/gufo-org/gufo/commit/b41b259e2956da21f06c61db51b0641105ad79d3))
* **inkling2:** replay turns with the tokens and blocks the model sampled ([#1427](https://github.com/gufo-org/gufo/issues/1427)) ([46ff7d7](https://github.com/gufo-org/gufo/commit/46ff7d783a0ea278a08d8b515f343ef24e88582c))
* **mem:** flush the device's translations in the remap barrier ([#1429](https://github.com/gufo-org/gufo/issues/1429)) ([273c35a](https://github.com/gufo-org/gufo/commit/273c35a825f7e94ca350273c48018eeda46a4e69))
* **mem:** reject unrepresentable state declaration spans ([#1461](https://github.com/gufo-org/gufo/issues/1461)) ([b7a10ec](https://github.com/gufo-org/gufo/commit/b7a10ec86a607fa8dc34a17c318b4c2073d7e039))
* **serve:** accept chunked uploads and non-WAV audio on /v1/audio/transcriptions ([#1419](https://github.com/gufo-org/gufo/issues/1419)) ([233367a](https://github.com/gufo-org/gufo/commit/233367ae3744a9d1dd5cf82ef761b3436dc243c6))
* **serve:** accept Messages tool_reference results and mid-session tool changes ([#1404](https://github.com/gufo-org/gufo/issues/1404)) ([9faf2a8](https://github.com/gufo-org/gufo/commit/9faf2a84717aeb80930f9305f675f3c0c8dd3f40))
* **serve:** answer over-long Messages prompts in Anthropic's prompt-too-long wording ([#1438](https://github.com/gufo-org/gufo/issues/1438)) ([32f95e2](https://github.com/gufo-org/gufo/commit/32f95e24a8fb2baf508e7588e426a7f169378214))
* **serve:** ban the tool call marker under tool_choice none ([#1440](https://github.com/gufo-org/gufo/issues/1440)) ([7a5fc51](https://github.com/gufo-org/gufo/commit/7a5fc5124cea7ce3fb60b23b56dca2015eba8988))
* **serve:** bound the wait for a partial keep-alive request head ([#1487](https://github.com/gufo-org/gufo/issues/1487)) ([87c6807](https://github.com/gufo-org/gufo/commit/87c68079f5fc11e60c2a27f54d7ff07a5175c8d7))
* **serve:** reject out-of-range realtime audio truncation offsets ([#1445](https://github.com/gufo-org/gufo/issues/1445)) ([2f60ef7](https://github.com/gufo-org/gufo/commit/2f60ef74eb4a348fcd960598d7d992b81eebd9aa))
* **serve:** treat null compatibility flags as unset ([#1462](https://github.com/gufo-org/gufo/issues/1462)) ([f710685](https://github.com/gufo-org/gufo/commit/f7106850e4f7e6d99b6d4146d4e27d78af71e4bb))
* **tools:** abort serving benchmark rounds after worker launch failure ([#1446](https://github.com/gufo-org/gufo/issues/1446)) ([058a93f](https://github.com/gufo-org/gufo/commit/058a93f3efe6a5ac3387a25010a260975821fb67))


### Performance

* **cache:** batch disk publication attestation lookups ([#1448](https://github.com/gufo-org/gufo/issues/1448)) ([9b233c2](https://github.com/gufo-org/gufo/commit/9b233c20fceddb85aae728ad69b485c788efa149))
* **core:** encode base64 without zero-filling its output ([#1466](https://github.com/gufo-org/gufo/issues/1466)) ([5347f9c](https://github.com/gufo-org/gufo/commit/5347f9c2a9520050a2f1360bcdc2a9d517d8218f))
* **core:** reuse matcher storage for raw tool arguments ([#1493](https://github.com/gufo-org/gufo/issues/1493)) ([be79982](https://github.com/gufo-org/gufo/commit/be7998221720c90dce8e52762fef1f500b4f0ffb))
* **ext:** avoid redundant work when sampling host memory ([#1467](https://github.com/gufo-org/gufo/issues/1467)) ([b75a3a7](https://github.com/gufo-org/gufo/commit/b75a3a780bd0df0654e3bcb6850b4814bd0641fa))
* **inkling2:** calibrate DSpark acceptance in finer bins above 0.9 ([#1457](https://github.com/gufo-org/gufo/issues/1457)) ([859f193](https://github.com/gufo-org/gufo/commit/859f19349aecd0638d113d2df0052a66664c1873))
* **inkling2:** coalesce controller apply, size mix to 576 threads, and skip deep global prefetch ([#1452](https://github.com/gufo-org/gufo/issues/1452)) ([54340ef](https://github.com/gufo-org/gufo/commit/54340ef0fff3f10ec6593718c725c9bb440c5bf4))
* **inkling2:** fuse loop-controller norms and drop duplicate prefill passes, bit-identical ([#1409](https://github.com/gufo-org/gufo/issues/1409)) ([15a2233](https://github.com/gufo-org/gufo/commit/15a22338669a430981616a33c69318bea6427d7f))
* **inkling2:** keep prefetched decode weights in the MALL with DLC expert reads, fuse expert gate/up and down ([#1431](https://github.com/gufo-org/gufo/issues/1431)) ([47328da](https://github.com/gufo-org/gufo/commit/47328daa82669bc94317b9b8988e24e69c9442db))
* **inkling2:** prefill lone prompts in 4,096-token passes ([#1415](https://github.com/gufo-org/gufo/issues/1415)) ([085ae1b](https://github.com/gufo-org/gufo/commit/085ae1bbec2ce9b99b700094f72b08390becfb73))
* **inkling2:** run far global-attention prefill tiles without mask, bias and idle rescales ([#1420](https://github.com/gufo-org/gufo/issues/1420)) ([cead7b6](https://github.com/gufo-org/gufo/commit/cead7b617d481beb61b84f76e6b316089fa2f294))
* **inkling2:** speed up DSpark proposals with a sketched head and per-KV-head drafter attention ([#1500](https://github.com/gufo-org/gufo/issues/1500)) ([f79f98a](https://github.com/gufo-org/gufo/commit/f79f98a0175e3a88767a05d036c9ab12e5312b1c))
* **inkling2:** speed up short follow-up prefill turns ([#1458](https://github.com/gufo-org/gufo/issues/1458)) ([4548659](https://github.com/gufo-org/gufo/commit/45486593ef7a62d3e12a249833e644585efdff00))
* **mem:** skip the remap barrier's idle time where a translation flush runs ([#1455](https://github.com/gufo-org/gufo/issues/1455)) ([c18c6cf](https://github.com/gufo-org/gufo/commit/c18c6cf42461f1ddb992c3c236dc550b84a67dd4))
* **qwen38-flash-next:** prefetch decode weights into MALL and batch GDN rollback ([#1433](https://github.com/gufo-org/gufo/issues/1433)) ([f073348](https://github.com/gufo-org/gufo/commit/f073348159ce2ab4ad787bf973c688c64c7319fd))
* **qwen38-flash-next:** skip MALL output prefetch during sparse attention ([#1453](https://github.com/gufo-org/gufo/issues/1453)) ([286ddd4](https://github.com/gufo-org/gufo/commit/286ddd481b04ddb3ed66ea5f9e06450d0e96ade2))
* **qwen38-flash-next:** speed up single-user decode with fused launches, cache-aware and chained state writes, read-ahead GEMVs, deferred rollback, a sketched draft head and a lone-request MTP gate ([#1459](https://github.com/gufo-org/gufo/issues/1459)) ([524c5bd](https://github.com/gufo-org/gufo/commit/524c5bd06edb0d19b315290c1e3d10f4d75701a6))
* **serve:** append Responses logprobs directly ([#1492](https://github.com/gufo-org/gufo/issues/1492)) ([b53be21](https://github.com/gufo-org/gufo/commit/b53be212d77214ba021c7d826b6d800da1a8677b))
* **serve:** reuse the HTTP head terminator offset ([#1450](https://github.com/gufo-org/gufo/issues/1450)) ([b893671](https://github.com/gufo-org/gufo/commit/b893671b4b694a876b3761101a752babc407a958))
* **serve:** share decoded PCM between VAD and live ASR ([#1463](https://github.com/gufo-org/gufo/issues/1463)) ([42533b2](https://github.com/gufo-org/gufo/commit/42533b2b69e0ce417540e951df06243b98182516))


### Documentation

* move Inkling block replay detail to its model page ([#1441](https://github.com/gufo-org/gufo/issues/1441)) ([33e01e8](https://github.com/gufo-org/gufo/commit/33e01e87aa3eab8f774bff865b0d1bcaf88d0d87))
* **rust:** update component rules from Discussion [#864](https://github.com/gufo-org/gufo/issues/864) ([#1414](https://github.com/gufo-org/gufo/issues/1414)) ([94b3638](https://github.com/gufo-org/gufo/commit/94b363816b7d3559fa41a8ca496d5232e91474c6))


### Code Refactoring

* **cache:** pin disk eviction ranking and extract the token trie ([#1474](https://github.com/gufo-org/gufo/issues/1474)) ([090a057](https://github.com/gufo-org/gufo/commit/090a0575ca6eace16c9c530d090fc1c363edfa0f))
* **core:** parse safetensors headers in Rust ([#1393](https://github.com/gufo-org/gufo/issues/1393)) ([e8580da](https://github.com/gufo-org/gufo/commit/e8580daffd3aba5a629f1e934f16cee36168bba9))
* remove dead code, unused DeepSeek V4 kernels and the GUFO_HOST/GUFO_PORT aliases ([#1406](https://github.com/gufo-org/gufo/issues/1406)) ([6eb7140](https://github.com/gufo-org/gufo/commit/6eb71409611b5dff281134586ac4343a567d2a29))
* **serve:** serve text metrics from a Rust registry ([#1411](https://github.com/gufo-org/gufo/issues/1411)) ([f32d8cb](https://github.com/gufo-org/gufo/commit/f32d8cb1879f08956f4c86f96876c71a374fb746))

## [0.37.0](https://github.com/gufo-org/gufo/compare/v0.36.0...v0.37.0) (2026-11-25)


### ⚠ BREAKING CHANGES

* **core:** encode PNG images in Rust and drop libpng ([#1390](https://github.com/gufo-org/gufo/issues/1390))
* **tools:** bound tool grammar value-kind checks on recursive schemas ([#1388](https://github.com/gufo-org/gufo/issues/1388))
* **serve:** serve HTTP with tokio and hyper ([#1366](https://github.com/gufo-org/gufo/issues/1366))

### Features

* **diagnose:** warn on a small GTT and log GPU memory when a load fails ([#1396](https://github.com/gufo-org/gufo/issues/1396)) ([db6ad4f](https://github.com/gufo-org/gufo/commit/db6ad4ff940dbef73aa770c3c823eb5ba9d1d9a2))
* **ext:** expose Flash-Next stages and weight sources as experimental extension headers ([#1372](https://github.com/gufo-org/gufo/issues/1372)) ([d3a7bab](https://github.com/gufo-org/gufo/commit/d3a7bab1563e7266c52c426a149db00841b6d4d6))
* **ext:** expose the Qwen family as an experimental extension library ([#1361](https://github.com/gufo-org/gufo/issues/1361)) ([91f11c8](https://github.com/gufo-org/gufo/commit/91f11c8605632b7f5b9cf8b095a136db3496c600))
* **ext:** let extensions depend on and link other extensions ([#1360](https://github.com/gufo-org/gufo/issues/1360)) ([8c64645](https://github.com/gufo-org/gufo/commit/8c646451d91f1dd2234c9a763a2c68715f32f506))
* **ext:** let loadable modules depend on in-tree extensions ([#1376](https://github.com/gufo-org/gufo/issues/1376)) ([831c55d](https://github.com/gufo-org/gufo/commit/831c55d3ef943f675805dca8bf6b0c5fb4b5d812))
* **ext:** stream mixture-of-experts weights from disk into a bounded device cache ([#1318](https://github.com/gufo-org/gufo/issues/1318)) ([60c4892](https://github.com/gufo-org/gufo/commit/60c48924a040edc0f025e8d27e6236fcaecc22fd))
* **inkling2:** add Inkling 2 Mini ([#1340](https://github.com/gufo-org/gufo/issues/1340)) ([e90fbad](https://github.com/gufo-org/gufo/commit/e90fbadc15ad971e8b3c069e2ab783bc33a7be9c))
* **qwen:** load the Qwen tokenizer from a Hugging Face tokenizer.json ([#1359](https://github.com/gufo-org/gufo/issues/1359)) ([784891e](https://github.com/gufo-org/gufo/commit/784891ede060aebe5e71554310b71c14c096d491))


### Bug Fixes

* **ci:** wait out GitHub rate limits while waiting for Devlab artifacts ([#1365](https://github.com/gufo-org/gufo/issues/1365)) ([012bd62](https://github.com/gufo-org/gufo/commit/012bd62761b41d8d2532725e1918ea6f63f3600c))
* **cli:** let runner providers supply their own speculative draft ([#1374](https://github.com/gufo-org/gufo/issues/1374)) ([87e72ff](https://github.com/gufo-org/gufo/commit/87e72ff7bbf9c45f04922fb43cf94288ab05fed8))
* **cli:** pass speculative settings to providers loaded by prompt ([#1373](https://github.com/gufo-org/gufo/issues/1373)) ([7c9fb4a](https://github.com/gufo-org/gufo/commit/7c9fb4aefe6fa84bd582d481ac5819a0e3dfec9b))
* **cli:** stream chat answers from runner-only providers ([#1375](https://github.com/gufo-org/gufo/issues/1375)) ([abebd1c](https://github.com/gufo-org/gufo/commit/abebd1c08e9c57996f963715695e6c1f1410a7da))
* **devlab:** select the actual consumers of shared Qwen family paths ([#1370](https://github.com/gufo-org/gufo/issues/1370)) ([38a1589](https://github.com/gufo-org/gufo/commit/38a1589c48ad4436e3d9f60e7c3db85a819f4dc3))
* **loom:** constrain Inkling 2 tool calls, keep its automatic tool use on the device ([#1347](https://github.com/gufo-org/gufo/issues/1347)) ([7fcbd60](https://github.com/gufo-org/gufo/commit/7fcbd60b634ef4482eeb8b1acf821eebb2e1f6ce))
* **qwen38-flash-next:** round the one-row dense Q4_K draft head like wider batches ([#1397](https://github.com/gufo-org/gufo/issues/1397)) ([b8c1f09](https://github.com/gufo-org/gufo/commit/b8c1f09032c60d87edf4b1527d6acc2849ab2bc3))
* **qwen:** report non-finite router logits instead of a routed GEMM failure ([#1399](https://github.com/gufo-org/gufo/issues/1399)) ([b96df97](https://github.com/gufo-org/gufo/commit/b96df97231db3ac003c0f73dc2a4cf6479744247))
* **qwen:** split snapshot copies at KV mapping boundaries ([#1368](https://github.com/gufo-org/gufo/issues/1368)) ([9c585ac](https://github.com/gufo-org/gufo/commit/9c585ace58c63f9be1ffd38d04e4263278ae4096))
* **serve:** bound tool schema checks on recursive allOf ([#1387](https://github.com/gufo-org/gufo/issues/1387)) ([4203ab3](https://github.com/gufo-org/gufo/commit/4203ab3adc6505289ce2d498b1ae81fc2cebbd7f))
* **server:** advance a deferred token before a multi-token decode step ([#1369](https://github.com/gufo-org/gufo/issues/1369)) ([3a6897b](https://github.com/gufo-org/gufo/commit/3a6897bb881d93f0b32d17a46a9958de083ae0a7))
* **tools:** bound tool grammar value-kind checks on recursive schemas ([#1388](https://github.com/gufo-org/gufo/issues/1388)) ([a3d7d93](https://github.com/gufo-org/gufo/commit/a3d7d934d60fed8abc124a451e40be1b2fc52c48))
* **tools:** honor required alternatives in native tool schemas ([#1343](https://github.com/gufo-org/gufo/issues/1343)) ([773cdc8](https://github.com/gufo-org/gufo/commit/773cdc88287ebf66aa9c10dae5e43ad50af1066a))


### Performance

* **inkling2:** speed up concurrent and sampled DSpark, capture prefill checkpoints in-pass ([#1403](https://github.com/gufo-org/gufo/issues/1403)) ([4060f39](https://github.com/gufo-org/gufo/commit/4060f3973527e7ae7c8640dfaa92ef95bb537968))
* **inkling2:** speed up the vision encoder 2-2.5x with bit-identical output ([#1401](https://github.com/gufo-org/gufo/issues/1401)) ([ab48828](https://github.com/gufo-org/gufo/commit/ab4882858bf6c58fecd881d675f1b8e291a4dba4))


### Documentation

* install the Debian package from apt.gufo.blog ([#1367](https://github.com/gufo-org/gufo/issues/1367)) ([888e5af](https://github.com/gufo-org/gufo/commit/888e5af36804480ca564bd712908b173f1958676))
* **windows:** correct the ROCm 10.1 device-optimisation note ([#1357](https://github.com/gufo-org/gufo/issues/1357)) ([c5d2ea4](https://github.com/gufo-org/gufo/commit/c5d2ea4d8776710ddcb55a20b7ae2bf60295da9e))


### Code Refactoring

* **core:** load tokenizer.json files in Rust ([#1400](https://github.com/gufo-org/gufo/issues/1400)) ([9db32e4](https://github.com/gufo-org/gufo/commit/9db32e445d9e192bc61fde545a33e3ee51ccdafa))
* **ds4:** drop the IQ2 sign table for the arithmetic fold ([#1342](https://github.com/gufo-org/gufo/issues/1342)) ([e228a4c](https://github.com/gufo-org/gufo/commit/e228a4c7fb751ba01f5fb22d11b1758a0856e392))
* **json:** expose the Rust parser, value tree and writer ([#1379](https://github.com/gufo-org/gufo/issues/1379)) ([c887222](https://github.com/gufo-org/gufo/commit/c887222caf6c2e1eeeae8363d763d13dc4852399))
* **qwen38-flash-next:** route layers through overridable stages and weight sources ([#1364](https://github.com/gufo-org/gufo/issues/1364)) ([8de28b7](https://github.com/gufo-org/gufo/commit/8de28b7f663bfb970bb8dca8d16137583519c790))
* **serve:** decode chat requests in Rust ([#1380](https://github.com/gufo-org/gufo/issues/1380)) ([1b774d6](https://github.com/gufo-org/gufo/commit/1b774d61f708c70d5f37304523d807a7429ac270))
* **serve:** encode chat responses and SSE in Rust ([#1398](https://github.com/gufo-org/gufo/issues/1398)) ([743ef68](https://github.com/gufo-org/gufo/commit/743ef684e5b52bbf24aca5af819f515e513073d6))
* **serve:** parse generated reasoning and tool calls in Rust ([#1381](https://github.com/gufo-org/gufo/issues/1381)) ([5c02fcb](https://github.com/gufo-org/gufo/commit/5c02fcb6752484eae504650bb293784d5b8c4241))
* **serve:** run the Realtime voice protocol in Rust ([#1395](https://github.com/gufo-org/gufo/issues/1395)) ([7b298d9](https://github.com/gufo-org/gufo/commit/7b298d961c887476f2bda5db34dafc9a0877a02f))
* **serve:** serve HTTP with tokio and hyper ([#1366](https://github.com/gufo-org/gufo/issues/1366)) ([282be27](https://github.com/gufo-org/gufo/commit/282be272acecd2089ef6372c1757bc2f4b19c96c))


### Build System

* **core:** encode PNG images in Rust and drop libpng ([#1390](https://github.com/gufo-org/gufo/issues/1390)) ([be751ce](https://github.com/gufo-org/gufo/commit/be751ce75f0fc64ca4d450a1cfcba74ac865f6ed))

## [0.36.0](https://github.com/gufo-org/gufo/compare/v0.35.0...v0.36.0) (2026-11-23)


### ⚠ BREAKING CHANGES

* **core:** decode JPEG images in Rust ([#1312](https://github.com/gufo-org/gufo/issues/1312))

### Features

* **asr:** accept FLAC, MP3 and Ogg uploads ([#1259](https://github.com/gufo-org/gufo/issues/1259)) ([10c578a](https://github.com/gufo-org/gufo/commit/10c578aa32a74c4d59f1ca50ccd2de6bc485b729))
* **ext:** directory models and grammar hooks for out-of-tree text providers ([#1303](https://github.com/gufo-org/gufo/issues/1303)) ([ec6d3d0](https://github.com/gufo-org/gufo/commit/ec6d3d0724381585307d98ac760d75d2f8f325b8))
* **ext:** let speech providers declare their hardware queue cap ([#1268](https://github.com/gufo-org/gufo/issues/1268)) ([e210aaa](https://github.com/gufo-org/gufo/commit/e210aaa54e108fcb412bdcd1c7ae5fd7599f0a43))
* **loom:** build the Loom extension into Gufo ([#1315](https://github.com/gufo-org/gufo/issues/1315)) ([6a205ee](https://github.com/gufo-org/gufo/commit/6a205eec28eb78baf408caeff49aefe06ef6004e))
* **mem:** declare session state and let the core allocate it ([#1333](https://github.com/gufo-org/gufo/issues/1333)) ([7314f1d](https://github.com/gufo-org/gufo/commit/7314f1d2dad16aa2f2f1c489e861bed8a8d6e4b0))
* **nix:** add timer-only model sync and registry model discovery ([#1287](https://github.com/gufo-org/gufo/issues/1287)) ([6753dda](https://github.com/gufo-org/gufo/commit/6753dda1c9cdae0af8fae24946e0639e3548dd32))
* **serve:** report the load stage as progress in the loading reply ([#957](https://github.com/gufo-org/gufo/issues/957)) ([#1298](https://github.com/gufo-org/gufo/issues/1298)) ([b510014](https://github.com/gufo-org/gufo/commit/b51001436af83bc00131a2732944578c4b5cbe7b))
* **server:** give RAM-cache memory back to the host under memory pressure ([#1275](https://github.com/gufo-org/gufo/issues/1275)) ([e4a6856](https://github.com/gufo-org/gufo/commit/e4a6856f1fbe1d0db0e7c0702aaaa0bd8f5e3a88))
* **server:** share session state when more sessions are configured than fit ([#1258](https://github.com/gufo-org/gufo/issues/1258)) ([f634686](https://github.com/gufo-org/gufo/commit/f63468643a5c841ac032c1b90e72dd267625b405))
* **tools:** add raw HTTP interface benchmark ([#1331](https://github.com/gufo-org/gufo/issues/1331)) ([177a915](https://github.com/gufo-org/gufo/commit/177a915dee88e50c87ce7642e7b31e4a935d9b9f))


### Bug Fixes

* **asr:** return 400 invalid_audio_input for undecodable WAV ([#1256](https://github.com/gufo-org/gufo/issues/1256)) ([d409c26](https://github.com/gufo-org/gufo/commit/d409c2688dcebabba1e41e8d0e9cf7abf808732b))
* **cache:** keep a conversation's edit history when an unchanged retry copies its prompt ([#1290](https://github.com/gufo-org/gufo/issues/1290)) ([cc40533](https://github.com/gufo-org/gufo/commit/cc40533789ae6170cf9864d6115f906357d2433c))
* **cache:** keep a new short conversation's checkpoint until it ages out of its grace window ([#1288](https://github.com/gufo-org/gufo/issues/1288)) ([0a473eb](https://github.com/gufo-org/gufo/commit/0a473ebfca668dbf9e41265b8082239a1935d719))
* **cache:** keep queued turn ends until the persistence queue is full ([#1283](https://github.com/gufo-org/gufo/issues/1283)) ([ba0cb3b](https://github.com/gufo-org/gufo/commit/ba0cb3b6bffcd7215dc708a9ac72204cf6ab6cb8))
* **cache:** keep the reply when a full ledger refuses end-of-turn bookkeeping ([#1326](https://github.com/gufo-org/gufo/issues/1326)) ([24cd17b](https://github.com/gufo-org/gufo/commit/24cd17b5c632982eff33a97091bd9fa018b487d1))
* **cache:** keep writing disk-only checkpoints while sessions sit idle or capture together ([#1272](https://github.com/gufo-org/gufo/issues/1272)) ([1b0e492](https://github.com/gufo-org/gufo/commit/1b0e492611ae29543c4401647f5d521b6fb129fc))
* **cache:** persist one grid checkpoint so another question about a long document restores it from disk ([#1269](https://github.com/gufo-org/gufo/issues/1269)) ([ab68f0d](https://github.com/gufo-org/gufo/commit/ab68f0de63e948f85ba93a0ff6791d813e69991e))
* **cache:** reserve large private-state backing runs in linear time ([#1319](https://github.com/gufo-org/gufo/issues/1319)) ([93a1d23](https://github.com/gufo-org/gufo/commit/93a1d230de5d9bf196d7b9be54c488a6a7dc86cc))
* **cache:** store and charge each disk manifest once ([#1327](https://github.com/gufo-org/gufo/issues/1327)) ([e7e3841](https://github.com/gufo-org/gufo/commit/e7e3841151bde82bcc89c91dd549ba7b80a4f7ed))
* **core:** name the descriptor budget when a GGUF header exceeds it ([#1266](https://github.com/gufo-org/gufo/issues/1266)) ([f055766](https://github.com/gufo-org/gufo/commit/f055766f6d97e871f4ed4cbe685fcbf0ab57bda1))
* **core:** read a writer's split.count = 0 as a single file ([#1313](https://github.com/gufo-org/gufo/issues/1313)) ([d479cc1](https://github.com/gufo-org/gufo/commit/d479cc14fd0517a115cb02401a06a9cf555b4188))
* **diagnose:** report gfx1151 compute units from KFD, not HIP's WGP count ([#1267](https://github.com/gufo-org/gufo/issues/1267)) ([afaca7d](https://github.com/gufo-org/gufo/commit/afaca7d2f547ce4006c8093d051f7085b67503b5))
* **embedding-gemma2:** embed short NPU inputs the same alone and in a batch ([#1282](https://github.com/gufo-org/gufo/issues/1282)) ([cee5076](https://github.com/gufo-org/gufo/commit/cee507679c6e6743e2b1de5d48c2c5c497b5d924))
* **ext:** preserve available memory when meminfo byte counts overflow ([#1335](https://github.com/gufo-org/gufo/issues/1335)) ([bcb05bc](https://github.com/gufo-org/gufo/commit/bcb05bc5ba2017af8adfb70bb1b888f8dd797bc4))
* **mem:** avoid overflow when checking state segment strides ([#1341](https://github.com/gufo-org/gufo/issues/1341)) ([a4d3970](https://github.com/gufo-org/gufo/commit/a4d3970d5de0b7c8457e720e0297bd9c6834805b))
* **mem:** finish eager HIP clears before publishing state regions ([#1311](https://github.com/gufo-org/gufo/issues/1311)) ([9cde650](https://github.com/gufo-org/gufo/commit/9cde650fa7e514b45ebcd756f9d02f3fdd2b06c4))
* **nix:** declare Qwen3-TTS and MiniMax H3 model installs ([#1300](https://github.com/gufo-org/gufo/issues/1300)) ([9a6e01a](https://github.com/gufo-org/gufo/commit/9a6e01ad7088e80adbbc0e61b5cb62c5a0d71756))
* **qwen-image:** accept every recommended Qwen-Image-2.1 size ([#1330](https://github.com/gufo-org/gufo/issues/1330)) ([dff44d2](https://github.com/gufo-org/gufo/commit/dff44d2b8aa8e70886fe4340692d22b723d6a1e6))
* **qwen38-flash-next:** release wide prefill scratch when the server goes idle ([#1274](https://github.com/gufo-org/gufo/issues/1274)) ([425e351](https://github.com/gufo-org/gufo/commit/425e3513cfe62d99646f0222c471b24506223505))
* **serve:** bound the gap before a required tagged call and count reasoning in emitted text ([#1302](https://github.com/gufo-org/gufo/issues/1302)) ([5afa525](https://github.com/gufo-org/gufo/commit/5afa525909c688f63fc1d808c4fbe62d08c1a692))
* **serve:** execute a capped reply's final token when its state is retained ([#1248](https://github.com/gufo-org/gufo/issues/1248)) ([2e13e68](https://github.com/gufo-org/gufo/commit/2e13e68c602b819c0ce7a13794a364d85c8e108f))
* **serve:** keep the host reserve inside free CMA pages instead of subtracting both ([#1273](https://github.com/gufo-org/gufo/issues/1273)) ([390639b](https://github.com/gufo-org/gufo/commit/390639b3ec32122b9b90caa58826d1604c62f1d6))
* **serve:** omit Content-Length from 204 responses ([#1336](https://github.com/gufo-org/gufo/issues/1336)) ([4a74354](https://github.com/gufo-org/gufo/commit/4a743543795ed75450ba7fd836aefc15f43150d1))
* **windows:** pass -O3 to HIP device code through clang-cl ([#1246](https://github.com/gufo-org/gufo/issues/1246)) ([d6fc549](https://github.com/gufo-org/gufo/commit/d6fc5495ac71f499286f3058ce4263c7e3d36527))


### Performance

* **cache:** commit backing for a disk restore's capture before the restore ([#1285](https://github.com/gufo-org/gufo/issues/1285)) ([11a51d2](https://github.com/gufo-org/gufo/commit/11a51d2f124477cf6082c732b9b13660b412f1a5))
* **cache:** keep session pages for checkpoints and restore them by mapping ([#1308](https://github.com/gufo-org/gufo/issues/1308)) ([c3018d6](https://github.com/gufo-org/gufo/commit/c3018d642eeb8986fa450bcf0ba0b3337417fd39))
* **cache:** learn a shared branch point after 192 common tokens ([#1270](https://github.com/gufo-org/gufo/issues/1270)) ([fdbc654](https://github.com/gufo-org/gufo/commit/fdbc654eb03ceb0d02477166877c51e80ff72a99))
* **cache:** read disk checkpoints in parallel and ahead of admission ([#1271](https://github.com/gufo-org/gufo/issues/1271)) ([f5c0b20](https://github.com/gufo-org/gufo/commit/f5c0b20b144638cfa9bd7d5b158cdbfe4456925a))
* **core:** map session state on demand and lend it to the RAM cache ([#1251](https://github.com/gufo-org/gufo/issues/1251)) ([842295e](https://github.com/gufo-org/gufo/commit/842295e45ba31a7462a1bc0fc0c9fb83fb93b044))
* **ds4:** apply IQ2/IQ3 signs with SWAR __vcmpne4 and __vsub4 ([#1295](https://github.com/gufo-org/gufo/issues/1295)) ([8327275](https://github.com/gufo-org/gufo/commit/8327275cc4d43bb5bb5473e04dac59ed6e789999))
* **ds4:** keep DeepSeek V4 Flash compressed KV in shared demand-mapped state ([#1264](https://github.com/gufo-org/gufo/issues/1264)) ([eb9dea3](https://github.com/gufo-org/gufo/commit/eb9dea37e1d9da71a61b68da50514c002f021b3c))
* **qwen38-flash-next:** add wave32 MoE, packed-K16 Q8 WMMA, batch HIP graphs, and cached GPU grammar bitmasks ([#1321](https://github.com/gufo-org/gufo/issues/1321)) ([0ec80e5](https://github.com/gufo-org/gufo/commit/0ec80e5a7e38ca11408d0c5784ed1359bde9b0bf))
* **qwen38-flash-next:** run lone prompts in 14K-row passes on transient scratch ([#1265](https://github.com/gufo-org/gufo/issues/1265)) ([2e50748](https://github.com/gufo-org/gufo/commit/2e50748fdace17f4a0fd5a23c014f91abbf490d7))
* **serve:** keep decoders stepping through a restore's capture backing and deep short prefill passes ([#1299](https://github.com/gufo-org/gufo/issues/1299)) ([46500f8](https://github.com/gufo-org/gufo/commit/46500f82614b75f59c1514b7ed49ac9399a71a4e))
* **serve:** reduce HTTP and SSE client-visible latency ([#1332](https://github.com/gufo-org/gufo/issues/1332)) ([48d28b0](https://github.com/gufo-org/gufo/commit/48d28b0834d7c343ea622fe3f2ea1c0507d45446))
* **serve:** restore checkpoints beside running decoders on the GPU's copy engine ([#1291](https://github.com/gufo-org/gufo/issues/1291)) ([49e5ae8](https://github.com/gufo-org/gufo/commit/49e5ae81613fe6d259632197ee7c9f8313a1354e))


### Documentation

* explain core vs extension, add contributing, conduct and security policies ([#1344](https://github.com/gufo-org/gufo/issues/1344)) ([f7e35dd](https://github.com/gufo-org/gufo/commit/f7e35ddeb215dddee9c1cd6a76d8014a8dad546b))


### Code Refactoring

* **cache:** encode disk manifests and compute CRC-64 in Rust ([#1305](https://github.com/gufo-org/gufo/issues/1305)) ([029a156](https://github.com/gufo-org/gufo/commit/029a156976867ba25021fd934636cfafe29149f6))
* **core:** compile JSON Schema patterns and lexemes in Rust ([#1304](https://github.com/gufo-org/gufo/issues/1304)) ([8a4068f](https://github.com/gufo-org/gufo/commit/8a4068f951af054d7324a0b75b03aaa7b5d6c88e))
* **core:** parse GGUF headers in Rust ([#1261](https://github.com/gufo-org/gufo/issues/1261)) ([1b4bc1c](https://github.com/gufo-org/gufo/commit/1b4bc1c2348bed62e9a4c9daee7ffa6b9e25f59c))
* **core:** parse JSON in Rust ([#1294](https://github.com/gufo-org/gufo/issues/1294)) ([75575e5](https://github.com/gufo-org/gufo/commit/75575e5f7e8f455cf6f9af4181b8b32d0d98a617))


### Build System

* **core:** decode JPEG images in Rust ([#1312](https://github.com/gufo-org/gufo/issues/1312)) ([99b91dc](https://github.com/gufo-org/gufo/commit/99b91dc2765595a587b32a7c799566d61d8f9cbd))

## [0.35.0](https://github.com/gufo-org/gufo/compare/v0.34.0...v0.35.0) (2026-11-17)


### ⚠ BREAKING CHANGES

* **serve:** parse multipart/form-data bodies per RFC 7578 ([#1176](https://github.com/gufo-org/gufo/issues/1176))

### Features

* **ext:** trim the reasoning separator after a block the prompt closed ([#1210](https://github.com/gufo-org/gufo/issues/1210)) ([d69ceda](https://github.com/gufo-org/gufo/commit/d69ceda987d5d71e85f5878af1e987d98549dd19))
* **model:** download extension-provided model weights with gufo model ([#1203](https://github.com/gufo-org/gufo/issues/1203)) ([dec06b8](https://github.com/gufo-org/gufo/commit/dec06b8319c13ae6444fdce9be9853edfcf316b1))
* **npu:** run EmbeddingGemma 2, Qwen3-ASR and Qwen3-TTS on the XDNA NPU (--npu) ([#1216](https://github.com/gufo-org/gufo/issues/1216)) ([a27bbf9](https://github.com/gufo-org/gufo/commit/a27bbf9820d125ef1532fd7154f33415e677064f))
* **npu:** run XDNA NPU programs through XRT from core and extensions ([#1186](https://github.com/gufo-org/gufo/issues/1186)) ([e671f85](https://github.com/gufo-org/gufo/commit/e671f85e90f6e44b902375007aa9f5375e559b1f))
* **qwen-image:** true CFG, image to image, and multi-reference CFG edits that fit into GPU memory ([#1212](https://github.com/gufo-org/gufo/issues/1212)) ([cae8759](https://github.com/gufo-org/gufo/commit/cae8759ac3c8290c061500f5d2c9f043febf83ce))
* **sched:** require a text scheduling profile and remove the legacy prefill budget ([#1175](https://github.com/gufo-org/gufo/issues/1175)) ([0d238d4](https://github.com/gufo-org/gufo/commit/0d238d4f5fee49720d6be45c2c27795100922d5c))
* **serve:** add the A1111 (sdapi) image API ([#1214](https://github.com/gufo-org/gufo/issues/1214)) ([58ec079](https://github.com/gufo-org/gufo/commit/58ec0797abe2cde931e61e8283ed5d6fda4cc490))


### Bug Fixes

* **cache:** count recovered manifest storage once during startup ([#1194](https://github.com/gufo-org/gufo/issues/1194)) ([07e1191](https://github.com/gufo-org/gufo/commit/07e1191f36885c144b34566aac8eaa9777d8fa78))
* **cache:** retain generated frontiers and coordinate RAM and disk retention ([#1183](https://github.com/gufo-org/gufo/issues/1183)) ([48aeeee](https://github.com/gufo-org/gufo/commit/48aeeee992a754f06ccf6ffe93995e5de446c184))
* **cmake:** discover only XRT coreutil ([#1227](https://github.com/gufo-org/gufo/issues/1227)) ([91d3993](https://github.com/gufo-org/gufo/commit/91d3993a5a94c5a677b0e8cc723d716e9f0b7ccc))
* **core:** keep GPU-visible host buffers out of compaction ([#1249](https://github.com/gufo-org/gufo/issues/1249)) ([6ecfa50](https://github.com/gufo-org/gufo/commit/6ecfa504312c1b7ee428a6abaf685f43c3984e88))
* **hip:** match Clang 23 value-style WMMA builtin signatures on gfx1151 ([#945](https://github.com/gufo-org/gufo/issues/945)) ([fc26f52](https://github.com/gufo-org/gufo/commit/fc26f52c9b5d2047f917897a880d9e087f1078e5))
* **npu:** load XRT from a module on first NPU use on Linux ([#1229](https://github.com/gufo-org/gufo/issues/1229)) ([11e1cf3](https://github.com/gufo-org/gufo/commit/11e1cf38e6ae06dd93dd01e41338df29128d9a69))
* **qwen38-flash-next:** keep compacted MTP inject rows out of the norm buffer ([#1230](https://github.com/gufo-org/gufo/issues/1230)) ([800ce32](https://github.com/gufo-org/gufo/commit/800ce3280201e94104cfff9d310837ab6a6f3d95))
* **qwen:** add missing 0 return in benchmark lambdas ([#1222](https://github.com/gufo-org/gufo/issues/1222)) ([466d1bc](https://github.com/gufo-org/gufo/commit/466d1bc9cf54d2446f308d440d3a94447afbe014))
* **qwen:** define the SSM post-norm kernel in the shared kernels library ([#1190](https://github.com/gufo-org/gufo/issues/1190)) ([e74e16b](https://github.com/gufo-org/gufo/commit/e74e16b5d99efee52b9a08fc9574883ac1456846))
* **serve:** bind the listener exclusively on Windows so a second server fails at bind() ([#1191](https://github.com/gufo-org/gufo/issues/1191)) ([4f2ecf1](https://github.com/gufo-org/gufo/commit/4f2ecf12861347a6ec4b7e9451ba26f28242d9ec))
* **serve:** do not split prefill passes for runners without prefix reuse ([#1184](https://github.com/gufo-org/gufo/issues/1184)) ([bc35aa8](https://github.com/gufo-org/gufo/commit/bc35aa81fe851ced7d6ec96cc5c906d7bf1b3775))
* **serve:** let --max-pending 0 reject when every session is busy ([#1207](https://github.com/gufo-org/gufo/issues/1207)) ([6858788](https://github.com/gufo-org/gufo/commit/6858788b7cbd20519b5bb7ab16706f244f3fabbd))
* **serve:** parse multipart/form-data bodies per RFC 7578 ([#1176](https://github.com/gufo-org/gufo/issues/1176)) ([5ace393](https://github.com/gufo-org/gufo/commit/5ace393c42025cfe2e6f26642705d425aa2360be))
* **serve:** resume captured prefills before repeating peer work ([#1181](https://github.com/gufo-org/gufo/issues/1181)) ([77621b2](https://github.com/gufo-org/gufo/commit/77621b27db0e4518adeaed012873ffb6d46cc953))
* **windows:** pass GCC-style math and vectorizer flags through clang-cl ([#1215](https://github.com/gufo-org/gufo/issues/1215)) ([192f9ac](https://github.com/gufo-org/gufo/commit/192f9ac51a6d9db6bde571fd598597c9e75bd055))
* **windows:** use the NPU driver's XRT and Xilinx's XRT Windows SDK ([#1204](https://github.com/gufo-org/gufo/issues/1204)) ([eabda7a](https://github.com/gufo-org/gufo/commit/eabda7acffe94a9c07b9285a61e25a700f9ee997))


### Performance

* **cache:** reuse dependency metadata during disk recovery ([#1196](https://github.com/gufo-org/gufo/issues/1196)) ([e8f2fe0](https://github.com/gufo-org/gufo/commit/e8f2fe0e066faa658972b835ee53eaf8bcd23585))
* **cache:** share native transfer streams in Flash-Next ([#1195](https://github.com/gufo-org/gufo/issues/1195)) ([7674e71](https://github.com/gufo-org/gufo/commit/7674e71afbd3f23616d6890adf09a85a0a88ce62))
* **cache:** sync new disk checkpoint payloads concurrently ([#1205](https://github.com/gufo-org/gufo/issues/1205)) ([70bd0fd](https://github.com/gufo-org/gufo/commit/70bd0fdaf313de517c641d6698e38fc32ef0651c))
* **npu:** cut host overhead of EmbeddingGemma 2 on the NPU ([#1225](https://github.com/gufo-org/gufo/issues/1225)) ([e8e60cb](https://github.com/gufo-org/gufo/commit/e8e60cbf53edda24bb4050d0ae18a1652f14dd7c))
* **npu:** run each Q8Gemm matrix as one job and tile host attention ([#1237](https://github.com/gufo-org/gufo/issues/1237)) ([9a198f4](https://github.com/gufo-org/gufo/commit/9a198f46ca5391d0bad1e047f9adbb9c1e10f97a))
* **qwen27b:** capture prompt checkpoints inside the prefill step ([#1224](https://github.com/gufo-org/gufo/issues/1224)) ([a59df29](https://github.com/gufo-org/gufo/commit/a59df2913dd0b1c7765bef41ea251d84917077ca))
* **qwen27b:** share KV tiles across verification rows in split-K attention ([#1185](https://github.com/gufo-org/gufo/issues/1185)) ([e39a314](https://github.com/gufo-org/gufo/commit/e39a314e6fd60ee3d0ae849295a23cdddcb64e59))
* **qwen38-flash-next:** draft MTP proposals with a Q4_K copy of the head prefix ([#1209](https://github.com/gufo-org/gufo/issues/1209)) ([a33323f](https://github.com/gufo-org/gufo/commit/a33323f2581cb5db0f0922f108a20b070a4aa034))
* **qwen:** fuse the vision encoder attention into one WMMA kernel ([#1236](https://github.com/gufo-org/gufo/issues/1236)) ([6bd1051](https://github.com/gufo-org/gufo/commit/6bd1051f7850286a64acdc1fd64569fe4f3952a0))


### Documentation

* add a recipe for running third-party extensions ([#1163](https://github.com/gufo-org/gufo/issues/1163)) ([7b277d6](https://github.com/gufo-org/gufo/commit/7b277d6a0d0462c55749fdf6b4c0d36bd02f0613))
* **install:** keep the NPU out of runtime suspend ([#1226](https://github.com/gufo-org/gufo/issues/1226)) ([8541cd4](https://github.com/gufo-org/gufo/commit/8541cd43a5b2cec7d5d7c0b8ccc4e98ac072ddda))


### Code Refactoring

* **rust:** share ABI guards and run unit tests in CI ([#1182](https://github.com/gufo-org/gufo/issues/1182)) ([580d053](https://github.com/gufo-org/gufo/commit/580d053b92569755efda88f926aa119c15856825))

## [0.34.0](https://github.com/gufo-org/gufo/compare/v0.33.0...v0.34.0) (2026-11-11)


### ⚠ BREAKING CHANGES

* **audio:** decode EmbeddingGemma 2 audio in Rust and drop libsndfile and soxr ([#1118](https://github.com/gufo-org/gufo/issues/1118))

### Features

* **cli:** deprecate --draft-tokens, --min-draft-tokens and --draft-policy ([#1124](https://github.com/gufo-org/gufo/issues/1124)) ([f4bc1ad](https://github.com/gufo-org/gufo/commit/f4bc1adbba91a09788d71523c3212b4fdcb01c16))
* **extensions:** record the source revision of external extensions ([#1162](https://github.com/gufo-org/gufo/issues/1162)) ([5253acc](https://github.com/gufo-org/gufo/commit/5253acc43ddcd4c0bfe17843d6cb7841e7e10c6d))
* **h3:** add FL2VA first- and last-frame keyframe conditioning ([#998](https://github.com/gufo-org/gufo/issues/998)) ([92b3f1b](https://github.com/gufo-org/gufo/commit/92b3f1b9ddbaf3f247f6ceb8711198073b64d244))


### Bug Fixes

* **cache:** remove disk-only metadata admission limits ([#934](https://github.com/gufo-org/gufo/issues/934)) ([12e8b99](https://github.com/gufo-org/gufo/commit/12e8b99f1e01f336a00b1aef5db55ba4a1da18de))
* **cache:** size disk publication validation by the candidate, not the whole tier ([#1121](https://github.com/gufo-org/gufo/issues/1121)) ([b97f3b5](https://github.com/gufo-org/gufo/commit/b97f3b5cf5f507cbfa86a061b9dd380104e84547))
* **ext:** install extension sources that contain file symlinks ([#1151](https://github.com/gufo-org/gufo/issues/1151)) ([7c9328d](https://github.com/gufo-org/gufo/commit/7c9328dca8aa283154bafd547abd5c4be787f54e))
* **qwen38-flash-next:** recover stale MTP backoff after batch observations ([#912](https://github.com/gufo-org/gufo/issues/912)) ([49b5df1](https://github.com/gufo-org/gufo/commit/49b5df18923ad0445b9ff69b3cd9bda213715ff3))
* **serve:** continue the live frontier after a re-tokenized answer ([#1154](https://github.com/gufo-org/gufo/issues/1154)) ([#1158](https://github.com/gufo-org/gufo/issues/1158)) ([850b527](https://github.com/gufo-org/gufo/commit/850b5271258f050847b928d68ab4bbb7c8d83c96))
* **serve:** deprecate the unused shared-byte cache metric ([#1129](https://github.com/gufo-org/gufo/issues/1129)) ([b62b167](https://github.com/gufo-org/gufo/commit/b62b1674ca7f8134a5c1f6487d3dd7690565296c))
* **serve:** do not charge prompt state for preallocated session runners ([#1164](https://github.com/gufo-org/gufo/issues/1164)) ([be3a81a](https://github.com/gufo-org/gufo/commit/be3a81af6283b28641652d231c0e551db8343a97))
* **serve:** refuse prompts that exceed the host prompt-state budget ([#1083](https://github.com/gufo-org/gufo/issues/1083)) ([017e924](https://github.com/gufo-org/gufo/commit/017e92490899d4b5b28ded6eaeb2a25f4f597fee))
* **serve:** return tool-call numbers as the model wrote them ([#1146](https://github.com/gufo-org/gufo/issues/1146)) ([4e95aec](https://github.com/gufo-org/gufo/commit/4e95aecbaec2c61bd2c06900d35c6a51ee4b9f24))
* **tools:** cap JSON numbers at llama.cpp's 16 digits ([#1168](https://github.com/gufo-org/gufo/issues/1168)) ([5319381](https://github.com/gufo-org/gufo/commit/53193819c5fa7e8d01771a3a9e65e0a5f2520a4f))
* **tools:** match llama.cpp nested object defaults ([#1128](https://github.com/gufo-org/gufo/issues/1128)) ([bd6b0fd](https://github.com/gufo-org/gufo/commit/bd6b0fdd083568d5eb485a2f3ba37a118a0a15c4))


### Performance

* **core:** reduce CPU overhead in sampling and n-gram lookups ([#1127](https://github.com/gufo-org/gufo/issues/1127)) ([ca6955c](https://github.com/gufo-org/gufo/commit/ca6955c4c87bd7b2fe67ad3d878424812c0ef807))
* **qwen38:** reuse Q8 activations from batched HC mixing ([#958](https://github.com/gufo-org/gufo/issues/958)) ([5f12c75](https://github.com/gufo-org/gufo/commit/5f12c75390437253366229bfe269a3999b366d0b))
* **qwen:** fuse the batched target FFN HC pair ([#969](https://github.com/gufo-org/gufo/issues/969)) ([f01a457](https://github.com/gufo-org/gufo/commit/f01a457022a3abd180f5eb1bc4315f918b1bdc24))
* **qwen:** Windows table for the Qwen3.8-27B verification GEMM shapes ([#1122](https://github.com/gufo-org/gufo/issues/1122)) ([b1899cf](https://github.com/gufo-org/gufo/commit/b1899cfac066358fcbce2e09030ebd7bc6e9a96d))


### Documentation

* log the first HRX runtime experiments ([#1145](https://github.com/gufo-org/gufo/issues/1145)) ([2e8098f](https://github.com/gufo-org/gufo/commit/2e8098f0d65049e6b0f9a7255241bf363f9b266b))
* **qwen27b:** pin the Unsloth Dynamic 3.1 Q4_K_XL revision ([#1167](https://github.com/gufo-org/gufo/issues/1167)) ([dbfe834](https://github.com/gufo-org/gufo/commit/dbfe834daf92ddf002c9a6872f63bc8a371dce03))


### Code Refactoring

* **audio:** decode EmbeddingGemma 2 audio in Rust and drop libsndfile and soxr ([#1118](https://github.com/gufo-org/gufo/issues/1118)) ([77b6ccf](https://github.com/gufo-org/gufo/commit/77b6ccf6ebf9a5841b44bc4ba1ee914906a85e9d))
* **serve:** parse WebSocket frames and base64 in Rust ([#1149](https://github.com/gufo-org/gufo/issues/1149)) ([b50ef15](https://github.com/gufo-org/gufo/commit/b50ef15966d5ac73fbe63914f583daf80da73f09))

## [0.33.0](https://github.com/gufo-org/gufo/compare/v0.32.0...v0.33.0) (2026-11-09)


### Features

* **ext:** add image provider startup options and request capability validation ([#1050](https://github.com/gufo-org/gufo/issues/1050)) ([00d7ccb](https://github.com/gufo-org/gufo/commit/00d7ccb0939f415df151418cc03f7667e9ee5c7e))
* **ext:** let component caches set their transfer stream count ([#1108](https://github.com/gufo-org/gufo/issues/1108)) ([2fd9e46](https://github.com/gufo-org/gufo/commit/2fd9e460973399befa7da01eeba9ce3db7ededbf))


### Bug Fixes

* **cache:** keep snapshot copies inside one host registration ([#1117](https://github.com/gufo-org/gufo/issues/1117)) ([3016d65](https://github.com/gufo-org/gufo/commit/3016d6520585027916f844292aa1d019f9a04cc2))
* **cache:** let optional copies displace conversations unused for one record turnover ([#1104](https://github.com/gufo-org/gufo/issues/1104)) ([fe2694b](https://github.com/gufo-org/gufo/commit/fe2694bce83008910fe135d6f800846b5d5673cb))
* **ds4:** keep DSpark greedy output equal to plain decoding ([#1105](https://github.com/gufo-org/gufo/issues/1105)) ([8c332a0](https://github.com/gufo-org/gufo/commit/8c332a023d522f9c8ad9ad75717d66259deabdd7))
* **functional:** let the text suites run models without a Qwen or DeepSeek preset ([#1103](https://github.com/gufo-org/gufo/issues/1103)) ([718a388](https://github.com/gufo-org/gufo/commit/718a388d031364e5707f11fc21890b6b4f54c24a))
* **qwen38-flash-next:** measure the decode shared-expert overlap before using it ([#1107](https://github.com/gufo-org/gufo/issues/1107)) ([#1112](https://github.com/gufo-org/gufo/issues/1112)) ([365cc5a](https://github.com/gufo-org/gufo/commit/365cc5a5f8f16f8c83d585d7d794a5b2983be900))
* **serve:** read the DXGI budget for state capacity on Windows iGPUs ([#910](https://github.com/gufo-org/gufo/issues/910)) ([3a89a05](https://github.com/gufo-org/gufo/commit/3a89a056ba660aee54413443aa8e78b80b5992c6))


### Performance

* **ds4:** faster DeepSeek V4 Flash decode from two HC kernel changes ([#1106](https://github.com/gufo-org/gufo/issues/1106)) ([5f9612c](https://github.com/gufo-org/gufo/commit/5f9612c3b19ab6676b842095bc88bb9b32da5cf0))


### Documentation

* rewrite the README as a short front page ([#1115](https://github.com/gufo-org/gufo/issues/1115)) ([2dac5ee](https://github.com/gufo-org/gufo/commit/2dac5eeb470f5939243375674efab2ae70ec4b85))


### Code Refactoring

* **audio:** decode WAV with one Rust decoder for serve, Qwen3-ASR and Qwen3-TTS ([#1110](https://github.com/gufo-org/gufo/issues/1110)) ([768a482](https://github.com/gufo-org/gufo/commit/768a482f780bc17c08a740855d35de2de5846e09))

## [0.32.0](https://github.com/gufo-org/gufo/compare/v0.31.0...v0.32.0) (2026-11-08)


### Features

* **ds4:** split prompt passes by layers so other sessions keep decoding ([#1080](https://github.com/gufo-org/gufo/issues/1080)) ([cf68c63](https://github.com/gufo-org/gufo/commit/cf68c63f1e9e370dd6f799dc468ff5bd2b4c2516))
* **ext:** add optional text hidden-state encoding to text runners ([#1073](https://github.com/gufo-org/gufo/issues/1073)) ([aac3f84](https://github.com/gufo-org/gufo/commit/aac3f843f9348dcf474e8bc4c126dbcb3a0e9d75))
* **ext:** deliver declared provider options to text runners and commands ([#1046](https://github.com/gufo-org/gufo/issues/1046)) ([832ecdb](https://github.com/gufo-org/gufo/commit/832ecdbbd3d6f4886f25ae19cc2a8b157f5dece9))
* **ext:** experiment with extensions built as loadable modules ([#1077](https://github.com/gufo-org/gufo/issues/1077)) ([0fb50ce](https://github.com/gufo-org/gufo/commit/0fb50ce436044a9687c78635e7afbc2bb65fc6f4))
* **ext:** let text providers declare their speculation defaults ([#1047](https://github.com/gufo-org/gufo/issues/1047)) ([4938016](https://github.com/gufo-org/gufo/commit/49380168782f37d3967c3687ea07d7c78d86b3b9))
* **ext:** let text runners see the whole prompt end during prefill ([#1069](https://github.com/gufo-org/gufo/issues/1069)) ([fb619ba](https://github.com/gufo-org/gufo/commit/fb619ba141ae4fcf70c43e27de43662622c94ddf))
* **ext:** let text runners split prompt passes by layers so other sessions keep decoding ([#1039](https://github.com/gufo-org/gufo/issues/1039)) ([1e74ffa](https://github.com/gufo-org/gufo/commit/1e74ffa49188eee250e5ebd1a11b08975c0f1318))
* **ext:** open GGUF tensors core cannot size for providers that accept them ([#966](https://github.com/gufo-org/gufo/issues/966)) ([e120193](https://github.com/gufo-org/gufo/commit/e1201933cac8e243a92777515c340fcdffb3490a))
* **qwen27b:** split prompt passes by layers so other sessions keep decoding ([#1079](https://github.com/gufo-org/gufo/issues/1079)) ([90b9745](https://github.com/gufo-org/gufo/commit/90b9745fd6692b53eb3359458fc933cdb2037615))
* **qwen38-flash-next:** split prompt passes by layers so other sessions keep decoding ([#1042](https://github.com/gufo-org/gufo/issues/1042)) ([3888e22](https://github.com/gufo-org/gufo/commit/3888e22eff4f63851c46c51107a82ca892f494a9))
* **serve:** add llama-server's /tokenize ([#1082](https://github.com/gufo-org/gufo/issues/1082)) ([6d79381](https://github.com/gufo-org/gufo/commit/6d79381486b6213c726cd9f57ecedde75645b649))
* **server:** deprecate --prefill-chunk now that prompts beside decoders are split by layers ([#1095](https://github.com/gufo-org/gufo/issues/1095)) ([12f8d8a](https://github.com/gufo-org/gufo/commit/12f8d8ab9a944b2df3efe388b44246ec37923c53))


### Bug Fixes

* **bench:** let model-bench measure models without a speculative mode ([#1099](https://github.com/gufo-org/gufo/issues/1099)) ([17d6fa2](https://github.com/gufo-org/gufo/commit/17d6fa256158096b3452d31fd157b2e78134ff32))
* **ds4:** build the Q8 to F16 weight cache in one pass so output never depends on free memory ([#1045](https://github.com/gufo-org/gufo/issues/1045)) ([211dba4](https://github.com/gufo-org/gufo/commit/211dba49fa736466d55feb66870aeeff05bef38a))
* **ds4:** compare GGUF float metadata with a relative tolerance ([#1065](https://github.com/gufo-org/gufo/issues/1065)) ([800eb68](https://github.com/gufo-org/gufo/commit/800eb68d1245098553619df4ccc1ace3d71495d8))
* **json:** accept annotation keywords such as $schema in strict schemas ([#1059](https://github.com/gufo-org/gufo/issues/1059)) ([de29d6a](https://github.com/gufo-org/gufo/commit/de29d6a7b2f95ecb2fb756d8f8ad632e5569061a))
* **json:** accept general type unions in strict tool schemas ([#1052](https://github.com/gufo-org/gufo/issues/1052)) ([0f251d4](https://github.com/gufo-org/gufo/commit/0f251d4a850328b3e4e76eda4170e5cab730c014))
* **qwen38_flash_next:** decline checkpoints with unsupported expert formats in the probe ([#1041](https://github.com/gufo-org/gufo/issues/1041)) ([b7cf081](https://github.com/gufo-org/gufo/commit/b7cf081da29d8757de139399989ee6849c24b173))
* **sampling:** end a reasoning budget when the constraint grammar leaves reasoning ([#1064](https://github.com/gufo-org/gufo/issues/1064)) ([f07fd2f](https://github.com/gufo-org/gufo/commit/f07fd2fefcc72f538beed6bcd7c8f4d88b788f3e))
* **serve:** keep a tool opener's leading separator out of required structured replies ([#1043](https://github.com/gufo-org/gufo/issues/1043)) ([1175eeb](https://github.com/gufo-org/gufo/commit/1175eebeb8eb069809fd5fe2582d7bcb448adaa2))
* **serve:** refuse a RAM cache the host cannot hold with the remedies instead of bad_alloc ([#1063](https://github.com/gufo-org/gufo/issues/1063)) ([0d12f7b](https://github.com/gufo-org/gufo/commit/0d12f7b7f2e1518375d5b649026997f030b29cd6))


### Performance

* **ds4:** faster DeepSeek V4 Flash decode at long context ([#1062](https://github.com/gufo-org/gufo/issues/1062)) ([0e2cab6](https://github.com/gufo-org/gufo/commit/0e2cab6cc2e86a03082df4381662d66b4317384f))
* **image:** decode PNG with new Rust png crate ([#913](https://github.com/gufo-org/gufo/issues/913)) ([c229292](https://github.com/gufo-org/gufo/commit/c229292182781568ec10c769ef6315f064a0f21f))
* **qwen38-flash-next:** overlap the shared expert with routed experts on decode ([#1048](https://github.com/gufo-org/gufo/issues/1048)) ([80786f7](https://github.com/gufo-org/gufo/commit/80786f73d9287abc9a00a68207b387383242ef89))


### Documentation

* keep installed extensions in a container volume ([#1094](https://github.com/gufo-org/gufo/issues/1094)) ([53cc9a5](https://github.com/gufo-org/gufo/commit/53cc9a51bbd1a41bceb63ec3b4c5303c99f31877))
* rework documentation into public and internal pages ([#1090](https://github.com/gufo-org/gufo/issues/1090)) ([cf86cb2](https://github.com/gufo-org/gufo/commit/cf86cb2717ef1275ddbf1506ff3ab7a6df88785c))
* say where each documentation version is published ([#1093](https://github.com/gufo-org/gufo/issues/1093)) ([8d72025](https://github.com/gufo-org/gufo/commit/8d7202502ba816d14278673f72c0095c194a9987))


### Code Refactoring

* **sched:** move the text scheduler's work-unit policy into src/runtime/sched ([#1037](https://github.com/gufo-org/gufo/issues/1037)) ([6cc8a42](https://github.com/gufo-org/gufo/commit/6cc8a42ca84438a0566ee498a315f35c6190dc8e))

## [0.31.0](https://github.com/gufo-org/gufo/compare/v0.30.0...v0.31.0) (2026-11-05)


### Features

* **cache:** add window-row components for sliding-window attention ([#1010](https://github.com/gufo-org/gufo/issues/1010)) ([555f859](https://github.com/gufo-org/gufo/commit/555f859fc3f6d4dd0c74cb42f4a3f7fbca8bef3a))
* **ext:** add public link targets for extension executables ([#1032](https://github.com/gufo-org/gufo/issues/1032)) ([55c21af](https://github.com/gufo-org/gufo/commit/55c21af0753a9baff538373078f753b5878ae15f))
* **ext:** keep indivisible prompt spans whole across prefill stops and checkpoints ([#1011](https://github.com/gufo-org/gufo/issues/1011)) ([d02a1d2](https://github.com/gufo-org/gufo/commit/d02a1d2d5fe36f6e5683b762cda05618283d13f5))
* **ext:** let text providers declare their reasoning delimiters ([#1008](https://github.com/gufo-org/gufo/issues/1008)) ([2728aa7](https://github.com/gufo-org/gufo/commit/2728aa7e221f01e85792b4f9745834c76651a6f4))
* **ext:** let text providers register native tool dialects ([#1013](https://github.com/gufo-org/gufo/issues/1013)) ([2c97b72](https://github.com/gufo-org/gufo/commit/2c97b72d8671ddd0c74ae7d517b8cef4ebb78871))
* **ext:** let text providers supply sampling defaults and restore them in prompt and chat ([#1009](https://github.com/gufo-org/gufo/issues/1009)) ([3115315](https://github.com/gufo-org/gufo/commit/311531543e0470cc666097eabf1940be61378218))


### Bug Fixes

* **gguf:** open tensorless split shards that end without data padding ([#1021](https://github.com/gufo-org/gufo/issues/1021)) ([118b7c6](https://github.com/gufo-org/gufo/commit/118b7c63f825bb9dde2e6de2285ed2c9be005019))


### Code Refactoring

* **ext:** make the component cache the only continuation contract ([#1026](https://github.com/gufo-org/gufo/issues/1026)) ([65fe68a](https://github.com/gufo-org/gufo/commit/65fe68a9f39650a98a65ba80d6adcc80129992de))

## [0.30.0](https://github.com/gufo-org/gufo/compare/v0.29.0...v0.30.0) (2026-11-04)


### Features

* **cache:** migrate DeepSeek V4 Flash to the component cache ([#1003](https://github.com/gufo-org/gufo/issues/1003)) ([b29229e](https://github.com/gufo-org/gufo/commit/b29229e349c8a36ac284c8ff0134b9e0c1cf808f))
* **cache:** remove the legacy continuation cache ([#1014](https://github.com/gufo-org/gufo/issues/1014)) ([4fc4a22](https://github.com/gufo-org/gufo/commit/4fc4a2236b5421b8feb13269c2acd55b30b5a804))
* **ext:** add a public link target for the component cache ([#1006](https://github.com/gufo-org/gufo/issues/1006)) ([346db1d](https://github.com/gufo-org/gufo/commit/346db1d075fcb7fd47964b155ab9dda6bd7354a9))


### Bug Fixes

* **json:** keep tool argument schemas beside arrays without items ([#1012](https://github.com/gufo-org/gufo/issues/1012)) ([da04ba5](https://github.com/gufo-org/gufo/commit/da04ba521b801398facede6d323a6b2b77c3e9bc))
* **qwen38-flash-next:** end capacity-limited prefill steps on the selection block ([#1016](https://github.com/gufo-org/gufo/issues/1016)) ([186a507](https://github.com/gufo-org/gufo/commit/186a507da77bcbb3e8f0cfbd49f688f88535e9e2))


### Performance

* **qwen38-flash-next:** capture prompt checkpoints inside prefill passes without splitting them ([#963](https://github.com/gufo-org/gufo/issues/963)) ([6667372](https://github.com/gufo-org/gufo/commit/6667372738422619691663e9afefd6e0d4c16c3d))

## [0.29.0](https://github.com/gufo-org/gufo/compare/v0.28.1...v0.29.0) (2026-11-04)


### ⚠ BREAKING CHANGES

* make nix flake check the canonical hosted gate ([#981](https://github.com/gufo-org/gufo/issues/981))

### Features

* **core:** open IQ2_XS, IQ2_S, IQ3_XXS, IQ1_S and IQ1_M tensors and dequantize every GGML block format ([#930](https://github.com/gufo-org/gufo/issues/930)) ([b20b5bd](https://github.com/gufo-org/gufo/commit/b20b5bd49b970024493241f15d1e5d73ac605e5d))
* **embedding:** select the EmbeddingGemma 2 video frame budget per request ([#888](https://github.com/gufo-org/gufo/issues/888)) ([eddcfea](https://github.com/gufo-org/gufo/commit/eddcfea65bd836f75eaa79c4203171ab8478c797))
* **extensions:** add realtime speech, speak and decision contracts ([#942](https://github.com/gufo-org/gufo/issues/942)) ([13f6456](https://github.com/gufo-org/gufo/commit/13f6456628bfaa17aa5d5cef1ed0922a738a1f39))
* **extensions:** add source extension infrastructure and separate model execution ([#911](https://github.com/gufo-org/gufo/issues/911)) ([6b6a6b0](https://github.com/gufo-org/gufo/commit/6b6a6b04fab46f610d1725368cdd2db3e5b2c3ce))
* **extensions:** derive API revisions from permanent change records ([#940](https://github.com/gufo-org/gufo/issues/940)) ([f25f474](https://github.com/gufo-org/gufo/commit/f25f4744a6348e6c9670e2684a0a1f898c1b69ca))
* **extensions:** generate infrastructure from model metadata ([#927](https://github.com/gufo-org/gufo/issues/927)) ([2ea2ccd](https://github.com/gufo-org/gufo/commit/2ea2ccd39efbea790957a8cc1215cd66ce27fee9))
* **extensions:** generate Nix serving options from metadata ([#947](https://github.com/gufo-org/gufo/issues/947)) ([6bbb6bb](https://github.com/gufo-org/gufo/commit/6bbb6bb6bddcb26f18f9f845331c2f8755f3fd7c))
* **extensions:** migrate embeddinggemma pilot to isolated extension ([#924](https://github.com/gufo-org/gufo/issues/924)) ([8fec1ce](https://github.com/gufo-org/gufo/commit/8fec1ce96bffc728e03a9e271e787cef4a48bbda))
* **extensions:** migrate speech, audio, image, and video models to extensions ([#931](https://github.com/gufo-org/gufo/issues/931)) ([8f5aece](https://github.com/gufo-org/gufo/commit/8f5aece0c27ca35e3a0831da9ff960e8be78b30e))
* **extensions:** migrate text generation models (Cards 19-22) ([#935](https://github.com/gufo-org/gufo/issues/935)) ([385d9a7](https://github.com/gufo-org/gufo/commit/385d9a7f83c0328fa2655bec1aee681606d53445))
* **extensions:** publish public api surface, migrate model includes, and add test support ([#922](https://github.com/gufo-org/gufo/issues/922)) ([0071637](https://github.com/gufo-org/gufo/commit/00716376fd949c3c867b08497d5848ad9ccd57f5))
* **extensions:** support external extension source trees (Card 23) ([#936](https://github.com/gufo-org/gufo/issues/936)) ([9d1e7c8](https://github.com/gufo-org/gufo/commit/9d1e7c8ef74f831aeb833befb522d3a31fb9cc33))
* **image:** support Qwen Image 2.1 Turbo generation and editing ([#784](https://github.com/gufo-org/gufo/issues/784)) ([05f0a9a](https://github.com/gufo-org/gufo/commit/05f0a9a0f7cf9b72f7cfd92eca018265ad323aec))
* **qwen38-flash-next:** read Q8_0 PLE n-gram tables ([#884](https://github.com/gufo-org/gufo/issues/884)) ([2a9dd9c](https://github.com/gufo-org/gufo/commit/2a9dd9c5d4e38289378ac98cc243899670b21418))
* **qwen38-flash-next:** scale YaRN with the context a session holds ([#905](https://github.com/gufo-org/gufo/issues/905)) ([e28fef4](https://github.com/gufo-org/gufo/commit/e28fef40aaa4baa7d8a169e93214e145f888c0cf))
* **serve:** drop API-key auth, accept model aliases in every modality, answer GET / with health ([#957](https://github.com/gufo-org/gufo/issues/957)) ([#967](https://github.com/gufo-org/gufo/issues/967)) ([9bd24d2](https://github.com/gufo-org/gufo/commit/9bd24d26b066ce08a463c2def8da9acb95c75338))
* **serve:** report completion_tokens_details.reasoning_tokens on chat completions ([#915](https://github.com/gufo-org/gufo/issues/915)) ([6ab4569](https://github.com/gufo-org/gufo/commit/6ab4569ba127c4324f85aa8298f856c7eadb085a))
* **tts:** declare voice and reference conditioning capabilities independently of Qwen variants ([#984](https://github.com/gufo-org/gufo/issues/984)) ([159f2b8](https://github.com/gufo-org/gufo/commit/159f2b846471355d9af3010edffa7943a0e3efb9))


### Bug Fixes

* **cache:** align Flash-Next prefill and keep disk readahead progressing ([#877](https://github.com/gufo-org/gufo/issues/877)) ([18c89e3](https://github.com/gufo-org/gufo/commit/18c89e3ba1308ae82b4d77c1b0f586c7002fc4dd))
* **cache:** refuse a RAM-cache segment only when registering it cuts the heap below the reserve ([#903](https://github.com/gufo-org/gufo/issues/903)) ([8ab834a](https://github.com/gufo-org/gufo/commit/8ab834a5902bf19341750daecf27516a57840dd1))
* **ds4:** default the served context to the GGUF native length ([#946](https://github.com/gufo-org/gufo/issues/946)) ([b6336a3](https://github.com/gufo-org/gufo/commit/b6336a34575e80ab0a8cc00b393d0988586ba92d))
* **ds4:** keep caller text out of DeepSeek control tokens ([#691](https://github.com/gufo-org/gufo/issues/691)) ([6246d77](https://github.com/gufo-org/gufo/commit/6246d77a2214c08e813def5fe078779da34fee34))
* **qwen38_flash_next:** restore serving concurrency and GPU tests ([#953](https://github.com/gufo-org/gufo/issues/953)) ([6a02743](https://github.com/gufo-org/gufo/commit/6a027439d7a00dd8fcd3717ef2bdf3795dc21818))
* **qwen38-flash-next:** count the draft block's hidden row beside wide copy rows in session bytes ([#993](https://github.com/gufo-org/gufo/issues/993)) ([805c942](https://github.com/gufo-org/gufo/commit/805c9421550ab1379b6d83d277bd8957c4e2b4b2))
* **qwen38-flash-next:** keep cached requests alive without snapshot device headroom and return to 4,096-row prefill passes ([#954](https://github.com/gufo-org/gufo/issues/954)) ([abb6aca](https://github.com/gufo-org/gufo/commit/abb6acabce3e7fed3bdf819e73c62c4e4518d16a))
* **qwen38-flash-next:** sweep pre-budget rows densely in budget-crossing chains ([#876](https://github.com/gufo-org/gufo/issues/876)) ([2e6aa96](https://github.com/gufo-org/gufo/commit/2e6aa96ce20a0e244561cb86915dd79260042eac))
* **qwen38-flash-next:** widen BF16 HC inject rows to F32 and keep the mixer's F32 rows beside a separate inject projection ([#950](https://github.com/gufo-org/gufo/issues/950)) ([67dd635](https://github.com/gufo-org/gufo/commit/67dd6354c73fb1325809c7a8f47dd3d30105638c))
* **serve:** ignore unknown request fields on embeddings, audio, image and video routes ([#968](https://github.com/gufo-org/gufo/issues/968)) ([9b3b1f4](https://github.com/gufo-org/gufo/commit/9b3b1f4844c5845d007d762b0a33d8c346686a4d))
* **serve:** mark realtime responses active before announcing them ([#999](https://github.com/gufo-org/gufo/issues/999)) ([6905be2](https://github.com/gufo-org/gufo/commit/6905be287ea9945e2f59ecb63a6d59b912ad5b58))
* **serve:** report sizes and fitting sessions when request states exceed capacity ([#964](https://github.com/gufo-org/gufo/issues/964)) ([b911c15](https://github.com/gufo-org/gufo/commit/b911c150e9cd6e4d6daf842826d0df5242c5387f))
* **tts:** use provider output sample rates in streaming metadata and metrics ([#983](https://github.com/gufo-org/gufo/issues/983)) ([6b58387](https://github.com/gufo-org/gufo/commit/6b583876e9b4d7c32f212b63d4e672b9d883a12f))
* **windows:** keep same-named HIP sources from swapping device code ([#914](https://github.com/gufo-org/gufo/issues/914)) ([eb31391](https://github.com/gufo-org/gufo/commit/eb313910a53e9fa9029a488d68f17591cf935d39))


### Performance

* **cache:** back off idle-spill polling while another slot keeps the device busy ([#881](https://github.com/gufo-org/gufo/issues/881)) ([31c3b3a](https://github.com/gufo-org/gufo/commit/31c3b3a0f2def671a5d009eabed546678687524b))
* **ds4:** faster DeepSeek V4 Flash decode, top-p sampling, and unaligned resumed prefill ([#897](https://github.com/gufo-org/gufo/issues/897)) ([bdf800d](https://github.com/gufo-org/gufo/commit/bdf800de477e980904c26aad483123af7dfa6583))
* **qwen27b:** draft DFlash2 through the shared prefix-plus-table output head ([#988](https://github.com/gufo-org/gufo/issues/988)) ([49eeada](https://github.com/gufo-org/gufo/commit/49eeada660a08fbdb11b33eada60a79f4695bfe2))
* **qwen27b:** verify long prompt-lookup copies in one wide pass ([#992](https://github.com/gufo-org/gufo/issues/992)) ([d2b01f2](https://github.com/gufo-org/gufo/commit/d2b01f24a9a70104170bfe69bd4752fb7ce8e4e1))
* **qwen38-flash-next:** fuse the prefill DeltaNet norms, gates, recurrence and epilogue ([#895](https://github.com/gufo-org/gufo/issues/895)) ([a6c53a6](https://github.com/gufo-org/gufo/commit/a6c53a62736cb634c881cedc8b708ca739c0cbb9))
* **qwen38-flash-next:** prefill lone prompts in 16,384-row passes with grouped GEMM rasters ([#933](https://github.com/gufo-org/gufo/issues/933)) ([0bc453f](https://github.com/gufo-org/gufo/commit/0bc453f22162bde72bbe6c32824caa797396dd15))
* **qwen38-flash-next:** register-resident routed prefill experts over one 128-token map ([#890](https://github.com/gufo-org/gufo/issues/890)) ([9fbe751](https://github.com/gufo-org/gufo/commit/9fbe75107e9e1b6a662d4f3eae3d7510b247c3c5))
* **qwen38-flash-next:** run a decode batch's HC combine and Q8_0 mixer in one launch ([#894](https://github.com/gufo-org/gufo/issues/894)) ([eb1d52e](https://github.com/gufo-org/gufo/commit/eb1d52e68a9e57a1dc03d2176ab2e10e5fbbcbac))
* **qwen38-flash-next:** verify long prompt-lookup copies in one wide pass ([#961](https://github.com/gufo-org/gufo/issues/961)) ([96c9a0f](https://github.com/gufo-org/gufo/commit/96c9a0f535945a0a2c6330a1aa4ab4ad48aae052))
* **qwen:** specialize the K-quant warp dot and run K-quant GEMV one row per warp ([#995](https://github.com/gufo-org/gufo/issues/995)) ([1c75887](https://github.com/gufo-org/gufo/commit/1c75887ba3e4c009c07518b7ffdc9b324ccf78e8))
* **qwen:** step IQ4 small-batch K-quant tokens so ROCm 10.1 does not spill ([#990](https://github.com/gufo-org/gufo/issues/990)) ([56ed8f4](https://github.com/gufo-org/gufo/commit/56ed8f4d2308da6ff30b4502a850b4e5d2113d94))


### Documentation

* **extensions:** mark cards 27-29 won't do ([#955](https://github.com/gufo-org/gufo/issues/955)) ([c32136f](https://github.com/gufo-org/gufo/commit/c32136f87c29e83dd55ab66c5e703e895ab8f03e))
* **extensions:** record Card 24 external LFM3 text provider conformance ([#938](https://github.com/gufo-org/gufo/issues/938)) ([7b9122f](https://github.com/gufo-org/gufo/commit/7b9122f279e953fb4dbf4d8006c7e856007e752f))
* **serve:** document usage.gufo cache snapshot, disk and shared-prefix fields ([#919](https://github.com/gufo-org/gufo/issues/919)) ([c7c4177](https://github.com/gufo-org/gufo/commit/c7c4177ef0fc931cf928283e70cdbcf898171483))
* **server:** document llama-swap readiness configuration ([#941](https://github.com/gufo-org/gufo/issues/941)) ([9be1f72](https://github.com/gufo-org/gufo/commit/9be1f725d8b9564ea3172ca4c08e6af10c5982e9))


### Continuous Integration

* make nix flake check the canonical hosted gate ([#981](https://github.com/gufo-org/gufo/issues/981)) ([108ade2](https://github.com/gufo-org/gufo/commit/108ade2718a7a2e2130cb2df02a568c228ec03f1))

## [0.28.1](https://github.com/gufo-org/gufo/compare/v0.28.0...v0.28.1) (2026-10-31)


### Bug Fixes

* **qwen38-flash-next:** keep prefill rows independent of the pass route ([#875](https://github.com/gufo-org/gufo/issues/875)) ([192b75a](https://github.com/gufo-org/gufo/commit/192b75a8b6079b498461b598b8514ecd05d71caf))


### Performance

* **qwen38-flash-next:** end MTP chains at the first unconfident draft ([#882](https://github.com/gufo-org/gufo/issues/882)) ([5d66de8](https://github.com/gufo-org/gufo/commit/5d66de8cd98e7c09ed4b6ee0af0c195adc3f861d))

## [0.28.0](https://github.com/gufo-org/gufo/compare/v0.27.0...v0.28.0) (2026-10-30)


### Features

* **embedding:** select the EmbeddingGemma 2 image budget per request ([#870](https://github.com/gufo-org/gufo/issues/870)) ([6650f68](https://github.com/gufo-org/gufo/commit/6650f682beffda233f29cf4c69f83c022ff87a27))
* **embeddings:** support video inputs ([#869](https://github.com/gufo-org/gufo/issues/869)) ([a3edb56](https://github.com/gufo-org/gufo/commit/a3edb56f8fb079ac4232699ede7b8a963552217f))


### Bug Fixes

* **qwen-image:** stream weights from the safetensors files, not the mapping ([#830](https://github.com/gufo-org/gufo/issues/830)) ([19968dc](https://github.com/gufo-org/gufo/commit/19968dcd2d89d370474ed1c4490d3b4a70d1708b))


### Performance

* **qwen:** tune Qwen3.8-27B verification GEMM geometries at 2-8 rows ([#874](https://github.com/gufo-org/gufo/issues/874)) ([72dc1a0](https://github.com/gufo-org/gufo/commit/72dc1a091bd98a6a8d3aa6cadf5a8783f785fdfd))

## [0.27.0](https://github.com/gufo-org/gufo/compare/v0.26.0...v0.27.0) (2026-10-29)


### Features

* **minimax_h3:** run MiniMax H3 on Windows (MP4 mux, prompt-encoder loading, rocBLAS fallbacks) ([#856](https://github.com/gufo-org/gufo/issues/856)) ([6feba90](https://github.com/gufo-org/gufo/commit/6feba9060477e0d5358deee40ca978c37f3b3d77))
* **serve:** add cache_persist=false to keep a request's prompt off the disk cache ([#811](https://github.com/gufo-org/gufo/issues/811)) ([b7a2d61](https://github.com/gufo-org/gufo/commit/b7a2d616f09cb64b7c438ad86762e02aa8d10c51))
* **serve:** support generated token logprobs ([#814](https://github.com/gufo-org/gufo/issues/814)) ([e590d17](https://github.com/gufo-org/gufo/commit/e590d170f903967d7547c1d0d7037e1ce3c03ab4))


### Bug Fixes

* **ci:** pack the Windows release ZIP without ./ entry names ([#868](https://github.com/gufo-org/gufo/issues/868)) ([e011849](https://github.com/gufo-org/gufo/commit/e011849cab12f78b3284c3eb6a917681be1abf83))
* **loader:** retry any failed unbuffered weight read through the buffered file ([#858](https://github.com/gufo-org/gufo/issues/858)) ([abbc5cb](https://github.com/gufo-org/gufo/commit/abbc5cb8c3e72c76b35a2a371b1e0959b874442f))
* **qwen-flash:** bound draft-ID remapping and block selection by their buffers ([#849](https://github.com/gufo-org/gufo/issues/849)) ([81ff13c](https://github.com/gufo-org/gufo/commit/81ff13c3d394eb919d91074331ddd8d21701db45))
* **qwen-flash:** preserve YaRN in batched MTP cache catch-up ([#854](https://github.com/gufo-org/gufo/issues/854)) ([0f34adc](https://github.com/gufo-org/gufo/commit/0f34adcb8972979a3ea2160fea62bea41c7bb00a))
* **qwen38-flash-next:** run Q8_0 inject and alpha/beta weights on their F32 kernels ([#788](https://github.com/gufo-org/gufo/issues/788)) ([7b94a6a](https://github.com/gufo-org/gufo/commit/7b94a6a3fc52de630c15a822a0659a3e25f46bf7))
* **qwen38-flash-next:** start each qfn_mmq stream arena small and grow it in blocks ([#740](https://github.com/gufo-org/gufo/issues/740)) ([1a6655f](https://github.com/gufo-org/gufo/commit/1a6655fcb1c63f7e1e8aae7394e9c903b25ad91f))
* **qwen:** size the Q8_0 prefill GEMM activation scratch for its sum sidecar ([#777](https://github.com/gufo-org/gufo/issues/777)) ([2f10b15](https://github.com/gufo-org/gufo/commit/2f10b15d6deab4b19e7c45583ede120bb28dd2ed))


### Performance

* **qwen-flash:** keep the fused WMMA prefill attention past 262,144 visible tokens ([#866](https://github.com/gufo-org/gufo/issues/866)) ([538f6e4](https://github.com/gufo-org/gufo/commit/538f6e4dcb2d6a9d9574c9d6b001eea33c5e9c37))
* **qwen:** run split 9-15-row K-quant prefill GEMM calls as one masked 16-row pass ([#779](https://github.com/gufo-org/gufo/issues/779)) ([1fc829e](https://github.com/gufo-org/gufo/commit/1fc829eaef81a7fa26a3d3dfc3380c2eba80b99e))

## [0.26.0](https://github.com/gufo-org/gufo/compare/v0.25.0...v0.26.0) (2026-10-28)


### Features

* **embedding:** support native audio embeddings ([#819](https://github.com/gufo-org/gufo/issues/819)) ([1c62f0a](https://github.com/gufo-org/gufo/commit/1c62f0a9f96aec33c8128bf652eff312bdf56f90))
* **serve:** add llama-server's /apply-template ([#821](https://github.com/gufo-org/gufo/issues/821)) ([5efd8b7](https://github.com/gufo-org/gufo/commit/5efd8b772fc22a96adc9748db0c404434039fb00))
* **serve:** let --cache-ram-bytes turn the RAM cache off ([#783](https://github.com/gufo-org/gufo/issues/783)) ([62f0b96](https://github.com/gufo-org/gufo/commit/62f0b96a7b8ae37c8bfa08fcdca5c15989bf35dd))
* **serve:** select EmbeddingGemma 2 checkpoint prompts by name ([#823](https://github.com/gufo-org/gufo/issues/823)) ([ec4aacb](https://github.com/gufo-org/gufo/commit/ec4aacba29a497f72fb48d4fe246138f593911f5))


### Bug Fixes

* **audio:** drop resident safetensors pages after the TTS and ASR uploads ([#845](https://github.com/gufo-org/gufo/issues/845)) ([f1b6c54](https://github.com/gufo-org/gufo/commit/f1b6c54f1fe6145d40d93b820196974e6110840f))
* **build:** load the patched ROCr from build-tree HIP binaries ([#841](https://github.com/gufo-org/gufo/issues/841)) ([4a4a47c](https://github.com/gufo-org/gufo/commit/4a4a47c131890f417256c13e43e6adc925895ee7))
* **embedding:** accept MP3s without a Xing header and audio in llama.cpp multimodal_data ([#828](https://github.com/gufo-org/gufo/issues/828)) ([e472f83](https://github.com/gufo-org/gufo/commit/e472f8337161f2ca49b36a14c809777b645c0202))
* **qwen-flash:** remove lossy chunked DeltaNet prefill ([#850](https://github.com/gufo-org/gufo/issues/850)) ([c92b19c](https://github.com/gufo-org/gufo/commit/c92b19c5dc7ec12f83d0c2a5603cda78cc200b3e))
* **qwen:** keep model weights in device memory when the heap has room ([#708](https://github.com/gufo-org/gufo/issues/708)) ([5131f34](https://github.com/gufo-org/gufo/commit/5131f348c7372a4588f356ebb421b9be62ba2d7b))
* **rocm:** qualify image, H3, DeepSeek and Qwen models on 10.1 ([#768](https://github.com/gufo-org/gufo/issues/768)) ([c0e0be5](https://github.com/gufo-org/gufo/commit/c0e0be589d287b6935c3f8304e0bc3e63a9f05d5))
* **serve:** accept more than 128 function tools ([#827](https://github.com/gufo-org/gufo/issues/827)) ([b2fdc6a](https://github.com/gufo-org/gufo/commit/b2fdc6ac8ae2b2bca2810b362d1292179207d87f))
* **server:** drain the request before the loading responder closes ([#795](https://github.com/gufo-org/gufo/issues/795)) ([c811b45](https://github.com/gufo-org/gufo/commit/c811b4512a91279d9c62c370850541198d8c357e))


### Performance

* **qwen-flash:** faster Flash-Next prefill with chunked DeltaNet and stream overlap ([#758](https://github.com/gufo-org/gufo/issues/758)) ([538e2fd](https://github.com/gufo-org/gufo/commit/538e2fd7801901da712908ef69fdad510416dd7a))

## [0.25.0](https://github.com/gufo-org/gufo/compare/v0.24.0...v0.25.0) (2026-10-26)


### Features

* **server:** bound Qwen resolution for image_url.detail low ([#774](https://github.com/gufo-org/gufo/issues/774)) ([d8138a0](https://github.com/gufo-org/gufo/commit/d8138a01becd4a1e14bea546d113075c8f087ed2))
* **serve:** truncate over-length embedding inputs on request ([#765](https://github.com/gufo-org/gufo/issues/765)) ([d25b550](https://github.com/gufo-org/gufo/commit/d25b550b28372ba203fea040221d6cd7c2962fec))


### Bug Fixes

* **gcc16:** force-include &lt;format&gt; before HIP headers ([#782](https://github.com/gufo-org/gufo/issues/782)) ([fe9498d](https://github.com/gufo-org/gufo/commit/fe9498d10113201ef0e03fe04425922ca4e15cf6))
* **qwen:** fill device-resident weights from the shard file, not the mapping ([#794](https://github.com/gufo-org/gufo/issues/794)) ([2765d65](https://github.com/gufo-org/gufo/commit/2765d65e192e6db8bd51ee4f24c403d989f1ba5f))
* **windows:** bundle the LLVM OpenMP runtime ([#802](https://github.com/gufo-org/gufo/issues/802)) ([5eedd09](https://github.com/gufo-org/gufo/commit/5eedd09903be374596e630f686bb63aa030f12c4))
* **windows:** preserve concurrent cached PLE reads ([#805](https://github.com/gufo-org/gufo/issues/805)) ([f465f15](https://github.com/gufo-org/gufo/commit/f465f15f324cfba5ea3213667f472ecd06fc3157))


### Performance

* **embedding:** batch concurrent requests on the device ([#778](https://github.com/gufo-org/gufo/issues/778)) ([43deb1e](https://github.com/gufo-org/gufo/commit/43deb1ec1d37cb670f62a9a52fbac64ec281d0ce))
* **qwen:** keep a stable cache boundary after system instructions ([#773](https://github.com/gufo-org/gufo/issues/773)) ([1b8ad79](https://github.com/gufo-org/gufo/commit/1b8ad798a4bc443393754b6676ae6654a624dd0a))
* **qwen:** keep a stable cache boundary after system instructions REVERT ([#815](https://github.com/gufo-org/gufo/issues/815)) ([2479613](https://github.com/gufo-org/gufo/commit/2479613924ced6aab9b1411d0ba84fd00a87b9c7))

## [0.24.0](https://github.com/gufo-org/gufo/compare/v0.23.0...v0.24.0) (2026-10-25)


### Features

* **embeddings:** support image inputs ([#759](https://github.com/gufo-org/gufo/issues/759)) ([f928af5](https://github.com/gufo-org/gufo/commit/f928af54118718e88233c2b1fe608581ae100777))
* **serve:** accept repeated --served-model-name for one text model ([#736](https://github.com/gufo-org/gufo/issues/736)) ([67d1f6a](https://github.com/gufo-org/gufo/commit/67d1f6ac9ee17bb3aada02c83943bd577faab710))


### Bug Fixes

* **serve:** accept neutral llama.cpp sampler fields ([#732](https://github.com/gufo-org/gufo/issues/732)) ([68bfe92](https://github.com/gufo-org/gufo/commit/68bfe921016b9d94fb02f5e5104e84956e921945))
* **serve:** stop counting a connection once its response is sent ([#750](https://github.com/gufo-org/gufo/issues/750)) ([9c01c2f](https://github.com/gufo-org/gufo/commit/9c01c2f9592a10c00a69b4bf5cd876267183c4c0))


### Performance

* **embedding:** run EmbeddingGemma 2 attention on matrix cores ([#770](https://github.com/gufo-org/gufo/issues/770)) ([194db88](https://github.com/gufo-org/gufo/commit/194db882a857ee10c246a6a85cc787948a0028cf))


### Documentation

* **embeddings:** note client settings for LangChain and paperless-ngx ([#785](https://github.com/gufo-org/gufo/issues/785)) ([8c1eeb9](https://github.com/gufo-org/gufo/commit/8c1eeb98ca731af3c1a4d1b7a342e5f031d9a10c))

## [0.23.0](https://github.com/gufo-org/gufo/compare/v0.22.0...v0.23.0) (2026-10-24)


### Features

* **embedding:** serve EmbeddingGemma 2 on /v1/embeddings ([#700](https://github.com/gufo-org/gufo/issues/700)) ([de365fe](https://github.com/gufo-org/gufo/commit/de365fe5050944479db85afb8434ea19b2480e2d))
* **models:** read model weights through the mapped_file leaf ([#738](https://github.com/gufo-org/gufo/issues/738)) ([de43b8a](https://github.com/gufo-org/gufo/commit/de43b8a047735fb296a5d4f1218f1f628cbff5ac))
* **platform:** map GGUF shards through the mapped_file leaf ([#734](https://github.com/gufo-org/gufo/issues/734)) ([5c8bb39](https://github.com/gufo-org/gufo/commit/5c8bb390a40ef7d4482a1112d7b1e3c903003215))


### Performance

* **embedding:** tune GEMMs per shape with hipBLASLt ([#751](https://github.com/gufo-org/gufo/issues/751)) ([6fab9a2](https://github.com/gufo-org/gufo/commit/6fab9a24611b9551f7fa6a0e89bbffe7dd4d678f))
* **qwen-flash:** reduce selector spills and improve sampled drafting ([#742](https://github.com/gufo-org/gufo/issues/742)) ([d4eaaad](https://github.com/gufo-org/gufo/commit/d4eaaad438a498bf9ba541afe3d655f70dd4196d))
* **qwen38_flash_next:** let a lone greedy MTP request use the small draft head ([#733](https://github.com/gufo-org/gufo/issues/733)) ([cc5f405](https://github.com/gufo-org/gufo/commit/cc5f405a7322a5503f19c7d677c49b4e2ebc8351))
* **qwen38_flash_next:** let greedy requests with penalties or constraints use the small draft head ([#739](https://github.com/gufo-org/gufo/issues/739)) ([41d9346](https://github.com/gufo-org/gufo/commit/41d93463f829fdbef2eb1bb5d21658e080d00489))


### Documentation

* **agents:** describe where Windows portability code lives ([#754](https://github.com/gufo-org/gufo/issues/754)) ([f66dff9](https://github.com/gufo-org/gufo/commit/f66dff9ee18d06998c959cd5a0d547eb6cfcb26a))

## [0.22.0](https://github.com/gufo-org/gufo/compare/v0.21.0...v0.22.0) (2026-10-23)


### Features

* **platform:** add the net leaf ([#711](https://github.com/gufo-org/gufo/issues/711)) ([7c81965](https://github.com/gufo-org/gufo/commit/7c8196527ad02ac4c585a32b1131fab7e70509d0))
* **platform:** add the publish and prefault leaves ([#729](https://github.com/gufo-org/gufo/issues/729)) ([ddc31dc](https://github.com/gufo-org/gufo/commit/ddc31dc7685101b1d2336328a293b72fab0bed70))
* **platform:** add the shutdown_signal leaf ([#713](https://github.com/gufo-org/gufo/issues/713)) ([79c2dcc](https://github.com/gufo-org/gufo/commit/79c2dcc56f00c69d4085e52bde6d290b74a99ccd))


### Bug Fixes

* **cache:** free RAM before writing oversized checkpoints to disk ([#677](https://github.com/gufo-org/gufo/issues/677)) ([8a79230](https://github.com/gufo-org/gufo/commit/8a79230617490ff374b38edc002a8e68d241cf68))
* **qwen38-flash-next:** give each HIP stream its own qfn_mmq scratch arena ([#707](https://github.com/gufo-org/gufo/issues/707)) ([68ff41a](https://github.com/gufo-org/gufo/commit/68ff41a86f1e76bfd61ca85e47722ae78c17f05e))
* **qwen38-flash-next:** sum BF16 indexer projections in K order for every token ([#714](https://github.com/gufo-org/gufo/issues/714)) ([6c8b2ff](https://github.com/gufo-org/gufo/commit/6c8b2ff4c7d6c7c2e00835f84e6d4b4cee1c7226))
* **serve:** accept standard image detail values as automatic detail ([#722](https://github.com/gufo-org/gufo/issues/722)) ([9fa3645](https://github.com/gufo-org/gufo/commit/9fa36451facdf2b231d52afec72670a0fe2543b5))


### Performance

* **qwen38_flash_next:** price unseeded sampled MTP drafts at the decoding occupancy ([#703](https://github.com/gufo-org/gufo/issues/703)) ([1167a94](https://github.com/gufo-org/gufo/commit/1167a94475ad888534a99c9fb72401636cd9f7e7))

## [0.21.0](https://github.com/gufo-org/gufo/compare/v0.20.0...v0.21.0) (2026-10-22)


### Features

* **platform:** add the os_info leaf ([#709](https://github.com/gufo-org/gufo/issues/709)) ([3aa068b](https://github.com/gufo-org/gufo/commit/3aa068b419e6272482298c1c6daccafb122764fa))
* **qwen-flash:** opt-in YaRN context extension ([#350](https://github.com/gufo-org/gufo/issues/350)) ([2947624](https://github.com/gufo-org/gufo/commit/2947624b9e65f52d4b4fdd96297f39e040a0ed24))


### Bug Fixes

* **bench:** stop the benchmark server when startup is interrupted ([#702](https://github.com/gufo-org/gufo/issues/702)) ([53ebb51](https://github.com/gufo-org/gufo/commit/53ebb51ed0c0b24dbe7c1e35dce6c97d82740bfe))


### Performance

* **qwen:** reduce Flash-Next sampled decoding overhead ([#699](https://github.com/gufo-org/gufo/issues/699)) ([e060aee](https://github.com/gufo-org/gufo/commit/e060aeed923730b74ea3f4116c3c39de55741370))

## [0.20.0](https://github.com/gufo-org/gufo/compare/v0.19.0...v0.20.0) (2026-10-21)


### Features

* **cache:** add Qwen 27B AR and DFlash2 cache continuation ([#540](https://github.com/gufo-org/gufo/issues/540)) ([da5d5a2](https://github.com/gufo-org/gufo/commit/da5d5a2b237c654bc0523e33fdee10465240da0c))


### Bug Fixes

* **rocm:** let DeepSeek V4 Flash load when weights exceed the device pool ([#609](https://github.com/gufo-org/gufo/issues/609)) ([a7ca5f0](https://github.com/gufo-org/gufo/commit/a7ca5f0fc143203219dc71e079683d16642c6f15))
* **serve:** answer Expect: 100-continue before reading the body ([#686](https://github.com/gufo-org/gufo/issues/686)) ([f020bd3](https://github.com/gufo-org/gufo/commit/f020bd3a037d58aa42138ca11fa895524e43cdd6))
* **serve:** report no content for whitespace between parallel tool calls ([#676](https://github.com/gufo-org/gufo/issues/676)) ([9a9717c](https://github.com/gufo-org/gufo/commit/9a9717c1dae67a2623ba862b775bd9ba24633e0a))


### Performance

* **cache:** avoid repeated resets and full checkpoint lookups ([#680](https://github.com/gufo-org/gufo/issues/680)) ([887c38a](https://github.com/gufo-org/gufo/commit/887c38a17896d7c01095dfd0cf4b990378442846))
* **qwen-flash:** prefetch n-gram rows across cache checkpoints ([#683](https://github.com/gufo-org/gufo/issues/683)) ([62c840e](https://github.com/gufo-org/gufo/commit/62c840ee71cf203f2d1d0078f010bb0fec49b759))
* **qwen38_flash_next:** take the vector-load small projection path for F16 and BF16 weights ([#681](https://github.com/gufo-org/gufo/issues/681)) ([ae9ec69](https://github.com/gufo-org/gufo/commit/ae9ec6918350a97f78eeb680ae4ebf8fc0e9ad86))

## [0.19.0](https://github.com/gufo-org/gufo/compare/v0.18.0...v0.19.0) (2026-10-20)


### Features

* **serve:** report model, build, context, sessions and vision in /props ([#669](https://github.com/gufo-org/gufo/issues/669)) ([4862410](https://github.com/gufo-org/gufo/commit/4862410edc6852305e3b0f1b226332591fc56948))


### Bug Fixes

* **ci:** refresh the release app token after waiting for release checks ([#665](https://github.com/gufo-org/gufo/issues/665)) ([270b533](https://github.com/gufo-org/gufo/commit/270b53338829d25ea05dab633fb924621d9168f9))
* **ds4:** stop the batched greedy DSpark frontier before an accepted EOS ([#668](https://github.com/gufo-org/gufo/issues/668)) ([1b0a5a8](https://github.com/gufo-org/gufo/commit/1b0a5a845f18ad67fde0920d44785c2ffa1bd7d5))
* **qwen-flash:** store d*sum(q) as the q8_1 block sum ([#667](https://github.com/gufo-org/gufo/issues/667)) ([86730bd](https://github.com/gufo-org/gufo/commit/86730bda292fc15d8fbbb37cc89e1268431f3b48))


### Performance

* **qwen-flash:** let sampled requests use the small MTP draft head on multi-session servers ([#655](https://github.com/gufo-org/gufo/issues/655)) ([b6a671c](https://github.com/gufo-org/gufo/commit/b6a671c813f6ff35d9a2a0d2a57f59dad870c1a4))
* **qwen27b:** run verification attention rows &gt; 1 as wave64 with shared per-head steps ([#660](https://github.com/gufo-org/gufo/issues/660)) ([d1830de](https://github.com/gufo-org/gufo/commit/d1830de7df21815ace54ecc76df738ed04e7d5c7))
* **qwen38_flash_next:** price greedy MTP drafts at the decoding occupancy ([#664](https://github.com/gufo-org/gufo/issues/664)) ([2caf2a8](https://github.com/gufo-org/gufo/commit/2caf2a82f5620d8de77661cb64e5af1bed044a89))


### Documentation

* note Claude Code is unsupported with Qwen ([#672](https://github.com/gufo-org/gufo/issues/672)) ([8775189](https://github.com/gufo-org/gufo/commit/877518953c153b2aac57f7b77fc904e8540b1fde))

## [0.18.0](https://github.com/gufo-org/gufo/compare/v0.17.1...v0.18.0) (2026-10-19)


### Features

* **serve:** honor the Messages thinking budget ([#524](https://github.com/gufo-org/gufo/issues/524)) ([295f26c](https://github.com/gufo-org/gufo/commit/295f26ce63e93b288a47b1bb54d8d823a93e8c0d))
* **serve:** prepare the structured-output vocabulary before serving ([#638](https://github.com/gufo-org/gufo/issues/638)) ([e773094](https://github.com/gufo-org/gufo/commit/e77309421b0013d44d62ec0824be63c057a970e5))


### Bug Fixes

* **cache:** keep disk-cache snapshots out of the page cache ([#477](https://github.com/gufo-org/gufo/issues/477)) ([bff0eec](https://github.com/gufo-org/gufo/commit/bff0eec6f1eaaa5847d00712787153a3de78a4a0))
* **ci:** keep the devlab report when later jobs start ([#659](https://github.com/gufo-org/gufo/issues/659)) ([fbfc712](https://github.com/gufo-org/gufo/commit/fbfc712586c8972b2209bd6c13c69c8146311b81))
* **qwen-flash:** pin square-accumulation order in all HcCombineMoeF16Kernel instantiations ([#624](https://github.com/gufo-org/gufo/issues/624)) ([43b829d](https://github.com/gufo-org/gufo/commit/43b829d4dee5574d66fbd499640e56f40cbf4baa))
* **qwen:** reuse historical image preprocessing ([#645](https://github.com/gufo-org/gufo/issues/645)) ([f948ddd](https://github.com/gufo-org/gufo/commit/f948ddd371bf2a3f7360b7069fc703badbbc07ed))
* **serve:** reclaimable page cache is available in cgroup space ([#637](https://github.com/gufo-org/gufo/issues/637)) ([9e1afaa](https://github.com/gufo-org/gufo/commit/9e1afaaa4da0f36e3638ac88bf12b054d2a1114a))
* **tools:** preserve optional arguments in native calls ([#643](https://github.com/gufo-org/gufo/issues/643)) ([a802cc7](https://github.com/gufo-org/gufo/commit/a802cc77c795e26388e45cacec94aafcd69d12b4))


### Performance

* **flash-next:** reduce prompt and decode stalls ([#653](https://github.com/gufo-org/gufo/issues/653)) ([3462aa9](https://github.com/gufo-org/gufo/commit/3462aa96d0c02da3a6a511e0be197e186bd9f36a))
* **qwen:** fork the recurrent state across two buffers instead of copying it ([#650](https://github.com/gufo-org/gufo/issues/650)) ([95ba1ea](https://github.com/gufo-org/gufo/commit/95ba1eae63f62fd8a4576f6313ffa6be05f1e83b))

## [0.17.1](https://github.com/gufo-org/gufo/compare/v0.17.0...v0.17.1) (2026-10-18)


### Bug Fixes

* **cache:** reject capacity retries before reading payloads ([#636](https://github.com/gufo-org/gufo/issues/636)) ([778061d](https://github.com/gufo-org/gufo/commit/778061d453ff4cf863c47059f8ea63142c7f5ca1))
* **inference:** reduce Flash-Next cache and cold-prompt stalls ([#633](https://github.com/gufo-org/gufo/issues/633)) ([1f97092](https://github.com/gufo-org/gufo/commit/1f97092333af10f29887b098d9cb8a041610004a))


### Performance

* **qwen-flash:** copy repeated context into MTP drafts ([#613](https://github.com/gufo-org/gufo/issues/613)) ([8497711](https://github.com/gufo-org/gufo/commit/8497711eb154ecff55ef4119a01ace214149e276))
* **qwen-flash:** cut prefill and decode attention cost at depth ([#626](https://github.com/gufo-org/gufo/issues/626)) ([5a1669a](https://github.com/gufo-org/gufo/commit/5a1669a6c15129917a4e91b77bd36ddaa3e7b0d8))

## [0.17.0](https://github.com/gufo-org/gufo/compare/v0.16.0...v0.17.0) (2026-10-17)


### Features

* **serve:** prepare the Qwen vision sidecar before serving ([#616](https://github.com/gufo-org/gufo/issues/616)) ([0604e9e](https://github.com/gufo-org/gufo/commit/0604e9ebc41388ab610ed0bed198e49ef96a6a82))


### Bug Fixes

* **cache:** bound publication waits by observed prefill cost ([#621](https://github.com/gufo-org/gufo/issues/621)) ([e8e508f](https://github.com/gufo-org/gufo/commit/e8e508f51826c86d567ed3b7ea6bf2b1eaeb1ab5))
* **cache:** let disk eviction wait for startup orphan reclamation ([#625](https://github.com/gufo-org/gufo/issues/625)) ([78248de](https://github.com/gufo-org/gufo/commit/78248de23cc279b1a5d4443cef816a6059bde189))
* **serve:** keep the decimal spelling of integer JSON numbers ([#614](https://github.com/gufo-org/gufo/issues/614)) ([22e3676](https://github.com/gufo-org/gufo/commit/22e36769f9b25a57963a9215003eae0f5f9c15d6))
* **serve:** preserve cache reuse when tool choice changes ([#623](https://github.com/gufo-org/gufo/issues/623)) ([23d970d](https://github.com/gufo-org/gufo/commit/23d970d0ca0ef694dafec64131269f9c24590940))


### Performance

* **qwen-flash:** compact sparse attention selections once per row ([#622](https://github.com/gufo-org/gufo/issues/622)) ([baf5a1b](https://github.com/gufo-org/gufo/commit/baf5a1bbab5b99a8278c4869122fd173b205671b))

## [0.16.0](https://github.com/gufo-org/gufo/compare/v0.15.1...v0.16.0) (2026-10-16)


### Features

* **serve:** keep /health answering while the model and disk tier load ([#610](https://github.com/gufo-org/gufo/issues/610)) ([f6ca085](https://github.com/gufo-org/gufo/commit/f6ca085a5091eed23541cde6fa1ff282cbd4c68b))


### Performance

* **cache:** reduce long-context checkpoint overhead ([#615](https://github.com/gufo-org/gufo/issues/615)) ([f8be547](https://github.com/gufo-org/gufo/commit/f8be5474228095dd0eec6cec14cbc6ba7f070f90))
* **qwen-flash:** score MTP drafts over request vocabulary ([#603](https://github.com/gufo-org/gufo/issues/603)) ([51a8b00](https://github.com/gufo-org/gufo/commit/51a8b00d9dc5360688fc8642df94dfe1387ec2ca))


### Code Refactoring

* **serve:** move tool-call dialect parsing next to its renderers ([#592](https://github.com/gufo-org/gufo/issues/592)) ([b6ba33d](https://github.com/gufo-org/gufo/commit/b6ba33d48c7a2749a2e0b98e891a22e27d17cbdb))

## [0.15.1](https://github.com/gufo-org/gufo/compare/v0.15.0...v0.15.1) (2026-10-15)


### Bug Fixes

* **cache:** avoid artifact hashing for RAM-only Flash-Next ([#602](https://github.com/gufo-org/gufo/issues/602)) ([43ad9a5](https://github.com/gufo-org/gufo/commit/43ad9a5a7133dabc820a66a825247331c5503bf4))
* **cache:** repair flash-next functional cache regressions ([#596](https://github.com/gufo-org/gufo/issues/596)) ([ec69aa3](https://github.com/gufo-org/gufo/commit/ec69aa328ea78f00090c42a78034cc012eae151e))

## [0.15.0](https://github.com/gufo-org/gufo/compare/v0.14.0...v0.15.0) (2026-10-13)


### Features

* **serve:** accept IPv6 listen addresses ([#585](https://github.com/gufo-org/gufo/issues/585)) ([a690704](https://github.com/gufo-org/gufo/commit/a690704b99ce7f8b962e1b6004c07c7af24e0ce3))


### Bug Fixes

* **cache:** pin Flash-Next cache pages without compacting host memory ([#589](https://github.com/gufo-org/gufo/issues/589)) ([10c40b0](https://github.com/gufo-org/gufo/commit/10c40b0d09b6a58f0932c1f73e08318647b75474))
* **serve:** accept response schemas without additionalProperties ([#582](https://github.com/gufo-org/gufo/issues/582)) ([c406e40](https://github.com/gufo-org/gufo/commit/c406e40e97fcee008e47e3447b71f82066def6a7))


### Performance

* **qwen-flash:** speed up wide prefill kernels ([#571](https://github.com/gufo-org/gufo/issues/571)) ([a33e989](https://github.com/gufo-org/gufo/commit/a33e989cf49e533e3cb591a9f0483c67c590ba50))

## [0.14.0](https://github.com/gufo-org/gufo/compare/v0.13.0...v0.14.0) (2026-10-13)


### Features

* **cache:** wire Flash-Next serving to the component cache ([#573](https://github.com/gufo-org/gufo/issues/573)) ([058d6e8](https://github.com/gufo-org/gufo/commit/058d6e80c21089b8e3af76b6ae3c7b31a01d541f))
* **rocm:** managed-alloc fallback ([#460](https://github.com/gufo-org/gufo/issues/460)) ([248d902](https://github.com/gufo-org/gufo/commit/248d902e206be118216d8a3627718824816b0ab2))


### Documentation

* update readme ([#574](https://github.com/gufo-org/gufo/issues/574)) ([8d4e1a2](https://github.com/gufo-org/gufo/commit/8d4e1a2b74c94752b9b16b1dda153cbf52638443))

## [0.13.0](https://github.com/gufo-org/gufo/compare/v0.12.0...v0.13.0) (2026-10-12)


### Features

* **serve:** exit as device_lost when generation stops making progress ([#541](https://github.com/gufo-org/gufo/issues/541)) ([2b4daed](https://github.com/gufo-org/gufo/commit/2b4daede679e4fd46cc77e5658606306ed5ed2f0))


### Bug Fixes

* **serve:** accept a boolean or null stream on compatibility routes ([#544](https://github.com/gufo-org/gufo/issues/544)) ([ccf3463](https://github.com/gufo-org/gufo/commit/ccf3463f028bc97e5082cb2c612cf40da9cf77c4))
* **serve:** honor cache_prompt on raw completion routes ([#557](https://github.com/gufo-org/gufo/issues/557)) ([956f3d6](https://github.com/gufo-org/gufo/commit/956f3d62386a80d327aea9610310fef105c31b95))


### Performance

* **qwen-flash:** use 128 n-gram readers as documented ([#551](https://github.com/gufo-org/gufo/issues/551)) ([f37fb01](https://github.com/gufo-org/gufo/commit/f37fb012281bbd58054b1082933153bbec303106))


### Documentation

* **cache:** warn that the automatic RAM budget ignores later co-resident servers ([#556](https://github.com/gufo-org/gufo/issues/556)) ([113d42f](https://github.com/gufo-org/gufo/commit/113d42fbfecd57b3b18126a22e62a04dd4a4b51d))
* **qwen-flash:** record rejected fork prefill kernels ([#565](https://github.com/gufo-org/gufo/issues/565)) ([1834991](https://github.com/gufo-org/gufo/commit/1834991317745b095ea42fc21370d594fabd519c))

## [0.12.0](https://github.com/gufo-org/gufo/compare/v0.11.0...v0.12.0) (2026-10-11)


### Features

* **cache:** add Flash-Next continuation adapter ([#536](https://github.com/gufo-org/gufo/issues/536)) ([95d7619](https://github.com/gufo-org/gufo/commit/95d76191e9d2cd434bc13defb971bf26e3c9e3f0))
* **serve:** accept image blocks in Messages user turns and tool results ([#510](https://github.com/gufo-org/gufo/issues/510)) ([6a1b136](https://github.com/gufo-org/gufo/commit/6a1b136aba5982e5a35c628824f2380280766d46))
* **serve:** implement /v1/messages/count_tokens ([#512](https://github.com/gufo-org/gufo/issues/512)) ([8ca0c4a](https://github.com/gufo-org/gufo/commit/8ca0c4a0b06310b522cb045a0ed820e635204845))


### Bug Fixes

* **json:** keep mixed string and number enum values reachable ([#535](https://github.com/gufo-org/gufo/issues/535)) ([d8efa54](https://github.com/gufo-org/gufo/commit/d8efa542cf5a991bf5fd293cba2602e8605529ac))
* **qwen:** keep Flash-Next snapshots within device headroom ([#549](https://github.com/gufo-org/gufo/issues/549)) ([eada056](https://github.com/gufo-org/gufo/commit/eada0564b000a8e630118d10dbdd5bfcd6dc13d7))
* **serve:** exclude cache reads from Messages input_tokens ([#530](https://github.com/gufo-org/gufo/issues/530)) ([2a3b09e](https://github.com/gufo-org/gufo/commit/2a3b09e187208c3895eee7391ca0a6a3179a2efc))
* **serve:** keep listening WebSocket clients connected past the idle timeout ([#527](https://github.com/gufo-org/gufo/issues/527)) ([15ecb0c](https://github.com/gufo-org/gufo/commit/15ecb0c2ce5d98e49423a2cab7eb148754488d44))
* **serve:** name max_completion_tokens in its Chat validation error ([#545](https://github.com/gufo-org/gufo/issues/545)) ([fc760f2](https://github.com/gufo-org/gufo/commit/fc760f2075cf6b812089794b69feaa66597cd8af))
* **serve:** refuse images before reading when model is text-only ([#550](https://github.com/gufo-org/gufo/issues/550)) ([3323e7c](https://github.com/gufo-org/gufo/commit/3323e7c789e7cdf56466602e032e24e8c01df0a8))
* **serve:** reject HTTP header names that are not tokens ([#533](https://github.com/gufo-org/gufo/issues/533)) ([da827bd](https://github.com/gufo-org/gufo/commit/da827bd244fe277913bd9f98801b0117e02748ac))
* **serve:** report non-string models and documented reasoning efforts in Chat errors ([#546](https://github.com/gufo-org/gufo/issues/546)) ([8fa2369](https://github.com/gufo-org/gufo/commit/8fa2369f3de015a2281f86428b4b1eac30078c50))
* **serve:** stream native tool-call arguments incrementally ([#534](https://github.com/gufo-org/gufo/issues/534)) ([0377339](https://github.com/gufo-org/gufo/commit/037733911b8526b45ddcdf35df96508eea4fe25b))


### Documentation

* **cache:** note the final user turn an unchanged retry prefills ([#552](https://github.com/gufo-org/gufo/issues/552)) ([d03c8fc](https://github.com/gufo-org/gufo/commit/d03c8fcc8309e949357f9bba8d6a5fc1a1eebd3f))
* **server:** allow top_p zero and scope cache_prompt to its endpoints ([#548](https://github.com/gufo-org/gufo/issues/548)) ([d0f7c3a](https://github.com/gufo-org/gufo/commit/d0f7c3a023a11af81161264eeb24e9a97aa7498a))

## [0.11.0](https://github.com/gufo-org/gufo/compare/v0.10.0...v0.11.0) (2026-10-10)


### Features

* **cache:** add committed HIP backing and transfer pools ([#504](https://github.com/gufo-org/gufo/issues/504)) ([e6c850d](https://github.com/gufo-org/gufo/commit/e6c850d3df61578bf878db2ad1fc96266d8bc07d))
* **cache:** define disk manifests and metadata startup index ([#507](https://github.com/gufo-org/gufo/issues/507)) ([9024101](https://github.com/gufo-org/gufo/commit/9024101b12a59ffe8e067dfad25250236f57d1b9))
* **cache:** preserve borrowed rows while slots are idle ([#505](https://github.com/gufo-org/gufo/issues/505)) ([525d9c4](https://github.com/gufo-org/gufo/commit/525d9c4dbd4b126ed092bad2c736382392a8a4a1))
* **cache:** publish checkpoints with crash-safe recovery ([#509](https://github.com/gufo-org/gufo/issues/509)) ([d65addf](https://github.com/gufo-org/gufo/commit/d65addfb0ea246726640f1d149c6960fca5adbb9))
* **cache:** select and evict resident and durable checkpoints ([#517](https://github.com/gufo-org/gufo/issues/517)) ([92aaed5](https://github.com/gufo-org/gufo/commit/92aaed5d30cd82e5730e43be3501775b77c26e5e))
* **cache:** stream checkpoints through bounded transfer pieces ([#515](https://github.com/gufo-org/gufo/issues/515)) ([081e8a0](https://github.com/gufo-org/gufo/commit/081e8a048afe6611517fcac86c6c2e759f45e021))


### Bug Fixes

* **cache:** keep a live frontier when a branch restores its borrowed checkpoint ([#476](https://github.com/gufo-org/gufo/issues/476)) ([7def5ad](https://github.com/gufo-org/gufo/commit/7def5adcb8b2e13262eeed8bfc98d81a040cd84f))
* **ci:** match GitHub anchors and relative links in the docs check ([#528](https://github.com/gufo-org/gufo/issues/528)) ([b869dd0](https://github.com/gufo-org/gufo/commit/b869dd056f6d068839858c96eb34c20d2479fcf7))
* **ci:** require exact dependency inventory rows ([#531](https://github.com/gufo-org/gufo/issues/531)) ([3f53952](https://github.com/gufo-org/gufo/commit/3f53952e9ee68e3a64828a752d7bbac322135a58))
* **gguf:** decode 8- and 16-bit integer metadata arrays ([#532](https://github.com/gufo-org/gufo/issues/532)) ([3fac1bb](https://github.com/gufo-org/gufo/commit/3fac1bb51c97ef3606bf0bc662bf778344414cb4))
* **qwen-image:** stage weight uploads through pinned buffers ([#499](https://github.com/gufo-org/gufo/issues/499)) ([eb91daa](https://github.com/gufo-org/gufo/commit/eb91daa2b8ae2b2e35c11dc26c1cb08becb972cf))
* **serve:** log the cause of generic generation failures ([#520](https://github.com/gufo-org/gufo/issues/520)) ([b0af357](https://github.com/gufo-org/gufo/commit/b0af357b34a7b34055a155eb77168a4b10d6b0b2))
* **serve:** preserve images in tool results ([#506](https://github.com/gufo-org/gufo/issues/506)) ([5f0b194](https://github.com/gufo-org/gufo/commit/5f0b19403b1b9cecb018db2c39b9272daf6c0ab2))


### Performance

* **qwen-flash:** faster decode kernels ([#518](https://github.com/gufo-org/gufo/issues/518)) ([7e4621c](https://github.com/gufo-org/gufo/commit/7e4621c37079ab1bc62c1fd07ca03c37b85831cc))


### Documentation

* **cache:** mark implemented cards done in the card index ([#526](https://github.com/gufo-org/gufo/issues/526)) ([a41e88d](https://github.com/gufo-org/gufo/commit/a41e88da229441f31b49cef5ea1cbfc5f2704dc3))


### Code Refactoring

* **cache:** add coherent prefix index and lookup ([#500](https://github.com/gufo-org/gufo/issues/500)) ([e17e2d1](https://github.com/gufo-org/gufo/commit/e17e2d1dd1d05c0be14f0e9cc309a82f510de68d))
* **cache:** add common adapter contracts and fake adapter ([#493](https://github.com/gufo-org/gufo/issues/493)) ([c875a5b](https://github.com/gufo-org/gufo/commit/c875a5bd37eb390b1e08383459882085ce193a3b))
* **cache:** add resource ledger and transactional reservations ([#496](https://github.com/gufo-org/gufo/issues/496)) ([c8d3ab5](https://github.com/gufo-org/gufo/commit/c8d3ab550d20df3e5b3d244318e8c4757625dd5a))
* **cache:** add shared chunks and checkpoint provenance ([#498](https://github.com/gufo-org/gufo/issues/498)) ([087c192](https://github.com/gufo-org/gufo/commit/087c192d9f74b8557646699d6fc55bc23b37f25e))
* **cache:** add slot leases and transactional mutation guards ([#501](https://github.com/gufo-org/gufo/issues/501)) ([7035ebb](https://github.com/gufo-org/gufo/commit/7035ebbf70489bdc469dc1c701fea5295757297e))
* **cache:** port retention policy and replayable events ([#503](https://github.com/gufo-org/gufo/issues/503)) ([51ceefc](https://github.com/gufo-org/gufo/commit/51ceefc1989cb8689008628f64c1d3b988df7d5c))

## [0.10.0](https://github.com/gufo-org/gufo/compare/v0.9.1...v0.10.0) (2026-10-09)


### Features

* **serve:** support tools and streaming on /v1/messages ([#469](https://github.com/gufo-org/gufo/issues/469)) ([50900eb](https://github.com/gufo-org/gufo/commit/50900eb717925cc8e85ed952e1a75e522958a7f6))


### Performance

* **ds4:** keep the 8-row IQ2 gate/up tiles out of scratch ([#482](https://github.com/gufo-org/gufo/issues/482)) ([e9b0f0b](https://github.com/gufo-org/gufo/commit/e9b0f0b34b41b1968dcf6eb2f215cbfd53ae4ebe))
* **qwen-flash:** accelerate prefill and MTP catch-up ([#485](https://github.com/gufo-org/gufo/issues/485)) ([fd747a5](https://github.com/gufo-org/gufo/commit/fd747a51951ccd09eda20de5c34313670dc9b9d3))
* **qwen-image:** unroll the fused attention value halves ([#481](https://github.com/gufo-org/gufo/issues/481)) ([b2438a4](https://github.com/gufo-org/gufo/commit/b2438a4a12717cd0970b46bb293875eaf31d9839))


### Documentation

* **cache:** add cache redesign implementation cards ([#489](https://github.com/gufo-org/gufo/issues/489)) ([d221a01](https://github.com/gufo-org/gufo/commit/d221a01c74052737a04148ef86a47e1db3e270b7))
* **cache:** propose continuation cache redesign RFC ([#488](https://github.com/gufo-org/gufo/issues/488)) ([b3facce](https://github.com/gufo-org/gufo/commit/b3facce1180e4bb44ac25c8f8a0fee348ae36da9))

## [0.9.1](https://github.com/gufo-org/gufo/compare/v0.9.0...v0.9.1) (2026-10-08)


### Bug Fixes

* **cache:** drop the fixed 1 GiB cap on automatic disk staging ([#473](https://github.com/gufo-org/gufo/issues/473)) ([b39c530](https://github.com/gufo-org/gufo/commit/b39c530e70e87f4340e2230a155fd16d066d19f3))


### Performance

* **hip:** keep prefill GEMMs spill-free on clang 23 ([#459](https://github.com/gufo-org/gufo/issues/459)) ([f17e37b](https://github.com/gufo-org/gufo/commit/f17e37b8bb7df5fb83ea7ce6d4dc4ef6d6677253))
* **qwen-flash:** 4096-token prefill chunks with an overlapped n-gram gather ([#470](https://github.com/gufo-org/gufo/issues/470)) ([47b6391](https://github.com/gufo-org/gufo/commit/47b639159315fcdba17e6a144d67e273de9ead6e))


### Code Refactoring

* **qwen:** centralize control-token literals in one header ([#464](https://github.com/gufo-org/gufo/issues/464)) ([7701ba7](https://github.com/gufo-org/gufo/commit/7701ba769f454a580ffcbaa29538d65e7f33b38c))

## [0.9.0](https://github.com/gufo-org/gufo/compare/v0.8.1...v0.9.0) (2026-10-07)


### Features

* **server:** add opt-in --trace for text request content ([#458](https://github.com/gufo-org/gufo/issues/458)) ([ba97a2b](https://github.com/gufo-org/gufo/commit/ba97a2b33f3ab0ca3864b9b7b51c62dff199268f))


### Bug Fixes

* **cache:** exclude free CMA pages from the automatic RAM budget ([88d2139](https://github.com/gufo-org/gufo/commit/88d213943e4f97c292f1561ccae32bb42e2b35c3))
* **cache:** keep learned branch points under RAM pressure ([#466](https://github.com/gufo-org/gufo/issues/466)) ([7da04cd](https://github.com/gufo-org/gufo/commit/7da04cd37f70eb1c455fae7ceb2306f0cbbf4173))
* **serve:** default the per-client queue cap to --max-pending ([#467](https://github.com/gufo-org/gufo/issues/467)) ([04205d4](https://github.com/gufo-org/gufo/commit/04205d44611fdccca2be0ae70e685894fbd0d19a))
* **server:** hoist mid-conversation system messages to the leading block ([#449](https://github.com/gufo-org/gufo/issues/449)) ([05688f9](https://github.com/gufo-org/gufo/commit/05688f94aec4ecae21ea9be0d9eb5c6516e18829))


### Performance

* **qwen-flash:** reduce prefill work at long context ([#463](https://github.com/gufo-org/gufo/issues/463)) ([33d1b20](https://github.com/gufo-org/gufo/commit/33d1b208a72e9664fdc1267ae1c0d465cfb9b8f9))
* **qwen:** avoid flash-next prompt checkpoint copies ([#445](https://github.com/gufo-org/gufo/issues/445)) ([82711d8](https://github.com/gufo-org/gufo/commit/82711d8c8ceb8bda9024914b6e7ac8495ba41742))

## [0.8.1](https://github.com/gufo-org/gufo/compare/v0.8.0...v0.8.1) (2026-10-06)


### Bug Fixes

* **server:** keep tool calls in native model syntax ([#441](https://github.com/gufo-org/gufo/issues/441)) ([21d6e64](https://github.com/gufo-org/gufo/commit/21d6e64f137f6bcbc5a8bf63f900cab648188df7))
* **server:** remove leading answer blank lines after reasoning ([#446](https://github.com/gufo-org/gufo/issues/446)) ([4ec92f2](https://github.com/gufo-org/gufo/commit/4ec92f2d48bf594503f06917a5d96e9da2978aa7))
* **vision:** accept image histories within model context ([#447](https://github.com/gufo-org/gufo/issues/447)) ([167bad6](https://github.com/gufo-org/gufo/commit/167bad69e8ac45f0fdf4bb376959a10caca2844c))

## [0.8.0](https://github.com/gufo-org/gufo/compare/v0.7.1...v0.8.0) (2026-10-05)


### Features

* OpenAI Responses compatibility ([#434](https://github.com/gufo-org/gufo/issues/434)) ([d921a4b](https://github.com/gufo-org/gufo/commit/d921a4bd956424241e3e050cf981023b5b81e475))

## [0.7.1](https://github.com/gufo-org/gufo/compare/v0.7.0...v0.7.1) (2026-10-05)


### Bug Fixes

* **cache:** keep the stable checkpoint before replaced trailing user context ([#407](https://github.com/gufo-org/gufo/issues/407)) ([3d73237](https://github.com/gufo-org/gufo/commit/3d732377e5ac257fa3f1a59f57a17163e65763b5))
* **serve:** accept the reasoning fields Claude Code sends to /v1/messages ([#405](https://github.com/gufo-org/gufo/issues/405)) ([56383be](https://github.com/gufo-org/gufo/commit/56383be0718ea0ce203fc42a55581304f0bbc253))
* **serve:** preserve active disk-cache writes during startup ([#392](https://github.com/gufo-org/gufo/issues/392)) ([207bb4e](https://github.com/gufo-org/gufo/commit/207bb4e0bf6cd0c666674794ec1f0dcf0eb49cb9))
* **serve:** reclaim output capacity from abandoned streams ([#394](https://github.com/gufo-org/gufo/issues/394)) ([d85fb0f](https://github.com/gufo-org/gufo/commit/d85fb0fcd3fb906ea845f6e1404222d686b74e07))
* **server:** end DeepSeek tool output after the call block ([#397](https://github.com/gufo-org/gufo/issues/397)) ([0df6ba3](https://github.com/gufo-org/gufo/commit/0df6ba3e1b5eade79782aacac559a02ea5468c2b))
* **server:** keep DeepSeek client markup as content, as llama.cpp does ([#420](https://github.com/gufo-org/gufo/issues/420)) ([a72fc1e](https://github.com/gufo-org/gufo/commit/a72fc1e58c8d4784e7b824b4aad93a76b5a197b1))
* **server:** keep tool-call framing out of assistant content ([#400](https://github.com/gufo-org/gufo/issues/400)) ([d910b92](https://github.com/gufo-org/gufo/commit/d910b92f9d722ee4a0ed8770c16749dea472afe2))
* **server:** preserve literal reasoning tags when thinking is disabled ([#391](https://github.com/gufo-org/gufo/issues/391)) ([6c0d493](https://github.com/gufo-org/gufo/commit/6c0d493eb3cbcbc8571648260d952a3198fab784))


### Performance

* **qwen-flash:** faster prefill projections, attention and indexer ([#421](https://github.com/gufo-org/gufo/issues/421)) ([653a318](https://github.com/gufo-org/gufo/commit/653a31830447be5068a448a0284e43669d52f436))
* **sampling:** skip vocabulary blocks that cannot change the selected tokens ([#415](https://github.com/gufo-org/gufo/issues/415)) ([b945d0a](https://github.com/gufo-org/gufo/commit/b945d0afdb26e4b790b8cb260762105e167ee1a3))


### Code Refactoring

* **serve:** keep Messages reasoning parsers together ([#428](https://github.com/gufo-org/gufo/issues/428)) ([c3f4a9c](https://github.com/gufo-org/gufo/commit/c3f4a9c26031b04f34b84a96f4d8cfc8f4337ad2))

## [0.7.0](https://github.com/gufo-org/gufo/compare/v0.6.0...v0.7.0) (2026-10-04)


### Features

* **serve:** learn shared-prefix boundaries in the RAM cache ([#386](https://github.com/gufo-org/gufo/issues/386)) ([2ba3be2](https://github.com/gufo-org/gufo/commit/2ba3be24039186e00d2cecdb969f99ad695e1161))
* **serve:** let an explicit RAM cache limit exceed the automatic budget ([#384](https://github.com/gufo-org/gufo/issues/384)) ([53c5906](https://github.com/gufo-org/gufo/commit/53c590649295edf63abcc06117231cdc890b69c7))
* **serve:** report live sessions and llama.cpp-compatible metrics ([#389](https://github.com/gufo-org/gufo/issues/389)) ([1b4e682](https://github.com/gufo-org/gufo/commit/1b4e6825f2cf6fa2203af3b4b3596bf25e4bfa4e))
* **server:** export speculative verification round metrics ([#403](https://github.com/gufo-org/gufo/issues/403)) ([8bdde80](https://github.com/gufo-org/gufo/commit/8bdde807e57fadfe57f4a1005707559ae6afc82f))


### Bug Fixes

* **server:** detect idle GPU loss and defer streaming success ([#406](https://github.com/gufo-org/gufo/issues/406)) ([6a9ea9f](https://github.com/gufo-org/gufo/commit/6a9ea9f263de4598a4c49954f10c5d285bcf7635))
* **server:** parse tool output using the admitted request format ([#393](https://github.com/gufo-org/gufo/issues/393)) ([c33e050](https://github.com/gufo-org/gufo/commit/c33e050eced6389852617994fe7349367df4c900))
* **server:** reuse replayed tool turns with union and typed arguments ([#404](https://github.com/gufo-org/gufo/issues/404)) ([ea06418](https://github.com/gufo-org/gufo/commit/ea064189976242f33f54bac92be6e0cdbd33fc48))

## [0.6.0](https://github.com/gufo-org/gufo/compare/v0.5.0...v0.6.0) (2026-10-03)


### Features

* **serve:** share in-flight prefixes between concurrent requests ([#382](https://github.com/gufo-org/gufo/issues/382)) ([c1eba3d](https://github.com/gufo-org/gufo/commit/c1eba3de7ffc1f71c9ad6e395138f9bf89ddcc7b))


### Bug Fixes

* **serve:** exit and report device_lost when the GPU context is lost ([#390](https://github.com/gufo-org/gufo/issues/390)) ([ee2bff3](https://github.com/gufo-org/gufo/commit/ee2bff34d8cbb95a29f8abe85e046dd49382b5c9))
* **server:** improve error messaging on streaming generation failure ([#385](https://github.com/gufo-org/gufo/issues/385)) ([bf60539](https://github.com/gufo-org/gufo/commit/bf605399477b694c19adb6313952ecbf0986d8be))
* **server:** preserve JSON string ownership during tool recovery ([#396](https://github.com/gufo-org/gufo/issues/396)) ([2c6a106](https://github.com/gufo-org/gufo/commit/2c6a1064f39a4d3ea0b8d92efea0beedf18150f1))
* **serve:** separate Messages thinking blocks and accept the thinking field ([#380](https://github.com/gufo-org/gufo/issues/380)) ([b27f1ec](https://github.com/gufo-org/gufo/commit/b27f1ec0189e5410028029f249915dfa8813b749))

## [0.5.0](https://github.com/gufo-org/gufo/compare/v0.4.0...v0.5.0) (2026-10-02)


### Features

* **server:** accept WebP and other spellings of image data URLs ([#352](https://github.com/gufo-org/gufo/issues/352)) ([d707143](https://github.com/gufo-org/gufo/commit/d707143223c52b91da3f0fb231ba85ac3eab247c))


### Bug Fixes

* **cache:** keep cache reuse advancing as conversations grow ([#358](https://github.com/gufo-org/gufo/issues/358)) ([9afdd48](https://github.com/gufo-org/gufo/commit/9afdd4802fbe4f4afeb5607a8cc4da905f8e4d70))
* **cache:** keep cached conversations independent of execution sessions ([#369](https://github.com/gufo-org/gufo/issues/369)) ([d7cf7ee](https://github.com/gufo-org/gufo/commit/d7cf7ee4b8e3a506ee1ec9c301e8a3efd10c6c94))
* **cache:** retain prefixes across conversation history edits ([#362](https://github.com/gufo-org/gufo/issues/362)) ([68e8475](https://github.com/gufo-org/gufo/commit/68e8475dbdf9dcddbe0a3ea645646b453b0bb89c))
* **qwen-image:** prevent source-noise reuse in image edits ([#377](https://github.com/gufo-org/gufo/issues/377)) ([1071b36](https://github.com/gufo-org/gufo/commit/1071b361eb69e561125543382ebbf3f212c2cc5a))
* **server:** advertise loaded model input modalities ([#367](https://github.com/gufo-org/gufo/issues/367)) ([5451525](https://github.com/gufo-org/gufo/commit/54515255300de99a8cbbae192d25b42959b5c973))
* **server:** keep literal tool markers inside constrained reasoning ([#361](https://github.com/gufo-org/gufo/issues/361)) ([2ab0c4b](https://github.com/gufo-org/gufo/commit/2ab0c4b70ffec6be8c306a6ed299acef76c903e7))
* **server:** preserve native tool schemas and historical calls ([#373](https://github.com/gufo-org/gufo/issues/373)) ([594a623](https://github.com/gufo-org/gufo/commit/594a623913b4109e4499885e9f73ed4d4ad3698e))


### Performance

* **serve:** skip checkpoints that barely advance a prefix ([#348](https://github.com/gufo-org/gufo/issues/348)) ([93af45d](https://github.com/gufo-org/gufo/commit/93af45d48a712d2c14105ef5a9347942e2260f14))

## [0.4.0](https://github.com/gufo-org/gufo/compare/v0.3.0...v0.4.0) (2026-10-01)


### Features

* **serve:** expose live token and request metrics ([#351](https://github.com/gufo-org/gufo/issues/351)) ([03d7c72](https://github.com/gufo-org/gufo/commit/03d7c727c48c62960549ef5f27cd2ea9897c873e))
* **serve:** report cache eviction and retained snapshot capacity ([#353](https://github.com/gufo-org/gufo/issues/353)) ([bda078c](https://github.com/gufo-org/gufo/commit/bda078c3c3b087bd4bf5a9b09f4fd38653eb2e94))
* **server:** make log verbosity configurable with --log-level ([#319](https://github.com/gufo-org/gufo/issues/319)) ([6a32726](https://github.com/gufo-org/gufo/commit/6a32726068f21f94db0761edba1da00eefe99c4b))
* **server:** support llama-server return_progress on streaming completions ([#344](https://github.com/gufo-org/gufo/issues/344)) ([741722b](https://github.com/gufo-org/gufo/commit/741722b04eb474b3d75c7e2c0a4d727ae21f6577))


### Bug Fixes

* **qwen-flash:** preserve seeded MTP replay across cache reuse ([#330](https://github.com/gufo-org/gufo/issues/330)) ([a917b79](https://github.com/gufo-org/gufo/commit/a917b790df8d5fd98205abddd3b7c1afd0ca9458))
* **serve:** preserve native tool calls during constrained decoding ([#324](https://github.com/gufo-org/gufo/issues/324)) ([b26de0d](https://github.com/gufo-org/gufo/commit/b26de0d30caa363cc6694bddd094af9bd88ec62b))
* **server:** keep SSE streams alive during generation ([#334](https://github.com/gufo-org/gufo/issues/334)) ([c6e1069](https://github.com/gufo-org/gufo/commit/c6e10690c7532a99257b58319ca619a52351ddca))


### Performance

* **qwen-flash:** accelerate greedy penalties and fix sampling ranges ([#332](https://github.com/gufo-org/gufo/issues/332)) ([7e450e8](https://github.com/gufo-org/gufo/commit/7e450e8c0bc5458d056b34675e6d7f844d0ef23f))


### Documentation

* explain how the KV cache works in gufo ([#360](https://github.com/gufo-org/gufo/issues/360)) ([446cb14](https://github.com/gufo-org/gufo/commit/446cb141f8b312befdbfb58945c01db3897ba09a))

## [0.3.0](https://github.com/gufo-org/gufo/compare/v0.2.0...v0.3.0) (2026-09-30)


### Features

* **cli:** print startup banner on interactive commands ([#323](https://github.com/gufo-org/gufo/issues/323)) ([f783fed](https://github.com/gufo-org/gufo/commit/f783fedb9bea2ec7de941f6da4e02f4a4596b29e))


### Documentation

* update readme with link to gufo forks ([#327](https://github.com/gufo-org/gufo/issues/327)) ([8eedee6](https://github.com/gufo-org/gufo/commit/8eedee6fd904b8e6812f740f777fe84940f341c5))

## [0.2.0](https://github.com/gufo-org/gufo/compare/v0.1.1...v0.2.0) (2026-09-29)


### Features

* **sampling:** use official text-model defaults ([#282](https://github.com/gufo-org/gufo/issues/282)) ([eb91584](https://github.com/gufo-org/gufo/commit/eb915840ffb62a8ec4b5c1adb41b04b5c1c75892))


### Bug Fixes

* **serve:** bound hardware compute queues per server ([#317](https://github.com/gufo-org/gufo/issues/317)) ([9da89d6](https://github.com/gufo-org/gufo/commit/9da89d64b03c13f76085f6221074e927f9d91472))
* **server:** accept dotted and namespaced tool names ([#314](https://github.com/gufo-org/gufo/issues/314)) ([fee9d2a](https://github.com/gufo-org/gufo/commit/fee9d2a4c17ea2ff43d36672d9e693029bb810d4))

## [0.1.1](https://github.com/gufo-org/gufo/compare/v0.1.0...v0.1.1) (2026-09-28)


### Bug Fixes

* **server:** handle repeated tool-call parameters ([30392d5](https://github.com/gufo-org/gufo/commit/30392d5bbe96dc925f81e955d9e0285f4351ff34))

## [0.1.0] - 2026-09-28

Initial public development release for AMD Strix Halo (`gfx1151`).

### Features

- Native text inference and OpenAI-compatible serving for Qwen3.8 27B,
  Qwen3.8 Flash-Next and DeepSeek V4 Flash.
- Speech recognition with Qwen3-ASR and speech synthesis and voice cloning
  with Qwen3-TTS.
- Image generation with Qwen-Image-2.1 and experimental MiniMax H3
  video/audio generation.
- Continuous batching, request cancellation and conversation caching as
  first-class serving workloads.
- Reproducible Nix and CMake production builds specialized for Strix Halo.

### Performance

- Model-owned HIP kernels and speculative decoding paths for DFlash2, MTP and
  DSpark, with published matched quality and performance reports.

[0.1.0]: https://github.com/gufo-org/gufo/releases/tag/v0.1.0
