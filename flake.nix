{
  description = "gufo - Gufo Engine for AMD RDNA 3/3.5 APUs (gfx1151 Strix Halo, gfx1150 Strix Point, gfx1103 Phoenix/Hawk Point)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # ROCm 10.1.0 / HIP Clang 24. gufo.cachix.org serves the math libraries
    # for the targets the package builds (gfx1150 and gfx1151; the gfx1103
    # kernels of the pinned closure are unconfirmed — the cpp-01 hardware run
    # is the gate).
    nixpkgs-rocm10.url = "github:gufo-org/nixpkgs/1a6ba8bc6f744f7a843d025e46bc9911b4b6c37d";
    # Reference ASR/TTS runtime for benchmark comparisons; exposes a
    # ROCm gfx1151 package tuned for Strix Halo.
    audio-cpp = {
      url = "github:0xShug0/audio.cpp";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # thunderbolt-ibverbs, the USB4 RDMA driver of a two-machine pair, with
    # its H2H tool and thunderbolt patches; used by nixosModules.usb4-rdma.
    donnerkeule = {
      url = "github:gufo-org/donnerkeule";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  # Prebuilt outputs that cache.nixos.org lacks (patched ROCr, gufo, the
  # gfx1151 reference builds and the ROCm Python tools).
  nixConfig = {
    extra-substituters = [ "https://gufo.cachix.org" ];
    extra-trusted-public-keys = [
      "gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE="
    ];
  };

  outputs =
    { self, nixpkgs, nixpkgs-rocm10, audio-cpp, rust-overlay, donnerkeule }:
    let
      # Strix Halo is a Linux x86-64-only target (see README non-goals).
      forAllSystems = nixpkgs.lib.genAttrs [ "x86_64-linux" ];
      releaseVersion =
        let
          value = builtins.replaceStrings [ "\n" "\r" ] [ "" "" ] (
            builtins.readFile ./version.txt
          );
        in
        assert builtins.match "[0-9]+\\.[0-9]+\\.[0-9]+" value != null;
        value;
      revision = self.shortRev or self.dirtyShortRev or "dirty";

      # Reuse the cached ROCm closure, including its matching compiler/runtime.
      # Python and general dependencies stay on the nixos-unstable input.
      rocmPkgs = forAllSystems (system: import nixpkgs-rocm10 { inherit system; });
      pkgs = forAllSystems (system: import nixpkgs {
        inherit system;
        overlays = [ rust-overlay.overlays.default (_final: _prev: {
          rocmPackages = rocmPkgs.${system}.rocmPackages_10;
        }) ];
      });

      rustToolchains = forAllSystems (system:
        pkgs.${system}.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml
      );

      # The package runs on the RDNA 3.5 parts and the RDNA 3 APU: Gufo's
      # kernels and the ROCm math libraries carry gfx1103 (Phoenix/Hawk
      # Point), gfx1150 (Strix Point) and gfx1151 (Strix Halo) code objects,
      # and the HIP runtime loads those of the GPU it finds. Each part's code
      # is compiled exactly as a single-target build would.
      gpuTargets = [ "gfx1103" "gfx1150" "gfx1151" ];
      rocmRdna = forAllSystems (
        system:
        pkgs.${system}.rocmPackages.overrideScope (
          _final: prev: { clr = prev.clr.override { localGpuTargets = gpuTargets; }; }
        )
      );

      gufoPackages = forAllSystems (
        system:
        pkgs.${system}.callPackage ./.devops/nix/scope.nix {
          inherit revision gpuTargets;
          rustToolchain = rustToolchains.${system};
          rocmPackages = rocmRdna.${system};
        }
      );

      llamaReferences = forAllSystems (
        system: pkgs.${system}.callPackage ./.devops/nix/llama-cpp-reference.nix {
          rocmPackages = pkgs.${system}.rocmPackages.gfx1151;
        }
      );

      alexnetWeights = system:
        pkgs.${system}.fetchurl {
          url = "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth";
          hash = "sha256-e+W+eRFZRysfvzxpeW98sw3KethGbC33AFjDcRbN7gI=";
        };

      alexnetTorchHome = system:
        pkgs.${system}.runCommand "torchvision-alexnet-cache" { } ''
          mkdir -p "$out/hub/checkpoints"
          ln -s ${alexnetWeights system} \
            "$out/hub/checkpoints/alexnet-owt-7be5be79.pth"
        '';

      # Model reference and client-validation tools; never a transitive
      # dependency of the server (see tools/README.md for the offline toolchain).
      # Unified python313 + torchWithRocm: every Strix Halo box ships ROCm, so
      # the single toolchain serves CPU flows and the --device cuda
      # reference forward alike. Built from plain nixos-unstable, without the
      # ROCm 10.1 overlay, so torchWithRocm and its ROCm closure come from
      # cache.nixos.org.
      pythonTools = system:
        let pt = nixpkgs.legacyPackages.${system}.python313; in
        pt.withPackages (
          ps:
          let
            # Nixpkgs' default torchvision/lpips closures use CPU torch.
            # Override both edges so evaluation has one ROCm torch derivation.
            # The default target list includes gfx1151; keep it so the cached
            # build is used.
            torchRocm = ps.torchWithRocm;
            torchvisionRocm = ps.torchvision.override {
              torch = torchRocm;
            };
            lpipsRocm = ps.lpips.override {
              torch = torchRocm;
              torchvision = torchvisionRocm;
            };
            accelerateRocm = ps.accelerate.override {
              torch = torchRocm;
            };
          in
          [
            torchRocm
            torchvisionRocm
            ps.transformers
            accelerateRocm
            ps.safetensors
            ps.huggingface-hub
            ps.requests
            ps.openai # official SDK for local API compatibility checks
            ps.jsonschema # independent structured-output schema oracle
            lpipsRocm
            ps.numpy
            ps.av # official video decoder oracle
            ps.librosa # pinned official EmbeddingGemma audio decoder oracle
            ps.scipy
            ps.matplotlib # benchmark charts (tools/bench/model-bench.py render)
          ]
        );
      allChecks = forAllSystems (
        system:
        let
          pkgsSys = pkgs.${system};
          rustToolchain = rustToolchains.${system};
          root = toString ./.;
          mkFilteredSource =
            {
              directories ? [ ],
              files ? [ ],
              # Regular expressions over relative paths; a pattern names its
              # parent directories too.
              patterns ? [ ],
            }:
            pkgsSys.lib.cleanSourceWith {
              src = ./.;
              filter =
                path: _type:
                let
                  pathString = toString path;
                  relativePath = pkgsSys.lib.removePrefix "${root}/" pathString;
                in
                pathString == root
                || builtins.elem relativePath files
                || builtins.any (
                  file: pkgsSys.lib.hasPrefix "${relativePath}/" file
                ) files
                || builtins.any (
                  directory:
                  relativePath == directory
                  || pkgsSys.lib.hasPrefix "${directory}/" relativePath
                  || pkgsSys.lib.hasPrefix "${relativePath}/" directory
                ) directories
                || builtins.any (pattern: builtins.match pattern relativePath != null) patterns;
            };

          formatSource = mkFilteredSource {
            directories = [
              "include"
              "src"
              "tests"
            ];
            files = [
              ".clang-format"
              "tools/ci/check-format.py"
            ];
          };

          staticAnalysisSource = mkFilteredSource {
            directories = [
              "include"
              "cmake"
              "src"
            ];
            files = [
              ".clang-format"
              ".clang-tidy"
              "CMakeLists.txt"
              "rust-toolchain.toml"
              "Cargo.toml"
              "Cargo.lock"
              "extensions.lock"
            ];
          };

          testSource = mkFilteredSource {
            directories = [
              "examples/extension_template"
              "include"
              "schemas"
              "cmake"
              "src"
              "tests"
              "tools"
              # Installed with gufo.
              "licenses"
            ];
            files = [
              ".clang-format"
              "CMakeLists.txt"
              "CMakePresets.json"
              "rust-toolchain.toml"
              "Cargo.toml"
              "Cargo.lock"
              "extensions.lock"
              "AGENTS.md"
              "docs/internal/releasing.md"
              "docs/models/README.md"
              "README.md"
              "LICENSE"
              "NOTICE"
              "THIRD_PARTY_NOTICES.md"
              "tools/prof/prof.py"
              "tools/bench/speculative-corpus.py"
            ];
            # The README memory column the infrastructure generator checks
            # comes from each model's benchmarks.json; the release page also
            # reads those of the Loom packages.
            patterns = [ "docs(/internal(/(models|loom)(/[^/]+(/benchmarks\\.json)?)?)?)?" ];
          };

          benchmarksSource = mkFilteredSource {
            directories = [
              "docs/internal/loom"
              "docs/internal/models"
              "schemas"
              "tools/gufo"
            ];
            files = [
              "tests/functional/fixtures/audio/clear-english-voice.wav"
              "tests/tools/benchmarks_test.py"
              "tools/ci/check-benchmarks.py"
            ];
            # The extension manifests name each model's published drafter.
            patterns = [ "src(/models(/[^/]+(/extension\\.json)?)?)?" ];
          };

          h3ManifestSource = mkFilteredSource {
            directories = [
              "tools/gufo"
            ];
            files = [
              "tests/tools/test_h3_manifest.py"
              "tools/h3/gufo-h3-manifest.py"
            ];
          };

          h3QualitySource = mkFilteredSource {
            directories = [
              "tools/gufo"
            ];
            files = [
              "src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
              "src/models/minimax_h3/tests/fixtures/quality-contract-v1.json"
              "tests/tools/h3_cache_control_test.py"
              "tests/tools/h3_denoiser_golden_test.py"
              "tests/tools/h3_latent_quality_test.py"
              "tests/tools/h3_lpips_test.py"
              "tests/tools/h3_preset_quality_test.py"
              "tests/tools/h3_profile_test.py"
              "tests/tools/h3_profile_report_test.py"
              "tests/tools/h3_rng_test.py"
              "tests/tools/test_h3_quality.py"
              "tools/h3/gufo-h3-quality.py"
            ];
          };

          dependencySource = mkFilteredSource {
            files = [
              ".devops/nix/package.nix"
              "flake.nix"
              "THIRD_PARTY_NOTICES.md"
              "tests/tools/check_dependencies_test.py"
              "tools/ci/check-dependencies.py"
            ];
          };

          cargoSetup = (import ./.devops/nix/rust-cargo.nix {
            inherit (pkgsSys) lib rustPlatform;
          }).setup;

          # sccache's local storage supports one server. Build in a private
          # snapshot, then publish immutable entries atomically with rsync.
          # Shared files must be accessible to different Nix build users.
          rustCacheSetup = ''
            if [[ -d /tmp/gufo-rust-cache && -w /tmp/gufo-rust-cache ]]; then
              rust_shared_cache=/tmp/gufo-rust-cache/objects-v1
              (umask 000; mkdir -p "$rust_shared_cache")
              export SCCACHE_DIR="$TMPDIR/rust-cache"
              mkdir -p "$SCCACHE_DIR"
              rsync -r --exclude='.*' "$rust_shared_cache/" "$SCCACHE_DIR/"
              export SCCACHE_SERVER_UDS="$TMPDIR/sccache.sock"
              export CARGO_INCREMENTAL=0
              export RUSTC_WRAPPER=${pkgsSys.sccache}/bin/sccache
              save_rust_cache() {
                sccache --stop-server || true
                # rsync renames complete temporary files into place. Never
                # replace another builder's entry for the same compiler key.
                (umask 000; rsync -r --ignore-existing --chmod=ugo=rwX \
                  "$SCCACHE_DIR/" "$rust_shared_cache/") || true
              }
              trap save_rust_cache EXIT
            fi
          '';

          # rust-toolchain.toml pins the toolchain that builds Gufo; the
          # workspace rust-version is the oldest one it promises to build with.
          msrvToolchain = pkgsSys.rust-bin.stable."${
            (builtins.fromTOML (builtins.readFile ./Cargo.toml)).workspace.package.rust-version
          }.0".minimal;

          # compileOnly builds what the check compiles and runs nothing, to
          # fill the compiler caches; warm-caches.yml builds it on main. It
          # renders the check's script unchanged when false. msrv only
          # type-checks the workspace with the oldest supported toolchain.
          mkRustCheck = { compileOnly ? false, msrv ? false }: pkgsSys.runCommand
            (if msrv then "check-rust-msrv" else if compileOnly then "check-rust-compile" else "check-rust") {
            nativeBuildInputs = [ (if msrv then msrvToolchain else rustToolchain) pkgsSys.stdenv.cc pkgsSys.pkg-config pkgsSys.python3 pkgsSys.sccache pkgsSys.rsync ];
            buildInputs = [ pkgsSys.libopus ];
            src = mkFilteredSource {
              # One source list: a new workspace member cannot silently miss CI.
              directories = (builtins.fromTOML (builtins.readFile ./Cargo.toml)).workspace.members;
              files = [
                "rust-toolchain.toml"
                "rustfmt.toml"
                "Cargo.toml"
                "Cargo.lock"
                "tools/ci/check-rust-workspace.py"
                "tests/tools/check_rust_workspace_test.py"
                "tools/ci/check-rust-abi.py"
                "tests/tools/check_rust_abi_test.py"
                "src/serving/program/model/cpp/program_host.hpp"
                # Read by the gufo-eval tests.
                "tests/fixtures/eval/antirez-ds4.json"
                "tests/tooling/eval/extractor-fixtures.json"
                # Read by the gufo-http tests.
                "tests/fixtures/multipart/curl.form"
                "tests/fixtures/multipart/go.form"
                "tests/fixtures/multipart/node.form"
                "tests/fixtures/multipart/requests.form"
                # Read by gufo-testing and the gufo-extension-manager tests.
                "tests/fixtures/tls/ca.pem"
                "tests/fixtures/tls/server.key"
                "tests/fixtures/tls/server.pem"
                "tests/ext/extension_manager/http_client_expected.json"
                # Read by the gufo-text-scheduler tests.
                "tests/fixtures/metrics/text_server.golden"
                # Read by the gufo-audio tests.
                "tests/fixtures/audio/aac-lc.m4a"
                "tests/fixtures/audio/alac.m4a"
                "tests/fixtures/audio/opus.mp4"
                "tests/fixtures/audio/vorbis-first.ogg"
                # Read by the gufo-media-service tests.
                "tests/serving/media/media_jobs.golden"
              ] ++ builtins.concatMap (parent: map (name: "${parent}/${name}/Cargo.toml") (builtins.filter
                (name: builtins.pathExists (./. + "/${parent}/${name}/Cargo.toml"))
                (builtins.attrNames (builtins.readDir (./. + "/${parent}")))))
                [ "src/protocol" "src/formats" "src/platform" "src/runtime" "src/serving" "src/ext" "src/tooling" ];
            };
          } (cargoSetup + rustCacheSetup + ''
            export HOME=$TMPDIR
            cp -r "$src" source
            chmod -R u+w source
            cd source
          '' + (if msrv then ''
            # The pinned toolchain file would select another version.
            rm rust-toolchain.toml
            cargo check --workspace --locked --offline --all-targets
            mkdir -p $out
            echo "PASS: Rust workspace builds with ${msrvToolchain.version}" > $out/result.txt
          '' else if compileOnly then ''
            cargo clippy --workspace --locked --offline --all-targets -- -D warnings
            cargo test --workspace --locked --offline --no-run
            mkdir -p $out
            echo "Compiled the Rust checks; ran no tests" > $out/result.txt
          '' else ''
            python3 tools/ci/check-rust-workspace.py
            python3 tests/tools/check_rust_workspace_test.py
            python3 tools/ci/check-rust-abi.py
            python3 tests/tools/check_rust_abi_test.py
            cargo fmt --all --check
            cargo clippy --workspace --locked --offline --all-targets -- -D warnings
            cargo test --workspace --locked --offline
            mkdir -p $out
            echo "PASS: Rust formatting, clippy and unit tests clean" > $out/result.txt
          ''));

          rustCheck = mkRustCheck { };

          formatCheck = pkgsSys.runCommand "check-format" {
            nativeBuildInputs = [ pkgsSys.clang-tools pkgsSys.python3 ];
            src = formatSource;
          } ''
            cd "$src"
            python3 tools/ci/check-format.py
            mkdir -p $out
            echo "PASS: Formatting check clean" > $out/result.txt
          '';

          staticAnalysisCheck = pkgsSys.runCommand "check-static-analysis" {
            nativeBuildInputs = [
              pkgsSys.stdenv.cc
              pkgsSys.clang-tools
              pkgsSys.cmake
              pkgsSys.ninja
              pkgsSys.pkg-config
              pkgsSys.python3
              pkgsSys.findutils
              gufoPackages.${system}.icu
              pkgsSys.libwebp
              pkgsSys.libopus
              rustToolchain
              gufoPackages.${system}.ffmpeg
              pkgsSys.openssl
            ];
            src = staticAnalysisSource;
          } (cargoSetup + ''
            export HOME=$TMPDIR
            mkdir -p build && cd build
            cmake "$src" -GNinja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DBUILD_TESTING=OFF -DENGINE_ENABLE_HIP=OFF

            python3 - "$src" <<'PY' > tidy-files.txt
            import json
            import sys
            from pathlib import Path

            source_root = Path(sys.argv[1]).resolve()
            database_path = Path("compile_commands.json")
            commands = json.loads(database_path.read_text(encoding="utf-8"))

            unique_commands = {}
            for command in commands:
                source_file = Path(command["file"]).resolve()
                unique_commands.setdefault(str(source_file), command)

            database_path.write_text(
                json.dumps(list(unique_commands.values()), indent=2),
                encoding="utf-8",
            )

            source_dir = source_root / "src"
            for source_file in sorted(Path(path) for path in unique_commands):
                if source_file.suffix == ".cpp" and source_file.is_relative_to(source_dir):
                    print(source_file)
            PY

            tidy_jobs="''${NIX_BUILD_CORES:-1}"
            if [ "$tidy_jobs" -eq 0 ] || [ "$tidy_jobs" -gt 8 ]; then
              tidy_jobs=8
            fi
            xargs -r -n 1 -P "$tidy_jobs" clang-tidy --quiet -p . < tidy-files.txt

            mkdir -p $out
            echo "PASS: clang-tidy static analysis clean" > $out/result.txt
          '');

          dependencyInventoryCheck = pkgsSys.runCommand "check-dependency-inventory" {
            nativeBuildInputs = [ pkgsSys.python3 ];
            src = dependencySource;
          } ''
            cd "$src"
            mkdir -p $out
            python3 tools/ci/check-dependencies.py --json-report $out/dependency-inventory.json
            python3 -B tests/tools/check_dependencies_test.py
            echo "PASS: Dependency inventory clean" > $out/result.txt
          '';

          docsCheck = pkgsSys.runCommand "check-docs" {
            nativeBuildInputs = [ pkgsSys.python3 ];
            src = self;
          } ''
            cd "$src"
            mkdir -p $out
            python3 tools/ci/check-docs.py --root "$src"
            echo "PASS: Documentation check clean" > $out/result.txt
          '';

          devlabRulesCheck = pkgsSys.runCommand "check-devlab-rules" {
            nativeBuildInputs = [ pkgsSys.python3 ];
            src = self;
          } ''
            cd "$src"
            mkdir -p $out
            python3 -B tools/ci/check-devlab-rules.py
            echo "PASS: Every tracked file has a Devlab rule" > $out/result.txt
          '';

          cacheWorkflowsCheck = pkgsSys.runCommand "check-cache-workflows" {
            nativeBuildInputs = [ pkgsSys.python3 pkgsSys.jq ];
            src = self;
          } ''
            cd "$src"
            mkdir -p $out
            python3 -B tests/tools/cache_workflows_test.py
            echo "PASS: Workflows follow the cache budget" > $out/result.txt
          '';

          benchmarksCheck = pkgsSys.runCommand "check-benchmarks" {
            nativeBuildInputs = [ pkgsSys.python3 pkgsSys.git ];
            src = benchmarksSource;
          } ''
            cd "$src"
            mkdir -p $out
            python3 tools/ci/check-benchmarks.py --root "$src"
            HOME=$TMPDIR python3 -B tests/tools/benchmarks_test.py
            echo "PASS: Benchmark results valid and rendered" > $out/result.txt
          '';

          h3ManifestCheck = pkgsSys.runCommand "check-h3-manifest" {
            nativeBuildInputs = [ pkgsSys.python3 ];
            src = h3ManifestSource;
          } ''
            cd "$src"
            python3 tests/tools/test_h3_manifest.py
            mkdir -p $out
            echo "PASS: MiniMax H3 manifest tests clean" > $out/result.txt
          '';

          h3QualityCheck = pkgsSys.runCommand "check-h3-quality" {
            nativeBuildInputs = [
              (pkgsSys.python3.withPackages (ps: [ ps.numpy ]))
            ];
            src = h3QualitySource;
          } ''
            cd "$src"
            python3 tests/tools/test_h3_quality.py
            python3 tests/tools/h3_rng_test.py
            python3 tests/tools/h3_cache_control_test.py
            python3 tests/tools/h3_latent_quality_test.py
            python3 tests/tools/h3_preset_quality_test.py
            python3 tests/tools/h3_profile_test.py
            python3 tests/tools/h3_profile_report_test.py
            mkdir -p $out
            echo "PASS: MiniMax H3 quality-oracle tests clean" > $out/result.txt
          '';

          h3MlQualityCheck = pkgsSys.runCommand "check-h3-ml-quality" {
            nativeBuildInputs = [ (pythonTools system) ];
            src = h3QualitySource;
            TORCH_HOME = "${alexnetTorchHome system}";
          } ''
            cd "$src"
            python3 tests/tools/h3_denoiser_golden_test.py
            python3 tests/tools/h3_lpips_test.py
            mkdir -p $out
            echo "PASS: MiniMax H3 pinned teacher and offline LPIPS clean" > $out/result.txt
          '';

          # As mkRustCheck: compileOnly builds both trees with the check's
          # compiler, flags and paths, so its ccache entries are the check's.
          # sanitizer: the cpu-sanitizer preset's build and the same tests,
          # which .github/workflows/sanitizer.yml runs every night. Line tables
          # alone (-g1) serve its reports and keep the build tree at 11 GB, of
          # the 14 GB a hosted machine guarantees; full debug info takes 12.6 GB.
          mkTestCheck = { compileOnly ? false, sanitizer ? false }: pkgsSys.runCommand
            (if sanitizer then "check-tests-sanitizer" else if compileOnly then "check-tests-compile" else "check-tests") {
            nativeBuildInputs = [
              pkgsSys.stdenv.cc
              pkgsSys.ccache
              pkgsSys.sccache
              pkgsSys.rsync
              pkgsSys.cmake
              pkgsSys.ninja
              pkgsSys.pkg-config
              # Registry installs in the extension module CLI test.
              pkgsSys.git
              # httpx and openai: functional_harness_test imports the
              # functional suites' client modules.
              (pkgsSys.python3.withPackages (ps: [ ps.httpx ps.jsonschema ps.numpy ps.openai ]))
              gufoPackages.${system}.icu
              pkgsSys.libwebp
              pkgsSys.libopus
              rustToolchain
              gufoPackages.${system}.ffmpeg
              pkgsSys.openssl
              # Headers for platform_rdma_abi_test, which checks the RDMA
              # leaf's transcribed libibverbs ABI; nothing links it.
              pkgsSys.rdma-core
              # The NPU runtime links XRT on Linux.
              gufoPackages.${system}.xrt-amdxdna
              pkgsSys.libuuid
              # The loom extension's runtime, which the sandbox cannot build
              # from source (its configure step downloads dependencies).
              gufoPackages.${system}.loom-runtime
            ];
            src = testSource;
          } (cargoSetup + rustCacheSetup + ''
            export HOME=$TMPDIR
            export XILINX_XRT=${gufoPackages.${system}.xrt-amdxdna}/opt/xilinx/xrt
            set -euo pipefail

            # The store source name changes on every revision. base_dir alone
            # rewrites it to ../<hash>-source, which still changes cache keys.
            # Compile a writable copy at a stable sandbox path instead.
            cp -r "$src" source
            chmod -R u+w source
            src="$PWD/source"

            ccache_launcher=
            ccache_dir=/tmp/gufo-ccache
            if [[ -d "$ccache_dir" && -w "$ccache_dir" ]]; then
              export CCACHE_DIR="$ccache_dir"
              export CCACHE_BASEDIR="$PWD"
              export CCACHE_COMPILERCHECK=content
              export CCACHE_MAXSIZE=2G
              export CCACHE_NOHASHDIR=true
              export CCACHE_UMASK=000
              export NIX_CFLAGS_COMPILE="''${NIX_CFLAGS_COMPILE:-} -fdebug-prefix-map=$PWD=."
              ccache_launcher=-DCMAKE_CXX_COMPILER_LAUNCHER=ccache
              ccache --zero-stats
            fi

            mkdir -p build && cd build
            cmake "$src" -GNinja $ccache_launcher ${
              if sanitizer then "-DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS_DEBUG=-g1 -DGUFO_ENABLE_SANITIZERS=ON" else "-DCMAKE_BUILD_TYPE=RelWithDebInfo"
            } -DBUILD_TESTING=ON -DENGINE_ENABLE_HIP=OFF
            cmake --build . --parallel "$NIX_BUILD_CORES"
          '' + pkgsSys.lib.optionalString sanitizer ''
            # UBSan only prints by default; a finding must fail its test.
            export ASAN_OPTIONS=detect_stack_use_after_return=1
            export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
          '' + pkgsSys.lib.optionalString (!compileOnly) ''
            test_jobs="$NIX_BUILD_CORES"
            if [[ "$test_jobs" -eq 0 || "$test_jobs" -gt 4 ]]; then test_jobs=4; fi
            # benchmarks_test reads every model's results under docs/, which
            # this source leaves out so that doc edits do not rebuild the tests;
            # checks.benchmarks runs it on those files.
            ctest --output-on-failure --parallel "$test_jobs" --timeout ${if sanitizer then "1800" else "120"} \
              --label-exclude h3-qualification --exclude-regex '^(serving_bench_test|benchmarks_test)$'

            # Build the real CPU lock-mode executable, using the same source
            # and toolchain. This does not replace shipped HIP qualification.
          '' + pkgsSys.lib.optionalString (!sanitizer) ''
            cmake "$src" -B ../lock-build -GNinja $ccache_launcher -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF -DENGINE_ENABLE_HIP=OFF -DGUFO_EXTENSIONS_FROM_LOCK=ON
            cmake --build ../lock-build --target gufo --parallel "$NIX_BUILD_CORES"
          '' + pkgsSys.lib.optionalString (!compileOnly && !sanitizer) ''
            ../lock-build/gufo diagnose --section extensions --json
            ../lock-build/gufo --version | grep -Fx 'Extension selection: lock'
            # Building gufo alone is enough to install it.
            cmake --install ../lock-build --prefix "$PWD/../lock-install" >/dev/null
            test -s ../lock-install/share/bash-completion/completions/gufo
          '' + ''

            if [[ -n "$ccache_launcher" ]]; then
              ccache --show-stats
            fi

            mkdir -p $out
          '' + (if compileOnly then ''
            echo "Compiled the CPU suite; ran no tests" > $out/result.txt
          '' else ''
            echo "PASS: CPU suite passed" > $out/result.txt
          ''));

          testCheck = mkTestCheck { };


          mkServeCheck =
            let
              evaluationTests = import ./.devops/nix/mk-serve-tests.nix { lib = pkgsSys.lib; };
              # Test command rendering without realizing the GPU package.
              mkServe = args: self.lib.${system}.mkGufoServe (args // { gufo = "/gufo-test"; });
              ttsCmd = mkServe {
                modality = "tts";
                model = "/var/models/qwen3-tts";
                context = 4096;
                port = 9100;
                servedModelName = "voice-test";
              };
              voicesCmd = mkServe {
                modality = "tts";
                model = "/var/models/qwen3-tts";
                voices = {
                  plain = "/var/voices/plain.wav";
                  inline = {
                    wav = "/var/voices/inline.wav";
                    text = "spoken reference line";
                  };
                  sidecarfile = {
                    wav = "/var/voices/file.wav";
                    text = "/var/voices/file.txt";
                  };
                };
              };
              asrCmd = mkServe {
                modality = "asr";
                model = "/var/models/qwen3-asr";
                context = 1024;
              };
              cmd = mkServe {
                model = "/var/models/qwen.gguf";
                context = 4096;
                servedModelName = "qwen-test";
                speculative = "dflash2";
                dflashModel = "/var/models/qwen-draft.gguf";
                port = 9000;
                temperature = 0.8;
                topK = 40;
                draftPolicy = "fixed";
                topP = 0.9;
                minP = 0.05;
                minKeep = 3;
                seed = 123;
                repeatPenalty = 1.1;
                repeatLastN = 32;
                frequencyPenalty = 0.25;
                presencePenalty = 0.5;
                reasoningEffort = "high";
                preserveThinking = "auto";
                cacheDisk = "/var/cache/gufo";
                cacheDiskBytes = 1024;
                cacheDiskStagingBytes = 512;
              };
              dsparkCmd = mkServe {
                model = "/var/models/deepseek41.gguf";
                speculative = "dspark";
                dsparkModel = "/var/models/dspark.gguf";
                draftTokens = 3;
              };
              mtpCmd = mkServe {
                model = "/var/models/qwen-flash.gguf";
                context = 409600;
                enableYarn = true;
                speculative = "mtp";
                mtpModel = "/var/models/mtp.gguf";
                draftTokens = 3;
              };
              imageCmd = mkServe {
                modality = "image";
                model = "/var/models/qwen-image";
                servedModelName = "qwen-image-test";
                port = 9200;
                maxRequestBytes = 33554432;
              };
            in
            pkgsSys.runCommand "check-mk-serve" { } ''
              # Verify the synthesized CLI string contains expected flags and binary path
              cmd_str="${cmd}"
              echo "$cmd_str" | grep -F "/bin/gufo serve"
              echo "$cmd_str" | grep -F -- "--model /var/models/qwen.gguf"
              echo "$cmd_str" | grep -F -- "--context 4096"
              echo "$cmd_str" | grep -F -- "--served-model-name qwen-test"
              echo "$cmd_str" | grep -F -- "--speculative dflash2"
              echo "$cmd_str" | grep -F -- "--dflash-model /var/models/qwen-draft.gguf"
              echo "$cmd_str" | grep -F -- "--draft-policy fixed"
              echo "$cmd_str" | grep -F -- "--port 9000"
              echo "$cmd_str" | grep -F -- "--temperature 0.800000"
              echo "$cmd_str" | grep -F -- "--top-k 40"
              echo "$cmd_str" | grep -F -- "--top-p 0.900000"
              echo "$cmd_str" | grep -F -- "--min-p 0.050000"
              echo "$cmd_str" | grep -F -- "--min-keep 3"
              echo "$cmd_str" | grep -F -- "--seed 123"
              echo "$cmd_str" | grep -F -- "--repeat-penalty 1.100000"
              echo "$cmd_str" | grep -F -- "--repeat-last-n 32"
              echo "$cmd_str" | grep -F -- "--frequency-penalty 0.250000"
              echo "$cmd_str" | grep -F -- "--presence-penalty 0.500000"
              echo "$cmd_str" | grep -F -- "--reasoning-effort high"
              echo "$cmd_str" | grep -F -- "--preserve-thinking auto"
              echo "$cmd_str" | grep -F -- "--cache-disk /var/cache/gufo"
              echo "$cmd_str" | grep -F -- "--cache-disk-bytes 1024"
              echo "$cmd_str" | grep -F -- "--cache-disk-staging-bytes 512"

              tts_str="${ttsCmd}"
              echo "$tts_str" | grep -F -- "--port 9100 tts"
              echo "$tts_str" | grep -F -- "tts --model /var/models/qwen3-tts --served-model-name voice-test --context 4096"

              # Voices take a bare WAV (sidecar transcript) or {wav, text},
              # where text is either the transcript or a path holding it.
              voices_str="${voicesCmd}"
              echo "$voices_str" | grep -F -- "--voice 'plain=/var/voices/plain.wav'"
              echo "$voices_str" | grep -F -- "--voice-text 'inline=spoken reference line'"
              echo "$voices_str" | grep -F -- "--voice-text 'sidecarfile=/var/voices/file.txt'"
              test "$(echo "$voices_str" | grep -o -- '--voice ' | wc -l)" = 3

              asr_str="${asrCmd}"
              echo "$asr_str" | grep -F -- "asr --model /var/models/qwen3-asr --context 1024"

              dspark_cmd="${dsparkCmd}"
              echo "$dspark_cmd" | grep -F -- "--speculative dspark"
              echo "$dspark_cmd" | grep -F -- "--dspark-model /var/models/dspark.gguf"
              echo "$dspark_cmd" | grep -F -- "--draft-tokens 3"
              if echo "$dspark_cmd" | grep -E -- '--mtp-model|--draft-policy'; then
                exit 1
              fi
              mtp_cmd="${mtpCmd}"
              echo "$mtp_cmd" | grep -F -- "--context 409600 --enable-yarn"
              if echo "$cmd_str" | grep -F -- "--enable-yarn"; then
                exit 1
              fi
              echo "$mtp_cmd" | grep -F -- "--speculative mtp"
              echo "$mtp_cmd" | grep -F -- "--mtp-model /var/models/mtp.gguf"
              echo "$mtp_cmd" | grep -F -- "--draft-tokens 3"
              image_str="${imageCmd}"
              echo "$image_str" | grep -F -- "--port 9200"
              echo "$image_str" | grep -F -- "--max-request-bytes 33554432"
              echo "$image_str" | grep -F -- "image --model /var/models/qwen-image --served-model-name qwen-image-test"
              mkdir -p $out
              echo "PASS: mkGufoServe CLI string check passed; ${toString (builtins.length evaluationTests.passed)} metadata evaluation cases" > $out/result.txt
            '';

          mkServeNixosCheck =
            assert import ./.devops/nix/mk-serve-nixos-tests.nix {
              pkgs = pkgsSys;
              defaultPackage = self.packages.${system}.default;
              releasePackage = self.packages.${system}.release;
            };
            pkgsSys.runCommand "check-mk-serve-nixos" { } ''
              mkdir -p $out
              echo "PASS: default/release mkServe NixOS service evaluation" > $out/result.txt
            '';

        in
        {
          format = formatCheck;
          rust = rustCheck;
          rust-msrv = mkRustCheck { msrv = true; };
          static-analysis = staticAnalysisCheck;
          dependency-inventory = dependencyInventoryCheck;
          docs = docsCheck;
          devlab-rules = devlabRulesCheck;
          cache-workflows = cacheWorkflowsCheck;
          benchmarks = benchmarksCheck;
          h3-manifest = h3ManifestCheck;
          h3-quality = h3QualityCheck;
          h3-ml-quality = h3MlQualityCheck;
          tests = testCheck;
          # Compiler-cache warmers, outside `nix flake check`; see packages.
          rust-compile = mkRustCheck { compileOnly = true; };
          tests-compile = mkTestCheck { compileOnly = true; };
          # Nightly, outside `nix flake check`; see packages.
          tests-sanitizer = mkTestCheck { sanitizer = true; };
          model-sync =
            assert import ./.devops/nix/model-sync-tests.nix {
              pkgs = pkgsSys;
              defaultPackage = self.packages.${system}.default;
            };
            pkgsSys.runCommand "check-model-sync" { nativeBuildInputs = [ pkgsSys.python3 ]; } ''
              cp ${./.devops/nix/model-sync-tests.py} model-sync-tests.py
              cp ${./.devops/nix/model-sync.py} model-sync.py
              python3 model-sync-tests.py
              touch $out
            '';
          mk-serve = mkServeCheck;
          mk-serve-nixos = mkServeNixosCheck;
          # Evaluates hosts importing the module and builds its scripts
          # (shellcheck); no kernel is built.
          usb4-rdma =
            let
              scripts = import ./.devops/nix/usb4-rdma/tests.nix {
                pkgs = pkgsSys;
                module = self.nixosModules.usb4-rdma;
              };
            in
            pkgsSys.runCommand "check-usb4-rdma" { } ''
              printf '%s\n' ${pkgsSys.lib.escapeShellArgs scripts} > $out
            '';
        }
      );
    in
    {
      nixosModules.model-sync = import ./.devops/nix/model-sync-module.nix { inherit self; };
      nixosModules.usb4-rdma = import ./.devops/nix/usb4-rdma/module.nix { inherit donnerkeule; };
      lib = {
        inherit releaseVersion revision;
        mkModelSync =
          {
            pkgs,
            gufo ? self.packages.${pkgs.stdenv.hostPlatform.system}.default,
            ...
          }@args:
          pkgs.callPackage ./.devops/nix/mk-model-sync.nix { inherit gufo; } (
            builtins.removeAttrs args [ "pkgs" "gufo" ]
          );
        mkGufoServe =
          {
            pkgs ? null,
            system ? pkgs.system or "x86_64-linux",
            gufo ? self.packages.${system}.default,
            ...
          }@args:
          let
            targetScope = gufoPackages.${system};
            mkServeFn = targetScope.mkServe.override {
              inherit gufo;
            };
            fnArgs = builtins.removeAttrs args [ "pkgs" "system" "gufo" ];
          in
          mkServeFn fnArgs;
        mkServe = self.lib.mkGufoServe;
      } // forAllSystems (system: {
        # gufo loading `extensions` (pinned sources) as modules built against
        # its SDK; `gufo` defaults to the development package.
        withExtensionModules =
          args:
          gufoPackages.${system}.extensionModules.withExtensions
            ({ gufo = self.packages.${system}.default; } // args);
        mkGufoServe =
          args:
          self.lib.mkGufoServe (args // { inherit system; });
        mkServe =
          args:
          self.lib.mkGufoServe (args // { inherit system; });
      });

      checks = forAllSystems (system:
        builtins.removeAttrs allChecks.${system} [
          "h3-manifest" "h3-quality" "h3-ml-quality" "static-analysis"
          "rust-compile" "tests-compile" "tests-sanitizer"
        ]);

      packages = forAllSystems (
        system:
        let
          base = gufoPackages.${system}.gufo;
        in
        {
          default = base;
          # Explicit qualification suites stay out of `nix flake check`.
          inherit (allChecks.${system}) h3-manifest h3-quality h3-ml-quality static-analysis;
          # check-rust and check-tests compiled without running anything, to
          # fill main's compiler caches (docs/internal/ci.md). Never pushed
          # to Cachix: no workflow that pushes builds them.
          check-rust-compile = allChecks.${system}.rust-compile;
          check-tests-compile = allChecks.${system}.tests-compile;
          # check-tests with AddressSanitizer and UndefinedBehaviorSanitizer.
          check-tests-sanitizer = allChecks.${system}.tests-sanitizer;
          # Official artifacts select this output from a tagged source. The
          # default package remains visibly developmental on moving branches.
          release = base.override { inherit releaseVersion; extensionsFromLock = true; };
          # The gpu-test configuration with its assertions, which Devlab's
          # functional correctness runs against (docs: tests/functional/README.md).
          checked = base.override { checked = true; };
          # gufo with its extension SDK, for `gufo extension install`.
          sdk = gufoPackages.${system}.extensionModules.withSdk base;
          release-sdk = gufoPackages.${system}.extensionModules.withSdk
            self.packages.${system}.release;
          # Windows test binaries of the platform leaves and the CPU cache,
          # cross-built here and run on a Windows CI host.
          windows-platform-tests =
            pkgs.${system}.pkgsCross.mingwW64.callPackage ./.devops/nix/windows-platform-tests.nix
              {
                # The build-host ccache from the main package set, which the
                # binary cache already holds.
                inherit (pkgs.${system}) ccache;
              };
          # Optional benchmark packages: excluded from Gufo, the default
          # development shell and hosted checks.
          llama-cpp-reference = llamaReferences.${system}.release;
          llama-cpp-mtp-reference = llamaReferences.${system}.mtp;
          # Experimental HRX HIP runtime and Gufo wrapped to run on it; not
          # part of releases or hosted checks (docs/internal/hrx-migration.md).
          hrx = pkgs.${system}.callPackage ./.devops/nix/hrx {
            rocmPackages = pkgs.${system}.rocmPackages.gfx1151;
          };
          # HRX with Loom's compiler and serving tools for GPU and NPU.
          hrx-loom = self.packages.${system}.hrx.override { withLoom = true; };
          gufo-hrx = pkgs.${system}.callPackage ./.devops/nix/hrx/gufo.nix {
            gufo = base;
            hrx = self.packages.${system}.hrx;
          };
          # XRT with its amdxdna plugin, as the Gufo package links it.
          xrt-amdxdna = gufoPackages.${system}.xrt-amdxdna;
          iron = gufoPackages.${system}.iron;
          # The Loom runtime the loom extension loads.
          loom-runtime = gufoPackages.${system}.loom-runtime;
          # The FFmpeg the Gufo package runs (.devops/nix/ffmpeg.nix).
          ffmpeg = gufoPackages.${system}.ffmpeg;
        }
      );

      devShells = forAllSystems (
        system:
        {
          # Unified toolchain (CPU + ROCm torch): one default shell serves all
          # offline CPU flows and the ROCm reference forward.
          default = pkgs.${system}.mkShell {
            inputsFrom = [ self.packages.${system}.default ];
            packages = [
              (pythonTools system)
              pkgs.${system}.clang-tools
              pkgs.${system}.ffmpeg-headless
              pkgs.${system}.sox
              pkgs.${system}.rocmPackages.gfx1151.rocprofiler-sdk
              pkgs.${system}.sqlite
              # The test presets diff Gufo's hashes against OpenSSL.
              pkgs.${system}.openssl
              # Headers for platform_rdma_abi_test, so the CPU suite compares the
              # RDMA leaf's verbs ABI here too instead of skipping.
              pkgs.${system}.rdma-core
              # Debugging and repository work. The test presets build
              # RelWithDebInfo with assertions, and contributors commit with
              pkgs.${system}.gdb
              pkgs.${system}.git
              pkgs.${system}.ripgrep
              pkgs.${system}.radeontop
              # Compiler cache for the local loop; CMake attaches it as the C
              # and C++ launcher when it is on PATH, as the CPU checks do.
              pkgs.${system}.ccache
              # NPU designs: IRON (mlir-aie) and Peano; CMake compiles the
              # in-tree designs with it (cmake/GufoNpuDesigns.cmake).
              gufoPackages.${system}.iron
              (audio-cpp.packages.${system}.rocm-gfx1151.override {
                rocmPackages = pkgs.${system}.rocmPackages.gfx1151;
              })
            ];
            env = {
              TORCH_HOME = "${alexnetTorchHome system}";
              # CMake finds XRT here, and XRT its amdxdna plugin.
              XILINX_XRT = "${gufoPackages.${system}.xrt-amdxdna}/opt/xilinx/xrt";
              PEANO_INSTALL_DIR = gufoPackages.${system}.iron.peano;
              GUFO_IRON_PYTHON = "${gufoPackages.${system}.iron}/bin/python3";
              # CMake links HIP binaries against the patched ROCr.
              GUFO_ROCR_LIBRARY_DIR = "${self.packages.${system}.default.rocmRuntime}/lib";
              LD_LIBRARY_PATH = pkgs.${system}.lib.makeLibraryPath [
                self.packages.${system}.default.rocmRuntime
                pkgs.${system}.stdenv.cc.cc.lib
                pkgs.${system}.zlib
              ];
            };
            # Cache policy mirrors the CPU check derivations. CCACHE_DIR stays
            # at the user default so a container run can mount it as a volume.
            shellHook = ''
              export CCACHE_BASEDIR="$PWD"
              export CCACHE_COMPILERCHECK=content
              export CCACHE_MAXSIZE=2G
              export CCACHE_NOHASHDIR=true
            '';
          };
        }
      );


    };
}
