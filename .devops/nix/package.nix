{
  lib,
  stdenv,
  cmake,
  ninja,
  runCommand,
  pkg-config,
  makeWrapper,
  removeReferencesTo,
  icu,
  # Only for revisions before the Rust PNG encoder (the CI timing baseline).
  libpng,
  libjpeg,
  libwebp,
  curl,
  libopus,
  libsndfile,
  soxr,
  openssl,
  ffmpeg-headless,
  ccache,
  rustToolchain,
  rustPlatform,
  rocmPackages,
  libuuid,
  # libibverbs, which TP=2 over RDMA loads at run time; tests check the leaf's
  # transcribed verbs ABI against its headers.
  rdma-core,
  python3,
  # XRT with the amdxdna plugin (.devops/nix/xrt): the NPU runtime. Null
  # only for revisions that predate it (the CI timing baseline).
  xrt ? null,
  # The IRON toolchain (.devops/nix/iron): compiles the in-tree NPU designs
  # (src/{platform,families/*,models/*}/npu/kernels) into share/gufo/npu.
  # Null builds without them.
  iron ? null,
  # The Loom runtime (.devops/nix/hrx/loom-runtime.nix) of the loom extension,
  # found through pkg-config. Null builds it from source, which the sandbox
  # cannot download.
  loomRuntime ? null,
  releaseVersion ? null,
  extensionsFromLock ? false,
  extensions ? [ ],
  # Compare scratch memory with tools/ci/kernel-resources.json. The limits hold
  # for the pinned ROCm: turn it off when building with another one.
  kernelResourceCheck ? true,
  # Devlab correctness binary: the gpu-test configuration (BUILD_TESTING=ON),
  # which keeps the serving, memory and cache assertions and the checked Rust
  # profile that the production configuration compiles out.
  checked ? false,
  # With `checked`: CTest labels whose test executables the package also
  # builds and bundles (tools/ci/ctest_bundle.py), for Devlab's GPU runners.
  ctestLabels ? [ ],
  # With `checked`: build every test target as well, the compile check of the
  # GPU tests that no hosted job runs. CI builds it in its own job, so the
  # checked package that Devlab waits for does not wait for test objects.
  buildTests ? false,
  # GPU code objects in the binary; the HIP runtime loads the one that matches
  # the device. rocmPackages must carry kernels for every target listed.
  gpuTargets ? [ "gfx1151" ],
  revision,
  sourceRoot ? ../..,
}:

let
  # Keep SVM available for managed model/state allocations, but prevent
  # compaction of ROCr's queue save areas and HIP's runtime-owned buffers from
  # suspending inference. Before amdgpu DRM 3.64 (Linux 6.16), GEM_VA ignores
  # the VM timeline fields, so waiting on them hangs every VMM map; backport
  # of ROCm/rocm-systems#9821 (issue #2042).
  rocmRuntime = rocmPackages.rocm-runtime.overrideAttrs (old: {
    patches = (old.patches or [ ]) ++ [
      ./patches/rocr-fixed-cwsr-rocm10.patch
      ./patches/rocr-vm-timeline-drm364-rocm10.patch
    ];
  });
  # The CI timing baseline builds an older revision with this definition; before
  # the Cargo workspace, the lockfile sat next to the PNG decoder.
  cargo = import ./rust-cargo.nix {
    inherit lib rustPlatform;
    lockFile =
      if builtins.pathExists (sourceRoot + "/Cargo.lock") then
        sourceRoot + "/Cargo.lock"
      else
        sourceRoot + "/src/core/png_decode/Cargo.lock";
  };
  cargoSetup = cargo.setup;
  # An older revision, as above, has no shell completions.
  hasCompletions = builtins.pathExists (sourceRoot + "/src/cli/src/completions.rs");
  # The CI timing baseline builds an older revision with this definition;
  # before the Rust audio decoder, EmbeddingGemma 2 linked libsndfile and soxr.
  hasRustAudio = builtins.pathExists (sourceRoot + "/src/formats/audio_decode/Cargo.toml");
  # Before the Rust JPEG decoder, every build linked libjpeg-turbo.
  hasRustJpeg = builtins.pathExists (sourceRoot + "/src/formats/jpeg_decode/Cargo.toml");
  # Until its fixtures were committed, the JPEG decoder test wrote its cases
  # and checked them with libjpeg-turbo.
  hasJpegReference = builtins.pathExists (sourceRoot + "/tests/core/jpeg_reference.cpp");
  # Before the Rust PNG encoder, the image service and Qwen-Image linked libpng.
  hasRustPng = builtins.pathExists (sourceRoot + "/src/formats/png/Cargo.toml");
  # Before the Rust HTTP client fetched image URLs, models and the registry,
  # every build linked libcurl.
  hasRustHttp =
    builtins.pathExists (sourceRoot + "/src/formats/media_url/Cargo.toml")
    || builtins.pathExists (sourceRoot + "/src/formats/image/image_fetch.hpp");
  # A store path has no Git metadata. A flake input or fetcher result still
  # names its commit (`dirtyRev` ends in "-dirty") or at least the hash of its
  # tree; a plain path names nothing.
  extensionRevision =
    ext:
    let
      revision =
        if builtins.isAttrs ext then
          ext.rev or ext.dirtyRev or ext.narHash or ext.outputHash or "unknown"
        else
          "unknown";
    in
    if builtins.isString revision && revision != "" && !(lib.hasInfix ";" revision) then
      revision
    else
      "unknown";
  versionLabel = if releaseVersion == null then "development" else releaseVersion;
  packageVersion =
    if releaseVersion == null then "0-unstable-${revision}" else releaseVersion;
  # The CI timing baseline builds an older revision with this definition.
  # Revisions before model extensions have no extensions.lock, keep the eval
  # fixture under the DeepSeek tests and report no extension selection.
  hasExtensions = builtins.pathExists (sourceRoot + "/extensions.lock");
  # Revisions before extension modules have no SDK to install.
  hasExtensionSdk = builtins.pathExists (sourceRoot + "/cmake/GufoExtensionSdk.cmake");
  # Revisions before compressed, DWARF-free device code have no check for it.
  hasDeviceCodeCheck = builtins.pathExists (sourceRoot + "/tools/ci/check-device-code.py");
  # Older revisions build with this definition too, but nothing kept their
  # scratch allowances up to date. Kernels of added extensions are not in the
  # list, so a package with such extensions is not checked.
  hasKernelResourceCheck =
    kernelResourceCheck
    && extensions == [ ]
    && builtins.elem "gfx1151" gpuTargets
    && lib.hasInfix "kernel-resources.json" (builtins.readFile (sourceRoot + "/.devops/nix/package.nix"));
  hasReleaseBuildCheck = builtins.pathExists (sourceRoot + "/tools/ci/check-release-build.py");
  # The check and the bundle reader it imports; the production source has no tools.
  deviceCodeCheck = lib.cleanSourceWith {
    src = sourceRoot + "/tools/ci";
    name = "device-code-check";
    filter = path: _type:
      builtins.elem (baseNameOf path) [
        "check-device-code.py"
        "check-kernel-resources.py"
        "kernel-resources.json"
      ];
  };
  # The NPU designs build as a derivation of their own from this sourceRoot
  # (the CI timing baseline overrides it), so the package build does not
  # recompile them for every source change. Older revisions compile them in
  # the package build, or have none.
  npuDesigns =
    if iron != null && xrt != null && builtins.pathExists (sourceRoot + "/cmake/npu-designs/CMakeLists.txt") then
      import ./npu-designs.nix {
        inherit lib stdenv cmake ninja iron xrt sourceRoot runCommand;
        hostCxx = rocmPackages.llvm.clang;
      }
    else
      null;
  evalFixture =
    if hasExtensions then
      "tests/fixtures/eval/antirez-ds4.json"
    else
      "tests/models/deepseek_v4_flash/fixtures/antirez-ds4.json";
  productionSource = lib.cleanSourceWith {
    src = sourceRoot;
    filter =
      path: _type:
      let
        root = toString sourceRoot;
        pathString = toString path;
        relativePath = lib.removePrefix "${root}/" pathString;
      in
      pathString == root
      || builtins.elem relativePath [ "CMakeLists.txt" "LICENSE" "NOTICE" "THIRD_PARTY_NOTICES.md" "extensions.lock" "rust-toolchain.toml" "Cargo.toml" "Cargo.lock" ]
      || relativePath == "licenses"
      || lib.hasPrefix "licenses/" relativePath
      || relativePath == "cmake"
      || lib.hasPrefix "cmake/" relativePath
      || relativePath == "schemas"
      || lib.hasPrefix "schemas/" relativePath
      || relativePath == "include"
      || lib.hasPrefix "include/" relativePath
      || (
        (relativePath == "src" || lib.hasPrefix "src/" relativePath)
        && !(
          lib.hasInfix "/tests/" "/${relativePath}"
          || lib.hasSuffix "/tests" relativePath
          || lib.hasInfix "/functional/" "/${relativePath}"
          || lib.hasSuffix "/functional" relativePath
          || lib.hasInfix "/tools/" "/${relativePath}"
          || lib.hasSuffix "/tools" relativePath
          || lib.hasInfix "/fixtures/" "/${relativePath}"
          || lib.hasSuffix "/fixtures" relativePath
        )
      )
      # `gufo eval` reads its default dataset at run time and that dataset is
      # core-owned, so exactly one test-tree file is admitted: the core eval
      # fixture. No model test file enters the production derivation.
      # Cargo reads the manifest of every workspace member, so the crate that
      # Rust tests share comes along; nothing builds it.
      || lib.hasPrefix "tests/support/rust" relativePath
      || lib.hasPrefix "${relativePath}/" "tests/support/rust"
      || relativePath == evalFixture
      || lib.hasPrefix "${relativePath}/" evalFixture;
  };
in
assert lib.versions.majorMinor rocmPackages.clr.version == "10.1";
assert ctestLabels == [ ] || checked;
assert !buildTests || checked;
stdenv.mkDerivation ({
  pname = if checked then "gufo-checked" else "gufo";
  version = packageVersion;
  # Test builds configure the test tree, so they need the full source. Named
  # like the production source: a store path unpacks to /build/<hash>-source,
  # which differs on every revision and so misses the compiler cache.
  src = if checked then lib.cleanSourceWith { src = sourceRoot; name = "source"; } else productionSource;
  # The extension SDK pins the build toolchain, so it lives in its own output:
  # the runtime closure stays free of compilers and development libraries.
  outputs = [ "out" ] ++ lib.optional hasExtensionSdk "sdk";

  nativeBuildInputs = [
    cmake
    ninja
    pkg-config
    makeWrapper
    removeReferencesTo
    rustToolchain
    rocmPackages.clr
    # cmake/hip_ccache_device.py, the HIP compiler launcher under ccache.
    python3
  ];

  buildInputs = [
    icu
    libwebp
    libopus
    ffmpeg-headless
    rocmPackages.clr
    rocmPackages.hipblas
    rocmPackages.hipblaslt
    rocmPackages.hipcub
    rocmPackages.rocprim
    rocmPackages.rocwmma
    rocmPackages.rocblas
  ]
  # Only tests link OpenSSL: they diff Gufo's hashes against it.
  ++ lib.optional checked openssl
  # Headers only: platform_rdma_abi_test. Nothing links libibverbs.
  ++ lib.optional checked rdma-core
  ++ lib.optional ((checked && hasJpegReference) || !hasRustJpeg) libjpeg
  ++ lib.optional (!hasRustPng) libpng
  ++ lib.optional (!hasRustHttp) curl
  ++ lib.optionals (!hasRustAudio) [
    libsndfile
    soxr
  ] ++ lib.optionals (xrt != null) [
    xrt
    libuuid
  ] ++ lib.optional (loomRuntime != null) loomRuntime;

  cmakeFlags = [
    "-DCMAKE_BUILD_TYPE=RelWithDebInfo"
    "-DBUILD_TESTING=${if checked then "ON" else "OFF"}"
    "-DGUFO_EXTENSIONS_FROM_LOCK=${if extensionsFromLock then "ON" else "OFF"}"
    "-DGUFO_RELEASE_VERSION=${versionLabel}"
    "-DGUFO_REVISION=${revision}"
    "-DGUFO_FFMPEG_EXECUTABLE=${ffmpeg-headless}/bin/ffmpeg"
    "-DGUFO_FFPROBE_EXECUTABLE=${ffmpeg-headless}/bin/ffprobe"
    "-DCMAKE_HIP_COMPILER=${rocmPackages.llvm.clang}/bin/clang"
    "-DCMAKE_HIP_ARCHITECTURES=${lib.concatStringsSep ";" gpuTargets}"
    # Shipped packages carry no DWARF in GPU code objects; the checked one
    # keeps it, like the gpu-test preset.
    "-DGUFO_DEVICE_DEBUG_INFO=${if checked then "ON" else "OFF"}"
  ] ++ lib.optional (xrt != null) "-DXRT_DIR=${xrt}/opt/xilinx/xrt/share/cmake/XRT"
  ++ lib.optional (npuDesigns != null) "-DGUFO_NPU_PREBUILT_DESIGNS=${npuDesigns}/share/gufo/npu"
  ++ lib.optional (iron != null && npuDesigns == null) "-DGUFO_IRON_PYTHON=${iron}/bin/python3"
  ++ lib.optional hasExtensionSdk "-DGUFO_SDK_INSTALL_DIR=${placeholder "sdk"}/lib/gufo/sdk"
  # Its own build phase keeps Ninja, which nixpkgs selects only for the
  # default one.
  ++ lib.optionals checked [ "-GNinja" "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON" ]
  ++ lib.optionals (extensions != [ ]) [
    "-DGUFO_EXTENSION_DIRS=${lib.concatMapStringsSep ";" (ext: "${ext}") extensions}"
    "-DGUFO_EXTENSION_DIR_REVISIONS=${lib.concatMapStringsSep ";" extensionRevision extensions}"
  ];

  # CI exposes a persistent /tmp/gufo-ccache through extra-sandbox-paths.
  # ccache alone sees only the host pass of a HIP compile, so a change to a
  # header that only the device pass includes would reuse a stale HIP object,
  # including one from the timing baseline. GUFO_CCACHE_HIP compiles HIP
  # through cmake/hip_ccache_device.py, which keys each object on its
  # preprocessed host and device passes. A revision without that launcher
  # (an older timing baseline) ignores the option and compiles HIP uncached.
  preConfigure = cargoSetup + lib.optionalString (iron != null && npuDesigns == null) ''
    export PEANO_INSTALL_DIR=${iron.peano}
  '' + lib.optionalString checked ''
    # Test executables built only from HIP sources link through the HIP
    # compiler's C driver, which adds no C++ runtime. Production links none.
    cmakeFlagsArray+=("-DCMAKE_HIP_STANDARD_LIBRARIES=-lstdc++ -lm")
  '' + ''
    ccache_dir=/tmp/gufo-ccache
    if [[ -d "$ccache_dir" && -w "$ccache_dir" ]]; then
      export CCACHE_DIR="$ccache_dir"
      export CCACHE_COMPILERCHECK=content
      export CCACHE_MAXSIZE=4G
      export CCACHE_NOHASHDIR=true
      export CCACHE_UMASK=000
      cmakeFlagsArray+=(
        "-DGUFO_CCACHE_PROGRAM=${ccache}/bin/ccache"
        "-DGUFO_CCACHE_HIP=ON"
      )
      ${ccache}/bin/ccache --zero-stats
    fi
  '';
  postBuild = ''
    if [[ -n "''${CCACHE_DIR:-}" ]]; then
      ${ccache}/bin/ccache --show-stats
    fi
  '';

  # The vendored crate sources must never reach a runtime closure (panic
  # locations name them unless remapped, see rust-cargo.nix).
  disallowedRequisites = lib.optional (cargo.vendor != null) cargo.vendor;

  doInstallCheck = true;
  postFixup = lib.optionalString (loomRuntime != null) ''
    # The loom extension compiles in the build tree's libloom_text_embed
    # (GUFO_LOOM_BUILD_LIBRARY) as a fallback after the installed lib/gufo
    # copy; the package needs only its own copy.
    remove-references-to -t ${loomRuntime} $out/bin/gufo
  '' + lib.optionalString (loomRuntime != null && ctestLabels != [ ]) ''
    # Bundled test executables that link the extensions carry the same
    # fallback; Devlab runs them from the unpacked bundle, never the build tree.
    find $out/libexec/gufo-tests -type f -exec remove-references-to -t ${loomRuntime} {} +
  '' + ''
    # HIP loads ROCr transitively. Select the patched ABI-compatible runtime
    # without rebuilding the unchanged HIP/BLAS compiler and kernel libraries.
    # XRT locates its amdxdna plugin beside libxrt_coreutil, which the NPU
    # module's (lib/gufo/libgufo_npu_xrt.so) RUNPATH finds in the merged XRT
    # package. A TP=2 link over RDMA loads libibverbs by soname: rdma-core
    # comes last, so a host rdma-core the user puts on LD_LIBRARY_PATH (for
    # example one with an out-of-tree provider) wins; RDMAV_DRIVERS adds a
    # provider to this one.
    wrapProgram "$out/bin/gufo" \
      --prefix LD_LIBRARY_PATH : "${rocmRuntime}/lib" \
      --suffix LD_LIBRARY_PATH : "${lib.getLib rdma-core}/lib"
  '';
  installCheckPhase = ''
    runHook preInstallCheck

    test "$($out/bin/gufo --version | head -n 1)" = "gufo version ${versionLabel} (${revision})"
  '' + lib.optionalString hasExtensions ''
    $out/bin/gufo --version | grep -Fx "Extension selection: ${if extensionsFromLock then "lock" else "discovery"}"
    $out/bin/gufo diagnose --section extensions --json > extensions.json
  '' + ''
    $out/bin/gufo --help >/dev/null
    test "$($out/bin/gufo-server --version | head -n 1)" = "gufo version ${versionLabel} (${revision})"
    $out/bin/gufo-server --help >/dev/null
    test ! -e $out/bin/gufo-kernel-bench
    test -f $out/share/licenses/gufo/LICENSE
    test -f $out/share/licenses/gufo/third-party/LICENSE.ds4
  '' + lib.optionalString hasCompletions ''
    test -s $out/share/bash-completion/completions/gufo
    test -s $out/share/zsh/site-functions/_gufo
    test -s $out/share/fish/vendor_completions.d/gufo.fish
  '' + lib.optionalString (!checked && hasDeviceCodeCheck) ''
    # Shipped GPU code: compressed offload bundles, no DWARF.
    python3 ${deviceCodeCheck}/check-device-code.py $out \
      --bundler ${rocmPackages.llvm.clang}/bin/clang-offload-bundler
  '' + lib.optionalString (!checked && hasKernelResourceCheck) ''
    # Shipped GPU code: no kernel uses more scratch memory than it is allowed.
    python3 ${deviceCodeCheck}/check-kernel-resources.py $out/bin/.gufo-wrapped \
      --baseline ${deviceCodeCheck}/kernel-resources.json \
      --bundler ${rocmPackages.llvm.clang}/bin/clang-offload-bundler
  '' + lib.optionalString (releaseVersion != null && !checked && hasReleaseBuildCheck) ''
    # Shipped programs: no assertions or debug checks.
    python3 ${sourceRoot + "/tools/ci/check-release-build.py"} $out/bin
  '' + lib.optionalString (loomRuntime != null) ''
    # The package carries its own libloom_text_embed (see postFixup); the
    # extension SDK, which pins the build inputs, may name the Loom runtime.
    if grep -rlaF ${loomRuntime} $out; then
      echo "$out refers to ${loomRuntime}" >&2
      exit 1
    fi
  '' + lib.optionalString (npuDesigns != null) ''
    # Timing baselines may predate the generated manifest.
    if test -f npu-artifacts.txt; then
      while IFS= read -r artifact; do
        test -s "$out/share/gufo/npu/$artifact"
      done < npu-artifacts.txt
      cmp npu-artifacts.txt "$out/share/gufo/npu/npu-artifacts.txt"
    else
      # Every program a runtime opens; a missing one silently drops to a slower path.
      for f in q8gemm/q8gemm qwen3dec/qwen3dec qwen3dec/qwen3dec_p bfpgemm/bfpgemm bfpgemm/bfpgemm_s; do
        test -f $out/share/gufo/npu/$f.xclbin
        test -f $out/share/gufo/npu/''${f}_dispatch.so
      done
      for m in 256 512 1024; do
        test -f $out/share/gufo/npu/qwen3pre/qwen3pre_$m.xclbin
        test -f $out/share/gufo/npu/qwen3pre/qwen3pre_$m.bin
        test -f $out/share/gufo/npu/qwen3pre/qwen3pre_''${m}_plan.txt
      done
    fi
  '' + lib.optionalString hasExtensionSdk ''
    test ! -e $out/lib/gufo/sdk
    test -f $sdk/lib/gufo/sdk/profile.cmake
    GUFO_SDK_DIR=$sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$TMPDIR/extensions \
      $out/bin/gufo extension list --json > extension-list.json
  '' + ''

    runHook postInstallCheck
  '';

  passthru = {
    inherit releaseVersion revision rocmPackages rocmRuntime extensionsFromLock xrt iron npuDesigns checked ctestLabels buildTests gpuTargets;
    extensionMetadata = import ./extension-metadata.nix {
      inherit lib sourceRoot extensions extensionsFromLock;
    };
    toolchain = {
      targetPlatform = "x86_64-linux";
      targetGpu = lib.concatStringsSep ";" gpuTargets;
      cxxCompiler = stdenv.cc.name;
      rocmVersion = rocmPackages.clr.version;
      hipClangVersion = rocmPackages.llvm.clang.version;
    };
  };

  meta = with lib; {
    description = "Gufo Engine — local inference runtime for AMD RDNA 3.5 APUs (gfx1151 Strix Halo, gfx1150 Strix Point)";
    homepage = "https://github.com/gufo-org/gufo";
    license = licenses.mit;
    platforms = [ "x86_64-linux" ];
    mainProgram = "gufo";
  };
} // lib.optionalAttrs checked {
  # BUILD_TESTING=ON adds every test target to `all`; build only what the
  # package installs, and install without building `all`, unless `buildTests`
  # asks for every test target.
  buildPhase = ''
    runHook preBuild
  '' + (if buildTests then ''
    targets=(all)
  '' else ''
    targets=(gufo)
    if ninja -t targets all | grep -q '^gufo_npu_xrt:'; then
      targets+=(gufo_npu_xrt)
    fi
    if ninja -t targets all | grep -q '^gufo_completions:'; then
      targets+=(gufo_completions)
    fi
  '') + lib.optionalString (ctestLabels != [ ]) ''
    tests=$(python3 ../tools/ci/ctest_bundle.py targets --build . \
      ${lib.concatMapStringsSep " " (label: "--label ${lib.escapeShellArg label}") ctestLabels})
    targets+=($tests)
  '' + ''
    ninja -j"$NIX_BUILD_CORES" "''${targets[@]}"
    runHook postBuild
  '';
  installPhase = ''
    runHook preInstall
    cmake --install .
  '' + lib.optionalString (ctestLabels != [ ]) ''
    python3 ../tools/ci/ctest_bundle.py collect --build . --source "$(cd .. && pwd)" \
      ${lib.concatMapStringsSep " " (label: "--label ${lib.escapeShellArg label}") ctestLabels} \
      --output "$out"
  '' + ''
    runHook postInstall
  '';
})
