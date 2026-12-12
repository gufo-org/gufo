{
  lib,
  llama-cpp,
  fetchFromGitHub,
  rocmPackages,
  runCommand,
}:
let
  # Release 1.1.1 includes Qwen3.8, DFlash2 and Qwen4. The separate MTP pin
  # is the Flash-Next implementation from ggml-org/llama.cpp#28243.
  revision = "1579b02545274244eb159d204218d8dfab37baf0";
  mtpRevision = "6fcaa16f4b360649933a54d1f91ad40ed35c0e11";
  hipFlags = ''
    cmakeFlagsArray+=("-DCMAKE_HIP_FLAGS=--rocm-path=${rocmPackages.clr} -mllvm --amdgpu-unroll-threshold-local=600")
  '';
  # Replace nixpkgs' commit flag with the pinned revision.
  withCommit =
    rev: flags:
    builtins.filter (f: !(lib.hasPrefix "-DLLAMA_BUILD_COMMIT" f)) flags
    ++ [ "-DLLAMA_BUILD_COMMIT:STRING=${builtins.substring 0 8 rev}" ];
  # Build against the gfx1151 ROCm set Gufo uses, not nixpkgs' all-target
  # default, which nothing caches and rebuilds ROCm LLVM and rocBLAS.
  rocm = llama-cpp.override {
    inherit rocmPackages;
    rocmSupport = true;
    rocmGpuTargets = [ "gfx1151" ];
  };
  release = rocm.overrideAttrs (oldAttrs: {
    version = "1.1.1";
    src = fetchFromGitHub {
      owner = "ggml-org";
      repo = "llama.cpp";
      rev = revision;
      hash = "sha256-TbaztJwADE4M3BsdAQ/tz44UuzHWDRU6uWZWInzjgLw=";
    };
    # 1.1.1 already contains the test fix nixpkgs patches in; its tests
    # download models and import torch, which the sandbox cannot.
    patches = [ ];
    doCheck = false;
    # The reference serves the API only. 1.1.1 moved the chat UI to a
    # separate opt-in build, so skip npm and the prebuilt-UI download.
    npmDeps = null;
    nativeBuildInputs = builtins.filter (
      p: !(lib.hasInfix "npm-config-hook" (p.name or "")) && !(lib.hasPrefix "nodejs" (p.name or ""))
    ) oldAttrs.nativeBuildInputs;
    preConfigure = hipFlags;
    cmakeFlags = withCommit revision (
      (oldAttrs.cmakeFlags or [ ])
      ++ [
        "-DLLAMA_HIP_UMA=ON"
        "-DLLAMA_BUILD_UI=OFF"
        "-DLLAMA_USE_PREBUILT_UI=OFF"
      ]
    );
  });
  mtpRuntime = rocm.overrideAttrs (oldAttrs: {
    pname = "llama-cpp-mtp";
    version = "11069";
    src = fetchFromGitHub {
      owner = "danielhanchen";
      repo = "llama.cpp";
      rev = mtpRevision;
      hash = "sha256-YgIkYHiV1LNA1OvTcB8SSdOeqr37+cEFAOQjEBfXcK4=";
    };
    npmDepsHash = "sha256-2Q7XhaLAArmviOLdQsNbYTfdyDE5pW9lR26cRHEVl9k=";
    preConfigure = (oldAttrs.preConfigure or "") + hipFlags;
    cmakeFlags = withCommit mtpRevision ((oldAttrs.cmakeFlags or [ ]) ++ [ "-DLLAMA_HIP_UMA=ON" ]);
  });
in
{
  inherit release;
  # Distinct executable names allow both reference revisions in one shell.
  mtp = runCommand "llama-cpp-mtp-bin" { } ''
    mkdir -p $out/bin
    ln -s ${mtpRuntime}/bin/llama-server $out/bin/llama-server-mtp
    ln -s ${mtpRuntime}/bin/llama-bench $out/bin/llama-bench-mtp
  '';
}
