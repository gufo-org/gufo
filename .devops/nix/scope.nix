{
  lib,
  newScope,
  releaseVersion ? null,
  revision,
  rocmPackages,
  rustToolchain,
  gpuTargets ? [ "gfx1151" ],
  icu,
}:

lib.makeScope newScope (self: {
  # Gufo's ICU, with only the data it uses (./icu/keep.txt); nothing else in
  # the package set links it.
  icu = self.callPackage ./icu { inherit icu; };
  # XRT with its amdxdna plugin: the XDNA NPU runtime (src/platform/npu).
  xrt-amdxdna = (self.callPackage ./xrt { }).combined;
  # mlir-aie (IRON) and Peano for NPU designs (src/platform/npu/kernels,
  # src/families/qwen/npu/kernels).
  iron = self.callPackage ./iron { };
  # libloom_text_embed for the loom extension (src/models/loom).
  loom-runtime = self.callPackage ./hrx/loom-runtime.nix { };
  # FFmpeg without the encoders, protocols and devices Gufo never uses.
  ffmpeg = self.callPackage ./ffmpeg.nix { };
  gufo = self.callPackage ./package.nix {
    inherit releaseVersion revision rocmPackages rustToolchain gpuTargets;
    ffmpeg-headless = self.ffmpeg;
    xrt = self.xrt-amdxdna;
    inherit (self) iron;
    loomRuntime = self.loom-runtime;
  };
  mkServe = self.callPackage ./mk-serve.nix { };
  extensionModules = self.callPackage ./extension-modules.nix { };
})
