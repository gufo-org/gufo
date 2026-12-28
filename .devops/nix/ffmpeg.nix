{
  lib,
  cmake,
  ffmpeg-headless,
  libmpg123,
  libopenmpt,
}:

# The FFmpeg Gufo runs: ffmpeg and ffprobe read the user's media and encode
# generated video (libx264 + the native AAC encoder), and embedding_gemma2
# opens libavformat, libavcodec, libavutil and libswscale to decode video.
#
# nixpkgs' headless variant also links encoders, network protocols, capture
# devices, hardware acceleration and text-rendering filters that Gufo never
# reaches. Every native decoder, demuxer, parser and filter stays. An external
# library is dropped only where FFmpeg selects a native decoder for the same
# codec first (so the library never decoded anything Gufo reads) or where it
# adds no decoding at all:
#
# - encoders only: x265, SVT-AV1, LAME, Xvid, libopenapv, libwebp's and
#   libopus's encoders (native webp, opus and APV decoders stay).
# - a native decoder is selected first: libvpx (vp8, vp9), libaom (av1,
#   which libdav1d decodes), openjpeg (jpeg2000), libtheora, libvorbis,
#   libspeex.
# - protocols, devices and acceleration Gufo never asks for: SRT, RIST, SSH,
#   TLS and curl (Gufo passes local files and pipes, never URLs), Blu-ray, DVD,
#   ALSA, V4L2, VA-API, Vulkan, OpenCL, DRM, AMF and the NVIDIA loaders.
# - filters and subtitles outside Gufo's graphs (fps, scale, pad, setsar):
#   libass, fontconfig, freetype, fribidi, harfbuzz, zimg, vid.stab, soxr,
#   Rubber Band, and zvbi, the teletext subtitle decoder (Gufo maps only video
#   and audio streams).
#
# libopenmpt (tracker modules, which no native demuxer reads) stays; it
# decodes MP3 samples with libmpg123 and needs none of mpg123's PulseAudio
# and ALSA output modules, which only its openmpt123 player could use.
#
# nixpkgs adds and removes these flags over time (GnuTLS and GMP gave way to
# OpenSSL in December 2026), and a flake that overrides Gufo's nixpkgs input
# may bring either set, so only the flags its FFmpeg accepts are passed.
#
# cmake/check_ffmpeg.cmake fails this build if a decoder, demuxer, muxer,
# encoder or filter Gufo depends on goes missing, or if the H.264 + AAC MP4
# encode stops working. The gufo CTest of the same name repeats it against
# the configured executables.
let
  disabled = {
    withAlsa = false;
    withAmf = false;
    withAom = false;
    withAss = false;
    withBluray = false;
    withCudaLLVM = false;
    withCurl = false;
    withCuvid = false;
    withDrm = false;
    withDvdnav = false;
    withDvdread = false;
    withFontconfig = false;
    withFreetype = false;
    withFribidi = false;
    withGmp = false;
    withGnutls = false;
    withHarfbuzz = false;
    withMp3lame = false;
    withNvcodec = false;
    withNvdec = false;
    withNvenc = false;
    withOpenapv = false;
    withOpencl = false;
    withOpenjpeg = false;
    withOpenssl = false;
    withOpus = false;
    withRist = false;
    withRubberband = false;
    withSoxr = false;
    withSpeex = false;
    withSrt = false;
    withSsh = false;
    withSvtav1 = false;
    withTheora = false;
    withV4l2 = false;
    withVaapi = false;
    withVidStab = false;
    withVorbis = false;
    withVpx = false;
    withVulkan = false;
    withWebp = false;
    withX265 = false;
    withXvid = false;
    withZimg = false;
    withZvbi = false;
  };
  accepted = lib.functionArgs ffmpeg-headless.override;
in
(ffmpeg-headless.override (
  {
    libopenmpt = libopenmpt.override {
      mpg123 = libmpg123;
      usePulseAudio = false;
    };
  }
  // lib.intersectAttrs accepted disabled
)).overrideAttrs
  (old: {
    pname = "ffmpeg-gufo";
    doInstallCheck = true;
    nativeInstallCheckInputs = (old.nativeInstallCheckInputs or [ ]) ++ [ cmake ];
    # cmake only runs the install check; FFmpeg keeps its own configure.
    dontUseCmakeConfigure = true;
    installCheckPhase = ''
      runHook preInstallCheck
      cmake -DFFMPEG=$bin/bin/ffmpeg -DFFPROBE=$bin/bin/ffprobe \
        -DWORK_DIR=$TMPDIR/check-ffmpeg -P ${../../cmake/check_ffmpeg.cmake}
      runHook postInstallCheck
    '';
  })
