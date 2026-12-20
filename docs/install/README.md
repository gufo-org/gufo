# Install

Gufo runs on Linux x86-64 with an AMD RDNA 3.5 GPU and 32 GiB to 192 GiB of
unified memory. Prepare the host, then pick one install method.

| Machine | Processors | GPU target | Status |
| --- | --- | --- | --- |
| Strix Halo | Ryzen AI Max 300 | `gfx1151` | Supported; kernels are tuned here |
| Gorgon Halo | Ryzen AI Max 400 | `gfx1151` | Supported |
| Strix Point | Ryzen AI 9 300 | `gfx1150` | Supported |
| Gorgon Point | Ryzen AI 400 | `gfx1150` | Supported |
| Krackan Point | Ryzen AI 5 and 7 300 | `gfx1152` | Work in progress |

[Models](../models/README.md#choose-a-model) shows which models fit your
machine's memory.

1. [Prepare the host](host.md): kernel and firmware, device groups, GPU memory
   (GTT) and locked memory, NPU power.
2. Install Gufo:
   - [Container](container.md): the `gufo-runtime` image, with everything Gufo
     needs. Works on any distribution and on both GPUs.
   - [Debian package](debian.md): an APT repository for Debian 13 and 14.
   - [Linux archive](linux-archive.md): the release `.tar.gz` with every
     library bundled. Runs on any glibc-based distribution.
   - [Arch Linux](arch.md): the community AUR package, Strix Halo only.
   - [Nix](nix.md): the flake with prebuilt packages, plus NixOS modules for
     scheduled model downloads and the USB4 link.
   - [Build from source](source.md): CMake with Nix or your distribution's
     libraries.
   - [Windows](windows.md): the release ZIP, a development target.
3. [Install a model](../models/README.md#model-files) after `gufo diagnose`
   reports a working setup.
4. [Upgrade and uninstall](upgrade.md) when a new release comes out, or to
   remove Gufo and its data.
