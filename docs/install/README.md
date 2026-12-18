# Install

Gufo runs on Linux x86-64 with an AMD RDNA 3.5 GPU: `gfx1151` (Strix Halo) or
`gfx1150` (Strix Point). Prepare the host, then pick one install method.

1. [Prepare the host](host.md): kernel and firmware, device groups, GPU memory
   (GTT) and locked memory, NPU power.
2. Install Gufo:
   - [Container](container.md): the `gufo-runtime` image, with everything Gufo
     needs. Works on any distribution and on both GPUs.
   - [Debian package](debian.md): an APT repository for Debian 13.
   - [Arch Linux](arch.md): the community AUR package, Strix Halo only.
   - [Nix](nix.md): the flake with prebuilt packages, plus NixOS modules for
     scheduled model downloads and the USB4 link.
   - [Build from source](source.md): CMake with Nix or your distribution's
     libraries.
   - [Windows](windows.md): the release ZIP, a development target.
3. [Install a model](../models/README.md#model-files) after `gufo diagnose`
   reports a working setup.
