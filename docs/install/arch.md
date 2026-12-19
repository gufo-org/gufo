# Arch Linux

Install Gufo on Arch Linux from the community-maintained AUR package, which
builds each release from source.

[Prepare the host](host.md) first. The [`gufo` AUR package](https://aur.archlinux.org/packages/gufo)
is updated after each release is published and builds it with ROCm from Arch's
repositories, for Strix Halo (`gfx1151`) only; on Strix Point, use the
[container](container.md), the [Linux archive](linux-archive.md) or [Nix](nix.md). Install it with an AUR helper
(`paru -S gufo`), or clone `https://aur.archlinux.org/gufo.git` and run
`makepkg -si`. For NPU features, also install `xrt` and `xrt-plugin-amdxdna`;
without them, Gufo runs on the GPU.
