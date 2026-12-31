# Windows

Windows x86-64 is a development target: run Gufo from the release ZIP or build
it yourself.

Each release attaches `gufo-vX.Y.Z-windows-x86_64.zip`. Extract the whole ZIP
and keep `gufo.exe` next to its DLLs and kernel folders. To build it yourself,
see [building on Windows](../../BUILD-WINDOWS.md). The ZIP targets Strix Halo
(`gfx1151`). For a Radeon 880M or 890M (`gfx1150`), see the
[local build instructions](../../BUILD-WINDOWS.md#building-for-strix-point-and-gorgon-point-gfx1150).

## Memory settings

Give the GPU as much dedicated memory as the system offers: in AMD Software:
Adrenalin Edition, open **Performance > Tuning > Variable Graphics Memory**,
choose the largest value and restart.

Do not use the small reservation recommended [on Linux](host.md#memory-settings).
Windows lets the GPU use only about half of the RAM left to the system, so with
a small reservation large models do not load, or keep fewer experts in memory and
run slower.
