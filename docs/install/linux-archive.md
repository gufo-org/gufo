# Linux archive

Run Gufo on any glibc-based Linux x86-64 distribution from the release
archive, which bundles every library Gufo needs, with no ROCm, XRT, FFmpeg or
Nix installed.

[Prepare the host](host.md) first. Each release attaches
`gufo-vX.Y.Z-linux-x86_64.tar.gz` and its `.sha256` checksum. It holds the same
build of Gufo, ROCm 10.1, XRT and FFmpeg as the [container](container.md), for
Strix Halo (`gfx1151`) and Strix Point (`gfx1150`). Check, extract and run it:

```sh
sha256sum --check gufo-vX.Y.Z-linux-x86_64.tar.gz.sha256
tar -xzf gufo-vX.Y.Z-linux-x86_64.tar.gz
gufo-vX.Y.Z-linux-x86_64/bin/gufo diagnose
```

Nothing is read from `/opt/rocm` or the host's library directories, so an
installed ROCm neither helps nor conflicts. Move or rename the extracted
directory as a whole. `bin/gufo` is a launcher script that starts Gufo with
the bundled libraries: to put it on `PATH`, add the `bin` directory or a
one-line script that runs it (`exec /opt/gufo-vX.Y.Z-linux-x86_64/bin/gufo "$@"`).
A symbolic link to `bin/gufo` does not work.

The archive's `README.md` lists its contents. `gufo extension install` needs a
[source build](source.md) or the container. `licenses/` holds each bundled
component's license texts, and `licenses/SOURCES.md` holds the written offer of
their source, with each component's upstream source and hash.
