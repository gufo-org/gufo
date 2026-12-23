# libdrm files

Five files of [libdrm](https://gitlab.freedesktop.org/mesa/libdrm) commit
`33fab8cbca7f7581e955a675597d14412702edc4`, unmodified and at their original
paths: three headers, the table of GPU names and the MIT license they are under.

hrx-system downloads the whole archive for these files from
gitlab.freedesktop.org, which rate-limits CI and has no mirror with the same
archive. `runtime.cmake` points its build here instead. The Nix package still
fetches the archive.

`runtime.cmake` stops for another hrx-system release. To update, look up
`LIBDRM_HEADERS` in that release's `MODULE.cmake.lock`. If its commit changed,
download that archive, check it against the SHA-256 there, and replace the
files, `SHA256SUMS` and the commit above. `tests/tools/loom_libdrm_test.py`
compares the files with `SHA256SUMS`.
