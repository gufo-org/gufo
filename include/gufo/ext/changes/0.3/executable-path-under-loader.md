# Executable path under an ELF loader and installed data lookup

Platform OS information (`src/platform/os/os_info.hpp`, forwarded by
`gufo/ext/platform/os_info.hpp`):
- `ExecutablePath()` reports the program when the process was started
  through a directly run ELF loader
  (`ld-linux-x86-64.so.2 --library-path ... program`), as the portable Linux
  archive starts Gufo. Before this change it reported the loader.
- `ProgramPath(image, invocation)` is the rule behind that: `image`, or the
  absolute `invocation` (argv[0]) when `image` is an ELF loader.
- `InstalledData(executable, relative)` returns
  `<prefix>/share/gufo/<relative>` for the prefix two levels above
  `executable` when that file exists.

The change only adds declarations. Existing extensions keep compiling and
must be rebuilt against the new header.
