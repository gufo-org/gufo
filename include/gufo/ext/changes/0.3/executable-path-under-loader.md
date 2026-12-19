# Executable path under an ELF loader

Platform OS information (`src/platform/os/os_info.hpp`, forwarded by
`gufo/ext/platform/os_info.hpp`):
- `ExecutablePath()` reports the program when the process was started
  through a directly run ELF loader
  (`ld-linux-x86-64.so.2 --library-path ... program`), as the portable Linux
  archive starts Gufo: the absolute path the loader passed as the program's
  argv[0]. Before this change it reported the loader. Processes started
  without a loader see no change.

No declarations change. Existing extensions keep compiling; rebuild them
against the new header.
