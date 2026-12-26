# Component cache commit reserve

On Windows the RAM cache keeps `mem::HostReserveBytes()` below the system
commit limit, not only of free RAM:
- `platform::AvailableCommitBytes()` (`os_info.hpp`) returns the memory
  Windows can still let processes commit, counting what its page files can grow
  by, or nullopt on Linux.
- `hip::ComponentCacheHooks::available_commit` is an optional callback that
  replaces it. Hooks that leave it empty keep compiling after rebuilding.
- `ComponentCacheResources::backing_limit` and `backing_load_limit` may also
  return `"commit_reserve"`.
