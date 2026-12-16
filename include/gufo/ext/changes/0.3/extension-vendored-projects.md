# Vendored CMake projects shared between extensions

`cmake/GufoExtension.cmake` adds `gufo_extension_vendor(NAME <name> SOURCE_DIR
<dir>)`, for an extension.cmake that carries a third-party CMake project. It
adds `<dir>` (relative to the extension root) with
`add_subdirectory(... EXCLUDE_FROM_ALL)`, and the extension links the
project's targets by their own names. A `NAME` is added once per configure:
another extension that vendors the same `NAME` links the same targets when its
copy is identical (the same files, the same variables its extension.cmake set
or changed before the call, the same directory compile and link properties),
and fails configure otherwise, naming what differs. Only extensions that
vendor a project may link its targets.

Additive: existing code keeps compiling after rebuilding. An extension that
calls `add_subdirectory` itself keeps today's behavior, including the
duplicate-target error when two selected extensions add the same project.

Migration: none required. Replace `add_subdirectory` of a vendored project
with `gufo_extension_vendor` to let it share the project with another
extension in one configure.
