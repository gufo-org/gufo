# Component cache session pages

Component cache resources (`src/runtime/cache/component_resources.hpp`):
- `ComponentCacheResources::returns_page` is an optional callback, beside
  `set_shed`, that says whether the page of a payload (named by its owner
  address) can reach a session once the payload is dropped. A shed then evicts
  only checkpoints with such a payload.
- `ComponentCacheResources::state_starved` is an optional callback that says
  whether sessions' storage is short of free pages and cannot get more. While
  it is, an idle cache returns the pages sessions map past their live
  frontiers.
- `ComponentCacheResources::lent_backing_bytes` is an optional callback that
  gives the committed backing sessions borrowed and still hold. While it is
  not zero, an idle cache returns the pages sessions map more than 8,192
  tokens past their live frontiers. `event=capture_refused` logs it as
  `backing_lent_bytes`.

Shared session pages (`src/runtime/mem/shared_rows.hpp`):
- `mem::SharedRows` gains the pure virtual `ReturnsPage` and `Starved`, which
  back the two callbacks. An implementation outside Gufo's own must define
  both.

Resources that leave the three callbacks empty keep compiling and behave as
before: a shed may evict any checkpoint, and idle sessions keep their pages.
They must be rebuilt against the new header; positional aggregate
initialization must account for the new members.
