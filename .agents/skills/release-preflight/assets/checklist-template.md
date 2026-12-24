Things to check by hand before releasing vVERSION. CI and Devlab already cover builds, unit tests and the functional suites, so they are not listed here. How a release is cut is described in [releasing.md](https://github.com/gufo-org/gufo/blob/main/docs/internal/releasing.md).

Covers `LAST..COMMIT`, DATE. To take a point, add your `@login` at the end of its line.

### Before starting

- [ ] Open bug reports are reviewed: each is fixed, or accepted as a known issue
  <!-- - [ ] #NUMBER short description -->

### Performance

- [ ] Benchmarks are re-measured for the models that changed
  <!-- - [ ] model -->
- [ ] No unexplained slowdown against the last release

### Real use

- [ ] Pi completes real coding tasks
  <!-- - [ ] text model -->
- [ ] A long session with mixed requests runs without stalls, errors or growing memory
- [ ] Two-machine serving works, including cancel and restart
  <!-- - [ ] model -->
  - [ ] Long chat with tool calls
  - [ ] Cancel during prefill and during decode
  - [ ] Restart of either machine
- [ ] Models that Devlab does not run produce correct output
  <!-- - [ ] model: what to generate -->

### Compatibility

- [ ] Upgrading from the last release works with existing settings, models and disk cache
- [ ] One registry extension per category builds and answers a request against `main`

### Release text

- [ ] Breaking changes are marked with `!` and explain what users have to change
  <!-- - [ ] #NUMBER what changes for users -->
- [ ] Docs match the current behavior and options
