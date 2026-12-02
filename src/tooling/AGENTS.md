# Tooling

`src/tooling/` holds code that is not in the serving path: the evaluation
harness (`eval/`, used by `gufo eval`) and the logit comparison helpers used by
model tests (`logit_compare/`). Nothing in `src/runtime/`, `src/serving/` or the
public extension API depends on it.

```sh
ctest --preset cpu-test -R '^eval_' --output-on-failure
```
