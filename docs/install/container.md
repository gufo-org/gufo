# Container

The `gufo-runtime` image holds Gufo and everything it needs, so the host only
needs the [prepared](host.md) kernel, devices and memory settings.

Use `latest` for the newest release, `X.Y.Z` to pin one, or `edge` to follow development.

```sh
podman pull ghcr.io/gufo-org/toolboxes/gufo-runtime:latest
podman run --rm \
  --userns=keep-id:uid=1000,gid=1000 \
  --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
  --group-add keep-groups --ulimit memlock=-1 \
  -p 8080:8080 -v ./models:/models:ro \
  -v gufo-extensions:/home/gufo/.local/share/gufo/extensions \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:latest \
  gufo serve --host 0.0.0.0 --port 8080 llm --model /models/model.gguf
```

- Rootless Podman needs the `crun` runtime for `--group-add keep-groups`;
  check with `podman info --format '{{.Host.OCIRuntime.Name}}'`.
- To let `gufo serve` [download a model](../models/README.md#model-files) by its
  ID, mount the folder writable, name it and keep the container running until
  the download ends: `-v ./models:/models -e GUFO_MODELS_DIR=/models`.
- Inside a container, Gufo must listen on `0.0.0.0`, or the published port
  won't answer.
- The `gufo-extensions` volume keeps [extension modules](../extensions.md#modules)
  you install with `gufo extension install` across container restarts.
- On Fedora and other SELinux hosts, a misleading "Memory critical" error from
  ROCm can mean SELinux blocked `/dev/kfd`; see
  [troubleshooting](../troubleshooting.md#the-gpu-isnt-found).
