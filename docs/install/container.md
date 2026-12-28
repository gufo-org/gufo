# Container

The `gufo-runtime` image holds Gufo and everything it needs, so the host only
needs the [prepared](host.md) kernel, devices and memory settings.

Use `latest` for the newest release, `X.Y.Z` to pin one, or `edge` to follow development.

```sh
podman pull ghcr.io/gufo-org/toolboxes/gufo-runtime:latest
mkdir -p ~/.local/share/gufo
podman run --rm \
  --userns=keep-id:uid=1000,gid=1000 \
  --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
  --group-add keep-groups --ulimit memlock=-1 \
  -p 8080:8080 \
  -v ~/.local/share/gufo:/home/gufo/.local/share/gufo \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:latest \
  gufo serve --host 0.0.0.0 --port 8080 llm --model qwen4-35b-a3b-q4
```

- Rootless Podman needs the `crun` runtime for `--group-add keep-groups`;
  check with `podman info --format '{{.Host.OCIRuntime.Name}}'`.
- `~/.local/share/gufo` holds [models](../models/README.md#model-files) and
  [extension modules](../extensions.md#modules), the same ones an installed
  Gufo uses. [Your servers](../several-servers.md) also find each other there.
- If `~/.local/share/gufo/models` is a link to another disk, also mount the
  folder it points to at the same path, such as `-v /data/models:/data/models`;
  otherwise the link leads nowhere in the container.
- `gufo serve` downloads a model given by its ID before it answers; keep the
  container running until the download ends. For a file of your own, put it in
  `~/.local/share/gufo/models` and pass
  `--model /home/gufo/.local/share/gufo/models/model.gguf`.
- Inside a container, Gufo must listen on `0.0.0.0`, or the published port
  won't answer.
- A module works only with the Gufo build it was built for. If you also use an
  installed Gufo, run `gufo extension update` in both after you install or
  update an extension in one of them.
- If `gufo diagnose` says the system refuses to pin host memory, the usual cause
  is the container's seccomp profile: it blocks `io_uring_setup` or
  `io_uring_register`. Gufo works without them, but the kernel may move buffers
  the GPU uses and pause GPU work meanwhile. To allow them, add both calls to a
  copy of your runtime's default profile and pass it with
  `--security-opt seccomp=<file>`. The host can block them too: check that
  `sysctl kernel.io_uring_disabled` prints 0 there.
- On Fedora and other SELinux hosts, SELinux can keep a container from mapping
  `/dev/kfd`. `gufo diagnose` then fails, and loading a model stops with a
  misleading "Memory critical" error from ROCm; see
  [troubleshooting](../troubleshooting.md#the-gpu-isnt-found).
