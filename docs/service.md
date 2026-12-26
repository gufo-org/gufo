# Run as a service

Keep `gufo serve` running across reboots and failures with systemd: as a
Podman container through Quadlet, or as a unit that runs the installed
binary.

## What a supervisor should know

- **Loading.** The port opens before the model has loaded. Until it has,
  every route, `/health` included, answers 503 with `Retry-After: 1` and the
  load stage. `GET /ready` answers 200 once the server can serve, so use it as
  the readiness check.
- **Downloading.** A model given by its ID that isn't installed downloads
  before the port opens, which can outlast a supervisor's start timeout. Run
  `gufo model install ID` beforehand and add `--no-download`, or allow a long
  first start; a download that was cut off resumes.
- **Stopping.** `SIGTERM` or `SIGINT` closes the listener, cancels the
  requests in flight (clients see a cut-off response and should retry),
  finishes the disk cache writes it accepted and exits with status 0. Give the
  stop a few minutes before a `SIGKILL`. A stop during loading exits at once.
- **Failing.** A lost GPU context exits with status 75 and logs
  `event=device_lost`; a new process is the only recovery, so restart on
  failure. A GPU that hangs keeps `/health` answering: add
  `--stall-timeout-ms 60000` or more so a server that stops making progress
  exits too (see [GPU failures](server/operations.md)).
- **Memory.** The RAM cache normally uses GPU memory (GTT), which isn't part of
  the resident memory (RSS) that `top` shows. When the system has too few free
  2 MiB blocks left, for example during a large build, the cache takes ordinary
  host memory instead, and resident memory can jump by several GiB. That isn't a
  leak: the cache still stays within its [budget](cache.md#ram)
  (`--cache-ram-bytes`).
- **Restarting.** Each start loads the whole model, which can take minutes.
  `--cache-disk` keeps conversations across restarts, so clients don't pay for
  their prompts again.
- **Exposure.** Gufo has no authentication: listen on loopback and put a
  reverse proxy in front when other machines need it (see
  [exposure](server/README.md#exposure)).

## Container with Quadlet

Quadlet turns a `.container` file into a systemd user service. The
[toolboxes repository](https://github.com/gufo-org/toolboxes) ships a tested
unit, [`quadlet/gufo.container`](https://github.com/gufo-org/toolboxes/blob/main/quadlet/gufo.container),
that serves one text model rootless from the [`gufo-runtime` image](install/container.md).
It needs Podman 4.4 or later with `crun`:

```sh
mkdir -p ~/.config/containers/systemd ~/.local/share/gufo/models
install -d -m 0700 ~/.local/state/gufo
curl -fsSLo ~/.config/containers/systemd/gufo.container \
  https://raw.githubusercontent.com/gufo-org/toolboxes/main/quadlet/gufo.container
systemctl --user daemon-reload
loginctl enable-linger "$USER"
systemctl --user start gufo
```

Edit its `Exec=` line for your model first, and put the model in
`~/.local/share/gufo/models`, which is
`/home/gufo/.local/share/gufo/models` in the container. The unit:

- mounts the data folder `~/.local/share/gufo`, with the models and extension
  modules of an installed Gufo and the [list of your servers](several-servers.md),
  and keeps the disk cache in `~/.local/state/gufo`, outside `~/.cache`, which
  cleanup tools empty;
- publishes the port on `127.0.0.1` only;
- reports ready only once `/ready` passes, so `systemctl --user start gufo`
  waits for the model to load, and stops a container whose check keeps
  failing so that `Restart=always` starts a fresh one;
- limits restarts to three in two hours, so a broken model file doesn't
  reload forever; after fixing the cause, run
  `systemctl --user reset-failed gufo.service`;
- updates the image with `podman auto-update` when its timer is on.

The toolboxes [Quadlet guide](https://github.com/gufo-org/toolboxes/blob/main/docs/quadlet.md)
explains every setting, auto-updates, rolling back and SELinux hosts.

## Installed binary

With the [Debian](install/debian.md) or [Arch Linux](install/arch.md)
package, run the binary from a system unit as your own user, so it uses your
model directory and the unit can lift the locked-memory limit. Save this as
`/etc/systemd/system/gufo.service`, replacing `alice` and the model:

```ini
[Unit]
Description=Gufo server
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=7200
StartLimitBurst=3

[Service]
User=alice
StateDirectory=gufo
ExecStart=/usr/bin/gufo serve --host 127.0.0.1 --port 8080 llm \
  --model qwen4-35b-a3b-q4 --served-model-name qwen \
  --cache-disk /var/lib/gufo/continuation --stall-timeout-ms 60000
LimitMEMLOCK=infinity
Restart=on-failure
RestartSec=10
TimeoutStopSec=180

[Install]
WantedBy=multi-user.target
```

```sh
gufo model install qwen4-35b-a3b-q4    # as the unit's user
sudo systemctl daemon-reload
sudo systemctl enable --now gufo
journalctl -u gufo -f
curl -fsS http://127.0.0.1:8080/ready
```

The user needs the device access from [host setup](install/host.md).
`Restart=on-failure` restarts crashes and status 75 but not
`systemctl stop`, which exits 0. This unit has no readiness check: anything
that depends on the server should wait for `/ready`. On NixOS, write the same
service in `systemd.services.gufo` with the package from the
[flake](install/nix.md).

To run several models behind one URL, start [llama-swap](server/README.md#llama-swap)
as the service instead; it starts each `gufo serve` when a request names its
model.
