# Upgrade and uninstall

Move to a new Gufo release, or remove Gufo and the files it keeps outside its
install.

## Upgrade

[Versions](../versions.md) explains what a release may change; read the
release notes before a new major or minor version.

| Install | Upgrade |
| --- | --- |
| [Container](container.md) | `podman pull ghcr.io/gufo-org/toolboxes/gufo-runtime:latest`, then recreate the container; a [Quadlet service](../service.md#container-with-quadlet) can update itself |
| [Debian](debian.md) | `sudo apt update && sudo apt upgrade` |
| [Arch Linux](arch.md) | `paru -Syu` |
| [Nix](nix.md) | `nix profile upgrade --all`, or update the flake input that pins Gufo |
| [Linux archive](linux-archive.md) | Extract the new archive beside the old one, point `PATH` or your launcher script at it, then delete the old directory |
| [Source](source.md) | Fetch the new revision and build again |
| [Windows](windows.md) | Extract the new ZIP into a new folder and delete the old one |

Then:

1. Run `gufo diagnose` to check the new build against your host.
2. Run `gufo extension update` if you installed
   [extension modules](../extensions.md#modules). A module is built for one
   Gufo build, so the new one skips it until it is rebuilt.
3. Restart any running server, such as a [service](../service.md); the old
   process keeps running the old binary.

If your container keeps models in a folder mounted at `/models` or extensions
in the volume `gufo-extensions`, move the contents of that folder into
`~/.local/share/gufo/models`, install the extensions again, and start the
container with the [data folder](container.md) mounted.

## Uninstall

| Install | Remove |
| --- | --- |
| Container | `podman rmi ghcr.io/gufo-org/toolboxes/gufo-runtime:latest`, and the Quadlet unit if you added one |
| Debian | `sudo apt remove gufo gufo-extension-sdk gufo-archive-keyring` |
| Arch Linux | `paru -R gufo` |
| Nix | `nix profile list` to find its name, then `nix profile remove <name>` |
| Linux archive, Windows | Delete the extracted directory |
| Source | Delete the build directory, or what `cmake --install` installed |

Gufo's data stays behind, because another install can reuse it. Delete what
you no longer want:

| Path | Holds |
| --- | --- |
| `~/.local/share/gufo/models`, or `$GUFO_MODELS_DIR` | Model files; usually the largest. [`gufo model clean`](../cli/models.md#cleaning-model-files) removes only what no model needs |
| `~/.local/share/gufo/extensions`, or `$GUFO_EXTENSIONS_DIR` | Installed extension modules and their source |
| `~/.cache/gufo` | Caches, such as model file digests |
| The `--cache-disk` directories | Saved conversations of the [disk cache](../cache.md#disk) |

On Windows the first three live under `%LOCALAPPDATA%\gufo`.
