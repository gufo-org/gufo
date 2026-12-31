# Nix

Install Gufo with Nix from its flake, with prebuilt packages from the `gufo`
Cachix cache, and set up model sync and the USB4 link on NixOS.

[Prepare the host](host.md) first.

## Install

```sh
nix profile install github:gufo-org/gufo#release
```

`#release` is the shipped build with the official extensions; the default
package also builds every extension it finds. Prebuilt packages come from the
`gufo` Cachix cache. Nix asks trusted users to accept it; for other users add
it system-wide:

```text
extra-substituters = https://gufo.cachix.org
extra-trusted-public-keys = gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE=
```

To build from a checkout instead, see [build from source](source.md).

## Scheduled models on NixOS

Import `gufo.nixosModules.model-sync` from your Gufo flake input:

```nix
{
  imports = [ gufo.nixosModules.model-sync ];
  services.gufo-model-sync = {
    enable = true;
    models = [ "qwen27-q4" "qwen3-asr" ];
    onCalendar = "daily";
    randomizedDelaySec = "30m";
  };
}
```

Only the calendar timer starts sync; activation and boot do not start it or
catch up missed runs. It installs missing models and calls `gufo model update`
for installed ones, following the files pinned by their local extensions. It
never installs extensions or starts Gufo; `clean = true;` makes a fully
successful run also [delete what `models` does not need](../cli/models.md#cleaning-model-files).
The default account is `gufo` and the model directory is `/var/lib/gufo/models`.
Set `user`, `group` and `directory` to share readable files with your inference
process; give that process the same `GUFO_MODELS_DIR`.

`models` also takes links to LoRA adapters, such as
`"https://huggingface.co/OWNER/NAME/blob/main/style.gguf"`, which
[install and update](../lora.md#install-an-adapter-from-hugging-face) without an
extension.

Evaluation rejects IDs that no extension built into `package` offers. To sync
an external extension's model, [compile it in](../extensions.md#compiling-an-extension-in)
and pass that package as `package`. Each run still checks `gufo model list --json`
before downloading. For custom hooks, `gufo.lib.mkModelSync { inherit pkgs;
models = [ "qwen27-q4" ]; }` returns the same executable without a service or timer.

## USB4 link on NixOS

`gufo.nixosModules.usb4-rdma` sets up the USB4 RDMA link between
[two machines](../two-machines/README.md): the driver, its network device and the
`gufo-usb4-status`, `gufo-usb4-tune` and `gufo-usb4-reset` tools:

```nix
{
  imports = [ gufo.nixosModules.usb4-rdma ];
  hardware.gufo-usb4-rdma = {
    enable = true;
    address = "192.168.240.1/24"; # 192.168.240.2/24 on the other machine
  };
}
```

By default the module patches the kernel, so the first switch builds it
locally. [Set up the link on NixOS](../two-machines/link.md#on-nixos)
covers the options, including `ringfix.enable` to skip that build, the tools and
H2H.
