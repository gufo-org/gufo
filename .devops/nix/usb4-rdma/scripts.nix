# The USB4 RDMA module's shell tools. writeShellApplication runs shellcheck on
# each when it builds, so the flake check builds them all with a stand-in
# H2H kernel module path, without building a kernel.
{
  lib,
  pkgs,
  # Store path of bos_usb4h2h.ko, built against the running kernel.
  h2hKo,
  # "board_name|bios_version" entries from /sys/class/dmi/id.
  verifiedBoards,
  marker,
  # Textfile collector directory, or "" for no metrics.
  metricsDir,
  # Absolute path of doas or sudo, or null when none is configured.
  elevate,
  netdevName,
  netdevAddress,
}:
let
  read = name: builtins.readFile (./. + "/${name}");

  # Root half of a privileged tool: the elevation rule names its exact store path.
  tuneRoot = pkgs.writeShellApplication {
    name = "gufo-usb4-tune";
    runtimeInputs = [ pkgs.coreutils ];
    text = read "tune.sh";
  };
  resetRoot = pkgs.writeShellApplication {
    name = "gufo-usb4-reset";
    runtimeInputs = with pkgs; [
      coreutils
      findutils
      gnugrep
      gawk
      kmod
    ];
    text = read "reset.sh";
  };

  # The command on PATH: runs the root half directly as root, otherwise through
  # doas or sudo, which match a rule's command literally.
  elevated =
    name: root:
    pkgs.writeShellApplication {
      inherit name;
      runtimeInputs = [ pkgs.coreutils ];
      text = ''
        if [ "$(id -u)" -eq 0 ]; then
          exec ${root}/bin/${name} "$@"
        fi
      ''
      + (
        if elevate == null then
          ''
            echo "${name}: run as root (no doas or sudo is configured)" >&2
            exit 1
          ''
        else
          ''
            exec ${elevate} ${root}/bin/${name} "$@"
          ''
      );
    };
in
{
  inherit tuneRoot resetRoot;
  tune = elevated "gufo-usb4-tune" tuneRoot;
  reset = elevated "gufo-usb4-reset" resetRoot;

  status = pkgs.writeShellApplication {
    name = "gufo-usb4-status";
    runtimeInputs = with pkgs; [
      systemd
      gnugrep
      coreutils
    ];
    text = read "status.sh";
  };

  h2hBoot = pkgs.writeShellApplication {
    name = "gufo-usb4-h2h-boot";
    runtimeInputs = with pkgs; [
      kmod
      systemd
      util-linux
      gnugrep
      gnused
      coreutils
    ];
    text = ''
      ko=${lib.escapeShellArg h2hKo}
      verified=${lib.escapeShellArg (lib.concatStringsSep "\n" verifiedBoards)}
      marker=${lib.escapeShellArg marker}
      metrics_dir=${lib.escapeShellArg metricsDir}
    ''
    + read "h2h-boot.sh";
  };

  linkKick = pkgs.writeShellApplication {
    name = "gufo-usb4-link-kick";
    runtimeInputs = with pkgs; [
      gnugrep
      coreutils
    ];
    text = ''
      state_dir=/run/gufo-usb4-link-kick
    ''
    + read "link-kick.sh";
  };

  linkMetrics = pkgs.writeShellApplication {
    name = "gufo-usb4-link-metrics";
    runtimeInputs = with pkgs; [
      gnugrep
      coreutils
    ];
    text = ''
      metrics_dir=${lib.escapeShellArg metricsDir}
    ''
    + read "link-metrics.sh";
  };

  netdev = pkgs.writeShellApplication {
    name = "gufo-usb4-netdev";
    runtimeInputs = with pkgs; [
      iproute2
      procps
    ];
    text = ''
      name=${lib.escapeShellArg netdevName}
      address=${lib.escapeShellArg netdevAddress}
    ''
    + read "netdev.sh";
  };
}
