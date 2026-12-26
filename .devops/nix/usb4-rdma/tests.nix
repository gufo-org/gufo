# Evaluation-only checks of the USB4 RDMA NixOS module: hosts covering each
# netdev backend and elevation tool, and the assertions. Nothing here builds a
# kernel; the returned scripts are built by the flake check, which runs
# shellcheck on them and link-kick on a fake sysfs tree (link-kick-test.sh).
{
  pkgs,
  module,
}:
let
  inherit (pkgs) lib;
  evaluate =
    extra:
    (import (pkgs.path + "/nixos/lib/eval-config.nix") {
      inherit pkgs;
      system = pkgs.stdenv.hostPlatform.system;
      modules = [
        module
        {
          system.stateVersion = "26.05";
          boot.loader.grub.enable = false;
          fileSystems."/" = {
            device = "none";
            fsType = "tmpfs";
          };
        }
        extra
      ];
    }).config;

  # NetworkManager, doas, every optional feature on.
  full = evaluate {
    networking.networkmanager.enable = true;
    security.doas.enable = true;
    services.prometheus.exporters.node.enable = true;
    hardware.gufo-usb4-rdma = {
      enable = true;
      address = "192.168.240.1/24";
      h2h.enable = true;
      h2h.markerPath = "/state/gufo-usb4-h2h/attempt";
      linkKick = true;
      profiling = true;
      metrics.enable = true;
      tools.users = [ "alice" ];
      tools.groups = [ "rdma" ];
      firewall.interfaces = [ "tailscale0" ];
      firewall.ports = [
        18515
        29600
      ];
      moduleOptions.dmabuf_poll_us = 25;
    };
  };
  # systemd-networkd, sudo, the defaults otherwise.
  networkd = evaluate {
    networking.useNetworkd = true;
    security.sudo.enable = true;
    hardware.gufo-usb4-rdma = {
      enable = true;
      address = "192.168.240.2/24";
      ringfix.enable = false;
      tools.users = [ "bob" ];
    };
  };
  # Scripted networking, no doas or sudo.
  scripted = evaluate {
    security.sudo.enable = false;
    hardware.gufo-usb4-rdma = {
      enable = true;
      address = "10.77.0.1/24";
    };
  };
  disabled = evaluate { };
  # An explicit backend or elevation tool the host does not enable, and an
  # over-long netdev name: each must fail an assertion, not configure nothing.
  mismatched = evaluate {
    security.sudo.enable = false;
    hardware.gufo-usb4-rdma = {
      enable = true;
      address = "10.77.0.2/24";
      netdev.name = "usb4-rdma-netdev";
      netdev.backend = "networkd";
      tools.elevation = "doas";
    };
  };

  ringfixNames = c: lib.filter (lib.hasPrefix "000") (map (p: p.name) c.boot.kernelPatches);
  hasUnit = c: name: c.systemd.services ? ${name};
  # The module's rules, without the distribution's default wheel rule.
  toolPath = p: lib.isString p && lib.hasPrefix builtins.storeDir p;
  doasRules = lib.filter (r: toolPath r.cmd) full.security.doas.extraRules;
  doasCmds = map (r: r.cmd) doasRules;
  sudoRules = lib.filter (
    r: lib.any (c: toolPath c.command) r.commands
  ) networkd.security.sudo.extraRules;
  sudoCmds = lib.concatMap (r: map (c: c.command) r.commands) sudoRules;
  failed = c: map (a: a.message) (lib.filter (a: !a.assertion) c.assertions);

  checks = {
    "full: no failed assertions" = failed full == [ ];
    "full: driver uses the netdev and module options" =
      full.hardware.thunderbolt-ibverbs.config == {
        roce_netdev = "tbv0";
        dmabuf_poll_us = 25;
      };
    "full: four ringfix patches" = builtins.length (ringfixNames full) == 4;
    "full: H2H unit, blacklist and watchdog" =
      hasUnit full "gufo-usb4-h2h"
      && builtins.elem "thunderbolt" full.boot.blacklistedKernelModules
      && builtins.elem "thunderbolt_net" full.boot.blacklistedKernelModules
      && builtins.elem "modprobe.blacklist=thunderbolt" full.boot.kernelParams
      && builtins.elem "sp5100_tco" full.boot.initrd.kernelModules
      && lib.hasSuffix "/bin/gufo-usb4-h2h-boot" full.systemd.services.gufo-usb4-h2h.serviceConfig.ExecStart;
    "full: link kick and metrics timers" =
      full.systemd.timers ? gufo-usb4-link-kick && full.systemd.timers ? gufo-usb4-link-metrics;
    "full: node_exporter textfile, no infiniband" =
      builtins.elem "--collector.textfile.directory=/run/prometheus-node-exporter-textfile" full.services.prometheus.exporters.node.extraFlags
      && builtins.elem "infiniband" full.services.prometheus.exporters.node.disabledCollectors;
    "full: doas rules for the two root tools" =
      builtins.length doasCmds == 2
      && lib.all (r: r.noPass && r.users == [ "alice" ] && r.groups == [ "rdma" ]) doasRules
      && lib.any (lib.hasSuffix "/bin/gufo-usb4-tune") doasCmds
      && lib.any (lib.hasSuffix "/bin/gufo-usb4-reset") doasCmds;
    "full: firewall on the listed interface only" =
      full.networking.firewall.interfaces.tailscale0.allowedTCPPorts == [
        18515
        29600
      ];
    "full: NetworkManager dummy profile" =
      full.networking.networkmanager.ensureProfiles.profiles.tbv0.ipv4.address1 == "192.168.240.1/24";
    "full: system derivation evaluates" = lib.isString full.system.build.toplevel.drvPath;

    "networkd: no failed assertions" = failed networkd == [ ];
    "networkd: backend chosen" = networkd.hardware.gufo-usb4-rdma.netdev.backend == "networkd";
    "networkd: dummy netdev and address" =
      networkd.systemd.network.netdevs."40-tbv0".netdevConfig.Kind == "dummy"
      && networkd.systemd.network.networks."40-tbv0".address == [ "192.168.240.2/24" ];
    "networkd: sudo NOPASSWD rules" =
      builtins.length sudoCmds == 2
      && lib.all (r: r.users == [ "bob" ]) sudoRules
      && lib.all (c: c.options == [ "NOPASSWD" ]) (lib.concatMap (r: r.commands) sudoRules);
    "networkd: no ringfix, no H2H, firewall unchanged" =
      ringfixNames networkd == [ ]
      && !(hasUnit networkd "gufo-usb4-h2h")
      && !(builtins.elem "thunderbolt" networkd.boot.blacklistedKernelModules)
      && networkd.networking.firewall.interfaces == { }
      && !(networkd.systemd.timers ? gufo-usb4-link-metrics);

    "scripted: backend and elevation chosen" =
      scripted.hardware.gufo-usb4-rdma.netdev.backend == "script"
      && scripted.hardware.gufo-usb4-rdma.tools.elevation == "none"
      && hasUnit scripted "gufo-usb4-netdev";

    "mismatched: backend, elevation and name assertions fail" =
      lib.sort lib.lessThan (map (m: builtins.head (lib.splitString " " m)) (failed mismatched)) == [
        "hardware.gufo-usb4-rdma.netdev.backend"
        "hardware.gufo-usb4-rdma.netdev.name"
        "hardware.gufo-usb4-rdma.tools.elevation"
      ];

    "disabled: no driver, no units" =
      !disabled.hardware.thunderbolt-ibverbs.enable
      && ringfixNames disabled == [ ]
      && !(hasUnit disabled "gufo-usb4-netdev");
  };
  failures = lib.attrNames (lib.filterAttrs (_: ok: !ok) checks);

  # Every script, built with stand-in values: shellcheck runs at build time.
  mkScripts =
    elevate:
    import ./scripts.nix {
      inherit lib pkgs elevate;
      h2hKo = "/nonexistent/bos_usb4h2h.ko";
      verifiedBoards = [ "BOARD|1.0" ];
      marker = "/var/lib/gufo-usb4-h2h/attempt";
      metricsDir = "/run/prometheus-node-exporter-textfile";
      netdevName = "tbv0";
      netdevAddress = "10.77.0.1/24";
    };
  scripts = lib.attrValues (mkScripts "/run/wrappers/bin/doas") ++ [
    (mkScripts null).tune
    (mkScripts null).reset
    linkKickTest
  ];
  linkKickTest = pkgs.runCommand "check-usb4-link-kick" {
    link_kick = lib.getExe (mkScripts null).linkKick;
  } (builtins.readFile ./link-kick-test.sh + "touch $out\n");
in
assert lib.assertMsg (
  failures == [ ]
) "usb4-rdma module checks failed: ${lib.concatStringsSep "; " failures}";
scripts
