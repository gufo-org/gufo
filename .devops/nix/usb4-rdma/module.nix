# RDMA (ibverbs) over USB4 cables between two Strix Halo hosts, through the
# thunderbolt-ibverbs driver of gufo-org/donnerkeule. The driver stripes each QP
# across the USB4 DMA rails (two per cable). See docs/two-machines.md.
#
# Accepted risk: donnerkeule is a research driver, "not hardened for production or
# untrusted peers". With iommu=pt (which the Strix Halo NPU needs) the NHIs are
# identity-mapped, so the IOMMU does not contain their DMA: a driver bug triggered
# from the peer can corrupt this host's memory, and a peer reboot runs this host's
# kernel through XDomain unplug/replug. Only link hosts that trust each other.
#
# gufo-org's fork: neuhaus + LostVector's CI/descriptor tools, runtime-tunable DMA-BUF
# poll and retry sleeps, cable identity in node_desc, thunderbolt patch 0004
# (docs/GUFO_FORK.md there).
{ donnerkeule }:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.hardware.gufo-usb4-rdma;
  inherit (lib) mkOption types;
  ringfix = "${donnerkeule}/tools/thunderbolt-ringfix/patches";
  kernel = config.boot.kernelPackages.kernel;
  kmodigest = pkgs.buildPackages.kmodigest;
  netdevName = cfg.netdev.name;
  metricsDir = if cfg.metrics.enable then cfg.metrics.directory else "";

  # AMD's "USB4 H2H Enhancement": lifts a ~10 Gb/s cap per USB4 DMA path (about
  # 40-46 -> 65-70 Gb/s ib_write_bw over two cables). Off in the verified BIOSes;
  # bos_usb4h2h.ko sends it to the SMU at runtime (upstream tools/usb4-h2h/README.md,
  # "The risk"), early in boot, before the thunderbolt driver takes the routers
  # (h2h-boot.sh). Built against the running kernel and loaded from its store path: it
  # is never in the module tree, so nothing loads it by accident.
  h2hModule = pkgs.stdenv.mkDerivation {
    pname = "bos-usb4h2h";
    version = "1.0-${kernel.modDirVersion}";
    src = "${donnerkeule}/tools/usb4-h2h";
    nativeBuildInputs = kernel.moduleBuildDependencies ++ [ kmodigest ];
    buildPhase = ''
      runHook preBuild
      make -C ${kernel.dev}/lib/modules/${kernel.modDirVersion}/build M="$PWD" modules
      runHook postBuild
    '';
    installPhase = ''
      install -D -m 0644 bos_usb4h2h.ko $out/lib/bos_usb4h2h.ko
      kmodigest $out/lib/bos_usb4h2h.ko
    '';
    dontStrip = true;
  };

  # Upstream's usb4-h2h.sh is not installed: its apply rmmods thunderbolt with the
  # peers connected, which on Linux 7.3 leaves their XDomains registered on a bus whose
  # module is gone (and a USB-C stack that depends on thunderbolt holds it).

  elevate =
    if cfg.tools.elevation == "doas" then
      "${config.security.wrapperDir}/doas"
    else if cfg.tools.elevation == "none" then
      null
    else
      "${config.security.wrapperDir}/sudo";

  scripts = import ./scripts.nix {
    inherit
      lib
      pkgs
      elevate
      metricsDir
      netdevName
      ;
    h2hKo = "${h2hModule}/lib/bos_usb4h2h.ko";
    verifiedBoards = cfg.h2h.verifiedBoards;
    marker = cfg.h2h.markerPath;
    netdevAddress = cfg.address;
  };

  # Commands the tool users may run as root without a password: only these two store
  # paths. gufo-usb4-tune writes three range-checked parameters and the tbv_perf event;
  # gufo-usb4-reset reloads thunderbolt_ibverbs.
  privileged = [
    "${scripts.tuneRoot}/bin/gufo-usb4-tune"
    "${scripts.resetRoot}/bin/gufo-usb4-reset"
  ];
  hasToolUsers = cfg.tools.users != [ ] || cfg.tools.groups != [ ];
  sudoRules = [
    {
      inherit (cfg.tools) users groups;
      commands = map (command: {
        inherit command;
        options = [ "NOPASSWD" ];
      }) privileged;
    }
  ];

  backend = cfg.netdev.backend;
in
{
  imports = [ donnerkeule.nixosModules.default ];

  options.hardware.gufo-usb4-rdma = {
    enable = lib.mkEnableOption ''
      RDMA over USB4 cables between two Strix Halo hosts (thunderbolt-ibverbs from
      gufo-org/donnerkeule), with its boot ordering, the RoCE netdev and the
      gufo-usb4-status, gufo-usb4-tune and gufo-usb4-reset tools'';

    # The netdev address only fills the RoCE GID table: peers exchange GIDs over the
    # normal network, so it must be unique but is never dialled (the netdev is a dummy,
    # unreachable from the peer).
    address = mkOption {
      type = types.str;
      example = "192.168.240.1/24";
      description = "IPv4 address (CIDR) of the dummy netdev used for RoCE GID addressing. Must differ on each peer.";
    };

    netdev = {
      name = mkOption {
        type = types.str;
        default = "tbv0";
        description = "Name of the dummy netdev that thunderbolt_ibverbs uses as its RoCE netdev (roce_netdev).";
      };
      backend = mkOption {
        type = types.enum [
          "networkmanager"
          "networkd"
          "script"
        ];
        default =
          if config.networking.networkmanager.enable then
            "networkmanager"
          else if config.systemd.network.enable then
            "networkd"
          else
            "script";
        defaultText = lib.literalExpression ''
          "networkmanager" if NetworkManager is enabled, else "networkd" if
          systemd-networkd is enabled, else "script"'';
        description = ''
          What creates the dummy netdev: a NetworkManager profile, a systemd-networkd
          netdev, or a oneshot service running iproute2 (for scripted networking).
        '';
      };
    };

    linkKick = lib.mkEnableOption ''
      the gufo-usb4-link-kick timer, which resets a USB4 router whose cable has had no
      link for minutes (both hosts rebooted together). Enable it on one host of the pair
      only'';

    profiling = lib.mkEnableOption ''
      the thunderbolt_ibverbs profiling build (TBV_PROFILING=1): the tbv_perf_wire
      tracepoints (status_retry_sleep, prepare_retry_sleep, rnr_credit_wait, ...) used
      to profile the exchange tail. Off in normal use'';

    devParams = lib.mkEnableOption ''
      the thunderbolt_ibverbs development/tuning module parameters (TBV_DEV_PARAMS=1):
      dmabuf_poll_control, nhi_interrupt_throttle_ns, native_tx_max_inflight,
      dmabuf_post_burst, ... Their defaults are unchanged: nothing differs until one
      is set in moduleOptions. dmabuf_poll_us, dmabuf_status_retry_us and
      dmabuf_busy_retry_us need no devParams and are writable at runtime
      (gufo-usb4-tune)'';

    moduleOptions = mkOption {
      type =
        with types;
        attrsOf (oneOf [
          bool
          int
          str
        ]);
      default = { };
      example = {
        dmabuf_poll_us = 25;
      };
      description = ''
        Extra thunderbolt_ibverbs module parameters, added to modprobe.d. They apply at
        the next boot: the module is never reloaded on switch (never rmmod
        thunderbolt_ibverbs on Linux 7.3 outside gufo-usb4-reset). Development
        parameters need devParams.
      '';
    };

    ringfix.enable = mkOption {
      type = types.bool;
      default = true;
      description = ''
        Apply donnerkeule's fixes for the in-tree thunderbolt driver on AMD NHIs, not in
        mainline yet: ~75 ms ring stalls, an XDomain use-after-free and stale XDomains
        after a domain removal. They force a local kernel build. Turn them off once the
        running kernel contains them (the kernel build fails then).
      '';
    };

    h2h = {
      enable = lib.mkEnableOption ''
        AMD's USB4 H2H Enhancement, applied at every boot by the gufo-usb4-h2h service
        before the thunderbolt driver loads. It talks to the SMU through the BIOS
        mailbox: a wrong message can hang the machine until the watchdog resets it. Off:
        the links run at about 40-46 Gb/s and thunderbolt loads from the initrd as usual'';

      # Board and BIOS versions on which the SMU message and the AXB35-02 router
      # instances were verified. After a BIOS update the service refuses to run until
      # the new version is added.
      verifiedBoards = mkOption {
        type = types.listOf types.str;
        default = [
          "FRANMFCP06|03.05" # Framework Desktop
          "GMKtec|EVO-X2 1.12" # GMKtec EVO-X2 (Sixunited AXB35-02 board)
        ];
        description = ''
          "board_name|bios_version" entries (from /sys/class/dmi/id) on which
          gufo-usb4-h2h may send the SMU message. Any other board or BIOS version skips
          H2H and logs "not verified".
        '';
      };

      # Written before the SMU message, removed once the attempt finishes. Left behind
      # by a hang: the next boot skips H2H (see h2h-boot.sh).
      markerPath = mkOption {
        type = types.str;
        default = "/var/lib/gufo-usb4-h2h/attempt";
        description = ''
          Marker file written before the SMU message and removed when the attempt
          finishes. When a boot finds it, H2H is skipped, so one power cycle after a
          hang gives a clean boot. It must survive a reboot and be writable before
          systemd-modules-load (no mount unit is waited for): on an ephemeral root, put
          it on persistent storage mounted in the initrd.
        '';
      };
    };

    tools = {
      users = mkOption {
        type = types.listOf types.str;
        default = [ ];
        example = [ "alice" ];
        description = "Users who may run gufo-usb4-tune and gufo-usb4-reset as root without a password.";
      };
      groups = mkOption {
        type = types.listOf types.str;
        default = [ ];
        example = [ "wheel" ];
        description = "Groups whose members may run gufo-usb4-tune and gufo-usb4-reset as root without a password.";
      };
      elevation = mkOption {
        type = types.enum [
          "doas"
          "sudo"
          "sudo-rs"
          "none"
        ];
        default =
          if config.security.doas.enable then
            "doas"
          else if config.security.sudo-rs.enable then
            "sudo-rs"
          else if config.security.sudo.enable then
            "sudo"
          else
            "none";
        defaultText = lib.literalExpression ''the first enabled of security.doas, security.sudo-rs and security.sudo, else "none"'';
        description = ''
          How gufo-usb4-tune and gufo-usb4-reset gain root, and which tool gets the
          rules for tools.users and tools.groups. "none": only root can run them.
        '';
      };
    };

    firewall = {
      interfaces = mkOption {
        type = types.listOf types.str;
        default = [ ];
        example = [ "tailscale0" ];
        description = ''
          Interfaces on which to open firewall.ports. Empty: the firewall is left
          unchanged.
        '';
      };
      # The QP/GID exchange before RDMA traffic starts goes over the normal network.
      ports = mkOption {
        type = types.listOf types.port;
        default = [ 18515 ];
        example = [
          18515
          29600
          29601
          29602
        ];
        description = ''
          TCP ports to open on firewall.interfaces: by default perftest's QP exchange
          port. For a gufo pair, add rank 0's --tp-bind port and the two after it. The
          perftest exchange is not authenticated: open the ports only to the peer.
        '';
      };
    };

    metrics = {
      enable = lib.mkEnableOption ''
        Prometheus metrics (usb4_link_*, usb4_xdomain_stale, usb4_rdma_*, usb4_h2h_*)
        written every 30 s for node_exporter's textfile collector'';
      directory = mkOption {
        type = types.str;
        default = "/run/prometheus-node-exporter-textfile";
        description = "Directory the metrics files are written to.";
      };
      configureNodeExporter = mkOption {
        type = types.bool;
        default = true;
        description = ''
          Enable node_exporter's textfile collector on metrics.directory. Turn it off
          when another module already sets --collector.textfile.directory.
        '';
      };
    };
  };

  config = lib.mkIf cfg.enable (
    lib.mkMerge [
      {
        assertions = [
          {
            assertion = lib.hasInfix "/" cfg.address;
            message = "hardware.gufo-usb4-rdma.address must be an IPv4 address in CIDR form, such as 192.168.240.1/24";
          }
          {
            assertion = lib.hasPrefix "/" cfg.h2h.markerPath;
            message = "hardware.gufo-usb4-rdma.h2h.markerPath must be an absolute path";
          }
          {
            assertion = builtins.stringLength netdevName <= 15;
            message = "hardware.gufo-usb4-rdma.netdev.name must be at most 15 characters (IFNAMSIZ)";
          }
          {
            assertion = backend != "networkmanager" || config.networking.networkmanager.enable;
            message = "hardware.gufo-usb4-rdma.netdev.backend = \"networkmanager\" needs networking.networkmanager.enable";
          }
          {
            assertion = backend != "networkd" || config.systemd.network.enable;
            message = "hardware.gufo-usb4-rdma.netdev.backend = \"networkd\" needs systemd.network.enable";
          }
          {
            assertion =
              {
                doas = config.security.doas.enable;
                sudo = config.security.sudo.enable;
                sudo-rs = config.security.sudo-rs.enable;
                none = true;
              }
              .${cfg.tools.elevation};
            message = "hardware.gufo-usb4-rdma.tools.elevation = \"${cfg.tools.elevation}\" needs security.${cfg.tools.elevation}.enable";
          }
          {
            assertion = !hasToolUsers || cfg.tools.elevation != "none";
            message = "hardware.gufo-usb4-rdma.tools.users/groups need doas, sudo or sudo-rs (tools.elevation)";
          }
        ];

        hardware.thunderbolt-ibverbs = {
          enable = true;
          # thunderbolt_net takes a DMA ring per controller: without it the driver
          # gets all four rails, at the cost of the thunderbolt0/1 IP interfaces.
          blacklist.enable = lib.mkDefault true;
          config = {
            roce_netdev = netdevName;
          }
          // cfg.moduleOptions;
          # nixpkgs gives every module a kmodigest certificate (<module>.ko.cer), which
          # kernel module aggregation concatenates into modules.cer. Upstream's package
          # installs the .ko by hand, so it has none: sign it here. No profiling build
          # unless asked: its tracepoints only serve performance analysis (profiling).
          packageFor =
            kernelPackages:
            (kernelPackages.callPackage "${donnerkeule}/nix/module.nix" {
              source = donnerkeule.outPath;
              enableProfiling = cfg.profiling;
            }).overrideAttrs
              (old: {
                # The Makefiles take TBV_DEV_PARAMS ?= 0 from the environment.
                env = (old.env or { }) // lib.optionalAttrs cfg.devParams { TBV_DEV_PARAMS = "1"; };
                nativeBuildInputs = old.nativeBuildInputs ++ [ kmodigest ];
                postInstall = (old.postInstall or "") + ''
                  kmodigest "$out/lib/modules/${kernelPackages.kernel.modDirVersion}/extra/thunderbolt_ibverbs.ko"
                '';
              });

          # Boot-time check (thunderbolt-ibverbs-check.service, read-only debugfs): verbs
          # registered and all four rails data_ready (two cables). Links train some
          # seconds after the module loads (later still after gufo-usb4-h2h), hence the
          # longer wait. It cannot see a wedged data path whose rails still report
          # ready: only traffic does.
          check = {
            enable = lib.mkDefault true;
            timeoutSeconds = lib.mkDefault 90;
            minReadyRails = lib.mkDefault 4;
          };
        };

        boot.kernelPatches = lib.mkIf cfg.ringfix.enable (
          map
            (name: {
              inherit name;
              patch = "${ringfix}/${name}.patch";
            })
            [
              "0001-thunderbolt-Do-not-match-XDomain-responses"
              "0002-thunderbolt-Flush-the-ring-interrupt-status-clear"
              "0003-thunderbolt-Clear-the-ring-interrupt-status-in-ring_work"
              # Unloading thunderbolt with peers connected no longer leaves stale
              # XDomains. The other reasons not to rmmod it on Linux 7.3 still hold
              # (h2h-boot.sh).
              "0004-thunderbolt-Unregister-unplugged-XDomains-before-removing-the-domain"
            ]
        );

        # ib_write_bw, ib_send_lat, ...: built against the usb4_rdma libibverbs provider.
        environment.systemPackages = [
          donnerkeule.packages.${pkgs.stdenv.hostPlatform.system}.perftest
          scripts.status
          scripts.tune
          scripts.reset
        ];

        # Keep the NHIs and the host routers out of runtime suspend, or a link may never
        # train (upstream usb4-h2h.sh awake()). "bind": the driver allows runtime PM when
        # it probes an NHI (nhi.c pm_runtime_allow()). 1022:158d/158e are the Strix Halo
        # USB4 host routers.
        services.udev.extraRules = ''
          ACTION=="add|bind", SUBSYSTEM=="pci", ATTR{vendor}=="0x1022", ATTR{device}=="0x158d|0x158e", ATTR{power/control}="on"
          ACTION=="add", SUBSYSTEM=="thunderbolt", KERNEL=="[0-9]-0", ATTR{power/control}="on"
        '';

        # infiniband off: it queries the port state through thunderbolt_ibverbs, which
        # hangs node_exporter in the kernel (unkillable) whenever the driver is wedged.
        services.prometheus.exporters.node.disabledCollectors = [ "infiniband" ];

        networking.firewall.interfaces = lib.genAttrs cfg.firewall.interfaces (_: {
          allowedTCPPorts = cfg.firewall.ports;
        });
      }

      (lib.mkIf (cfg.tools.elevation == "doas" && hasToolUsers) {
        security.doas.extraRules = map (cmd: {
          inherit (cfg.tools) users groups;
          noPass = true;
          inherit cmd;
        }) privileged;
      })
      (lib.mkIf (cfg.tools.elevation == "sudo" && hasToolUsers) {
        security.sudo.extraRules = sudoRules;
      })
      (lib.mkIf (cfg.tools.elevation == "sudo-rs" && hasToolUsers) {
        security.sudo-rs.extraRules = sudoRules;
      })

      (lib.mkIf cfg.h2h.enable {
        # H2H goes to the routers before the thunderbolt driver takes them, so no XDomain,
        # ring or thunderbolt_ibverbs rail exists on this host while they reset. The
        # blacklist keeps udev from loading thunderbolt, in the initrd too (the systemd
        # initrd copies modprobe.d/nixos.conf); gufo-usb4-h2h loads it when done. If
        # gufo-usb4-h2h is masked, thunderbolt_ibverbs (boot.kernelModules, donnerkeule
        # module) and, on some boards, typec pull it in as a dependency;
        # systemd-modules-load would skip thunderbolt by name (it applies the blacklist).
        boot.blacklistedKernelModules = [ "thunderbolt" ];
        # Same, on the kernel command line: kmod honours it in the initrd and in stage 2
        # whatever modprobe.d the initrd carries (thunderbolt is in the initrd when
        # boot.initrd.availableKernelModules lists it). Explicit `modprobe thunderbolt`
        # and modules that depend on it still load it.
        boot.kernelParams = [ "modprobe.blacklist=thunderbolt" ];
        # The SP5100 TCO watchdog from the initrd on: systemd arms it (RuntimeWatchdogSec)
        # as soon as stage 2 starts, so an SMU hang in gufo-usb4-h2h resets the board.
        # Loaded by udev, it would only come after gufo-usb4-h2h.
        boot.initrd.kernelModules = [ "sp5100_tco" ];
        systemd.settings.Manager.RuntimeWatchdogSec = lib.mkDefault "30s";

        systemd.services.gufo-usb4-h2h = {
          description = "AMD USB4 H2H Enhancement (lifts the ~10 Gb/s cap per USB4 DMA path)";
          wantedBy = [ "sysinit.target" ];
          # Ahead of everything that loads thunderbolt: systemd-modules-load (thunderbolt,
          # thunderbolt_ibverbs) and the udev coldplug (NHIs, typec).
          before = [
            "sysinit.target"
            "systemd-modules-load.service"
            "systemd-udev-trigger.service"
            "shutdown.target"
          ];
          after = [ "systemd-journald.socket" ];
          conflicts = [ "shutdown.target" ];
          # Boot only. A deploy never restarts or stops it; it does start sysinit.target,
          # which pulls this unit in again when it is inactive, and that start does
          # nothing (once per boot, and only while the system is booting: h2h-boot.sh).
          # Reboot to apply H2H again.
          restartIfChanged = false;
          unitConfig = {
            DefaultDependencies = false;
            X-OnlyManualStart = true;
          };
          serviceConfig = {
            Type = "oneshot";
            RemainAfterExit = true;
            ExecStart = lib.getExe scripts.h2hBoot;
            # About 1 s: the SMU message and two ACPI resets, no wait for the links. Boot
            # waits for it (sysinit.target).
            TimeoutStartSec = "60s";
          };
        };
      })

      # A cable can stay down when both hosts reset their routers at nearly the same
      # time (both rebooting). Once a cable has had no XDomain for 4 min, 5 min or more
      # after boot, reset that router alone; at most 3 times per boot (link-kick.sh). On
      # one host only (linkKick), so both never kick together. A deploy starts the timer,
      # whose first run only records the state.
      (lib.mkIf cfg.linkKick {
        systemd.services.gufo-usb4-link-kick = {
          description = "Reset a USB4 router whose cable has had no link for minutes";
          restartIfChanged = false;
          serviceConfig = {
            Type = "oneshot";
            ExecStart = lib.getExe scripts.linkKick;
            TimeoutSec = "60s";
          };
        };
        systemd.timers.gufo-usb4-link-kick = {
          wantedBy = [ "timers.target" ];
          timerConfig = {
            OnBootSec = "5min";
            OnUnitInactiveSec = "1min";
          };
        };
      })

      # Link speed, lanes and ready rails for Prometheus, every 30 s.
      (lib.mkIf cfg.metrics.enable {
        services.prometheus.exporters.node = lib.mkIf cfg.metrics.configureNodeExporter {
          enabledCollectors = [ "textfile" ];
          extraFlags = [ "--collector.textfile.directory=${cfg.metrics.directory}" ];
        };
        systemd.tmpfiles.rules = [ "d ${cfg.metrics.directory} 0755 root root -" ];
        systemd.services.gufo-usb4-link-metrics = {
          description = "USB4 link and RDMA rail metrics for node_exporter";
          serviceConfig = {
            Type = "oneshot";
            ExecStart = lib.getExe scripts.linkMetrics;
            TimeoutSec = "20s";
          };
        };
        systemd.timers.gufo-usb4-link-metrics = {
          wantedBy = [ "timers.target" ];
          timerConfig = {
            OnBootSec = "1min";
            OnUnitActiveSec = "30s";
          };
        };
      })

      (lib.mkIf (backend == "networkmanager") {
        networking.networkmanager.ensureProfiles.profiles.${netdevName} = {
          connection = {
            id = netdevName;
            type = "dummy";
            interface-name = netdevName;
          };
          ipv4 = {
            method = "manual";
            address1 = cfg.address;
          };
          ipv6.method = "disabled";
        };
      })
      (lib.mkIf (backend == "networkd") {
        systemd.network.netdevs."40-${netdevName}".netdevConfig = {
          Kind = "dummy";
          Name = netdevName;
        };
        systemd.network.networks."40-${netdevName}" = {
          matchConfig.Name = netdevName;
          address = [ cfg.address ];
          networkConfig.LinkLocalAddressing = "no";
          linkConfig.RequiredForOnline = "no";
        };
      })
      (lib.mkIf (backend == "script") {
        systemd.services.gufo-usb4-netdev = {
          description = "Dummy netdev for USB4 RDMA RoCE GIDs";
          wantedBy = [ "multi-user.target" ];
          after = [ "network-pre.target" ];
          # No ExecStop: a switch restarts the unit whenever the script's store path
          # changes, and deleting the netdev under a loaded thunderbolt_ibverbs drops
          # its RoCE GIDs until a reload. The script is idempotent.
          serviceConfig = {
            Type = "oneshot";
            RemainAfterExit = true;
            ExecStart = lib.getExe scripts.netdev;
          };
        };
      })
    ]
  );
}
