# Prepare the host

Set up the kernel, firmware, device access and memory on Linux before you
install Gufo by any method.

## Kernel and devices

Gufo needs a recent kernel and firmware, and access to the GPU and NPU devices:

```sh
sudo usermod -aG video,render "$USER"   # then log out and back in
ls -l /dev/kfd /dev/dri/renderD* /dev/accel/accel0
```

`/dev/accel/accel0` is the XDNA NPU, from the kernel's `amdxdna` driver.

As of November 2026, use Linux 6.18.4 or newer and linux-firmware 20260110 or
newer. The [host configuration guide](https://github.com/gufo-org/toolboxes/blob/main/docs/host-configuration.md)
lists known bad versions. After installing, run `gufo diagnose` to check the
setup; [troubleshooting](../troubleshooting.md) explains its findings.

## Memory settings

The GPU shares system RAM. Let it use almost all of it, through the kernel's
**GTT** (the system memory the GPU can map), rather than reserving it in the
BIOS:

1. In the BIOS, set the GPU's dedicated memory (UMA frame buffer or iGPU
   memory size) to its minimum, 512 MiB.
2. Add these kernel parameters to the boot command line (on NixOS,
   `boot.kernelParams`): the GPU gets all the memory the kernel manages
   (`MemTotal`, less than the installed RAM) except 4 GiB for the system.
   With 128 GiB of RAM and a `MemTotal` of 125,635 MiB, that is
   `amdgpu.gttsize=121539 ttm.pages_limit=31113984`. For another `MemTotal`:

   ```sh
   gtt=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1024 - 4096 ))
   echo "amdgpu.gttsize=$gtt ttm.pages_limit=$(( gtt * 256 ))"
   ```
3. Allow unlimited locked memory: `LimitMEMLOCK=infinity` for a systemd service,
   or `memlock unlimited` in `/etc/security/limits.d/` for your user.

Reboot and check (`gufo diagnose` warns on a larger BIOS reserve or a low GTT, and prints these values):

```sh
cat /sys/class/drm/card*/device/mem_info_vram_total   # 536870912 (512 MiB)
cat /sys/class/drm/card*/device/mem_info_gtt_total    # MemTotal minus 4 GiB, in bytes
ulimit -l                                             # unlimited
```

`gufo diagnose` also tries to pin 16 MiB and warns under `pinning` when it
can't. It tests the shell it runs in; for a service, look for
`cannot pin host memory` in the server log.

Gufo runs with other values, but a GTT limit well below your RAM keeps the RAM
cache from borrowing memory that sessions reserved and haven't used, and limited
locked memory can stall GPU work for seconds while the kernel compacts memory.

## NPU

For `--npu`, keep the NPU out of runtime suspend. Otherwise, the first request
after 5 s idle takes about 110 ms longer. The setting resets at boot:

```sh
echo on | sudo tee /sys/class/accel/accel0/device/power/control
```

> **Warning:** Heavy GPU and NPU work at the same time can hang some Strix
> Halo hosts until power-cycled
> ([amd/xdna-driver#1605](https://github.com/amd/xdna-driver/issues/1605)).
