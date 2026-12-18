# Creates the dummy netdev whose IPv4 address fills the RoCE GID table (see
# module.nix), for hosts without NetworkManager or systemd-networkd.
# Prepended by Nix: name, address. writeShellApplication runs this with
# `set -euo pipefail`.

ip link show "$name" >/dev/null 2>&1 || ip link add "$name" type dummy
# IPv4 only, as with the other backends: no link-local IPv6 GID.
sysctl -q -w "net.ipv6.conf.$name.disable_ipv6=1" || true
ip addr replace "$address" dev "$name"
ip link set "$name" up
