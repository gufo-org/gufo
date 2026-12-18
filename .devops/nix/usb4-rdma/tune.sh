# Live DMA-BUF tuning and tbv_perf tracing, without a module reload (see module.nix).
# Runs as root. writeShellApplication runs this with `set -euo pipefail`.

p=/sys/module/thunderbolt_ibverbs/parameters
t=/sys/kernel/tracing/events/thunderbolt_ibverbs/tbv_perf/enable
# in_range VALUE MIN MAX
in_range() { [ "$1" -ge "$2" ] && [ "$1" -le "$3" ]; }
case "${1:-}" in
  show)
    for k in dmabuf_poll_us dmabuf_status_retry_us dmabuf_busy_retry_us; do
      echo "$k=$(cat "$p/$k")"
    done
    echo "tbv_perf=$(cat "$t")"
    ;;
  poll | status | busy)
    v=${2:?value}
    # Decimal without leading zeros: the kernel would read 010 as octal 8, past
    # the range check, and a long number would overflow the shell's test.
    [[ $v =~ ^(0|[1-9][0-9]{0,5})$ ]] || {
      echo "not a number (0..999999, no leading zeros)" >&2
      exit 2
    }
    case $1 in
      poll)
        k=dmabuf_poll_us
        if [ "$v" -ne 0 ] && ! in_range "$v" 10 10000; then
          echo "poll: 0 or 10..10000" >&2
          exit 2
        fi
        ;;
      status)
        k=dmabuf_status_retry_us
        in_range "$v" 1 10000 || {
          echo "status: 1..10000" >&2
          exit 2
        }
        ;;
      busy)
        k=dmabuf_busy_retry_us
        in_range "$v" 1 100000 || {
          echo "busy: 1..100000" >&2
          exit 2
        }
        ;;
    esac
    echo "$v" >"$p/$k"
    ;;
  trace-on) echo 1 >"$t" ;;
  trace-off) echo 0 >"$t" ;;
  trace-read)
    secs=${2:-30}
    [[ $secs =~ ^[1-9][0-9]{0,3}$ ]] || {
      echo "trace-read: 1..9999 seconds" >&2
      exit 2
    }
    timeout "$secs" cat /sys/kernel/tracing/trace_pipe || [ $? -eq 124 ]
    ;;
  *)
    echo "usage: gufo-usb4-tune show|poll N|status N|busy N|trace-on|trace-off|trace-read [secs]" >&2
    exit 2
    ;;
esac
