#!/usr/bin/env python3
"""bench-model.py MODEL: measure every table of one model's bench.json on this host.

One command per model and host. For each table it:
  1. unloads a model-swapping proxy (--llama-swap URL) when given, and checks
     that no other gufo or llama-server process holds the GPU,
  2. waits for the GPU to cool (to --cool, or until it stops falling),
  3. runs `model-bench run --target gufo --table T --fresh` in a systemd user
     scope with a deadline, while a watcher aborts the table if the proxy loads
     a model or MemAvailable drops below --min-avail,
  4. samples GPU power, temperature and clock once a second.
A table aborted by the proxy is retried once. Results go to OUT/bench/benchmarks.json
(copy into docs/internal/models/<model>/ and render to publish), logs and power
samples to OUT/logs, and OUT/SUMMARY.md lists every table's outcome.

Single-user depths below --min-depth (default 4096) are skipped: depth 0 is the
first request after a load and its timing is not reliable.

Only models with docs/internal/models/<model>/artifacts/bench.json have a
model-bench runner. ASR, TTS, image and decision models also write their samples
under OUT/bench/samples/; they need ffmpeg on PATH; the dev shell (`nix develop`) has it.

Examples:
  tools/bench/bench-model.py qwen4-35b-a3b --variants q4
  tools/bench/bench-model.py qwen3.8-27b --min-avail 24 --tables single-ar-q4 -- --depths 4096,8192
  nix develop -c tools/bench/bench-model.py qwen3-asr
"""
import argparse, glob, hashlib, json, os, random, shlex, shutil, socket, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = Path(os.environ.get("GUFO_MODELS_DIR", Path.home() / ".local/share/gufo/models"))

# Weight files per model: {variant: {model-bench flag: glob under STORE}}. The
# first match is used; a variant without its gguf is dropped (bench.json
# override), a model with no variant left is refused. Single-variant models pass
# flags without a variant prefix.
WEIGHTS = {
    "clef-2": {
        "q4": {"weights": "clef-2-q4/Clef-2-Q4_K_M.gguf",
               "mmproj": "clef-2-q4/mmproj-Clef-2-BF16.gguf"},
        "q8": {"weights": "clef-2-q8/Clef-2-Q8_0.gguf",
               "mmproj": "clef-2-q8/mmproj-Clef-2-BF16.gguf"}},
    "deepseek-v4.1-flash": {"default": {
        "gguf": "deepseek41/UD-IQ2_XXS/*-00001-of-*.gguf",
        "dspark": "deepseek41/*DSpark-draft*.gguf"}},
    # --weights q2-k-xl: the TP=2 pair's model (one host streams its experts)
    "deepseek-v4.1-flash@q2-k-xl": {"default": {
        "gguf": "deepseek41-q2/UD-Q2_K_XL/*-00001-of-*.gguf",
        "dspark": "deepseek41-q2/*DSpark-draft*.gguf"}},
    "inkling-2-mini": {"default": {
        "gguf": "inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "draft": "inkling-2-mini/*DFlash2*.gguf"}},
    "nemochonk-nano": {"default": {
        "gguf": "nemochonk-nano-95b-a7b-q4/UD-Q4_K_XL/*-00001-of-*.gguf",
        "mtp": "nemochonk-nano-95b-a7b-q4/mtp-*.gguf"}},
    "qwen3.8-flash-next": {"default": {
        "gguf": "flash-next-q4/UD-Q4_K_XL/*-00001-of-*.gguf",
        "mtp": "flash-next-q4/MTP/mtp-*.gguf",
        "draft": "flash-next-q4/*DFlash2*.gguf"}},
    "qwen4-35b-a3b": {
        "q4": {"gguf": "qwen4-35b-a3b-q4/UD-Q4_K_XL/*-00001-of-*.gguf", "draft": "qwen4-35b-a3b-q4/*DFlash2*.gguf"},
        "q8": {"gguf": "qwen4-35b-a3b-q8/UD-Q8_K_XL/*-00001-of-*.gguf", "draft": "qwen4-35b-a3b-q8/*DFlash2*.gguf"}},
    "qwen3.8-27b": {
        "q4": {"gguf": "qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf", "draft": "qwen27-q4/*DFlash2*.gguf"},
        "q8": {"gguf": "qwen27-q8/*Q8*.gguf", "draft": "qwen27-q8/*DFlash2*.gguf"}},
    # extension models (--model-dir): keyed by their bench.json `model.docs`
    "lfm3": {"default": {"gguf": "lfm3-1.7b/LFM3-1.7B-Q8_0.gguf", "draft": "lfm3-1.7b/*DFlash2*.gguf"}},
    "lfm3-vl": {"default": {"gguf": "lfm3-vl-2b/LFM3-VL-2B-Q8_0.gguf",
                            "mmproj": "lfm3-vl-2b/mmproj-LFM3-VL-2B-BF16.gguf",
                            "draft": "lfm3-vl-2b/*DFlash2*.gguf"}},
    "d1-omni-2b": {"default": {"weights": "d1-omni-2b/d1-Omni-2B-Q8_0.gguf",
                               "mmproj": "d1-omni-2b/mmproj-d1-Omni-2B-BF16.gguf"}},
    # companion and studio models: snapshot directories (`weights`); `asr` times live captions
    "qwen3-asr": {"default": {"weights": "qwen3-asr"}},
    "qwen3-tts": {
        "base": {"weights": "qwen3-tts", "asr": "qwen3-asr"},
        "customvoice": {"weights": "qwen3-tts-customvoice", "asr": "qwen3-asr"},
        "voicedesign": {"weights": "qwen3-tts-voicedesign", "asr": "qwen3-asr"}},
    "qwen-image-2.1": {"base": {"weights": "qwen-image-2.1"}, "turbo": {"weights": "qwen-image-2.1-turbo"}},
    "embeddinggemma-2": {"default": {"weights": "embeddinggemma-2"}},
    "qwen3-reranker-0.6b": {"default": {"weights": "qwen3-reranker-0.6b"}},
}

COLD_PROBE_BLOCK = 128 << 10
COLD_MEDIAN_US = 40.0


def log(msg, fh=None):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n"); fh.flush()


class Proxy:
    """A llama-swap style proxy: GET /running lists loaded models, GET /unload stops them."""

    def __init__(self, url):
        self.url = url.rstrip("/") if url else None

    def _get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=60) as r:
            return r.read().decode()

    def running(self):
        return [r.get("model") for r in json.loads(self._get("/running")).get("running", [])] if self.url else []

    def unload(self):
        if self.url:
            self._get("/unload")


def gpu_holders():
    out = subprocess.run(["pgrep", "-a", "-f", r"(\.gufo-wrapped|/gufo) serve|llama-server"],
                         capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l.strip()]


def mem_avail_gib():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return int(l.split()[1]) / 1048576
    return 0.0


def hwmon():
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if open(f"{h}/name").read().strip() == "amdgpu":
            return h
    return None


def gpu_sample(h):
    def rd(f, scale):
        try:
            return int(open(f"{h}/{f}").read()) / scale
        except OSError:
            return None
    power = rd("power1_average", 1e6) or rd("power1_input", 1e6)
    sclk = None
    for f in glob.glob("/sys/class/drm/card*/device/pp_dpm_sclk"):
        for l in open(f):
            if "*" in l:
                sclk = int(l.split(":")[1].replace("*", "").strip().lower().replace("mhz", ""))
    return power, rd("temp1_input", 1000), sclk


def wait_cool(h, max_c, limit_s, fh):
    """Wait until the GPU edge is <= max_c, or has stopped falling (idle plateau:
    < 1 C drop over 60 s), or limit_s passes."""
    t0 = time.time(); history = []
    while True:
        temp = gpu_sample(h)[1] if h else None
        if temp is None or temp <= max_c:
            log(f"cool: edge {temp} C after {time.time() - t0:.0f} s", fh); return temp
        history.append((time.time(), temp))
        old = [t for ts, t in history if ts <= time.time() - 60]
        if old and old[-1] - temp < 1:
            log(f"cool: edge plateau {temp} C (> {max_c} C) after {time.time() - t0:.0f} s", fh); return temp
        if time.time() - t0 > limit_s:
            log(f"NOTE: still {temp} C > {max_c} C after {limit_s} s; starting anyway", fh); return temp
        if len(history) % 6 == 1:
            log(f"cooling: edge {temp} C", fh)
        time.sleep(10)


def make_idle(proxy, fh, wait_s=600):
    """Unload the proxy until nothing is loaded and no other server holds the GPU.

    A client of the proxy may load a model again right away: keep unloading
    every few seconds for up to `wait_s`.
    """
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if running := proxy.running():
            log(f"proxy running {running}: unloading", fh)
            proxy.unload()
        time.sleep(3)
        if not proxy.running() and not gpu_holders():
            return True
    log(f"NOT IDLE after {wait_s} s: proxy {proxy.running()} holders {gpu_holders()}", fh)
    return False


def evict(paths):
    """`--drop-caches` command body: POSIX_FADV_DONTNEED every file, then check
    it is cold by timing random 4 KiB preads, each in its own 128 KiB block so
    readahead cannot serve a later probe. Exit 1 unless every file's median probe
    is above 40 us (mincore cannot see a read-only store's page cache)."""
    def drop(p):
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    rng = random.Random(1); warm = 0
    for p in paths:
        drop(p)
    for p in paths:
        blocks = os.path.getsize(p) // COLD_PROBE_BLOCK
        if blocks < 2:
            continue
        lat = []
        fd = os.open(p, os.O_RDONLY)
        try:
            for b in rng.sample(range(blocks), min(64, blocks)):
                off = b * COLD_PROBE_BLOCK + rng.randrange(COLD_PROBE_BLOCK // 4096) * 4096
                t = time.perf_counter_ns(); os.pread(fd, 4096, off); lat.append((time.perf_counter_ns() - t) / 1000)
        finally:
            os.close(fd)
        drop(p)
        median = statistics.median(lat); warm += median <= COLD_MEDIAN_US
        print(f"evict: {os.path.basename(p)} median probe {median:.1f} us {'cold' if median > COLD_MEDIAN_US else 'WARM'}",
              file=sys.stderr)
    return 1 if warm else 0


def resolve_weights(model, config, only):
    variants = config.get("variants", {"default": {}})
    spec = WEIGHTS.get(model)
    if not spec:
        sys.exit(f"{model}: no weight map; add it to WEIGHTS in {__file__}")
    single = len(variants) == 1
    flags, present, files = [], [], []
    for v in variants:
        if only and v not in only:
            continue
        want = spec.get(v) or (spec.get("default") if single else None)
        if not want:
            continue
        found = {flag: hits[0] for flag, pattern in want.items() if (hits := sorted(glob.glob(str(STORE / pattern))))}
        primary = "gguf" if "gguf" in want else "weights"
        if primary not in found:
            print(f"skip variant {v}: no weights for {STORE / want[primary]}")
            continue
        present.append(v)
        for flag, path in found.items():
            # one captioning ASR serves every variant: pass it once, without a variant
            if flag == "asr":
                if f"--{flag}" not in flags:
                    flags += [f"--{flag}", path]
                continue
            flags += [f"--{flag}", path if single else f"{v}={path}"]
            # a split gguf loads every shard: evict them all for the loading table
            if os.path.isdir(path):  # a snapshot directory: evict every file under it
                files += sorted(str(f) for f in Path(path).rglob("*") if f.is_file())
            else:
                files += sorted(glob.glob(path.replace("-00001-of-", "-*-of-"))) if "-00001-of-" in path else [path]
    return flags, present, files


def power_summary(csv, since):
    rows = [l.strip().split(",") for l in open(csv)]
    rows = [r for r in rows if r[0].isdigit() and int(r[0]) >= since]
    col = lambda i: [float(r[i]) for r in rows if r[i] not in ("None", "")]
    p, t, s = col(1), col(2), col(3)
    return {"power_avg_w": round(statistics.mean(p), 1) if p else None, "power_max_w": max(p, default=None),
            "temp_max_c": max(t, default=None), "sclk_median_mhz": statistics.median(s) if s else None}


def run_table(args, proxy, out, table, flags, evict_cmd, h, modes):
    logs = out / "logs"; logs.mkdir(parents=True, exist_ok=True)
    result = {"table": table, "status": "failed", "attempts": 0}
    for attempt in (1, 2, 3):
        result["attempts"] = attempt
        fh = open(logs / f"{table}.log", "a")
        log(f"=== {table} attempt {attempt}", fh)
        if not make_idle(proxy, fh):
            result["status"] = "not idle"; fh.close(); return result
        if table.startswith(("loading", "memory")):
            # seconds and GiB, not throughput: no cooldown
            result["start_temp"] = gpu_sample(h)[1] if h else None
        else:
            result["start_temp"] = wait_cool(h, args.cool, args.cool_wait, fh)
        log(f"MemAvailable {mem_avail_gib():.1f} GiB (floor {args.min_avail})", fh)
        base = [sys.executable, "tools/bench/model-bench.py", "--model", args.model, "--gufo", str(args.gufo),
                "--bench-dir", str(out / "bench"), "--log-dir", str(out / "model-bench"), *flags,
                "run", "--target", "gufo", "--table", table, "--fresh", "--drop-caches", evict_cmd, *args.extra]
        # A multi-user drafter table checks its outputs against its isolated C1 AR run:
        # measure that first (--mode ar), then the drafter (a fresh run has no AR hashes).
        steps = [base + ["--mode", m] for m in ["ar", *modes]] if modes else [base]
        cmd = ["sh", "-c", " && ".join(shlex.join(step) for step in steps)]
        log("cmd: " + cmd[-1], fh)
        unit = f"bench-{args.model}-{table}-{os.getpid()}".replace(".", "-")
        proc = subprocess.Popen(["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}",
                                 "-p", "TasksMax=4096", "--", *cmd], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        stop = threading.Event(); why = []
        samples = open(logs / f"{table}.power.csv", "a")
        samples.write("time,power_w,edge_c,sclk_mhz\n")

        def watch():
            deadline = time.time() + args.table_timeout; last = 0.0
            while not stop.wait(1):
                if h:
                    samples.write("{:.0f},{},{},{}\n".format(time.time(), *gpu_sample(h)))
                if time.time() - last < 15:
                    continue
                last = time.time()
                if running := proxy.running():
                    why.append(f"proxy loaded {running}")
                elif mem_avail_gib() < args.min_avail:
                    why.append(f"MemAvailable {mem_avail_gib():.1f} GiB < {args.min_avail}")
                elif time.time() > deadline:
                    why.append(f"deadline {args.table_timeout} s")
                if why:
                    subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"]); return

        t0 = time.time(); w = threading.Thread(target=watch, daemon=True); w.start()
        rc = proc.wait(); stop.set(); w.join(); samples.close()
        result.update(rc=rc, wall_s=round(time.time() - t0), **power_summary(logs / f"{table}.power.csv", t0))
        if why:
            log(f"ABORTED: {why[0]}", fh); result["status"] = f"aborted: {why[0]}"; fh.close()
            if why[0].startswith("proxy"):
                continue  # someone used the host: retry once
            return result
        result["status"] = "ok" if rc == 0 else f"exit {rc}"
        log(f"=== {table} {result['status']} in {result['wall_s']} s", fh); fh.close()
        return result
    return result


def write_summary(out, meta, results):
    lines = [f"# {meta['model']} on {meta['host']}", "",
             f"gufo {meta['rev']}, binary sha256 `{meta['sha256']}`, variants {', '.join(meta['variants'])}", "",
             "| Table | Status | Attempts | Wall s | Power avg/max W | Max edge C | Median sclk MHz | Start edge C |",
             "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for r in results:
        lines.append(f"| {r['table']} | {r['status']} | {r['attempts']} | {r.get('wall_s', '')} | "
                     f"{r.get('power_avg_w')}/{r.get('power_max_w')} | {r.get('temp_max_c')} | "
                     f"{r.get('sclk_median_mhz')} | {r.get('start_temp')} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "evict":
        return evict(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--gufo", type=Path, help="gufo binary (default: `nix build` of this checkout)")
    ap.add_argument("--out", type=Path, help="default artifacts/bench-model/<model>/<date>-<rev>")
    ap.add_argument("--variants", default="", help="comma-separated variants to measure (default all present)")
    ap.add_argument("--tables", default="", help="comma-separated table ids (default all)")
    ap.add_argument("--llama-swap", metavar="URL", help="model-swapping proxy to unload and watch, e.g. http://127.0.0.1:8080")
    ap.add_argument("--min-avail", type=float, default=0, help="abort a table below this MemAvailable GiB")
    ap.add_argument("--min-depth", type=int, default=4096, help="skip single-user depths below this")
    ap.add_argument("--cool", type=float, default=38, help="GPU edge C to wait for before each table")
    ap.add_argument("--cool-wait", type=int, default=180,
                    help="max s to wait for the GPU to cool (each table warms up before timing)")
    ap.add_argument("--all-drafters", action="store_true",
                    help="also measure the model-specific `*-drafter-<tech>` tables of a second drafter; "
                         "by default only the canonical tables (AR and the served drafter) run")
    ap.add_argument("--table-timeout", type=int, default=4 * 3600)
    ap.add_argument("--weights", metavar="SET",
                    help="another weight set of MODEL from WEIGHTS (MODEL@SET), e.g. q2-k-xl")
    ap.add_argument("--model-dir", type=Path,
                    help="an extension model's docs directory (holding artifacts/bench.json); "
                         "default docs/internal/models/MODEL")
    ap.add_argument("--extension", metavar="NAME=VERSION@REVISION",
                    help="the extension release an extension model runs (recorded on every run)")
    ap.add_argument("extra", nargs="*", help="after --: extra `model-bench run` options, e.g. -- --depths 4096,8192")
    args = ap.parse_args()

    rev = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
    model_dir = (args.model_dir or ROOT / "docs/internal/models" / args.model).resolve()
    if not (model_dir / "artifacts/bench.json").exists():
        sys.exit(f"{args.model}: no artifacts/bench.json; model-bench has no runner for it")
    out = (args.out or ROOT / "artifacts/bench-model" / args.model / f"{time.strftime('%Y%m%d-%H%M')}-{rev}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "bench").exists():
        shutil.copytree(model_dir, out / "bench")  # working copy: the checkout stays clean

    if not args.gufo:
        # one build per revision, shared by every model measured from this checkout
        link = ROOT / "artifacts/bench-model" / f"gufo-{rev}"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            log("building gufo")
            subprocess.run(["nix", "build", f"{ROOT}#", "--out-link", str(link)], check=True)
        args.gufo = link / "bin/gufo"
    wrapped = args.gufo.resolve().parent / ".gufo-wrapped"
    binary = wrapped if wrapped.exists() else args.gufo.resolve()
    sha = hashlib.sha256(binary.read_bytes()).hexdigest()

    config = json.loads((model_dir / "artifacts/bench.json").read_text())
    only = [v for v in args.variants.split(",") if v]
    flags, present, files = resolve_weights(f"{args.model}@{args.weights}" if args.weights else args.model,
                                            config, only)
    if not present:
        sys.exit(f"{args.model}: no weights under {STORE} (set GUFO_MODELS_DIR)")
    if set(present) != set(config.get("variants", {"default": 0})):
        config["variants"] = {v: config["variants"][v] for v in present}
        override = out / "bench.json"; override.write_text(json.dumps(config, indent=2))
        flags += ["--config", str(override)]
    if args.extension:
        flags += ["--extension", args.extension]
    evict_cmd = shlex.join([sys.executable, str(Path(__file__).resolve()), "evict", *files])
    depths = sorted({int(d) for t in config.get("tables", {}).values() if isinstance(t, dict)
                     for key in ("depths", "tp2_depths") for d in t.get(key, []) if int(d) >= args.min_depth})
    if depths and "--depths" not in args.extra:
        args.extra += ["--depths", ",".join(map(str, depths))]

    listing = subprocess.run([sys.executable, "tools/bench/model-bench.py", "--model", args.model,
                              "--bench-dir", str(out / "bench"), *flags, "tables"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
    tables = [l.split()[0] for l in listing.splitlines() if l.strip()]
    # `single-drafter-mtp`, `multi-drafter-mtp`: a second drafter, outside the comparison
    extra_drafters = [k for k in config.get("tables", {}) if k.startswith(("single-drafter-", "multi-drafter-"))]
    if not args.all_drafters and not args.tables:
        skipped = [t for t in tables if any(t == k or t.startswith(k + "-") for k in extra_drafters)]
        tables = [t for t in tables if t not in skipped]
        if skipped:
            log(f"skipping model-specific drafter tables {skipped} (--all-drafters runs them)")
    if args.tables:
        wanted = args.tables.split(",")
        if unknown := set(wanted) - set(tables):
            sys.exit(f"unknown tables {sorted(unknown)}; have {tables}")
        tables = wanted

    # one variant's tables together, loading last (it evicts the page cache the others reuse)
    order = {t: i for i, t in enumerate(tables)}
    variant_of = lambda t: next((v for v in present if t.endswith("-" + v)), "")
    tables.sort(key=lambda t: (t.startswith("loading"), present.index(variant_of(t)) if variant_of(t) else -1, order[t]))
    # multi-user tables whose modes are speculative only: their drafter modes
    table_modes = {}
    for t in tables:
        key = max((k for k in config.get("tables", {}) if t == k or t.startswith(k + "-")), key=len, default=None)
        spec = config["tables"].get(key, {}) if key else {}
        modes = spec.get("modes") if isinstance(spec, dict) else None
        if t.startswith("multi") and modes and "ar" not in modes:
            table_modes[t] = modes

    meta = {"model": args.model, "rev": rev, "host": socket.gethostname(), "binary": str(binary), "sha256": sha,
            "variants": present, "flags": flags, "tables": tables, "started": time.strftime("%FT%T")}
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    log(f"{args.model} {rev} variants {present}: {len(tables)} tables, results in {out}")

    proxy, h, results = Proxy(args.llama_swap), hwmon(), []
    for table in tables:
        results.append(run_table(args, proxy, out, table, flags, evict_cmd, h, table_modes.get(table, [])))
        write_summary(out, meta, results)
    meta["finished"] = time.strftime("%FT%T")
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    write_summary(out, meta, results)
    print((out / "SUMMARY.md").read_text())
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
