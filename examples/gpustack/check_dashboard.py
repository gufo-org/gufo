#!/usr/bin/env python3
"""Replay the GPUStack v2.2.3 model dashboard against Prometheus."""

import argparse
from collections import Counter
import json
import math
import os
import re
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


MATCHER = re.compile(
    r'(?P<operator>=~|!~|!=|=)\s*"\$(?P<name>cluster_name|model_name|model_instance_name)"'
)
PROMETHEUS_REGEX_SPECIAL = re.compile(r"([.\\+*?()|\[\]{}^$])")
VARIABLE = re.compile(r"\$(?:\{[^}]+\}|[A-Za-z_]\w*)")
METRIC = re.compile(r"\bgpustack:[a-zA-Z_0-9]+(?=\s*\{)")


def interpolate(expr, scope, rate_interval):
    """Substitute literal names for equality and regex label matchers."""

    def replace(match):
        name = scope[match["name"]]
        if match["operator"].endswith("~"):
            name = PROMETHEUS_REGEX_SPECIAL.sub(r"\\\1", name)
        return match["operator"] + json.dumps(name, ensure_ascii=False)

    expr = expr.replace("$__rate_interval", f"{rate_interval}s")
    # Detect unresolved variables in the template before inserting user text.
    unresolved = VARIABLE.search(MATCHER.sub('=""', expr))
    if unresolved:
        raise ValueError(f"unsupported Grafana variable {unresolved[0]}")
    return MATCHER.sub(replace, expr)


def panels(nodes):
    for panel in nodes:
        if any(target.get("expr") and not target.get("hide")
               for target in panel.get("targets", [])):
            yield panel
        yield from panels(panel.get("panels", []))


def query(base_url, token, endpoint, params, timeout):
    headers = {"Accept": "application/json"}
    request = Request(
        f"{base_url.rstrip('/')}/api/v1/{endpoint}",
        data=urlencode(params).encode(),
        headers=headers,
    )
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except HTTPError as exc:
        try:
            with exc:
                detail = json.load(exc).get("error", exc.reason)
        except (ValueError, OSError, AttributeError):
            detail = exc.reason
        raise ValueError(f"HTTP {exc.code}: {detail}") from exc
    if payload["status"] != "success":
        raise ValueError(payload.get("error", "Prometheus query failed"))
    return payload["data"], payload.get("warnings", []) + payload.get("infos", [])


def summarize(data, last_evaluation, cluster):
    result_type = data["resultType"]
    result = data["result"]
    if result_type == "scalar":
        result = [{"value": result}]
    elif result_type not in ("vector", "matrix"):
        raise ValueError(f"unexpected Prometheus result type {result_type!r}")

    counts = Counter()
    latest = Counter()
    outside = set()
    for series in result:
        actual_cluster = series.get("metric", {}).get("cluster_name")
        if actual_cluster is not None and actual_cluster != cluster:
            outside.add(actual_cluster)
            continue

        samples = series.get("values", []) + series.get("histograms", [])
        if "value" in series:
            samples.append(series["value"])
        if "histogram" in series:
            samples.append(series["histogram"])
        for timestamp, value in samples:
            if isinstance(value, dict):
                kind = "histogram"
            else:
                number = float(value)
                if math.isnan(number):
                    kind = "NaN"
                elif math.isinf(number):
                    kind = "infinite"
                else:
                    kind = "zero" if number == 0 else "nonzero"
            counts[kind] += 1
            if float(timestamp) == last_evaluation:
                latest[kind] += 1
    return counts, latest, outside


def status(counts):
    if counts["zero"] or counts["nonzero"] or counts["histogram"]:
        return "data"
    return "non-finite" if counts else "empty"


def count_text(counts):
    return ", ".join(f"{key}={value}" for key, value in sorted(counts.items())) or "none"


def check_panel(panel, args, scope):
    lines = []
    totals = Counter()
    had_error = False
    # Grafana uses the larger of step plus scrape interval or four scrape
    # intervals. Literal windows in the stock JSON stay as-is.
    interval = max(args.step + args.scrape_interval, 4 * args.scrape_interval)
    for target in panel.get("targets", []):
        expr = target.get("expr")
        if not expr or target.get("hide"):
            continue
        metrics = ", ".join(dict.fromkeys(METRIC.findall(expr)))
        label = target.get("refId", "?") + (f" ({metrics})" if metrics else "")
        if "$cluster_name" not in expr:
            label += " [stock query has no cluster filter]"
        modes = []
        if target.get("instant"):
            modes.append("query")
        if target.get("range", not modes):
            modes.append("query_range")
        for mode in modes:
            try:
                promql = interpolate(expr, scope, interval)
                params = {"query": promql}
                last_evaluation = args.end
                if mode == "query":
                    params["time"] = args.end
                else:
                    params.update(start=args.end - args.window, end=args.end, step=args.step)
                    last_evaluation -= args.window % args.step
                data, warnings = query(args.prometheus_url, args.token, mode, params, args.timeout)
                counts, latest, outside = summarize(data, last_evaluation, args.cluster)
                totals.update(counts)
                when = "end" if last_evaluation == args.end else str(last_evaluation)
                note = ""
                if outside:
                    clusters = ", ".join(map(repr, sorted(outside)))
                    note = f" [excluded foreign clusters: {clusters}]"
                lines.append(
                    f"  {label} [{mode}] {status(counts)}: {count_text(counts)}"
                    f" | at {when}: {count_text(latest)}{note}"
                )
                lines.extend(f"    Prometheus: {warning}" for warning in warnings)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                had_error = True
                lines.append(f"  {label} [{mode}] error: {exc}")
    panel_status = status(totals)
    if had_error:
        panel_status = "data + error" if panel_status == "data" else "error"
    print(f"[{panel_status}] {panel['title'].strip()}")
    print("\n".join(lines))
    return had_error or (args.require_panel_data and panel_status != "data")


def positive_seconds(raw):
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive number of seconds")
    return value


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set PROMETHEUS_TOKEN for bearer authentication. "
        "Exit 1 means a query failed or a required panel had no finite samples.",
    )
    parser.add_argument(
        "--require-panel-data", action="store_true",
        help="also fail if any panel has no finite data across its targets in the selected window",
    )
    parser.add_argument("dashboard", help="stock gpustack-model.json or Grafana API export")
    parser.add_argument(
        "--prometheus-url", required=True, help="base URL of the Prometheus HTTP API"
    )
    parser.add_argument("--cluster", required=True, help="exact GPUStack cluster_name")
    parser.add_argument("--model", required=True, help="exact GPUStack model_name")
    parser.add_argument("--instance", required=True, help="exact GPUStack model_instance_name")
    parser.add_argument(
        "--scrape-interval", type=positive_seconds, default=15, help="seconds (default: 15)"
    )
    parser.add_argument(
        "--window", type=positive_seconds, default=300, help="seconds (default: 300)"
    )
    parser.add_argument("--step", type=positive_seconds, default=15, help="seconds (default: 15)")
    parser.add_argument(
        "--timeout", type=positive_seconds, default=15, help="seconds per query (default: 15)"
    )
    parser.add_argument(
        "--end", type=positive_seconds, help="Unix timestamp in seconds (default: now)"
    )
    args = parser.parse_args()

    url = urlsplit(args.prometheus_url)
    if url.scheme not in ("http", "https") or not url.netloc or url.query or url.fragment:
        parser.error("--prometheus-url must be an HTTP(S) base URL without a query or fragment")
    if not all((args.cluster, args.model, args.instance)):
        parser.error("cluster, model and instance names must be nonempty")
    args.end = args.end or int(time.time())
    args.token = os.environ.get("PROMETHEUS_TOKEN")

    try:
        with open(args.dashboard, encoding="utf-8") as stream:
            dashboard = json.load(stream)
        dashboard = dashboard.get("dashboard", dashboard)
        targets = list(panels(dashboard["panels"]))
        if not targets:
            raise ValueError("dashboard contains no visible PromQL targets")
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
        parser.error(f"reading dashboard: {exc}")

    scope = {
        "cluster_name": args.cluster,
        "model_name": args.model,
        "model_instance_name": args.instance,
    }
    print(f"{dashboard.get('title', 'Dashboard')} | {scope} | "
          f"end={args.end}, window={args.window}s, step={args.step}s, "
          f"scrape interval={args.scrape_interval}s")
    print("Scope follows each stock target. Model-level targets include all model instances.")
    errors = [check_panel(panel, args, scope) for panel in targets]
    return 1 if any(errors) else 0


if __name__ == "__main__":
    sys.exit(main())
