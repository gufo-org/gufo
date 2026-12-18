# Gufo metrics in GPUStack v2.2.3

GPUStack workers scrape the Gufo text server, add deployment labels, and
expose the mapped series on the worker's `/metrics`. Prometheus can use its
existing GPUStack scrape jobs. The stock GPUStack Model dashboard reads the
mapped series through the existing Prometheus datasource.

## Deploy a Gufo text model

1. Use an image containing a Gufo build with the metrics in this example.
   See the [container and source build instructions](../../docs/install/README.md).
   Pin the image to the tested build. For an isolated worker, preload that
   image and make the model and any required extensions available locally.
2. In GPUStack, add a named custom inference backend under **Model Service →
   Inference Backends**. Use the following as a starting point for an AMD
   ROCm worker. Substitute your worker-accessible image reference and adjust
   the entrypoint if your image requires initialization before running Gufo.

   ```yaml
   backend_name: Gufo-custom
   health_check_path: /ready
   default_entrypoint: gufo
   default_run_command: 'serve --host 0.0.0.0 --port {{port}} llm --model "{{model_path}}" --served-model-name "{{model_name}}"'
   default_version: gufo-metrics
   version_configs:
     gufo-metrics:
       image_name: registry.example/gufo:tested-build
       custom_framework: rocm
   ```

   Use a Gufo-supported model with all required files visible in the
   deployment container. Check the worker can access the GPU devices and
   that Gufo reaches `/ready` before troubleshooting metrics.
3. Create a deployment using that backend and wait for an instance to reach
   **Running**. GPUStack v2.2.3 scrapes the first serving port on the worker
   IP, so `/metrics` must respond on the same HTTP listener as inference.
   Use the exact case-sensitive `backend` field of the deployed model for the
   metrics mapping. Ensure worker metrics are enabled and the deployment
   does not set `GPUSTACK_DISABLE_METRICS`.

[GPUStack backend configuration](https://github.com/gpustack/gpustack/blob/v2.2.3/docs/user-guide/inference-backend-management.md)

### Build a worker image from this checkout

On a Linux x86-64 Nix builder, run the following from the Gufo repository
after committing the patch. The [upstream image builder](https://github.com/gufo-org/toolboxes/tree/a31046ff3e33cb0ba7309ce4af13ca3939cf2389cf2389)
accepts the Gufo checkout as its `gufo-engine` input. Set `IMAGE` to a
fresh tag in a registry your GPUStack worker can pull from.

```bash
set -euo pipefail
: "${IMAGE:?Set the destination image, including its tag}"
nix build --out-link result-gpustack-image \
  --override-input gufo-engine "git+file://$PWD" \
  github:gufo-org/toolboxes/a31046ff3e33cb0ba7309ce4af13ca3939cf2389cf2389#gufo-runtime-image
skopeo copy "docker-archive:$PWD/result-gpustack-image" "docker://$IMAGE"
```

Use that image reference in the backend configuration. A worker with
local-only images can instead import the archive into its container runtime.

## Install the mapping

Run from the Gufo checkout. Set `GPUSTACK_URL` to the GPUStack application
base URL and supply an authorized GPUStack API key as `GPUSTACK_API_KEY`.
The API POST replaces the full mapping, so keep the current response and
merge it before submitting. If another operator may be modifying the same
configuration, coordinate the GET/POST window.

```bash
set -euo pipefail
: "${GPUSTACK_URL:?Set the GPUStack application URL}"
: "${GPUSTACK_API_KEY:?Set an authorized GPUStack API key}"
metrics_api="${GPUSTACK_URL%/}/v2/metrics/config"

curl --fail --silent --show-error \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  "$metrics_api" > gpustack-metrics.before.json

python3 examples/gpustack/merge_metrics_config.py \
  --backend Gufo-custom gpustack-metrics.before.json \
  > gpustack-metrics.gufo.json

curl --fail --silent --show-error \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary @gpustack-metrics.gufo.json "$metrics_api"
```

Workers can take up to five minutes to refresh the mapping, plus the next
collection and Prometheus scrape. To roll back, repeat the POST with
`gpustack-metrics.before.json` if no one has since changed the config.
The merge itself runs offline with Python's standard library. In an
air-gapped deployment, run the same API workflow against the local GPUStack
server, or transfer a prepared JSON file and apply it from inside the
network. Fetch the actual active config even if it currently matches the
stock defaults.

[GPUStack v2.2.3 observability configuration](https://github.com/gpustack/gpustack/blob/v2.2.3/docs/user-guide/observability.md)

## Verify the scrape path

1. From the worker, check `http://WORKER_IP:MODEL_PORT/metrics` for Gufo
   metrics and send a few successful text requests with multiple generated
   tokens. Use both uncached and repeat prompts to exercise cache metrics.
   To exercise speculative acceptance, use a model and deployment that
   actually propose draft tokens.
2. Obtain the worker exporter address from
   `http://GPUSTACK_SERVER:10161/metrics/targets`, using the configured
   GPUStack metrics port if it differs. Worker `/metrics/raw` shows native
   families with deployment labels once the mapping enables collection.
   Worker `/metrics` shows normalized `gpustack:*` families.
3. For external Prometheus, check **Status → Target health** for the
   GPUStack server and worker discovery jobs. Scrape the server's
   `:10161/metrics` and discover workers through
   `:10161/metrics/targets`. Import the v2.2.3 **GPUStack Model** and
   **GPUStack Worker** dashboard JSON if they are missing. For embedded
   observability, use the Grafana link from GPUStack.
4. In Grafana Explore, select the dashboard's Prometheus datasource and
   substitute the label values from the scrape. With recent traffic and
   enough scrapes to cover the rate window, these queries should show
   samples.

   ```promql
   gpustack:num_requests_running{cluster_name="CLUSTER",model_name="MODEL",model_instance_name="INSTANCE"}
   ```

   ```promql
   rate(gpustack:generation_tokens_total{cluster_name="CLUSTER",model_name="MODEL",model_instance_name="INSTANCE"}[2m])
   ```

   ```promql
   histogram_quantile(0.95, sum by (le) (
     rate(gpustack:time_to_first_token_seconds_bucket{cluster_name="CLUSTER",model_name="MODEL",model_instance_name="INSTANCE"}[2m])
   ))
   ```

   ```promql
   increase(gpustack:e2e_request_latency_seconds_count{cluster_name="CLUSTER",model_name="MODEL",model_instance_name="INSTANCE"}[2m])
   ```

A standalone Gufo instance can also be scraped directly for its native
metrics. To populate the stock GPUStack dashboard through this example,
collect a GPUStack-managed instance through its worker. It supplies the
model and instance labels the stock dashboard uses.

[GPUStack v2.2.3 stock Grafana dashboards](https://github.com/gpustack/gpustack/tree/v2.2.3/docker-compose/grafana/grafana_dashboards)

### Check all stock panel queries

Use the stock v2.2.3 `gpustack-model.json` from the link above or a Grafana
API export of that dashboard. Run after exercising the deployment, with
the configured scrape interval. Set `PROMETHEUS_TOKEN` if your Prometheus
endpoint requires a bearer token. The checker reports each stock query,
including conditional or unavailable series, and flags query errors. Add
`--require-panel-data` to fail if any panel has no finite samples across
its queries during the selected window.

```sh
python3 examples/gpustack/check_dashboard.py /path/to/gpustack-model.json \
  --prometheus-url http://prometheus.example:9090 \
  --cluster CLUSTER --model MODEL --instance INSTANCE --scrape-interval 5
```

The **Cache Hit Rate** panel's stock gauge query omits the cluster selector.
Gufo supplies the cluster-scoped counter ratio used by the other query in
that panel. If several clusters reuse the same model and instance names,
check the gauge results before interpreting the combined display.

## What the stock panels measure

Gufo's runtime panels describe a text-generation process. The Worker
dashboard's hardware and operating system panels come from GPUStack's
worker exporter. The Model dashboard's desired, running and error
instance counts and model metadata come from the GPUStack server.
Gateway traffic and errors come from the gateway's separate metrics.

| Stock Model panel | Gufo observation |
| --- | --- |
| Running Requests, Waiting Requests, Request Status | Admitted requests (including preparation) and requests waiting for a session. The swapped-request series has no Gufo equivalent. |
| Total Requests per Minute | Successful engine completions observed in the end-to-end histogram. For HTTP traffic or errors, use gateway metrics. |
| Model Token Generation Throughput, Generation Tokens Throughput | Generated tokens reported by Gufo. |
| Token Throughput, Prompt Tokens Throughput | Logical prompt tokens, including cache hits, and generated tokens. The cached-token series counts reused tokens at completion or cancellation. |
| End-to-End Request Latency, End-to-End Request Latency Heatmap | Time from HTTP handler handoff to successful scheduler completion, including cache commit. Client delivery and gateway time are outside this measurement. |
| Time To First Token Latency | HTTP handler handoff to the first generated token. A request must reach a first token to contribute. |
| Inter Token Latency | One sample per pair of successive generated tokens. A request can contribute before it fails or is cancelled. Speculative decoding can publish tokens in bursts. |
| Time Per Output Token Latency | The mean of each successful request's inter-token intervals, for requests generating at least two tokens. |
| Cache Utilization | In-flight session tokens as a fraction of configured session capacity. Retained prefixes and total GPU memory are outside this ratio. |
| Cache Hit Rate | Reused prompt tokens divided by cache-eligible prompt tokens. The ratio is undefined when the selected interval contains no cache queries. |
| Request Prompt Length, Request Generation Length | Per-request logical prompt and generated token counts on successful completion. |
| Finish Reason | Successful engine completions labeled `stop` (end of sequence or a stop sequence) or `length`. |
| Request Queue Time | HTTP handler handoff to session admission, including state wait and cache restore. Requests ending before admission do not contribute. |
| Request Prefill Time, Request Decode Time | Measured prefill and decode work per successful request. |
| Spec Decode Accept Rate | Accepted draft tokens divided by proposed draft tokens at completion or cancellation. The ratio is undefined in intervals without proposals. |
| Request Params N | One completion per successful request, the text API's supported value. |
| Request Max Tokens | The positive requested or configured output limit before context clipping on successful requests. Requests using no explicit or configured positive cap are omitted. |
| Request Preemptions | Requests the scheduler preempts under shared-state memory pressure. The process counter starts at zero and counts events across scheduler replacements. |

Without recent traffic, instantaneous gauges can be zero, histogram
quantiles can be undefined, and some Prometheus range queries may be
empty. An empty unsupported series is expected. Other Gufo modes, including
embedding and ASR, expose separate native families outside this mapping.
