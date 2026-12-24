# PromQL queries (Prometheus scrape interval 15s, example 5m window)

Scope to the API job in production. All latency values are seconds. Do not average individual p95 values across workers; aggregate histogram bucket rates before calculating a quantile.

## HTTP throughput
```promql
sum by (route) (rate(eaka_http_requests_total[5m]))
```

## Completed conversation SSE request latency — production approximation

Replace 0.95 with 0.50 or 0.99 for p50/p99.
```promql
histogram_quantile(0.95,
  sum by (le) (rate(eaka_http_request_duration_seconds_bucket{route="/api/v1/conversations/{cid}/turns/stream",outcome="ok"}[5m])))
```

## Time to first Progress, Delta and final prepared event
```promql
histogram_quantile(0.95,
  sum by (le,event) (rate(eaka_stream_event_seconds_bucket{outcome="ok",event=~"progress|delta|final"}[5m])))
```

## Logical SSE noncompletion ratio (includes pre-stream HTTP rejection)
```promql
sum(rate(eaka_streams_total{outcome!="ok"}[5m]))
/
sum(rate(eaka_streams_total[5m]))
```
No traffic gives no meaningful ratio (NaN/empty). For an alert combine threshold with minimum traffic. For server reliability alone separate 4xx/disconnect from server errors. HTTP 200 + SSE error is not a completed turn.

## Phase-level p95 (include cancellation separately)
```promql
histogram_quantile(0.95,
  sum by (le,phase) (rate(eaka_phase_duration_seconds_bucket{outcome="ok"}[5m])))
```
search is nested inside agent, do NOT sum both as independent durations.

## Cache hit ratio (cache-enabled completed LangGraph tool calls only)
```promql
sum(rate(eaka_retrieval_requests_total{cache="hit"}[5m]))
/
sum(rate(eaka_retrieval_requests_total[5m]))
```

## Abstention rate of newly committed turns
```promql
sum(rate(eaka_turn_results_total{kind="commit",status="abstained"}[5m]))
/
sum(rate(eaka_turn_results_total{kind="commit"}[5m]))
```
An abstention is a business result, not automatically an operational failure.

## Replay rate
```promql
sum(rate(eaka_turn_results_total{kind="replay"}[5m]))
/
sum(rate(eaka_turn_results_total[5m]))
```

## Reported tokens per second and active requests
```promql
sum by (direction,component) (rate(eaka_reported_llm_tokens_total[5m]))
sum(eaka_http_inflight)
eaka_process_rss_bytes / 1024 / 1024
rate(eaka_process_cpu_seconds[5m])
```
CPU is approximately cores used, not percentage of all Mac cores. RSS is backend process memory, not unified MPS allocation or container/worker/whole-machine memory.

## Example alert expression (illustrative; calibrate after baseline)
```promql
(sum(rate(eaka_streams_total{outcome="stream_error"}[5m]))
 /
 sum(rate(eaka_streams_total[5m]))) > 0.05
and sum(increase(eaka_streams_total[5m])) >= 20
```
