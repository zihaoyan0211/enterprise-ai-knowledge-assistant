"""Bounded-cardinality, process-local telemetry. No prompts/IDs/answers in labels."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
import asyncio

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, GCCollector
import psutil

# Seconds, deliberately cover fast HTTP and slow local/cloud AI inference.
BUCKETS = (.005, .01, .025, .05, .1, .25, .5, 1, 2, 3, 5, 8, 10, 15, 20,
           30, 45, 60, 90, 120, 180, 240, 360)
STAGES = frozenset({"snapshot", "summary", "context_pack", "agent", "publish", "search"})
EVENTS = frozenset({"progress", "delta", "final", "error"})
METHODS = frozenset({"GET", "POST", "PATCH", "DELETE", "PUT", "HEAD", "OPTIONS"})
PREFIX = "eaka_"


class Metrics:
    def __init__(self):
        r = self.registry = CollectorRegistry()
        def counter(name, doc, labels=()):
            return Counter(PREFIX+name, doc, labels, registry=r)
        def histogram(name, doc, labels=(), buckets=BUCKETS):
            return Histogram(PREFIX+name, doc, labels, buckets=buckets, registry=r)
        self.requests = counter("http_requests", "HTTP attempts, final status and outcome",
                                ("method", "route", "status", "outcome"))
        self.http_duration = histogram("http_request_duration_seconds",
            "ASGI ingress to final body accepted or termination", ("method", "route", "outcome"))
        self.active = Gauge(PREFIX+"http_inflight", "Active HTTP requests excluding probes",
                            registry=r)
        self.streams = counter("streams", "Conversation SSE attempts; outcome independent of HTTP",
                               ("outcome",))
        self.stream_milestone = histogram("stream_event_seconds",
            "ASGI ingress to first event prepared for yield", ("event", "outcome"))
        self.phases = histogram("phase_duration_seconds", "Timed conversation phases",
                                ("phase", "outcome"))
        self.turns = counter("turn_results", "Committed/replayed results reported by service",
                             ("kind", "status"))
        self.usage = counter("reported_llm_tokens", "Observed reported usage, not billing",
                             ("direction", "component"))
        self.calls = counter("reported_llm_calls", "Reported completed LLM calls", ("component",))
        self.summary = counter("summaries", "Summary step outcomes", ("status",))
        self.rounds = histogram("agent_retrieval_rounds", "Rounds for completed graph runs",
                                buckets=(0, 1, 2, 3, 4, 6, 10, 20))
        self.tool_calls = histogram("agent_tool_calls", "Search calls in completed graphs",
                                    buckets=(0, 1, 2, 3, 4, 6, 10, 20))
        self.retrieval = counter("retrieval_requests", "Completed tool searches by cache outcome",
                                 ("cache",))
        process = psutil.Process()
        rss = Gauge(PREFIX+"process_rss_bytes", "Current process RSS", registry=r)
        rss.set_function(lambda: process.memory_info().rss)
        cpu = Gauge(PREFIX+"process_cpu_seconds", "Cumulative user+system CPU seconds", registry=r)
        cpu.set_function(lambda: process.cpu_times().user + process.cpu_times().system)
        GCCollector(registry=r)


@dataclass
class RequestMeasurement:
    metrics: Metrics
    start: float
    milestones: dict[str, float] = field(default_factory=dict)
    is_stream: bool = False
    error_status: int | None = None


current: ContextVar[RequestMeasurement | None] = ContextVar("eaka_measurement", default=None)


def stream_event(event: str, error_status: int | None = None):
    """Called before a Module09 SSE yield, not proof of client delivery."""
    m = current.get()
    if m and event in EVENTS:
        m.is_stream = True
        m.milestones.setdefault(event, perf_counter()-m.start)
        if event == "error":
            m.error_status = error_status


@contextmanager
def phase(name: str):
    m = current.get()
    if m is None or name not in STAGES:
        yield
        return
    start = perf_counter()
    outcome = "ok"
    try:
        yield
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    except BaseException:
        outcome = "error"
        raise
    finally:
        m.metrics.phases.labels(name, outcome).observe(perf_counter()-start)


def record_usage(usage, component: str):
    m = current.get()
    if m is not None and component in {"summary", "agent"}:
        m.metrics.usage.labels("input", component).inc(max(0, usage.input_tokens))
        m.metrics.usage.labels("output", component).inc(max(0, usage.output_tokens))
        m.metrics.calls.labels(component).inc(max(0, usage.calls))


def record_summary(summary):
    m = current.get()
    if m is not None:
        status = summary.status if summary.status in {
            "unchanged", "updated", "budget_skip", "invalid_summary", "fallback"} else "other"
        m.metrics.summary.labels(status).inc()
        record_usage(summary.usage, "summary")


def record_agent(agent):
    m = current.get()
    if m is not None:
        record_usage(agent.total_usage, "agent")
        m.metrics.rounds.observe(agent.retrieval_rounds)
        m.metrics.tool_calls.observe(agent.tool_calls)


def record_search(cache_hit: bool):
    m = current.get()
    if m is not None:
        m.metrics.retrieval.labels("hit" if cache_hit else "miss").inc()


def record_turn(result):
    m = current.get()
    if m is not None:
        status = result.agent.chat.status
        m.metrics.turns.labels("replay" if result.replayed else "commit",
                               status if status in {"answered", "abstained"} else "other").inc()
