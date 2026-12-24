"""Real HTTP/SSE benchmark for synthetic Module08 golden corpus (no paid calls by tests)."""
import argparse
import asyncio
import json
import hashlib
import math
import os
from collections import OrderedDict
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx

from evaluation.agent_metrics import score_agent_case
from evaluation.production_metrics import summarize, gate


class ProtocolError(ValueError):
    pass


async def frames(lines):
    event, data = "message", []
    async for line in lines:
        if not line:
            if data:
                try:
                    value=json.loads("\n".join(data))
                except ValueError as exc:
                    raise ProtocolError("Malformed frame") from exc
                if not isinstance(value,dict):
                    raise ProtocolError("Malformed payload")
                yield event, value
            event,data="message",[]
        elif line.startswith(":"):
            continue
        else:
            key,_,value=line.partition(":")
            value=value.removeprefix(" ")
            if key=="event":
                event=value
            elif key=="data":
                data.append(value)
    if data:
        raise ProtocolError("Incomplete frame")


def load_dataset(path):
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not cases or len({c["id"] for c in cases})!=len(cases):
        raise ValueError("Dataset must be nonempty with unique case IDs")
    grouped=OrderedDict()
    for c in cases:
        if not isinstance(c["answerable"],bool) or not c["scenario"] or not c["question"]:
            raise ValueError("Invalid case")
        grouped.setdefault(c["scenario"],[]).append(c)
    return grouped


def row_for(case, repeat):
    return {"id":case["id"], "scenario":case["scenario"], "repeat":repeat,
            "expected_intent":case.get("expected_intent"), "answerable":case["answerable"], "elapsed_ms":None,
            "first_progress_ms":None, "first_delta_ms":None, "final_ms":None}


async def measure_turn(client, cid, revision, case, repeat, cache, timeout):
    row = row_for(case, repeat)
    turn_id=str(uuid4())
    start=perf_counter()
    final=None
    fragments=[]
    terminal=None
    def elapsed():
        return (perf_counter()-start)*1000
    try:
        async with asyncio.timeout(timeout):
            async with client.stream("POST",f"/api/v1/conversations/{cid}/turns/stream",
                json={"question":case["question"],"client_turn_id":turn_id,
                      "expected_revision":revision,"top_k":5,"use_cache":cache},
                headers={"Accept":"text/event-stream"}) as response:
                row["http_status"]=response.status_code
                if response.status_code!=200:
                    row["outcome"]=("http_4xx" if 400<=response.status_code<500 else
                                    "http_5xx" if response.status_code>=500 else "unexpected_http")
                    return row
                if "text/event-stream" not in response.headers.get("content-type",""):
                    raise ProtocolError("Not SSE")
                async for event, value in frames(response.aiter_lines()):
                    if terminal is not None:
                        raise ProtocolError("Event after terminal frame")
                    if event=="progress" and row["first_progress_ms"] is None:
                        row["first_progress_ms"]=elapsed()
                    elif event=="delta":
                        if row["first_delta_ms"] is None:
                            row["first_delta_ms"]=elapsed()
                        fragments.append(value["text"])
                    elif event=="error":
                        terminal="error"
                        row["stream_status"]=int(value.get("status",500))
                    elif event=="final":
                        terminal="final"
                        row["final_ms"]=elapsed()
                        final=value
                if terminal=="error":
                    row["outcome"]="stream_error"
                    return row
                if (final is None or final["client_turn_id"]!=turn_id or
                        final["conversation_id"]!=cid or final["ordinal"]!=revision+1 or
                        row["first_progress_ms"] is None or row["first_delta_ms"] is None or
                        "".join(fragments)!=final["assistant"]["content"]):
                    raise ProtocolError("Incomplete or mismatched turn")
        row["elapsed_ms"]=elapsed()  # actual stream closed, before scoring
        score=score_agent_case(case,final["agent"],"agent")
        usage=final["total_usage"]  # includes summarization, unlike agent.total_usage
        row.update(score)
        row.update(input_tokens=usage["input_tokens"],output_tokens=usage["output_tokens"],
                   llm_calls=usage["calls"],graph_ms=final["agent"]["latency_ms"],
                   summary_status=final["summary_status"],history_tokens=final["history_context_tokens"],
                   replayed=final["replayed"],outcome="ok")
        return row
    except (TimeoutError,httpx.TimeoutException):
        row["outcome"]="timeout"
    except httpx.RequestError:
        row["outcome"]="transport_error"
    except (ProtocolError,KeyError,TypeError,ValueError):
        row["outcome"]="protocol_error"
    finally:
        if row["elapsed_ms"] is None:
            row["elapsed_ms"]=elapsed()
    return row


async def workload(client, grouped, repeats, concurrency, cache, timeout):
    sem=asyncio.Semaphore(concurrency)
    async def scenario(cases, repeat):
        async with sem:
            rows=[]
            cid=None
            cleanup_failed=False
            try:
                try:
                    async with asyncio.timeout(timeout):
                        r=await client.post("/api/v1/conversations",json={"title":"Module10 synthetic benchmark"})
                        r.raise_for_status()
                        cid=str(UUID(r.json()["id"]))
                except (TimeoutError,httpx.HTTPError,KeyError,TypeError,ValueError):
                    return [{**row_for(c,repeat),"outcome":"setup_error"} for c in cases], True
                revision=0
                for case in cases:
                    if rows and rows[-1]["outcome"]!="ok":
                        rows.append({**row_for(case,repeat),"outcome":"skipped_dependency"})
                        continue
                    row=await measure_turn(client,cid,revision,case,repeat,cache,timeout)
                    rows.append(row)
                    if row["outcome"]=="ok":
                        revision+=1
            finally:
                if cid is not None:
                    try:
                        async with asyncio.timeout(timeout):
                            r=await client.delete(f"/api/v1/conversations/{cid}")
                            r.raise_for_status()
                    except (TimeoutError,httpx.HTTPError):
                        cleanup_failed=True
            return rows,cleanup_failed
    start=perf_counter()
    results=await asyncio.gather(*(scenario(cases,i) for i in range(repeats)
                                   for cases in grouped.values()))
    return [r for batch,_ in results for r in batch],perf_counter()-start,sum(f for _,f in results)


def verified_base(url):
    p=urlsplit(url)
    if p.username or p.password or p.query or p.fragment or p.path not in {"","/"}:
        raise ValueError("Use a base URL without credentials/path")
    if p.scheme!="https" and not (p.scheme=="http" and p.hostname in {"127.0.0.1","localhost","::1"}):
        raise ValueError("HTTPS required for non-loopback benchmark")
    if not p.hostname:
        raise ValueError("Missing host")
    return url.rstrip("/")


async def run(args):
    grouped=load_dataset(args.dataset)
    dataset_hash=hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    base=verified_base(os.getenv("BENCHMARK_BASE_URL","http://127.0.0.1:8000"))
    cache=args.cache=="on"
    async with httpx.AsyncClient(base_url=base,timeout=httpx.Timeout(args.timeout,connect=5),
            headers={"Authorization":"Bearer "+os.environ["BENCHMARK_TOKEN"]},
            follow_redirects=False,trust_env=False,limits=httpx.Limits(max_connections=args.concurrency+1)) as client:
        warmup_report=None
        if args.warmup:
            warm,warm_wall,warm_cleanup=await workload(client,grouped,args.warmup,args.concurrency,cache,args.timeout)
            warmup_report={"cases":len(warm),"completed":sum(r["outcome"]=="ok" for r in warm),
                           "wall_seconds":warm_wall,"cleanup_uncertain":warm_cleanup}
        rows,wall,cleanup=await workload(client,grouped,args.repeats,args.concurrency,cache,args.timeout)
    prices=(args.input_price,args.output_price) if args.input_price is not None else None
    report=summarize(rows,wall,prices)
    report["config"]={"cache":args.cache,"repeats":args.repeats,"concurrency":args.concurrency,
                      "timeout_seconds":args.timeout,"warmup_repeats":args.warmup,
                      "price_per_million":prices,"dataset_cases":sum(map(len,grouped.values())),
                      "dataset_sha256":dataset_hash,"variant":args.variant}
    report["warmup"]=warmup_report
    report["cleanup_uncertain"]=cleanup+(warmup_report["cleanup_uncertain"] if warmup_report else 0)
    report["gate"]=gate(report,args.min_samples,args.max_p95_ms,args.min_quality,args.max_error_rate)
    report["details"]=rows  # no question/answer/quote/JWT/owner ID
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path(__file__).with_name("golden_agent.jsonl"))
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--concurrency",type=int,default=1)
    p.add_argument("--warmup",type=int,default=0,help="Unmeasured repeats (still calls LLM)")
    p.add_argument("--cache",choices=("on","off"),default="off")
    p.add_argument("--variant",default="reference",help="Non-sensitive experiment name")
    p.add_argument("--timeout",type=float,default=210)
    p.add_argument("--input-price",type=float,help="Currency units per million input tokens")
    p.add_argument("--output-price",type=float)
    p.add_argument("--max-p95-ms",type=float)
    p.add_argument("--min-quality",type=float)
    p.add_argument("--max-error-rate",type=float)
    p.add_argument("--min-samples",type=int,default=20)
    p.add_argument("--output",type=Path,required=True,help="New JSON report; never overwrites")
    args=p.parse_args()
    if (not 1<=args.repeats<=100 or not 1<=args.concurrency<=8 or not 0<=args.warmup<=10
            or not math.isfinite(args.timeout) or args.timeout<=0 or args.min_samples<1
            or (args.input_price is None)!=(args.output_price is None)
            or any(not math.isfinite(v) or v<0 for v in
                   (args.input_price,args.output_price,args.max_p95_ms) if v is not None)
            or any(not 0<=v<=1 for v in (args.min_quality,args.max_error_rate) if v is not None)):
        p.error("Invalid benchmark configuration")
    if args.output.exists():
        p.error("Output already exists")
    if not os.getenv("BENCHMARK_TOKEN"):
        p.error("Set BENCHMARK_TOKEN (dedicated test-user JWT)")
    report=asyncio.run(run(args))
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!="details"},indent=2,ensure_ascii=False))
    return 2 if (report["gate"]["passed"] is False or report["cleanup_uncertain"]
                 or report["completed"]==0) else 0


if __name__=="__main__":
    raise SystemExit(main())
