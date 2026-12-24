"""Compare two measured JSON reports; descriptive statistics, not causal proof."""
import argparse
import json
from pathlib import Path

def compare(a,b):
    ca,cb=a["config"],b["config"]
    if not ca.get("dataset_sha256") or ca["dataset_sha256"]!=cb.get("dataset_sha256"):
        raise ValueError("Dataset mismatch")
    def value(key):
        if key=="p95_ms":
            return (a["success_latency_ms"]["elapsed_ms"]["p95"],
                    b["success_latency_ms"]["elapsed_ms"]["p95"])
        return a[key],b[key]
    output={}
    for k in ("p95_ms","quality_pass_rate","noncompletion_rate","conversation_pass_rate",
              "completed_per_second","reported_input_tokens_completed",
              "reported_output_tokens_completed","estimated_cost_completed"):
        x,y=value(k)
        output[k]={"baseline":x,"candidate":y,"candidate_minus_baseline":y-x if x is not None and y is not None else None,
                   "percent_change":100*(y-x)/x if x not in (0,None) and y is not None else None}
    return {"baseline_variant":ca.get("variant"),"candidate_variant":cb.get("variant"),
            "config_differences":{k:[ca.get(k),cb.get(k)] for k in sorted(set(ca)|set(cb)) if ca.get(k)!=cb.get(k)},
            "completed_sample_counts":[a["completed"],b["completed"]],
            "metrics":output,
            "note":"Check failure/quality changes and matched load/warmup/model before claiming improvements."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("candidate",type=Path)
    args=p.parse_args()
    print(json.dumps(compare(json.loads(args.baseline.read_text()),json.loads(args.candidate.read_text())),indent=2))

if __name__=="__main__":
    main()
