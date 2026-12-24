import argparse
import json
import os
import statistics
import time

from pathlib import Path

import httpx

from evaluation.metrics import (
    recall_at_k,
    reciprocal_rank_at_k,
    ndcg_at_k,
)


MODES = [
    "semantic",
    "keyword",
    "hybrid",
    "hybrid_rerank",
]


def load_dataset(path: str):

    records = []

    for line in Path(path).read_text(
        encoding="utf-8"
    ).splitlines():

        if line.strip():

            records.append(
                json.loads(line)
            )

    if not records:

        raise ValueError(
            "Golden dataset is empty"
        )

    return records


def resolve_documents(client):

    documents = {}

    offset = 0

    while True:

        response = client.get(
            "/api/v1/documents",

            params={
                "limit": 100,
                "offset": offset,
            },
        )

        response.raise_for_status()

        batch = response.json()

        for document in batch:

            if document["status"] != "ready":

                continue

            documents.setdefault(
                document["filename"],
                [],
            ).append(document)

        if len(batch) < 100:
            break

        offset += len(batch)

    return documents


def make_ground_truth(case, documents):

    relevance = {}

    for item in case["relevant"]:

        filename = item["filename"]

        matches = documents.get(
            filename,
            [],
        )

        if len(matches) != 1:

            raise ValueError(
                f"Expected one ready document: {filename}"
            )

        document = matches[0]

        if not (
            0 <= item["chunk_index"]
            < document["chunk_count"]
        ):

            raise ValueError(
                f"Invalid chunk label: {filename}"
            )

        identifier = (
            f"{document['id']}:"
            f"{item['chunk_index']}"
        )

        grade = int(
            item["grade"]
        )

        relevance[identifier] = max(
            grade,
            relevance.get(identifier, 0),
        )

    if not any(
        grade > 0
        for grade in relevance.values()
    ):

        raise ValueError(
            "This benchmark requires answerable cases"
        )

    return relevance


def search(
    client,
    case,
    mode,
    k,
    vector_mode,
    document_ids,
):

    started = time.perf_counter()

    response = client.post(
        "/api/v1/search",

        json={
            "query": case["query"],

            "keyword_query": (
                case.get("keyword_query")
            ),

            "mode": mode,

            "vector_mode": vector_mode,

            "top_k": k,

            "use_cache": False,

            "filters": {
                "document_ids": document_ids,
            },
        },
    )

    response.raise_for_status()

    result = response.json()

    ranked_ids = [

        (
            f"{hit['document_id']}:"
            f"{hit['chunk_index']}"
        )

        for hit in result["results"]
    ]

    client_latency = (
        time.perf_counter() - started
    ) * 1000

    return (
        ranked_ids,
        result["latency_ms"],
        client_latency,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-url",

        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--dataset",

        default=(
            "evaluation/golden_retrieval.jsonl"
        ),
    )

    parser.add_argument(
        "--k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--vector-mode",

        choices=["exact", "hnsw"],

        default="exact",
    )

    args = parser.parse_args()

    if (
        not 1 <= args.k <= 20

        or args.repeats < 1
    ):

        parser.error(
            "Invalid benchmark configuration"
        )

    token = os.environ.get(
        "BENCHMARK_TOKEN"
    )

    if not token:

        raise RuntimeError(
            "Set BENCHMARK_TOKEN first"
        )

    cases = load_dataset(
        args.dataset
    )

    with httpx.Client(
        base_url=args.base_url,

        timeout=180.0,

        headers={
            "Authorization": f"Bearer {token}"
        },
    ) as client:

        documents = resolve_documents(
            client
        )

        truth_sets = [

            make_ground_truth(
                case,
                documents,
            )

            for case in cases
        ]

        # Fixed corpus for all benchmark modes.
        filenames = {
            item["filename"]

            for case in cases

            for item in case["relevant"]
        }

        document_ids = sorted({

            documents[name][0]["id"]

            for name in filenames
        })

        # Warm up all models before measurements.
        for mode in MODES:

            search(
                client,

                cases[0],

                mode,

                args.k,

                args.vector_mode,

                document_ids,
            )

        results = {}

        for mode in MODES:

            recalls = []
            reciprocal_ranks = []
            ndcgs = []

            server_latencies = []
            client_latencies = []

            for _ in range(args.repeats):

                for case, relevance in zip(
                    cases,
                    truth_sets,
                ):

                    (
                        ids,
                        server_ms,
                        client_ms,
                    ) = search(
                        client,

                        case,

                        mode,

                        args.k,

                        args.vector_mode,

                        document_ids,
                    )

                    recalls.append(
                        recall_at_k(
                            ids,
                            relevance,
                            args.k,
                        )
                    )

                    reciprocal_ranks.append(
                        reciprocal_rank_at_k(
                            ids,
                            relevance,
                            args.k,
                        )
                    )

                    ndcgs.append(
                        ndcg_at_k(
                            ids,
                            relevance,
                            args.k,
                        )
                    )

                    server_latencies.append(
                        server_ms
                    )

                    client_latencies.append(
                        client_ms
                    )

            results[mode] = {
                "recall_at_k": round(
                    statistics.mean(recalls),
                    4,
                ),

                "mrr_at_k": round(
                    statistics.mean(
                        reciprocal_ranks
                    ),
                    4,
                ),

                "ndcg_at_k": round(
                    statistics.mean(ndcgs),
                    4,
                ),

                "median_server_ms": round(
                    statistics.median(
                        server_latencies
                    ),
                    2,
                ),

                "median_client_ms": round(
                    statistics.median(
                        client_latencies
                    ),
                    2,
                ),

                "samples": len(recalls),
            }

    print(
        json.dumps(
            {
                "k": args.k,

                "vector_mode": args.vector_mode,

                "unique_questions": len(cases),

                "repeats": args.repeats,

                "document_ids": document_ids,

                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":

    main()