import argparse
import gc
import json
import statistics
import time

import numpy as np
import torch

from app.core.config import get_settings
from app.rag.embeddings import EmbeddingEngine


def build_dataset(
    count: int,
) -> list[str]:

    templates = [
        (
            "Employees receive annual paid vacation "
            "and professional development benefits. "
        ),
        (
            "Remote work arrangements require "
            "written manager approval. "
        ),
        (
            "Database backups are encrypted "
            "and retained according to company policy. "
        ),
        (
            "Customer support requests must be "
            "reviewed within the service level agreement. "
        ),
    ]

    return [

        (
            templates[i % len(templates)]
            * (3 + i % 12)
        ).strip()

        for i in range(count)
    ]


def synchronize(device: str):

    if device == "mps":

        torch.mps.synchronize()


def measure(
    encoder,
    texts,
    batch_size: int,
    repeats: int,
) -> dict:

    # Warm-up.
    encoder.encode_passages(
        texts[:batch_size],
        batch_size=batch_size,
    )

    synchronize(encoder.device)

    timings = []

    for _ in range(repeats):

        synchronize(encoder.device)

        start = time.perf_counter()

        vectors = encoder.encode_passages(
            texts,
            batch_size=batch_size,
        )

        synchronize(encoder.device)

        elapsed = (
            time.perf_counter() - start
        )

        timings.append(elapsed)

        assert vectors.shape == (
            len(texts),
            encoder.dimension,
        )

        np.testing.assert_allclose(
            np.linalg.norm(vectors, axis=1),
            1.0,
            atol=1e-4,
        )

    median = statistics.median(
        timings
    )

    return {
        "device": encoder.device,
        "batch_size": batch_size,
        "passages": len(texts),
        "repeats": repeats,
        "median_seconds": round(median, 4),
        "min_seconds": round(min(timings), 4),
        "passages_per_second": round(
            len(texts) / median,
            2,
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--count",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[8, 16, 32],
    )

    args = parser.parse_args()

    if (
        args.count < 1
        or args.repeats < 1
        or any(
            size < 1
            for size in args.batch_sizes
        )
    ):

        parser.error(
            "Count, repeats and batch sizes must be positive"
        )

    settings = get_settings()

    texts = build_dataset(
        args.count
    )

    devices = ["cpu"]

    if torch.backends.mps.is_available():

        devices.append("mps")

    results = []

    for device in devices:

        try:

            encoder = EmbeddingEngine(
                settings,
                requested_device=device,
                allow_cpu_fallback=False,
            )

            for batch_size in args.batch_sizes:

                result = measure(
                    encoder,
                    texts,
                    batch_size,
                    args.repeats,
                )

                results.append(result)

        except (
            RuntimeError,
            NotImplementedError,
        ) as exc:

            results.append({
                "device": device,
                "error": type(exc).__name__,
                "status": "benchmark failed",
            })

        finally:

            if "encoder" in locals():

                del encoder

            gc.collect()

            if device == "mps":

                torch.mps.empty_cache()

    print(
        json.dumps(
            {
                "model": settings.embedding_model,
                "revision": settings.embedding_revision,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":

    main()