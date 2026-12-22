"""Run experiment chunks on this machine with a process pool."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ode.runner import run_chunk

log = logging.getLogger(__name__)


def run(
    config_path: Path,
    chunks: Sequence[int],
    results_root: Path,
    workers: int | None = None,
) -> list[Path]:
    """Run ``chunks`` in parallel. Each solve is single-threaded, so BLAS threads are
    pinned to 1 to avoid oversubscription."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    out: list[Path] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_chunk, config_path, i, results_root): i for i in chunks
        }
        for fut in as_completed(futures):
            path = fut.result()
            log.info("chunk %d done: %s", futures[fut], path)
            out.append(path)
    return sorted(out)
