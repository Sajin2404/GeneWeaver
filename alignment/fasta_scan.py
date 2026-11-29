from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from alignment.dask_gpu_aligner import run_distributed_gpu_alignment
from alignment.scoring import ScoringConfig, encode_dna
from parser.fasta_loader import load_fasta_encoded

SLA_SECONDS = 180.0  # 3-minute target ceiling


def run_fasta_off_target_scan(
    fasta_path: str | Path,
    grna: str | np.ndarray,
    gpu_kernel_runner: Callable[[np.ndarray, np.ndarray, int], List[Tuple[int, int]]],
    max_mismatches: int = 3,
    n_gpus: Optional[int] = None,
    partitions_per_worker: int = 1,
    scoring_config: Optional[ScoringConfig] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    contig_id, seq_enc = load_fasta_encoded(fasta_path)
    grna_enc = encode_dna(grna)

    result = run_distributed_gpu_alignment(
        seq_encoded=seq_enc,
        grna_encoded=grna_enc,
        max_mismatches=max_mismatches,
        gpu_kernel_runner=gpu_kernel_runner,
        n_gpus=n_gpus,
        partitions_per_worker=partitions_per_worker,
        score_hits=True,
        scoring_config=scoring_config,
    )

    elapsed_sec = round(time.perf_counter() - t0, 4)
    seq_len = int(len(seq_enc))
    throughput_bps = round(seq_len / max(elapsed_sec, 1e-9), 1)

    return {
        "week": 3,
        "fasta_file": str(Path(fasta_path).name),
        "contig_id": contig_id,
        "seq_len": seq_len,
        "grna_len": int(len(grna_enc)),
        "max_mismatches": max_mismatches,
        "elapsed_sec": elapsed_sec,
        "sla_target_sec": SLA_SECONDS,
        "within_3m_sla": elapsed_sec <= SLA_SECONDS,
        "throughput_bp_per_sec": throughput_bps,
        "requested_gpus": result["requested_gpus"],
        "workers_used": result["workers_used"],
        "chunks_processed": result["chunks_processed"],
        "bases_per_gpu": result["bases_per_gpu"],
        "chunk_summaries": result["chunk_summaries"],
        "hit_count": len(result["hits"]),
        "hits": result["hits"],
    }