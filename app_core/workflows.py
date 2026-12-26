from __future__ import annotations

import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

from alignment.cpu_baseline import CPUBaselineAlignment
from alignment.fasta_scan import SLA_SECONDS, run_fasta_off_target_scan
from run_app import _normalize_hits, _run_cpu_hits, encode_dna, validate_grna


def build_demo_fasta_bytes(grna: str) -> bytes:
    hit1 = grna[:5] + ("T" if grna[5] != "T" else "A") + grna[6:]
    hit2 = (
        grna[:2]
        + ("T" if grna[2] != "T" else "G")
        + grna[3:14]
        + ("C" if grna[14] != "C" else "A")
        + grna[15:]
    )
    seq = ("A" * 100) + hit1 + ("C" * 380) + hit2 + ("G" * 500)
    return f">chr_demo_hits\n{seq}\n".encode("utf-8")


def parse_grna_batch(grnas_text: str) -> List[str]:
    guides: List[str] = []
    for line in grnas_text.replace(",", "\n").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            guides.append(validate_grna(s))
    if not guides:
        raise ValueError("Provide at least one valid gRNA.")
    return guides


def run_single_grna_workflow(
    grna: str,
    fasta_bytes: bytes,
    display_name: str,
    backend_name: str,
    runner: Callable[[np.ndarray, np.ndarray, int], Any],
    max_mismatches: int = 3,
    parity_check: bool = False,
) -> Dict[str, Any]:
    clean_grna = validate_grna(grna)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".fasta") as tmp:
        tmp.write(fasta_bytes)
        tmp_path = Path(tmp.name)
    try:
        report = run_fasta_off_target_scan(
            fasta_path=tmp_path,
            grna=clean_grna,
            gpu_kernel_runner=runner,
            max_mismatches=max_mismatches,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    within_sla = bool(report.get("within_3m_sla", report.get("elapsed_sec", 0.0) < SLA_SECONDS))
    report["run_id"] = str(uuid.uuid4())
    report["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    report["fasta_file"] = display_name
    report["backend"] = backend_name
    report["within_3m_sla"] = within_sla
    report["grna"] = clean_grna

    if parity_check:
        rng = np.random.default_rng(42)
        sample_seq = rng.integers(0, 5, size=200_000, dtype=np.uint8)
        sample_grna = (
            encode_dna(clean_grna[:20])
            if len(clean_grna) >= 20
            else rng.integers(0, 4, size=20, dtype=np.uint8)
        )
        cpu_aligner = CPUBaselineAlignment(max_mismatches=max_mismatches)
        cpu_hits = _normalize_hits(_run_cpu_hits(cpu_aligner, sample_seq, sample_grna, max_mismatches))
        active_hits = _normalize_hits(runner(sample_seq, sample_grna, max_mismatches))
        report["parity_match"] = set(cpu_hits) == set(active_hits)

    return report


def run_batch_grna_workflow(
    grnas_text: str,
    fasta_bytes: bytes,
    display_name: str,
    backend_name: str,
    runner: Callable[[np.ndarray, np.ndarray, int], Any],
    max_mismatches: int = 3,
) -> Dict[str, Any]:
    guides = parse_grna_batch(grnas_text)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".fasta") as tmp:
        tmp.write(fasta_bytes)
        tmp_path = Path(tmp.name)
    try:
        rows: List[Dict[str, Any]] = []
        for g in guides:
            rep = run_fasta_off_target_scan(
                fasta_path=tmp_path,
                grna=g,
                gpu_kernel_runner=runner,
                max_mismatches=max_mismatches,
            )
            hits = rep.get("hits", [])
            rows.append(
                {
                    "grna": g,
                    "hit_count": len(hits),
                    "max_severity_score": max((h.get("severity_score", 0.0) for h in hits), default=0.0),
                    "elapsed_sec": rep.get("elapsed_sec"),
                    "throughput_bp_per_sec": rep.get("throughput_bp_per_sec"),
                    "within_3m_sla": bool(rep.get("within_3m_sla", rep.get("elapsed_sec", 0.0) < SLA_SECONDS)),
                }
            )
    finally:
        tmp_path.unlink(missing_ok=True)

    ranked = sorted(rows, key=lambda r: (r["hit_count"], r["max_severity_score"]))
    return {
        "fasta_file": display_name,
        "backend": backend_name,
        "recommended_grna": ranked[0]["grna"],
        "guides": ranked,
    }
