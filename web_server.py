from __future__ import annotations

import csv
import io
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse

from alignment.cpu_baseline import CPUBaselineAlignment
from alignment.fasta_scan import SLA_SECONDS, run_fasta_off_target_scan
from alignment.gpu_aligner import is_cuda_available, run_gpu_alignment
from run_app import _normalize_hits, _run_cpu_hits, encode_dna, validate_grna

app = FastAPI(title="GeneWeaver Web Platform", version="1.0.0")
WEB_INDEX = Path(__file__).parent / "ui" / "web" / "index.html"


def _get_runner(backend: str, max_mismatches: int):
    use_gpu = False
    if backend == "gpu":
        if not is_cuda_available():
            raise HTTPException(status_code=400, detail="CUDA GPU requested, but no GPU is available.")
        use_gpu = True
    elif backend == "auto":
        use_gpu = is_cuda_available()

    if use_gpu:
        def _gpu_runner(target_seq: np.ndarray, grna_seq: np.ndarray, max_mm: int):
            hits, _, _ = run_gpu_alignment(target_seq, grna_seq, max_mismatches=max_mm)
            return hits
        return "gpu", _gpu_runner

    cpu = CPUBaselineAlignment(max_mismatches=max_mismatches)

    def _cpu_runner(target_seq: np.ndarray, grna_seq: np.ndarray, max_mm: int):
        return _run_cpu_hits(cpu, target_seq, grna_seq, max_mm)

    return "cpu", _cpu_runner


def _build_demo_fasta_bytes(grna: str) -> bytes:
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


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> str:
    if not WEB_INDEX.is_file():
        raise HTTPException(status_code=500, detail="Missing ui/web/index.html")
    return WEB_INDEX.read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "cuda_available": is_cuda_available(),
        "sla_target_sec": SLA_SECONDS,
    }


@app.post("/api/scan")
async def scan_off_target(
    grna: str = Form(...),
    max_mismatches: int = Form(3),
    backend: str = Form("auto"),
    use_demo: bool = Form(False),
    parity_check: bool = Form(False),
    fasta_file: UploadFile | None = File(None),
) -> Dict[str, Any]:
    try:
        clean_grna = validate_grna(grna)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not (0 <= max_mismatches <= 8):
        raise HTTPException(status_code=422, detail="max_mismatches must be between 0 and 8.")

    if use_demo:
        raw_bytes = _build_demo_fasta_bytes(clean_grna)
        display_name = "synthetic_demo_hits.fasta"
    else:
        if fasta_file is None or not fasta_file.filename:
            raise HTTPException(status_code=422, detail="Upload a FASTA file or enable Demo Genome.")
        raw_bytes = await fasta_file.read()
        if not raw_bytes.strip():
            raise HTTPException(status_code=422, detail="Uploaded FASTA file is empty.")
        display_name = fasta_file.filename

    active_backend, runner = _get_runner(backend, max_mismatches)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".fasta") as tmp:
        tmp.write(raw_bytes)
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
    report["backend"] = active_backend
    report["within_3m_sla"] = within_sla
    report["grna"] = clean_grna

    if parity_check:
        rng = np.random.default_rng(42)
        sample_seq = rng.integers(0, 5, size=200_000, dtype=np.uint8)
        sample_grna = encode_dna(clean_grna[:20]) if len(clean_grna) >= 20 else rng.integers(0, 4, size=20, dtype=np.uint8)
        cpu_aligner = CPUBaselineAlignment(max_mismatches=max_mismatches)
        cpu_hits = _normalize_hits(_run_cpu_hits(cpu_aligner, sample_seq, sample_grna, max_mismatches))
        active_hits = _normalize_hits(runner(sample_seq, sample_grna, max_mismatches))
        report["parity_match"] = set(cpu_hits) == set(active_hits)

    return report


@app.post("/api/batch-grna")
async def batch_grna(
    grnas_text: str = Form(...),
    max_mismatches: int = Form(3),
    backend: str = Form("auto"),
    use_demo: bool = Form(False),
    fasta_file: UploadFile | None = File(None),
) -> Dict[str, Any]:
    guides: List[str] = []
    for line in grnas_text.replace(",", "\n").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            try:
                guides.append(validate_grna(s))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not guides:
        raise HTTPException(status_code=422, detail="Provide at least one valid gRNA.")

    if use_demo:
        raw_bytes = _build_demo_fasta_bytes(guides[0])
        display_name = "synthetic_demo_hits.fasta"
    else:
        if fasta_file is None or not fasta_file.filename:
            raise HTTPException(status_code=422, detail="Upload a FASTA file or enable Demo Genome.")
        raw_bytes = await fasta_file.read()
        display_name = fasta_file.filename

    active_backend, runner = _get_runner(backend, max_mismatches)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".fasta") as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        rows = []
        for g in guides:
            rep = run_fasta_off_target_scan(
                fasta_path=tmp_path,
                grna=g,
                gpu_kernel_runner=runner,
                max_mismatches=max_mismatches,
            )
            hits = rep.get("hits", [])
            rows.append({
                "grna": g,
                "hit_count": len(hits),
                "max_severity_score": max((h.get("severity_score", 0.0) for h in hits), default=0.0),
                "elapsed_sec": rep.get("elapsed_sec"),
                "throughput_bp_per_sec": rep.get("throughput_bp_per_sec"),
                "within_3m_sla": bool(rep.get("within_3m_sla", rep.get("elapsed_sec", 0.0) < SLA_SECONDS)),
            })
    finally:
        tmp_path.unlink(missing_ok=True)

    ranked = sorted(rows, key=lambda r: (r["hit_count"], r["max_severity_score"]))
    return {
        "fasta_file": display_name,
        "backend": active_backend,
        "recommended_grna": ranked[0]["grna"],
        "guides": ranked,
    }


@app.post("/api/export-csv")
async def export_csv(payload: Dict[str, Any]) -> StreamingResponse:
    hits = payload.get("hits") or []
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["rank", "position", "severity_score", "mismatches", "seed_mismatches", "pam_motif", "pam_offset_bp", "mismatch_positions"])
    for idx, h in enumerate(hits, start=1):
        writer.writerow([
            idx,
            h.get("position"),
            h.get("severity_score"),
            h.get("mismatches"),
            h.get("seed_mismatches"),
            h.get("pam_motif"),
            h.get("pam_offset_bp"),
            ";".join(str(p) for p in (h.get("mismatch_positions") or [])),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=geneweaver_hits.csv"},
    )
