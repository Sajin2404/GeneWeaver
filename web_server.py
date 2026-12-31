from __future__ import annotations

import csv
import io
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi.responses import Response
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse

from alignment.cpu_baseline import CPUBaselineAlignment
from alignment.fasta_scan import SLA_SECONDS
from alignment.gpu_aligner import is_cuda_available, run_gpu_alignment
from app_core.gpu_bridge import forward_multipart, get_colab_url, probe_colab, set_colab_url
from app_core.workflows import (
    build_demo_fasta_bytes,
    parse_grna_batch,
    run_batch_grna_workflow,
    run_single_grna_workflow,
)
from run_app import _run_cpu_hits, validate_grna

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


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> str:
    if not WEB_INDEX.is_file():
        raise HTTPException(status_code=500, detail="Missing ui/web/index.html")
    return WEB_INDEX.read_text(encoding="utf-8")



@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(content='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" fill="#0f1624"/><path d="M10 6c0 6 12 6 12 12s-12 6-12 12" fill="none" stroke="#38bdf8" stroke-width="2.4" stroke-linecap="round"/><path d="M22 6c0 6-12 6-12 12s12 6 12 12" fill="none" stroke="#f59e0b" stroke-width="2.4" stroke-linecap="round"/></svg>', media_type="image/svg+xml")


@app.get("/api/diagnostics")
def api_diagnostics():
    checks = []
    def add_check(name: str, ok: bool, detail: str):
        checks.append({"name": name, "ok": ok, "detail": detail})

    try:
        from app_core import workflows, gpu_bridge
        add_check("workflows_module", True, f"SLA={getattr(workflows, 'SLA_SECONDS', 'n/a')}s")
        colab = gpu_bridge.get_colab_status() if hasattr(gpu_bridge, "get_colab_status") else {}
        add_check("gpu_bridge", True, f"connected={bool(colab.get('connected'))}")
    except Exception as exc:
        add_check("app_core_imports", False, str(exc))

    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        detail = torch.cuda.get_device_name(0) if cuda_ok else "No local CUDA GPU (Colab bridge supported)"
        add_check("local_cuda", cuda_ok, detail)
    except Exception as exc:
        add_check("local_cuda", False, f"torch check: {exc}")

    return {"ok": all(c["ok"] for c in checks if c["name"] != "local_cuda"), "checks": checks}

@app.get("/api/health")
def health() -> Dict[str, Any]:
    colab = probe_colab() if get_colab_url() else {"connected": False, "url": "", "cuda_available": False}
    return {
        "status": "ok",
        "cuda_available": is_cuda_available() or bool(colab.get("cuda_available")),
        "local_cuda_available": is_cuda_available(),
        "colab": colab,
        "sla_target_sec": SLA_SECONDS,
    }


@app.get("/api/colab/status")
def colab_status() -> Dict[str, Any]:
    return probe_colab()


@app.post("/api/colab/connect")
def colab_connect(colab_url: str = Form("")) -> Dict[str, Any]:
    cleaned = set_colab_url(colab_url)
    if not cleaned:
        return {"connected": False, "url": "", "cuda_available": False, "reason": "Cleared Colab GPU URL"}
    status = probe_colab(cleaned)
    if not status["connected"]:
        raise HTTPException(status_code=502, detail=f"Could not reach Colab endpoint: {status['reason']}")
    return status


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
        raw_bytes = build_demo_fasta_bytes(clean_grna)
        display_name = "synthetic_demo_hits.fasta"
        file_tuple = None
    else:
        if fasta_file is None or not fasta_file.filename:
            raise HTTPException(status_code=422, detail="Upload a FASTA file or enable Demo Genome.")
        raw_bytes = await fasta_file.read()
        if not raw_bytes.strip():
            raise HTTPException(status_code=422, detail="Uploaded FASTA file is empty.")
        display_name = fasta_file.filename
        file_tuple = (display_name, raw_bytes, "application/octet-stream")

    if backend in ("auto", "gpu") and get_colab_url():
        remote_res = forward_multipart(
            "/api/scan",
            {
                "grna": clean_grna,
                "max_mismatches": str(max_mismatches),
                "backend": "gpu",
                "use_demo": "true" if use_demo else "false",
                "parity_check": "true" if parity_check else "false",
            },
            file_tuple,
        )
        if remote_res is not None:
            remote_res["backend"] = "colab-gpu"
            return remote_res

    active_backend, runner = _get_runner(backend, max_mismatches)
    return run_single_grna_workflow(
        grna=clean_grna,
        fasta_bytes=raw_bytes,
        display_name=display_name,
        backend_name=active_backend,
        runner=runner,
        max_mismatches=max_mismatches,
        parity_check=parity_check,
    )


@app.post("/api/batch-grna")
async def batch_grna(
    grnas_text: str = Form(...),
    max_mismatches: int = Form(3),
    backend: str = Form("auto"),
    use_demo: bool = Form(False),
    fasta_file: UploadFile | None = File(None),
) -> Dict[str, Any]:
    try:
        guides = parse_grna_batch(grnas_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if use_demo:
        raw_bytes = build_demo_fasta_bytes(guides[0])
        display_name = "synthetic_demo_hits.fasta"
        file_tuple = None
    else:
        if fasta_file is None or not fasta_file.filename:
            raise HTTPException(status_code=422, detail="Upload a FASTA file or enable Demo Genome.")
        raw_bytes = await fasta_file.read()
        display_name = fasta_file.filename
        file_tuple = (display_name, raw_bytes, "application/octet-stream")

    if backend in ("auto", "gpu") and get_colab_url():
        remote_res = forward_multipart(
            "/api/batch-grna",
            {
                "grnas_text": grnas_text,
                "max_mismatches": str(max_mismatches),
                "backend": "gpu",
                "use_demo": "true" if use_demo else "false",
            },
            file_tuple,
        )
        if remote_res is not None:
            remote_res["backend"] = "colab-gpu"
            return remote_res

    active_backend, runner = _get_runner(backend, max_mismatches)
    return run_batch_grna_workflow(
        grnas_text=grnas_text,
        fasta_bytes=raw_bytes,
        display_name=display_name,
        backend_name=active_backend,
        runner=runner,
        max_mismatches=max_mismatches,
    )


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


from pydantic import BaseModel, Field
from app_core.database_scanner import scan_database

REPORTS_DIR = Path(__file__).parent / "reports"


class DatabaseScanRequest(BaseModel):
    db_path: str = Field(..., min_length=1)
    guides: List[str] | None = None
    max_mismatches: int = Field(default=3, ge=0, le=8)
    batch_size: int = Field(default=25, ge=1, le=5000)
    backend: str = Field(default="cpu")
    save_report: bool = Field(default=True)


@app.post("/api/database-scan")
def api_database_scan(req: DatabaseScanRequest) -> Dict[str, Any]:
    try:
        return scan_database(
            db_path=req.db_path,
            guides=req.guides,
            max_mismatches=req.max_mismatches,
            batch_size=req.batch_size,
            backend=req.backend,
            reports_dir=REPORTS_DIR if req.save_report else None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/reports")
def list_reports() -> Dict[str, Any]:
    if not REPORTS_DIR.exists():
        return {"reports": []}
    items = []
    for run_dir in sorted(REPORTS_DIR.iterdir(), reverse=True):
        if run_dir.is_dir() and (run_dir / "report.json").is_file():
            items.append({
                "run_id": run_dir.name,
                "report_json": str(run_dir / "report.json"),
                "report_md": str(run_dir / "report.md"),
            })
    return {"reports": items[:50]}
