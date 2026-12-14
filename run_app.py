import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from Bio import SeqIO
import numpy as np

from alignment.cpu_baseline import CPUBaselineAlignment, run_cpu_benchmark
from alignment.fasta_scan import SLA_SECONDS, run_fasta_off_target_scan
from alignment.gpu_aligner import is_cuda_available, run_gpu_alignment
from app_core.logging_setup import configure_logging, get_logger

try:
    from parser.fasta_loader import encode_dna, load_fasta_encoded
except ImportError:
    from alignment.scoring import encode_dna as _scoring_encode_dna

    def encode_dna(seq: str) -> np.ndarray:
        return np.asarray(_scoring_encode_dna(seq), dtype=np.uint8)

    def load_fasta_encoded(fasta_path: Path):
        record = next(SeqIO.parse(str(fasta_path), "fasta"), None)
        if record is None:
            raise ValueError(f"No FASTA records found in {fasta_path}")
        contig_id = str(record.id or record.name or "contig_0")
        return contig_id, encode_dna(str(record.seq))


logger = get_logger("geneweaver.cli")
VALID_BASES = set("ACGTN")


def _normalize_hits(hits) -> list:
    if hits is None:
        return []
    if isinstance(hits, np.ndarray):
        items = hits.tolist()
    else:
        items = list(hits)
    normalized = []
    for item in items:
        if isinstance(item, dict):
            normalized.append(json.dumps(item, sort_keys=True, default=str))
        elif isinstance(item, list):
            normalized.append(tuple(item))
        else:
            normalized.append(item)
    return normalized


def validate_grna(grna: str) -> str:
    cleaned = grna.strip().upper()
    if len(cleaned) < 10:
        raise ValueError(f"Invalid gRNA length ({len(cleaned)} bp); expected at least 10 bp.")
    invalid = sorted(set(cleaned) - VALID_BASES)
    if invalid:
        raise ValueError(f"Invalid bases in gRNA: {''.join(invalid)}")
    return cleaned


def validate_fasta_path(fasta_str: str) -> Path:
    path = Path(fasta_str)
    if not path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"FASTA file is empty: {path}")
    return path


def _run_cpu_hits(cpu: CPUBaselineAlignment, target_seq: np.ndarray, grna_seq: np.ndarray, max_mm: int):
    cpu.max_mismatches = max_mm
    if hasattr(cpu, "find_alignments"):
        res = cpu.find_alignments(target_seq, grna_seq)
        return res[0] if isinstance(res, tuple) else res
    bench = run_cpu_benchmark(target_seq, grna_seq, max_mismatches=max_mm)
    return bench[0] if isinstance(bench, tuple) else bench


def build_runner(backend: str, max_mismatches: int):
    use_gpu = False
    if backend == "gpu":
        if not is_cuda_available():
            raise RuntimeError("--backend gpu requested, but no CUDA-capable GPU is available.")
        use_gpu = True
    elif backend == "auto":
        use_gpu = is_cuda_available()

    if use_gpu:
        logger.info("Initializing CUDA aligner backend with JIT warm-up")
        _ = run_gpu_alignment(
            np.zeros(4096, dtype=np.uint8),
            np.zeros(20, dtype=np.uint8),
            max_mismatches=min(max_mismatches, 3),
        )

        def _gpu_runner(target_seq: np.ndarray, grna_seq: np.ndarray, max_mm: int):
            hits, _, _ = run_gpu_alignment(target_seq, grna_seq, max_mismatches=max_mm)
            return hits

        return "gpu", _gpu_runner

    logger.info("Initializing CPU baseline aligner backend")
    cpu = CPUBaselineAlignment(max_mismatches=max_mismatches)

    def _cpu_runner(target_seq: np.ndarray, grna_seq: np.ndarray, max_mm: int):
        return _run_cpu_hits(cpu, target_seq, grna_seq, max_mm)

    return "cpu", _cpu_runner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="geneweaver",
        description="GeneWeaver CRISPR Off-Target Analysis & Benchmark CLI",
    )
    parser.add_argument(
        "--mode",
        choices=["off-target", "benchmark", "batch-grna", "inspect"],
        default="off-target",
    )
    parser.add_argument("--fasta", help="Path to target FASTA file")
    parser.add_argument("--grna", help="Guide RNA sequence (e.g., 20-bp ACGT)")
    parser.add_argument("--grnas", help="Comma-separated gRNAs for batch-grna mode")
    parser.add_argument("--grnas-file", help="File with one gRNA per line for batch-grna mode")
    parser.add_argument("--report-json", help="Existing report JSON for inspect mode")
    parser.add_argument("--max-mismatches", type=int, default=3)
    parser.add_argument("--n-gpus", type=int, default=1)
    parser.add_argument("--partitions-per-worker", type=int, default=1)
    parser.add_argument("--backend", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--parity-check", action="store_true")
    parser.add_argument("--strict-sla", action="store_true")
    parser.add_argument("--no-tui", action="store_true")
    parser.add_argument("--out-json", default="data/last_scan_report.json")
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(level=args.log_level, log_file="logs/geneweaver.log")

    run_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc).isoformat()

    try:
        if args.max_mismatches < 0 or args.max_mismatches > 8:
            raise ValueError("--max-mismatches must be between 0 and 8.")

        if args.mode == "inspect":
            if args.report_json:
                rep_path = Path(args.report_json)
                if not rep_path.is_file():
                    raise FileNotFoundError(f"Report JSON not found: {rep_path}")
                data = json.loads(rep_path.read_text(encoding="utf-8"))
                payload = {
                    "schema_version": "1.0",
                    "run_id": run_id,
                    "timestamp_utc": started_at,
                    "mode": "inspect",
                    "source": str(rep_path),
                    "contig_id": data.get("contig_id"),
                    "seq_len": data.get("seq_len"),
                    "elapsed_sec": data.get("elapsed_sec"),
                    "within_3m_sla": data.get("within_3m_sla"),
                    "hit_count": len(data.get("hits", [])),
                }
            else:
                fasta_path = validate_fasta_path(args.fasta or "")
                contig_id, seq_enc = load_fasta_encoded(fasta_path)
                values, counts = np.unique(seq_enc, return_counts=True)
                payload = {
                    "schema_version": "1.0",
                    "run_id": run_id,
                    "timestamp_utc": started_at,
                    "mode": "inspect",
                    "fasta_file": str(fasta_path),
                    "contig_id": contig_id,
                    "seq_len": int(seq_enc.size),
                    "base_code_counts": {str(int(k)): int(v) for k, v in zip(values, counts)},
                }
            print(json.dumps(payload, indent=2))
            return 0

        fasta_path = validate_fasta_path(args.fasta or "")
        active_backend, runner = build_runner(args.backend, args.max_mismatches)

        if args.mode == "batch-grna":
            guides: list[str] = []
            if args.grnas_file:
                gf = Path(args.grnas_file)
                if not gf.is_file():
                    raise FileNotFoundError(f"gRNAs file not found: {gf}")
                for line in gf.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s and not s.startswith("#"):
                        guides.append(validate_grna(s))
            if args.grnas:
                for item in args.grnas.split(","):
                    if item.strip():
                        guides.append(validate_grna(item))
            if not guides:
                raise ValueError("Provide at least one gRNA via --grnas or --grnas-file.")

            rows = []
            sla_ok = True
            for g in guides:
                rep = run_fasta_off_target_scan(
                    fasta_path=fasta_path,
                    grna=g,
                    gpu_kernel_runner=runner,
                    max_mismatches=args.max_mismatches,
                    n_gpus=args.n_gpus,
                    partitions_per_worker=args.partitions_per_worker,
                )
                hits = rep.get("hits", [])
                within_sla = bool(rep.get("within_3m_sla", rep.get("elapsed_sec", 0.0) < SLA_SECONDS))
                sla_ok = sla_ok and within_sla
                rows.append({
                    "grna": g,
                    "hit_count": len(hits),
                    "max_severity_score": max((h.get("severity_score", 0.0) for h in hits), default=0.0),
                    "elapsed_sec": rep.get("elapsed_sec"),
                    "throughput_bp_per_sec": rep.get("throughput_bp_per_sec"),
                    "within_3m_sla": within_sla,
                })

            ranked = sorted(rows, key=lambda r: (r["hit_count"], r["max_severity_score"]))
            payload = {
                "schema_version": "1.0",
                "run_id": run_id,
                "timestamp_utc": started_at,
                "mode": "batch-grna",
                "backend": active_backend,
                "fasta_file": str(fasta_path),
                "recommended_grna": ranked[0]["grna"],
                "all_within_3m_sla": sla_ok,
                "guides": ranked,
            }
            out_path = Path(args.out_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            print(json.dumps(payload, indent=2, default=str))
            if args.strict_sla and not sla_ok:
                logger.error("Strict SLA check failed in batch-grna mode.")
                return 1
            return 0

        grna = validate_grna(args.grna or "")
        report = run_fasta_off_target_scan(
            fasta_path=fasta_path,
            grna=grna,
            gpu_kernel_runner=runner,
            max_mismatches=args.max_mismatches,
            n_gpus=args.n_gpus,
            partitions_per_worker=args.partitions_per_worker,
        )
        within_sla = bool(report.get("within_3m_sla", report.get("elapsed_sec", 0.0) < SLA_SECONDS))
        report["run_id"] = run_id
        report["timestamp_utc"] = started_at
        report["backend"] = active_backend
        report["within_3m_sla"] = within_sla
        report.setdefault("grna", grna)

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

        if args.mode == "benchmark":
            parity_match = None
            if args.parity_check:
                rng = np.random.default_rng(42)
                sample_seq = rng.integers(0, 5, size=200_000, dtype=np.uint8)
                sample_grna = encode_dna(grna[:20]) if len(grna) >= 20 else rng.integers(0, 4, size=20, dtype=np.uint8)
                cpu_aligner = CPUBaselineAlignment(max_mismatches=args.max_mismatches)
                cpu_hits = _normalize_hits(_run_cpu_hits(cpu_aligner, sample_seq, sample_grna, args.max_mismatches))
                gpu_hits = _normalize_hits(runner(sample_seq, sample_grna, args.max_mismatches))
                parity_match = set(cpu_hits) == set(gpu_hits)

            bench_payload = {
                "schema_version": "1.0",
                "run_id": run_id,
                "timestamp_utc": started_at,
                "mode": "benchmark",
                "backend": active_backend,
                "fasta_file": str(fasta_path),
                "seq_len": report.get("seq_len"),
                "elapsed_sec": report.get("elapsed_sec"),
                "sla_target_sec": SLA_SECONDS,
                "within_3m_sla": within_sla,
                "throughput_bp_per_sec": report.get("throughput_bp_per_sec"),
                "workers_used": report.get("workers_used"),
                "chunks_processed": report.get("chunks_processed"),
                "parity_match": parity_match,
            }
            print(json.dumps(bench_payload, indent=2, default=str))
            if args.strict_sla and not within_sla:
                return 1
            return 0

        if args.no_tui or not sys.stdin.isatty():
            summary = {k: v for k, v in report.items() if k != "hits"}
            summary["hit_count"] = len(report.get("hits", []))
            summary["top_hits"] = report.get("hits", [])[:5]
            print(json.dumps(summary, indent=2, default=str))
        else:
            from ui.tui import GeneWeaverTUI

            GeneWeaverTUI(report).run()

        if args.strict_sla and not within_sla:
            return 1
        return 0

    except (ValueError, FileNotFoundError) as exc:
        logger.error("Input validation error: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        logger.exception("Unhandled error during execution")
        print(f"Fatal error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())