import argparse
import json
import sys
from pathlib import Path
import numpy as np

from alignment.cpu_baseline import CPUBaselineAlignment
from alignment.fasta_scan import SLA_SECONDS, run_fasta_off_target_scan
from alignment.gpu_aligner import is_cuda_available, run_gpu_alignment


def make_aligner_runner(force_cpu: bool = False):
    if not force_cpu and is_cuda_available():
        # Warm up Numba CUDA JIT kernel once before timed partitions
        _ = run_gpu_alignment(
            np.zeros(4096, dtype=np.uint8),
            np.zeros(20, dtype=np.uint8),
            max_mismatches=2,
        )

        def _gpu_runner(target_seq: np.ndarray, grna_seq: np.ndarray, max_mm: int):
            hits, _, _ = run_gpu_alignment(target_seq, grna_seq, max_mismatches=max_mm)
            return hits

        return _gpu_runner

    cpu = CPUBaselineAlignment(max_mismatches=4)

    def _cpu_runner(target_seq: np.ndarray, grna_seq: np.ndarray, max_mm: int):
        cpu.max_mismatches = max_mm
        if hasattr(cpu, "find_alignments"):
            res = cpu.find_alignments(target_seq, grna_seq)
            return res[0] if isinstance(res, tuple) else res
        raise AttributeError("CPUBaselineAlignment missing alignment method")

    return _cpu_runner


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GeneWeaver CRISPR Off-Target App")
    parser.add_argument("--fasta", required=True, help="Path to target FASTA file")
    parser.add_argument("--grna", required=True, help="20-bp guide RNA sequence (ACGT)")
    parser.add_argument("--max-mismatches", type=int, default=3)
    parser.add_argument("--n-gpus", type=int, default=1)
    parser.add_argument("--partitions-per-worker", type=int, default=1)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--no-tui", action="store_true", help="Print JSON summary instead of launching TUI")
    parser.add_argument("--out-json", default="data/last_scan_report.json")
    args = parser.parse_args()

    runner = make_aligner_runner(force_cpu=args.cpu_only)
    report = run_fasta_off_target_scan(
        fasta_path=args.fasta,
        grna=args.grna,
        gpu_kernel_runner=runner,
        max_mismatches=args.max_mismatches,
        n_gpus=args.n_gpus,
        partitions_per_worker=args.partitions_per_worker,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    if args.no_tui or not sys.stdin.isatty():
        summary = {k: v for k, v in report.items() if k != "hits"}
        summary["hit_count"] = len(report.get("hits", []))
        print(json.dumps(summary, indent=2, default=str))
        return 0

    from ui.tui import GeneWeaverTUI

    GeneWeaverTUI(report).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())