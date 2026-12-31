from __future__ import annotations

import gzip
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence

DNA_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(seq: str) -> str:
    return seq.translate(DNA_COMP)[::-1]


def iter_fasta_records(path: Path) -> Iterator[tuple[str, str, str]]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    header = None
    chunks: list[str] = []
    with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield (path.name, header, "".join(chunks).upper())
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if header is not None:
            yield (path.name, header, "".join(chunks).upper())


def iter_database_records(db_path: str | Path) -> Iterator[tuple[str, str, str]]:
    root = Path(db_path)
    if not root.exists():
        raise FileNotFoundError(f"Database path not found: {root}")

    if root.is_dir():
        patterns = ("*.fa", "*.fna", "*.fasta", "*.fa.gz", "*.fna.gz", "*.fasta.gz", "*.jsonl")
        files = sorted(
            p for p in root.rglob("*") if p.is_file() and any(p.match(pat) for pat in patterns)
        )
        for file_path in files:
            if file_path.suffix.lower() == ".jsonl":
                with file_path.open("r", encoding="utf-8", errors="ignore") as fh:
                    for idx, raw in enumerate(fh):
                        raw = raw.strip()
                        if not raw:
                            continue
                        obj = json.loads(raw)
                        contig = str(obj.get("id") or obj.get("contig_id") or f"rec_{idx}")
                        seq = str(obj.get("seq") or obj.get("sequence") or "").upper()
                        if seq:
                            yield (file_path.name, contig, seq)
            else:
                yield from iter_fasta_records(file_path)
        return

    suffix = root.suffix.lower()
    if suffix in {".sqlite", ".sqlite3", ".db"}:
        conn = sqlite3.connect(str(root))
        try:
            cur = conn.cursor()
            tables = [
                r[0]
                for r in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            ]
            for table in tables:
                cols = [c[1] for c in cur.execute(f"PRAGMA table_info({table})")]
                seq_col = next((c for c in ("seq", "sequence", "dna") if c in cols), None)
                id_col = next((c for c in ("id", "contig_id", "name", "accession") if c in cols), None)
                if not seq_col:
                    continue
                select_sql = f"SELECT {id_col or 'rowid'}, {seq_col} FROM {table}"
                for row_id, seq in cur.execute(select_sql):
                    if seq:
                        yield (f"{root.name}:{table}", str(row_id), str(seq).upper())
        finally:
            conn.close()
        return

    if suffix == ".jsonl":
        with root.open("r", encoding="utf-8", errors="ignore") as fh:
            for idx, raw in enumerate(fh):
                raw = raw.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                contig = str(obj.get("id") or obj.get("contig_id") or f"rec_{idx}")
                seq = str(obj.get("seq") or obj.get("sequence") or "").upper()
                if seq:
                    yield (root.name, contig, seq)
        return

    yield from iter_fasta_records(root)


def _scan_window_mismatches(guide: str, target: str, max_mismatches: int) -> tuple[int, int] | None:
    g_len = len(guide)
    if len(target) != g_len:
        return None
    mismatches = 0
    seed_mismatches = 0
    seed_start = max(0, g_len - 8)
    for i, (g, t) in enumerate(zip(guide, target)):
        if g != t:
            mismatches += 1
            if mismatches > max_mismatches:
                return None
            if i >= seed_start:
                seed_mismatches += 1
    return (mismatches, seed_mismatches)


def scan_database(
    db_path: str,
    guides: Sequence[str] | None = None,
    max_mismatches: int = 3,
    batch_size: int = 25,
    max_hits_per_guide: int = 200,
    backend: str = "cpu",
    reports_dir: str | Path | None = None,
) -> dict:
    started = time.perf_counter()
    normalized_guides = [g.strip().upper() for g in (guides or ["ACGTACGTACGTACGTACGT"]) if g.strip()]
    max_mismatches = max(0, min(8, int(max_mismatches)))
    batch_size = max(1, min(5000, int(batch_size)))

    records: Iterable[tuple[str, str, str]] = iter_database_records(db_path)

    total_bases = 0
    contigs_scanned = 0
    sources_seen: set[str] = set()
    total_hits = 0
    seed_risk_hits = 0
    per_guide: dict[str, dict] = {
        g: {"guide": g, "hits": 0, "seed_hits": 0, "contigs_affected": set(), "top_loci": []}
        for g in normalized_guides
    }

    for source_name, contig_id, seq in records:
        contigs_scanned += 1
        sources_seen.add(source_name)
        seq_len = len(seq)
        total_bases += seq_len

        for guide in normalized_guides:
            g_len = len(guide)
            if seq_len < g_len:
                continue
            guide_entry = per_guide[guide]
            candidates = (
                ("+", seq),
                ("-", reverse_complement(seq)),
            )
            for strand, strand_seq in candidates:
                limit = seq_len - g_len + 1
                for pos in range(limit):
                    window = strand_seq[pos : pos + g_len]
                    scored = _scan_window_mismatches(guide, window, max_mismatches)
                    if scored is None:
                        continue
                    mm, seed_mm = scored
                    total_hits += 1
                    guide_entry["hits"] += 1
                    guide_entry["contigs_affected"].add(f"{source_name}:{contig_id}")
                    if seed_mm == 0:
                        seed_risk_hits += 1
                        guide_entry["seed_hits"] += 1
                    if len(guide_entry["top_loci"]) < max_hits_per_guide:
                        guide_entry["top_loci"].append(
                            {
                                "source": source_name,
                                "contig": contig_id,
                                "strand": strand,
                                "offset": pos,
                                "mismatches": mm,
                                "seed_exact": seed_mm == 0,
                            }
                        )

    elapsed_sec = round(time.perf_counter() - started, 4)
    throughput_bps = round(total_bases / elapsed_sec, 1) if elapsed_sec > 0 else float(total_bases)

    guide_summaries = [
        {
            "guide": g,
            "hits": per_guide[g]["hits"],
            "seed_hits": per_guide[g]["seed_hits"],
            "contigs_affected": len(per_guide[g]["contigs_affected"]),
            "top_loci": per_guide[g]["top_loci"][:25],
        }
        for g in normalized_guides
    ]

    run_id = str(uuid.uuid4())
    payload = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "db_path": str(db_path),
        "sources": sorted(sources_seen),
        "batch_size": batch_size,
        "max_mismatches": max_mismatches,
        "runner": backend,
        "contigs_scanned": contigs_scanned,
        "total_bases": total_bases,
        "throughput_bps": throughput_bps,
        "total_hits": total_hits,
        "seed_hits": seed_risk_hits,
        "elapsed_sec": elapsed_sec,
        "sla_ok": elapsed_sec < 180.0,
        "guides": guide_summaries,
    }
    report_md = render_project_report_markdown(payload)
    payload["report_markdown"] = report_md

    if reports_dir is not None:
        run_dir = Path(reports_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        json_path = run_dir / "report.json"
        md_path = run_dir / "report.md"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        md_path.write_text(report_md, encoding="utf-8")
        payload["artifacts"] = {
            "run_dir": str(run_dir),
            "report_json": str(json_path),
            "report_md": str(md_path),
        }

    return payload


def render_project_report_markdown(payload: dict) -> str:
    lines = [
        "# GeneWeaver Whole-Database Project Report",
        "",
        f"- **Run ID:** `{payload.get('run_id', 'N/A')}`",
        f"- **Database Path:** `{payload.get('db_path', 'N/A')}`",
        f"- **Sources Scanned:** {', '.join(payload.get('sources', [])) or 'N/A'}",
        f"- **Contigs Scanned:** {payload.get('contigs_scanned', 0)}",
        f"- **Total Bases:** {payload.get('total_bases', 0):,}",
        f"- **Throughput:** {payload.get('throughput_bps', 0):,.1f} bp/s",
        f"- **Total Off-Target Hits:** {payload.get('total_hits', 0)}",
        f"- **Exact-Seed Risk Hits:** {payload.get('seed_hits', 0)}",
        f"- **Runner / Runtime:** `{payload.get('runner', 'cpu')}` in `{payload.get('elapsed_sec', 0)}s` (SLA `< 180s`: `{payload.get('sla_ok', True)}`)",
        "",
        "## Per-Guide Summary",
        "",
        "| Guide | Hits | Exact-Seed Hits | Affected Contigs |",
        "| --- | ---: | ---: | ---: |",
    ]
    for item in payload.get("guides", []):
        lines.append(
            f"| `{item['guide']}` | {item['hits']} | {item['seed_hits']} | {item['contigs_affected']} |"
        )
    return "\n".join(lines)
