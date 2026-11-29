from __future__ import annotations

from typing import Any, Dict

from textual.app import App, ComposeResult
from textual.widgets import DataTable, Footer, Header, Static


class GeneWeaverTUI(App):
    """Terminal dashboard displaying FASTA CRISPR off-target alignment and mutation highlights."""

    CSS = """
    #summary-bar {
        height: 5;
        padding: 0 2;
        border: tall $accent;
        margin-bottom: 1;
    }
    DataTable {
        height: 1fr;
    }
    """

    def __init__(self, scan_report: Dict[str, Any]) -> None:
        super().__init__()
        self.scan_report = scan_report

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(id="summary-bar")
        yield DataTable(id="hits-table", zebra_stripes=True)
        yield Footer()

    def on_mount(self) -> None:
        r = self.scan_report
        sla_status = "PASS (<3m)" if r["within_3m_sla"] else "OVER 3m SLA"
        summary = (
            f"FASTA: {r['fasta_file']} ({r['contig_id']}) | Seq: {r['seq_len']:,} bp | "
            f"Workers: {r['workers_used']}/{r['requested_gpus']} | Chunks: {r['chunks_processed']}\n"
            f"Elapsed: {r['elapsed_sec']:.2f}s [{sla_status}] | Throughput: {r['throughput_bp_per_sec']:,.0f} bp/s | "
            f"Off-Target Hits: {r['hit_count']} | Bases/GPU: {r['bases_per_gpu']}"
        )
        self.query_one("#summary-bar", Static).update(summary)

        table = self.query_one("#hits-table", DataTable)
        table.add_columns(
            "Rank",
            "Genomic Pos",
            "Severity",
            "Mismatches",
            "Seed MM",
            "PAM",
            "PAM Offset",
            "Mismatch Indices (0-based)",
        )

        for idx, h in enumerate(r["hits"], start=1):
            sev = float(h.get("severity_score", 0.0))
            seed_mm = int(h.get("seed_mismatches", 0))
            mm_indices = ", ".join(str(p) for p in h.get("mismatch_positions", [])) or "none (exact)"

            if sev >= 0.75 or seed_mm >= 1:
                sev_cell = f"[bold red]{sev:.4f}[/bold red]"
                pos_cell = f"[bold yellow]{h['position']:,}[/bold yellow]"
            else:
                sev_cell = f"[green]{sev:.4f}[/green]"
                pos_cell = f"{h['position']:,}"

            table.add_row(
                str(idx),
                pos_cell,
                sev_cell,
                str(h["mismatches"]),
                str(seed_mm),
                str(h.get("pam_motif", "N/A")),
                str(h.get("pam_offset_bp", "-")),
                mm_indices,
            )