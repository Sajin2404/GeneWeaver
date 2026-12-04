from __future__ import annotations

from typing import Any, Dict, List

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import DataTable, Footer, Header, Static

_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


class GeneWeaverTUI(App):
    """Terminal dashboard displaying FASTA CRISPR off-target alignment and mutation highlights."""

    CSS = """
    #summary-bar {
        height: 4;
        padding: 0 2;
        border: tall $accent;
        margin-bottom: 1;
    }
    #mutation-inspector {
        height: 7;
        padding: 0 2;
        border: tall $panel;
        background: $surface-darken-1;
        margin-bottom: 1;
    }
    DataTable {
        height: 1fr;
    }
    """

    BINDINGS = [
        Binding("s", "cycle_sort", "Sort Hits"),
        Binding("f", "toggle_filter", "High-Risk Filter"),
        Binding("r", "reset_view", "Reset View"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, scan_report: Dict[str, Any]) -> None:
        super().__init__()
        self.scan_report = scan_report
        self._hits: List[Dict[str, Any]] = list(scan_report.get("hits", []))
        self._grna: str = str(scan_report.get("grna", "")).upper()
        self._sort_modes = ("severity", "position", "mismatches")
        self._sort_idx = 0
        self._high_risk_only = False
        self._current_rows: List[Dict[str, Any]] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(id="summary-bar")
        yield Static(
            "Select a hit row to inspect base-by-base DNA mismatches.",
            id="mutation-inspector",
        )
        yield DataTable(id="hits-table", zebra_stripes=True)
        yield Footer()

    def _visible_hits(self) -> List[Dict[str, Any]]:
        rows = list(self._hits)
        if self._high_risk_only:
            rows = [
                h
                for h in rows
                if float(h.get("severity_score", 0.0)) >= 0.75
                or int(h.get("seed_mismatches", 0)) >= 1
            ]

        mode = self._sort_modes[self._sort_idx % len(self._sort_modes)]
        if mode == "severity":
            rows.sort(key=lambda h: float(h.get("severity_score", 0.0)), reverse=True)
        elif mode == "position":
            rows.sort(key=lambda h: int(h.get("position", 0)))
        elif mode == "mismatches":
            rows.sort(key=lambda h: int(h.get("mismatches", 0)))

        return rows

    def _build_visual_alignment(self, hit: Dict[str, Any]) -> str:
        mm_set = {
            int(p)
            for p in hit.get("mismatch_positions", [])
            if isinstance(p, (int, float))
        }
        target_seq = str(hit.get("target_seq") or hit.get("sequence") or "").upper()
        grna = self._grna or str(hit.get("grna") or "").upper()

        length = max(len(grna), len(target_seq), (max(mm_set) + 1) if mm_set else 0)
        pos = int(hit.get("position", 0))
        sev = float(hit.get("severity_score", 0.0))
        pam = str(hit.get("pam_motif", "N/A"))
        mm_count = int(hit.get("mismatches", len(mm_set)))

        if length == 0:
            mm_indices = ", ".join(str(p) for p in sorted(mm_set)) or "none"
            return (
                f"Locus: [bold]{pos:,}[/bold] | Severity: {sev:.4f} | PAM: [cyan]{pam}[/cyan] | "
                f"Mutated indices: [bold red]{mm_indices}[/bold red]"
            )

        grna_cells: List[str] = []
        target_cells: List[str] = []
        marker_cells: List[str] = []

        for idx in range(length):
            g_base = grna[idx] if idx < len(grna) else "?"
            if idx < len(target_seq):
                t_base = target_seq[idx]
            elif idx in mm_set:
                t_base = _COMPLEMENT.get(g_base, "X")
            else:
                t_base = g_base

            is_mutated = (idx in mm_set) or (
                g_base in "ACGT" and t_base in "ACGT" and g_base != t_base
            )

            grna_cells.append(f"[cyan]{g_base}[/cyan]")
            if is_mutated:
                target_cells.append(f"[bold red on #3b0d14]{t_base}[/bold red on #3b0d14]")
                marker_cells.append("[bold red]▲[/bold red]")
            else:
                target_cells.append(f"[green]{t_base}[/green]")
                marker_cells.append("[dim]|[/dim]")

        return (
            f"Locus: [bold]{pos:,}[/bold] | Severity: {sev:.4f} | PAM: [cyan]{pam}[/cyan] | "
            f"Mismatches: [bold red]{mm_count}[/bold red]\n"
            f"gRNA   : {' '.join(grna_cells)}\n"
            f"Pair   : {' '.join(marker_cells)}\n"
            f"Target : {' '.join(target_cells)}"
        )

    def _update_inspector(self, row_index: int) -> None:
        inspector = self.query_one("#mutation-inspector", Static)
        if not self._current_rows or row_index < 0 or row_index >= len(self._current_rows):
            inspector.update("No off-target hits to inspect.")
            return
        inspector.update(self._build_visual_alignment(self._current_rows[row_index]))

    def _populate_table(self) -> None:
        table = self.query_one("#hits-table", DataTable)
        table.clear(columns=False)
        visible = self._visible_hits()
        self._current_rows = visible

        for idx, h in enumerate(visible, start=1):
            sev = float(h.get("severity_score", 0.0))
            seed_mm = int(h.get("seed_mismatches", 0))
            mm_count = int(h.get("mismatches", 0))
            mm_positions = h.get("mismatch_positions", [])

            if mm_positions:
                mm_indices = f"[bold red]{', '.join(str(p) for p in mm_positions)}[/bold red]"
            else:
                mm_indices = "[green]none (exact)[/green]"

            if sev >= 0.75 or seed_mm >= 1:
                sev_cell = f"[bold red]{sev:.4f}[/bold red]"
                pos_cell = f"[bold yellow]{int(h['position']):,}[/bold yellow]"
            else:
                sev_cell = f"[green]{sev:.4f}[/green]"
                pos_cell = f"{int(h['position']):,}"

            mm_cell = f"[bold red]{mm_count}[/bold red]" if mm_count > 0 else "0"

            table.add_row(
                str(idx),
                pos_cell,
                sev_cell,
                mm_cell,
                str(seed_mm),
                str(h.get("pam_motif", "N/A")),
                str(h.get("pam_offset_bp", "-")),
                mm_indices,
            )

        if visible:
            table.move_cursor(row=0)
            self._update_inspector(0)
        else:
            self.query_one("#mutation-inspector", Static).update(
                "No hits match the active filter. Press [bold]r[/bold] to reset."
            )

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
        table.cursor_type = "row"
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
        self._populate_table()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.cursor_row is not None:
            self._update_inspector(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.cursor_row is not None:
            self._update_inspector(event.cursor_row)

    def action_cycle_sort(self) -> None:
        self._sort_idx += 1
        self._populate_table()

    def action_toggle_filter(self) -> None:
        self._high_risk_only = not self._high_risk_only
        self._populate_table()

    def action_reset_view(self) -> None:
        self._sort_idx = 0
        self._high_risk_only = False
        self._populate_table()