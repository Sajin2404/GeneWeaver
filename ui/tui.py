from __future__ import annotations

from typing import Any, Dict, List

from rich.markup import escape
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import DataTable, Footer, Header, Static

_ALT_BASE = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _format_bases_per_gpu(raw_bases: Any) -> str:
    if isinstance(raw_bases, dict) and raw_bases:
        return escape(", ".join(f"{k}={_safe_int(v):,}" for k, v in raw_bases.items()))
    if raw_bases is not None and str(raw_bases).strip():
        return escape(str(raw_bases))
    return "N/A"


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
        self.scan_report = scan_report or {}
        self._hits: List[Dict[str, Any]] = list(self.scan_report.get("hits") or [])
        self._grna: str = str(self.scan_report.get("grna") or "").upper()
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
                if _safe_float(h.get("severity_score"), 0.0) >= 0.75
                or _safe_int(h.get("seed_mismatches"), 0) >= 1
            ]

        mode = self._sort_modes[self._sort_idx % len(self._sort_modes)]
        if mode == "severity":
            rows.sort(key=lambda h: _safe_float(h.get("severity_score"), 0.0), reverse=True)
        elif mode == "position":
            rows.sort(key=lambda h: _safe_int(h.get("position"), 0))
        elif mode == "mismatches":
            rows.sort(key=lambda h: _safe_int(h.get("mismatches"), 0))

        return rows

    def _build_visual_alignment(self, hit: Dict[str, Any]) -> str:
        mm_set = {
            _safe_int(p, -1)
            for p in (hit.get("mismatch_positions") or [])
            if isinstance(p, (int, float)) and _safe_int(p, -1) >= 0
        }
        target_seq = str(hit.get("target_seq") or hit.get("sequence") or "").upper()
        grna = (
            self._grna
            or str(hit.get("grna") or "").upper()
            or str(self.scan_report.get("grna") or "").upper()
        )

        length = max(len(grna), len(target_seq), (max(mm_set) + 1) if mm_set else 0)
        pos = _safe_int(hit.get("position"), 0)
        sev = _safe_float(hit.get("severity_score"), 0.0)
        pam = escape(str(hit.get("pam_motif") or "N/A"))
        mm_count = _safe_int(hit.get("mismatches"), len(mm_set))

        if length == 0:
            mm_indices = ", ".join(str(p) for p in sorted(mm_set)) or "none"
            return (
                f"Locus: [bold]{pos:,}[/bold] | Severity: {sev:.4f} | PAM: [cyan]{pam}[/cyan] | "
                f"Mutated indices: [bold red]{escape(mm_indices)}[/bold red]"
            )

        grna_cells: List[str] = []
        target_cells: List[str] = []
        marker_cells: List[str] = []

        for idx in range(length):
            g_base = grna[idx] if idx < len(grna) else "?"
            if idx < len(target_seq):
                t_base = target_seq[idx]
            elif idx in mm_set and g_base in _ALT_BASE:
                t_base = _ALT_BASE[g_base]
            elif g_base in _ALT_BASE:
                t_base = g_base
            else:
                t_base = "?"

            is_mutated = (idx in mm_set) or (
                g_base in _ALT_BASE and t_base in _ALT_BASE and g_base != t_base
            )

            grna_cells.append(f"[cyan]{escape(g_base)}[/cyan]")
            if is_mutated:
                target_cells.append(f"[bold red on #3b0d14]{escape(t_base)}[/bold red on #3b0d14]")
                marker_cells.append("[bold red]▲[/bold red]")
            else:
                target_cells.append(f"[green]{escape(t_base)}[/green]")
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
            pos = _safe_int(h.get("position"), 0)
            sev = _safe_float(h.get("severity_score"), 0.0)
            seed_mm = _safe_int(h.get("seed_mismatches"), 0)
            mm_count = _safe_int(h.get("mismatches"), 0)
            mm_positions = h.get("mismatch_positions") or []

            if mm_positions:
                indices_text = escape(", ".join(str(p) for p in mm_positions))
                mm_indices = f"[bold red]{indices_text}[/bold red]"
            else:
                mm_indices = "[green]none (exact)[/green]"

            if sev >= 0.75 or seed_mm >= 1:
                sev_cell = f"[bold red]{sev:.4f}[/bold red]"
                pos_cell = f"[bold yellow]{pos:,}[/bold yellow]"
            else:
                sev_cell = f"[green]{sev:.4f}[/green]"
                pos_cell = f"{pos:,}"

            mm_cell = f"[bold red]{mm_count}[/bold red]" if mm_count > 0 else "0"

            table.add_row(
                str(idx),
                pos_cell,
                sev_cell,
                mm_cell,
                str(seed_mm),
                escape(str(h.get("pam_motif") or "N/A")),
                escape(str(h.get("pam_offset_bp") if h.get("pam_offset_bp") is not None else "-")),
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
        elapsed = _safe_float(r.get("elapsed_sec"), 0.0)
        if "within_3m_sla" in r:
            within_sla = bool(r.get("within_3m_sla"))
        else:
            within_sla = elapsed < 180.0

        sla_status = "PASS (<3m)" if within_sla else "OVER 3m SLA"
        fasta_file = escape(str(r.get("fasta_file") or "N/A"))
        contig_id = escape(str(r.get("contig_id") or "N/A"))
        seq_len = _safe_int(r.get("seq_len"), 0)
        workers_used = _safe_int(r.get("workers_used"), 0)
        requested_gpus = _safe_int(r.get("requested_gpus"), 0)
        chunks_processed = _safe_int(r.get("chunks_processed"), 0)
        throughput = _safe_float(r.get("throughput_bp_per_sec"), 0.0)
        hit_count = _safe_int(r.get("hit_count"), len(self._hits))
        bases_str = _format_bases_per_gpu(r.get("bases_per_gpu"))

        summary = (
            f"FASTA: {fasta_file} ({contig_id}) | Seq: {seq_len:,} bp | "
            f"Workers: {workers_used}/{requested_gpus} | Chunks: {chunks_processed}\n"
            f"Elapsed: {elapsed:.2f}s [{escape(sla_status)}] | Throughput: {throughput:,.0f} bp/s | "
            f"Off-Target Hits: {hit_count} | Bases/GPU: {bases_str}"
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