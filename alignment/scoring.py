from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Standard 0..3 encoding: A=0, C=1, G=2, T=3
_BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}


def encode_dna(seq: Sequence[int] | str) -> np.ndarray:
    """Convert a DNA string or integer sequence into a uint8 array (A=0, C=1, G=2, T=3)."""
    if isinstance(seq, np.ndarray):
        return seq.astype(np.uint8, copy=False)
    if isinstance(seq, str):
        return np.array([_BASE_TO_INT.get(ch, 255) for ch in seq.strip()], dtype=np.uint8)
    return np.asarray(seq, dtype=np.uint8)


def default_position_weights(grna_len: int, seed_len: int = 10) -> np.ndarray:
    """
    Index 0 = 5' end (distal to PAM), index (grna_len - 1) = 3' end (proximal to PAM).
    Higher weights mean mismatches at that base have stronger cleavage impact.
    """
    if grna_len <= 0:
        return np.zeros(0, dtype=np.float64)
    idx = np.arange(grna_len, dtype=np.float64)
    # Smooth ramp toward PAM + bonus inside the 3' seed region
    base_ramp = 0.25 + 0.55 * ((idx + 1.0) / grna_len)
    seed_start = max(0, grna_len - seed_len)
    seed_bonus = np.zeros(grna_len, dtype=np.float64)
    seed_bonus[seed_start:] = 0.35
    weights = base_ramp + seed_bonus
    return weights / np.max(weights)


@dataclass(frozen=True)
class ScoringConfig:
    seed_len: int = 10
    pam_window_bp: int = 6          # Search window immediately after spacer end
    canonical_pam_weight: float = 1.0
    nag_pam_weight: float = 0.45
    no_pam_weight: float = 0.15
    distance_decay: float = 0.25    # Penalty per bp offset from ideal PAM start


def _score_pam(
    seq_arr: np.ndarray,
    spacer_end: int,
    cfg: ScoringConfig,
) -> Tuple[str, Optional[int], float]:
    """
    Inspect bases immediately after spacer_end for SpCas9 NGG (canonical) or NAG (secondary).
    Returns (pam_motif_found, offset_bp_from_spacer_end, pam_score).
    """
    n = len(seq_arr)
    best_motif = "NONE"
    best_offset: Optional[int] = None
    best_score = cfg.no_pam_weight

    max_start = min(n - 3, spacer_end + cfg.pam_window_bp)
    for start in range(spacer_end, max_start + 1):
        if start < 0:
            continue
        b1, b2, b3 = int(seq_arr[start]), int(seq_arr[start + 1]), int(seq_arr[start + 2])
        offset = start - spacer_end
        decay = max(0.2, 1.0 - cfg.distance_decay * offset)

        # Canonical NGG: any base (0..3), G (2), G (2)
        if b2 == 2 and b3 == 2:
            score = round(cfg.canonical_pam_weight * decay, 4)
            if score > best_score:
                best_score = score
                best_motif = "NGG"
                best_offset = offset
        # Secondary NAG: any base (0..3), A (0), G (2)
        elif b2 == 0 and b3 == 2:
            score = round(cfg.nag_pam_weight * decay, 4)
            if score > best_score:
                best_score = score
                best_motif = "NAG"
                best_offset = offset

    return best_motif, best_offset, best_score


def score_off_target_hits(
    hits: Iterable[Dict[str, Any]],
    seq_encoded: Sequence[int] | str,
    grna_encoded: Sequence[int] | str,
    config: Optional[ScoringConfig] = None,
) -> List[Dict[str, Any]]:
    """
    Enrich alignment hits with mismatch positions, seed-region mismatch count,
    PAM proximity/motif metadata, and a normalized biological severity_score in [0.0, 1.0].
    Returned list is sorted from highest to lowest severity.
    """
    cfg = config or ScoringConfig()
    seq_arr = encode_dna(seq_encoded)
    grna_arr = encode_dna(grna_encoded)
    m = len(grna_arr)
    pos_weights = default_position_weights(m, seed_len=cfg.seed_len)
    seed_start = max(0, m - cfg.seed_len)

    scored: List[Dict[str, Any]] = []
    for h in hits:
        pos = int(h["position"])
        reported_mm = int(h.get("mismatches", 0))

        window = seq_arr[pos : pos + m] if (0 <= pos and pos + m <= len(seq_arr)) else np.empty(0, dtype=np.uint8)
        if len(window) == m:
            mm_indices = [int(i) for i in np.where(window != grna_arr)[0]]
        else:
            mm_indices = []

        mm_count = len(mm_indices) if len(window) == m else reported_mm
        seed_mismatches = sum(1 for i in mm_indices if i >= seed_start)
        weighted_mm_penalty = (
            float(np.sum(pos_weights[mm_indices])) if mm_indices else float(mm_count) * 0.5
        )

        # Normalize mismatch burden: 0 mismatches -> 1.0, heavy seed mismatches -> near 0.0
        max_possible_penalty = max(1.0, float(np.sum(pos_weights)))
        sequence_fidelity = max(0.0, 1.0 - (weighted_mm_penalty / max_possible_penalty))

        pam_motif, pam_offset, pam_score = _score_pam(seq_arr, pos + m, cfg)

        # Blend sequence/seed fidelity (65%) and PAM motif/proximity score (35%)
        severity_score = round(0.65 * sequence_fidelity + 0.35 * pam_score, 4)

        enriched = dict(h)
        enriched.update(
            {
                "mismatches": mm_count,
                "mismatch_positions": mm_indices,
                "seed_mismatches": seed_mismatches,
                "pam_motif": pam_motif,
                "pam_offset_bp": pam_offset,
                "pam_score": pam_score,
                "severity_score": severity_score,
            }
        )
        scored.append(enriched)

    scored.sort(
        key=lambda item: (
            -item["severity_score"],
            item["seed_mismatches"],
            item["mismatches"],
            item["position"],
        )
    )
    return scored