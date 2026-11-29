from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

_BASE_MAP = {
    ord("A"): 0, ord("a"): 0,
    ord("C"): 1, ord("c"): 1,
    ord("G"): 2, ord("g"): 2,
    ord("T"): 3, ord("t"): 3,
}


def load_fasta_encoded(fasta_path: str | Path, n_base_code: int = 4) -> Tuple[str, np.ndarray]:
    """
    Read a .fasta file and return (record_id, uint8_encoded_sequence).
    Non-ACGT bases (e.g., 'N') map to `n_base_code` (default 4) so they never false-match 0..3.
    """
    path = Path(fasta_path)
    try:
        from Bio import SeqIO  # type: ignore

        record = next(SeqIO.parse(str(path), "fasta"))
        raw_bytes = bytes(str(record.seq).encode("ascii"))
        header = record.id or path.stem
    except ImportError:
        lines: list[str] = []
        header = path.stem
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    header = line[1:].split()[0]
                else:
                    lines.append(line)
        raw_bytes = "".join(lines).encode("ascii")

    lut = np.full(256, n_base_code, dtype=np.uint8)
    for ascii_code, encoded_val in _BASE_MAP.items():
        lut[ascii_code] = encoded_val

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return header, lut[arr]