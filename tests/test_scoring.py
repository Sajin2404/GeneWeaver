import numpy as np

from alignment.scoring import ScoringConfig, encode_dna, score_off_target_hits


def test_pam_and_seed_severity_ranking():
    # gRNA = 20 bp of A (0); canonical NGG = G(2)G(2)G(2) right after spacer
    grna = np.zeros(20, dtype=np.uint8)
    seq = np.full(200, 1, dtype=np.uint8)  # background C (1)

    # Hit A at pos=20: 1 distal mismatch at index 0 + immediate NGG at 40..42
    seq[20:40] = 0
    seq[20] = 3
    seq[40:43] = [2, 2, 2]

    # Hit B at pos=80: 1 seed mismatch at index 18 + immediate NGG at 100..102
    seq[80:100] = 0
    seq[80 + 18] = 3
    seq[100:103] = [2, 2, 2]

    # Hit C at pos=140: 0 mismatches, but no PAM nearby
    seq[140:160] = 0

    raw_hits = [
        {"position": 140, "mismatches": 0},
        {"position": 80, "mismatches": 1},
        {"position": 20, "mismatches": 1},
    ]
    ranked = score_off_target_hits(raw_hits, seq, grna, config=ScoringConfig())

    assert [r["position"] for r in ranked] == [20, 80, 140]
    assert ranked[0]["pam_motif"] == "NGG"
    assert ranked[0]["pam_offset_bp"] == 0
    assert ranked[0]["severity_score"] > ranked[1]["severity_score"]
    assert ranked[0]["mismatch_positions"] == [0]
    assert ranked[1]["seed_mismatches"] == 1