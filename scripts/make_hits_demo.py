from pathlib import Path

grna = "ACGTACGTACGTACGTACGT"
# Hit 1 at index 100: 1 mismatch (index 5: A -> T)
hit1 = grna[:5] + "T" + grna[6:]
# Hit 2 at index 500: 2 mismatches (index 2: G -> T, index 14: G -> C)
hit2 = grna[:2] + "T" + grna[3:14] + "C" + grna[15:]

seq = ("A" * 100) + hit1 + ("C" * 380) + hit2 + ("G" * 500)
out = Path("data/tui_hits_demo.fasta")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(f">chr_demo_hits\n{seq}\n", encoding="utf-8")
print("Wrote", out, "len=", len(seq))
