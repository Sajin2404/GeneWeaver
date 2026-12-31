import tempfile
import unittest
from pathlib import Path

from app_core.database_scanner import scan_database


class TestDatabaseScanner(unittest.TestCase):
    def test_scan_fasta_and_save_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fasta = tmp_path / "sample.fasta"
            guide = "ACGTACGTACGTACGTACGT"
            fasta.write_text(f">contig1\nAAA{guide}TTT\n", encoding="utf-8")
            reports_dir = tmp_path / "reports"

            res = scan_database(
                db_path=str(fasta),
                guides=[guide],
                max_mismatches=1,
                reports_dir=reports_dir,
            )
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["contigs_scanned"], 1)
            self.assertGreaterEqual(res["total_hits"], 1)
            self.assertTrue(Path(res["artifacts"]["report_json"]).is_file())
            self.assertTrue(Path(res["artifacts"]["report_md"]).is_file())


if __name__ == "__main__":
    unittest.main()
