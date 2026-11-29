"""Smoke-test the offline FASTA demo through its command-line entry point."""

import csv
import io
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def run_demo(*args):
    # Skip site-packages to exercise the clone-only setup in the README.
    return subprocess.run([sys.executable, "-I", "-S", "scripts/demo.py", *args],
                          cwd=ROOT, capture_output=True, text=True)


class DemoTest(unittest.TestCase):
    def test_bundled_fasta(self):
        result = run_demo()
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = list(csv.DictReader(io.StringIO(result.stdout), delimiter="\t"))
        predictions = [(row["accession"], row["prediction"], row["cleavage_after"]) for row in rows]
        self.assertEqual(predictions, [("toy_signal_like", "positive", "16"), ("toy_other", "negative", "")])

    def test_custom_fasta_with_short_record(self):
        with TemporaryDirectory() as directory:
            fasta = Path(directory) / "short example.fasta"
            fasta.write_text(">too_short\nMKKLLAV\n", encoding="utf-8")
            result = run_demo(str(fasta))

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("too_short", result.stderr)
        self.assertEqual(result.stdout, "")
