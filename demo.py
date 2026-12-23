"""Tiny offline example, independent of the competition data and API keys."""
import csv, os
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PASSAGES = [
    ("p1", "Cedar", "Results", "1", "The Cedar experiment reached the highest validation accuracy at threshold 0.37."),
    ("p2", "Cedar", "Analysis", "2", "The retrieval recall peaked at threshold 0.72."),
    ("p3", "Maple", "Results", "1", "The Maple experiment achieved its best precision with a threshold of 0.21."),
]

def run():
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "corpus.csv"
        with corpus.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "paper", "section", "loc", "text"])
            w.writerows(PASSAGES)
        subprocess.run([sys.executable, "-B", str(ROOT / "qa.py"), "--corpus", str(corpus)], check=True, cwd=tmp, env=dict(os.environ,PAPER_QA_OUTPUT=tmp))
        record = json.loads((Path(tmp) / "offline_query.jsonl").read_text(encoding="utf-8"))
        if (record["answer"], record["pid"], record["verified"]) != ("0.37", "p1", True):
            raise RuntimeError("Unexpected result; inspect output/offline_query.jsonl")
        print("PASS: correct value, passage and verbatim quote")

if __name__ == "__main__":
    run()
