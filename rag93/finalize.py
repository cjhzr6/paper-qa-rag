"""Combine independent answer versions and keep a per-question rollback record."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from rag93.audit_answers import MATH_QUESTION, NAMED_ANSWER
from rag93.review import grounded, indexed
from rag93.solve import norm


def usable(row):
    return bool(row and row["answer"].strip() and norm(row["answer"]) != "unknow")


def format_only(question, before, after):
    plain = re.sub(r"\$[^$]+\$", " ", before)
    if plain != before and not MATH_QUESTION.search(question) and norm(plain) == norm(after):
        return True
    if NAMED_ANSWER.search(question):
        plain = re.sub(r"\s*\([A-Z][A-Z\d+-]{1,10}\)$", "", before)
        if plain != before and norm(plain) == norm(after):
            return True
    return False


def choose(question, candidates, baseline):
    independent = {}
    for path, row in candidates:
        if grounded(row):
            independent.setdefault(row.get("request_key") or path, (path, row))
    strong = list(independent.values())
    support = Counter(norm(row["answer"]) for _, row in strong)
    if baseline and grounded(baseline[1]):
        old = baseline[1]["answer"]
        for path, row in strong:
            answer = row["answer"]
            if norm(answer) != norm(old) and format_only(question, old, answer):
                return path, row, "confirmed answer-format correction"
            if norm(answer) != norm(old) and support[norm(answer)] >= 2 and support[norm(answer)] > support[norm(old)]:
                return path, row, "independent grounded candidates agree on a correction"
        return *baseline, "retained grounded baseline"
    if strong:
        path, row = max(strong, key=lambda item: support[norm(item[1]["answer"])])
        return path, row, "grounded rescue"
    available = [(path, row) for path, row in candidates
                 if usable(row) and any(e["exact_quote"] for e in row["evidence"])]
    if available:
        path, row = max(available, key=lambda item: {"high": 2, "medium": 1}.get(item[1]["confidence"], 0))
        return path, row, "tentative rescue requiring review"
    if candidates:
        path, row = next(((p, r) for p, r in candidates if not usable(r)), candidates[0])
        if usable(row):
            return path, {**row, "answer": "unknow", "issue": "No verified evidence for the proposed answer"}, "insufficient evidence"
        return path, row, "insufficient evidence"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--alternate", type=Path, nargs="*", default=[])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    questions = indexed(args.input)
    paths = [args.baseline, *args.alternate]
    if len(paths) != len(set(paths)):
        raise ValueError("Candidate files must be listed only once")
    versions = {path.name: indexed(path) for path in paths}
    if len(versions) != len(paths) or any(rows.keys() - questions.keys() for rows in versions.values()):
        raise ValueError("Candidate file names and question IDs must be unique and expected")

    counts = Counter()
    missing = []
    changed = []
    with args.out.open("x", encoding="utf-8") as stream:
        for ident, item in questions.items():
            candidates = [(path, rows[ident]) for path, rows in versions.items() if ident in rows]
            old = versions[args.baseline.name].get(ident)
            base = (args.baseline.name, old) if old else None
            decision = choose(item["question"], candidates, base)
            if decision is None:
                missing.append(ident)
                continue
            path, selected, reason = decision
            counts[reason] += 1
            if old and norm(old["answer"]) != norm(selected["answer"]):
                changed.append(ident)
            record = {**selected, "selection": {"file": path, "reason": reason,
                      "alternatives": {name: row["answer"] for name, row in candidates}}}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {"expected": len(questions), "covered": sum(counts.values()), "decisions": dict(counts),
              "source_rows": {name: len(rows) for name, rows in versions.items()},
              "changed_ids": changed, "missing_ids": missing}
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print({key: value for key, value in report.items() if key not in {"changed_ids", "missing_ids"}})


if __name__ == "__main__":
    main()
