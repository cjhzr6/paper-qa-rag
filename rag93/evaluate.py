"""Local DEV diagnostics and Kaggle submission-file validation.

The official grader is not published. DEV outcomes therefore distinguish
strict, explicit-key matches from broader typed matches and never claim to
reproduce Kaggle's score.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sufe-nlp-26-autumn-project"


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold().strip()
    s = s.replace("’", "'").replace("−", "-").replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s)
    # Permit ordinary punctuation/spacing variants while preserving operators,
    # slash, signs, decimal points and Greek/math symbols.
    s = re.sub(r"[\s,;:()\[\]{}]+", " ", s)
    return s.strip()


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"input file does not exist: {path}")
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        rows = []
        for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if line.strip():
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"JSONL line {n} must be an object")
                rows.append(obj)
        return rows
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _load_dev() -> list[dict[str, Any]]:
    with (DATA / "dev.csv").open("r", encoding="gb18030", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["aliases"] = json.loads(row.get("aliases") or "[]")
        row["grading"] = json.loads(row.get("grading") or "{}")
    return rows


def _num_tokens(text: str) -> list[float]:
    # Commas are accepted only as thousands separators; avoid extracting a
    # plausible first number from a longer, wrong answer.
    pat = r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
    vals = []
    for raw in re.findall(pat, text):
        try:
            vals.append(float(raw.replace(",", "")))
        except ValueError:
            pass
    return vals


def _expected_numbers(grading: dict[str, Any]) -> list[float] | None:
    val = grading.get("numeric_value")
    if val is None:
        return None
    vals = list(val.values()) if isinstance(val, dict) else (val if isinstance(val, list) else [val])
    try:
        return [float(x) for x in vals]
    except (TypeError, ValueError):
        return None


def _score(answer: str, row: dict[str, Any]) -> dict[str, Any]:
    gold, aliases, grading = row["answer"], row["aliases"], row["grading"]
    raw = answer.strip()
    normalized = _norm(raw)
    key = next((x for x in [gold, *aliases] if _norm(str(x)) == normalized), None)
    if key is not None:
        return {"outcome": "strict_alias", "matched": str(key), "strict": True,
                "reason": "exact normalized standard answer or explicit alias"}

    expected = _expected_numbers(grading)
    if expected is not None:
        got = _num_tokens(raw)
        tol = grading.get("tolerance")
        tol = 0.0 if tol is None else float(tol)
        if len(got) == len(expected) and all(abs(a-b) <= tol for a, b in zip(got, expected)):
            # For a scalar, validate units if grading defines accepted suffixes.
            suffixes = grading.get("allowed_suffixes") or []
            if len(expected) > 1:
                return {"outcome": "typed_numeric", "matched": "ordered numeric components", "strict": False,
                        "reason": "ordered components match; unit/short-answer policy is not fully specified"}
            residue = re.sub(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?", "", raw)
            residue = residue.strip().casefold()
            unit_ok = (not suffixes or any(residue == str(s).casefold().strip() for s in suffixes)
                       or (not residue and "" in suffixes))
            if unit_ok:
                return {"outcome": "typed_numeric", "matched": "numeric value and allowed suffix", "strict": False,
                        "reason": "typed numeric check; exact official tolerance/format behavior unknown"}
        # Set-valued questions: report unordered equality separately; don't
        # silently accept it as strict because order/format may matter.
    members = grading.get("members")
    # DEV-041 contains text labels. Only numeric sets use this fallback.
    if isinstance(members, list) and members and all(isinstance(x, (int, float)) for x in members):
        want = [float(x) for x in members]
        got = _num_tokens(raw)
        tol = float(grading.get("tolerance") or 0)
        if len(got) == len(want) and all(any(abs(x-y) <= tol for y in want) for x in got) and len(got) == len(set(got)):
            ordered = all(abs(x-y) <= tol for x, y in zip(got, want))
            return {"outcome": "typed_members_ordered" if ordered else "ambiguous_members_order",
                    "matched": "configured numeric members", "strict": False,
                    "reason": "members match; official order and separator policy are unpublished"}

    # A direct forbidden phrase is useful diagnostic evidence, never a
    # replacement for the hidden grader.
    forbidden = [str(x) for x in grading.get("forbidden", [])]
    hit = next((x for x in forbidden if _norm(x) and _norm(x) in normalized), None)
    return {"outcome": "forbidden_match" if hit else "no_match", "matched": hit,
            "strict": False, "reason": "contains a DEV-listed forbidden response" if hit else "no explicit key or typed criterion matched"}


def evaluate_dev(pred_path: Path, report_path: Path) -> dict[str, Any]:
    refs = _load_dev()
    preds = _read_rows(pred_path)
    pred_by_id: dict[str, str] = {}
    errors = []
    for i, p in enumerate(preds, 1):
        ident = str(p.get("id", "")).strip()
        ans = p.get("answer")
        if not ident or ident in pred_by_id:
            errors.append(f"prediction row {i}: missing or duplicate id {ident!r}")
            continue
        if ans is None:
            errors.append(f"prediction row {i} ({ident}): missing answer")
            continue
        pred_by_id[ident] = str(ans)
    ref_ids = {r["id"] for r in refs}
    missing = sorted(ref_ids - pred_by_id.keys())
    extra = sorted(pred_by_id.keys() - ref_ids)
    details = []
    for r in refs:
        ans = pred_by_id.get(r["id"], "")
        result = _score(ans, r) if r["id"] in pred_by_id else {"outcome": "missing", "matched": None,
                 "strict": False, "reason": "no prediction supplied"}
        details.append({"id": r["id"], "question": r["question"], "answer": ans,
                        "reference": r["answer"], "aliases": r["aliases"],
                        "criteria": r["grading"], **result})
    counts = Counter(d["outcome"] for d in details)
    report = {"evaluator": "rag93.evaluate", "scope": "public DEV only",
              "official_grader_reproduced": False,
              "note": "Strict aliases and extended typed checks are diagnostics; only Kaggle determines official score.",
              "n_reference": len(refs), "n_predictions": len(preds), "strict_alias_count": counts["strict_alias"],
              "extended_typed_count": sum(v for k,v in counts.items() if k.startswith("typed_") or k.startswith("ambiguous_")),
              "outcome_counts": dict(counts), "missing_ids": missing, "extra_ids": extra,
              "input_errors": errors, "results": details}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def make_submission(pred_path: Path, out_path: Path) -> dict[str, Any]:
    template = _read_rows(DATA / "sample_submission.csv")
    preds = _read_rows(pred_path)
    required = [str(r["id"]) for r in template]
    seen: dict[str, str] = {}
    errs = []
    for i, p in enumerate(preds, 1):
        ident = str(p.get("id", "")).strip()
        ans = p.get("answer")
        if not ident:
            errs.append(f"row {i}: missing id")
        elif ident in seen:
            errs.append(f"row {i}: duplicate id {ident}")
        elif ans is None or not str(ans).strip():
            errs.append(f"row {i} ({ident}): answer must be nonempty")
        else:
            seen[ident] = str(ans).strip()
    req = set(required)
    missing, extra = sorted(req - seen.keys()), sorted(seen.keys() - req)
    if missing: errs.append(f"missing {len(missing)} required IDs (first: {missing[:5]})")
    if extra: errs.append(f"found {len(extra)} unknown IDs (first: {extra[:5]})")
    if errs:
        raise ValueError("submission validation failed:\n- " + "\n- ".join(errs))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "answer"], lineterminator="\n")
        writer.writeheader()
        for ident in required:
            writer.writerow({"id": ident, "answer": seen[ident]})
    return {"rows": len(required), "columns": ["id", "answer"], "encoding": "UTF-8",
            "template_order": True, "path": str(out_path)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("dev", help="score predictions against public DEV diagnostic keys")
    dev.add_argument("--pred", required=True, type=Path)
    dev.add_argument("--report", required=True, type=Path)
    submit = sub.add_parser("submit", help="validate predictions and write official submission CSV")
    submit.add_argument("--pred", required=True, type=Path)
    submit.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        if args.command == "dev":
            report = evaluate_dev(args.pred, args.report)
            print(json.dumps({k: report[k] for k in ("n_reference", "n_predictions", "strict_alias_count", "extended_typed_count", "outcome_counts", "missing_ids", "extra_ids", "input_errors")}, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(make_submission(args.pred, args.out), ensure_ascii=False))
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
