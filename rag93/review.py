"""Prepare and merge evidence-based, independently recorded answer reviews."""

from __future__ import annotations

import argparse
import json
from itertools import zip_longest
from pathlib import Path

from rag93.solve import norm, read_rows


CHECK = (
    "Check the original question independently from the earlier proposals below. "
    "Find which subject satisfies the main condition and distinguish the requested "
    "item from its parts, examples, and properties. Check the exact experiment and "
    "each qualifier in the cited source. Give the complete requested phrase, "
    "including its head noun when needed. Match the requested precision, units, "
    "ordering and separators. Omit extra notation, an expansion or abbreviation "
    "in parentheses, and explanations unless requested. If exact evidence "
    "does not support the result, report the issue."
)


def indexed(path):
    rows = {}
    for row in read_rows(path):
        ident = str(row["id"])
        if ident in rows:
            raise ValueError(f"{path}: duplicate question {ident}")
        rows[ident] = row
    return rows


def grounded(row):
    return bool(row and norm(row["answer"]) != "unknow"
                and row["confidence"] == "high" and not row["issue"].strip()
                and any(e["exact_quote"] for e in row["evidence"]))


def context(left, right, proposals):
    pool = {str(candidate["id"]): candidate for candidate in left + right}
    cited = [str(e["id"]) for row in proposals for e in row["evidence"] if e["exact_quote"]]
    ordered = {ident: pool[ident] for ident in cited if ident in pool}
    for pair in zip_longest(left, right):
        for candidate in pair:
            if candidate is not None:
                ordered.setdefault(str(candidate["id"]), candidate)
    return list(ordered.values())


def prepare(left, right, baseline, alternate, include_all):
    if left.keys() != right.keys():
        raise ValueError("Retrieval sets must cover the same questions")
    for ident, row in left.items():
        other = right[ident]
        if row["question"] != other["question"]:
            raise ValueError(f"Different question text for {ident}")
        proposals = [p[ident] for p in (baseline, alternate) if ident in p]
        answers = list(dict.fromkeys(p["answer"] for p in proposals))
        if not include_all and len({norm(ans) for ans in answers}) == 1 and all(map(grounded, proposals)):
            continue
        question = row["question"] + "\n\n" + CHECK
        if answers:
            question += "\nEarlier proposals (JSON): " + json.dumps(answers, ensure_ascii=False)
        yield {"id": ident, "question": question,
               "candidates": context(row["candidates"], other["candidates"], proposals)}


def merge(questions, baseline, alternate, reviewed):
    for ident in questions:
        first, second, review = baseline.get(ident), alternate.get(ident), reviewed.get(ident)
        if grounded(review):
            selected, stage = review, "review"
        elif grounded(second) and not grounded(first):
            selected, stage = second, "alternate"
        else:
            choices = ((first, "baseline"), (second, "alternate"), (review, "review"))
            available = [(row, name) for row, name in choices if row and row["answer"].strip()]
            if not available:
                continue
            selected, stage = next(((row, name) for row, name in available if norm(row["answer"]) != "unknow"), available[0])
        yield {**selected, "selected_from": stage,
               "prior_answers": {name: row["answer"] for name, row in
                                 (("baseline", first), ("alternate", second), ("review", review)) if row}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "merge"):
        command = commands.add_parser(name)
        command.add_argument("--lex", type=Path, required=True)
        command.add_argument("--baseline", type=Path, required=True)
        command.add_argument("--alternate", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    commands.choices["prepare"].add_argument("--hybrid", type=Path, required=True)
    commands.choices["prepare"].add_argument("--all", action="store_true")
    commands.choices["merge"].add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    left = indexed(args.lex)
    baseline = indexed(args.baseline)
    alternate = indexed(args.alternate)
    if args.command == "prepare":
        rows = prepare(left, indexed(args.hybrid), baseline, alternate, args.all)
    else:
        rows = merge(left, baseline, alternate, indexed(args.review))
    result = list(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        for row in result:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{args.command}: {len(result)}/{len(left)} questions")


if __name__ == "__main__":
    main()
