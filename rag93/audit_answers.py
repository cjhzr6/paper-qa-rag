"""Audit provisional answers and build a reproducible, targeted review batch."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from rag93.evaluate import _num_tokens
from rag93.review import CHECK, context, grounded, indexed
from rag93.solve import DEFAULT_CORPUS, norm


WORD = re.compile(r"\w+", re.UNICODE)
NAMED_ANSWER = re.compile(r"(?:name|term|type) only|only the (?:\w+ ){0,4}(?:name|term|type)", re.I)
MATH_QUESTION = re.compile(r"\b(?:formula|equation|expression|symbol|notation|function|objective|loss)\b", re.I)
SINGLE_NUMBER = re.compile(r"\b(?:only (?:a |the )?(?:single )?(?:number|percentage)|(?:a |one )single number)\b", re.I)
PRECISION = re.compile(r"\b(one|two|three|four|[1-4]) decimal places?\b", re.I)
DECIMAL_PLACES = {"one": 1, "two": 2, "three": 3, "four": 4}
LIST_REQUEST = re.compile(r"\b(?:both|list|set|comma[- ]separated|two|three|four)\b", re.I)
ALTERNATIVES = re.compile(r"\s+(?:or|/|\|)\s+|;", re.I)


def answer_flags(question, result, corpus):
    if result is None:
        return ["missing"]
    flags = []
    answer = result["answer"].strip()
    quotes = []
    for evidence in result["evidence"]:
        source = corpus.get(str(evidence["id"]))
        if source and evidence["exact_quote"] and norm(evidence["quote"]) in norm(source["text"]):
            location = evidence["loc"]
            if isinstance(location, str):
                location = json.loads(location)
            if evidence["paper"] == source["paper"] and location == source["loc"]:
                quotes.append(evidence)
                continue
        if evidence["exact_quote"]:
            flags.append("citation_mismatch")
    if not quotes:
        flags.append("no_exact_source_quote")
    if not grounded(result):
        flags.append("uncertain")
    if norm(answer) == "unknow":
        return flags + ["unknown"]
    if len({q["paper"] for q in quotes}) > 1:
        flags.append("multiple_source_papers")
    if len({norm(x["answer"]) for x in result["trace"] if x.get("answer")}) > 1:
        flags.append("changed_during_repair")

    if NAMED_ANSWER.search(question) and (len(WORD.findall(answer)) > 7 or re.search(r"\([A-Z][A-Z\d+-]{1,10}\)$", answer)):
        flags.append("name_format")
    if ("$" in answer or "\\boxed" in answer) and not MATH_QUESTION.search(question):
        flags.append("unrequested_notation")
    if len(WORD.findall(answer)) > 13:
        flags.append("long_answer")
    if ALTERNATIVES.search(answer) and not LIST_REQUEST.search(question) and not MATH_QUESTION.search(question):
        flags.append("possible_multiple_answers")
    numbers = _num_tokens(answer)
    if SINGLE_NUMBER.search(question) and len(numbers) != 1:
        flags.append("single_number_format")
    precision = PRECISION.search(question)
    if precision and numbers:
        places = precision.group(1).lower()
        places = int(places) if places.isdigit() else DECIMAL_PLACES[places]
        if not re.search(rf"\d\.\d{{{places}}}(?!\d)", answer):
            flags.append("decimal_precision")
    if quotes and numbers and not MATH_QUESTION.search(question) and re.fullmatch(r"[\d.,%+;\s/−–-]+", answer):
        cited_numbers = [n for q in quotes for n in _num_tokens(q["quote"])]
        if not all(any(abs(n - src) <= 1e-8 for src in cited_numbers) for n in numbers):
            flags.append("value_requires_derivation")
    return list(dict.fromkeys(flags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lex", required=True, type=Path)
    parser.add_argument("--hybrid", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--review-out", type=Path)
    parser.add_argument("--controls", type=int, default=0)
    parser.add_argument("--blind-review", action="store_true")
    parser.add_argument("--include-id", action="append", default=[])
    args = parser.parse_args()
    with DEFAULT_CORPUS.open(encoding="utf-8-sig", newline="") as stream:
        corpus = {r["id"]: {**r, "loc": json.loads(r["loc"])} for r in csv.DictReader(stream)}
    lex, hybrid, results = map(indexed, (args.lex, args.hybrid, args.pred))
    if lex.keys() != hybrid.keys() or results.keys() - lex.keys():
        raise ValueError("Unexpected IDs in the inputs")

    audits = {}
    review = []
    controls = []
    for ident, row in lex.items():
        result = results.get(ident)
        flags = answer_flags(row["question"], result, corpus)
        audits[ident] = flags
        if not result:
            continue  # The separate rescue batch addresses gaps.
        if flags:
            review.append(ident)
        else:
            controls.append(ident)

    controls = controls[::max(1, len(controls) // max(1, args.controls))][:args.controls]
    review = list(dict.fromkeys(review + [ident for ident in args.include_id if ident in results]))
    controls = [ident for ident in controls if ident not in review]
    report = {"question_count": len(lex), "prediction_count": len(results),
              "review_count": len(review), "control_ids": controls,
              "flag_counts": dict(Counter(flag for flags in audits.values() for flag in flags)),
              "questions": {ident: flags for ident, flags in audits.items() if flags}}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print({key: value for key, value in report.items() if key != "questions"})

    if args.review_out:
        with args.review_out.open("x", encoding="utf-8") as stream:
            for ident in review + controls:
                row, result = lex[ident], results[ident]
                cited = [corpus[str(e["id"])] for e in result["evidence"]
                         if e["exact_quote"] and str(e["id"]) in corpus]
                left = cited + row["candidates"]
                right = hybrid[ident]["candidates"]
                ranked = context(left, right, [result])
                if args.blind_review:
                    task = ("In the JSON response put `requested_target` and `source_support` before `answer`. "
                            "In `requested_target`, state what the main question asks for, separating the actual target "
                            "from the context, method, comparison and clues. In `source_support`, identify the subject "
                            "and action of the shortest decisive phrase in the source, or the exact input values for "
                            "a calculation. Keep `answer` to the exact requested term, full distinguishing phrase, "
                            "or value. Apply the last answer-format sentence literally and leave out incidental details.")
                    question = row["question"] + "\n\n" + task
                else:
                    task = " Audit the proposed answer against the source, including any calculation and the literal answer format. If the source supports a more exact answer, give it. A well-supported proposal can be retained."
                    question = (row["question"] + "\n\n" + CHECK + task + "\nProposed answer (JSON): "
                                + json.dumps(result["answer"], ensure_ascii=False))
                stream.write(json.dumps({"id": ident, "question": question, "candidates": ranked},
                                        ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
