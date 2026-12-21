"""Reconcile archived Easy predictions with corrected labels and optional replacement queries."""
import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def report(title, pairs):
    n = len(pairs)
    if not n:
        raise ValueError("No records to score")
    print(title)
    for k in (1, 4):
        hits = sum(gt in outputs[:k] for gt, outputs in pairs)
        print(f"  R@{k} = {hits}/{n} ({100*hits/n:.3f}%)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--changed", type=Path, help="qwen.py --split changed --mode constrained output")
    args = p.parse_args()
    old = read_rows(DATA / "easy_oct.jsonl")
    new = read_rows(DATA / "easy.jsonl")
    records = json.loads((DATA / "cons.json").read_text(encoding="utf-8"))
    if not len(old) == len(new) == len(records):
        raise ValueError("Mismatched Easy file lengths")
    prior, same, changed = [], [], {}
    for i, (before, after, rec) in enumerate(zip(old, new, records), 1):
        if (rec["query"], rec["expected"]) != (before["query"], before["label"]):
            raise ValueError(f"Archive mismatch at row {i}")
        outputs = [name for name, score in rec["topk"]]
        if len(outputs) != 4 or outputs[0] != rec["pred_name"]:
            raise ValueError(f"Unexpected archived beams at row {i}")
        prior.append((before["label"], outputs))
        if before["query"] == after["query"]:
            same.append((after["label"], outputs))
        else:
            changed[i] = after
    report("October labels / saved predictions", prior)
    report("November labels / unchanged queries only", same)
    print("Changed query rows (1-based)", list(changed))
    if args.changed:
        replacements = []
        for rec in read_rows(args.changed):
            data = changed.pop(rec["row"], None)
            if not data or (data["query"], data["label"]) != (rec["query"], rec["label"]):
                raise ValueError("Unknown, duplicate, or mismatched replacement")
            if rec["mode"] != "constrained" or rec["beam_size"] != 4 or len(rec["topk"]) != 4:
                raise ValueError("Expected four constrained candidates per replacement")
            replacements.append((data["label"], rec["topk"]))
        if changed:
            raise ValueError(f"Missing changed rows {list(changed)}")
        report("November labels / archived + fresh predictions", same + replacements)


if __name__ == "__main__":
    main()
