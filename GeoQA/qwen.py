"""Portable entry point for the original 2025-11-18 GeoQA and vanilla Qwen decoding."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REVISION = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--split", choices=["easy", "hard", "changed"])
    inputs.add_argument("--dataset", type=Path, help="external JSONL with query and label")
    p.add_argument("--collections", type=Path, default=DATA / "collections.json")
    p.add_argument("--mode", choices=["baseline", "constrained"], default="constrained")
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, help="optional local Qwen2.5-14B-Instruct checkpoint")
    args = p.parse_args()
    dataset = args.dataset or DATA / ("stage1_eval_all.jsonl" if args.split == "hard" else "easy.jsonl")
    for path in (dataset, args.collections):
        if not path.is_file():
            p.error(f"Missing input file: {path}. Supply --dataset and --collections.")
    if args.beam_size < 2:
        p.error("beam-size must be >= 2")
    if args.output.exists():
        p.error(f"{args.output} already exists. Choose a new output file.")
    os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
    from source import eval_20251118 as original
    from tqdm import tqdm

    names = original.extract_titles(original.load_collections(str(args.collections)))
    rows = original.read_dataset(str(dataset))
    indices = list(range(len(rows)))
    if args.split == "changed":
        old = original.read_dataset(str(DATA / "easy_oct.jsonl"))
        if len(old) != len(rows):
            raise ValueError("Mismatched Easy file lengths")
        indices = [i for i in indices if old[i]["query"] != rows[i]["query"]]
    if not indices:
        p.error("No queries found")
    if args.model_dir:
        original.HF_MODEL = str(args.model_dir.resolve(strict=True))
    else:
        from huggingface_hub import snapshot_download
        original.HF_MODEL = snapshot_download("Qwen/Qwen2.5-14B-Instruct", revision=REVISION,
                                             allow_patterns=["*.json", "*.safetensors", "merges.txt"])
    k = min(5, args.beam_size)
    hits1 = hitsk = short = 0
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for i in tqdm(indices):
            q, gt = rows[i]["query"], rows[i]["label"]
            result = original.pred_one(q, names, mode=args.mode, cand_limit=1000,
                                       beam_size=args.beam_size, top_k=5,
                                       max_new_tokens=32, early_stopping=False)
            topk = [s for s, score in result["topk"]]
            hits1 += gt in topk[:1]
            hitsk += gt in topk[:k]
            short += len(topk) < k
            record = dict(row=i+1, query=q, label=gt, topk=topk, mode=args.mode,
                          beam_size=args.beam_size, model=original.HF_MODEL)
            print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)
    n = len(indices)
    print(f"{args.mode} {args.split or dataset.name}  R@1={hits1}/{n} ({100*hits1/n:.3f}%)  "
          f"R@{k}={hitsk}/{n} ({100*hitsk/n:.3f}%)  fewer than {k} unique outputs={short}")


if __name__ == "__main__":
    main()
