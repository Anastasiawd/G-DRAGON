"""Rank location names with GPT-4o using an English prompt."""
import argparse
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import List

DATA = Path(__file__).resolve().parent / "data"


class Evaluator:
    def __init__(self, names, model):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.config = SimpleNamespace(model=model, temperature=0.0, top_k=5)
        self.names = names

    def build_messages(self, query: str) -> List[dict]:
        candidates = "\n".join(f"- {name}" for name in self.names)
        user_prompt = (
            "Rank the five location names that best match the user query, best first.\n"
            "Use only names from the list and copy each one exactly.\n"
            f"User query\n{query}\n\n"
            f"Candidate locations\n{candidates}\n\n"
            "Return a JSON array of strings with no explanation."
        )
        return [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_prompt},
        ]

    def predict(self, query: str) -> List[str]:
        messages = self.build_messages(query)
        completion = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
        )
        content = completion.choices[0].message.content or ""
        parsed = self._parse_model_output(content)
        if parsed:
            return parsed[: self.config.top_k]

        # Fallback: split lines and filter those that match candidate names.
        predictions: List[str] = []
        for line in content.splitlines():
            candidate = line.strip("-\u2022 \n\t")
            if candidate in self.names and candidate not in predictions:
                predictions.append(candidate)
            if len(predictions) >= self.config.top_k:
                break
        return predictions

    def _parse_model_output(self, content: str) -> List[str]:
        segments = re.findall(r"```(?:json)?\s*(.*?)```", content, re.IGNORECASE | re.DOTALL)
        candidates = segments if segments else [content]

        for segment in candidates:
            segment = segment.strip()
            if not segment:
                continue
            try:
                data = json.loads(segment)
            except json.JSONDecodeError:
                continue
            if isinstance(data, list):
                return [str(item) for item in data if isinstance(item, str)]
        return []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--split", choices=["easy", "hard"])
    inputs.add_argument("--dataset", type=Path, help="external JSONL with query and label")
    p.add_argument("--collections", type=Path, default=DATA / "collections.json")
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    dataset = args.dataset or DATA / ("stage1_eval_all.jsonl" if args.split == "hard" else "easy.jsonl")
    for path in (dataset, args.collections):
        if not path.is_file():
            p.error(f"Missing input file: {path}. Supply --dataset and --collections.")
    groups = json.loads(args.collections.read_text(encoding="utf-8"))
    names = list(dict.fromkeys(item["name"] for group in groups for item in group))
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        p.error("No queries found")
    evaluator = Evaluator(names, args.model)
    hits1 = hits5 = short = 0
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for i, row in enumerate(rows, 1):
            predictions = evaluator.predict(row["query"])
            hits1 += row["label"] in predictions[:1]
            hits5 += row["label"] in predictions[:5]
            short += len(predictions) < 5
            print(json.dumps(dict(row=i, **row, topk=predictions, model=args.model),
                             ensure_ascii=False), file=stream, flush=True)
    n = len(rows)
    print(f"R@1={hits1}/{n} ({100*hits1/n:.3f}%)  R@5={hits5}/{n} ({100*hits5/n:.3f}%)  short={short}")


if __name__ == "__main__":
    main()
