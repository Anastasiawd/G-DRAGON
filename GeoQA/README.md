# GeoQA

GeoQA ranks location names from a collection in response to a natural-language query. You can compare standard beam search with decoding constrained by a trie, or rewrite the query before searching. The package also includes BM25, DPR, and GPT-4o baselines.

This release uses English prompts. Changing the prompt language can affect rankings. The repository includes code only. Supply your own queries, candidate collection, and model weights.

## Setup

Use Python 3.10 and run these commands from the `GeoQA` directory.

```bash
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
```

Set `QA` to a UTF-8 JSON Lines file. Each record needs a `query` string and a `label` containing the reference location name. Set `COLL` to a JSON file containing a list of groups. Each group is a list of objects with a `name` string. For two-stage retrieval, use names in the form `category-identifier`.

```bash
QA=/path/to/queries.jsonl
COLL=/path/to/collections.json
mkdir -p out
```

## Qwen retrieval

Both modes use Qwen2.5-14B-Instruct and the same list of candidates. The constrained mode limits each decoded token to a valid continuation of a candidate name. Use `--model-dir` to select a local checkpoint.

```bash
python qwen.py --dataset "$QA" --collections "$COLL" --mode constrained --beam-size 5 --output out/trie.jsonl
python qwen.py --dataset "$QA" --collections "$COLL" --mode baseline --beam-size 5 --output out/qwen.jsonl
```

The script uses exact name matches. The default beam width is four, so the default report gives R@1 and R@4. The commands above request five beams for R@5. The report also counts queries that returned fewer than five distinct names. Use a new output file for each run.

## Two-stage retrieval

The first stage extracts a category and optional identifier. The second stage uses the rewritten phrase to rank names. This evaluator compares the normalized name after the category prefix. That scoring rule differs from exact matching on the complete name.

```bash
python source/GQ.py --collections "$COLL" --model Qwen/Qwen2.5-14B-Instruct \
  --pipeline --eval "$QA" --topk 5 --beam-size 20 --save-report out/two_stage.json
```

## Other baselines

BM25 and DPR report reference coverage and compute recall on queries whose reference names are present in the collection. Add `--no-dpr` to run BM25 alone.

```bash
python source/eval_beam.py --collections "$COLL" --qa-files "$QA" \
  --device cpu --tokenizer char --dpr-variant multiset --topk 10
```

The optional GPT-4o baseline sends each query and the candidate names to the configured API. Set `OPENAI_API_KEY` before running it. API usage may incur charges.

```bash
python gpt4o.py --dataset "$QA" --collections "$COLL" --output out/gpt.jsonl
```

## Archived predictions

`replay_easy.py` checks saved four-candidate predictions against two revisions of a query file. This optional utility expects local files at `data/easy_oct.jsonl`, `data/easy.jsonl`, and `data/cons.json`. It excludes modified queries unless you provide matching replacement predictions with `--changed`.
