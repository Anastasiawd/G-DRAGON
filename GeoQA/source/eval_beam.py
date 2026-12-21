#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rank unique location names with BM25 and DPR.

Metrics use queries whose reference name occurs in the collection.
Run with --help for options.
"""

from __future__ import annotations
import argparse
import json
import os
import re
import sys
import glob
from dataclasses import dataclass
from typing import List, Dict, Tuple, Iterable, Any
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# -------------------------
# Input readers
# -------------------------

def read_jsonl_many(paths: List[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for p in paths:
        with open(p, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    # Accept records with a trailing comma.
                    line = line.rstrip(',')
                    obj = json.loads(line)
                if 'query' in obj and 'label' in obj:
                    rows.append({'query': str(obj['query']), 'label': str(obj['label'])})
    if not rows:
        raise RuntimeError("No query and label pairs found. Check --qa-files.")
    return rows


def read_collections(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Accept nested collections and GeoJSON feature lists.
    def _flatten(obj):
        if isinstance(obj, dict):
            if 'features' in obj and isinstance(obj['features'], list):
                for fea in obj['features']:
                    if isinstance(fea, dict):
                        props = fea.get('properties', fea)
                        yield {'name': props.get('name'), **{k: v for k, v in props.items() if k != 'name'}}
                return
            yield obj
        elif isinstance(obj, list):
            for x in obj:
                yield from _flatten(x)

    items: List[Dict[str, Any]] = []
    for it in _flatten(data):
        if isinstance(it, dict) and 'name' in it:
            items.append(it)

    if not items:
        raise RuntimeError("No names found in the collection.")
    return items

# -------------------------
# Text normalization and tokenization
# -------------------------
_normalize_table = {
    '\u2014': '-', '\u2013': '-', '\u2212': '-', '\u3002': '.', '\uff0c': ',', '\uff0f': '/', '\\': '/', '\uff08': '(', '\uff09': ')', '\u3010': '[', '\u3011': ']',
}

def normalize_text(s: str) -> str:
    s = s.strip()
    for k, v in _normalize_table.items():
        s = s.replace(k, v)
    s = re.sub(r"\s+", " ", s)
    return s

# Split ideographs individually. Keep Latin words, digit sequences and separators.
_token_pat = re.compile(r"[\u4e00-\u9fff]|[A-Za-z]+|\d+|[-/]+")

def tokenize_char_level(s: str) -> List[str]:
    s = normalize_text(s)
    return _token_pat.findall(s)

try:
    import jieba
    def tokenize_jieba(s: str) -> List[str]:
        s = normalize_text(s)
        return [t.strip() for t in jieba.cut(s) if t.strip()]
except Exception:
    jieba = None
    def tokenize_jieba(s: str) -> List[str]:
        return tokenize_char_level(s)

# DPR uses the category and name as separate words.

def ctx_expand(name: str) -> str:
    s = normalize_text(name)
    return s.replace('/', ' ').replace('-', ' ')

# -------------------------
# Metrics
# -------------------------
@dataclass
class Metrics:
    top1: float
    top3: float
    top5: float
    top10: float
    mrr10: float
    mean_rank: float
    total: int
    covered: int  # Reference names found in the collection.
    oov: int      # Reference names missing from the collection.


def compute_metrics(ranks: List[int], topk: int, covered: int, oov: int) -> Metrics:
    if covered == 0:
        return Metrics(0, 0, 0, 0, 0, 0, 0, 0, 0)
    top = lambda k: sum(1 for r in ranks if 1 <= r <= k) / covered
    mrr = sum((1.0 / r) if 1 <= r <= topk else 0.0 for r in ranks) / covered
    mean_rank = sum(r if r > 0 else (topk + 1) for r in ranks) / covered
    return Metrics(
        top1=top(1),
        top3=top(3),
        top5=top(5),
        top10=top(10),
        mrr10=mrr,
        mean_rank=mean_rank,
        total=len(ranks),
        covered=covered,
        oov=oov,
    )

# -------------------------
# BM25
# -------------------------
class BM25Searcher:
    def __init__(self, docs: List[str], tokenizer: str = 'char'):
        from rank_bm25 import BM25Okapi
        self.docs = docs
        self.tokenizer = tokenize_char_level if tokenizer == 'char' else tokenize_jieba
        tokenized_docs = [self.tokenizer(d) for d in docs]
        self.engine = BM25Okapi(tokenized_docs)

    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        qtok = self.tokenizer(query)
        scores = self.engine.get_scores(qtok)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        return ranked

# -------------------------
# Dense passage retrieval
# -------------------------
class DPRSearcher:
    def __init__(self, passages: List[str], device: str = 'auto', variant: str = 'multiset'):
        import torch
        from transformers import (
            DPRQuestionEncoder, DPRContextEncoder,
            DPRQuestionEncoderTokenizerFast, DPRContextEncoderTokenizerFast,
        )
        self.device = 'cuda' if (device == 'auto' and torch.cuda.is_available()) else device
        if self.device == 'auto':
            self.device = 'cpu'
        if variant == 'single-nq':
            q_name = 'facebook/dpr-question_encoder-single-nq-base'
            c_name = 'facebook/dpr-ctx_encoder-single-nq-base'
        else:
            q_name = 'facebook/dpr-question_encoder-multiset-base'
            c_name = 'facebook/dpr-ctx_encoder-multiset-base'
        self.q_tok = DPRQuestionEncoderTokenizerFast.from_pretrained(q_name)
        self.c_tok = DPRContextEncoderTokenizerFast.from_pretrained(c_name)
        self.q_enc = DPRQuestionEncoder.from_pretrained(q_name).to(self.device)
        self.c_enc = DPRContextEncoder.from_pretrained(c_name).to(self.device)
        self.q_enc.eval()
        self.c_enc.eval()
        # Encode each passage once.
        import numpy as np
        self.passages = passages
        self.p_emb = self.encode_passages(passages)
        self.p_emb_np = self.p_emb.cpu().numpy().astype('float32')
        self.norm_passage = np.linalg.norm(self.p_emb_np, axis=1, keepdims=True) + 1e-12

    def encode_passages(self, passages: List[str]):
        import torch
        texts = [ctx_expand(p) for p in passages]
        all_vec = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                batch = texts[i:i+64]
                inputs = self.c_tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors='pt',
                ).to(self.q_enc.device)
                out = self.c_enc(**inputs)
                vec = out.pooler_output
                all_vec.append(vec)
        return torch.cat(all_vec, dim=0)

    def encode_queries(self, queries: List[str]):
        import torch
        texts = [normalize_text(q) for q in queries]
        all_vec = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                batch = texts[i:i+64]
                inputs = self.q_tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors='pt',
                ).to(self.q_enc.device)
                out = self.q_enc(**inputs)
                vec = out.pooler_output
                all_vec.append(vec)
        return torch.cat(all_vec, dim=0)

    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        import numpy as np
        qv = self.encode_queries([query])
        q_np = qv.cpu().numpy().astype('float32')
        q_norm = np.linalg.norm(q_np, axis=1, keepdims=True) + 1e-12
        scores = (q_np @ self.p_emb_np.T) / (q_norm * self.norm_passage.T)
        scores = scores[0]
        ranked = sorted(enumerate(scores.tolist()), key=lambda x: x[1], reverse=True)[:k]
        return ranked

# -------------------------
# Evaluation
# -------------------------

def evaluate(
    qa: List[Dict[str, str]],
    collections: List[Dict[str, Any]],
    topk: int,
    run_bm25: bool,
    run_dpr: bool,
    tokenizer: str,
    device: str,
    dpr_variant: str,
    use_tqdm: bool = False,
):
    # Preserve input order when deduplicating names.
    names: List[str] = []
    seen = set()
    for it in collections:
        n = normalize_text(str(it.get('name', '')))
        if n and n not in seen:
            seen.add(n)
            names.append(n)

    id2name = names
    name2id = {n: i for i, n in enumerate(names)}

    print(f"Queries={len(qa)}  Unique names={len(names)}")

    bm25 = BM25Searcher(docs=id2name, tokenizer=tokenizer) if run_bm25 else None
    dpr = DPRSearcher(passages=id2name, device=device, variant=dpr_variant) if run_dpr else None

    bm25_ranks: List[int] = []
    dpr_ranks: List[int] = []

    bm25_err = []  # (q, gt, pred)
    dpr_err = []

    covered = 0
    oov = 0
    oov_samples: List[Tuple[str, str]] = []

    pbar = None
    if use_tqdm:
        try:
            from tqdm import tqdm
            pbar = tqdm(total=len(qa), desc="Evaluating", ncols=100)
        except Exception as e:
            print(f"[Warn] tqdm unavailable ({e}); continuing without progress bar.")
            pbar = None

    for idx, row in enumerate(qa, 1):
        raw_q = str(row['query'])
        raw_gt = str(row['label'])

        q = normalize_text(raw_q)
        gt = normalize_text(raw_gt)

        if gt not in name2id:

            oov += 1
            oov_samples.append((raw_q, raw_gt))
            if pbar is not None:
                pbar.update(1)
            elif idx % 200 == 0:
                print(f"Processed {idx}/{len(qa)} queries (reference missing)")
            continue

        covered += 1
        gt_id = name2id[gt]

        if bm25:
            ranked = bm25.search(q, k=topk)
            rank = next((i + 1 for i, (doc_id, _) in enumerate(ranked) if doc_id == gt_id), 0)
            bm25_ranks.append(rank)
            if rank == 0 and len(bm25_err) < 50 and ranked:
                pred_id = ranked[0][0]
                bm25_err.append((q, gt, id2name[pred_id]))

        if dpr:
            ranked = dpr.search(q, k=topk)
            rank = next((i + 1 for i, (doc_id, _) in enumerate(ranked) if doc_id == gt_id), 0)
            dpr_ranks.append(rank)
            if rank == 0 and len(dpr_err) < 50 and ranked:
                pred_id = ranked[0][0]
                dpr_err.append((q, gt, id2name[pred_id]))

        if pbar is not None:
            pbar.update(1)
        elif idx % 200 == 0:
            print(f"Processed {idx}/{len(qa)} queries")

    if pbar is not None:
        pbar.close()

    def summarize(name: str, ranks: List[int]):
        m = compute_metrics(ranks, topk, covered, oov)
        print(f"\n== {name} results ==")
        print(f"Covered={m.covered}  OOV={m.oov}  (reference absent from collection)")
        print(
            f"Top1={m.top1:.3f}  Top3={m.top3:.3f}  Top5={m.top5:.3f}  "
            f"Top10={m.top10:.3f}  MRR@10={m.mrr10:.3f}  MeanRank={m.mean_rank:.2f}"
        )
        return m

    bm = summarize('BM25', bm25_ranks) if (run_bm25 and bm25_ranks) else None
    dp = summarize('DPR', dpr_ranks) if (run_dpr and dpr_ranks) else None


    if oov_samples:
        max_print = 200
        print("\n-- Reference names missing from the collection --")
        for i, (q_raw, gt_raw) in enumerate(oov_samples[:max_print], 1):
            print(f"{i:3d}. query={q_raw} | label={gt_raw}")
        if len(oov_samples) > max_print:
            print(f"... omitted {len(oov_samples) - max_print} additional records")

    if bm25_err:
        print("\n-- Up to 50 BM25 misses (query | reference | prediction) --")
        for q, g, p in bm25_err:
            print(f"  {q} | {g} | {p}")
    if dpr_err:
        print("\n-- Up to 50 DPR misses (query | reference | prediction) --")
        for q, g, p in dpr_err:
            print(f"  {q} | {g} | {p}")

    return bm, dp


# -------------------------
# CLI
# -------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Rank location names with BM25 and DPR."
    )


    DEFAULT_QA = ["data/easy.jsonl"]

    ap.add_argument(
        '--qa-files',
        nargs='+',
        default=None,
        help="Paths or glob patterns for JSONL files with query and label fields",
    )
    ap.add_argument(
        '--collections',
        default="data/collections.json",
        help="Path to the location collection",
    )
    ap.add_argument("--topk", type=int, default=10, help="Number of candidates to retrieve")
    ap.add_argument(
        '--tokenizer',
        choices=['char', 'jieba'],
        default='char',
        help="BM25 tokenizer (default: char)",
    )
    ap.add_argument('--device', default='auto', help='DPR: cpu/cuda/auto')
    ap.add_argument(
        '--dpr-variant',
        choices=['multiset', 'single-nq'],
        default='multiset',
        help="DPR checkpoint family",
    )
    ap.add_argument("--no-bm25", action="store_true", help="Run only DPR")
    ap.add_argument("--no-dpr", action="store_true", help="Run only BM25")
    ap.add_argument("--tqdm", action="store_true", help="Show progress")

    args = ap.parse_args()


    qa_patterns: List[str] = args.qa_files if args.qa_files is not None else DEFAULT_QA

    # Expand input patterns and ignore directories.
    paths: List[str] = []
    for pattern in qa_patterns:

        if os.path.isfile(pattern):
            paths.append(pattern)
            continue


        matched = glob.glob(pattern)
        for fp in matched:
            if os.path.isfile(fp):
                paths.append(fp)

    if not paths:
        print("No files matched. Check --qa-files.", file=sys.stderr)
        sys.exit(2)

    print("[Info] QA files:")
    for p in paths:
        print("  -", p)

    qa = read_jsonl_many(paths)
    colls = read_collections(args.collections)

    evaluate(
        qa,
        colls,
        topk=args.topk,
        run_bm25=not args.no_bm25,
        run_dpr=not args.no_dpr,
        tokenizer=args.tokenizer,
        device=args.device,
        dpr_variant=args.dpr_variant,
        use_tqdm=args.tqdm,
    )

if __name__ == '__main__':
    main()
